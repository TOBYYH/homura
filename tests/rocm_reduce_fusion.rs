//! Reduction fusion on a ROCm GPU (M5 step 4, `review/M5.md` §24.10).
//!
//! As in `tests/rocm_fusion.rs`, each test runs its checks in child processes of this test
//! binary with the `HOMURA_JIT` switch it needs.
//!
//! - A catalogue of graphs with reductions (norms and their gradients, softmax with prologues and
//!   epilogues, every fusible reduction over several dimension sets, views, split plans, several
//!   reductions in one group, ties and NaNs): `HOMURA_JIT=1` gives the bits of `HOMURA_JIT=0` in
//!   F32 and F64 (§24.2), and every graph fuses at least one reduction group.
//! - F16 / BF16: a fused graph gives the bits of the same graph in F32, rounded where it stores
//!   and converts.
//! - Dispatch counts: an RMSNorm forward is one kernel, a masked softmax two (the mask, then the
//!   scaling, the masking and the softmax), a LayerNorm forward one, an RMSNorm backward three
//!   (its split weight gradient has two), which stores no intermediate but the weight's.
//! - Split reductions into few outputs give the CPU's exact sums; a reduction that is dead when
//!   its group closes doesn't change the values computed before it.
//! - Batch norms with the ReLUs and sums around them (M5 step 5, §33): the bits of
//!   `HOMURA_JIT=0` in every dtype, one kernel for the output with what follows it, and none
//!   for the backward pass's sums, which stay apart from what gives the output's gradient.
//! - The counters of unrelated modules are updated together.
//! - One reduction program on 64 sizes compiles at most 8 kernels.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use std::collections::BTreeMap;
use std::process::Command;

use homura::autograd::{self, GradOptions};
use homura::nn::functional::{
    BatchNormOptions, CrossEntropyOptions, batch_norm, cross_entropy, layer_norm, rms_norm,
};
use homura::{DType, Tensor};
use rocm::{GPU, Words, bits};

/// The kernel cache of the child processes (kept between runs, so only the first run compiles).
const CACHE_DIR: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/reduce-fusion-jit-cache");

fn is_child() -> bool {
    std::env::var_os("HOMURA_FUSION_TEST_CHILD").is_some()
}

/// Runs test `name` of this binary in a child process with `env`; returns (stdout, stderr).
fn child(name: &str, env: &[(&str, &str)]) -> (String, String) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env("HOMURA_FUSION_TEST_CHILD", "1")
        .env("HOMURA_JIT_CACHE_DIR", CACHE_DIR);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = rocm::run_child(&mut cmd);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    );
    assert!(
        out.status.success(),
        "child {name} {env:?} failed\n--- stdout\n{stdout}\n--- stderr\n{stderr}"
    );
    (stdout, stderr)
}

/// The child's result lines (`@@ ...`; the harness may print the test's name before the first).
fn results(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter_map(|l| l.find("@@ ").map(|i| &l[i + 3..]))
        .collect()
}

/// The fusion log of each case: the `homura: queue close` lines after the case's marker
/// (`homura-test: case NAME` on stderr) and before the next one.
fn closes_by_case(stderr: &str) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut current: Option<String> = None;
    for l in stderr.lines() {
        if let Some(name) = l.strip_prefix("homura-test: case ") {
            current = Some(name.to_string());
            out.entry(name.to_string()).or_default();
        } else if l.starts_with("homura: queue close")
            && let Some(c) = &current
        {
            out.get_mut(c).unwrap().push(l.to_string());
        }
    }
    out
}

/// FNV-1a of the dtype, the shape and the bits (every NaN alike).
fn digest(t: &Tensor) -> u64 {
    let dtype = t.dtype();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for byte in v.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(dtype as u64);
    for &d in t.shape().as_slice() {
        eat(d as u64);
    }
    let nan = |b: u64| match dtype {
        DType::F16 => b & 0x7c00 == 0x7c00 && b & 0x3ff != 0,
        DType::BF16 => b & 0x7f80 == 0x7f80 && b & 0x7f != 0,
        DType::F32 => f32::from_bits(b as u32).is_nan(),
        DType::F64 => f64::from_bits(b).is_nan(),
        _ => false,
    };
    for b in bits(t) {
        eat(if nan(b) { u64::MAX } else { b });
    }
    h
}

/// Values in [-2, 2) of `dtype` on the GPU (multiples of 1/1024, so that half precision holds
/// them exactly too).
fn smooth(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut w = Words::new(seed);
    let v: Vec<f32> = (0..n)
        .map(|_| (w.next() % 4096) as f32 / 1024.0 - 2.0)
        .collect();
    Tensor::from_slice(&v, shape).to(dtype).to(GPU)
}

fn leaf(t: Tensor) -> Tensor {
    t.requires_grad_(true);
    t
}

/// The gradients of `out` (with `g`) with respect to `inputs`.
fn grads(out: &Tensor, inputs: &[&Tensor], g: &Tensor) -> Vec<Tensor> {
    autograd::grad(
        &[out],
        inputs,
        GradOptions {
            grad_outputs: vec![Some(g.clone())],
            ..Default::default()
        },
    )
    .into_iter()
    .map(Option::unwrap)
    .collect()
}

/// The attention mask of PyTorch's causal models: `-inf` above the diagonal.
fn causal_mask(n: usize, dtype: DType) -> Tensor {
    homura::full_with([n, n], f64::NEG_INFINITY, (dtype, GPU)).triu(1)
}

/// Output counts of `few_outputs`. The largest, one chunk per block, comes first: the kernel of
/// several chunks would also compute it.
const FEW: [usize; 8] = [129, 1, 2, 3, 7, 8, 100, 128];

/// Split reductions into few outputs, whose blocks fold several chunks each, with and without
/// an operation before them: output counts that divide a block and that don't, the largest with
/// two chunks per block and the first with one, one output, and 32 lanes per output. The sums
/// are exact in F64, and so are the squares.
fn few_outputs(d: DType) -> Vec<Tensor> {
    let mut out = Vec::new();
    for (k, n) in FEW.into_iter().enumerate() {
        // Every other column, so that one output doesn't make the rows contiguous.
        let x = smooth(&[4099, 2 * n], d, 50 + k as u64);
        let x = x.reshape([4099, n, 2]).select(2, 1);
        let sq = x.mul(&x);
        out.extend([x.sum_dim([0], false), sq.sum_dim([0], false), sq]);
    }
    let x = smooth(&[400, 3, 40], d, 60);
    out.extend([
        x.sum_dim([0, 2], false),
        x.mul(&x).sum_dim([0, 2], false),
        x.neg().max(),
        x.min(),
    ]);
    out
}

/// Operations that take longer in F64 than storing and loading their result.
const COSTLY: [fn(&Tensor, &Tensor) -> Tensor; 12] = [
    |x, y| x.div(y),
    |x, _| x.div(3.0),
    |x, _| x.reciprocal(),
    |x, y| x.addcdiv(x, y, 0.5),
    |x, _| x.sqrt(),
    |x, _| x.exp(),
    |x, _| x.erf(),
    |x, _| x.tanh(),
    |x, _| x.silu(),
    |x, _| x.gelu(homura::GeluApproximate::None),
    |x, _| x.pow(1.5),
    |x, y| x.pow(y),
];

type Case = (&'static str, fn(DType) -> Vec<Tensor>);

/// The graphs, by name; each returns the tensors to compare.
fn cases() -> Vec<Case> {
    vec![
        ("rms_fwd", |d| {
            let x = smooth(&[3, 5, 96], d, 1);
            let w = smooth(&[96], d, 2);
            vec![rms_norm(&x, [96], Some(&w), Some(1e-6))]
        }),
        ("rms_bwd", |d| {
            let x = leaf(smooth(&[3, 5, 96], d, 3));
            let w = leaf(smooth(&[96], d, 4));
            let y = rms_norm(&x, [96], Some(&w), Some(1e-6));
            grads(&y, &[&x, &w], &smooth(&[3, 5, 96], d, 5))
        }),
        // Losses against probabilities, whose sum is split: laid out like the logits, and not.
        ("soft_cross_entropy", |d| {
            let logits = leaf(smooth(&[8, 40, 100], d, 200));
            let p = smooth(&[8, 40, 100], d, 201).softmax(-1);
            let options = |label_smoothing| CrossEntropyOptions {
                label_smoothing,
                ..Default::default()
            };
            let mut out = Vec::new();
            for (target, smoothing) in [
                (p.transpose(1, 2), 0.0),
                (p.transpose(1, 2), 0.1),
                (p.transpose(1, 2).contiguous(), 0.0),
            ] {
                let loss = cross_entropy(&logits.transpose(1, 2), &target, options(smoothing));
                out.push(loss.detach());
                out.extend(grads(&loss, &[&logits], &homura::ones_with([], (d, GPU))));
            }
            let x = leaf(logits.detach().transpose(1, 2).contiguous());
            let loss = cross_entropy(&x, &p.transpose(1, 2), options(0.0));
            out.push(loss.detach());
            out.extend(grads(&loss, &[&x], &homura::ones_with([], (d, GPU))));
            out
        }),
        // The weight's gradient sums 8192 rows into 8 outputs: a split plan.
        ("rms_bwd_tall", |d| {
            let x = leaf(smooth(&[8192, 8], d, 6));
            let w = leaf(smooth(&[8], d, 7));
            let y = rms_norm(&x, [8], Some(&w), None);
            grads(&y, &[&x, &w], &smooth(&[8192, 8], d, 8))
        }),
        ("ln_fwd_bwd", |d| {
            let x = leaf(smooth(&[6, 40, 64], d, 9));
            let w = leaf(smooth(&[64], d, 10));
            let b = leaf(smooth(&[64], d, 11));
            let y = layer_norm(&x, [64], Some(&w), Some(&b), 1e-5);
            let mut out = grads(&y, &[&x, &w, &b], &smooth(&[6, 40, 64], d, 12));
            out.push(y.detach());
            out
        }),
        ("softmax_masked", |d| {
            let s = smooth(&[2, 3, 16, 16], d, 13);
            let p = s.mul(0.125).add(causal_mask(16, d)).softmax(-1);
            let l = s.mul(0.125).add(causal_mask(16, d)).log_softmax(-1);
            vec![p.mul(2.0), l]
        }),
        // Rows along a strided dimension (one lane per row), and long rows.
        ("softmax_strided", |d| {
            let x = smooth(&[4, 33, 5], d, 14);
            let y = smooth(&[2, 3000], d, 15);
            vec![x.mul(1.5).softmax(1), y.exp().log_softmax(-1).neg()]
        }),
        ("softmax_bwd", |d| {
            let x = leaf(smooth(&[7, 50], d, 16));
            let y = x.softmax(-1);
            grads(&y, &[&x], &smooth(&[7, 50], d, 17))
        }),
        ("reduce_dims", |d| {
            let x = smooth(&[6, 7, 40], d, 18);
            let y = x.mul(&x).add(1.0);
            vec![
                y.sum_dim([-1], false).mul(0.5),
                y.mean_dim([0, 2], true).sqrt(),
                y.prod_dim(1, false),
                x.sub(x.mean_dim([-1], true)),
                y.sum().mul(2.0),
                y.mean_dim([0, 1, 2], false).add(1.0),
            ]
        }),
        ("var_std", |d| {
            let x = smooth(&[5, 77], d, 19);
            let m = x.mean_dim([-1], true);
            let s = x.std_dim([-1], 1, true);
            vec![
                x.sub(&m).div(&s),
                x.var_dim([0], 0, false).add(1.0),
                x.mul(2.0).std_dim([0, 1], 0, false),
            ]
        }),
        // A prologue reading a transposed view, and a per-row bias broadcast over the rows.
        ("views", |d| {
            let x = smooth(&[64, 48], d, 20);
            let b = smooth(&[10, 1], d, 21);
            let z = smooth(&[10, 300], d, 22);
            vec![
                x.transpose(0, 1).mul(2.0).sum_dim([1], false),
                z.add(&b).sum_dim([-1], true),
                x.transpose(0, 1).narrow(0, 3, 20).mean_dim([0], false),
            ]
        }),
        // Two phases: the exponentials of the deviations from the mean, then their sum.
        ("phases", |d| {
            let x = smooth(&[9, 130], d, 23);
            let e = x.sub(x.mean_dim([-1], true)).exp();
            let s = e.sum_dim([-1], true);
            vec![e.div(&s), s.log()]
        }),
        // Few long rows: the sum is split, the squares are stored in the chunk kernel.
        ("split", |d| {
            let x = smooth(&[3, 200_000], d, 24);
            let sq = x.mul(&x);
            let col = smooth(&[5000, 8], d, 25);
            vec![
                sq.sum_dim([-1], false).mul(3.0),
                sq,
                col.mul(&col).sum_dim([0], false).sqrt(),
            ]
        }),
        // Operands of another dtype, converted in the kernel that reads them broadcast: along
        // the kept dimension, the reduced one and both (`try_copy_for`).
        ("converted_operands", |d| {
            let x = smooth(&[12, 70], d, 26);
            let (col, row) = (
                smooth(&[70], DType::F16, 27),
                smooth(&[12, 1], DType::BF16, 28),
            );
            let one = Tensor::from_slice(&[3i64], []).to(GPU);
            vec![
                x.mul(&col).sum_dim([-1], false),
                x.add(&row).mean_dim([-1], true).mul(&row),
                x.mul(&one).add(&row).max(),
                x.mul(&row).softmax(-1).mul(&col),
            ]
        }),
        // Extrema of split plans, whose chunks no zero may stand in for: all elements positive
        // for the minima, negative for the maxima.
        ("split_extremes", |d| {
            let x = smooth(&[8192, 8], d, 29).add(3.0);
            let y = smooth(&[2, 20_000], d, 30).add(3.0);
            vec![
                x.min().neg(),
                x.neg().max().neg(),
                x.mul(2.0).min(),
                y.min().add(1.0),
                y.neg().max().mul(2.0),
                x.mul(&x).prod_dim(0, false).neg(),
            ]
        }),
        // The split sum of each row broadcast back over it, which no chunk can compute before
        // every chunk is folded: the subtraction must not join the sum's group.
        ("split_broadcast", |d| {
            let x = smooth(&[3, 200_000], d, 31);
            let s = x.mul(&x).sum_dim([-1], true).mul(1e-5);
            vec![x.sub(&s), s]
        }),
        // Programs that differ only in the reduction, over the same tensors.
        ("same_shape_reductions", |d| {
            let (x, y) = (smooth(&[40, 16], d, 32), smooth(&[40, 16], d, 33));
            let p = || x.mul(&y).add(1.0);
            vec![
                p().sum().neg(),
                p().mean().neg(),
                p().prod().neg(),
                p().max().neg(),
                p().min().neg(),
            ]
        }),
        // Programs that differ only in an operand's level: one value per element or per row.
        ("same_program_levels", |d| {
            let x = smooth(&[12, 70], d, 34);
            let (e, r) = (smooth(&[12, 70], d, 35), smooth(&[12, 1], d, 36));
            vec![
                x.mul(&e).sum_dim([-1], false),
                x.mul(&r).sum_dim([-1], false),
            ]
        }),
        // Reductions of one external input, which start a group each: two pairs and then all four
        // meet in one group, and a fifth finds it full. Groups of other dimensions stay apart.
        ("merged_groups", |d| {
            let x = smooth(&[23, 90], d, 37);
            let r = |k: i64| {
                let (a, b) = (x.sum_dim([k], true), x.mean_dim([k], true));
                let (c, e) = (x.var_dim([k], 1, true), x.std_dim([k], 0, true));
                a.add(&b).mul(c.sub(&e))
            };
            let four = r(-1);
            let fifth = x.mul(0.5).sum_dim([-1], true);
            vec![
                four.add(&fifth),
                x.sub(&four),
                x.sub(x.mean_dim([-1], true)).sub(x.mean_dim([0], true)),
            ]
        }),
        ("few_outputs", few_outputs),
        // Before a reduction, F64 roots, divisions and transcendental functions, which it leaves
        // to the store (`costly_f64_values_are_computed_once`), and after one, where they may
        // stay unless another reduction follows. Each value is also an output.
        ("costly", |d| {
            let x = smooth(&[24, 96], d, 110).abs().add(0.25);
            let y = smooth(&[24, 96], d, 111).add(3.0);
            let mut out = Vec::new();
            for f in COSTLY {
                let v = f(&x, &y);
                out.extend([v.mean_dim([-1], true).mul(2.0), v]);
            }
            let (t, g) = (x.tanh(), x.sigmoid());
            out.extend([
                layer_norm(&t, [96], None, None, 1e-5),
                g.std_dim([-1], 1, true).add(1.0),
                x.log().softmax(-1).mul(2.0),
            ]);
            let e = x.sub(x.mean_dim([-1], true)).exp();
            out.extend([e.sum_dim([-1], true).neg(), e]);
            out
        }),
        // What is cheap in F64 too: products, and so squares; and a root of each row's value,
        // which the next reduction doesn't compute again.
        ("cheap", |d| {
            let (x, y) = (smooth(&[24, 96], d, 112), smooth(&[24, 96], d, 113));
            let r = x.mul(&x).mean_dim([-1], true).sqrt();
            vec![
                x.mul(&r).sum_dim([-1], true),
                x.pow(2).mean_dim([-1], true).mul(2.0),
                x.mul(&y).sub(1.0).std_dim([-1], 1, true).add(1.0),
            ]
        }),
        // Ties (the first wins) and NaNs (the first NaN wins).
        ("extremes", |d| {
            let mut v: Vec<f32> = (0..37 * 51).map(|i| ((i * 7919) % 13) as f32).collect();
            let x = Tensor::from_slice(&v, [37, 51]).to(d).to(GPU);
            v[700] = f32::NAN;
            v[900] = f32::NAN;
            let n = Tensor::from_slice(&v, [37, 51]).to(d).to(GPU);
            vec![
                x.neg().max(),
                x.mul(2.0).min(),
                n.add(1.0).max(),
                n.sub(1.0).min(),
            ]
        }),
    ]
}

#[test]
fn reduction_groups_match_jit0() {
    const NAME: &str = "reduction_groups_match_jit0";
    if is_child() {
        for dtype in [DType::F32, DType::F64] {
            for (name, case) in cases() {
                eprintln!("homura-test: case {name}/{dtype}");
                for (k, t) in case(dtype).iter().enumerate() {
                    println!("@@ {name}/{dtype} {k} {:016x}", digest(t));
                }
            }
        }
        eprintln!("homura-test: case end");
        return;
    }
    let (out0, _) = child(NAME, &[("HOMURA_JIT", "0")]);
    let (out1, err1) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
    let (r0, r1) = (results(&out0), results(&out1));
    assert!(!r0.is_empty());
    assert_eq!(r0.len(), r1.len());
    let differ: Vec<String> = r0
        .iter()
        .zip(&r1)
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("jit0 {a} / jit1 {b}"))
        .collect();
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    for (case, closes) in closes_by_case(&err1) {
        if case == "end" {
            continue;
        }
        if case.starts_with("merged_groups") {
            let most = closes.iter().map(|l| {
                let ops = l.split(" reduce ").nth(1).unwrap_or("");
                ["rSum", "rMean", "rVar"]
                    .iter()
                    .map(|r| ops.matches(r).count())
                    .sum::<usize>()
            });
            assert_eq!(most.max(), Some(4), "{case}\n{}", closes.join("\n"));
        }
        assert!(
            closes.iter().any(|l| l.contains(" reduce ")),
            "{case}: no fused reduction\n{}",
            closes.join("\n")
        );
    }
}

/// The elementwise operations of a reduction group before its last reduction, as its log line
/// names them (`Unary#14`), and whether it has a reduction.
fn before_the_last_reduction(close: &str) -> Option<Vec<&str>> {
    let ops = close.split(" reduce ").nth(1)?;
    let ops: Vec<&str> = ops.split(',').map(str::trim).collect();
    let reduction = |o: &str| {
        let kinds = ["rSum", "rMean", "rProd", "rMax", "rMin", "rVar", "Softmax"];
        kinds.iter().any(|k| o.contains(k))
    };
    let last = ops.iter().rposition(|o| reduction(o))?;
    let element = |o: &&str| o.contains('#') && !o.contains(" r") && !o.starts_with('r');
    Some(ops[..last].iter().copied().filter(element).collect())
}

/// Reductions evaluate the element-level operations before them in each of their folds and
/// again where the values are stored. In F64 an operation that takes longer than storing and
/// loading its result is therefore left to the store (R253); in F32 none is.
#[test]
fn costly_f64_values_are_computed_once() {
    const NAME: &str = "costly_f64_values_are_computed_once";
    if is_child() {
        for dtype in [DType::F32, DType::F64] {
            for (name, case) in cases() {
                if ["costly", "cheap", "phases"].contains(&name) {
                    eprintln!("homura-test: case {name}/{dtype}");
                    case(dtype).iter().for_each(|t| drop(bits(t)));
                }
            }
        }
        eprintln!("homura-test: case end");
        return;
    }
    let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
    let by_case = closes_by_case(&err);
    let before = |case: &str| -> Vec<&str> {
        let closes = &by_case[case];
        closes
            .iter()
            .filter_map(|l| before_the_last_reduction(l))
            .flatten()
            .collect()
    };
    for case in ["costly/f64", "phases/f64"] {
        // Differences, sums and nothing else.
        let costly: Vec<&str> = before(case)
            .into_iter()
            .filter(|o| !["Binary#1", "Constant#0", "Cast#0"].contains(o))
            .collect();
        assert!(costly.is_empty(), "{case}: {costly:?}\n{err}");
    }
    assert!(before("costly/f32").len() >= COSTLY.len(), "{err}");
    assert_eq!(before("cheap/f64"), before("cheap/f32"), "{err}");
    assert!(before("cheap/f64").contains(&"Constant#4"), "{err}");
}

/// The chunks of a split reduction against the CPU, whose sums of these values are exact too: the
/// oracle above runs the same plan on both sides.
#[test]
fn few_outputs_match_the_cpu() {
    const NAME: &str = "few_outputs_match_the_cpu";
    if !is_child() {
        for jit in ["0", "1"] {
            child(NAME, &[("HOMURA_JIT", jit)]);
        }
        return;
    }
    let gpu = few_outputs(DType::F64);
    let mut cpu = Vec::new();
    for (k, n) in FEW.into_iter().enumerate() {
        let x = smooth(&[4099, 2 * n], DType::F64, 50 + k as u64).to(homura::Device::Cpu);
        let x = x.reshape([4099, n, 2]).select(2, 1);
        let sq = x.mul(&x);
        cpu.extend([x.sum_dim([0], false), sq.sum_dim([0], false), sq]);
    }
    let x = smooth(&[400, 3, 40], DType::F64, 60).to(homura::Device::Cpu);
    cpu.extend([
        x.sum_dim([0, 2], false),
        x.mul(&x).sum_dim([0, 2], false),
        x.neg().max(),
        x.min(),
    ]);
    assert_eq!(gpu.len(), cpu.len());
    for (k, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        assert_eq!(bits(g), bits(c), "tensor {k}");
    }
    // The reductions with kernels of their own: integers, truth values, and indices, where the
    // first of many equal values wins.
    for n in FEW {
        let i = smooth(&[4099, 2 * n], DType::F64, 80 + n as u64)
            .mul(1024.0)
            .to(DType::I64);
        let run = |i: &Tensor| {
            let i = i.reshape([4099, n, 2]).select(2, 1);
            let max = i.greater(2000i64).to(DType::I64).max_dim(0, false);
            vec![
                i.sum_dim([0], false),
                i.greater(2045i64).any_dim([0], false),
                i.greater(-2047i64).all_dim([0], false),
                max.values,
                max.indices,
            ]
        };
        for (k, (g, c)) in run(&i)
            .iter()
            .zip(&run(&i.to(homura::Device::Cpu)))
            .enumerate()
        {
            assert_eq!(bits(g), bits(c), "{n} columns, integer tensor {k}");
        }
    }
}

/// The chunks of a split sum combine in order: 2^25 and -2^25 cancel before a later chunk adds 1,
/// which would be lost next to either of them in F32. The fused and the precompiled kernels share
/// the code that combines, so comparing them doesn't show its order.
#[test]
fn chunks_combine_in_order() {
    const NAME: &str = "chunks_combine_in_order";
    if !is_child() {
        for jit in ["0", "1"] {
            child(NAME, &[("HOMURA_JIT", jit)]);
        }
        return;
    }
    let big = (1u32 << 25) as f32;
    for n in FEW {
        let mut v = vec![0.0f32; 4099 * n];
        for (row, value) in [(0, big), (100, -big), (4000, 1.0)] {
            v[row * n..(row + 1) * n].fill(value);
        }
        // Every other column, as in `few_outputs`.
        let x = Tensor::from_slice(&v, [4099, n]).to(GPU);
        let x = homura::stack(&[&x, &x], 2).select(2, 1);
        assert_eq!(x.sum_dim([0], false).to_vec::<f32>(), vec![1.0; n]);
        // One column alone is a contiguous row once stored: its lanes split it another way.
        if n > 1 {
            let half = x.mul(0.5).sum_dim([0], false);
            assert_eq!(half.to_vec::<f32>(), vec![0.5; n]);
        }
    }
}

/// Blocks and groups past the last chunk write no partial result. The workspace (16 bytes per
/// output and chunk, rounded up to 512) lies between tensors of its size, which keep their values.
#[test]
fn chunks_stay_inside_the_workspace() {
    const NAME: &str = "chunks_stay_inside_the_workspace";
    if !is_child() {
        for jit in ["0", "1"] {
            child(NAME, &[("HOMURA_JIT", jit)]);
        }
        return;
    }
    type Reduce = fn(&Tensor) -> Tensor;
    let columns = |rows: usize, n: usize, d: DType| {
        let x = smooth(&[rows, 2 * n], d, 90);
        x.reshape([rows, n, 2]).select(2, 1)
    };
    // Chunks have 16 rows, or 4096 elements of a contiguous row. A maximum's partial result (a
    // value and its index) takes all of the 16 bytes.
    let cases: [(Tensor, usize, Reduce); 5] = [
        // 256 chunks, 85 to a block: groups are left over in the last one.
        (columns(4096, 3, DType::F32), 256 * 3, |x| {
            x.max_dim(0, false).values
        }),
        // 256 blocks of one chunk: the dispatch is padded with more.
        (columns(4096, 129, DType::F32), 256 * 129, |x| {
            x.max_dim(0, false).values
        }),
        (columns(4096, 129, DType::F32), 256 * 129, |x| {
            x.max_dim(0, false).indices
        }),
        // The same in fused kernels: 2 chunks in a block for 128, and 256 blocks of one.
        (columns(32, 2, DType::F64), 2 * 2, |x| {
            x.mul(x).sum_dim([0], false)
        }),
        (smooth(&[1 << 20], DType::F32, 91), 256, |x| x.mul(x).max()),
    ];
    for (k, (x, partials, reduce)) in cases.iter().enumerate() {
        GPU.synchronize();
        let ones = vec![1.0f32; (partials * 16).next_multiple_of(512) / 4];
        let blocks: Vec<Tensor> = (0..64)
            .map(|_| Tensor::from_slice(&ones, [ones.len()]).to(GPU))
            .collect();
        // Every other one stays.
        let kept: Vec<Tensor> = blocks.iter().step_by(2).cloned().collect();
        drop(blocks);
        let y = reduce(x);
        GPU.synchronize();
        for (i, b) in kept.iter().enumerate() {
            assert!(b.to_vec::<f32>() == ones, "case {k}, tensor {i}");
        }
        drop(y);
    }
}

/// Whether a reduction is still alive when its group closes decides what is stored, not the
/// values of the operations before it (R248), and never leads to node-by-node submission.
#[test]
fn a_dead_reduction_leaves_the_values_before_it() {
    const NAME: &str = "a_dead_reduction_leaves_the_values_before_it";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        assert!(!err.contains("node by node"), "{err}");
        // The split sum's group is among them.
        assert!(
            err.lines().any(|l| l.contains(" reduce ")
                && l.contains("splits=")
                && !l.contains("splits=1 ")),
            "{err}"
        );
        return;
    }
    type Reduce = fn(&Tensor) -> Tensor;
    let reductions: [(&str, Reduce); 3] = [
        ("sum", |t| t.sum_dim([-1], false).mul(2.0)),
        ("split sum", |t| t.sum_dim([0], false)),
        ("softmax", |t| t.softmax(-1)),
    ];
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let x: Vec<Tensor> = (0..3)
            .map(|k| smooth(&[4096, 32], dtype, 70 + k).mul(1.1).add(0.0))
            .collect();
        x.iter().for_each(|t| drop(bits(t)));
        for (name, reduce) in reductions {
            let run = |keep: bool| {
                let b = x[0].mul(&x[1]).add(&x[2]);
                let mut r = Some(reduce(&b));
                if !keep {
                    r = None;
                }
                let v = bits(&b);
                drop(r);
                v
            };
            assert!(run(true) == run(false), "{name} {dtype}");
        }
    }
}

/// The F32 version of the half precision graphs of `half_graphs`, rounded to `dtype` at its
/// outputs: inputs converted from `dtype`, so that they hold the same values.
fn half_graphs(dtype: DType, f32_oracle: bool) -> Vec<Tensor> {
    let (x, w) = (smooth(&[4, 9, 128], dtype, 30), smooth(&[128], dtype, 31));
    let (s, mask) = (smooth(&[2, 4, 32, 32], dtype, 32), causal_mask(32, dtype));
    let t = smooth(&[8192, 8], dtype, 33).add(3.0);
    let up = |t: &Tensor| {
        if f32_oracle {
            t.to(DType::F32)
        } else {
            t.clone()
        }
    };
    let down = |t: Tensor| t.to(dtype);
    vec![
        down(rms_norm(&up(&x), [128], Some(&up(&w)), Some(1e-6))),
        down(up(&s).mul(0.125).add(up(&mask)).softmax(-1)),
        down(up(&x).mul(up(&x)).sum_dim([-1], false)),
        down(
            up(&x)
                .sub(up(&x).mean_dim([-1], true))
                .exp()
                .mean_dim([-1], false),
        ),
        // Split extrema of values without a zero, alone and after another operation.
        down(up(&t).min().neg()),
        down(up(&t).neg().max().neg()),
    ]
}

#[test]
fn half_reductions_round_only_at_stores_and_casts() {
    const NAME: &str = "half_reductions_round_only_at_stores_and_casts";
    if is_child() {
        for dtype in [DType::F16, DType::BF16] {
            let fused = half_graphs(dtype, false);
            let oracle = half_graphs(dtype, true);
            for (k, (a, b)) in fused.iter().zip(&oracle).enumerate() {
                println!("@@ {dtype} {k} {:016x} {:016x}", digest(a), digest(b));
            }
        }
        return;
    }
    let (out, _) = child(NAME, &[("HOMURA_JIT", "1")]);
    let lines = results(&out);
    assert_eq!(lines.len(), 12, "{out}");
    for l in lines {
        let f: Vec<&str> = l.split(' ').collect();
        assert_eq!(f[2], f[3], "{l}");
    }
}

/// Two batch norms with a ReLU between them, a residual sum and a ReLU (the end of a ResNet's
/// block): the output, the running statistics and the gradients.
fn residual_block(shape: &[usize], d: DType, training: bool, channels_last: bool) -> Vec<Tensor> {
    let param = if d == DType::F64 { d } else { DType::F32 };
    let c = shape[1];
    let place = |t: Tensor| {
        let r = t.num_dims() as i64;
        if !channels_last || r < 3 {
            return t;
        }
        let order: Vec<i64> = [0].into_iter().chain(2..r).chain([1]).collect();
        let back: Vec<i64> = [0, r - 1].into_iter().chain(1..r - 1).collect();
        t.permute(order).contiguous().permute(back)
    };
    let x = leaf(place(smooth(shape, d, 80)));
    let [w1, b1, w2, b2] = [81, 82, 83, 84].map(|s| leaf(smooth(&[c], param, s)));
    let running = [85, 86, 87, 88].map(|s| smooth(&[c], param, s).pow(2).add(0.5));
    let options = BatchNormOptions {
        training,
        ..Default::default()
    };
    let y = batch_norm(
        &x,
        Some(&running[0]),
        Some(&running[1]),
        Some(&w1),
        Some(&b1),
        options,
    );
    let y = batch_norm(
        &y.relu(),
        Some(&running[2]),
        Some(&running[3]),
        Some(&w2),
        Some(&b2),
        options,
    );
    let y = y.add(&x).relu();
    let mut out = grads(&y, &[&x, &w1, &b1, &w2, &b2], &place(smooth(shape, d, 89)));
    out.push(y.detach());
    out.extend(running);
    out
}

#[test]
fn batch_norms_fuse_without_changing_bits() {
    const NAME: &str = "batch_norms_fuse_without_changing_bits";
    // Vectors of a row per 8, 32 and 256 threads, rows too short for them, no rows; plans
    // whose sums split and whose don't.
    let shapes: [&[usize]; 7] = [
        &[4, 8, 14, 14],
        &[2, 16, 56, 56],
        &[3, 5, 7, 7],
        &[32, 200, 3, 3],
        &[2, 3, 2, 2],
        &[64, 6],
        &[2, 7, 129],
    ];
    if is_child() {
        for d in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            for shape in shapes {
                for (training, last) in [(true, false), (true, true), (false, false)] {
                    let out = residual_block(shape, d, training, last);
                    for (k, t) in out.iter().enumerate() {
                        println!("@@ {d} {shape:?} {training} {last} {k} {:016x}", digest(t));
                    }
                }
            }
        }
        return;
    }
    let [out0, out1] = ["0", "1"].map(|jit| child(NAME, &[("HOMURA_JIT", jit)]).0);
    let (r0, r1) = (results(&out0), results(&out1));
    assert_eq!(r0.len(), 4 * shapes.len() * 3 * 10);
    let differ: Vec<_> = r0.iter().zip(&r1).filter(|(a, b)| a != b).collect();
    assert!(r0.len() == r1.len() && differ.is_empty(), "{differ:#?}");
}

/// What a batch norm's output meets in a kernel besides a ReLU and a sum: the parts of a concat,
/// a triangle, a mean, a softmax, a variance, writes in place, a cast. Each case is one kernel
/// with the output's product in it, and has the bits of `HOMURA_JIT=0`.
#[test]
fn batch_norm_outputs_join_every_kind_of_group() {
    const NAME: &str = "batch_norm_outputs_join_every_kind_of_group";
    type Case = (
        &'static str,
        &'static str,
        fn(&Tensor, &Tensor, &Tensor) -> Tensor,
    );
    // Name, what the kernel's description contains, the operation on two outputs and `r`.
    let cases: [Case; 9] = [
        ("concat", "Concat", |a, b, _| {
            homura::concat(&[a.relu(), b.clone()], 1)
        }),
        ("concat last", "Concat", |a, b, _| {
            homura::concat(&[a, b], -1)
        }),
        ("triangle", "Triangle", |a, _, _| a.tril(0)),
        ("mean", "rMean", |a, _, _| a.relu().mean_dim([-2, -1], true)),
        ("softmax", "Softmax", |a, _, _| a.softmax(-1)),
        ("variance", "rVar", |a, _, _| a.var_dim([-2, -1], 1, false)),
        ("in place", "Unary", |a, _, r| {
            a.add_(r).relu_();
            a.clone()
        }),
        ("relu in place", "Unary", |a, _, _| a.relu_().clone()),
        ("cast", "Constant", |a, _, _| a.to(DType::F64).add(1.0)),
    ];
    if is_child() {
        for d in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let param = if d == DType::F64 { d } else { DType::F32 };
            let shape = [3usize, 8, 20, 20];
            let [x, z, r] = [100, 101, 102].map(|s| smooth(&shape, d, s));
            let [w, b, m] = [103, 104, 105].map(|s| smooth(&[8], param, s));
            let v = m.pow(2).add(0.5);
            for (name, _, f) in cases {
                GPU.synchronize();
                eprintln!("homura-test: case {name} {d}");
                let norm = |x: &Tensor| {
                    let options = BatchNormOptions::default();
                    batch_norm(x, Some(&m), Some(&v), Some(&w), Some(&b), options)
                };
                let out = {
                    let (p, q) = (norm(&x), norm(&z));
                    f(&p, &q, &r)
                };
                GPU.synchronize();
                eprintln!("homura-test: case end");
                println!("@@ {name} {d} {:016x}", digest(&out));
            }
        }
        return;
    }
    let (out0, _) = child(NAME, &[("HOMURA_JIT", "0")]);
    let (out1, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
    let (r0, r1) = (results(&out0), results(&out1));
    assert_eq!(r0.len(), 4 * cases.len());
    let differ: Vec<_> = r0.iter().zip(&r1).filter(|(a, b)| a != b).collect();
    assert!(r0.len() == r1.len() && differ.is_empty(), "{differ:#?}");
    let by_case = closes_by_case(&err);
    for d in ["f16", "bf16", "f32", "f64"] {
        for (name, has, _) in cases {
            let closes = &by_case[&format!("{name} {d}")];
            // `Binary#2` is a product.
            let joined = |l: &&String| l.contains("Binary#2,") && l.contains(has);
            assert_eq!(
                closes.iter().filter(joined).count(),
                1,
                "{name} {d}: {closes:#?}"
            );
        }
    }
}

/// A residual block's tail in place takes no memory but the batch norm's output.
#[test]
fn in_place_chains_take_one_tensor() {
    const NAME: &str = "in_place_chains_take_one_tensor";
    if !is_child() {
        child(NAME, &[]);
        return;
    }
    let shape = [8usize, 64, 64, 64];
    let bytes = 4 * shape.iter().product::<usize>() as u64;
    let [x, r] = [110, 111].map(|s| smooth(&shape, DType::F32, s));
    let peak = |in_place: bool| {
        let v = homura::ones_with([64], GPU);
        let m = homura::zeros_with([64], GPU);
        GPU.synchronize();
        GPU.reset_peak_memory_stats();
        let before = GPU.memory_stats().allocated;
        let y = batch_norm(
            &x,
            Some(&m),
            Some(&v),
            None,
            None,
            BatchNormOptions::default(),
        );
        let y = if in_place {
            y.add_(&r).relu_();
            y
        } else {
            y.add(&r).relu()
        };
        GPU.synchronize();
        drop(y);
        GPU.memory_stats().peak - before
    };
    peak(true);
    let (one, three) = (peak(true), peak(false));
    assert!((bytes..bytes + (64 << 10)).contains(&one), "{one}");
    assert!(three >= 3 * bytes, "{three}");
}

/// A sum over the broadcast result of another sum of the same shape: both are cut into chunks, so
/// the second can't share the first one's pass, whose result needs every chunk. (Over columns
/// both also have the same plan; along rows a broadcast source has another.)
#[test]
fn split_sums_of_sums_wait_for_them() {
    let cases: [(&[usize], &[i64]); 2] = [(&[65536, 8], &[0]), (&[16, 8, 64, 64], &[0, 2, 3])];
    for (shape, dims) in cases {
        let x = smooth(shape, DType::F32, 96);
        let first = x.mul(&x).sum_dim(dims.to_vec(), true);
        let second = first.expand(shape.to_vec()).sum_dim(dims.to_vec(), true);
        let (first, second) = (first.to_vec::<f32>(), second.to_vec::<f32>());
        for (a, b) in first.iter().zip(&second) {
            let expected = f64::from(*a) * 65536.0;
            assert!(*a > 0.0, "{first:?}");
            assert!(
                (f64::from(*b) - expected).abs() <= 1e-4 * expected,
                "{shape:?}: {first:?} {second:?}"
            );
        }
    }
}

#[test]
fn batch_norms_take_few_kernels() {
    const NAME: &str = "batch_norms_take_few_kernels";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        let by_case = closes_by_case(&err);
        for d in ["f16", "f32"] {
            // The statistics are a kernel of their own; then x·α + β, the sum and the ReLU.
            let forward = &by_case[&format!("forward {d}")];
            assert_eq!(forward.len(), 1, "{forward:#?}");
            assert!(
                forward[0].contains("rows=") && !forward[0].contains("rows=0"),
                "{forward:#?}"
            );
            // The ReLU's gradient; the sums are a precompiled kernel (faster than with it).
            let backward = &by_case[&format!("backward {d}")];
            assert_eq!(backward.len(), 1, "{backward:#?}");
            assert!(backward[0].contains(" fused "), "{backward:#?}");
        }
        // Two sums per channel of what one product gives, each cut into chunks, in one pass.
        let sums = &by_case["sums"];
        assert_eq!(sums.len(), 1, "{sums:#?}");
        assert_eq!(sums[0].matches("rSum").count(), 2, "{sums:#?}");
        assert!(!sums[0].contains(" splits=1 "), "{sums:#?}");
        // As many counters in one kernel as it has inputs (16).
        assert_eq!(by_case["counters"].len(), 2, "{err}");
        return;
    }
    for d in [DType::F16, DType::F32] {
        let x = leaf(smooth(&[4, 16, 28, 28], d, 90));
        let r = smooth(&[4, 16, 28, 28], d, 91);
        let w = leaf(smooth(&[16], DType::F32, 92));
        let g = smooth(&[4, 16, 28, 28], d, 93);
        let options = BatchNormOptions {
            training: true,
            ..Default::default()
        };
        GPU.synchronize();
        eprintln!("homura-test: case forward {d}");
        let y = batch_norm(&x, None, None, Some(&w), None, options)
            .add(&r)
            .relu();
        GPU.synchronize();
        eprintln!("homura-test: case backward {d}");
        let got = grads(&y, &[&x, &w], &g);
        GPU.synchronize();
        drop(got);
    }
    let x = smooth(&[16, 8, 64, 64], DType::F32, 94);
    let g = smooth(&[16, 8, 64, 64], DType::F32, 95);
    GPU.synchronize();
    eprintln!("homura-test: case sums");
    let y = x.mul(&g);
    let sums = [&y, &y.mul(&x)].map(|t| t.sum_dim([0, 2, 3], false));
    GPU.synchronize();
    drop(sums);
    eprintln!("homura-test: case fills");
    let counters: Vec<Tensor> = (0..20)
        .map(|k| homura::full_with([], k as i64, (DType::I64, GPU)))
        .collect();
    GPU.synchronize();
    eprintln!("homura-test: case counters");
    for c in &counters {
        c.add_(1);
    }
    GPU.synchronize();
    eprintln!("homura-test: case end");
    for (k, c) in counters.iter().enumerate() {
        assert_eq!(c.to_vec::<i64>(), [k as i64 + 1]);
    }
}

#[test]
fn norms_and_attention_take_few_kernels() {
    const NAME: &str = "norms_and_attention_take_few_kernels";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        let by_case = closes_by_case(&err);
        let count = |case: &str| by_case[case].len();
        let reduce = |case: &str| {
            by_case[case]
                .iter()
                .filter(|l| l.contains(" reduce "))
                .count()
        };
        assert_eq!((count("rms"), reduce("rms")), (1, 1), "{err}");
        assert_eq!((count("attention"), reduce("attention")), (2, 1), "{err}");
        for dtype in ["f16", "f32"] {
            let ln = format!("layer_norm {dtype}");
            assert_eq!((count(&ln), reduce(&ln)), (1, 1), "{err}");
        }
        // The input's gradient and the products that the weight's sums, and nothing else.
        assert!(
            by_case["rms_bwd"][0].contains(" stores=2 "),
            "{}",
            by_case["rms_bwd"][0]
        );
        // Two groups, the second (the weight's gradient) of two kernels.
        assert_eq!((count("rms_bwd"), reduce("rms_bwd")), (2, 2), "{err}");
        assert!(
            by_case["rms_bwd"]
                .iter()
                .any(|l| l.contains("splits=") && !l.contains("splits=1 ")),
            "{err}"
        );
        return;
    }
    let x = smooth(&[2, 128, 512], DType::F16, 40);
    let w = smooth(&[512], DType::F16, 41);
    let s = smooth(&[2, 8, 128, 128], DType::F16, 42);
    let g = smooth(&[2, 128, 512], DType::F16, 43);
    // Inputs are uploaded before the first marker.
    drop(bits(&x.add(0.0)));
    eprintln!("homura-test: case rms");
    drop(bits(&rms_norm(&x, [512], Some(&w), Some(1e-6))));
    eprintln!("homura-test: case attention");
    let mask = causal_mask(128, DType::F16);
    drop(bits(&s.mul(0.125).add(&mask).softmax(-1)));
    for dtype in [DType::F16, DType::F32] {
        let x = smooth(&[64, 512], dtype, 44);
        let (w, b) = (smooth(&[512], dtype, 45), smooth(&[512], dtype, 46));
        eprintln!("homura-test: case between");
        drop(bits(&x.add(0.0)));
        eprintln!("homura-test: case layer_norm {dtype}");
        drop(bits(&layer_norm(&x, [512], Some(&w), Some(&b), 1e-5)));
    }
    eprintln!("homura-test: case rms_leaf");
    let (xl, wl) = (leaf(x.clone()), leaf(w.clone()));
    let y = rms_norm(&xl, [512], Some(&wl), Some(1e-6));
    drop(bits(&y));
    eprintln!("homura-test: case rms_bwd");
    for t in grads(&y, &[&xl, &wl], &g) {
        drop(bits(&t));
    }
    eprintln!("homura-test: case end");
}

/// What reads a softmax and another tensor in its order runs with the sum that follows instead of
/// in the softmax's kernel, and a cast of what a split sum adds runs with the reduction that reads
/// it (`worth_joining` in `queue.rs`).
#[test]
fn soft_losses_fuse_with_their_sums() {
    const NAME: &str = "soft_losses_fuse_with_their_sums";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        let by_case = closes_by_case(&err);
        // Whether something runs in the kernel of the case's softmax.
        let softmax = |case: &str| by_case[case].iter().any(|l| l.contains("Softmax"));
        let sum = |case: &str, ops: &str| {
            let n = by_case[case].iter().filter(|l| l.contains(ops)).count();
            assert_eq!(n, 1, "{case}: {ops}\n{err}");
        };
        // A new operand in the softmax's order, whole or broadcast: with the sum.
        for case in ["in order", "broadcast", "strided"] {
            assert!(!softmax(case), "{case}: {err}");
            sum(case, " reduce Binary#2,rSum ");
        }
        // A target in another order than transposed logits is copied into theirs.
        assert!(!softmax("copied target"), "{err}");
        // One in another order, and one the softmax reads itself: with the softmax.
        for case in ["another order", "own input"] {
            assert!(softmax(case), "{case}: {err}");
            sum(case, ",Binary#2 ");
        }
        // F16 backward: the gradient of the product is written in F16 by the kernel of the split
        // sum, and converted by that of the log-softmax's gradient.
        let split: Vec<_> = by_case["training"]
            .iter()
            .filter(|l| l.contains(" reduce ") && !l.contains("splits=1 "))
            .collect();
        assert!(
            split.len() == 1 && split[0].contains("rSum") && !split[0].contains("Cast"),
            "{err}"
        );
        sum("training", " reduce Cast#0,");
        // Other casts stay in the reduction's kernel: of its result, to a narrower dtype, and of
        // elements of a group whose reduction isn't split.
        for case in ["cast sum", "narrowed", "cast centered"] {
            assert_eq!(by_case[case].len(), 1, "{case}: {err}");
        }
        return;
    }
    let d = DType::F32;
    let x = smooth(&[64, 1000], d, 210);
    let p = smooth(&[64, 1000], d, 211);
    let w = smooth(&[1000], d, 212);
    let x4 = smooth(&[16, 21, 512], d, 213);
    let p4 = smooth(&[16, 21, 512], d, 214);
    let q4 = smooth(&[16, 512, 21], d, 215);
    let logits = leaf(smooth(&[64, 1000], DType::F16, 216));
    let target = smooth(&[64, 1000], DType::F16, 217);
    // Inputs are uploaded before the first marker.
    for t in [&x, &p, &w, &x4, &p4, &q4, &logits.detach(), &target] {
        drop(bits(&t.add(0.0)));
    }
    GPU.synchronize();
    let run_all = |case: &str, f: &dyn Fn() -> Vec<Tensor>| {
        eprintln!("homura-test: case {case}");
        let out = f();
        GPU.synchronize();
        eprintln!("homura-test: case between");
        for t in &out {
            drop(bits(t));
        }
    };
    let run = |case: &str, f: &dyn Fn() -> Tensor| run_all(case, &|| vec![f()]);
    run("in order", &|| x.log_softmax(-1).mul(&p).sum());
    run("broadcast", &|| x.log_softmax(-1).mul(&w).sum());
    run("strided", &|| x4.log_softmax(1).mul(&p4).sum());
    run("another order", &|| {
        x4.log_softmax(1).mul(q4.transpose(1, 2)).sum()
    });
    run("own input", &|| x.log_softmax(-1).mul(&x));
    run("copied target", &|| {
        cross_entropy(&q4.transpose(1, 2), &p4, CrossEntropyOptions::default())
    });
    run("training", &|| {
        let options = CrossEntropyOptions {
            label_smoothing: 0.1,
            ..Default::default()
        };
        let loss = cross_entropy(&logits, &target, options);
        grads(&loss, &[&logits], &homura::ones_with([], (DType::F16, GPU))).remove(0)
    });
    let h = logits.detach();
    run("cast sum", &|| h.mul(2.0).sum().to(DType::F32));
    run_all("narrowed", &|| {
        let y = x.mul(2.0);
        vec![y.sum(), y.to(DType::F16)]
    });
    run("cast centered", &|| {
        h.sub(h.mean_dim(-1, true)).to(DType::F32)
    });
}

#[test]
fn one_reduction_program_on_64_sizes_compiles_at_most_8_kernels() {
    const NAME: &str = "one_reduction_program_on_64_sizes_compiles_at_most_8_kernels";
    if !is_child() {
        let dir = format!("{CACHE_DIR}-count-{}", std::process::id());
        let _ = std::fs::remove_dir_all(&dir);
        let (_, err) = child(
            NAME,
            &[
                ("HOMURA_JIT", "1"),
                ("HOMURA_FUSION_LOG", "1"),
                ("HOMURA_JIT_CACHE_DIR", &dir),
            ],
        );
        let _ = std::fs::remove_dir_all(&dir);
        let loads = err
            .lines()
            .filter(|l| l.starts_with("homura: jit hit="))
            .count();
        let reduce = err.lines().filter(|l| l.contains(" reduce ")).count();
        assert_eq!(reduce, 64, "{err}");
        assert!((1..=8).contains(&loads), "{loads} kernel loads\n{err}");
        return;
    }
    for i in 0..64usize {
        let (rows, n) = (1 + 7 * i, 5 + 61 * i);
        let x = smooth(&[rows, n], DType::F32, i as u64);
        let w = smooth(&[n], DType::F32, 100 + i as u64);
        drop(bits(&rms_norm(&x, [n], Some(&w), Some(1e-6))));
    }
}

/// A `full` and a `triu` over the same domain are one fused kernel, with the values of the
/// precompiled `triu`.
#[test]
fn triangle_joins_its_producer() {
    const NAME: &str = "triangle_joins_its_producer";
    if is_child() {
        let role = std::env::var("HOMURA_JIT").unwrap();
        for (n, diagonal) in [(5usize, 0i64), (16, 1), (33, -2), (7, 9)] {
            let a = homura::full_with([3, n, n + 2], 1.5, (DType::F32, GPU));
            let t = a.mul(2.0).triu(diagonal).add(1.0);
            let l = a.tril(diagonal).neg();
            println!("@@ {role} {n} {:016x} {:016x}", digest(&t), digest(&l));
        }
        return;
    }
    let (o0, _) = child(NAME, &[("HOMURA_JIT", "0")]);
    let (o1, e1) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
    let strip = |l: &&str| l.split_once(' ').unwrap().1.to_string();
    let (r0, r1): (Vec<String>, Vec<String>) = (
        results(&o0).iter().map(strip).collect(),
        results(&o1).iter().map(strip).collect(),
    );
    assert_eq!(r0, r1);
    assert!(
        e1.lines()
            .any(|l| l.contains(" fused ") && l.contains("Triangle")),
        "{e1}"
    );
}
