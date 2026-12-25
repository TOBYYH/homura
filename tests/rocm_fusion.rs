//! Elementwise fusion on a ROCm GPU (M5 step 3, `review/M5.md` §21.8).
//!
//! `HOMURA_JIT` is read once per process, so every test runs its checks in a child process of
//! this test binary with the switch it needs (the pattern of `tests/rocm_matmul.rs`), which
//! also keeps the tests meaningful when the whole suite runs with `HOMURA_JIT=0`.
//!
//! - Random programs (`common/fusion_graph.rs`): `HOMURA_JIT=1` gives the bits of
//!   `HOMURA_JIT=0`, which gives the CPU's bits where the program has no transcendental
//!   function; a second `HOMURA_JIT=1` run on two threads with memory statistics queried
//!   between operations gives the same bits again.
//! - F16 / BF16 chains: the fused result is the same graph computed in F32 with a rounding at
//!   every stored output and every cast (§21.2), bit for bit.
//! - Grouping decides F16 rounding and nothing else does: `2048 + 1 - 2048` is 1 inside one
//!   group and 0 once the per-thread limit of open groups closed the first group.
//! - Whether an output is still alive decides whether it is stored and nothing else: a group
//!   never takes more external inputs than a fused kernel has (R244).
//! - One program on 64 sizes compiles at most 4 kernels.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

#[path = "common/fusion_graph.rs"]
mod fusion_graph;

use std::collections::BTreeMap;
use std::process::Command;

use fusion_graph::{Mode, Program, digest, generate, generate_reductions, run};
use homura::{DType, Device, GeluApproximate, Tensor};
use rocm::{GPU, Words, bits, values};

/// The kernel cache of the child processes (kept between runs, so only the first run compiles).
const CACHE_DIR: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/fusion-jit-cache");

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

fn fused_groups(stderr: &str) -> usize {
    stderr
        .lines()
        .filter(|l| l.starts_with("homura: queue close") && l.contains(" fused "))
        .count()
}

// ---------------------------------------------------------------------------------------------
// Random programs.

/// 360 programs on random bits and 160 exact-integer programs (F16 / BF16 lanes), then 160 and
/// 80 with reductions (seeds from 1,000,000 and 2,000,000).
/// `HOMURA_FUSION_TEST_SEEDS=58,1003` restricts them to the given seeds (for debugging);
/// `HOMURA_FUSION_TEST_SCALE=k` runs k times as many (bits seeds from 0, exact from 100000).
fn programs() -> Vec<Program> {
    let scale: u64 = std::env::var("HOMURA_FUSION_TEST_SCALE")
        .ok()
        .map_or(1, |v| v.parse().unwrap());
    let bits = (0..360 * scale).map(|s| generate(s, Mode::Bits));
    let exact_from = if scale == 1 { 1000 } else { 100_000 };
    let exact = (exact_from..exact_from + 160 * scale).map(|s| generate(s, Mode::Exact));
    let only: Option<Vec<u64>> = std::env::var("HOMURA_FUSION_TEST_SEEDS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().parse().unwrap()).collect());
    let red_bits = 1_000_000..1_000_000 + 160 * scale;
    let red_exact = 2_000_000..2_000_000 + 80 * scale;
    bits.chain(exact)
        .chain(red_bits.map(|s| generate_reductions(s, Mode::Bits)))
        .chain(red_exact.map(|s| generate_reductions(s, Mode::Exact)))
        .filter(|p| only.as_ref().is_none_or(|o| o.contains(&p.seed)))
        .collect()
}

/// `seed slot digest` lines of `p` run on `device` (with `HOMURA_FUSION_TEST_VERBOSE` set, the
/// shape and bits of every output are printed too).
fn program_lines(p: &Program, device: Device, observe: impl FnMut(usize)) -> Vec<String> {
    let verbose = std::env::var_os("HOMURA_FUSION_TEST_VERBOSE").is_some();
    run(p, device, observe)
        .iter()
        .map(|(slot, t)| {
            if verbose {
                println!("{} {slot} {:?} {:?}", p.seed, t.shape(), bits(t));
            }
            format!("{} {slot} {:016x}", p.seed, digest(t))
        })
        .collect()
}

fn parse(lines: &[&str], tag: &str) -> BTreeMap<(u64, usize), String> {
    lines
        .iter()
        .filter_map(|l| l.strip_prefix(tag))
        .map(|l| {
            let mut f = l.split(' ');
            let seed: u64 = f.next().unwrap().parse().unwrap();
            let slot: usize = f.next().unwrap().parse().unwrap();
            ((seed, slot), f.next().unwrap().to_string())
        })
        .collect()
}

#[test]
fn random_programs_match_jit0_and_the_cpu() {
    const NAME: &str = "random_programs_match_jit0_and_the_cpu";
    if is_child() {
        let role = std::env::var("HOMURA_FUSION_TEST_ROLE").unwrap();
        let ps = programs();
        match role.as_str() {
            "jit0" | "jit1" => {
                for p in &ps {
                    for l in program_lines(p, GPU, |_| {}) {
                        println!("@@ g {l}");
                    }
                    if role == "jit0" {
                        for l in program_lines(p, Device::Cpu, |_| {}) {
                            println!("@@ c {l}");
                        }
                    }
                }
            }
            // Two threads, each in its own order, querying memory statistics between steps.
            "threads" => {
                let lines: Vec<String> = std::thread::scope(|s| {
                    let handles: Vec<_> = (0..2)
                        .map(|t| {
                            let ps = &ps;
                            s.spawn(move || {
                                let mut w = Words::new(77 + t);
                                let mut out = Vec::new();
                                let order: Vec<&Program> = if t == 0 {
                                    ps.iter().step_by(2).collect()
                                } else {
                                    ps.iter().skip(1).step_by(2).rev().collect()
                                };
                                for p in order {
                                    out.extend(program_lines(p, GPU, |_| match w.next() % 16 {
                                        0 => drop(GPU.memory_stats()),
                                        1 => GPU.reset_peak_memory_stats(),
                                        2 => GPU.empty_cache(),
                                        _ => {}
                                    }));
                                }
                                out
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                });
                for l in lines {
                    println!("@@ g {l}");
                }
            }
            _ => unreachable!(),
        }
        return;
    }
    let (out0, _) = child(
        NAME,
        &[("HOMURA_JIT", "0"), ("HOMURA_FUSION_TEST_ROLE", "jit0")],
    );
    let (out1, err1) = child(
        NAME,
        &[
            ("HOMURA_JIT", "1"),
            ("HOMURA_FUSION_LOG", "1"),
            ("HOMURA_FUSION_TEST_ROLE", "jit1"),
        ],
    );
    let (out2, _) = child(
        NAME,
        &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_TEST_ROLE", "threads")],
    );
    let (r0, r1, r2) = (results(&out0), results(&out1), results(&out2));
    let (gpu0, cpu) = (parse(&r0, "g "), parse(&r0, "c "));
    let (gpu1, gpu2) = (parse(&r1, "g "), parse(&r2, "g "));
    let ps = programs();
    let by_seed: BTreeMap<u64, &Program> = ps.iter().map(|p| (p.seed, p)).collect();
    assert!(!gpu0.is_empty());
    assert_eq!(
        gpu0.keys().collect::<Vec<_>>(),
        gpu1.keys().collect::<Vec<_>>()
    );
    let mut failures = Vec::new();
    for (key, d0) in &gpu0 {
        let p = by_seed[&key.0];
        if gpu1[key] != *d0 {
            failures.push(format!(
                "jit1 != jit0 at seed {} slot {}: {p:?}",
                key.0, key.1
            ));
        }
        if gpu2[key] != gpu1[key] {
            failures.push(format!("threads != jit1 at seed {} slot {}", key.0, key.1));
        }
        let cpu_bitwise = p.mode == Mode::Exact || p.cpu_bitwise;
        if cpu_bitwise && cpu[key] != *d0 {
            failures.push(format!(
                "jit0 != cpu at seed {} slot {}: {p:?}",
                key.0, key.1
            ));
        }
    }
    let fused = fused_groups(&err1);
    let reduced = err1
        .lines()
        .filter(|l| l.starts_with("homura: queue close") && l.contains(" reduce "))
        .count();
    println!(
        "{} programs, {} outputs, {} fused groups, {} reduction groups, {} programs checked against the CPU",
        ps.len(),
        gpu0.len(),
        fused,
        reduced,
        ps.iter()
            .filter(|p| p.mode == Mode::Exact || p.cpu_bitwise)
            .count()
    );
    assert!(
        failures.is_empty(),
        "{} differences, first ones:\n{}",
        failures.len(),
        failures[..failures.len().min(5)].join("\n")
    );
    assert!(fused >= ps.len() / 2, "only {fused} fused groups");
    let with_reductions = ps.iter().filter(|p| p.seed >= 1_000_000).count();
    assert!(
        reduced >= with_reductions / 2,
        "only {reduced} reduction groups"
    );
}

// ---------------------------------------------------------------------------------------------
// F16 / BF16 rounding (§21.2).

fn is_half(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16)
}

/// A cast inside an oracle graph: `t.to(to)` in the half run; in the F32 reference run the
/// same rounding written out (round to the half source dtype, convert, keep halves as F32).
struct Casts {
    reference: bool,
}

impl Casts {
    /// `t` (a value of dtype `half` in the half run) rounded to `half`, as a part of a
    /// `concat` is: nothing to do in the half run, an explicit rounding in the reference.
    fn rounded(&self, t: &Tensor, half: DType) -> Tensor {
        if self.reference {
            t.to(half).to(DType::F32)
        } else {
            t.clone()
        }
    }

    fn cast(&self, t: &Tensor, from: DType, to: DType) -> Tensor {
        if !self.reference {
            assert_eq!(t.dtype(), from);
            return t.to(to);
        }
        let mut r = t.clone();
        if is_half(from) {
            r = r.to(from);
        }
        r = r.to(to);
        if is_half(to) { r.to(DType::F32) } else { r }
    }
}

/// Bits of `t` with NaNs made one value.
fn canonical(t: &Tensor) -> Vec<u64> {
    let d = t.dtype();
    let nan = |b: u64| match d {
        DType::F16 => b & 0x7c00 == 0x7c00 && b & 0x3ff != 0,
        DType::BF16 => b & 0x7f80 == 0x7f80 && b & 0x7f != 0,
        DType::F32 => b & 0x7f80_0000 == 0x7f80_0000 && b & 0x7f_ffff != 0,
        _ => false,
    };
    bits(t)
        .into_iter()
        .map(|b| if nan(b) { u64::MAX } else { b })
        .collect()
}

/// A named unary function.
type Named = (&'static str, fn(&Tensor) -> Tensor);

/// Runs `graph` on `inputs` F16 / BF16 inputs in three layouts (flat with and without a
/// multiple of 4 elements, transposed) and compares with the F32 reference.
fn check_half(what: &str, inputs: usize, graph: impl Fn(&[Tensor], &Casts, DType) -> Vec<Tensor>) {
    for half in [DType::F16, DType::BF16] {
        for (k, shape) in [[4099usize, 1], [1024, 4], [61, 67]]
            .into_iter()
            .enumerate()
        {
            let n = shape[0] * shape[1];
            let cpu: Vec<Tensor> = (0..inputs)
                .map(|i| {
                    let t = values(half, n, 1000 * i as u64 + 7 + k as u64);
                    if k == 2 {
                        t.reshape([shape[1] as i64, shape[0] as i64])
                            .transpose(0, 1)
                    } else {
                        t.reshape([n as i64])
                    }
                })
                .collect();
            let native_in: Vec<Tensor> = cpu.iter().map(|t| to_gpu_view(t, k == 2)).collect();
            let ref_in: Vec<Tensor> = cpu
                .iter()
                .map(|t| to_gpu_view(&t.to(DType::F32), k == 2))
                .collect();
            let native = graph(&native_in, &Casts { reference: false }, half);
            let reference = graph(&ref_in, &Casts { reference: true }, half);
            assert_eq!(native.len(), reference.len());
            for (o, (a, b)) in native.iter().zip(&reference).enumerate() {
                let b = if is_half(a.dtype()) {
                    b.to(a.dtype())
                } else {
                    b.clone()
                };
                assert_eq!(a.dtype(), b.dtype(), "{what} {half} output {o}: dtype");
                let (x, y) = (canonical(a), canonical(&b));
                if let Some(i) = (0..x.len()).find(|&i| x[i] != y[i]) {
                    panic!(
                        "{what} {half} layout {k} output {o}: element {i} fused {:#x}, F32 \
                         reference {:#x} ({} of {} differ)",
                        x[i],
                        y[i],
                        (0..x.len()).filter(|&i| x[i] != y[i]).count(),
                        x.len()
                    );
                }
            }
        }
    }
}

/// `t` (a CPU tensor, possibly a transposed view) on the GPU with the same layout.
fn to_gpu_view(t: &Tensor, transposed: bool) -> Tensor {
    if transposed {
        t.transpose(0, 1).contiguous().to(GPU).transpose(0, 1)
    } else {
        t.to(GPU)
    }
}

#[test]
fn half_chains_round_only_at_stores_and_casts() {
    const NAME: &str = "half_chains_round_only_at_stores_and_casts";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        assert!(
            fused_groups(&err) >= 100,
            "{} fused groups",
            fused_groups(&err)
        );
        return;
    }
    // Every unary function, its unrounded result multiplied and added in the same group.
    let unary: [Named; 18] = [
        ("neg", |t| t.neg()),
        ("abs", |t| t.abs()),
        ("relu", |t| t.relu()),
        ("sign", |t| t.sign()),
        ("exp", |t| t.exp()),
        ("log", |t| t.log()),
        ("sqrt", |t| t.sqrt()),
        ("rsqrt", |t| t.rsqrt()),
        ("reciprocal", |t| t.reciprocal()),
        ("sin", |t| t.sin()),
        ("cos", |t| t.cos()),
        ("erf", |t| t.erf()),
        ("tanh", |t| t.tanh()),
        ("sigmoid", |t| t.sigmoid()),
        ("log_sigmoid", |t| t.log_sigmoid()),
        ("silu", |t| t.silu()),
        ("gelu", |t| t.gelu(GeluApproximate::None)),
        ("gelu_tanh", |t| t.gelu(GeluApproximate::Tanh)),
    ];
    for (name, op) in unary {
        check_half(name, 2, |x, _, _| vec![op(&x[0]).mul(&x[1]).add(&x[0])]);
    }
    // Binary operations, with tensors and with scalars exact in both half dtypes.
    check_half("binary", 3, |x, _, _| {
        vec![
            x[0].add(&x[1]).mul(&x[2]),
            x[0].sub(&x[1]).div(&x[2]),
            x[0].pow(&x[1]).maximum(&x[2]).minimum(&x[0]),
            x[0].mul(0.75).add(-1.5).div(3.0).sub(&x[1]),
            x[0].pow(2.0).mul(&x[1]),
        ]
    });
    // Comparisons, `where` and its constant branches; the bool outputs are stored too.
    check_half("select", 3, |x, _, _| {
        let c = x[0].mul(&x[1]).greater(&x[2]);
        let w = homura::where_(&c, x[0].mul(&x[2]), x[1].sub(&x[0]));
        let m = w.masked_fill(&c.logical_not(), 1.5).mul(&x[2]);
        let k = homura::where_(&x[0].less(0.5), 2.0, x[1].mul(&x[2]));
        vec![c, m, k.add(&x[0]), x[0].clamp(-2.0, 0.5).mul(&x[1])]
    });
    // The fused operations, their results used unrounded.
    check_half("fused", 3, |x, _, _| {
        vec![
            x[0].lerp(&x[1], 0.25).mul(&x[2]),
            x[0].lerp(&x[1], 0.75).mul(&x[2]),
            x[0].addcmul(&x[1], &x[2], 0.5).mul(&x[0]),
            x[0].addcdiv(&x[1], &x[2], -2.0).mul(&x[0]),
        ]
    });
    // Casts round to their source dtype first.
    check_half("casts", 2, |x, c, half| {
        let other = if half == DType::F16 {
            DType::BF16
        } else {
            DType::F16
        };
        let p = x[0].mul(&x[1]);
        let f = c.cast(&p, half, DType::F32);
        let wide = f.mul(c.cast(&x[0], half, DType::F32));
        let back = c.cast(&wide, DType::F32, half).add(&x[1]);
        let cross = c.cast(&p, half, other);
        let cross_back = c.cast(&cross.mul(&cross), other, half).mul(&x[0]);
        let ints = c.cast(&p.mul(64.0), half, DType::I32);
        let from_int = c.cast(&ints, DType::I32, half).mul(&x[1]);
        vec![back, cross_back, ints, from_int]
    });
    // In-place writes join the group (same layout) and keep the value unrounded.
    check_half("in-place", 3, |x, _, _| {
        let y = x[0].mul(&x[1]);
        y.add_(&x[2]);
        y.mul_(0.5);
        y.sub_(&x[0]);
        vec![y.mul(&x[1])]
    });
    // A fill and many stored intermediates (more than eight) still fuse.
    check_half("stores", 2, |x, _, half| {
        let shape = x[0].shape().to_vec();
        let dtype = if x[0].dtype() == DType::F32 {
            DType::F32
        } else {
            half
        };
        let mut t = homura::full_with(shape, 0.5, (dtype, GPU)).mul(&x[0]);
        let mut out = vec![t.clone()];
        for i in 0..11 {
            t = if i % 2 == 0 {
                t.mul(&x[1])
            } else {
                t.add(&x[0])
            };
            out.push(t.clone());
        }
        out
    });
    // A concat rounds its parts (a conversion), with the parts' producers absorbed.
    check_half("concat", 3, |x, c, half| {
        let d = x[0].shape().num_dims() as i64 - 1;
        let n = x[0].shape().as_slice()[d as usize];
        let h = n / 2;
        let x1 = x[0].narrow(d, 0, h);
        let x2 = x[0].narrow(d, h as i64, n - h);
        let rot = homura::concat(
            &[c.rounded(&x2.neg().mul(0.75), half), c.rounded(&x1, half)],
            d,
        );
        let rope = x[0].mul(&x[1]).add(rot.mul(&x[2]));
        let (a, b) = (n / 3, n / 3 + n / 4);
        let three = homura::concat(
            &[
                c.rounded(&x[1].narrow(d, 0, a).exp(), half),
                c.rounded(&x[2].narrow(d, a as i64, b - a), half),
                c.rounded(
                    &x[1]
                        .narrow(d, b as i64, n - b)
                        .mul(x[2].narrow(d, b as i64, n - b)),
                    half,
                ),
            ],
            d,
        );
        vec![rope, three.add(&x[0])]
    });
    // Live and dropped intermediates give the same downstream bits.
    check_half("live", 3, |x, _, _| {
        let t1 = x[0].mul(&x[1]);
        let t2 = t1.add(&x[2]);
        let out = t2.mul(&x[0]);
        vec![out, t1, t2]
    });
    check_half("dropped", 3, |x, _, _| {
        let out = {
            let t1 = x[0].mul(&x[1]);
            let t2 = t1.add(&x[2]);
            t2.mul(&x[0])
        };
        vec![out]
    });
}

// ---------------------------------------------------------------------------------------------
// RoPE in one kernel (§21.5).

#[test]
fn rope_is_one_fused_kernel() {
    const NAME: &str = "rope_is_one_fused_kernel";
    if !is_child() {
        let dump = format!("{CACHE_DIR}-rope-dump-{}", std::process::id());
        let _ = std::fs::remove_dir_all(&dump);
        let (_, err) = child(
            NAME,
            &[
                ("HOMURA_JIT", "1"),
                ("HOMURA_FUSION_LOG", "1"),
                ("HOMURA_JIT_DUMP", &dump),
            ],
        );
        let closes: Vec<&str> = err
            .lines()
            .filter(|l| l.starts_with("homura: queue close"))
            .collect();
        assert_eq!(closes.len(), 2, "{err}");
        for c in closes {
            assert!(c.contains(" fused ") && c.contains("parts=2"), "{c}");
        }
        // A part's inputs are loaded in its own region only: loaded in another part's region,
        // they would read outside the part, before or after its buffer.
        let mut kernels = 0;
        for entry in std::fs::read_dir(&dump).unwrap() {
            let src = std::fs::read_to_string(entry.unwrap().path()).unwrap();
            if !src.contains(" vc;") {
                continue;
            }
            kernels += 1;
            let mut loaded = std::collections::BTreeSet::new();
            for line in src.lines() {
                if let Some(rest) = line.trim_start().strip_prefix("const ")
                    && rest.contains("= g_reg")
                    && let Some(name) = rest.split_whitespace().nth(1)
                    && name.starts_with('x')
                {
                    assert!(loaded.insert(name.to_owned()), "{name} loaded twice\n{src}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dump);
        assert_eq!(kernels, 2, "{err}");
        return;
    }
    // `q * cos + rotate_half(q) * sin` over `[batch, heads, seq, head_dim]`, F32 and F16.
    for dtype in [DType::F32, DType::F16] {
        let q = values(dtype, 2 * 4 * 8 * 16, 1)
            .reshape([2, 4, 8, 16])
            .to(GPU);
        let cos = values(dtype, 8 * 16, 2).reshape([8, 16]).to(GPU);
        let sin = values(dtype, 8 * 16, 3).reshape([8, 16]).to(GPU);
        let x1 = q.narrow(-1, 0, 8);
        let x2 = q.narrow(-1, 8, 8);
        let rot = homura::concat(&[&x2.neg(), &x1], -1);
        let out = q.mul(&cos).add(rot.mul(&sin));
        drop(bits(&out));
    }
}

// ---------------------------------------------------------------------------------------------
// Grouping decides rounding.

fn f16_scalar(v: f64) -> Tensor {
    Tensor::from_slice(&[homura::f16::from_f64(v)], [1]).to(GPU)
}

fn f16_value(t: &Tensor) -> f64 {
    t.to(Device::Cpu).to_vec::<homura::f16>()[0].to_f64()
}

/// `2048 + 1 - 2048` in F16: 1 in one group; 0 when `closers` other open groups made the
/// per-thread limit close the group holding `2048 + 1` (stored as 2048) first.
fn f16_2048(closers: usize) -> f64 {
    let x = f16_scalar(2048.0);
    let t = x.add(1.0);
    let others: Vec<Tensor> = (0..closers)
        .map(|i| f16_scalar(i as f64).add(1.0))
        .collect();
    let r = t.sub(2048.0);
    let v = f16_value(&r);
    drop(others);
    v
}

#[test]
fn f16_rounding_follows_grouping_only() {
    const NAME: &str = "f16_rounding_follows_grouping_only";
    if !is_child() {
        child(NAME, &[("HOMURA_JIT", "1")]);
        return;
    }
    for _ in 0..3 {
        assert_eq!(f16_2048(0), 1.0, "one group");
        assert_eq!(
            f16_2048(3),
            1.0,
            "three other open groups stay below the limit"
        );
        assert_eq!(f16_2048(8), 0.0, "eight other open groups close the first");
    }
    // Another thread recording at the same time has its own groups and limit.
    std::thread::scope(|s| {
        let h = s.spawn(|| (0..50).map(|_| f16_2048(8)).collect::<Vec<_>>());
        for _ in 0..50 {
            assert_eq!(f16_2048(0), 1.0);
        }
        assert!(h.join().unwrap().iter().all(|&v| v == 0.0));
    });
}

// ---------------------------------------------------------------------------------------------
// Liveness decides stores only (R244).

/// `a = x0 + x1 + ... + x15` and `c = a * 0.5` in F16, then `b = a * x16`, a 17th external
/// input; returns `c`. In one fused kernel the additions stay in `f32` and `c` is 2063 / 2
/// rounded once, 1032; node by node every addition rounds 2049 to 2048 and `c` is 1024.
fn f16_sixteen_inputs(keep_b: bool) -> f64 {
    let xs: Vec<Tensor> = (0..17)
        .map(|i| f16_scalar(if i == 0 { 2048.0 } else { 1.0 }))
        .collect();
    let mut a = xs[0].add(&xs[1]);
    for x in &xs[2..16] {
        a = a.add(x);
    }
    let c = a.mul(0.5);
    let b = a.mul(&xs[16]);
    if !keep_b {
        drop(b);
        return f16_value(&c);
    }
    let v = f16_value(&c);
    drop(b);
    v
}

#[test]
fn liveness_never_decides_fusion() {
    const NAME: &str = "liveness_never_decides_fusion";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        // A group never takes more external inputs than a fused kernel has.
        assert!(!err.contains("node by node"), "{err}");
        return;
    }
    // Whether the unrelated `b` is still alive changes which outputs are stored, not `c`.
    assert_eq!(f16_sixteen_inputs(true), 1032.0, "side output kept");
    assert_eq!(f16_sixteen_inputs(false), 1032.0, "side output dropped");
}

// ---------------------------------------------------------------------------------------------
// Conversions in a fused kernel.

/// A conversion rounds once whatever form its code takes: read from memory, from a value that
/// is rounded already, only stored, or stored and read. Every F16 and BF16 value, and F32 and F64
/// values between two of theirs.
#[test]
fn conversions_in_a_kernel_match_the_cpu() {
    const NAME: &str = "conversions_in_a_kernel_match_the_cpu";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        assert!(err.contains(" fused Cast#0"), "{err}");
        return;
    }
    let run = |d: Device| -> Vec<Tensor> {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let f16s: Vec<half::f16> = all.iter().map(|&b| half::f16::from_bits(b)).collect();
        let bf16s: Vec<half::bf16> = all.iter().map(|&b| half::bf16::from_bits(b)).collect();
        // Next to the midpoints of F16 and BF16 values, where rounding to F32 first (of the F64
        // values) or not at all shows.
        let wide: Vec<f64> = (0..8192u32)
            .map(|i| {
                let base = 1.0 + f64::from(i % 1024) / 1024.0;
                let half_ulp = if i % 2 == 0 {
                    1.0 / 2048.0
                } else {
                    1.0 / 256.0
                };
                let off = [0.0, 1e-12, -1e-12, 1e-5][(i / 1024 % 4) as usize];
                base + half_ulp + off
            })
            .collect();
        let narrow: Vec<f32> = wide.iter().map(|&v| v as f32).collect();
        let n = wide.len();
        let mut out = Vec::new();
        for x in [
            Tensor::from_slice(&f16s, [65536]).to(d),
            Tensor::from_slice(&bf16s, [65536]).to(d),
        ] {
            out.push(x.to(DType::F32).mul(1.0));
            out.push(x.to(DType::F64).mul(1.0));
        }
        let (f, w) = (
            Tensor::from_slice(&narrow, [n]).to(d),
            Tensor::from_slice(&wide, [n]).to(d),
        );
        for half in [DType::F16, DType::BF16] {
            out.push(f.mul(1.0).to(half));
            out.push(w.mul(1.0).to(half));
            for s in [&f, &w] {
                let t = s.mul(1.0).to(half);
                let back = t.to(DType::F32).add(0.5);
                out.extend([t, back]);
                // Read by the next conversion only.
                out.push(s.mul(1.0).to(half).to(DType::F64).add(0.5));
            }
        }
        out
    };
    // The values as F64 (exact), every NaN alike.
    let value = |t: &Tensor| -> Vec<u64> {
        let v = t.to(Device::Cpu).to(DType::F64).to_vec::<f64>();
        let bits = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        v.into_iter().map(bits).collect()
    };
    for (k, (g, c)) in run(GPU).iter().zip(&run(Device::Cpu)).enumerate() {
        assert!(value(g) == value(c), "tensor {k} ({})", g.dtype());
    }
}

// ---------------------------------------------------------------------------------------------
// Compile count.

#[test]
fn one_program_on_64_sizes_compiles_at_most_4_kernels() {
    const NAME: &str = "one_program_on_64_sizes_compiles_at_most_4_kernels";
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
        let fused = fused_groups(&err);
        assert_eq!(fused, 64, "{err}");
        assert!((1..=4).contains(&loads), "{loads} kernel loads\n{err}");
        return;
    }
    for i in 0..64usize {
        let n = 13 * i + 1 + (i % 4);
        let x = values(DType::F32, n, i as u64).to(GPU);
        let y = values(DType::F32, n, 100 + i as u64).to(GPU);
        let z = x.mul(&y).add(1.5).tanh().maximum(&x);
        assert_eq!(z.shape().as_slice(), [n]);
        drop(bits(&z));
    }
}

// ---------------------------------------------------------------------------------------------
// Narrow integers.

/// `x + x` then a constant operation on 8- and 16-bit integers, a pattern the device compiler
/// miscompiled on the vector path (two stray bits from the neighbouring lane in I16, §22).
#[test]
fn narrow_integer_chains_match_the_cpu() {
    const NAME: &str = "narrow_integer_chains_match_the_cpu";
    if !is_child() {
        child(NAME, &[("HOMURA_JIT", "1")]);
        return;
    }
    for dtype in [DType::I8, DType::U8, DType::I16, DType::I32] {
        for n in [32usize, 4099] {
            let cpu = values(dtype, n, 11);
            let gpu = cpu.to(GPU);
            let k = if dtype == DType::U8 { 3i64 } else { -8 };
            let (y, c) = {
                let y = gpu.add(&gpu);
                let c = y.maximum(k).minimum(8i64);
                (y, c)
            };
            let y_cpu = cpu.add(&cpu);
            let c_cpu = y_cpu.maximum(k).minimum(8i64);
            assert_eq!(bits(&y), bits(&y_cpu), "{dtype} n={n}: x + x");
            assert_eq!(bits(&c), bits(&c_cpu), "{dtype} n={n}: clamp");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Join and plan edge cases.

/// Finite F32 values: random 32-bit integers, converted.
fn finite(n: usize, seed: u64) -> Tensor {
    values(DType::I32, n, seed).to(DType::F32)
}

/// An F32 result cast to a half in the same kernel rounds twice, to F32 and then to the half, as
/// the two operations on the CPU: the device compiler may not merge the product into the
/// conversion (`f32_to_f16` in `csrc/elem.hpp`). About one product in 16,000 shows the difference.
#[test]
fn f32_results_cast_to_halves_round_twice() {
    let n = 1 << 20;
    // Magnitudes up to 2, so that the results are normal halves.
    let scale = 1.0 / (1u64 << 30) as f64;
    let (x, y) = (finite(n, 71) * scale, finite(n, 72) * scale);
    let (gx, gy) = (x.to(Device::Rocm(0)), y.to(Device::Rocm(0)));
    for to in [DType::F16, DType::BF16] {
        for (what, f) in [
            ("product", (|x, y| x * y) as fn(&Tensor, &Tensor) -> Tensor),
            ("scaled product", |x, y| x * y * 0.75),
            ("sum", |x, y| x + y),
        ] {
            let (cpu, gpu) = (f(&x, &y).to(to), f(&gx, &gy).to(to));
            let differing = canonical(&cpu)
                .iter()
                .zip(&canonical(&gpu))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 0, "{what} to {to}");
        }
    }
}

/// An in-place write through another view of what a group reads closes the group (§21.3,
/// rule 5): fused, thread `(r, c)` would overwrite `a[c, r]` before thread `(c, r)` reads it.
/// In-place writes to the two halves of one buffer join one group and both store: a later write
/// supersedes only the elements it writes.
/// An in-place product that saves its first factor computes into a new tensor and copies it. The
/// other factor, converted from its dtype for the product alone, is released before the copy
/// submits the kernel, which then doesn't store it (R252).
#[test]
fn converted_operands_of_saved_products_are_not_stored() {
    const NAME: &str = "converted_operands_of_saved_products_are_not_stored";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        let closes: Vec<&str> = err
            .lines()
            .filter(|l| l.starts_with("homura: queue close") && l.contains("Cast"))
            .collect();
        assert_eq!(closes.len(), 4, "{err}");
        for c in closes {
            // The product and the factor it overwrites.
            assert!(c.contains(" stores=2 "), "{c}");
        }
        child(NAME, &[("HOMURA_JIT", "0")]);
        return;
    }
    for n in [3usize, 64, 256, 4099] {
        // Small tensors in the blocks around those the conversion can take.
        let blocks: Vec<Tensor> = (0..64)
            .map(|i| Tensor::from_slice(&[i as f32; 4], [4]).to(GPU))
            .collect();
        let kept: Vec<(usize, Tensor)> = blocks
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % 4 != 1)
            .collect();
        let s = f16_scalar(2.0);
        let x = Tensor::from_slice(&vec![1.0f32; n], [n]).to(GPU);
        s.requires_grad_(true);
        x.requires_grad_(true);
        GPU.synchronize();
        let h = x.add(1.0);
        h.mul_(&s);
        GPU.synchronize();
        assert_eq!(h.detach().to_vec::<f32>(), vec![4.0; n]);
        for (i, t) in &kept {
            assert_eq!(t.to_vec::<f32>(), [*i as f32; 4], "n = {n}, tensor {i}");
        }
    }
}

#[test]
fn in_place_writes_through_views_match_the_cpu() {
    const NAME: &str = "in_place_writes_through_views_match_the_cpu";
    if !is_child() {
        child(NAME, &[("HOMURA_JIT", "1")]);
        return;
    }
    const N: usize = 1024;
    let cpu = finite(N * N, 21).reshape([N, N]);
    let gpu = cpu.to(GPU);
    for a in [&cpu, &gpu] {
        let y = a.mul(2.0);
        a.transpose(0, 1).add_(&y);
    }
    assert_eq!(bits(&gpu), bits(&cpu), "a.T += 2 a");

    let (cpu_b, cpu_x) = (finite(2 * N, 22), finite(N, 23));
    let (gpu_b, gpu_x) = (cpu_b.to(GPU), cpu_x.to(GPU));
    for (b, x) in [(&cpu_b, &cpu_x), (&gpu_b, &gpu_x)] {
        let lo = b.narrow(0, 0, N);
        lo.add_(x);
        b.narrow(0, N as i64, N).add_(&lo);
    }
    assert_eq!(bits(&gpu_b), bits(&cpu_b), "halves of one buffer");
}

/// Two concats never share a group (§21.5): `cat(a, b) + cat(c, d)` joins the first concat's
/// group and closes the second, and no group is left to the node-by-node fallback.
#[test]
fn two_concats_never_share_a_group() {
    const NAME: &str = "two_concats_never_share_a_group";
    if !is_child() {
        let (_, err) = child(NAME, &[("HOMURA_JIT", "1"), ("HOMURA_FUSION_LOG", "1")]);
        assert!(!err.contains("node by node"), "{err}");
        assert_eq!(fused_groups(&err), 1, "{err}");
        return;
    }
    let cpu: Vec<Tensor> = (0..4)
        .map(|k| finite(64 * 32, 30 + k).reshape([64, 32]))
        .collect();
    let gpu: Vec<Tensor> = cpu.iter().map(|t| t.to(GPU)).collect();
    let z =
        |t: &[Tensor]| homura::concat(&[&t[0], &t[1]], -1).add(homura::concat(&[&t[2], &t[3]], -1));
    assert_eq!(bits(&z(&gpu)), bits(&z(&cpu)));
}

/// The vector and scalar variants of one program are different kernels (the signature holds
/// `vec4`): the same chain on an input one element off alignment compiles a second kernel.
#[test]
fn vec4_and_scalar_variants_compile_separately() {
    const NAME: &str = "vec4_and_scalar_variants_compile_separately";
    if !is_child() {
        let dir = format!("{CACHE_DIR}-vec4-{}", std::process::id());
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
        assert_eq!(fused_groups(&err), 2, "{err}");
        assert!(
            err.contains("vec4=true") && err.contains("vec4=false"),
            "{err}"
        );
        assert_eq!(loads, 2, "{err}");
        return;
    }
    const N: usize = 4096;
    let x = finite(N + 1, 40).to(GPU);
    let y = finite(N, 41).to(GPU);
    for start in [0, 1] {
        let z = x.narrow(0, start, N).mul(&y).add(1.5);
        drop(bits(&z));
    }
}
