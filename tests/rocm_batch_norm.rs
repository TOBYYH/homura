//! Batch normalization on a ROCm GPU (M4 step 7): the kernels of `csrc/norm.hip` against the
//! composite implementation on the same GPU, bit for bit (review/M4.md, step 7, decision 7-2;
//! the training statistics in the two passes that the composite implementation takes), and
//! against the CPU; the statistics that read the input once (review/M5.md, step 5): the same
//! mean, and a variance as exact as that of two passes; the review's fixed cases; the rules of the running statistics (checks
//! before writing, versions, what each mode saves); empty inputs; the gradients that are and
//! aren't computed; higher orders; the same bits in every run and process.
//!
//! The comparison with the CPU (the BatchNorm class of M4.12, by magnitudes): the two sides
//! differ in the order of the f64 additions, and so in the roundings that follow a sum. With
//! `X = (|x| + |mean|)·invstd`, the condition `K = 1 + mean(|x|)·invstd` of a channel (large when
//! the mean cancels) and `u = u_op + u_flip + n·2⁻⁵³` (the unit roundoff of opmath, that of
//! `param_dtype` when the statistics are rounded to a narrower one, and the sums' error), each
//! element may differ by `ulp_out(|expected|) + 8·u·K·m`, where `m` is the magnitude of the
//! element's computation: `X·|w| + |b|` for the output, `(|g| + Σ|g|/n + X·Σ(|g|·X)/n)·invstd·|w|`
//! for the input's gradient in training, `Σ|g|·X` and `Σ|g|` for the weight's and the bias's,
//! `|m|·mean(|x|) + |1 - m|·|running|` and `|m|·var·K + |1 - m|·|running|` for the running
//! statistics. Evaluation statistics are the same on both sides, so the output and the input's
//! gradient are compared bit for bit there.
#![cfg(feature = "rocm")]

use std::panic::{AssertUnwindSafe, catch_unwind};

#[path = "common/rocm.rs"]
mod rocm;

use homura::autograd::{self, GradOptions};
use homura::nn::functional::{BatchNormOptions, batch_norm};
use homura::{DType, Device, Tensor};
use rocm::{GPU, assert_bitwise, floats, ulp};

unsafe extern "C" {
    fn hmr_test_force_batch_norm_composite(on: i32);
    fn hmr_test_batch_norm_calls(counts: *mut i64);
}

/// Runs `f` with this thread's batch norms forced to the composite implementation, or to the
/// kernels with training statistics in two passes, which must have its bits.
fn with_composite<R>(composite: bool, f: impl FnOnce() -> R) -> R {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_force_batch_norm_composite(if composite { 1 } else { 2 }) };
    let r = catch_unwind(AssertUnwindSafe(f));
    // SAFETY: as above.
    unsafe { hmr_test_force_batch_norm_composite(0) };
    match r {
        Ok(r) => r,
        Err(e) => std::panic::resume_unwind(e),
    }
}

/// The calls of the kernel entries on this thread: stats, eval_stats, apply, backward_reduce,
/// backward_input.
fn calls() -> [i64; 5] {
    let mut c = [0; 5];
    // SAFETY: writes five counts.
    unsafe { hmr_test_batch_norm_calls(c.as_mut_ptr()) };
    c
}

/// The calls since `before`. With fusion, `hmr_batch_norm_apply` (entry 2) reads 0: it may be
/// part of a fused kernel, and the thread that submits the queue calls it, which may be another
/// test's.
fn delta(before: [i64; 5]) -> [i64; 5] {
    let after = calls();
    std::array::from_fn(|i| {
        if i == 2 && fused() {
            0
        } else {
            after[i] - before[i]
        }
    })
}

/// Whether the output is recorded for a fused kernel instead of computed at once.
fn fused() -> bool {
    std::env::var("HOMURA_JIT").as_deref() != Ok("0")
}

fn panic_message(f: impl FnOnce()) -> String {
    let e = catch_unwind(AssertUnwindSafe(f)).expect_err("no panic");
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// The layouts a test gives a tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Contiguous,
    /// Channels last: dimension 1 innermost.
    ChannelsLast,
    /// Every other element of a wider last dimension, at an offset.
    Strided,
    /// One element expanded to the whole shape (the output gradient of `sum`).
    Expanded,
}

/// `t` (on the CPU) on `device` with `layout`, with the same values.
fn place(t: &Tensor, layout: Layout, device: Device) -> Tensor {
    let r = t.num_dims();
    match layout {
        Layout::Contiguous => t.to(device),
        Layout::ChannelsLast if r >= 3 => {
            let mut perm: Vec<i64> = vec![0];
            perm.extend(2..r as i64);
            perm.push(1);
            let mut inverse = vec![0i64; r];
            for (i, &p) in perm.iter().enumerate() {
                inverse[p as usize] = i as i64;
            }
            t.permute(perm).contiguous().to(device).permute(inverse)
        }
        Layout::ChannelsLast | Layout::Strided => {
            let mut shape = t.shape().to_vec();
            let last = shape[r - 1];
            shape[r - 1] = 2 * last + 1;
            let big = homura::zeros_with(shape, (t.dtype(), device));
            let v = big.narrow(r as i64 - 1, 1, last);
            v.copy_(&t.to(device));
            v
        }
        Layout::Expanded => {
            let one = t.reshape([-1]).narrow(0, 0, 1).to(device);
            let ones = vec![1i64; r];
            one.reshape(ones).expand(t.shape())
        }
    }
}

/// A batch norm and its inputs.
#[derive(Clone, Debug)]
struct Case {
    shape: Vec<usize>,
    dtype: DType,
    param: DType,
    weight: bool,
    bias: bool,
    running: bool,
    training: bool,
    momentum: f64,
    eps: f64,
    layout: Layout,
    grad_layout: Layout,
    /// The offset of the inputs' values (their mean cancels when it is large).
    offset: f64,
    seed: u64,
}

impl Case {
    fn new(shape: &[usize], dtype: DType, param: DType, training: bool) -> Case {
        Case {
            shape: shape.to_vec(),
            dtype,
            param,
            weight: true,
            bias: true,
            running: true,
            training,
            momentum: 0.1,
            eps: 1e-5,
            layout: Layout::Contiguous,
            grad_layout: Layout::Contiguous,
            offset: 0.5,
            seed: 1,
        }
    }

    fn options(&self) -> BatchNormOptions {
        BatchNormOptions {
            training: self.training,
            momentum: self.momentum,
            eps: self.eps,
        }
    }
}

/// The CPU inputs of a case: x, weight, bias, running mean and var, output gradient.
struct Inputs {
    x: Tensor,
    w: Tensor,
    b: Tensor,
    rm: Tensor,
    rv: Tensor,
    g: Tensor,
}

/// `n` values uniform in [lo, hi) from `w`, in F64 on the CPU (a generator of the test's own:
/// homura's global one is shared with the tests that run at the same time).
fn uniform(w: &mut rocm::Words, n: usize, lo: f64, hi: f64) -> Tensor {
    let v: Vec<f64> = (0..n)
        .map(|_| lo + (hi - lo) * ((w.next() >> 11) as f64 * 2f64.powi(-53)))
        .collect();
    Tensor::from_slice(&v, [n])
}

fn inputs(c: &Case) -> Inputs {
    let mut w = rocm::Words::new(c.seed);
    let channels = c.shape[1];
    let n: usize = c.shape.iter().product();
    let scale = uniform(&mut w, channels, 0.1, 3.1);
    let mut shape = vec![1i64; c.shape.len()];
    shape[1] = -1;
    let x = uniform(&mut w, n, -1.7, 1.7)
        .reshape(c.shape.clone())
        .mul(scale.reshape(shape.clone()))
        .add(c.offset)
        .to(c.dtype);
    Inputs {
        x,
        w: uniform(&mut w, channels, -1.5, 1.5).to(c.param),
        b: uniform(&mut w, channels, -1.5, 1.5).to(c.param),
        rm: uniform(&mut w, channels, -0.5, 0.5).to(c.param),
        rv: uniform(&mut w, channels, 0.5, 1.5).to(c.param),
        g: uniform(&mut w, n, -1.7, 1.7)
            .reshape(c.shape.clone())
            .to(c.dtype),
    }
}

/// What a case computes: the output, the running statistics after it, and the gradients of x,
/// weight and bias (those that are given).
struct Outcome {
    out: Tensor,
    running: Option<(Tensor, Tensor)>,
    grads: Vec<Tensor>,
}

fn run(c: &Case, inp: &Inputs, device: Device, create_graph: bool) -> Outcome {
    let x = place(&inp.x, c.layout, device);
    x.requires_grad_(true);
    let param = |t: &Tensor| {
        let t = t.to(device);
        t.requires_grad_(true);
        t
    };
    let w = c.weight.then(|| param(&inp.w));
    let b = c.bias.then(|| param(&inp.b));
    let running = c.running.then(|| (inp.rm.to(device), inp.rv.to(device)));
    let out = batch_norm(
        &x,
        running.as_ref().map(|r| &r.0),
        running.as_ref().map(|r| &r.1),
        w.as_ref(),
        b.as_ref(),
        c.options(),
    );
    let mut wrt = vec![&x];
    wrt.extend(w.iter());
    wrt.extend(b.iter());
    let g = place(&inp.g, c.grad_layout, device);
    let grads = autograd::grad(
        &[&out],
        &wrt,
        GradOptions {
            grad_outputs: vec![Some(g)],
            create_graph,
            ..Default::default()
        },
    );
    Outcome {
        out: out.detach(),
        running,
        grads: grads.into_iter().map(|g| g.unwrap().detach()).collect(),
    }
}

#[track_caller]
fn assert_outcomes_bitwise(a: &Outcome, b: &Outcome, what: &str) {
    assert_bitwise(&a.out, &b.out, &format!("{what}: output"));
    if let (Some(ra), Some(rb)) = (&a.running, &b.running) {
        assert_bitwise(&ra.0, &rb.0, &format!("{what}: running mean"));
        assert_bitwise(&ra.1, &rb.1, &format!("{what}: running var"));
    }
    for (i, (ga, gb)) in a.grads.iter().zip(&b.grads).enumerate() {
        assert_bitwise(ga, gb, &format!("{what}: gradient {i}"));
    }
}

/// Runs `c` on the GPU with the kernels and with the composite implementation and asserts the
/// same bits; returns the kernels' outcome.
#[track_caller]
fn check_against_composite(c: &Case) -> Outcome {
    let inp = inputs(c);
    let before = calls();
    let kernels = with_composite(false, || run(c, &inp, GPU, false));
    let ran = delta(before);
    assert!(
        ran[0] + ran[1] > 0 && (ran[2] > 0 || fused()),
        "{c:?}: the forward kernels didn't run: {ran:?}"
    );
    let composite = with_composite(true, || {
        let before = calls();
        let r = run(c, &inp, GPU, false);
        assert_eq!(delta(before), [0; 5], "{c:?}: kernels ran while forced off");
        r
    });
    assert_outcomes_bitwise(&kernels, &composite, &format!("{c:?}"));
    kernels
}

/// The dtype pairs (input, parameters) of a batch norm.
const PAIRS: [(DType, DType); 6] = [
    (DType::F64, DType::F64),
    (DType::F32, DType::F32),
    (DType::F16, DType::F16),
    (DType::F16, DType::F32),
    (DType::BF16, DType::BF16),
    (DType::BF16, DType::F32),
];

#[test]
fn kernels_give_the_bits_of_the_composite_implementation() {
    // Plans without chunks (one kernel for the statistics) and with them (two reductions), the
    // groups of 1, 32 and 256 lanes, ranks 2 to 5.
    let shapes: [&[usize]; 7] = [
        &[4, 3, 5, 7],
        &[32, 4, 16, 16],
        &[8, 16],
        &[2, 3, 4, 5, 6],
        &[64, 2, 7],
        &[3, 70, 2, 2],
        &[2, 5, 300],
    ];
    let layouts = [
        Layout::Contiguous,
        Layout::ChannelsLast,
        Layout::Strided,
        Layout::Expanded,
    ];
    let mut k = 0;
    for (dtype, param) in PAIRS {
        for shape in shapes {
            for training in [true, false] {
                let mut c = Case::new(shape, dtype, param, training);
                c.weight = k % 3 != 1;
                c.bias = k % 3 != 2;
                c.running = !training || k % 4 != 3;
                c.layout = layouts[k % 3];
                c.grad_layout = layouts[(k / 3) % 4];
                c.offset = if k % 5 == 0 { 40.0 } else { 0.5 };
                c.seed = k as u64;
                check_against_composite(&c);
                k += 1;
            }
        }
    }
}

/// The largest |mean| per channel and the magnitudes of the comparison with the CPU (see the
/// module's documentation), in F64 on the CPU.
struct Magnitudes {
    out: Tensor,
    grad_x: Tensor,
    grad_w: Tensor,
    grad_b: Tensor,
    running: (Tensor, Tensor),
    /// `u·K` per channel ([1, C, 1, ...]).
    factor: Tensor,
    n: usize,
}

fn magnitudes(c: &Case, inp: &Inputs) -> Magnitudes {
    let x = inp.x.to(DType::F64);
    let dims = x.num_dims();
    let axes: Vec<i64> = std::iter::once(0).chain(2..dims as i64).collect();
    let n = x.shape()[0] * x.shape()[2..].iter().product::<usize>();
    let mut cs = vec![1i64; dims];
    cs[1] = -1;
    let ch = |t: &Tensor| t.to(DType::F64).reshape(cs.clone());
    let (mean, var) = if c.training {
        (
            x.mean_dim(axes.clone(), true),
            x.var_dim(axes.clone(), 0, true),
        )
    } else {
        (ch(&inp.rm), ch(&inp.rv))
    };
    let invstd = var.add(c.eps).sqrt().reciprocal();
    let w = if c.weight {
        ch(&inp.w).abs()
    } else {
        ch(&homura::ones([x.shape()[1]]))
    };
    let big_x = x.abs().add(mean.abs()).mul(&invstd);
    let mut out = big_x.mul(&w);
    if c.bias {
        out = out.add(ch(&inp.b).abs());
    }
    let g = inp.g.to(DType::F64).abs();
    let sum = g.sum_dim(axes.clone(), true);
    let dotp = g.mul(&big_x).sum_dim(axes.clone(), true);
    let grad_x = if c.training {
        g.add(sum.div(n as f64))
            .add(big_x.mul(dotp.div(n as f64)))
            .mul(&invstd)
    } else {
        g.mul(&invstd)
    }
    .mul(&w);
    let u_op = rocm::unit_roundoff(c.dtype);
    let opmath = if c.dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let flip = if c.param != opmath && c.training {
        match c.param {
            DType::F16 => 2f64.powi(-11),
            _ => 2f64.powi(-8),
        }
    } else {
        0.0
    };
    let mean_abs = x.abs().mean_dim(axes.clone(), true);
    let k = mean_abs.mul(&invstd).add(1.0);
    let u = u_op + flip + n as f64 * 2f64.powi(-53);
    let factor = k.mul(u);
    let m = c.momentum.abs();
    let rest = (1.0 - c.momentum).abs();
    let flat = |t: Tensor| t.reshape([-1]);
    let unbiased = x.var_dim(axes.clone(), 1, true);
    let running = (
        flat(mean_abs.mul(m)).add(inp.rm.to(DType::F64).abs().mul(rest)),
        flat(unbiased.mul(&k).mul(m)).add(inp.rv.to(DType::F64).abs().mul(rest)),
    );
    Magnitudes {
        out,
        grad_x,
        grad_w: flat(dotp),
        grad_b: flat(sum),
        running,
        factor,
        n,
    }
}

/// Asserts `|gpu - cpu| <= ulp(|cpu|) + 8·factor·m` elementwise (non-finite values must match).
#[track_caller]
fn assert_close(gpu: &Tensor, cpu: &Tensor, m: &Tensor, factor: &Tensor, what: &str) {
    assert_eq!(gpu.device(), GPU, "{what}: device");
    assert_eq!(gpu.shape(), cpu.shape(), "{what}: shape");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}: dtype");
    let dtype = cpu.dtype();
    let allowed = m.mul(factor.expand_as(m)).mul(8.0).reshape([-1]);
    let (g, e, a) = (floats(gpu), floats(cpu), floats(&allowed));
    for i in 0..g.len() {
        if !e[i].is_finite() || !g[i].is_finite() {
            assert!(
                (g[i].is_nan() && e[i].is_nan()) || g[i] == e[i],
                "{what}: element {i}: gpu {:e}, cpu {:e}",
                g[i],
                e[i]
            );
            continue;
        }
        let limit = ulp(dtype, e[i]) + a[i];
        assert!(
            (g[i] - e[i]).abs() <= limit,
            "{what}: element {i}: gpu {:e}, cpu {:e}, allowed {limit:e}",
            g[i],
            e[i]
        );
    }
}

/// Runs `c` on the GPU (kernels) and the CPU and compares them within the bound.
#[track_caller]
fn check_against_cpu(c: &Case) {
    let inp = inputs(c);
    let gpu = run(c, &inp, GPU, false);
    let cpu = run(c, &inp, Device::Cpu, false);
    let m = magnitudes(c, &inp);
    let what = format!("{c:?}");
    let one = homura::ones([1]).to(DType::F64);
    if c.training {
        assert_close(
            &gpu.out,
            &cpu.out,
            &m.out,
            &m.factor,
            &format!("{what}: output"),
        );
        assert_close(
            &gpu.grads[0],
            &cpu.grads[0],
            &m.grad_x,
            &m.factor,
            &format!("{what}: gx"),
        );
    } else {
        assert_bitwise(&gpu.out, &cpu.out, &format!("{what}: output"));
        assert_bitwise(&gpu.grads[0], &cpu.grads[0], &format!("{what}: gx"));
    }
    let flat_factor = m.factor.reshape([-1]);
    let mut i = 1;
    if c.weight {
        let what = format!("{what}: gw");
        assert_close(&gpu.grads[i], &cpu.grads[i], &m.grad_w, &flat_factor, &what);
        i += 1;
    }
    if c.bias {
        let f = one.mul(m.n as f64 * 2f64.powi(-53) + rocm::unit_roundoff(c.dtype));
        let what = format!("{what}: gb");
        assert_close(&gpu.grads[i], &cpu.grads[i], &m.grad_b, &f, &what);
    }
    if let (Some(rg), Some(rc)) = (&gpu.running, &cpu.running) {
        if c.training {
            let u_c = 2f64.powi(if c.param == DType::F64 { -53 } else { -24 });
            let f = flat_factor.add(u_c);
            assert_close(
                &rg.0,
                &rc.0,
                &m.running.0,
                &f,
                &format!("{what}: running mean"),
            );
            assert_close(
                &rg.1,
                &rc.1,
                &m.running.1,
                &f,
                &format!("{what}: running var"),
            );
        } else {
            assert_bitwise(&rg.0, &rc.0, &format!("{what}: running mean"));
            assert_bitwise(&rg.1, &rc.1, &format!("{what}: running var"));
        }
    }
}

#[test]
fn kernels_match_the_cpu() {
    let shapes: [&[usize]; 5] = [
        &[4, 3, 5, 7],
        &[32, 4, 16, 16],
        &[8, 16],
        &[2, 3, 4, 5, 6],
        &[3, 70, 2, 2],
    ];
    let mut k = 0;
    for (dtype, param) in PAIRS {
        for shape in shapes {
            for training in [true, false] {
                let mut c = Case::new(shape, dtype, param, training);
                c.weight = k % 3 != 1;
                c.bias = k % 3 != 2;
                c.momentum = [0.1, -1.0, 0.9, 1.5][k % 4];
                c.offset = [0.5, 40.0, -3.0][k % 3];
                c.layout = [Layout::Contiguous, Layout::ChannelsLast, Layout::Strided][k % 3];
                c.seed = 100 + k as u64;
                check_against_cpu(&c);
                k += 1;
            }
        }
    }
}

/// `values` (rows of channel 0 of a [n, 1] input) on `device` as `dtype`.
fn column(values: &[f64], dtype: DType, device: Device) -> Tensor {
    Tensor::from_slice(values, [values.len(), 1]).to((dtype, device))
}

#[test]
fn the_statistics_round_to_the_parameters_dtype() {
    // The review's example (round 115): half precision statistics give [0, 0, 2.12109375], F32
    // parameters [-0.70751953125, -0.70751953125, 1.4140625].
    for (param, expected) in [
        (DType::F16, [0.0, 0.0, 2.12109375]),
        (DType::F32, [-0.70751953125, -0.70751953125, 1.4140625]),
    ] {
        let x = column(&[1000.0, 1000.0, 1000.5], DType::F16, GPU);
        let w = homura::ones([1]).to((param, GPU));
        let options = BatchNormOptions {
            training: true,
            ..Default::default()
        };
        let y = batch_norm(&x, None, None, Some(&w), None, options);
        assert_eq!(floats(&y), expected, "{param}");
    }
}

#[test]
fn the_evaluation_probe_keeps_the_weight_gradient_zero() {
    // Review round 115: x = 1e-20, g = 1e-30, running var 1e-40, eps 0. (x - mean)·g underflows
    // in F32, so the weight's gradient is 0; normalizing first would give 1e-30.
    let x = column(&[1e-20, 1e-20], DType::F32, GPU);
    x.requires_grad_(true);
    let w = homura::ones([1]).to(GPU);
    w.requires_grad_(true);
    let (rm, rv) = (
        homura::zeros([1]).to(GPU),
        homura::full([1], 1e-40f32).to(GPU),
    );
    let options = BatchNormOptions {
        eps: 0.0,
        ..Default::default()
    };
    let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), None, options);
    let g = column(&[1e-30, 1e-30], DType::F32, GPU);
    let before = calls();
    let grads = autograd::grad(
        &[&y],
        &[&w],
        GradOptions {
            grad_outputs: vec![Some(g)],
            ..Default::default()
        },
    );
    assert_eq!(delta(before)[3], 1, "the kernels computed it");
    assert_eq!(floats(grads[0].as_ref().unwrap()), [0.0]);
}

#[test]
fn fixed_cases_give_the_bits_of_the_composite_implementation() {
    // Large intermediates that cancel in the output (|x·alpha| and |beta| far above |y|).
    let mut c = Case::new(&[16, 3, 4, 4], DType::F32, DType::F32, true);
    c.offset = 1e6;
    check_against_composite(&c);
    check_against_cpu(&c);
    // F64 with the review's negative momentum (round 116): [2^54, 1, -2^54].
    for device_check in [true, false] {
        let x = column(&[2f64.powi(54), 1.0, -2f64.powi(54)], DType::F64, GPU);
        let (rm, rv) = (
            homura::zeros([1]).to((DType::F64, GPU)),
            homura::ones([1]).to((DType::F64, GPU)),
        );
        let options = BatchNormOptions {
            training: true,
            momentum: -1.0,
            ..Default::default()
        };
        with_composite(!device_check, || {
            batch_norm(&x, Some(&rm), Some(&rv), None, None, options);
        });
        let cpu_x = x.to(Device::Cpu);
        let (crm, crv) = (
            homura::zeros([1]).to(DType::F64),
            homura::ones([1]).to(DType::F64),
        );
        batch_norm(&cpu_x, Some(&crm), Some(&crv), None, None, options);
        // The CPU's order gives 0; so does the GPU's for three elements.
        assert_eq!(floats(&rm), floats(&crm));
        let _ = crv;
    }
    // Statistics close to the rounding of F16 parameters: many seeds of a small half input,
    // whose mean and invstd fall near F16 midpoints for some of them.
    for seed in 0..40 {
        let mut c = Case::new(&[6, 2, 3], DType::F16, DType::F16, true);
        c.seed = 1000 + seed;
        c.offset = 7.0;
        check_against_composite(&c);
        check_against_create_graph(&c);
    }
}

/// The statistics that read the input once: the mean of two passes bit for bit, and a variance
/// within a few roundings of the exact one also where the mean is large, some elements are far
/// from the others (the shift's samples among them) or all are equal; special values give what
/// two passes give. F64 inputs always take two passes.
#[test]
fn statistics_of_one_pass_keep_the_mean_and_the_precision() {
    // `kAt` of csrc/norm.hip.
    const SHIFT_SAMPLES: [usize; 8] = [20251, 60755, 35722, 10690, 51193, 26161, 1128, 41632];
    // Plans without chunks and with them (the last one of a single element for 290), groups of 1,
    // 32 and 256 lanes, few elements.
    let shapes: [&[usize]; 8] = [
        &[2, 3],
        &[64, 6],
        &[290, 6],
        &[4, 5, 14, 14],
        &[2, 3, 100, 100],
        &[32, 16, 16, 16],
        &[8, 600, 7, 7],
        &[5, 2, 300],
    ];
    let kinds = [
        "plain",
        "large mean",
        "relu",
        "outliers",
        "equal",
        "special",
        "sampled outliers",
    ];
    for (dtype, param) in PAIRS {
        for (k, shape) in shapes.iter().enumerate() {
            for kind in kinds {
                let mut w = rocm::Words::new(9000 + k as u64);
                let (n, c) = (shape.iter().product::<usize>(), shape[1]);
                let per_channel = n / c;
                let x = uniform(&mut w, n, -1.5, 1.5);
                let x = match kind {
                    "large mean" => x.mul(0.25).add(1000.0),
                    "relu" => x.relu(),
                    "equal" => homura::full_with([n], 1.7, DType::F64),
                    _ => x,
                };
                let mut v = x.to_vec::<f64>();
                match kind {
                    // The first and the last element of every image.
                    "outliers" => {
                        let inner = per_channel / shape[0];
                        for image in v.chunks_mut(inner) {
                            image[0] = 900.0;
                            image[inner - 1] = -900.0;
                        }
                    }
                    // The eight elements from which the pass takes its shift (csrc/norm.hip).
                    "sampled outliers" => {
                        let inner = per_channel / shape[0];
                        for o in 0..c {
                            for at in SHIFT_SAMPLES {
                                let j = ((per_channel >> 16) * at)
                                    + (((per_channel & 65535) * at) >> 16);
                                v[(j / inner * c + o) * inner + j % inner] = 100.0;
                            }
                        }
                    }
                    "special" => v[n / 2] = [f64::NAN, f64::INFINITY][k % 2],
                    _ => {}
                }
                let x = Tensor::from_slice(&v, shape.to_vec()).to(dtype);
                let stats = |two_passes: bool| {
                    let run = || {
                        // Momentum 1: the batch's statistics.
                        let (rm, rv) = (
                            homura::zeros([c]).to((param, GPU)),
                            homura::ones([c]).to((param, GPU)),
                        );
                        let options = BatchNormOptions {
                            training: true,
                            momentum: 1.0,
                            ..Default::default()
                        };
                        batch_norm(&x.to(GPU), Some(&rm), Some(&rv), None, None, options);
                        (rm, rv)
                    };
                    if two_passes {
                        with_composite(false, run)
                    } else {
                        run()
                    }
                };
                let what = format!("{dtype} {param} {shape:?} {kind}");
                let ((m1, v1), (m2, v2)) = (stats(false), stats(true));
                assert_bitwise(&m1, &m2, &format!("{what}: mean"));
                if dtype == DType::F64 {
                    assert_bitwise(&v1, &v2, &format!("{what}: variance"));
                    continue;
                }
                // The exact variance of the elements as stored.
                let exact = x.to(DType::F64);
                let mut kept: Vec<i64> = (0..shape.len() as i64).collect();
                kept.remove(1);
                let exact = floats(&exact.var_dim(kept, 1, false));
                for (o, ((one, two), e)) in
                    floats(&v1).iter().zip(floats(&v2)).zip(&exact).enumerate()
                {
                    let what =
                        format!("{what}, channel {o}: {one:e}, two passes {two:e}, exact {e:e}");
                    if !e.is_finite() {
                        assert!(one.is_nan() && two.is_nan(), "{what}");
                    } else if kind == "equal" {
                        assert_eq!(*one, 0.0, "{what}");
                    } else {
                        let bound = 40.0 * rocm::unit_roundoff(DType::F32) * e + ulp(param, *e);
                        assert!((one - e).abs() <= bound, "{what}");
                    }
                }
            }
        }
    }
}

/// Channels of one value but for some of the elements the shift comes from: with any number of
/// them the variance keeps its digits (it was 0 or infinite with three to five; review/M5.md,
/// R262), also next to channels without outliers, which share the blocks.
#[test]
fn outliers_that_the_shift_is_taken_from_keep_the_precision() {
    const SHIFT_SAMPLES: [usize; 8] = [20251, 60755, 35722, 10690, 51193, 26161, 1128, 41632];
    let options = BatchNormOptions {
        training: true,
        momentum: 1.0,
        ..Default::default()
    };
    // (images, channels, elements of an image): chunks and none; one, 8 and 256 groups a block.
    for (images, c, inner) in [(1, 2, 65536), (256, 2, 12544), (64, 40, 49), (300, 300, 1)] {
        let n = images * inner;
        for (rest, amp) in [(0.0f32, 12.345f32), (3.3, 1.23), (0.0, 1e4), (-7.0, 1e17)] {
            for outliers in 1..=8 {
                let mut v = vec![rest; n * c];
                for at in &SHIFT_SAMPLES[..outliers] {
                    let j = ((n >> 16) * at) + (((n & 65535) * at) >> 16);
                    for o in (0..c).step_by(2) {
                        v[(j / inner * c + o) * inner + j % inner] = amp;
                    }
                }
                let x = Tensor::from_slice(&v, [images, c, inner]).to(GPU);
                let (rm, rv) = (homura::zeros([c]).to(GPU), homura::ones([c]).to(GPU));
                batch_norm(&x, Some(&rm), Some(&rv), None, None, options);
                let (k, m) = (outliers as f64, n as f64);
                let exact = (amp as f64 - rest as f64).powi(2) * k * (1.0 - k / m) / (m - 1.0);
                for (o, found) in floats(&rv).into_iter().enumerate() {
                    let what = format!("{images}x{c}x{inner} {rest} {amp} {outliers}, channel {o}");
                    if o % 2 == 1 {
                        assert_eq!(found, 0.0, "{what}");
                    } else {
                        assert!(
                            (found / exact - 1.0).abs() <= 40.0 * rocm::unit_roundoff(DType::F32),
                            "{what}: {found:e}, exact {exact:e}"
                        );
                    }
                }
            }
        }
    }
}

/// Squares of the differences from the shift whose sum is beyond F32, where those of the
/// deviations from the mean aren't: the elements the shift comes from are 0, the others `v`, so
/// that Σd² = 8 v² overflows, but neither (Σd)² / n = 4 v² nor the 4 v² that remain. (More elements
/// would make chunks.)
#[test]
fn squares_that_overflow_only_before_the_shift_moves() {
    const SHIFT_SAMPLES: [usize; 8] = [20251, 60755, 35722, 10690, 51193, 26161, 1128, 41632];
    let v = 7.75e18f32;
    let mut values = [v; 16];
    for at in SHIFT_SAMPLES {
        values[(16 * at) >> 16] = 0.0;
    }
    assert_eq!(values.iter().filter(|&&x| x == 0.0).count(), 8);
    let x = Tensor::from_slice(&values, [16, 1]).to(GPU);
    let (rm, rv) = (homura::zeros([1]).to(GPU), homura::ones([1]).to(GPU));
    let options = BatchNormOptions {
        training: true,
        momentum: 1.0,
        ..Default::default()
    };
    batch_norm(&x, Some(&rm), Some(&rv), None, None, options);
    let exact = 4.0 * (v as f64).powi(2) / 15.0;
    let found = floats(&rv)[0];
    let bound = 40.0 * rocm::unit_roundoff(DType::F32);
    assert!(
        (found / exact - 1.0).abs() <= bound,
        "{found:e}, exact {exact:e}"
    );
}

#[test]
fn a_channel_of_more_than_2_24_elements() {
    // n converts to F32 with rounding past 2^24 (`var_sum / n`, `sum / n`).
    let n = (1 << 24) + 3;
    let mut c = Case::new(&[n, 1], DType::F32, DType::F32, true);
    c.offset = 2.0;
    check_against_composite(&c);
}

/// Asserts that the gradients without `create_graph` (the kernels, with the saved statistics)
/// have the bits of those with it (the composite implementation computing the statistics
/// again), whether the forward pass read the input once or twice.
#[track_caller]
fn check_against_create_graph(c: &Case) {
    let inp = inputs(c);
    for two_passes in [false, true] {
        let [kernels, recorded] = [false, true].map(|graph| {
            let run = || run(c, &inp, GPU, graph);
            if two_passes {
                with_composite(false, run)
            } else {
                run()
            }
        });
        for (i, (a, b)) in kernels.grads.iter().zip(&recorded.grads).enumerate() {
            let what = format!("{c:?}: gradient {i} with create_graph, two passes {two_passes}");
            assert_bitwise(a, b, &what);
        }
    }
}

#[test]
fn saved_statistics_have_the_bits_of_computing_them_again() {
    for (k, (dtype, param)) in PAIRS.into_iter().enumerate() {
        for shape in [&[4usize, 3, 5, 7][..], &[32, 4, 16, 16], &[2, 5, 300]] {
            let mut c = Case::new(shape, dtype, param, true);
            c.seed = 7 + k as u64;
            c.layout = [Layout::Contiguous, Layout::ChannelsLast][k % 2];
            check_against_create_graph(&c);
        }
    }
}

/// Where the statistics computed again are far from the saved ones (a mean that isn't an F32), or
/// both infinite (a tiny `eps`), `create_graph` still gives the same gradients, and they have gradients.
#[test]
fn create_graph_keeps_the_gradients_of_inexact_statistics() {
    for (values, eps) in [
        ([16777216.0f32, 16777218.0], 1e-5),
        ([1e6, 1_000_000.06], 1e-5),
        ([2.0, 2.0], 1e-300),
    ] {
        let x = Tensor::from_slice(&values, [2, 1]).to(GPU);
        let w = homura::ones([1]).to(GPU);
        x.requires_grad_(true);
        w.requires_grad_(true);
        let options = BatchNormOptions {
            training: true,
            eps,
            ..Default::default()
        };
        let y = batch_norm(&x, None, None, Some(&w), None, options);
        let [kernels, recorded] = [false, true].map(|create_graph| {
            let options = GradOptions {
                grad_outputs: vec![Some(Tensor::from_slice(&[0.5f32, 2.0], [2, 1]).to(GPU))],
                create_graph,
                retain_graph: Some(true),
                ..Default::default()
            };
            autograd::grad(&[&y], &[&x, &w], options)
                .into_iter()
                .map(Option::unwrap)
                .collect::<Vec<_>>()
        });
        for (a, b) in kernels.iter().zip(&recorded) {
            let (a, b) = (floats(&a.detach()), floats(&b.detach()));
            let same = |(a, b): (&f64, &f64)| a == b || (a.is_nan() && b.is_nan());
            assert!(a.iter().zip(&b).all(same), "{values:?}: {a:?} {b:?}");
        }
        let second = autograd::grad(&[&recorded[1].sum()], &[&x], GradOptions::default());
        assert!(second[0].is_some());
    }
}

/// Constant channels whose mean, computed again, is some units in the last place off: the
/// variance is then far from the saved one, 0, and invstd several times smaller. The gradients
/// still have the same bits with `create_graph`.
#[test]
fn create_graph_keeps_the_gradients_of_constant_channels() {
    let (n, c) = (300_000, 64);
    let row: Vec<f32> = (0..c).map(|o| 1000.0 + 12.345 * o as f32).collect();
    let x = Tensor::from_slice(&row, [1, c]).expand([n, c]).to(GPU);
    let x = x.contiguous();
    x.requires_grad_(true);
    let options = BatchNormOptions {
        training: true,
        ..Default::default()
    };
    let y = batch_norm(&x, None, None, None, None, options);
    let g: Vec<f32> = (0..n).map(|j| 1.0 + (j % 1021) as f32 / 1021.0).collect();
    let g = Tensor::from_slice(&g, [n, 1]).expand([n, c]).to(GPU);
    let [kernels, recorded] = [false, true].map(|create_graph| {
        let options = GradOptions {
            grad_outputs: vec![Some(g.clone())],
            create_graph,
            retain_graph: Some(true),
            ..Default::default()
        };
        autograd::grad(&[&y], &[&x], options)[0].clone().unwrap()
    });
    assert_bitwise(&kernels, &recorded, "the input's gradient");
}

#[test]
fn the_running_statistics_are_checked_before_writing() {
    let x = homura::randn([4, 3, 2]).to(GPU);
    let good = homura::zeros([3]).to(GPU);
    let options = BatchNormOptions {
        training: true,
        ..Default::default()
    };
    // An expanded statistic isn't writable: neither statistic changes.
    let expanded = homura::ones([1]).to(GPU).expand([3]);
    let message = panic_message(|| {
        batch_norm(&x, Some(&good), Some(&expanded), None, None, options);
    });
    assert!(message.contains("unsupported operation"), "{message}");
    assert_eq!(floats(&good), [0.0; 3]);
    // Statistics that share memory with each other.
    let shared = homura::zeros([3]).to(GPU);
    let message = panic_message(|| {
        batch_norm(&x, Some(&shared), Some(&shared), None, None, options);
    });
    assert!(message.contains("unsupported operation"), "{message}");
    assert_eq!(floats(&shared), [0.0; 3]);
}

#[test]
fn updates_change_the_versions_and_evaluation_saves_the_statistics() {
    let x = homura::randn([4, 3, 2]).to(GPU);
    x.requires_grad_(true);
    let (rm, rv) = (homura::zeros([3]).to(GPU), homura::ones([3]).to(GPU));
    let g = homura::randn([4, 3, 2]).to(GPU);
    let grad = |y: &Tensor| {
        autograd::grad(
            &[y],
            &[&x],
            GradOptions {
                grad_outputs: vec![Some(g.clone())],
                ..Default::default()
            },
        )
    };
    let eval = batch_norm(&x, Some(&rm), Some(&rv), None, None, Default::default());
    let training = BatchNormOptions {
        training: true,
        ..Default::default()
    };
    // A training pass doesn't hold them and updates them in place.
    let train = batch_norm(&x, Some(&rm), Some(&rv), None, None, training);
    assert!(floats(&rm).iter().any(|&v| v != 0.0));
    assert!(grad(&train)[0].is_some());
    let message = panic_message(|| {
        grad(&eval);
    });
    assert!(
        message.contains("modified by an inplace operation"),
        "{message}"
    );
    // Without elements, a training pass updates nothing.
    let eval = batch_norm(&x, Some(&rm), Some(&rv), None, None, Default::default());
    let before = (floats(&rm), floats(&rv));
    let empty = homura::zeros([0, 3, 2]).to(GPU);
    batch_norm(&empty, Some(&rm), Some(&rv), None, None, training);
    assert_eq!((floats(&rm), floats(&rv)), before);
    assert!(grad(&eval)[0].is_some());
}

#[test]
fn inputs_without_elements_or_channels() {
    for shape in [&[0usize, 3, 2][..], &[4, 0, 2], &[2, 3, 0]] {
        for training in [true, false] {
            let x = homura::zeros(shape.to_vec());
            let channels = shape[1];
            let w = homura::randn([channels]);
            let b = homura::randn([channels]);
            let options = BatchNormOptions {
                training,
                ..Default::default()
            };
            let both = |device: Device| {
                let (x, w, b) = (x.to(device), w.to(device), b.to(device));
                for t in [&x, &w, &b] {
                    t.requires_grad_(true);
                }
                let (rm, rv) = (
                    homura::zeros([channels]).to(device),
                    homura::ones([channels]).to(device),
                );
                let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), Some(&b), options);
                let g = homura::ones(y.shape()).to(device);
                let grads = autograd::grad(
                    &[&y],
                    &[&x, &w, &b],
                    GradOptions {
                        grad_outputs: vec![Some(g)],
                        ..Default::default()
                    },
                );
                let mut all = vec![y.detach()];
                all.extend(grads.into_iter().map(|g| g.unwrap()));
                all
            };
            let before = calls();
            let gpu = both(GPU);
            assert_eq!(
                delta(before),
                [0; 5],
                "{shape:?}: no kernels for empty inputs"
            );
            for (a, b) in gpu.iter().zip(&both(Device::Cpu)) {
                assert_bitwise(a, b, &format!("{shape:?} training={training}"));
            }
        }
    }
}

#[test]
fn only_the_gradients_needed_are_computed() {
    let x = homura::randn([8, 3, 5]).to(GPU);
    let w = homura::randn([3]).to(GPU);
    let b = homura::randn([3]).to(GPU);
    let g = homura::randn([8, 3, 5]).to(GPU);
    // (inputs that require grad: x, weight, bias; the backward kernels' calls:
    // [backward_reduce, backward_input]).
    for training in [true, false] {
        for (flags, expected) in [
            ([false, false, true], [0, 0]),
            ([false, true, false], [1, 0]),
            ([true, false, false], [training as i64, 1]),
            ([true, false, true], [training as i64, 1]),
            ([true, true, true], [1, 1]),
        ] {
            let (x, w, b) = (x.detach(), w.detach(), b.detach());
            let all = [&x, &w, &b];
            let mut wrt = vec![];
            for (t, &on) in all.iter().zip(&flags) {
                if on {
                    t.requires_grad_(true);
                    wrt.push(*t);
                }
            }
            let (rm, rv) = (homura::zeros([3]).to(GPU), homura::ones([3]).to(GPU));
            let options = BatchNormOptions {
                training,
                ..Default::default()
            };
            let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), Some(&b), options);
            let before = calls();
            let grads = autograd::grad(
                &[&y],
                &wrt,
                GradOptions {
                    grad_outputs: vec![Some(g.clone())],
                    ..Default::default()
                },
            );
            let d = delta(before);
            assert_eq!(
                [d[3], d[4]],
                expected,
                "training={training} flags={flags:?}: kernel calls {d:?}"
            );
            assert!(grads.iter().all(|g| g.is_some()));
        }
    }
}

#[test]
fn higher_orders_match_the_cpu() {
    for training in [true, false] {
        let mut c = Case::new(&[6, 3, 4], DType::F64, DType::F64, training);
        c.seed = 5;
        let inp = inputs(&c);
        let second = |device: Device| {
            let x = inp.x.to(device);
            let w = inp.w.to(device);
            for t in [&x, &w] {
                t.requires_grad_(true);
            }
            let (rm, rv) = (inp.rm.to(device), inp.rv.to(device));
            let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), None, c.options());
            let g = inp.g.to(device);
            let first = autograd::grad(
                &[&y],
                &[&x, &w],
                GradOptions {
                    grad_outputs: vec![Some(g)],
                    create_graph: true,
                    ..Default::default()
                },
            );
            let gx = first[0].as_ref().unwrap();
            let s = gx.mul(gx).sum().add(first[1].as_ref().unwrap().sum());
            let second = autograd::grad(
                &[&s],
                &[&x, &w],
                GradOptions {
                    create_graph: true,
                    ..Default::default()
                },
            );
            let mut all: Vec<Tensor> = second
                .iter()
                .map(|g| g.as_ref().unwrap().detach())
                .collect();
            if training {
                // A third order: the sum of the second's input gradient, differentiated again.
                let third = autograd::grad(
                    &[&second[0].as_ref().unwrap().sum()],
                    &[&x],
                    GradOptions::default(),
                );
                all.push(third[0].as_ref().unwrap().detach());
            }
            all
        };
        for (a, b) in second(GPU).iter().zip(&second(Device::Cpu)) {
            let (a, b) = (floats(a), floats(b));
            for (x, y) in a.iter().zip(&b) {
                assert!(
                    (x - y).abs() <= 1e-9 * (1.0 + y.abs()),
                    "training={training}: {x:e} vs {y:e}"
                );
            }
        }
    }
}

const SAME_BITS: &str = "the_same_bits_in_every_run_and_process";

/// The bits of every outcome of a few cases (plans with and without chunks).
fn fingerprint() -> Vec<Vec<u64>> {
    let mut out = vec![];
    for (dtype, param) in [(DType::F32, DType::F32), (DType::F16, DType::F32)] {
        for shape in [&[4usize, 3, 5, 7][..], &[32, 4, 16, 16]] {
            let c = Case::new(shape, dtype, param, true);
            let o = run(&c, &inputs(&c), GPU, false);
            out.push(rocm::bits(&o.out));
            let r = o.running.unwrap();
            out.push(rocm::bits(&r.0));
            out.push(rocm::bits(&r.1));
            out.extend(o.grads.iter().map(rocm::bits));
        }
    }
    out
}

#[test]
fn the_same_bits_in_every_run_and_process() {
    let first = fingerprint();
    let again = fingerprint();
    for (i, (a, b)) in first.iter().zip(&again).enumerate() {
        if a != b {
            let j = (0..a.len()).find(|&j| a[j] != b[j]).unwrap();
            let count = (0..a.len()).filter(|&j| a[j] != b[j]).count();
            panic!(
                "run 2, outcome {i}: element {j} of {} differs ({count} differ): {:#x} vs {:#x}",
                a.len(),
                a[j],
                b[j]
            );
        }
    }
    if std::env::var("HOMURA_BN_FINGERPRINT").is_ok() {
        let hash = first.iter().flatten().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ b).wrapping_mul(0x100000001b3)
        });
        println!("fingerprint {hash:016x}");
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", SAME_BITS, "--nocapture", "--test-threads=1"])
        .env("HOMURA_BN_FINGERPRINT", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let hash = first.iter().flatten().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ b).wrapping_mul(0x100000001b3)
    });
    assert!(
        stdout.contains(&format!("fingerprint {hash:016x}")),
        "another process gave other bits: {stdout}"
    );
}

#[test]
fn batch_norm_layers_with_a_cumulative_average_on_the_gpu() {
    use homura::nn::Module;
    let layer = homura::nn::BatchNorm2d::new(3).momentum(None);
    let x = homura::randn([4, 3, 5, 5]);
    let cpu = homura::nn::BatchNorm2d::new(3).momentum(None);
    layer.to(GPU);
    for _ in 0..3 {
        layer.forward(&x.to(GPU));
        cpu.forward(&x);
    }
    for ((name, a), (_, b)) in layer.named_buffers().iter().zip(cpu.named_buffers().iter()) {
        let (a, b) = (floats(a), floats(b));
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                "{name}: {x} vs {y}"
            );
        }
    }
}

#[test]
fn without_a_bias_minus_zero_becomes_zero() {
    // A channel of signed zeros has the mean +0, so shift = +0 and -shift = -0; PyTorch's
    // `-shift + 0` makes beta +0, and -0·alpha + 0 = +0 (without the `+ 0`, -0).
    for training in [true, false] {
        let options = BatchNormOptions {
            training,
            ..Default::default()
        };
        let out = |device: Device| {
            let x = column(&[-0.0, 0.0, -0.0], DType::F32, device);
            let w = homura::ones([1]).to(device);
            let (rm, rv) = (homura::zeros([1]).to(device), homura::ones([1]).to(device));
            batch_norm(&x, Some(&rm), Some(&rv), Some(&w), None, options)
        };
        let gpu = out(GPU);
        assert_bitwise(&gpu, &out(Device::Cpu), &format!("training={training}"));
        assert!(
            floats(&gpu).iter().all(|v| v.to_bits() == 0),
            "{:?}",
            floats(&gpu)
        );
    }
}

#[test]
fn high_rank_zero_d_strided_running_and_offset_inputs() {
    // 1. High-rank contiguous tensor (> HMR_MAX_DIMS = 25): full_descs merges inner dims.
    let mut shape26 = vec![1usize; 26];
    shape26[0] = 2;
    shape26[1] = 3;
    shape26[25] = 2;
    for training in [true, false] {
        let mut c = Case::new(&shape26, DType::F32, DType::F32, training);
        c.seed = 260 + training as u64;
        check_against_composite(&c);
    }

    // 2. Odd/unaligned inner sizes exercising scalar (< V*16), slice G=32 (169), and slice G=256
    //    (529) paths.
    for (dtype, param) in PAIRS {
        for shape in [&[3usize, 4, 7, 7][..], &[3, 4, 13, 13], &[2, 3, 23, 23]] {
            for training in [true, false] {
                let mut c = Case::new(shape, dtype, param, training);
                c.seed = 400 + shape[2] as u64 + training as u64;
                check_against_composite(&c);
            }
        }
    }

    // 3. 0-D scalar parameters and running statistics (C = 1, shape = []).
    for training in [true, false] {
        let x_cpu = homura::randn([4, 1, 7, 7]);
        let g_cpu = homura::randn([4, 1, 7, 7]);
        let run_one = |composite: bool| {
            with_composite(composite, || {
                let x = x_cpu.to(GPU);
                x.requires_grad_(true);
                let rm = homura::zeros([]).to(GPU);
                let rv = homura::ones([]).to(GPU);
                let w = homura::full([], 1.25f32).to(GPU);
                w.requires_grad_(true);
                let b = homura::full([], -0.5f32).to(GPU);
                b.requires_grad_(true);
                let opts = BatchNormOptions {
                    training,
                    ..Default::default()
                };
                let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), Some(&b), opts);
                let gs = autograd::grad(
                    &[&y],
                    &[&x, &w, &b],
                    GradOptions {
                        grad_outputs: vec![Some(g_cpu.to(GPU))],
                        ..Default::default()
                    },
                );
                (
                    y.detach(),
                    rm,
                    rv,
                    gs.into_iter().map(|t| t.unwrap()).collect::<Vec<_>>(),
                )
            })
        };
        let (yk, rmk, rvk, gk) = run_one(false);
        let (yc, rmc, rvc, gc) = run_one(true);
        assert_bitwise(&yk, &yc, "0-D y");
        assert_bitwise(&rmk, &rmc, "0-D rm");
        assert_bitwise(&rvk, &rvc, "0-D rv");
        for (i, (a, b)) in gk.iter().zip(&gc).enumerate() {
            assert_bitwise(a, b, &format!("0-D grad {i}"));
        }
    }

    // 4. Non-contiguous 2-D running statistics ([3, 2] transposed to [2, 3], C = 6)
    //    and contiguous x with non-zero storage offset (with g at offset 0).
    for training in [true, false] {
        let big = homura::randn([7, 6, 7, 7]).to(GPU);
        let g_gpu = homura::randn([3, 6, 7, 7]).to(GPU);
        let run_one = |composite: bool| {
            with_composite(composite, || {
                let x = big.narrow(0, 3, 3);
                assert!(x.is_contiguous() && x.storage_offset() > 0);
                x.requires_grad_(true);
                let rm = homura::arange(6)
                    .to((DType::F32, GPU))
                    .reshape([3, 2])
                    .transpose(0, 1);
                let rv = homura::full([3, 2], 1.5f32).to(GPU).transpose(0, 1);
                let w = homura::ones([6]).to(GPU);
                w.requires_grad_(true);
                let b = homura::zeros([6]).to(GPU);
                b.requires_grad_(true);
                let opts = BatchNormOptions {
                    training,
                    ..Default::default()
                };
                let y = batch_norm(&x, Some(&rm), Some(&rv), Some(&w), Some(&b), opts);
                let gs = autograd::grad(
                    &[&y],
                    &[&x, &w, &b],
                    GradOptions {
                        grad_outputs: vec![Some(g_gpu.clone())],
                        ..Default::default()
                    },
                );
                (
                    y.detach(),
                    rm,
                    rv,
                    gs.into_iter().map(|t| t.unwrap()).collect::<Vec<_>>(),
                )
            })
        };
        let (yk, rmk, rvk, gk) = run_one(false);
        let (yc, rmc, rvc, gc) = run_one(true);
        assert_bitwise(&yk, &yc, "strided running + offset x: y");
        assert_bitwise(&rmk, &rmc, "strided running + offset x: rm");
        assert_bitwise(&rvk, &rvc, "strided running + offset x: rv");
        for (i, (a, b)) in gk.iter().zip(&gc).enumerate() {
            assert_bitwise(a, b, &format!("strided running + offset x: grad {i}"));
        }
    }
}
