//! 2-D convolutions on a ROCm GPU against the CPU (M4 step 6): the forward pass and the
//! gradients of the input, the weight and the bias, over kernels, strides, paddings (also the
//! uneven `Same` padding of even kernels), dilations, groups and batches; every float dtype
//! within the GEMM class of the M4 plan (M4.12) and integers with the CPU's bits; the padding's
//! zeros and the terms that don't exist (review round 135, R135); inputs in other layouts; the
//! gradients that are computed and those that aren't; the same bits in every run and process.
//!
//! The GEMM class: `|gpu - cpu| <= 2 * K * eps * sum |a * b| + ulp_out(max(|gpu|, |cpu|))`, with
//! `sum |a * b|` the same operation on the absolute values in F64, `eps` the unit roundoff of the
//! accumulator (f32 for half precision) and `K` the number of products of an element (rocm-exp
//! PLAN section 10, item 14): `C / groups * kh * kw` for the forward pass (one more with a bias),
//! `O / groups * kh * kw` at most for the input's gradient and `N * OH * OW` for the weight's.
#![cfg(feature = "rocm")]

use std::panic::{AssertUnwindSafe, catch_unwind};

#[path = "common/rocm.rs"]
mod rocm;

use homura::autograd::{self, GradOptions};
use homura::nn::functional::{Conv2dOptions, Conv2dPadding, conv2d};
use homura::{DType, Device, Tensor};
use rocm::{GPU, assert_bitwise, assert_same, floats, ulp, unit_roundoff};

const FLOATS: [DType; 4] = [DType::F16, DType::BF16, DType::F32, DType::F64];
const INTS: [DType; 5] = [DType::U8, DType::I8, DType::I16, DType::I32, DType::I64];

/// A convolution: the input `[n, c, h, w]`, `k` output channels, the kernel and the options.
#[derive(Clone, Copy, Debug)]
struct Case {
    x: [usize; 4],
    k: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: Conv2dPadding,
    dilation: [usize; 2],
    groups: usize,
    bias: bool,
}

impl Case {
    fn options(&self) -> Conv2dOptions {
        Conv2dOptions {
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        }
    }

    fn weight(&self) -> [usize; 4] {
        [
            self.k,
            self.x[1] / self.groups,
            self.kernel[0],
            self.kernel[1],
        ]
    }

    /// The products of an element: of the output, of the input's gradient (at most) and of the
    /// weight's gradient (for an output of `out`).
    fn products(&self, out: &[usize]) -> [usize; 3] {
        let [kh, kw] = self.kernel;
        [
            self.x[1] / self.groups * kh * kw + self.bias as usize,
            self.k / self.groups * kh * kw,
            out[0] * out[2] * out[3],
        ]
    }
}

#[allow(clippy::too_many_arguments)]
const fn case(
    x: [usize; 4],
    k: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: Conv2dPadding,
    dilation: [usize; 2],
    groups: usize,
    bias: bool,
) -> Case {
    Case {
        x,
        k,
        kernel,
        stride,
        padding,
        dilation,
        groups,
        bias,
    }
}

const fn pad(h: usize, w: usize) -> Conv2dPadding {
    Conv2dPadding::Explicit([h, w])
}

const SAME: Conv2dPadding = Conv2dPadding::Same;
const VALID: Conv2dPadding = Conv2dPadding::Valid;

/// Kernels 1 to 7 (square or not), strides 1 to 3 (some not dividing the input), symmetric and
/// uneven padding, dilations 1 to 3, groups (one, depthwise, channel multipliers, general),
/// batches of 0, 1 and more, inputs that aren't square; the weight's gradient with one chunk and
/// with several (the split path).
const CASES: [Case; 20] = [
    case([2, 3, 5, 4], 4, [1, 1], [1, 1], pad(0, 0), [1, 1], 1, true),
    case([2, 4, 6, 7], 5, [3, 3], [1, 1], pad(1, 1), [1, 1], 1, false),
    case([1, 3, 7, 8], 2, [3, 3], [2, 2], pad(1, 1), [1, 1], 1, true),
    case([2, 2, 9, 6], 3, [5, 3], [2, 1], pad(2, 1), [1, 1], 1, true),
    case(
        [1, 3, 13, 11],
        4,
        [7, 7],
        [2, 2],
        pad(3, 3),
        [1, 1],
        1,
        false,
    ),
    case([2, 2, 9, 9], 3, [3, 3], [1, 1], pad(2, 2), [2, 2], 1, true),
    case(
        [1, 2, 10, 12],
        2,
        [2, 3],
        [1, 3],
        pad(0, 2),
        [3, 2],
        1,
        false,
    ),
    case([2, 6, 8, 7], 6, [3, 3], [1, 1], pad(1, 1), [1, 1], 6, true),
    case([2, 3, 7, 7], 6, [3, 3], [2, 2], pad(1, 1), [1, 1], 3, false),
    case([2, 4, 9, 8], 6, [3, 3], [2, 2], pad(1, 0), [1, 1], 2, true),
    case([1, 3, 7, 6], 2, [4, 2], [1, 1], SAME, [1, 1], 1, true),
    case([2, 2, 8, 9], 3, [2, 4], [1, 1], SAME, [2, 1], 1, false),
    case([0, 3, 6, 6], 4, [3, 3], [1, 1], pad(1, 1), [1, 1], 1, true),
    case([8, 8, 10, 10], 8, [3, 3], [1, 1], VALID, [1, 1], 1, true),
    case(
        [4, 3, 32, 32],
        8,
        [7, 7],
        [2, 2],
        pad(3, 3),
        [1, 1],
        1,
        false,
    ),
    case([1, 2, 11, 1], 3, [6, 1], [3, 1], pad(1, 0), [1, 1], 1, true),
    case([3, 4, 5, 5], 4, [5, 5], [3, 3], pad(2, 2), [1, 1], 2, true),
    case(
        [2, 1, 12, 12],
        1,
        [3, 3],
        [3, 2],
        pad(0, 1),
        [3, 1],
        1,
        false,
    ),
    case([1, 2, 0, 3], 2, [1, 1], [1, 1], pad(1, 0), [1, 1], 1, true),
    case([5, 4, 3, 4], 8, [2, 2], [1, 2], pad(1, 1), [2, 1], 4, true),
];

/// Pseudo-random values in [-2, 2) of `shape` and `dtype` on the CPU (from a stream of their
/// own, not the global generator, which tests on other threads reseed).
fn normal(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| (w.next() >> 11) as f64 * rocm::pow2(-51) - 2.0)
        .collect();
    Tensor::from_vec(v, shape).to(dtype)
}

/// The output of `case` for `x`, `w` and `b` (moved to `device`) and its gradients for the output
/// gradient `g`, back on the CPU: `[y, gx, gw, gb]` (no `gb` without a bias).
fn run(case: &Case, inputs: &[Tensor; 3], g: Option<&Tensor>, device: Device) -> Vec<Tensor> {
    let xs: Vec<Tensor> = inputs.iter().map(|t| t.to(device).detach()).collect();
    let floating = xs[0].is_floating_point();
    if floating {
        for t in &xs {
            t.requires_grad_(true);
        }
    }
    let y = conv2d(&xs[0], &xs[1], case.bias.then_some(&xs[2]), case.options());
    let mut out = vec![y.detach().to(Device::Cpu)];
    if let Some(g) = g {
        let wrt: Vec<&Tensor> = xs.iter().take(2 + case.bias as usize).collect();
        let grads = autograd::grad(
            &[&y],
            &wrt,
            GradOptions {
                grad_outputs: vec![Some(g.to(device))],
                ..Default::default()
            },
        );
        out.extend(grads.into_iter().map(|t| t.unwrap().to(Device::Cpu)));
    }
    out
}

/// The inputs of `case` in `dtype`: `[x, w, b]`.
fn inputs(case: &Case, dtype: DType, seed: u64) -> [Tensor; 3] {
    [
        normal(&case.x, dtype, seed),
        normal(&case.weight(), dtype, seed + 1),
        normal(&[case.k], dtype, seed + 2),
    ]
}

/// The GEMM class of the module documentation for `gpu` (on the CPU) against `cpu`, with `abs`
/// the operation on the absolute values and `k` the products of an element.
#[track_caller]
fn check_gemm(gpu: &Tensor, cpu: &Tensor, abs: &Tensor, k: usize, what: &str) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}");
    let dtype = cpu.dtype();
    let eps = unit_roundoff(dtype);
    let (g, c, a) = (floats(gpu), floats(cpu), floats(abs));
    for i in 0..g.len() {
        let bound = 2.0 * k as f64 * eps * a[i] + ulp(dtype, g[i].abs().max(c[i].abs()));
        assert!(
            (g[i] - c[i]).abs() <= bound,
            "{what}: element {i}: gpu {} cpu {} bound {bound}",
            g[i],
            c[i]
        );
    }
}

/// The bias's gradient, a sum over the batch and the positions: the reduction class of the M4
/// plan (M4.12). The CPU accumulates in F64, the GPU in the computation type (F32 for F16, BF16
/// and F32, F64 for F64; decision D34), in different orders; both round to F32 for half
/// precision and then to the dtype: `|gpu - cpu| <= 2 * K * eps_acc * sum |gy| + ulp_out`, with
/// `eps_acc` the unit roundoff of the GPU's accumulator (twice `ulp_out` for half precision,
/// rounded twice).
#[track_caller]
fn check_sum(gpu: &Tensor, cpu: &Tensor, abs: &Tensor, k: usize, what: &str) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}");
    let dtype = cpu.dtype();
    let roundings = if matches!(dtype, DType::F16 | DType::BF16) {
        2.0
    } else {
        1.0
    };
    let (g, c, a) = (floats(gpu), floats(cpu), floats(abs));
    for i in 0..g.len() {
        if c[i].is_nan() {
            assert!(g[i].is_nan(), "{what}: element {i}: gpu {} cpu NaN", g[i]);
            continue;
        }
        if c[i].is_infinite() {
            assert_eq!(g[i], c[i], "{what}: element {i}");
            continue;
        }
        let eps_acc = rocm::pow2(if dtype == DType::F64 { -53 } else { -24 });
        let bound =
            2.0 * k as f64 * eps_acc * a[i] + roundings * ulp(dtype, g[i].abs().max(c[i].abs()));
        assert!(
            (g[i] - c[i]).abs() <= bound,
            "{what}: element {i}: gpu {} cpu {} bound {bound}",
            g[i],
            c[i]
        );
    }
}

/// The forward pass and every gradient of each case in every float dtype, against the CPU.
#[test]
fn float_convolutions_are_within_the_gemm_class() {
    for (i, case) in CASES.iter().enumerate() {
        for dtype in FLOATS {
            let what = format!("case {i} {dtype} {case:?}");
            let x = inputs(case, dtype, 10 * i as u64);
            let y_shape = run(case, &x, None, Device::Cpu)[0].shape();
            let g = normal(&y_shape, dtype, 10 * i as u64 + 3);
            let cpu = run(case, &x, Some(&g), Device::Cpu);
            let gpu = run(case, &x, Some(&g), GPU);
            // The same operation on the absolute values, in F64.
            let abs: [Tensor; 3] = std::array::from_fn(|j| x[j].abs().to(DType::F64));
            let abs = run(case, &abs, Some(&g.abs().to(DType::F64)), Device::Cpu);
            let k = case.products(&y_shape);
            for (j, name) in ["y", "gx", "gw"].iter().enumerate() {
                check_gemm(&gpu[j], &cpu[j], &abs[j], k[j], &format!("{what} {name}"));
            }
            if case.bias {
                check_sum(&gpu[3], &cpu[3], &abs[3], k[2], &format!("{what} gb"));
            }
        }
    }
}

/// Integer convolutions wrap like the CPU's (whose products wrap in 64 bits): the same bits,
/// with values that overflow every dtype.
#[test]
fn integer_convolutions_have_the_cpus_bits() {
    for (i, case) in CASES.iter().enumerate() {
        for dtype in INTS {
            let what = format!("case {i} {dtype} {case:?}");
            let x = [
                rocm::values(dtype, case.x.iter().product(), 7 * i as u64).reshape(case.x),
                rocm::values(dtype, case.weight().iter().product(), 7 * i as u64 + 1)
                    .reshape(case.weight()),
                rocm::values(dtype, case.k, 7 * i as u64 + 2),
            ];
            let cpu = run(case, &x, None, Device::Cpu);
            let gpu = run(case, &x, None, GPU);
            assert_same(&gpu[0].to(GPU), &cpu[0], &what);
        }
    }
}

/// Bool convolutions are refused with the CPU's message.
#[test]
fn bool_convolutions_are_refused() {
    let x = homura::zeros([1, 1, 2, 2]).to((DType::Bool, GPU));
    let e = catch_unwind(AssertUnwindSafe(|| {
        conv2d(&x, &x, None, Default::default())
    }))
    .expect_err("a bool convolution");
    let message = e
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_else(|| e.downcast_ref::<&str>().unwrap().to_string());
    assert_eq!(message, "conv2d is not implemented for bool tensors");
}

fn f64s(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape)
}

fn vals(t: &Tensor) -> Vec<f64> {
    floats(t)
}

/// Half precision is computed in F32 and rounded once, like on the CPU (review round 64, R77):
/// a bias cancels what the products would overflow or round away in the dtype, and the gradients
/// are F32 gradients rounded once.
#[test]
fn half_precision_rounds_once() {
    let full = |v: f64, shape: &[usize]| homura::full_with(shape, v, (DType::F16, GPU));
    let y = conv2d(
        &full(60000.0, &[1, 1, 1, 1]),
        &full(2.0, &[1, 1, 1, 1]),
        Some(&full(-60000.0, &[1])),
        Conv2dOptions::default(),
    );
    assert_eq!(vals(&y), [60000.0]);
    for (dtype, expected) in [
        (DType::F16, 0.0005002021789550781),
        (DType::BF16, 0.000_499_725_341_796_875),
    ] {
        let x = homura::ones_with([1, 2, 1, 1], (dtype, GPU));
        x.requires_grad_(true);
        let w = f64s(&[1.0, 0.0005], &[1, 2, 1, 1]).to((dtype, GPU));
        w.requires_grad_(true);
        let b = f64s(&[-1.0], &[1]).to((dtype, GPU));
        b.requires_grad_(true);
        let y = conv2d(&x, &w, Some(&b), Conv2dOptions::default());
        assert_eq!(vals(&y), [expected], "{dtype}");
        let g = f64s(&[3.0], &[1, 1, 1, 1]).to((dtype, GPU));
        let all = autograd::grad(
            &[&y],
            &[&x, &w, &b],
            GradOptions {
                grad_outputs: vec![Some(g)],
                ..Default::default()
            },
        );
        let rounded = |v: &[f64]| vals(&f64s(v, &[v.len()]).to(DType::F32).mul(3.0).to(dtype));
        assert_eq!(
            vals(all[0].as_ref().unwrap()),
            rounded(&vals(&w)),
            "{dtype}"
        );
        assert_eq!(vals(all[1].as_ref().unwrap()), [3.0, 3.0]);
        assert_eq!(vals(all[2].as_ref().unwrap()), [3.0]);
    }
}

/// The padding's positions are zeros that take part in the forward pass and in the weight's
/// gradient (0 * inf is NaN), as on the CPU: for both 1 x 1 (pointwise) and 3 x 3 kernels of
/// infinities with padding 1, every output touching padding becomes NaN.
#[test]
fn padding_zeros_take_part() {
    for dtype in FLOATS {
        // One element, a 1 x 1 kernel of inf, padding 1: inf in the middle, NaN around it.
        let x = homura::ones_with([1, 1, 1, 1], dtype);
        let w = homura::full_with([1, 1, 1, 1], f64::INFINITY, dtype);
        let options = Conv2dOptions {
            padding: pad(1, 1),
            ..Default::default()
        };
        let cpu = conv2d(&x, &w, None, options);
        let gpu = conv2d(&x.to(GPU), &w.to(GPU), None, options);
        assert_bitwise(&gpu, &cpu, &format!("{dtype} 1x1 forward"));
        let v = vals(&gpu);
        assert_eq!(v[4], f64::INFINITY, "{dtype}");
        assert!(
            v.iter().enumerate().all(|(i, v)| i == 4 || v.is_nan()),
            "{dtype}: {v:?}"
        );
        // 3 x 3 input of ones, 3 x 3 kernel of inf, padding 1: center is finite-input * inf = inf,
        // border pixels touch padding and become NaN.
        let x3 = homura::ones_with([1, 1, 3, 3], dtype);
        let w3 = homura::full_with([1, 1, 3, 3], f64::INFINITY, dtype);
        let cpu3 = conv2d(&x3, &w3, None, options);
        let gpu3 = conv2d(&x3.to(GPU), &w3.to(GPU), None, options);
        assert_bitwise(&gpu3, &cpu3, &format!("{dtype} 3x3 forward"));
        let v3 = vals(&gpu3);
        assert_eq!(v3[4], f64::INFINITY, "{dtype} 3x3");
        assert!(
            v3.iter().enumerate().all(|(i, v)| i == 4 || v.is_nan()),
            "{dtype} 3x3: {v3:?}"
        );
        // Weight gradient with padding and inf in gy: border positions multiply 0 * inf = NaN,
        // while the center weight (r=1, s=1) sees only non-padding positions and stays inf.
        let xw = homura::ones_with([1, 1, 3, 3], (dtype, GPU));
        let ww = homura::ones_with([1, 1, 3, 3], (dtype, GPU));
        ww.requires_grad_(true);
        let yw = conv2d(&xw, &ww, None, options);
        let gyw = homura::full_with([1, 1, 3, 3], f64::INFINITY, (dtype, GPU));
        let gw = autograd::grad(
            &[&yw],
            &[&ww],
            GradOptions {
                grad_outputs: vec![Some(gyw)],
                ..Default::default()
            },
        )[0]
        .clone()
        .unwrap();
        let vw = vals(&gw);
        assert_eq!(vw[4], f64::INFINITY, "{dtype} 3x3 gw center");
        assert!(
            vw.iter().enumerate().all(|(i, v)| i == 4 || v.is_nan()),
            "{dtype} 3x3 gw: {vw:?}"
        );
    }
}

/// `|gpu - cpu|` within the GEMM class where the CPU's result is finite; the same NaNs and
/// infinities elsewhere.
#[track_caller]
fn check_special(gpu: &Tensor, cpu: &Tensor, abs: &Tensor, k: usize, what: &str) {
    let dtype = cpu.dtype();
    let eps = unit_roundoff(dtype);
    let (g, c, a) = (floats(gpu), floats(cpu), floats(abs));
    for i in 0..g.len() {
        if c[i].is_nan() {
            assert!(g[i].is_nan(), "{what}: element {i}: gpu {} cpu NaN", g[i]);
        } else if c[i].is_infinite() {
            assert_eq!(g[i], c[i], "{what}: element {i}");
        } else {
            let bound = 2.0 * k as f64 * eps * a[i] + ulp(dtype, g[i].abs().max(c[i].abs()));
            assert!(
                (g[i] - c[i]).abs() <= bound,
                "{what}: element {i}: gpu {} cpu {} bound {bound}",
                g[i],
                c[i]
            );
        }
    }
}

/// `t` with infinities and NaNs at some positions.
fn with_specials(t: &Tensor, seed: u64) -> Tensor {
    let mut v = floats(t);
    let mut w = rocm::Words::new(seed);
    for _ in 0..(v.len() / 7).max(1) {
        let i = (w.next() % v.len() as u64) as usize;
        v[i] = match w.next() % 3 {
            0 => f64::INFINITY,
            1 => f64::NEG_INFINITY,
            _ => f64::NAN,
        };
    }
    f64s(&v, &t.shape()).to(t.dtype())
}

/// Only the terms that exist are summed in the input's gradient (review round 135, R135): with
/// a stride that skips positions and infinities in the weight, the terms of (output position,
/// kernel position) pairs that don't exist aren't 0 * inf; and NaNs and infinities in the input,
/// the weight and the output gradient give the CPU's NaNs and infinities in every gradient.
#[test]
fn non_finite_values_meet_the_terms_that_exist() {
    let cases = [
        case([1, 1, 5, 5], 1, [3, 3], [2, 2], pad(0, 0), [1, 1], 1, false),
        case([2, 2, 7, 6], 2, [3, 2], [3, 2], pad(1, 1), [1, 1], 1, true),
        case([1, 2, 9, 9], 4, [3, 3], [2, 2], pad(2, 2), [2, 2], 2, true),
    ];
    for (i, case) in cases.iter().enumerate() {
        for dtype in FLOATS {
            let what = format!("case {i} {dtype}");
            for (j, special) in [[false, true, false], [true, true, true]]
                .iter()
                .enumerate()
            {
                let base = inputs(case, dtype, 100 + i as u64);
                let x: [Tensor; 3] = std::array::from_fn(|k| {
                    if special[k] {
                        with_specials(&base[k], 7 * i as u64 + k as u64 + 1)
                    } else {
                        base[k].clone()
                    }
                });
                let y_shape = run(case, &x, None, Device::Cpu)[0].shape();
                let mut g = normal(&y_shape, dtype, 200 + i as u64);
                if j == 1 {
                    g = with_specials(&g, 300 + i as u64);
                }
                let cpu = run(case, &x, Some(&g), Device::Cpu);
                let gpu = run(case, &x, Some(&g), GPU);
                let abs: [Tensor; 3] = std::array::from_fn(|k| x[k].abs().to(DType::F64));
                let abs = run(case, &abs, Some(&g.abs().to(DType::F64)), Device::Cpu);
                let k = case.products(&y_shape);
                for (n, name) in ["y", "gx", "gw"].iter().enumerate() {
                    check_special(
                        &gpu[n],
                        &cpu[n],
                        &abs[n],
                        k[n],
                        &format!("{what} {j} {name}"),
                    );
                }
                if case.bias {
                    check_sum(&gpu[3], &cpu[3], &abs[3], k[2], &format!("{what} {j} gb"));
                }
            }
        }
    }
}

/// Inputs, weights and output gradients in other layouts (channels last, narrowed with an
/// offset, a transposed weight, every second batch) are copied into contiguous memory first:
/// every direction gives what it gives for the contiguous tensors, on the CPU's bounds.
#[test]
fn other_layouts_are_packed() {
    let case = case([2, 4, 6, 5], 6, [3, 3], [2, 1], pad(1, 1), [1, 1], 2, true);
    let [n, c, h, w] = case.x.map(|v| v as i64);
    type View = fn(&Tensor, [i64; 4]) -> Tensor;
    let views: [(&str, View); 4] = [
        ("contiguous", |t, s| t.reshape(s)),
        ("channels last", |t, [n, c, h, w]| {
            t.reshape([n, h, w, c]).permute([0, 3, 1, 2])
        }),
        ("every second batch", |t, [n, c, h, w]| {
            t.reshape([n, 2, c, h, w]).select(1, 0)
        }),
        ("narrowed", |t, [n, c, h, w]| {
            t.reshape([n, c, h, w + 2]).narrow(3, 1, w as usize)
        }),
    ];
    for dtype in [DType::F32, DType::F16] {
        let base = normal(&[4 * (n * c * h * (w + 2)) as usize], dtype, 7);
        let wb = normal(&[6 * 2 * 3 * 3 * 2], dtype, 8);
        let gb = normal(&[4 * 2 * 6 * 3 * 7], dtype, 9);
        for (name, view) in views {
            let what = format!("{dtype} {name}");
            let size = |s: [i64; 4]| (s.iter().product::<i64>()) as usize;
            let take = |t: &Tensor, s: [i64; 4]| {
                let k = if name == "every second batch" { 2 } else { 1 };
                let extra = if name == "narrowed" { s[3] + 2 } else { s[3] };
                let total = k * size([s[0], s[1], s[2], extra]);
                view(&t.narrow(0, 0, total), s)
            };
            let x = take(&base, [n, c, h, w]);
            // The weight transposed in its spatial dimensions.
            let wt = wb
                .narrow(0, 0, 6 * 2 * 9)
                .reshape([6, 2, 3, 3])
                .transpose(2, 3);
            let bias = normal(&[6], dtype, 10);
            let y_shape = [2, 6, 3, 5];
            let g = take(&gb, y_shape);
            let inputs = [x.clone(), wt.clone(), bias.clone()];
            let cpu = run(&case, &inputs, Some(&g.contiguous()), Device::Cpu);
            // The views of the GPU's copies of the same bases.
            let (bg, wg, gg) = (base.to(GPU), wb.to(GPU), gb.to(GPU));
            let xg = take(&bg, [n, c, h, w]);
            let wtg = wg
                .narrow(0, 0, 6 * 2 * 9)
                .reshape([6, 2, 3, 3])
                .transpose(2, 3);
            let ggv = take(&gg, y_shape);
            assert!(!xg.is_contiguous() || name == "contiguous", "{what}");
            let xs = [xg, wtg, bias.to(GPU)];
            for t in &xs {
                t.requires_grad_(true);
            }
            let y = conv2d(&xs[0], &xs[1], Some(&xs[2]), case.options());
            let grads = autograd::grad(
                &[&y],
                &xs.iter().collect::<Vec<_>>(),
                GradOptions {
                    grad_outputs: vec![Some(ggv)],
                    ..Default::default()
                },
            );
            let abs: [Tensor; 3] = std::array::from_fn(|k| inputs[k].abs().to(DType::F64));
            let abs = run(&case, &abs, Some(&g.abs().to(DType::F64)), Device::Cpu);
            let k = case.products(&y_shape.map(|v| v as usize));
            let gpu = [
                y.detach(),
                grads[0].clone().unwrap(),
                grads[1].clone().unwrap(),
            ];
            for (j, label) in ["y", "gx", "gw"].iter().enumerate() {
                check_gemm(
                    &gpu[j].to(Device::Cpu),
                    &cpu[j],
                    &abs[j],
                    k[j],
                    &format!("{what} {label}"),
                );
            }
            let gb = grads[2].as_ref().unwrap().to(Device::Cpu);
            check_sum(&gb, &cpu[3], &abs[3], k[2], &format!("{what} gb"));
        }
    }
}

unsafe extern "C" {
    /// `hmr_conv_select` on the calling thread chooses `path` (-1: its own rules), or fails if
    /// that path doesn't take the description.
    fn hmr_test_force_conv_path(path: i32);
    /// The `hmr_conv` calls of the calling thread that queued work, per direction.
    fn hmr_test_conv_calls(counts: *mut i64);
}

/// The calls of this thread per direction: forward, input's gradient, weight's gradient.
fn calls() -> [i64; 3] {
    let mut counts = [0; 3];
    // SAFETY: room for the three counts.
    unsafe { hmr_test_conv_calls(counts.as_mut_ptr()) };
    counts
}

/// Forces `path` on this thread until dropped.
struct Forced;

fn force(path: i32) -> Forced {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_force_conv_path(path) };
    Forced
}

impl Drop for Forced {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { hmr_test_force_conv_path(-1) };
    }
}

/// The backward pass computes only the gradients of the inputs that need one: the input's
/// gradient without the weight's, the weight's without the input's, the bias's with neither.
#[test]
fn only_the_gradients_needed_are_computed() {
    let case = CASES[2];
    let x = inputs(&case, DType::F32, 1).map(|t| t.to(GPU));
    for needs in [
        [true, false, false],
        [false, true, false],
        [false, false, true],
    ] {
        let xs: Vec<Tensor> = x.iter().map(|t| t.detach()).collect();
        for (t, &n) in xs.iter().zip(&needs) {
            t.requires_grad_(n);
        }
        let y = conv2d(&xs[0], &xs[1], Some(&xs[2]), case.options());
        assert_eq!(y.grad_fn().unwrap().name(), "ConvolutionBackward0");
        let before = calls();
        y.sum().backward();
        let after = calls();
        let done = [after[1] - before[1], after[2] - before[2]];
        assert_eq!(done, [needs[0] as i64, needs[1] as i64], "{needs:?}");
        for (t, &n) in xs.iter().zip(&needs) {
            assert_eq!(t.grad().is_some(), n, "{needs:?}");
        }
    }
}

/// The node saves the input and the weight: modifying either in place fails the backward pass
/// like in PyTorch, and without `retain_graph` a second backward pass fails.
#[test]
fn saved_tensors_are_checked_and_freed() {
    let case = CASES[1];
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("a panic");
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    };
    for modified in 0..2 {
        let xs = inputs(&case, DType::F32, 2).map(|t| t.to(GPU));
        xs[0].requires_grad_(true);
        xs[1].requires_grad_(true);
        let y = conv2d(&xs[0].mul(1.0), &xs[1].mul(1.0), None, case.options());
        let (a, b) = (xs[0].mul(1.0), xs[1].mul(1.0));
        let y2 = conv2d(&a, &b, None, case.options());
        drop(y);
        [&a, &b][modified].add_(1.0);
        let m = message(&|| y2.sum().backward());
        assert!(
            m.contains("modified by an inplace operation"),
            "{modified}: {m}"
        );
    }
    let xs = inputs(&case, DType::F32, 3).map(|t| t.to(GPU));
    xs[0].requires_grad_(true);
    let y = conv2d(&xs[0], &xs[1], None, case.options()).sum();
    y.backward();
    let m = message(&|| y.backward());
    assert!(m.contains("second time"), "{m}");
}

/// The convolutions of `logged_cases` on the GPU: the forward pass and its gradients.
fn logged() -> Vec<Tensor> {
    let mut out = vec![];
    for (i, case) in [CASES[3], CASES[13], CASES[14]].iter().enumerate() {
        let x = inputs(case, DType::F32, 40 + i as u64);
        let y_shape = run(case, &x, None, Device::Cpu)[0].shape();
        let g = normal(&y_shape, DType::F32, 50 + i as u64);
        out.extend(run(case, &x, Some(&g), GPU));
    }
    out
}

/// The same bits in two runs, and in another process, which logs each choice once with
/// `HOMURA_ROCM_CONV_LOG=1` (the choice depends on the description only).
#[test]
fn results_are_the_same_in_every_run_and_process() {
    const NAME: &str = "results_are_the_same_in_every_run_and_process";
    if std::env::var_os("HOMURA_ROCM_CONV_LOG").is_some() {
        for t in logged().iter().chain(&logged()) {
            println!("bits {:?}", rocm::bits(t));
        }
        return;
    }
    let (first, second) = (logged(), logged());
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(rocm::bits(a), rocm::bits(b));
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
        .env("HOMURA_ROCM_CONV_LOG", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let logged_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("homura: conv2d"))
        .collect();
    assert_eq!(
        logged_lines,
        [
            "homura: conv2d forward f32 n=2 c=2 h=9 w=6 k=3 kernel=5x3 stride=2x1 \
             padding=2,2,1,1 dilation=1x1 groups=1 bias=1 -> c7x",
            "homura: conv2d backward_data f32 n=2 c=2 h=9 w=6 k=3 kernel=5x3 stride=2x1 \
             padding=2,2,1,1 dilation=1x1 groups=1 bias=0 -> c7x",
            "homura: conv2d backward_weight f32 n=2 c=2 h=9 w=6 k=3 kernel=5x3 stride=2x1 \
             padding=2,2,1,1 dilation=1x1 groups=1 bias=0 -> c7x",
            "homura: conv2d forward f32 n=8 c=8 h=10 w=10 k=8 kernel=3x3 stride=1x1 \
             padding=0,0,0,0 dilation=1x1 groups=1 bias=1 -> c7x",
            "homura: conv2d backward_data f32 n=8 c=8 h=10 w=10 k=8 kernel=3x3 stride=1x1 \
             padding=0,0,0,0 dilation=1x1 groups=1 bias=0 -> c7x",
            "homura: conv2d backward_weight f32 n=8 c=8 h=10 w=10 k=8 kernel=3x3 stride=1x1 \
             padding=0,0,0,0 dilation=1x1 groups=1 bias=0 -> c7x_split",
            "homura: conv2d forward f32 n=4 c=3 h=32 w=32 k=8 kernel=7x7 stride=2x2 \
             padding=3,3,3,3 dilation=1x1 groups=1 bias=0 -> c8i:f:64x64t4x4k16.W",
            "homura: conv2d backward_data f32 n=4 c=3 h=32 w=32 k=8 kernel=7x7 stride=2x2 \
             padding=3,3,3,3 dilation=1x1 groups=1 bias=0 -> c7x",
            "homura: conv2d backward_weight f32 n=4 c=3 h=32 w=32 k=8 kernel=7x7 stride=2x2 \
             padding=3,3,3,3 dilation=1x1 groups=1 bias=0 -> c8w:w:64x64t4x4k16",
        ]
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    // The harness prints the test's name on the line of the first output, without a newline.
    let theirs: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.find("bits [").map(|i| &l[i..]))
        .collect();
    let ours: Vec<String> = first
        .iter()
        .chain(&second)
        .map(|t| format!("bits {:?}", rocm::bits(t)))
        .collect();
    assert_eq!(theirs, ours);
}

/// Every path gives the CPU's result where it takes the description: the generic path also for
/// the weight's gradients the rules split, the split path also for those they don't (at least two
/// chunks).
#[test]
fn every_path_matches_the_cpu() {
    for path in [0, 1] {
        let _forced = force(path);
        for (i, case) in CASES.iter().enumerate() {
            let dtype = DType::F32;
            let what = format!("path {path} case {i}");
            let x = inputs(case, dtype, 60 + i as u64);
            let y_shape = run(case, &x, None, Device::Cpu)[0].shape();
            if path == 1 && y_shape[0] * y_shape[2] * y_shape[3] < 2 {
                continue;
            }
            let g = normal(&y_shape, dtype, 70 + i as u64);
            let cpu = run(case, &x, Some(&g), Device::Cpu);
            // The split path computes only weight gradients: with it forced, only the weight
            // requires grad.
            let gpu = if path == 1 {
                let xs: Vec<Tensor> = x.iter().map(|t| t.to(GPU)).collect();
                xs[1].requires_grad_(true);
                let y = {
                    let _rules = force(-1);
                    conv2d(&xs[0], &xs[1], case.bias.then_some(&xs[2]), case.options())
                };
                let gw = autograd::grad(
                    &[&y],
                    &[&xs[1]],
                    GradOptions {
                        grad_outputs: vec![Some(g.to(GPU))],
                        ..Default::default()
                    },
                );
                vec![
                    Tensor::from_slice(&[0.0f32], [1]),
                    gw[0].clone().unwrap().to(Device::Cpu),
                ]
            } else {
                run(case, &x, Some(&g), GPU)
            };
            let abs: [Tensor; 3] = std::array::from_fn(|k| x[k].abs().to(DType::F64));
            let abs = run(case, &abs, Some(&g.abs().to(DType::F64)), Device::Cpu);
            let k = case.products(&y_shape);
            if path == 0 {
                check_gemm(&gpu[0], &cpu[0], &abs[0], k[0], &format!("{what} y"));
                check_gemm(&gpu[1], &cpu[1], &abs[1], k[1], &format!("{what} gx"));
                check_gemm(&gpu[2], &cpu[2], &abs[2], k[2], &format!("{what} gw"));
            } else {
                check_gemm(&gpu[1], &cpu[2], &abs[2], k[2], &format!("{what} gw"));
            }
        }
    }
}

/// A forced split path refuses the forward pass and the input's gradient.
#[test]
fn the_split_path_takes_weight_gradients_only() {
    let case = CASES[1];
    let x = inputs(&case, DType::F32, 80).map(|t| t.to(GPU));
    let _forced = force(1);
    let e = catch_unwind(AssertUnwindSafe(|| {
        conv2d(&x[0], &x[1], None, case.options())
    }))
    .expect_err("a forced split forward pass");
    let m = e.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        m.contains(
            "convolution path 1 can't take this description: it computes weight gradients only"
        ),
        "{m}"
    );
}

/// Unbatched inputs and the names of the nodes on the GPU: `ConvolutionBackward0`, whose
/// gradients are recorded as `ConvolutionBackwardBackward0` (the CPU keeps its composite graph).
#[test]
fn nodes_have_pytorchs_names() {
    let case = CASES[1];
    let x = inputs(&case, DType::F32, 90).map(|t| t.to(GPU));
    let xu = x[0].select(0, 0).detach();
    xu.requires_grad_(true);
    x[1].requires_grad_(true);
    let y = conv2d(&xu, &x[1], None, case.options());
    assert_eq!(y.shape(), [5, 6, 7]);
    let f = y.grad_fn().unwrap();
    assert_eq!(f.name(), "SqueezeBackward1");
    let (next, _) = f.next_functions()[0].clone().unwrap();
    assert_eq!(next.name(), "ConvolutionBackward0");
    let grads = autograd::grad(
        &[&y],
        &[&xu, &x[1]],
        GradOptions {
            grad_outputs: vec![Some(homura::ones_with([5, 6, 7], GPU))],
            create_graph: true,
            ..Default::default()
        },
    );
    // The input's gradient goes through the backward of the unsqueeze.
    let gx = grads[0].as_ref().unwrap().grad_fn().unwrap();
    assert_eq!(gx.name(), "SqueezeBackward1");
    let (next, _) = gx.next_functions()[0].clone().unwrap();
    assert_eq!(next.name(), "ConvolutionBackwardBackward0");
    let gw = grads[1].as_ref().unwrap().grad_fn().unwrap();
    assert_eq!(gw.name(), "ConvolutionBackwardBackward0");
}

/// Gradcheck and gradgradcheck in F64 with the convolutions on the GPU (the checks need their
/// inputs on the CPU, which the function moves there and back): the first and second
/// derivatives, through `ConvolutionBackward0` and `ConvolutionBackwardBackward0` on the GPU,
/// against central differences of the GPU's own convolutions.
#[test]
fn f64_derivatives_match_central_differences() {
    for i in [1, 3, 6, 8, 10, 11, 16] {
        let case = CASES[i];
        let x = inputs(&case, DType::F64, 500 + i as u64);
        for t in &x {
            t.requires_grad_(true);
        }
        let f = move |xs: &[Tensor]| {
            let g: Vec<Tensor> = xs.iter().map(|t| t.to(GPU)).collect();
            let y = conv2d(&g[0], &g[1], case.bias.then_some(&g[2]), case.options());
            assert_eq!(y.grad_fn().unwrap().name(), "ConvolutionBackward0");
            vec![y.to(Device::Cpu)]
        };
        let options = homura::autograd::GradcheckOptions::default;
        homura::autograd::gradcheck(f, &[&x[0], &x[1], &x[2]], options())
            .unwrap_or_else(|e| panic!("case {i}: {e:?}"));
        homura::autograd::gradgradcheck(f, &[&x[0], &x[1], &x[2]], options())
            .unwrap_or_else(|e| panic!("case {i}: {e:?}"));
    }
}

/// `grad(outputs, inputs, grad_outputs)` with a graph, the gradients unwrapped (`None` stays).
fn grad_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    g: Vec<Option<Tensor>>,
) -> Vec<Option<Tensor>> {
    autograd::grad(
        outputs,
        inputs,
        GradOptions {
            grad_outputs: g,
            create_graph: true,
            allow_unused: true,
            ..Default::default()
        },
    )
}

/// The second and third derivatives on `device`, back on the CPU: with `gx, gw` the first
/// gradients of `y = conv(x, w)` for `gy` (which requires grad), the gradients of
/// `<gx, vx> + <gw, vw>` with respect to `x`, `w` and `gy` (`D(gy, vw)`, `W(vx, gy)` and
/// `F(vx, w) + F(x, vw)`), and the gradient of `<F(vx, w) + F(x, vw), u>` with respect to `x`
/// (`D(u, vw)`).
fn higher(case: &Case, t: &[Tensor; 6], device: Device) -> [Tensor; 4] {
    let [x, w, gy, vx, vw, u] = t.clone().map(|t| t.to(device).detach());
    for t in [&x, &w, &gy] {
        t.requires_grad_(true);
    }
    let y = conv2d(&x, &w, None, case.options());
    let first = grad_graph(&[&y], &[&x, &w], vec![Some(gy.clone())]);
    let (gx, gw) = (first[0].clone().unwrap(), first[1].clone().unwrap());
    let second = grad_graph(&[&gx, &gw], &[&x, &w, &gy], vec![Some(vx), Some(vw)]);
    let [dx, dw, dgy] = [0, 1, 2].map(|k| second[k].clone().unwrap());
    let third = grad_graph(&[&dgy], &[&x], vec![Some(u)]);
    [dx, dw, dgy, third[0].clone().unwrap()].map(|t| t.detach().to(Device::Cpu))
}

/// Second and third derivatives of F32 convolutions on the GPU against the CPU's composite
/// graph, for upstream gradients that aren't uniform: each is one of the three operations of
/// values that are inputs here, so each is within the GEMM class of that operation (twice the
/// products of the forward pass, plus one, for the sum of two of them).
#[test]
fn f32_higher_derivatives_are_within_the_gemm_class() {
    for i in [1, 3, 5, 9, 11, 14] {
        let case = CASES[i];
        let [x, w, _] = inputs(&case, DType::F32, 600 + i as u64);
        let y_shape = run(
            &case,
            &[x.clone(), w.clone(), normal(&[case.k], DType::F32, 1)],
            None,
            Device::Cpu,
        )[0]
        .shape();
        let t = [
            x.clone(),
            w.clone(),
            normal(&y_shape, DType::F32, 610 + i as u64),
            normal(&case.x, DType::F32, 620 + i as u64),
            normal(&case.weight(), DType::F32, 630 + i as u64),
            normal(&y_shape, DType::F32, 640 + i as u64),
        ];
        let cpu = higher(&case, &t, Device::Cpu);
        let gpu = higher(&case, &t, GPU);
        let abs = higher(
            &case,
            &t.clone().map(|t| t.abs().to(DType::F64)),
            Device::Cpu,
        );
        let k = case.products(&y_shape);
        let kf = case.x[1] / case.groups * case.kernel[0] * case.kernel[1];
        let ks = [k[1], k[2], 2 * kf + 1, k[1]];
        for (j, name) in ["d/dx", "d/dw", "d/dgy", "third"].iter().enumerate() {
            check_gemm(
                &gpu[j],
                &cpu[j],
                &abs[j],
                ks[j],
                &format!("case {i} {name}"),
            );
        }
    }
}

/// The node of the gradients computes only what is needed: the input's gradient of
/// `<gx, vx>` is zero (no work), the weight's is one `W`, the output gradient's one `F`; and
/// `<gw, vw>` gives the input's gradient with one `D`.
#[test]
fn second_order_nodes_compute_only_what_is_needed() {
    let case = CASES[2];
    let [x, w, _] = inputs(&case, DType::F32, 700).map(|t| t.to(GPU));
    let y_shape = conv2d(&x, &w, None, case.options()).shape();
    let gy = normal(&y_shape, DType::F32, 701).to(GPU);
    let (vx, vw) = (
        normal(&case.x, DType::F32, 702).to(GPU),
        normal(&case.weight(), DType::F32, 703).to(GPU),
    );
    for t in [&x, &w, &gy] {
        t.requires_grad_(true);
    }
    // [which first gradient goes on, its upstream, the input differentiated, expected calls].
    let checks: [(usize, &Tensor, usize, [i64; 3]); 4] = [
        (0, &vx, 1, [0, 0, 1]),
        (0, &vx, 2, [1, 0, 0]),
        (1, &vw, 0, [0, 1, 0]),
        (1, &vw, 2, [1, 0, 0]),
    ];
    for (k, (output, v, input, expected)) in checks.into_iter().enumerate() {
        let y = conv2d(&x, &w, None, case.options());
        let first = grad_graph(&[&y], &[&x, &w], vec![Some(gy.clone())]);
        let g = first[output].clone().unwrap();
        let before = calls();
        let second = grad_graph(&[&g], &[[&x, &w, &gy][input]], vec![Some(v.clone())]);
        let after = calls();
        assert!(second[0].is_some(), "{k}");
        let done = [0, 1, 2].map(|d| after[d] - before[d]);
        assert_eq!(done, expected, "check {k}");
    }
    // The input's gradient of <gx, vx>: gx = D(gy, w) doesn't depend on x.
    let y = conv2d(&x, &w, None, case.options());
    let first = grad_graph(&[&y], &[&x, &w], vec![Some(gy.clone())]);
    let before = calls();
    let second = grad_graph(&[first[0].as_ref().unwrap()], &[&x], vec![Some(vx.clone())]);
    assert!(second[0].is_none());
    assert_eq!(calls(), before);
}

/// The node of the gradients saves the output gradient, the input and the weight: modifying
/// one in place fails the second backward pass, a second pass without `retain_graph` fails, and
/// with it gives the same bits.
#[test]
fn second_order_saved_tensors_are_checked_and_freed() {
    let case = CASES[1];
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("a panic");
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    };
    let setup = || {
        let [x, w, _] = inputs(&case, DType::F32, 800).map(|t| t.to(GPU));
        for t in [&x, &w] {
            t.requires_grad_(true);
        }
        let (a, b) = (x.mul(1.0), w.mul(1.0));
        let y = conv2d(&a, &b, None, case.options());
        let gy = homura::ones_with(y.shape(), GPU).mul(0.5);
        let first = grad_graph(&[&y], &[&a, &b], vec![Some(gy.clone())]);
        let s = first[0].as_ref().unwrap().sum() + first[1].as_ref().unwrap().sum();
        (x, w, a, b, gy, s)
    };
    for modified in 0..3 {
        let (x, w, a, b, gy, s) = setup();
        [&a, &b, &gy][modified].add_(1.0);
        let m = message(&|| drop(autograd::grad(&[&s], &[&x, &w], Default::default())));
        assert!(
            m.contains("modified by an inplace operation"),
            "{modified}: {m}"
        );
    }
    let (x, w, _, _, _, s) = setup();
    let retained = |s: &Tensor| {
        autograd::grad(
            &[s],
            &[&x, &w],
            GradOptions {
                retain_graph: Some(true),
                ..Default::default()
            },
        )
    };
    let (g1, g2) = (retained(&s), retained(&s));
    for (a, b) in g1.iter().zip(&g2) {
        assert_eq!(
            rocm::bits(a.as_ref().unwrap()),
            rocm::bits(b.as_ref().unwrap())
        );
    }
    drop(autograd::grad(&[&s], &[&x, &w], Default::default()));
    let m = message(&|| drop(autograd::grad(&[&s], &[&x, &w], Default::default())));
    assert!(m.contains("second time"), "{m}");
}

/// The bias's gradient in half precision is the F32 sum rounded to the dtype (decision 6-4, the
/// CPU's steps), not the sum rounded to the dtype directly: sums just above a tie of the dtype
/// whose excess F32 drops round to even.
#[test]
fn half_bias_gradients_round_through_f32() {
    for (dtype, small) in [(DType::BF16, [-8, -30]), (DType::F16, [-11, -24])] {
        // 1 + 2^a + 2^b: just above the tie between 1 and the next value of the dtype, a tie in
        // F32 or below its precision.
        let g = f64s(
            &[1.0, rocm::pow2(small[0]), rocm::pow2(small[1])],
            &[1, 1, 1, 3],
        );
        let x = homura::ones_with([1, 1, 1, 3], (dtype, GPU));
        let w = homura::ones_with([1, 1, 1, 1], (dtype, GPU));
        let b = homura::zeros_with([1], (dtype, GPU));
        b.requires_grad_(true);
        let y = conv2d(&x, &w, Some(&b), Conv2dOptions::default());
        let gb = autograd::grad(
            &[&y],
            &[&b],
            GradOptions {
                grad_outputs: vec![Some(g.to((dtype, GPU)))],
                ..Default::default()
            },
        );
        assert_eq!(vals(gb[0].as_ref().unwrap()), [1.0], "{dtype}");
        // The CPU's composite convolution gives the same.
        let (xc, wc, bc) = (
            x.to(Device::Cpu),
            w.to(Device::Cpu),
            b.detach().to(Device::Cpu),
        );
        bc.requires_grad_(true);
        let yc = conv2d(&xc, &wc, Some(&bc), Conv2dOptions::default());
        let gc = autograd::grad(
            &[&yc],
            &[&bc],
            GradOptions {
                grad_outputs: vec![Some(g.to(dtype))],
                ..Default::default()
            },
        );
        assert_eq!(vals(gc[0].as_ref().unwrap()), [1.0], "{dtype} cpu");
    }
}

/// The split path sums the chunks of a weight gradient in their order: three chunks of 256 terms
/// whose sums are 2^24, 1 and 1 give (2^24 + 1) + 1 = 2^24 in F32 (each addition a tie, to
/// even), where another order would give 2^24 + 2 (and the CPU, in F64, 2^24 + 2 too).
#[test]
fn weight_gradient_chunks_are_summed_in_order() {
    let mut v = vec![0.0f32; 768];
    (v[0], v[256], v[512]) = (16777216.0, 1.0, 1.0);
    let x = Tensor::from_vec(v, [1, 1, 1, 768]).to(GPU);
    let w = homura::ones_with([1, 1, 1, 1], GPU);
    w.requires_grad_(true);
    let y = conv2d(&x, &w, None, Conv2dOptions::default());
    let gw = autograd::grad(
        &[&y],
        &[&w],
        GradOptions {
            grad_outputs: vec![Some(homura::ones_with([1, 1, 1, 768], GPU))],
            ..Default::default()
        },
    );
    assert_eq!(vals(gw[0].as_ref().unwrap()), [16777216.0]);
}

/// Second derivatives `D(gy, ggw)` and `W(ggx, gy)` detach the unused `x` and `w` (review round
/// 149, R177): when `gy` and `ggw`/`ggx` don't require grad, `dx` and `dw` don't attach a spurious
/// `ConvolutionBackwardBackward0`; and when `gy` requires grad, modifying the unused `x` or `w`
/// in place doesn't fail a third-order pass through `gy`.
#[test]
fn second_order_unused_inputs_are_detached() {
    let case = CASES[1];
    let [x, w, _] = inputs(&case, DType::F32, 900).map(|t| t.to(GPU));
    for t in [&x, &w] {
        t.requires_grad_(true);
    }
    let y = conv2d(&x, &w, None, case.options());
    let gy = normal(&y.shape(), DType::F32, 901).to(GPU); // requires_grad = false
    let first = grad_graph(&[&y], &[&x, &w], vec![Some(gy)]);
    let (gx, gw) = (first[0].clone().unwrap(), first[1].clone().unwrap());
    let ggx = normal(&case.x, DType::F32, 902).to(GPU);
    let ggw = normal(&case.weight(), DType::F32, 903).to(GPU);

    let dx = grad_graph(&[&gw], &[&x], vec![Some(ggw.clone())])[0]
        .clone()
        .unwrap();
    assert!(!dx.requires_grad());
    assert!(dx.grad_fn().is_none());

    let dw = grad_graph(&[&gx], &[&w], vec![Some(ggx.clone())])[0]
        .clone()
        .unwrap();
    assert!(!dw.requires_grad());
    assert!(dw.grad_fn().is_none());

    // With gy requiring grad, mutating the unused operand must not break d(dx)/d(gy) or d(dw)/d(gy).
    let (a, b) = (x.mul(1.0), w.mul(1.0));
    let y2 = conv2d(&a, &b, None, case.options());
    let gy2 = normal(&y2.shape(), DType::F32, 904).to(GPU);
    gy2.requires_grad_(true);
    let first2 = grad_graph(&[&y2], &[&a, &b], vec![Some(gy2.clone())]);
    let (gx2, gw2) = (first2[0].clone().unwrap(), first2[1].clone().unwrap());
    let dx2 = grad_graph(&[&gw2], &[&a], vec![Some(ggw)])[0]
        .clone()
        .unwrap();
    let dw2 = grad_graph(&[&gx2], &[&b], vec![Some(ggx)])[0]
        .clone()
        .unwrap();
    a.add_(1.0);
    b.add_(1.0);
    let dgy_from_dx = autograd::grad(&[&dx2.sum()], &[&gy2], Default::default())[0]
        .clone()
        .unwrap();
    let dgy_from_dw = autograd::grad(&[&dw2.sum()], &[&gy2], Default::default())[0]
        .clone()
        .unwrap();
    assert_eq!(dgy_from_dx.shape(), gy2.shape());
    assert_eq!(dgy_from_dw.shape(), gy2.shape());
}

/// An empty batch (`N = 0`) launches no convolution kernel in any direction and yields zero weight
/// and bias gradients.
#[test]
fn empty_batch_launches_no_kernel() {
    let x = homura::zeros_with([0, 3, 6, 6], GPU);
    let w = homura::ones_with([4, 3, 3, 3], GPU);
    let b = homura::ones_with([4], GPU);
    for t in [&x, &w, &b] {
        t.requires_grad_(true);
    }
    let before = calls();
    let y = conv2d(
        &x,
        &w,
        Some(&b),
        Conv2dOptions {
            padding: 1.into(),
            ..Default::default()
        },
    );
    let gs = autograd::grad(
        &[&y],
        &[&x, &w, &b],
        GradOptions {
            grad_outputs: vec![Some(homura::zeros_with(y.shape(), GPU))],
            ..Default::default()
        },
    );
    assert_eq!(calls(), before);
    assert_eq!(gs[0].as_ref().unwrap().shape(), [0, 3, 6, 6]);
    assert_eq!(vals(gs[1].as_ref().unwrap()), vec![0.0; 4 * 3 * 3 * 3]);
    assert_eq!(vals(gs[2].as_ref().unwrap()), vec![0.0; 4]);
}
