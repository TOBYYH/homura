//! The half-precision convolution paths on a ROCm GPU (M4 step 8): rocm-exp's WMMA kernels, each
//! forced on shapes it takes (whole tiles and tails along every dimension, several images, with
//! and without a bias, F16 and BF16), against the CPU: random values within the GEMM class of the
//! M4 plan (M4.12; see tests/rocm_conv.rs), small integers with the CPU's bits, and the padding's
//! zeros and missing terms (review round 135, R135) with the CPU's bits.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

use homura::autograd::{self, GradOptions};
use homura::nn::functional::{Conv2dOptions, Conv2dPadding, conv2d};
use homura::{DType, Device, Tensor};
use rocm::{GPU, assert_bitwise, floats, ulp, unit_roundoff};

const HALF: [DType; 2] = [DType::F16, DType::BF16];

unsafe extern "C" {
    /// Forces a convolution path on the calling thread (-1: the rules).
    fn hmr_test_force_conv_path(path: i32);
    /// The name of a path (status 0 on success).
    fn hmr_conv_path_name(path: i32, name: *mut *const c_char) -> i32;
    /// Blocks added along x to every launch of the half-precision paths on the calling thread.
    fn hmr_test_conv_extra_blocks(blocks: u32);
}

/// Adds `blocks` blocks along x to every launch of the half-precision paths on this thread until
/// dropped.
struct Extra;

fn extra_blocks(blocks: u32) -> Extra {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_conv_extra_blocks(blocks) };
    Extra
}

impl Drop for Extra {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { hmr_test_conv_extra_blocks(0) };
    }
}

/// Every path and its name.
fn paths() -> Vec<(i32, String)> {
    let mut out = vec![];
    for p in 0.. {
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: writes a pointer to a static string on success.
        if unsafe { hmr_conv_path_name(p, &mut name) } != 0 {
            break;
        }
        // SAFETY: a NUL-terminated static string.
        out.push((
            p,
            unsafe { CStr::from_ptr(name) }.to_str().unwrap().to_owned(),
        ));
    }
    out
}

/// Forces a path on this thread until dropped.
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

/// A square convolution: the input `[n, c, h, w]`, `k` output channels, the kernel, the stride
/// and the padding (on all sides), with or without a bias.
#[derive(Clone, Copy, Debug)]
struct Conv {
    x: [usize; 4],
    k: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    bias: bool,
}

impl Conv {
    fn options(&self) -> Conv2dOptions {
        Conv2dOptions {
            stride: [self.stride; 2],
            padding: Conv2dPadding::Explicit([self.pad; 2]),
            dilation: [1, 1],
            groups: 1,
        }
    }

    fn weight(&self) -> [usize; 4] {
        [self.k, self.x[1], self.kernel, self.kernel]
    }

    fn out(&self) -> [usize; 4] {
        let o = |i: usize| (i + 2 * self.pad - self.kernel) / self.stride + 1;
        [self.x[0], self.k, o(self.x[2]), o(self.x[3])]
    }

    fn forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
        conv2d(x, w, self.bias.then_some(b), self.options())
    }
}

const fn conv(
    x: [usize; 4],
    k: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    bias: bool,
) -> Conv {
    Conv {
        x,
        k,
        kernel,
        stride,
        pad,
        bias,
    }
}

/// The forward shapes a path takes, from its name (rocm-exp's configurations, csrc/conv_hf.hip):
/// several images, channel counts that are and aren't tile multiples (where the path allows),
/// output widths that end inside a tile.
fn forward_convs(name: &str) -> Vec<Conv> {
    let (family, cfg) = name.split_once(':').unwrap();
    match family {
        "c1a" => {
            let stride2 = cfg.starts_with("u:")
                || cfg.ends_with('r')
                || cfg.contains("rp")
                || cfg.contains("rs");
            if stride2 {
                // Read-skip needs V | OW: OW = 8 or 16 here (even and odd W).
                vec![
                    conv([3, 40, 15, 16], 72, 1, 2, 0, true),
                    conv([2, 96, 31, 32], 300, 1, 2, 0, false),
                    conv([1, 8, 3, 8], 1, 1, 2, 0, true),
                ]
            } else {
                vec![
                    conv([3, 40, 9, 10], 72, 1, 1, 0, true),
                    conv([2, 96, 20, 23], 300, 1, 1, 0, false),
                    conv([1, 1, 1, 1], 1, 1, 1, 0, true),
                    conv([2, 2100, 4, 5], 70, 1, 1, 0, false),
                ]
            }
        }
        "c2" => {
            if cfg.starts_with("c:") && cfg.contains("os8") {
                // Padded rows: OW not a multiple of 4; 3 x 3 stride 1 and 2.
                vec![
                    conv([2, 40, 9, 7], 72, 3, 1, 1, true),
                    conv([1, 64, 13, 13], 130, 3, 2, 1, false),
                    conv([1, 300, 5, 5], 20, 3, 1, 1, false),
                ]
            } else if cfg.starts_with("c:") {
                // The stem: 7 x 7 stride 2 padding 3, OW a multiple of 4, any C.
                vec![
                    conv([2, 3, 30, 32], 72, 7, 2, 3, true),
                    conv([1, 5, 23, 40], 130, 7, 2, 3, false),
                ]
            } else if cfg.starts_with("rp:") {
                vec![
                    conv([2, 64, 12, 16], 72, 3, 1, 1, true),
                    conv([1, 32, 7, 8], 130, 3, 1, 1, false),
                ]
            } else {
                vec![
                    conv([2, 64, 12, 16], 72, 3, 1, 1, true),
                    conv([1, 32, 7, 8], 130, 3, 1, 1, false),
                    conv([2, 32, 15, 16], 200, 3, 2, 1, true),
                    conv([1, 96, 8, 7], 64, 3, 2, 1, false),
                ]
            }
        }
        "c3" => {
            if cfg == "n:128x128pi" {
                vec![
                    conv([2, 64, 9, 10], 130, 1, 1, 0, true),
                    conv([3, 32, 15, 13], 72, 1, 2, 0, false),
                    conv([1, 1024, 7, 7], 300, 1, 1, 0, false),
                ]
            } else {
                vec![
                    conv([2, 64, 9, 10], 72, 3, 1, 1, true),
                    conv([3, 32, 15, 13], 300, 3, 2, 1, false),
                    conv([1, 512, 7, 7], 64, 3, 1, 1, true),
                ]
            }
        }
        _ => vec![],
    }
}

/// Pseudo-random values in [-2, 2) of `shape` and `dtype` on the CPU.
fn normal(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| (w.next() >> 11) as f64 * rocm::pow2(-51) - 2.0)
        .collect();
    Tensor::from_vec(v, shape).to(dtype)
}

/// Small integers times 1/4 in [-1, 1]: every product and partial sum is exact in F32, so the
/// result is the exact one rounded once, the CPU's bits.
fn small(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| ((w.next() % 9) as f64 - 4.0) * 0.25)
        .collect();
    Tensor::from_vec(v, shape).to(dtype)
}

/// The GEMM class for `gpu` against `cpu`, `abs` the operation on the absolute values and `k` the
/// products of an element.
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

/// The half-precision paths of a family prefix ("c1a", ...), with their numbers.
fn family(prefixes: &[&str]) -> Vec<(i32, String)> {
    paths()
        .into_iter()
        .filter(|(_, n)| prefixes.iter().any(|p| n.starts_with(&format!("{p}:"))))
        .collect()
}

/// Every forward path, forced, on the shapes it takes: random values within the GEMM class and
/// small integers with the CPU's bits.
#[test]
fn every_forward_path_matches_the_cpu() {
    let fwd = family(&["c1a", "c2", "c3"]);
    assert_eq!(fwd.len(), 31, "the forward paths of csrc/conv_hf.hip");
    for (path, name) in fwd {
        for (i, c) in forward_convs(&name).into_iter().enumerate() {
            for dtype in HALF {
                let what = format!("{name} {c:?} {dtype}");
                let seed = 100 * path as u64 + 10 * i as u64;
                // Random values: the GEMM class.
                let (x, w, b) = (
                    normal(&c.x, dtype, seed),
                    normal(&c.weight(), dtype, seed + 1),
                    normal(&[c.k], dtype, seed + 2),
                );
                let cpu = c.forward(&x, &w, &b);
                let gpu = {
                    let _f = force(path);
                    c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                };
                let abs = c.forward(
                    &x.abs().to(DType::F64),
                    &w.abs().to(DType::F64),
                    &b.abs().to(DType::F64),
                );
                let k = c.x[1] * c.kernel * c.kernel + c.bias as usize;
                check_gemm(&gpu.to(Device::Cpu), &cpu, &abs, k, &what);
                // Small integers: the CPU's bits.
                let (x, w, b) = (
                    small(&c.x, dtype, seed + 3),
                    small(&c.weight(), dtype, seed + 4),
                    small(&[c.k], dtype, seed + 5),
                );
                let cpu = c.forward(&x, &w, &b);
                let gpu = {
                    let _f = force(path);
                    c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                };
                assert_bitwise(&gpu, &cpu, &format!("{what} small integers"));
            }
        }
    }
}

/// The forward paths with padding take its zeros as terms: an infinite weight gives NaN where its
/// tap reads the padding (0 * inf), as on the CPU; other outputs stay finite.
#[test]
fn forward_padding_zeros_are_terms() {
    for (path, name) in family(&["c2", "c3"]) {
        for (i, c) in forward_convs(&name)
            .into_iter()
            .filter(|c| c.pad > 0)
            .enumerate()
        {
            for dtype in HALF {
                let what = format!("{name} {c:?} {dtype}");
                let x = small(&c.x, dtype, 7 + i as u64);
                // Weight (o, any, 0, 0) is infinite for odd o: the top-left tap, which reads the
                // padding at the first output row and column.
                let mut wv = floats(&small(&c.weight(), dtype, 8 + i as u64));
                let per = c.x[1] * c.kernel * c.kernel;
                for o in (1..c.k).step_by(2) {
                    wv[o * per] = f64::INFINITY;
                }
                let w = Tensor::from_vec(wv, c.weight()).to(dtype);
                let b = small(&[c.k], dtype, 9);
                let cpu = c.forward(&x, &w, &b);
                let gpu = {
                    let _f = force(path);
                    c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                };
                assert_bitwise(&gpu, &cpu, &what);
            }
        }
    }
}

/// The gradient of the input for the output gradient `g` (only the input requires a gradient,
/// so only it is computed), on `x`'s device, with `path` forced for the backward pass only.
fn input_grad(c: &Conv, x: &Tensor, w: &Tensor, g: &Tensor, path: Option<i32>) -> Tensor {
    let x = x.detach();
    x.requires_grad_(true);
    let y = conv2d(&x, w, None, c.options());
    let _f = path.map(force);
    autograd::grad(
        &[&y],
        &[&x],
        GradOptions {
            grad_outputs: vec![Some(g.clone())],
            ..Default::default()
        },
    )[0]
    .clone()
    .unwrap()
}

/// Shapes for the gradient paths: every geometry the K9 rules cover, channel counts that the
/// paths take (K_out a multiple of 32, C of 8) and that aren't tile multiples, odd and even
/// widths, one and several images.
const GRAD_CONVS: [Conv; 10] = [
    conv([2, 40, 9, 10], 64, 1, 1, 0, false),
    conv([1, 96, 7, 7], 96, 1, 1, 0, false),
    conv([2, 40, 15, 16], 64, 1, 2, 0, false),
    conv([1, 64, 14, 13], 96, 1, 2, 0, false),
    conv([2, 40, 9, 12], 64, 3, 1, 1, false),
    conv([1, 64, 7, 8], 96, 3, 1, 1, false),
    conv([1, 24, 9, 10], 32, 3, 1, 1, false),
    conv([2, 40, 15, 16], 64, 3, 2, 1, false),
    conv([1, 32, 14, 13], 96, 3, 2, 1, false),
    conv([3, 16, 6, 6], 32, 3, 2, 1, false),
];

/// Runs `f` and returns false if it panicked because the forced path refused the description.
fn accepted(f: impl FnOnce()) -> bool {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => true,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(msg.contains("can't take this description"), "{msg}");
            false
        }
    }
}

/// Every path of the input's gradient, forced, on the shapes it takes: random values within the
/// GEMM class (at most K_out * kh * kw products) and small integers with the CPU's bits.
#[test]
fn every_input_gradient_path_matches_the_cpu() {
    let bwd = family(&["c5", "c5n", "c5r"]);
    assert_eq!(bwd.len(), 22, "the paths of csrc/conv_hb.hip");
    for (path, name) in bwd {
        let mut taken = 0;
        for (i, c) in GRAD_CONVS.iter().enumerate() {
            let ok = accepted(|| {
                for dtype in HALF {
                    let what = format!("{name} {c:?} {dtype}");
                    let seed = 100 * path as u64 + 10 * i as u64;
                    let (x, w, g) = (
                        normal(&c.x, dtype, seed),
                        normal(&c.weight(), dtype, seed + 1),
                        normal(&c.out(), dtype, seed + 2),
                    );
                    let cpu = input_grad(c, &x, &w, &g, None);
                    let gpu = input_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    let f64s = |t: &Tensor| t.abs().to(DType::F64);
                    let abs = input_grad(c, &f64s(&x), &f64s(&w), &f64s(&g), None);
                    let k = c.k * c.kernel * c.kernel;
                    check_gemm(&gpu.to(Device::Cpu), &cpu, &abs, k, &what);
                    let (x, w, g) = (
                        small(&c.x, dtype, seed + 3),
                        small(&c.weight(), dtype, seed + 4),
                        small(&c.out(), dtype, seed + 5),
                    );
                    let cpu = input_grad(c, &x, &w, &g, None);
                    let gpu = input_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    assert_bitwise(&gpu, &cpu, &format!("{what} small integers"));
                }
            });
            taken += ok as usize;
        }
        assert!(taken >= 2, "{name} took {taken} of the shapes");
    }
}

/// The input's gradient sums only the terms that exist (R135): an infinite weight at a tap
/// whose output position is outside (the border) or skipped by the stride adds no NaN there,
/// while it does where the term exists, as on the CPU.
#[test]
fn input_gradients_skip_the_missing_terms() {
    for (path, name) in family(&["c5", "c5n", "c5r"]) {
        for (i, c) in GRAD_CONVS.iter().enumerate() {
            accepted(|| {
                for dtype in HALF {
                    let what = format!("{name} {c:?} {dtype}");
                    let x = small(&c.x, dtype, 20 + i as u64);
                    // Weight (any, c, 0, 0) infinite for odd input channels c; another one in the
                    // middle tap of channel 0 (3 x 3).
                    let mut wv = floats(&small(&c.weight(), dtype, 21 + i as u64));
                    let kk = c.kernel * c.kernel;
                    for ci in (1..c.x[1]).step_by(2) {
                        wv[ci * kk] = f64::INFINITY;
                    }
                    wv[(c.k / 2 * c.x[1]) * kk + kk / 2] = f64::NEG_INFINITY;
                    let w = Tensor::from_vec(wv, c.weight()).to(dtype);
                    let g = small(&c.out(), dtype, 22 + i as u64);
                    let cpu = input_grad(c, &x, &w, &g, None);
                    let gpu = input_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    assert_bitwise(&gpu, &cpu, &what);
                }
            });
        }
    }
}

/// The gradient of the weight for the output gradient `g` (only the weight requires a
/// gradient), with `path` forced for the backward pass only.
fn weight_grad(c: &Conv, x: &Tensor, w: &Tensor, g: &Tensor, path: Option<i32>) -> Tensor {
    let w = w.detach();
    w.requires_grad_(true);
    let y = conv2d(x, &w, None, c.options());
    let _f = path.map(force);
    autograd::grad(
        &[&y],
        &[&w],
        GradOptions {
            grad_outputs: vec![Some(g.clone())],
            ..Default::default()
        },
    )[0]
    .clone()
    .unwrap()
}

/// The gradient shapes, 1 x 1 ones whose OH * OW and OW are multiples of 8 (the 8-wide loads of
/// c6n), and stems (C = 3, the C * 49 <= 160 of c6t's stem configurations).
fn weight_convs() -> Vec<Conv> {
    let mut v = GRAD_CONVS.to_vec();
    v.extend([
        conv([2, 40, 8, 10], 64, 1, 1, 0, false),
        conv([1, 24, 16, 15], 32, 1, 2, 0, false),
        conv([2, 3, 30, 32], 64, 7, 2, 3, false),
        conv([1, 3, 20, 21], 32, 7, 2, 3, false),
        conv([1, 512, 7, 7], 32, 3, 1, 1, false),
    ]);
    v
}

/// Every path of the weight's gradient, forced, on the shapes it takes (with the split the rules
/// give it there, or none): random values within the GEMM class (N * OH * OW products) and small
/// integers with the CPU's bits.
#[test]
fn every_weight_gradient_path_matches_the_cpu() {
    let wrw = family(&["c6n", "c6t", "c6g"]);
    assert_eq!(wrw.len(), 23, "the paths of csrc/conv_hw.hip");
    for (path, name) in wrw {
        let mut taken = 0;
        for (i, c) in weight_convs().iter().enumerate() {
            let ok = accepted(|| {
                for dtype in HALF {
                    let what = format!("{name} {c:?} {dtype}");
                    let seed = 100 * path as u64 + 10 * i as u64;
                    let (x, w, g) = (
                        normal(&c.x, dtype, seed),
                        normal(&c.weight(), dtype, seed + 1),
                        normal(&c.out(), dtype, seed + 2),
                    );
                    let cpu = weight_grad(c, &x, &w, &g, None);
                    let gpu = weight_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    let f64s = |t: &Tensor| t.abs().to(DType::F64);
                    let abs = weight_grad(c, &f64s(&x), &f64s(&w), &f64s(&g), None);
                    let o = c.out();
                    check_gemm(&gpu.to(Device::Cpu), &cpu, &abs, o[0] * o[2] * o[3], &what);
                    let (x, w, g) = (
                        small(&c.x, dtype, seed + 3),
                        small(&c.weight(), dtype, seed + 4),
                        small(&c.out(), dtype, seed + 5),
                    );
                    let cpu = weight_grad(c, &x, &w, &g, None);
                    let gpu = weight_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    assert_bitwise(&gpu, &cpu, &format!("{what} small integers"));
                }
            });
            taken += ok as usize;
        }
        assert!(taken >= 2, "{name} took {taken} of the shapes");
    }
}

/// The weight's gradient takes the padding's zeros as terms: an infinite output gradient at
/// (0, 0) meets the padding for the taps that read outside (0 * inf = NaN), as on the CPU.
#[test]
fn weight_gradient_padding_zeros_are_terms() {
    for (path, name) in family(&["c6t", "c6g"]) {
        for (i, c) in weight_convs().iter().enumerate().filter(|(_, c)| c.pad > 0) {
            accepted(|| {
                for dtype in HALF {
                    let what = format!("{name} {c:?} {dtype}");
                    let x = small(&c.x, dtype, 30 + i as u64);
                    let w = small(&c.weight(), dtype, 31 + i as u64);
                    let mut gv = floats(&small(&c.out(), dtype, 32 + i as u64));
                    let o = c.out();
                    let plane = o[2] * o[3];
                    for k in (1..o[1]).step_by(2) {
                        gv[k * plane] = f64::INFINITY;
                    }
                    let g = Tensor::from_vec(gv, o).to(dtype);
                    let cpu = weight_grad(c, &x, &w, &g, None);
                    let gpu = weight_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), Some(path));
                    assert_bitwise(&gpu, &cpu, &what);
                }
            });
        }
    }
}

/// Half-precision tensors that are contiguous but start at an address that isn't 16-byte aligned
/// (a view at an offset of 1 to 7 elements) are copied before the WMMA paths read them (decision
/// 8-3): forced paths of each direction take them and give the bits of the aligned inputs.
#[test]
fn unaligned_half_inputs_are_copied_for_the_wmma_paths() {
    let c = conv([2, 64, 12, 16], 64, 3, 1, 1, false);
    let numbers = |names: &[&str]| -> Vec<i32> {
        let all = paths();
        names
            .iter()
            .map(|n| all.iter().find(|(_, m)| m == n).unwrap().0)
            .collect()
    };
    let [fwd, bwd, wrw] = numbers(&["c2:r:64x64v4h", "c5:b:128x64pi", "c6t:t:64x96p"])[..] else {
        unreachable!()
    };
    for dtype in HALF {
        let (x, w, g) = (
            normal(&c.x, dtype, 40),
            normal(&c.weight(), dtype, 41),
            normal(&c.out(), dtype, 42),
        );
        // The same values at an offset of `o` elements in a larger buffer: contiguous views.
        let shifted = |t: &Tensor, o: usize| {
            let n = t.shape().iter().product::<usize>();
            let mut v = vec![0.0; o];
            v.extend(floats(t));
            let flat = Tensor::from_vec(v, [o + n]).to(dtype).to(GPU);
            flat.narrow(0, o as i64, n).reshape(t.shape())
        };
        let (xg, wg, gg) = (x.to(GPU), w.to(GPU), g.to(GPU));
        let y = {
            let _f = force(fwd);
            c.forward(&xg, &wg, &wg)
        };
        let gx = input_grad(&c, &xg, &wg, &gg, Some(bwd));
        let gw = weight_grad(&c, &xg, &wg, &gg, Some(wrw));
        for o in 1..8 {
            let (xs, ws, gs) = (shifted(&x, o), shifted(&w, o), shifted(&g, o));
            assert!(xs.is_contiguous());
            let ys = {
                let _f = force(fwd);
                c.forward(&xs, &ws, &ws)
            };
            assert_bitwise(
                &ys,
                &y.to(Device::Cpu),
                &format!("{dtype} forward offset {o}"),
            );
            let gxs = input_grad(&c, &xs, &ws, &gs, Some(bwd));
            assert_bitwise(
                &gxs,
                &gx.to(Device::Cpu),
                &format!("{dtype} input's gradient offset {o}"),
            );
            let gws = weight_grad(&c, &xs, &ws, &gs, Some(wrw));
            assert_bitwise(
                &gws,
                &gw.to(Device::Cpu),
                &format!("{dtype} weight's gradient offset {o}"),
            );
        }
    }
}

/// Every half-precision path ignores the blocks past its work (the padding of the dispatch slow
/// window adds them along x): with 1 and 37 more blocks in every launch, each path gives the bits
/// it gives without them, in each direction.
#[test]
fn every_path_ignores_extra_blocks() {
    let forward: Vec<Conv> = family(&["c1a", "c2", "c3"])
        .iter()
        .flat_map(|(_, n)| forward_convs(n))
        .collect();
    for (path, name) in family(&["c1a", "c2", "c3", "c5", "c5n", "c5r", "c6n", "c6t", "c6g"]) {
        let fwd = name.starts_with("c1a") || name.starts_with("c2") || name.starts_with("c3");
        let bwd = name.starts_with("c5");
        let shapes: Vec<Conv> = if fwd { forward.clone() } else { weight_convs() };
        let mut taken = 0;
        for (i, c) in shapes.iter().enumerate() {
            taken += accepted(|| {
                let dtype = DType::BF16;
                let (x, w, g) = (
                    normal(&c.x, dtype, 50 + i as u64).to(GPU),
                    normal(&c.weight(), dtype, 51 + i as u64).to(GPU),
                    normal(&c.out(), dtype, 52 + i as u64).to(GPU),
                );
                let b = normal(&[c.k], dtype, 53).to(GPU);
                let run = || {
                    if fwd {
                        let _f = force(path);
                        c.forward(&x, &w, &b)
                    } else if bwd {
                        input_grad(c, &x, &w, &g, Some(path))
                    } else {
                        weight_grad(c, &x, &w, &g, Some(path))
                    }
                };
                let plain = run().to(Device::Cpu);
                for blocks in [1, 37] {
                    let _e = extra_blocks(blocks);
                    assert_bitwise(
                        &run(),
                        &plain,
                        &format!("{name} {c:?} with {blocks} more blocks"),
                    );
                }
            }) as usize;
        }
        assert!(taken >= 1, "{name}");
    }
}

/// Shapes whose rule choices split their sums (split-K of the forward pass and of the input's
/// gradient, "/sS" and "/gKG" of the weight's: c6n /s2, c6t /g2/s8) and the paths the rules
/// choose for them, per direction, as the log names them (without the split; rocm-exp
/// conv/k9b_rules.py).
const SPLIT_CONVS: [(Conv, [&str; 3]); 5] = [
    (
        conv([1, 2048, 7, 7], 512, 1, 1, 0, false),
        [
            "c1a:128x64v4s8p1k2",
            "c5n:t:32x64v1a2p2k2",
            "c6n:n:128x128pu1",
        ],
    ),
    (
        conv([1, 512, 7, 7], 512, 3, 1, 1, false),
        ["c2:c:64x64v4hos8p", "c5n:t:128x64v1a4p2", "c6t:t:128x192p"],
    ),
    (
        conv([1, 256, 14, 14], 256, 3, 1, 1, false),
        ["c3:n:64x64s4pk2", "c5:b:64x64s4pk2", "c6t:t:64x96p"],
    ),
    (
        conv([1, 512, 28, 28], 2048, 1, 1, 0, false),
        ["c1a:32x64v4w2p2k2", "c5n:t:32x64v1a2s4p2k2", "c6n:n:64x64p"],
    ),
    (
        conv([8, 64, 56, 56], 64, 3, 1, 1, false),
        ["c2:r:64x64v4h", "c5r:rb:64x64v4h", "c6t:t:64x192p/g2"],
    ),
];

/// The forward pass and both gradients of `SPLIT_CONVS` on the GPU by the rules.
fn split_results() -> Vec<Tensor> {
    let mut out = vec![];
    for (i, (c, _)) in SPLIT_CONVS.iter().enumerate() {
        let dtype = if i % 2 == 0 { DType::F16 } else { DType::BF16 };
        let (x, w, g, b) = (
            normal(&c.x, dtype, 60 + i as u64).to(GPU),
            normal(&c.weight(), dtype, 61 + i as u64).to(GPU),
            normal(&c.out(), dtype, 62 + i as u64).to(GPU),
            normal(&[c.k], dtype, 63).to(GPU),
        );
        out.push(c.forward(&x, &w, &b));
        out.push(input_grad(c, &x, &w, &g, None));
        out.push(weight_grad(c, &x, &w, &g, None));
    }
    out
}

/// The rules' split paths give the same bits in two runs and in another process, which logs the
/// choices with `HOMURA_ROCM_CONV_LOG=1`: the paths of `SPLIT_CONVS` (the selection depends on the
/// description only).
#[test]
fn split_paths_give_the_same_bits_in_every_run_and_process() {
    const NAME: &str = "split_paths_give_the_same_bits_in_every_run_and_process";
    if std::env::var_os("HOMURA_ROCM_CONV_LOG").is_some() {
        for t in split_results() {
            println!("bits {:?}", rocm::bits(&t));
        }
        return;
    }
    let (first, second) = (split_results(), split_results());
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
    let chosen: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("homura: conv2d"))
        .map(|l| l.rsplit(" -> ").next().unwrap())
        .collect();
    let expected: Vec<&str> = SPLIT_CONVS
        .iter()
        .flat_map(|(_, p)| p.iter().copied())
        .collect();
    assert_eq!(chosen, expected);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let theirs: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.find("bits [").map(|i| &l[i..]))
        .collect();
    let ours: Vec<String> = first
        .iter()
        .map(|t| format!("bits {:?}", rocm::bits(t)))
        .collect();
    assert_eq!(theirs, ours);
}

/// Weight-gradient shapes on which the rules split the sum at run time ("/sS", which a forced
/// path doesn't get: the split belongs to the rule's choice), one per kind of split: c6n
/// at stride 1, through its stride-2 copy and with the fused read-skip ("/r"), c6t with and
/// without block groups ("/gKG"), and c6t's stem. `src/backend/rocm/tests.rs`
/// (`half_conv_weight_splits_are_the_rules`) checks that the rules choose these splits here.
const WEIGHT_SPLIT_CONVS: [Conv; 10] = [
    conv([1, 256, 28, 28], 256, 1, 1, 0, false),
    conv([1, 64, 28, 28], 128, 1, 1, 0, false),
    conv([1, 64, 56, 56], 64, 1, 1, 0, false),
    conv([8, 64, 56, 56], 128, 1, 2, 0, false),
    conv([32, 32, 56, 56], 32, 1, 2, 0, false),
    conv([1, 32, 32, 32], 32, 3, 1, 1, false),
    conv([8, 64, 14, 14], 64, 3, 1, 1, false),
    conv([8, 32, 56, 56], 32, 3, 1, 1, false),
    conv([1, 3, 64, 64], 64, 7, 2, 3, false),
    conv([8, 3, 64, 64], 64, 7, 2, 3, false),
];

/// The rules' split weight gradients match the CPU: random values within the GEMM class and small
/// integers with the CPU's bits (every split is a term of the sum, added in order).
#[test]
fn weight_gradient_splits_match_the_cpu() {
    for (i, c) in WEIGHT_SPLIT_CONVS.iter().enumerate() {
        for dtype in HALF {
            let what = format!("{c:?} {dtype}");
            let seed = 7000 + 10 * i as u64;
            let (x, w, g) = (
                normal(&c.x, dtype, seed),
                normal(&c.weight(), dtype, seed + 1),
                normal(&c.out(), dtype, seed + 2),
            );
            let cpu = weight_grad(c, &x, &w, &g, None);
            let gpu = weight_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), None);
            let f64s = |t: &Tensor| t.abs().to(DType::F64);
            let abs = weight_grad(c, &f64s(&x), &f64s(&w), &f64s(&g), None);
            let o = c.out();
            check_gemm(&gpu.to(Device::Cpu), &cpu, &abs, o[0] * o[2] * o[3], &what);
            let (x, w, g) = (
                small(&c.x, dtype, seed + 3),
                small(&c.weight(), dtype, seed + 4),
                small(&c.out(), dtype, seed + 5),
            );
            let cpu = weight_grad(c, &x, &w, &g, None);
            let gpu = weight_grad(c, &x.to(GPU), &w.to(GPU), &g.to(GPU), None);
            assert_bitwise(&gpu, &cpu, &format!("{what} small integers"));
        }
    }
}

/// Every forward path rounds once (review/M4.md step 8, section 6 item 4): the centre tap of
/// channel 0 weighs 1 and that of channel 1 weighs 2^-11 on inputs of ones, with a bias of -1,
/// so every output is exactly 2^-11 (exact in F32); a partial sum rounded to half precision
/// before the bias (1 + 2^-11 rounds to 1 in F16 and BF16) or the bias added after the rounding
/// gives 0. The two terms share the first K tile, so a split path has them in one split.
#[test]
fn every_forward_path_rounds_once() {
    let tiny = rocm::pow2(-11);
    for (path, name) in family(&["c1a", "c2", "c3"]) {
        let mut taken = 0;
        for c in forward_convs(&name).into_iter().filter(|c| c.x[1] >= 2) {
            let c = Conv { bias: true, ..c };
            let (per, ctr) = (c.x[1] * c.kernel * c.kernel, c.kernel / 2);
            let mut wv = vec![0.0; c.k * per];
            for o in 0..c.k {
                wv[o * per + ctr * c.kernel + ctr] = 1.0;
                wv[o * per + c.kernel * c.kernel + ctr * c.kernel + ctr] = tiny;
            }
            for dtype in HALF {
                let what = format!("{name} {c:?} {dtype}");
                let x = homura::ones_with(c.x, dtype);
                let w = Tensor::from_vec(wv.clone(), c.weight()).to(dtype);
                let b = homura::full_with([c.k], -1.0, dtype);
                let cpu = c.forward(&x, &w, &b);
                assert!(floats(&cpu).iter().all(|&v| v == tiny), "{what}: the CPU");
                let gpu = {
                    let _f = force(path);
                    c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                };
                assert_bitwise(&gpu, &cpu, &what);
            }
            taken += 1;
        }
        assert!(taken >= 1, "{name}");
    }
}

/// `t` on the GPU as a contiguous view into a larger allocation whose elements before and after
/// it are NaN (an offset of 64 elements keeps it 16-byte aligned, so no copy is made).
fn inside_nans(t: &Tensor) -> Tensor {
    const MARGIN: usize = 64;
    let n = t.shape().iter().product::<usize>();
    let mut v = vec![f64::NAN; MARGIN];
    v.extend(floats(t));
    v.extend([f64::NAN; MARGIN]);
    let flat = Tensor::from_vec(v, [n + 2 * MARGIN]).to(t.dtype()).to(GPU);
    let view = flat.narrow(0, MARGIN as i64, n).reshape(t.shape());
    assert!(view.is_contiguous());
    view
}

/// Every path reads only its operands (review/M4.md step 8, section 6 item 5): with every operand
/// inside an allocation that holds NaN before and after it, each path gives the bits it gives on
/// operands of their own, so the tails of K and of the tiles are masked on both sides and the
/// buffer ranges are the tensors', not the allocation's.
#[test]
fn every_path_reads_only_its_operands() {
    for (path, name) in family(&["c1a", "c2", "c3", "c5", "c5n", "c5r", "c6n", "c6t", "c6g"]) {
        let fwd = ["c1a:", "c2:", "c3:"].iter().any(|p| name.starts_with(p));
        let bwd = name.starts_with("c5");
        let shapes: Vec<Conv> = if fwd {
            forward_convs(&name)
        } else if bwd {
            GRAD_CONVS.to_vec()
        } else {
            weight_convs()
        };
        let mut taken = 0;
        for (i, c) in shapes.iter().enumerate() {
            let dtype = HALF[i % 2];
            let seed = 9000 + 10 * path as u64 + i as u64;
            let (x, w, g, b) = (
                normal(&c.x, dtype, seed),
                normal(&c.weight(), dtype, seed + 1),
                normal(&c.out(), dtype, seed + 2),
                normal(&[c.k], dtype, seed + 3),
            );
            let run = |x: &Tensor, w: &Tensor, g: &Tensor, b: &Tensor| {
                if fwd {
                    let _f = force(path);
                    c.forward(x, w, b)
                } else if bwd {
                    input_grad(c, x, w, g, Some(path))
                } else {
                    weight_grad(c, x, w, g, Some(path))
                }
            };
            let mut own = None;
            if !accepted(|| own = Some(run(&x.to(GPU), &w.to(GPU), &g.to(GPU), &b.to(GPU)))) {
                continue;
            }
            let theirs = run(
                &inside_nans(&x),
                &inside_nans(&w),
                &inside_nans(&g),
                &inside_nans(&b),
            );
            assert_bitwise(
                &theirs,
                &own.unwrap().to(Device::Cpu),
                &format!("{name} {c:?} {dtype}"),
            );
            taken += 1;
        }
        assert!(taken >= 1, "{name}");
    }
}

/// `create_graph` gradients for the first derivatives.
fn grad_graph(outputs: &[&Tensor], inputs: &[&Tensor], g: Vec<Option<Tensor>>) -> Vec<Tensor> {
    autograd::grad(
        outputs,
        inputs,
        GradOptions {
            grad_outputs: g,
            create_graph: true,
            ..Default::default()
        },
    )
    .into_iter()
    .map(Option::unwrap)
    .collect()
}

/// The second derivatives on `device`, back on the CPU: with `gx, gw` the first gradients of
/// `y = conv(x, w)` for `gy`, the gradients of `<gx, vx> + <gw, vw>` with respect to `x`, `w`
/// and `gy` (`D(gy, vw)`, `W(vx, gy)` and `F(vx, w) + F(x, vw)`).
fn second(c: &Conv, t: &[Tensor; 5], device: Device) -> [Tensor; 3] {
    let [x, w, gy, vx, vw] = t.clone().map(|t| t.to(device).detach());
    for t in [&x, &w, &gy] {
        t.requires_grad_(true);
    }
    let y = conv2d(&x, &w, None, c.options());
    let first = grad_graph(&[&y], &[&x, &w], vec![Some(gy.clone())]);
    let s = grad_graph(
        &[&first[0], &first[1]],
        &[&x, &w, &gy],
        vec![Some(vx), Some(vw)],
    );
    [0, 1, 2].map(|k| s[k].detach().to(Device::Cpu))
}

/// Second derivatives of F16 and BF16 convolutions whose three directions take the WMMA paths
/// (`src/backend/rocm/tests.rs`, `half_conv_second_order_shapes_take_the_wmma_paths`) against
/// the CPU's composite graph: `D` and `W` within their GEMM class, `F(vx, w) + F(x, vw)` within
/// the class of the sum of the two (twice the products of the forward pass, plus one) and, as
/// each of the two is rounded to the dtype before the sum (on the CPU as well), one spacing of
/// the dtype at `|F(vx, w)| + |F(x, vw)|` for each (the two can cancel: their bits may differ by
/// one spacing each while the sum is much smaller).
#[test]
fn half_second_derivatives_match_the_cpu() {
    for (i, c) in [
        conv([2, 64, 8, 8], 64, 3, 1, 1, false),
        conv([2, 64, 8, 8], 64, 1, 1, 0, false),
        conv([2, 64, 16, 16], 64, 3, 2, 1, false),
    ]
    .iter()
    .enumerate()
    {
        for dtype in HALF {
            let seed = 9500 + 10 * i as u64;
            let t = [
                normal(&c.x, dtype, seed),
                normal(&c.weight(), dtype, seed + 1),
                normal(&c.out(), dtype, seed + 2),
                normal(&c.x, dtype, seed + 3),
                normal(&c.weight(), dtype, seed + 4),
            ];
            let cpu = second(c, &t, Device::Cpu);
            let gpu = second(c, &t, GPU);
            let abs = second(c, &t.clone().map(|t| t.abs().to(DType::F64)), Device::Cpu);
            let o = c.out();
            let kf = c.x[1] * c.kernel * c.kernel;
            let ks = [c.k * c.kernel * c.kernel, o[0] * o[2] * o[3], 2 * kf + 1];
            for (j, name) in ["d/dx", "d/dw"].iter().enumerate() {
                check_gemm(
                    &gpu[j],
                    &cpu[j],
                    &abs[j],
                    ks[j],
                    &format!("{c:?} {dtype} {name}"),
                );
            }
            let (g, cp, a) = (floats(&gpu[2]), floats(&cpu[2]), floats(&abs[2]));
            let eps = unit_roundoff(dtype);
            for e in 0..g.len() {
                let bound = 2.0 * ks[2] as f64 * eps * a[e]
                    + ulp(dtype, g[e].abs().max(cp[e].abs()))
                    + 2.0 * ulp(dtype, a[e]);
                assert!(
                    (g[e] - cp[e]).abs() <= bound,
                    "{c:?} {dtype} d/dgy: element {e}: gpu {} cpu {} bound {bound}",
                    g[e],
                    cp[e]
                );
            }
        }
    }
}

/// Secondary WMMA fallbacks on extrapolated shapes (odd widths, C > 512, P % 8 != 0), HIP grid
/// limits (N > 65535, K > 65535 * 64), empty-batch weight gradients, and unaligned biases /
/// non-WMMA shapes all match the CPU (review round 151, R182 / R183 / Opts 1 & 3).
#[test]
fn half_conv_fallbacks_grid_limits_and_edge_cases_match_the_cpu() {
    // Secondary WMMA fallbacks: F 3 x 3 odd W (c3), D 3 x 3 odd W (c5), W 1 x 1 P % 8 != 0 (c6n
    // U = 1 with inherited split), W 3 x 3 C > 512 (c6t).
    let f_odd = conv([2, 64, 9, 11], 64, 3, 1, 1, true);
    let w_p25 = conv([8, 64, 5, 5], 64, 1, 1, 0, false);
    let w_c520 = conv([2, 520, 7, 7], 32, 3, 1, 1, false);
    for dtype in HALF {
        let (x, w, b) = (
            small(&f_odd.x, dtype, 9600),
            small(&f_odd.weight(), dtype, 9601),
            small(&[f_odd.k], dtype, 9602),
        );
        let cpu = f_odd.forward(&x, &w, &b);
        let gpu = f_odd.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU));
        assert_bitwise(&gpu, &cpu, &format!("F odd W {dtype}"));

        // Unaligned bias (offset 1): bias doesn't need 16-byte alignment (Opt 3).
        let mut bv = vec![0.0];
        bv.extend(floats(&b));
        let b_unaligned = Tensor::from_vec(bv, [f_odd.k + 1])
            .to(dtype)
            .to(GPU)
            .narrow(0, 1, f_odd.k);
        let gpu_ub = f_odd.forward(&x.to(GPU), &w.to(GPU), &b_unaligned);
        assert_bitwise(&gpu_ub, &cpu, &format!("F unaligned bias {dtype}"));

        let g = small(&f_odd.out(), dtype, 9603);
        let cpu_gx = input_grad(&f_odd, &x, &w, &g, None);
        let gpu_gx = input_grad(&f_odd, &x.to(GPU), &w.to(GPU), &g.to(GPU), None);
        assert_bitwise(&gpu_gx, &cpu_gx, &format!("D odd W {dtype}"));

        let (x2, w2, g2) = (
            small(&w_p25.x, dtype, 9610),
            small(&w_p25.weight(), dtype, 9611),
            small(&w_p25.out(), dtype, 9612),
        );
        let cpu_gw = weight_grad(&w_p25, &x2, &w2, &g2, None);
        let gpu_gw = weight_grad(&w_p25, &x2.to(GPU), &w2.to(GPU), &g2.to(GPU), None);
        assert_bitwise(&gpu_gw, &cpu_gw, &format!("W P=25 fallback {dtype}"));

        let (x3, w3, g3) = (
            small(&w_c520.x, dtype, 9620),
            small(&w_c520.weight(), dtype, 9621),
            small(&w_c520.out(), dtype, 9622),
        );
        let cpu_gw3 = weight_grad(&w_c520, &x3, &w3, &g3, None);
        let gpu_gw3 = weight_grad(&w_c520, &x3.to(GPU), &w3.to(GPU), &g3.to(GPU), None);
        assert_bitwise(&gpu_gw3, &cpu_gw3, &format!("W C=520 fallback {dtype}"));
    }

    // HIP grid.z > 65535 (R182): falls back to c7x instead of hipErrorInvalidConfiguration.
    let x_big_n = homura::ones_with([65537, 32, 1, 1], (DType::F16, GPU));
    let w_big_n = homura::ones_with([32, 32, 1, 1], (DType::F16, GPU));
    let y_big_n = conv2d(&x_big_n, &w_big_n, None, Conv2dOptions::default());
    assert_eq!(y_big_n.shape(), [65537, 32, 1, 1]);
    let y_sample: Vec<f32> = y_big_n
        .narrow(0, 65536, 1)
        .to(Device::Cpu)
        .to(DType::F32)
        .to_vec();
    assert!(y_sample.iter().all(|&v| v == 32.0));

    // HIP grid.y > 65535 on 64-row tile (R182): falls back to 128-row WMMA tile cleanly.
    let x_big_k = homura::ones_with([1, 1, 1, 1], (DType::F16, GPU));
    let w_big_k = homura::ones_with([4_200_000, 1, 1, 1], (DType::F16, GPU));
    let g_big_k = homura::ones_with([1, 4_200_000, 1, 1], (DType::F16, GPU));
    let gw_big_k = weight_grad(
        &conv([1, 1, 1, 1], 4_200_000, 1, 1, 0, false),
        &x_big_k,
        &w_big_k,
        &g_big_k,
        None,
    );
    assert_eq!(gw_big_k.shape(), [4_200_000, 1, 1, 1]);
    let gw_sample: Vec<f32> = gw_big_k
        .narrow(0, 4_199_999, 1)
        .to(Device::Cpu)
        .to(DType::F32)
        .to_vec();
    assert_eq!(gw_sample, vec![1.0]);
}
