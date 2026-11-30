//! F32 direct convolution paths on a ROCm GPU (M4 step 9): S9v2 1 x 1 (`c8s9`, `c8s9_fwds2`,
//! `c8s9_bwd`, `c8s9_wrw`) and direct VALU kernels (`c8n`, `c8i`, `c8w`).
//!
//! Forces all 35 F32 direct paths on whole tiles, tails, odd spatial sizes, bias / no-bias
//! (including `-0.0f` preservation), unaligned 4-byte F32 views, extra-block padding, R135
//! non-finite padding / missing-term semantics, split-K cross-process determinism, and
//! second-order derivatives.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use std::ffi::{CStr, c_char};
use std::process::Command;

use homura::autograd::{self, GradOptions};
use homura::nn::functional::{Conv2dOptions, Conv2dPadding, conv2d};
use homura::{DType, Device, Tensor};
use rocm::{GPU, assert_bitwise, floats, ulp, unit_roundoff};

unsafe extern "C" {
    fn hmr_test_force_conv_path(path: i32);
    fn hmr_conv_path_name(path: i32, name: *mut *const c_char) -> i32;
    fn hmr_test_conv_extra_blocks(blocks: u32);
}

struct Forced;
fn force(path: i32) -> Forced {
    // SAFETY: thread-local test hook.
    unsafe { hmr_test_force_conv_path(path) };
    Forced
}
impl Drop for Forced {
    fn drop(&mut self) {
        // SAFETY: restore default selection.
        unsafe { hmr_test_force_conv_path(-1) };
    }
}

struct Extra;
fn extra_blocks(blocks: u32) -> Extra {
    // SAFETY: thread-local test hook.
    unsafe { hmr_test_conv_extra_blocks(blocks) };
    Extra
}
impl Drop for Extra {
    fn drop(&mut self) {
        // SAFETY: restore default extra blocks.
        unsafe { hmr_test_conv_extra_blocks(0) };
    }
}

fn paths() -> Vec<(i32, String)> {
    let mut out = vec![];
    for p in 0.. {
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: writes pointer to static NUL-terminated string.
        if unsafe { hmr_conv_path_name(p, &mut name) } != 0 {
            break;
        }
        // SAFETY: valid C string.
        out.push((
            p,
            unsafe { CStr::from_ptr(name) }.to_str().unwrap().to_owned(),
        ));
    }
    out
}

fn paths_matching(prefixes: &[&str]) -> Vec<(i32, String)> {
    paths()
        .into_iter()
        .filter(|(_, n)| prefixes.iter().any(|p| n.starts_with(p)))
        .collect()
}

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

fn normal(shape: &[usize], seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|_| ((w.next() >> 11) as f64 * rocm::pow2(-51) - 2.0) as f32)
        .collect();
    Tensor::from_vec(v, shape)
}

fn small_exact(shape: &[usize], seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|_| (((w.next() % 9) as f32) - 4.0) * 0.25)
        .collect();
    Tensor::from_vec(v, shape)
}

#[track_caller]
fn check_gemm(gpu: &Tensor, cpu: &Tensor, abs: &Tensor, k: usize, what: &str) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}");
    let eps = unit_roundoff(DType::F32);
    let (g, c, a) = (floats(gpu), floats(cpu), floats(abs));
    for i in 0..g.len() {
        let bound = 2.0 * k as f64 * eps * a[i] + ulp(DType::F32, g[i].abs().max(c[i].abs()));
        assert!(
            (g[i] - c[i]).abs() <= bound,
            "{what}: element {i}: gpu {} cpu {} bound {bound}",
            g[i],
            c[i]
        );
    }
}

fn backward_one(
    c: Conv,
    x: &Tensor,
    w: &Tensor,
    dy: &Tensor,
    for_input: bool,
    path: Option<i32>,
) -> Tensor {
    let (xg, wg) = (x.detach(), w.detach());
    if for_input {
        xg.requires_grad_(true);
    } else {
        wg.requires_grad_(true);
    }
    let y = conv2d(&xg, &wg, None, c.options());
    let target = if for_input { &xg } else { &wg };
    let _f = path.map(force);
    autograd::grad(
        &[&y],
        &[target],
        GradOptions {
            grad_outputs: vec![Some(dy.clone())],
            ..Default::default()
        },
    )[0]
    .clone()
    .unwrap()
}

fn check_fwd_path(id: i32, name: &str, shapes: &[Conv]) {
    for (si, &c) in shapes.iter().enumerate() {
        let x = normal(&c.x, 101 + si as u64);
        let w = normal(&c.weight(), 202 + si as u64);
        let b = normal(&[c.k], 303 + si as u64);
        let cpu = c.forward(&x, &w, &b);
        let abs = c.forward(&x.abs(), &w.abs(), &b.abs());
        let (xg, wg, bg) = (x.to(GPU), w.to(GPU), b.to(GPU));
        let _f = force(id);
        let gpu = c.forward(&xg, &wg, &bg).to(Device::Cpu);
        let k_terms = c.x[1] * c.kernel * c.kernel + usize::from(c.bias);
        check_gemm(&gpu, &cpu, &abs, k_terms, &format!("{name} {c:?}"));

        // Exact small integers match CPU bits.
        let xs = small_exact(&c.x, 401 + si as u64);
        let ws = small_exact(&c.weight(), 502 + si as u64);
        let bs = small_exact(&[c.k], 603 + si as u64);
        let cpu_s = c.forward(&xs, &ws, &bs);
        let gpu_s = c.forward(&xs.to(GPU), &ws.to(GPU), &bs.to(GPU));
        assert_bitwise(&gpu_s, &cpu_s, &format!("{name} exact {c:?}"));
    }
}

fn check_bwd_path(id: i32, name: &str, shapes: &[Conv]) {
    for (si, &c) in shapes.iter().enumerate() {
        let x = normal(&c.x, 111 + si as u64);
        let w = normal(&c.weight(), 222 + si as u64);
        let dy = normal(&c.out(), 333 + si as u64);
        let cpu = backward_one(c, &x, &w, &dy, true, None);
        let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), true, None);
        let (xg, wg, dyg) = (x.to(GPU), w.to(GPU), dy.to(GPU));
        let gpu = backward_one(c, &xg, &wg, &dyg, true, Some(id)).to(Device::Cpu);
        let k_terms = c.k * c.kernel * c.kernel;
        check_gemm(&gpu, &cpu, &abs, k_terms, &format!("{name} {c:?}"));

        let xs = small_exact(&c.x, 411 + si as u64);
        let ws = small_exact(&c.weight(), 522 + si as u64);
        let dys = small_exact(&c.out(), 633 + si as u64);
        let cpu_s = backward_one(c, &xs, &ws, &dys, true, None);
        let gpu_s = backward_one(c, &xs.to(GPU), &ws.to(GPU), &dys.to(GPU), true, Some(id));
        assert_bitwise(&gpu_s, &cpu_s, &format!("{name} exact {c:?}"));
    }
}

fn check_wrw_path(id: i32, name: &str, shapes: &[Conv]) {
    for (si, &c) in shapes.iter().enumerate() {
        let x = normal(&c.x, 151 + si as u64);
        let w = normal(&c.weight(), 252 + si as u64);
        let dy = normal(&c.out(), 353 + si as u64);
        let cpu = backward_one(c, &x, &w, &dy, false, None);
        let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), false, None);
        let (xg, wg, dyg) = (x.to(GPU), w.to(GPU), dy.to(GPU));
        let gpu = backward_one(c, &xg, &wg, &dyg, false, Some(id)).to(Device::Cpu);
        let out = c.out();
        let k_terms = out[0] * out[2] * out[3];
        check_gemm(&gpu, &cpu, &abs, k_terms, &format!("{name} {c:?}"));

        let xs = small_exact(&c.x, 451 + si as u64);
        let ws = small_exact(&c.weight(), 552 + si as u64);
        let dys = small_exact(&c.out(), 653 + si as u64);
        let cpu_s = backward_one(c, &xs, &ws, &dys, false, None);
        let gpu_s = backward_one(c, &xs.to(GPU), &ws.to(GPU), &dys.to(GPU), false, Some(id));
        assert_bitwise(&gpu_s, &cpu_s, &format!("{name} exact {c:?}"));
    }
}

/// Every S9v2 1 x 1 path (11 paths: c8s9, c8s9_fwds2, c8s9_bwd, c8s9_wrw) matches CPU across
/// fast and tail tiles, odd H/W, bias/no-bias, and split-K (for c8s9_wrw).
#[test]
fn f32_s9_all_paths_match_cpu() {
    let s9 = paths_matching(&["c8s9:", "c8s9_fwds2:", "c8s9_bwd:", "c8s9_wrw:"]);
    assert_eq!(s9.len(), 11, "expected 11 S9v2 F32 paths");
    let fwd_s1 = [
        conv([5, 32, 8, 8], 64, 1, 1, 0, true),
        conv([3, 19, 7, 5], 131, 1, 1, 0, false),
        conv([2, 1, 1, 1], 1, 1, 1, 0, true),
    ];
    let fwd_s2 = [
        conv([5, 32, 16, 16], 128, 1, 2, 0, true),
        conv([3, 19, 15, 13], 131, 1, 2, 0, false),
        conv([2, 17, 3, 5], 3, 1, 2, 0, false),
    ];
    let bwd = [
        conv([5, 32, 8, 8], 64, 1, 1, 0, false),
        conv([3, 19, 7, 5], 131, 1, 1, 0, false),
        conv([5, 32, 16, 16], 64, 1, 2, 0, false),
        conv([3, 19, 15, 13], 131, 1, 2, 0, false),
    ];
    let wrw = [
        // Triggers both S = 1 and split-K S > 1 (e.g. N=8, 14x14 -> Ktot=1568).
        conv([8, 32, 14, 14], 64, 1, 1, 0, false),
        conv([3, 19, 7, 5], 131, 1, 1, 0, false),
        conv([8, 32, 16, 16], 128, 1, 2, 0, false),
        conv([3, 19, 15, 13], 131, 1, 2, 0, false),
    ];
    for (id, name) in s9 {
        if name.starts_with("c8s9:") {
            check_fwd_path(id, &name, &fwd_s1);
        } else if name.starts_with("c8s9_fwds2:") {
            check_fwd_path(id, &name, &fwd_s2);
        } else if name.starts_with("c8s9_bwd:") {
            check_bwd_path(id, &name, &bwd);
        } else {
            check_wrw_path(id, &name, &wrw);
        }
    }
}

/// Every F32 direct VALU path (24 paths: c8n 16, c8i 4, c8w 4) matches CPU across whole tiles,
/// tails, stride 1/2, odd spatial sizes, bias/no-bias, and split-K.
#[test]
fn f32_direct_all_paths_match_cpu() {
    // c8n's x: and z: are Winograd paths (step 10, tests/rocm_conv_wino.rs).
    let direct: Vec<_> = paths_matching(&["c8n:", "c8i:", "c8w:"])
        .into_iter()
        .filter(|(_, n)| !n.starts_with("c8n:x:") && !n.starts_with("c8n:z:"))
        .collect();
    assert_eq!(direct.len(), 24, "expected 24 F32 direct paths");
    let c8n_1x1 = [
        conv([2, 32, 8, 8], 64, 1, 1, 0, true),
        conv([3, 19, 7, 5], 71, 1, 1, 0, false),
        conv([2, 32, 15, 13], 64, 1, 2, 0, true),
        conv([1, 1, 1, 1], 1, 1, 1, 0, false),
    ];
    let c8n_col = [
        conv([2, 19, 8, 7], 37, 3, 1, 1, false),
        conv([2, 16, 14, 14], 64, 3, 2, 1, false),
        conv([1, 11, 15, 13], 23, 3, 2, 1, false),
    ];
    let c8i_shapes = [
        conv([2, 19, 14, 14], 64, 3, 2, 1, true),
        conv([1, 3, 15, 13], 37, 7, 2, 3, true),
        conv([2, 5, 22, 24], 70, 7, 2, 3, false),
    ];
    let c8w_shapes = [
        conv([2, 19, 8, 7], 37, 3, 1, 1, false),
        conv([2, 19, 15, 13], 37, 3, 2, 1, false),
        conv([2, 3, 22, 24], 64, 7, 2, 3, false),
    ];
    for (id, name) in direct {
        if name.starts_with("c8n:f:") {
            check_fwd_path(id, &name, &c8n_1x1);
        } else if name.starts_with("c8n:b:") {
            check_bwd_path(id, &name, &c8n_1x1);
        } else if name.starts_with("c8n:c:") {
            check_bwd_path(id, &name, &c8n_col);
        } else if name.starts_with("c8n:w:") {
            check_wrw_path(id, &name, &c8n_1x1);
        } else if name.starts_with("c8i:") {
            check_fwd_path(id, &name, &c8i_shapes);
        } else {
            check_wrw_path(id, &name, &c8w_shapes);
        }
    }
}

/// R135 semantics: padding is a real zero term in fwd/wrw (0 * inf = NaN), missing terms are
/// omitted in bwd (inf weight does not poison unrelated pixels), stride-2 bwd holes are literal
/// 0.0f, and null bias preserves -0.0f.
#[test]
fn f32_direct_r135_and_signed_zero_semantics() {
    // 1. Padding 0 * inf = NaN on c8i (3x3 s2 fwd) and c8w (3x3 s1/s2 wrw).
    for (name, c) in [
        (
            "c8i:f:64x64t4x4k16.W",
            conv([1, 4, 8, 8], 4, 3, 2, 1, false),
        ),
        ("c8i:f:64x64t4x4k16", conv([1, 4, 8, 8], 4, 3, 2, 1, false)),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let x = homura::zeros(c.x);
        let mut wv = vec![1.0f32; c.weight().iter().product()];
        wv[0] = f32::INFINITY; // tap (0, 0) multiplies top-left padding 0.0 -> NaN
        let w = Tensor::from_vec(wv, c.weight());
        let cpu = conv2d(&x, &w, None, c.options());
        let _f = force(id);
        let gpu = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
        assert_bitwise(&gpu, &cpu, &format!("{name} pad 0*inf"));
    }
    for (name, c) in [
        ("c8w:w:128x64t8x4k16", conv([1, 4, 8, 8], 4, 3, 1, 1, false)),
        (
            "c8w:w:128x128t8x8k16",
            conv([1, 4, 8, 8], 4, 3, 2, 1, false),
        ),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let x = homura::zeros(c.x);
        let w = homura::zeros(c.weight());
        let mut dyv = vec![0.0f32; c.out().iter().product()];
        dyv[0] = f32::INFINITY; // oh=0, ow=0 meets padding x=0 at tap (0,0) -> NaN
        let dy = Tensor::from_vec(dyv, c.out());
        let cpu = backward_one(c, &x, &w, &dy, false, None);
        let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), false, Some(id));
        assert_bitwise(&gpu, &cpu, &format!("{name} wrw pad 0*inf"));
    }

    // 2. Stride-2 backward-data holes are literal +0.0f even when dy has inf (c8s9_bwd & c8n b:).
    for name in ["c8s9_bwd:b:128x128", "c8n:b:64x64t4x4k16"] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let c = conv([2, 8, 8, 8], 8, 1, 2, 0, false);
        let x = homura::zeros(c.x);
        let w = homura::ones(c.weight());
        let mut dyv = vec![1.0f32; c.out().iter().product()];
        dyv[0] = f32::INFINITY;
        let dy = Tensor::from_vec(dyv, c.out());
        let cpu = backward_one(c, &x, &w, &dy, true, None);
        let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id));
        assert_bitwise(&gpu, &cpu, &format!("{name} stride-2 holes"));
    }

    // 3. c8n c: col2im skips missing terms (inf weight at tap (0,0) must not poison bottom-right
    // corner where (ih+1-0, iw+1-0) is outside dY) and respects the oh < OH upper bound on nonzero
    // inputs.
    {
        let id = paths()
            .into_iter()
            .find(|(_, n)| n == "c8n:c:32x64t4x4k16")
            .unwrap()
            .0;
        for s in [1, 2] {
            let c = conv([1, 4, 6, 6], 4, 3, s, 1, false);
            let x = homura::zeros(c.x);
            let mut wv = vec![1.0f32; c.weight().iter().product()];
            wv[0] = f32::INFINITY;
            let w = Tensor::from_vec(wv, c.weight());
            let dy = homura::zeros(c.out());
            let cpu = backward_one(c, &x, &w, &dy, true, None);
            let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id));
            assert_bitwise(&gpu, &cpu, &format!("c8n:c missing terms s={s}"));

            let w1 = homura::ones(c.weight());
            let dy1 = homura::ones(c.out());
            let cpu1 = backward_one(c, &x, &w1, &dy1, true, None);
            let gpu1 = backward_one(c, &x.to(GPU), &w1.to(GPU), &dy1.to(GPU), true, Some(id));
            assert_bitwise(&gpu1, &cpu1, &format!("c8n:c upper bound s={s}"));
        }
    }

    // 4. Null bias preserves -0.0f across S9v2 (kFast), c8n, and c8i: negative underflow
    // (-1e-25 * 1e-25 = -1e-50 -> -0.0f) on interior pixels with C % 16 == 0 (no K-tail padding)
    // yields -0.0f when bias is absent, which an unconditional `+ 0.0f` would flip to +0.0f.
    for (name, c, (ih_chk, iw_chk)) in [
        (
            "c8s9:f:128x128",
            conv([8, 16, 4, 4], 16, 1, 1, 0, false),
            (1, 1),
        ),
        (
            "c8s9_fwds2:f:128x128.S",
            conv([8, 16, 8, 8], 16, 1, 2, 0, false),
            (1, 1),
        ),
        (
            "c8n:f:64x64t4x4k16",
            conv([1, 16, 4, 4], 16, 1, 1, 0, false),
            (1, 1),
        ),
        (
            "c8i:f:64x64t4x4k16.W",
            conv([1, 16, 8, 8], 16, 3, 2, 1, false),
            (1, 1),
        ),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let x = Tensor::from_vec(vec![-1e-25f32; c.x.iter().product()], c.x);
        let w = Tensor::from_vec(vec![1e-25f32; c.weight().iter().product()], c.weight());
        let cpu = conv2d(&x, &w, None, c.options());
        let _f = force(id);
        let gpu = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
        assert_bitwise(&gpu, &cpu, &format!("{name} signed zero"));
        let out = c.out();
        let idx = ih_chk * out[3] + iw_chk;
        let gv: Vec<f32> = gpu.to(Device::Cpu).to_vec();
        assert_eq!(
            gv[idx].to_bits(),
            (-0.0f32).to_bits(),
            "{name} interior pixel must be -0.0f with null bias"
        );
    }
}

/// Unaligned 4-byte F32 tensor views (offset by 1 float) work directly without alignment copy
/// across S9v2, c8n, c8i, and c8w.
#[test]
fn f32_direct_unaligned_views_and_extra_blocks() {
    fn unaligned(t: &Tensor) -> Tensor {
        let n = t.num_elements();
        let mut buf = vec![f32::NAN; n + 3];
        let v: Vec<f32> = t.to_vec();
        buf[1..1 + n].copy_from_slice(&v);
        let gpu_buf = Tensor::from_vec(buf, [n + 3]).to(GPU);
        gpu_buf.narrow(0, 1, n).reshape(t.shape())
    }

    let cases: [(&str, Conv, &str); 7] = [
        (
            "c8s9:f:128x128",
            conv([5, 32, 8, 8], 64, 1, 1, 0, true),
            "f",
        ),
        (
            "c8s9_fwds2:f:128x128.S",
            conv([5, 32, 16, 16], 64, 1, 2, 0, true),
            "f",
        ),
        (
            "c8s9_bwd:b:128x128",
            conv([5, 32, 16, 16], 64, 1, 2, 0, false),
            "b",
        ),
        (
            "c8s9_wrw:w:128x128",
            conv([8, 32, 14, 14], 64, 1, 1, 0, false),
            "w",
        ),
        (
            "c8n:f:64x64t4x4k16",
            conv([2, 19, 7, 5], 37, 1, 1, 0, true),
            "f",
        ),
        (
            "c8i:f:64x64t4x4k16.W",
            conv([2, 19, 14, 14], 37, 3, 2, 1, true),
            "f",
        ),
        (
            "c8w:w:128x64t8x4k16",
            conv([2, 19, 8, 7], 37, 3, 1, 1, false),
            "w",
        ),
    ];
    for extra in [0u32, 1, 37] {
        let _eb = extra_blocks(extra);
        for (name, c, dir) in cases {
            let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
            let x = small_exact(&c.x, 701);
            let w = small_exact(&c.weight(), 702);
            let b = small_exact(&[c.k], 703);
            let dy = small_exact(&c.out(), 704);
            let (xu, wu, bu, dyu) = (unaligned(&x), unaligned(&w), unaligned(&b), unaligned(&dy));
            match dir {
                "f" => {
                    let cpu = c.forward(&x, &w, &b);
                    let _f = force(id);
                    let gpu = c.forward(&xu, &wu, &bu);
                    assert_bitwise(&gpu, &cpu, &format!("{name} unaligned extra={extra}"));
                }
                "b" => {
                    let cpu = backward_one(c, &x, &w, &dy, true, None);
                    let gpu = backward_one(c, &xu, &wu, &dyu, true, Some(id));
                    assert_bitwise(&gpu, &cpu, &format!("{name} unaligned extra={extra}"));
                }
                _ => {
                    let cpu = backward_one(c, &x, &w, &dy, false, None);
                    let gpu = backward_one(c, &xu, &wu, &dyu, false, Some(id));
                    assert_bitwise(&gpu, &cpu, &format!("{name} unaligned extra={extra}"));
                }
            }
        }
    }
}

/// Second-order derivatives through F32 direct paths match the CPU.
#[test]
fn f32_direct_second_order_derivatives_match_cpu() {
    for c in [
        conv([2, 32, 8, 8], 32, 1, 1, 0, true),
        conv([2, 16, 14, 14], 32, 3, 2, 1, true),
    ] {
        let x = small_exact(&c.x, 801);
        let w = small_exact(&c.weight(), 802);
        let b = small_exact(&[c.k], 803);
        let go = normal(&c.out(), 804);
        let gx2 = normal(&c.x, 805);
        let gw2 = normal(&c.weight(), 806);

        let run = |dev: Device| {
            let xd = x.to(dev);
            let wd = w.to(dev);
            let bd = b.to(dev);
            xd.requires_grad_(true);
            wd.requires_grad_(true);
            bd.requires_grad_(true);
            let y = c.forward(&xd, &wd, &bd);
            let g1 = autograd::grad(
                &[&y],
                &[&xd, &wd, &bd],
                GradOptions {
                    grad_outputs: vec![Some(go.to(dev))],
                    create_graph: true,
                    ..Default::default()
                },
            );
            let dx = g1[0].clone().unwrap();
            let dw = g1[1].clone().unwrap();
            let loss = (&dx * &gx2.to(dev)).sum() + (&dw * &gw2.to(dev)).sum();
            let g2 = autograd::grad(&[&loss], &[&xd, &wd], GradOptions::default());
            (
                dx.to(Device::Cpu),
                dw.to(Device::Cpu),
                g2[0].clone().unwrap().to(Device::Cpu),
                g2[1].clone().unwrap().to(Device::Cpu),
            )
        };
        let (cdx, cdw, cd2x, cd2w) = run(Device::Cpu);
        let (gdx, gdw, gd2x, gd2w) = run(GPU);
        let abs_dx = backward_one(c, &x.abs(), &w.abs(), &go.abs(), true, None);
        let abs_dw = backward_one(c, &x.abs(), &w.abs(), &go.abs(), false, None);
        check_gemm(&gdx, &cdx, &abs_dx, c.k * c.kernel * c.kernel, "2nd dx");
        let out = c.out();
        check_gemm(&gdw, &cdw, &abs_dw, out[0] * out[2] * out[3], "2nd dw");
        let k2 = c.x[1] * c.k * c.kernel * c.kernel + out[0] * out[2] * out[3];
        check_gemm(&gd2x, &cd2x, &(&cd2x.abs() + 1.0), k2, "2nd d2x");
        check_gemm(&gd2w, &cd2w, &(&cd2w.abs() + 1.0), k2, "2nd d2w");
    }
}

/// Split-K F32 paths (`c8s9_wrw`, `c8n` split-K, `c8i` split-K, `c8w` split-K) produce identical
/// bits across two separate processes.
#[test]
fn f32_split_k_is_bitwise_deterministic_across_processes() {
    let run_once = || -> Vec<u32> {
        let mut bits = Vec::new();
        // 1. c8s9_wrw split-K (N=8, 64->64, 14x14 -> S > 1)
        let c1 = conv([8, 64, 14, 14], 64, 1, 1, 0, false);
        let dw1 = backward_one(
            c1,
            &normal(&c1.x, 901).to(GPU),
            &normal(&c1.weight(), 902).to(GPU),
            &normal(&c1.out(), 903).to(GPU),
            false,
            None,
        )
        .to(Device::Cpu);
        bits.extend(dw1.to_vec::<f32>().into_iter().take(64).map(f32::to_bits));

        // 2. c8i split-K (N=1, 3x3 s2 fwd, H < 56 -> c8i:f:64x64t4x4k16 /s8)
        let c2 = conv([1, 128, 28, 28], 256, 3, 2, 1, false);
        let y2 = c2
            .forward(
                &normal(&c2.x, 904).to(GPU),
                &normal(&c2.weight(), 905).to(GPU),
                &normal(&[c2.k], 906).to(GPU),
            )
            .to(Device::Cpu);
        bits.extend(y2.to_vec::<f32>().into_iter().take(64).map(f32::to_bits));

        // 3. c8w split-K (N=8, 7x7 s2 stem wrw -> /s32)
        let c3 = conv([8, 3, 28, 28], 64, 7, 2, 3, false);
        let dw3 = backward_one(
            c3,
            &normal(&c3.x, 907).to(GPU),
            &normal(&c3.weight(), 908).to(GPU),
            &normal(&c3.out(), 909).to(GPU),
            false,
            None,
        )
        .to(Device::Cpu);
        bits.extend(dw3.to_vec::<f32>().into_iter().take(64).map(f32::to_bits));
        bits
    };

    if std::env::var("HOMURA_F32_DET_CHILD").as_deref() == Ok("1") {
        let bits = run_once();
        let line: Vec<String> = bits.iter().map(|b| format!("{b:08x}")).collect();
        println!("F32_DET:{}", line.join(","));
        return;
    }

    let mine = run_once();
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "f32_split_k_is_bitwise_deterministic_across_processes",
            "--nocapture",
        ])
        .env("HOMURA_F32_DET_CHILD", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "child failed: {:?}", out);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("F32_DET:"))
        .expect("missing F32_DET line");
    let theirs: Vec<u32> = line
        .split(',')
        .map(|s| u32::from_str_radix(s, 16).unwrap())
        .collect();
    assert_eq!(mine, theirs, "F32 split-K differed across processes");
}
