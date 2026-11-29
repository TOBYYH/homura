//! Depthwise 3 x 3 (`c7d`, F16 / BF16 / F32) and grouped 3 x 3 (`k8g` F16 / BF16 WMMA,
//! `k8v` F32 VALU) convolution paths on a ROCm GPU (M4 step 9).
//!
//! Forces all 47 `c7d` paths, all 7 `k8g` paths (including R4e `k8g:b:w8m`), and all 16 `k8v`
//! paths, and verifies R135 semantics (including `k8g` `cg < 16` cross-group non-finite
//! isolation and missing-term repair), single-rounding exactness, unaligned views (especially
//! 4-byte F32 views on `k8v`), extra-block padding, split-K cross-process determinism, and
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

const ALL3: [DType; 3] = [DType::F16, DType::BF16, DType::F32];
const HALF: [DType; 2] = [DType::F16, DType::BF16];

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

fn paths_with(prefix: &str) -> Vec<(i32, String)> {
    paths()
        .into_iter()
        .filter(|(_, n)| n.starts_with(prefix))
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct GConv {
    x: [usize; 4],
    groups: usize,
    stride: usize,
    bias: bool,
}

impl GConv {
    fn options(&self) -> Conv2dOptions {
        Conv2dOptions {
            stride: [self.stride; 2],
            padding: Conv2dPadding::Explicit([1, 1]),
            dilation: [1, 1],
            groups: self.groups,
        }
    }
    fn weight(&self) -> [usize; 4] {
        [self.x[1], self.x[1] / self.groups, 3, 3]
    }
    fn out(&self) -> [usize; 4] {
        let o = |i: usize| (i - 1) / self.stride + 1;
        [self.x[0], self.x[1], o(self.x[2]), o(self.x[3])]
    }
    fn forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
        conv2d(x, w, self.bias.then_some(b), self.options())
    }
}

const fn gconv(x: [usize; 4], groups: usize, stride: usize, bias: bool) -> GConv {
    GConv {
        x,
        groups,
        stride,
        bias,
    }
}

fn normal(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| (w.next() >> 11) as f64 * rocm::pow2(-51) - 2.0)
        .collect();
    Tensor::from_vec(v, shape).to(dtype)
}

fn small_exact(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| ((w.next() % 5) as f64 - 2.0) * 0.25)
        .collect();
    Tensor::from_vec(v, shape).to(dtype)
}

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

fn backward_one(
    c: GConv,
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

fn verify_one(id: i32, name: &str, dir: char, c: GConv, dtype: DType, seed: u64) {
    let x = normal(&c.x, dtype, seed);
    let w = normal(&c.weight(), dtype, seed + 1);
    let b = normal(&[c.x[1]], dtype, seed + 2);
    let dy = normal(&c.out(), dtype, seed + 3);
    let cg = c.x[1] / c.groups;
    let out = c.out();
    let (xg, wg, bg, dyg) = (x.to(GPU), w.to(GPU), b.to(GPU), dy.to(GPU));
    match dir {
        'f' => {
            let cpu = c.forward(&x, &w, &b);
            let abs = c.forward(&x.abs(), &w.abs(), &b.abs());
            let _f = force(id);
            let gpu = c.forward(&xg, &wg, &bg).to(Device::Cpu);
            check_gemm(
                &gpu,
                &cpu,
                &abs,
                cg * 9 + usize::from(c.bias),
                &format!("{name} {dtype} {c:?}"),
            );
        }
        'b' => {
            let cpu = backward_one(c, &x, &w, &dy, true, None);
            let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), true, None);
            let gpu = backward_one(c, &xg, &wg, &dyg, true, Some(id)).to(Device::Cpu);
            check_gemm(&gpu, &cpu, &abs, cg * 9, &format!("{name} {dtype} {c:?}"));
        }
        _ => {
            let cpu = backward_one(c, &x, &w, &dy, false, None);
            let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), false, None);
            let gpu = backward_one(c, &xg, &wg, &dyg, false, Some(id)).to(Device::Cpu);
            check_gemm(
                &gpu,
                &cpu,
                &abs,
                out[0] * out[2] * out[3],
                &format!("{name} {dtype} {c:?}"),
            );
        }
    }

    // Small exact values: single-rounding exactness matches CPU bits.
    let xs = small_exact(&c.x, dtype, seed + 10);
    let ws = small_exact(&c.weight(), dtype, seed + 11);
    let bs = small_exact(&[c.x[1]], dtype, seed + 12);
    let dys = small_exact(&c.out(), dtype, seed + 13);
    let (xsg, wsg, bsg, dysg) = (xs.to(GPU), ws.to(GPU), bs.to(GPU), dys.to(GPU));
    match dir {
        'f' => {
            let cpu = c.forward(&xs, &ws, &bs);
            let _f = force(id);
            let gpu = c.forward(&xsg, &wsg, &bsg);
            assert_bitwise(&gpu, &cpu, &format!("{name} exact {dtype} {c:?}"));
        }
        'b' => {
            let cpu = backward_one(c, &xs, &ws, &dys, true, None);
            let gpu = backward_one(c, &xsg, &wsg, &dysg, true, Some(id));
            assert_bitwise(&gpu, &cpu, &format!("{name} exact {dtype} {c:?}"));
        }
        _ => {
            let cpu = backward_one(c, &xs, &ws, &dys, false, None);
            let gpu = backward_one(c, &xsg, &wsg, &dysg, false, Some(id));
            assert_bitwise(&gpu, &cpu, &format!("{name} exact {dtype} {c:?}"));
        }
    }
}

/// All 47 `c7d` depthwise paths (F16, BF16, F32), including whole-row (`v7`, `v14`), odd-W
/// element-load (`o`), and 1024-thread (`t1024`) variants.
#[test]
fn dw_c7d_all_47_paths_match_cpu() {
    let dw = paths_with("c7d:");
    assert_eq!(dw.len(), 47, "expected 47 c7d paths");
    for (idx, (id, name)) in dw.iter().enumerate() {
        let rest = name.strip_prefix("c7d:").unwrap();
        let dir = rest.chars().next().unwrap();
        let cfg = &rest[2..]; // e.g. v8r2, v7r1, v4r1o, v2r1t1024
        let odd = cfg.ends_with('o');
        let v: usize = cfg
            .strip_prefix('v')
            .unwrap()
            .split('r')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let shapes: Vec<GConv> = if odd {
            let ow = v * 3; // odd W = 2*ow - 1 -> ow = (W-1)/2 + 1
            let w = 2 * ow - 1;
            vec![
                gconv([2, 16, w, w], 16, 2, true),
                gconv([1, 8, 9, w], 8, 2, false),
            ]
        } else if v == 7 || v == 14 {
            vec![
                gconv([2, 16, v, v], 16, 1, true),
                gconv([2, 16, v * 2, v * 2], 16, 2, false),
            ]
        } else {
            let w = (v * 2).max(16);
            vec![
                gconv([2, 16, 9, w], 16, 1, true),
                gconv([2, 16, 10, w * 2], 16, 2, false),
            ]
        };
        for &dt in &ALL3 {
            for (si, &c) in shapes.iter().enumerate() {
                verify_one(*id, name, dir, c, dt, 1000 + (idx * 20 + si * 4) as u64);
            }
        }
    }
}

/// All 7 `k8g` grouped 3 x 3 WMMA paths (F16 and BF16) across cg in {4, 8, 16, 32} and stride 1/2
/// (plus R4e `k8g:b:w8m` on stride 2).
#[test]
fn grouped_k8g_all_7_paths_match_cpu() {
    let k8g = paths_with("k8g:");
    assert_eq!(k8g.len(), 7, "expected 7 k8g paths");
    for (idx, (id, name)) in k8g.iter().enumerate() {
        let rest = name.strip_prefix("k8g:").unwrap();
        let dir = rest.chars().next().unwrap();
        let mc = rest.ends_with('m');
        let strides: &[usize] = if mc { &[2] } else { &[1, 2] };
        for &cg in &[4usize, 8, 16, 32] {
            let c_tot = cg.max(16) * 2;
            let g = c_tot / cg;
            for &s in strides {
                let shapes = [
                    gconv([2, c_tot, 14, 14], g, s, true),
                    gconv([1, c_tot, 7, 7], g, s, false),
                    gconv([2, c_tot, 15, 13], g, s, false),
                ];
                for &dt in &HALF {
                    for (si, &c) in shapes.iter().enumerate() {
                        verify_one(
                            *id,
                            name,
                            dir,
                            c,
                            dt,
                            5000 + (idx * 100 + cg * 10 + s * 3 + si) as u64,
                        );
                    }
                }
            }
        }
    }
}

/// All 16 `k8v` grouped 3 x 3 F32 VALU paths across cg in {4, 8, 16, 32} and stride 1/2.
#[test]
fn grouped_k8v_all_16_paths_match_cpu() {
    let k8v = paths_with("k8v:");
    assert_eq!(k8v.len(), 16, "expected 16 k8v paths");
    for (idx, (id, name)) in k8v.iter().enumerate() {
        let rest = name.strip_prefix("k8v:").unwrap();
        let dir = rest.chars().next().unwrap();
        for &cg in &[4usize, 8, 16, 32] {
            let c_tot = cg.max(16) * 2;
            let g = c_tot / cg;
            for &s in &[1usize, 2] {
                let shapes = [
                    gconv([2, c_tot, 14, 14], g, s, true),
                    gconv([1, c_tot, 9, 7], g, s, false),
                ];
                for (si, &c) in shapes.iter().enumerate() {
                    verify_one(
                        *id,
                        name,
                        dir,
                        c,
                        DType::F32,
                        9000 + (idx * 100 + cg * 10 + s * 3 + si) as u64,
                    );
                }
            }
        }
    }
}

/// R135 semantics for depthwise and grouped convolutions:
/// - `k8g` with `cg < 16`: non-finite input in group 0 MUST NOT poison group 1 (fwd, bwd, w8m);
/// - `k8g` & `k8v` bwd: non-finite weight must not form `0 * inf = NaN` on missing border taps;
/// - `c7d` fwd/wrw: padding `0 * inf = NaN`; `c7d` bwd: missing taps skipped;
/// - null bias preserves `-0.0f` on `c7d`, `k8g`, and `k8v`.
#[test]
fn dw_and_grouped_r135_and_signed_zero_semantics() {
    // 1. k8g cg = 4 (< 16) non-finite cross-group isolation (fwd, bwd s1, bwd s2, bwd w8m).
    for dt in HALF {
        let c_s1 = gconv([1, 16, 7, 7], 4, 1, false);
        let c_s2 = gconv([1, 16, 14, 14], 4, 2, false);
        for (name, dir, c) in [
            ("k8g:f:w4", 'f', c_s1),
            ("k8g:f:w8", 'f', c_s2),
            ("k8g:b:w4", 'b', c_s1),
            ("k8g:b:w8", 'b', c_s2),
            ("k8g:b:w8m", 'b', c_s2),
        ] {
            let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
            let mut xv = vec![0.5f32; c.x.iter().product()];
            let mut dyv = vec![0.5f32; c.out().iter().product()];
            // Inject +inf in channel 0 (group 0); channels 4..16 (groups 1..3) must stay finite!
            xv[0] = f32::INFINITY;
            dyv[0] = f32::INFINITY;
            let x = Tensor::from_vec(xv, c.x).to(dt);
            let dy = Tensor::from_vec(dyv, c.out()).to(dt);
            let w = homura::ones(c.weight()).to(dt);
            if dir == 'f' {
                let cpu = conv2d(&x, &w, None, c.options());
                let _f = force(id);
                let gpu = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
                assert_bitwise(&gpu, &cpu, &format!("{name} {dt} inf isolation"));
            } else {
                let cpu = backward_one(c, &x, &w, &dy, true, None);
                let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id));
                assert_bitwise(&gpu, &cpu, &format!("{name} {dt} bwd inf isolation"));
            }
        }
    }

    // 2. k8g & k8v backward-data missing-term guard: inf weight at tap (0,0), dy = 0 ->
    // border positions where tap (0,0) has no dY term must be 0.0 (not NaN).
    for (name, dt, s) in [
        ("k8g:b:w4", DType::F16, 1),
        ("k8g:b:w8", DType::BF16, 2),
        ("k8g:b:w8m", DType::F16, 2),
        ("k8v:b:w4v2l", DType::F32, 1),
        ("k8v:b:w8v2", DType::F32, 2),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let c = gconv([1, 16, 8, 8], 4, s, false);
        let x = homura::zeros(c.x).to(dt);
        let dy = homura::zeros(c.out()).to(dt);
        let mut wv = vec![1.0f32; c.weight().iter().product()];
        wv[0] = f32::INFINITY;
        let w = Tensor::from_vec(wv, c.weight()).to(dt);
        let cpu = backward_one(c, &x, &w, &dy, true, None);
        let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id));
        assert_bitwise(&gpu, &cpu, &format!("{name} {dt} missing-term guard"));
    }

    // 3. c7d padding 0 * inf = NaN in fwd/wrw, missing terms skipped in bwd.
    for dt in ALL3 {
        let c = gconv([1, 16, 7, 7], 16, 1, false);
        let x = homura::zeros(c.x).to(dt);
        let mut wv = vec![1.0f32; c.weight().iter().product()];
        wv[0] = f32::INFINITY;
        let w = Tensor::from_vec(wv, c.weight()).to(dt);
        let dy = homura::zeros(c.out()).to(dt);
        let cpu_f = conv2d(&x, &w, None, c.options());
        let gpu_f = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
        assert_bitwise(&gpu_f, &cpu_f, &format!("c7d {dt} fwd pad 0*inf"));
        let cpu_b = backward_one(c, &x, &w, &dy, true, None);
        let gpu_b = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, None);
        assert_bitwise(&gpu_b, &cpu_b, &format!("c7d {dt} bwd missing terms"));
    }

    // 4. Null bias preserves -0.0f on c7d (F32/BF16) and k8v (F32): negative underflow
    // (-1e-25 * 1e-25 = -1e-50 -> -0.0f in F32 accumulation) on interior pixels (no padding tap)
    // yields -0.0 when bias is absent, whereas an unconditional `+ 0.0f` flips it to +0.0.
    // (Border pixels whose last tap is padding +0.0f legitimately evaluate fma(+0.0, w, -0.0) = +0.0
    // on GPU, so check all pixels are zero and every interior pixel is bitwise -0.0.)
    for (name, dt, c) in [
        ("c7d:f:v7r1", DType::F32, gconv([1, 16, 7, 7], 16, 1, false)),
        (
            "c7d:f:v7r1",
            DType::BF16,
            gconv([1, 16, 7, 7], 16, 1, false),
        ),
        ("k8v:f:w4v2l", DType::F32, gconv([1, 16, 7, 7], 4, 1, false)),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let x = Tensor::from_vec(vec![-1e-25f32; c.x.iter().product()], c.x).to(dt);
        let w = Tensor::from_vec(vec![1e-25f32; c.weight().iter().product()], c.weight()).to(dt);
        let _f = force(id);
        let g = conv2d(&x.to(GPU), &w.to(GPU), None, c.options()).to(Device::Cpu);
        let [n, k, oh, ow] = c.out();
        match dt {
            DType::F32 => {
                let gv: Vec<f32> = g.to_vec();
                assert!(gv.iter().all(|&v| v == 0.0), "{name} {dt} nonzero output");
                for ni in 0..n {
                    for ki in 0..k {
                        for r in 1..oh - 1 {
                            for col in 1..ow - 1 {
                                let idx = ((ni * k + ki) * oh + r) * ow + col;
                                assert_eq!(
                                    gv[idx].to_bits(),
                                    (-0.0f32).to_bits(),
                                    "{name} {dt} interior ({ni},{ki},{r},{col}) must be -0.0f"
                                );
                            }
                        }
                    }
                }
            }
            DType::BF16 => {
                let gv: Vec<half::bf16> = g.to_vec();
                assert!(
                    gv.iter().all(|&v| v.to_f32() == 0.0),
                    "{name} {dt} nonzero output"
                );
                for ni in 0..n {
                    for ki in 0..k {
                        for r in 1..oh - 1 {
                            for col in 1..ow - 1 {
                                let idx = ((ni * k + ki) * oh + r) * ow + col;
                                assert_eq!(
                                    gv[idx].to_bits(),
                                    0x8000,
                                    "{name} {dt} interior ({ni},{ki},{r},{col}) must be -0.0 bf16"
                                );
                            }
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    // 5. Single rounding on half-precision forward (`c7d` and `k8g`): bias is added in F32 before
    // rounding to F16. With x = 1, two taps contributing 1.0 and 2^-11 (total 1 + 2^-11, which
    // rounds to 1.0 in F16) and bias = -1.0, interior pixels must equal exact 2^-11 (not 0.0).
    for (name, c) in [
        ("c7d:f:v7r1", gconv([1, 16, 7, 7], 16, 1, true)),
        ("k8g:f:w4", gconv([1, 16, 7, 7], 4, 1, true)),
    ] {
        let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
        let x = homura::ones(c.x).to(DType::F16);
        let cg = c.x[1] / c.groups;
        let mut wv = vec![0.0f32; c.weight().iter().product()];
        for k in 0..c.x[1] {
            // Center tap (1, 1) of channel-in 0 = 1.0, tap (1, 2) of channel-in 0 = 2^-11.
            let base = k * cg * 9;
            wv[base + 4] = 1.0;
            wv[base + 5] = 2.0f32.powi(-11);
        }
        let w = Tensor::from_vec(wv, c.weight()).to(DType::F16);
        let b = Tensor::from_vec(vec![-1.0f32; c.x[1]], [c.x[1]]).to(DType::F16);
        let _f = force(id);
        let g = conv2d(&x.to(GPU), &w.to(GPU), Some(&b.to(GPU)), c.options()).to(Device::Cpu);
        let gv: Vec<half::f16> = g.to_vec();
        let expected = half::f16::from_f32(2.0f32.powi(-11)).to_bits();
        let [_n, k_len, oh, ow] = c.out();
        for ki in 0..k_len {
            let idx = (ki * oh + 3) * ow + 3;
            assert_eq!(
                gv[idx].to_bits(),
                expected,
                "{name} F16 single-rounding failed at channel {ki}"
            );
        }
    }

    // 6. R185: live GPU execution right at the 64 KiB total LDS boundary for k8g fwd (W=403 fits
    // 65,488 B; W=404/405 fall back to c7x), bwd (W=402 fits 65,408 B; W=403 falls back), and
    // auto-halving (H=2, W=303 halves th=2 -> 1 to stay <= 64 KiB including 256 B static LDS).
    for (h, w) in [(1usize, 402usize), (1, 403), (1, 404), (1, 405), (2, 303)] {
        let c = gconv([1, 16, h, w], 4, 1, false);
        let x = small_exact(&c.x, DType::F16, 5100 + (h * 1000 + w) as u64);
        let wt = small_exact(&c.weight(), DType::F16, 5200 + (h * 1000 + w) as u64);
        let dy = small_exact(&c.out(), DType::F16, 5300 + (h * 1000 + w) as u64);
        let cpu_f = conv2d(&x, &wt, None, c.options());
        let gpu_f = conv2d(&x.to(GPU), &wt.to(GPU), None, c.options());
        assert_bitwise(&gpu_f, &cpu_f, &format!("k8g R185 fwd H={h} W={w}"));
        let cpu_b = backward_one(c, &x, &wt, &dy, true, None);
        let gpu_b = backward_one(c, &x.to(GPU), &wt.to(GPU), &dy.to(GPU), true, None);
        assert_bitwise(&gpu_b, &cpu_b, &format!("k8g R185 bwd H={h} W={w}"));
    }
}

/// Unaligned views (4-byte F32 views on `k8v` including `WL=true` weight loads, and 2-byte
/// half-precision input/weight views on `c7d` and `k8g`) plus extra-block padding (1 and 37).
#[test]
fn dw_and_grouped_unaligned_views_and_extra_blocks() {
    fn unaligned(t: &Tensor) -> Tensor {
        let n = t.num_elements();
        let vals = floats(t);
        let mut buf = Vec::with_capacity(n + 3);
        buf.push(f64::NAN);
        buf.extend(vals);
        buf.push(f64::NAN);
        buf.push(f64::NAN);
        let gpu_buf = Tensor::from_vec(buf, [n + 3]).to(t.dtype()).to(GPU);
        gpu_buf.narrow(0, 1, n).reshape(t.shape())
    }

    let cases: [(&str, DType, char, GConv); 7] = [
        (
            "c7d:f:v7r1",
            DType::F16,
            'f',
            gconv([2, 16, 7, 7], 16, 1, true),
        ),
        (
            "c7d:w:v7r1",
            DType::F32,
            'w',
            gconv([2, 16, 7, 7], 16, 1, false),
        ),
        (
            "k8g:f:w4",
            DType::F16,
            'f',
            gconv([2, 32, 7, 7], 8, 1, true),
        ),
        (
            "k8g:b:w8m",
            DType::BF16,
            'b',
            gconv([2, 32, 14, 14], 8, 2, false),
        ),
        (
            "k8v:f:w4v2l",
            DType::F32,
            'f',
            gconv([2, 32, 14, 14], 8, 2, true),
        ),
        (
            "k8v:b:w4v2l",
            DType::F32,
            'b',
            gconv([2, 32, 14, 14], 8, 2, false),
        ),
        (
            "k8v:w:w4v2",
            DType::F32,
            'w',
            gconv([2, 32, 14, 14], 8, 1, false),
        ),
    ];
    for extra in [0u32, 1, 37] {
        let _eb = extra_blocks(extra);
        for (name, dt, dir, c) in cases {
            let id = paths().into_iter().find(|(_, n)| n == name).unwrap().0;
            let x = small_exact(&c.x, dt, 3001);
            let w = small_exact(&c.weight(), dt, 3002);
            let b = small_exact(&[c.x[1]], dt, 3003);
            let dy = small_exact(&c.out(), dt, 3004);
            let (xu, wu, bu, dyu) = (unaligned(&x), unaligned(&w), unaligned(&b), unaligned(&dy));
            match dir {
                'f' => {
                    let cpu = c.forward(&x, &w, &b);
                    let _f = force(id);
                    let gpu = c.forward(&xu, &wu, &bu);
                    assert_bitwise(&gpu, &cpu, &format!("{name} {dt} unaligned extra={extra}"));
                }
                'b' => {
                    let cpu = backward_one(c, &x, &w, &dy, true, None);
                    let gpu = backward_one(c, &xu, &wu, &dyu, true, Some(id));
                    assert_bitwise(&gpu, &cpu, &format!("{name} {dt} unaligned extra={extra}"));
                }
                _ => {
                    let cpu = backward_one(c, &x, &w, &dy, false, None);
                    let gpu = backward_one(c, &xu, &wu, &dyu, false, Some(id));
                    assert_bitwise(&gpu, &cpu, &format!("{name} {dt} unaligned extra={extra}"));
                }
            }
        }
    }
}

/// Second-order derivatives through depthwise (`c7d`) and grouped (`k8g`, `k8v`) paths.
#[test]
fn dw_and_grouped_second_order_derivatives_match_cpu() {
    for (dt, c) in [
        (DType::F32, gconv([2, 16, 7, 7], 16, 1, true)),
        (DType::F16, gconv([2, 16, 14, 14], 16, 2, true)),
        (DType::BF16, gconv([2, 32, 14, 14], 8, 2, true)),
        (DType::F32, gconv([2, 32, 14, 14], 8, 1, true)),
    ] {
        let x = small_exact(&c.x, dt, 4001);
        let w = small_exact(&c.weight(), dt, 4002);
        let b = small_exact(&[c.x[1]], dt, 4003);
        let go = small_exact(&c.out(), dt, 4004);
        let gx2 = small_exact(&c.x, dt, 4005);
        let gw2 = small_exact(&c.weight(), dt, 4006);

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
        let cg = c.x[1] / c.groups;
        let out = c.out();
        let k2 = cg * 9 + out[0] * out[2] * out[3];
        check_gemm(&gdx, &cdx, &(&cdx.abs() + 1.0), cg * 9, "2nd dx");
        check_gemm(
            &gdw,
            &cdw,
            &(&cdw.abs() + 1.0),
            out[0] * out[2] * out[3],
            "2nd dw",
        );
        check_gemm(&gd2x, &cd2x, &(&cd2x.abs() + 1.0), k2, "2nd d2x");
        check_gemm(&gd2w, &cd2w, &(&cd2w.abs() + 1.0), k2, "2nd d2w");
    }
}

/// Split-K depthwise (`c7d`) and grouped (`k8g`, `k8v`) weight gradients are bitwise
/// deterministic across two separate processes.
#[test]
fn dw_and_grouped_split_k_is_deterministic_across_processes() {
    let run_once = || -> Vec<u32> {
        let mut bits = Vec::new();
        // 1. c7d wrw split-K (N=32, C=32, 28x28 -> S > 1)
        let c1 = gconv([32, 32, 28, 28], 32, 1, false);
        let dw1 = backward_one(
            c1,
            &normal(&c1.x, DType::F32, 6001).to(GPU),
            &normal(&c1.weight(), DType::F32, 6002).to(GPU),
            &normal(&c1.out(), DType::F32, 6003).to(GPU),
            false,
            None,
        )
        .to(Device::Cpu);
        bits.extend(dw1.to_vec::<f32>().into_iter().take(64).map(f32::to_bits));

        // 2. k8g wrw split-K (N=4, 128, 28x28, g=32 -> S > 1)
        let c2 = gconv([4, 128, 28, 28], 32, 1, false);
        let dw2 = backward_one(
            c2,
            &normal(&c2.x, DType::F16, 6004).to(GPU),
            &normal(&c2.weight(), DType::F16, 6005).to(GPU),
            &normal(&c2.out(), DType::F16, 6006).to(GPU),
            false,
            None,
        )
        .to(Device::Cpu);
        bits.extend(
            dw2.to_vec::<half::f16>()
                .into_iter()
                .take(64)
                .map(|v| u32::from(v.to_bits())),
        );

        // 3. k8v wrw split-K (N=4, 128, 28x28, g=32 -> S > 1)
        let dw3 = backward_one(
            c2,
            &normal(&c2.x, DType::F32, 6007).to(GPU),
            &normal(&c2.weight(), DType::F32, 6008).to(GPU),
            &normal(&c2.out(), DType::F32, 6009).to(GPU),
            false,
            None,
        )
        .to(Device::Cpu);
        bits.extend(dw3.to_vec::<f32>().into_iter().take(64).map(f32::to_bits));
        bits
    };

    if std::env::var("HOMURA_DW_GRP_DET_CHILD").as_deref() == Ok("1") {
        let bits = run_once();
        let line: Vec<String> = bits.iter().map(|b| format!("{b:08x}")).collect();
        println!("DW_GRP_DET:{}", line.join(","));
        return;
    }

    let mine = run_once();
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "dw_and_grouped_split_k_is_deterministic_across_processes",
            "--nocapture",
        ])
        .env("HOMURA_DW_GRP_DET_CHILD", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "child failed: {:?}", out);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("DW_GRP_DET:"))
        .expect("missing DW_GRP_DET line");
    let theirs: Vec<u32> = line
        .split(',')
        .map(|s| u32::from_str_radix(s, 16).unwrap())
        .collect();
    assert_eq!(mine, theirs, "DW/grouped split-K differed across processes");
}
