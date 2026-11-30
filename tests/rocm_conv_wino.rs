//! F32 3 x 3 Winograd convolution paths on a ROCm GPU (M4 step 10): fused F(2, 3) (`k2w`,
//! `k2g`) and stride-2 polyphase (`k5w`), the F(2, 3) weight gradient (`k3fw`, `c8n z:`), the
//! polyphase input gradient of `c8n x:`, and the S9v2 batched Winograd (`c8s9_wino`).
//!
//! Random data are judged by the transform class of review/M4.md M4.12 (step 10 plan section 3,
//! item 7): `|gpu - cpu| <= 2 L 2^-24 S_W + ulp`, with `S_W` the sum of the absolute values of
//! every monomial of the algorithm expanded over the inputs (rocm-exp common/conv_ref.cpp,
//! `winograd_bound`, `winograd_s2_bound`, `winograd_s2b_bound`, `winograd_wrw_bound`) and `L` the
//! reduction length plus the depth of the transforms. An element whose `S_W` is not finite keeps
//! the GEMM bound: the kernels recompute it by the direct sum. Small exact data (binary
//! rationals; the transforms' constants are 0, +-1 and 1/2) must give the CPU's bits.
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

fn path_id(name: &str) -> i32 {
    paths()
        .into_iter()
        .find(|(_, n)| n == name)
        .unwrap_or_else(|| panic!("no path {name}"))
        .0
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
    stride: usize,
    bias: bool,
}

impl Conv {
    fn options(&self) -> Conv2dOptions {
        Conv2dOptions {
            stride: [self.stride; 2],
            padding: Conv2dPadding::Explicit([1; 2]),
            dilation: [1, 1],
            groups: 1,
        }
    }
    fn weight(&self) -> [usize; 4] {
        [self.k, self.x[1], 3, 3]
    }
    fn out(&self) -> [usize; 4] {
        let o = |i: usize| (i + 2 - 3) / self.stride + 1;
        [self.x[0], self.k, o(self.x[2]), o(self.x[3])]
    }
    fn forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
        conv2d(x, w, self.bias.then_some(b), self.options())
    }
}

const fn conv(x: [usize; 4], k: usize, stride: usize, bias: bool) -> Conv {
    Conv { x, k, stride, bias }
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

fn from_fn(shape: [usize; 4], f: impl Fn(usize, usize, usize, usize) -> f32) -> Tensor {
    let mut v = Vec::with_capacity(shape.iter().product());
    for a in 0..shape[0] {
        for b in 0..shape[1] {
            for c in 0..shape[2] {
                for d in 0..shape[3] {
                    v.push(f(a, b, c, d));
                }
            }
        }
    }
    Tensor::from_vec(v, shape)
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

// ---- the transform class (review/M4.md M4.12) ---------------------------------------------

/// An NCHW (or KCRS) array of f64 absolute values.
struct Abs {
    v: Vec<f64>,
    d: [usize; 4],
}
impl Abs {
    fn of(t: &Tensor) -> Self {
        let s = t.shape();
        Abs {
            v: floats(t).into_iter().map(f64::abs).collect(),
            d: [s[0], s[1], s[2], s[3]],
        }
    }
    fn at(&self, a: usize, b: usize, c: usize, e: usize) -> f64 {
        self.v[((a * self.d[1] + b) * self.d[2] + c) * self.d[3] + e]
    }
    /// Element (a, b) at row `y`, column `x` of the plane, 0 outside it.
    fn pad(&self, a: usize, b: usize, y: i64, x: i64) -> f64 {
        if y < 0 || x < 0 || y >= self.d[2] as i64 || x >= self.d[3] as i64 {
            0.0
        } else {
            self.at(a, b, y as usize, x as usize)
        }
    }
}

/// Per element of the result: `S_W` (None if not finite) and the length `L`.
type Scale = Vec<(Option<f64>, usize)>;

fn finite(s: f64) -> Option<f64> {
    s.is_finite().then_some(s)
}

const G23: [[f64; 3]; 4] = [[1., 0., 0.], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0., 0., 1.]];
const B23: [[f64; 4]; 4] = [
    [1., 0., 1., 0.],
    [0., 1., 1., 0.],
    [0., 1., 1., 0.],
    [0., 1., 0., 1.],
];
const A23: [[f64; 4]; 2] = [[1., 1., 1., 0.], [0., 1., 1., 1.]];

/// F(2, 3), stride 1 (`winograd_bound`, m = 2): fwd over x and W, bwd over dY and W' (the
/// positions outside dY are 0, absent from S_W). Length Ci + 13 (+ 1 with a bias).
fn sw_f23(inp: &Abs, w: &Abs, bias: Option<&[f64]>, bwd: bool) -> Scale {
    let [n, ci, h, wd] = inp.d;
    let co = if bwd { w.d[1] } else { w.d[0] };
    let mut out = Vec::with_capacity(n * co * h * wd);
    for nn in 0..n {
        for k in 0..co {
            for oy in 0..h {
                for ox in 0..wd {
                    let (y0, x0) = (2 * (oy / 2) as i64 - 1, 2 * (ox / 2) as i64 - 1);
                    let (i, j) = (oy % 2, ox % 2);
                    let mut s = 0.0;
                    for c in 0..ci {
                        let mut g = [[0.0; 3]; 3];
                        for (a, row) in g.iter_mut().enumerate() {
                            for (b, v) in row.iter_mut().enumerate() {
                                *v = if bwd {
                                    w.at(c, k, 2 - a, 2 - b)
                                } else {
                                    w.at(k, c, a, b)
                                };
                            }
                        }
                        let mut d = [[0.0; 4]; 4];
                        for (a, row) in d.iter_mut().enumerate() {
                            for (b, v) in row.iter_mut().enumerate() {
                                *v = inp.pad(nn, c, y0 + a as i64, x0 + b as i64);
                            }
                        }
                        let mut tg = [[0.0; 3]; 4];
                        let mut u = [[0.0; 4]; 4];
                        let mut td = [[0.0; 4]; 4];
                        let mut v = [[0.0; 4]; 4];
                        for a in 0..4 {
                            for b in 0..3 {
                                tg[a][b] = (0..3).map(|m| G23[a][m] * g[m][b]).sum();
                            }
                        }
                        for a in 0..4 {
                            for b in 0..4 {
                                u[a][b] = (0..3).map(|m| tg[a][m] * G23[b][m]).sum();
                                td[a][b] = (0..4).map(|m| B23[a][m] * d[m][b]).sum();
                            }
                        }
                        for a in 0..4 {
                            for b in 0..4 {
                                v[a][b] = (0..4).map(|m| td[a][m] * B23[b][m]).sum();
                            }
                        }
                        for a in 0..4 {
                            for b in 0..4 {
                                s += A23[i][a] * A23[j][b] * u[a][b] * v[a][b];
                            }
                        }
                    }
                    if let Some(b) = bias {
                        s += b[k];
                    }
                    out.push((finite(s), ci + 13 + usize::from(bias.is_some())));
                }
            }
        }
    }
    out
}

/// The stride-2 polyphase forward (`winograd_s2_bound`): length C + 9 (+ 1 with a bias).
// The transforms index rows and columns of several matrices at once, as rocm-exp's
// conv_ref.cpp does.
#[allow(clippy::needless_range_loop)]
fn sw_s2_fwd(x: &Abs, w: &Abs, bias: Option<&[f64]>, oh: usize, ow: usize) -> Scale {
    const B: [[f64; 5]; 5] = [
        [0., 1., 0., 0., 0.],
        [0., 0., 0., 1., 0.],
        [1., 0., 1., 0., 0.],
        [0., 0., 1., 0., 0.],
        [0., 0., 1., 0., 1.],
    ];
    const G: [[f64; 3]; 5] = [
        [0., 1., 0.],
        [0., 1., 0.],
        [1., 0., 0.],
        [1., 0., 1.],
        [0., 0., 1.],
    ];
    const A: [[f64; 5]; 2] = [[1., 0., 1., 1., 0.], [0., 1., 0., 1., 1.]];
    let [n, c_in, _, _] = x.d;
    let k_out = w.d[0];
    let mut out = Vec::new();
    for nn in 0..n {
        for k in 0..k_out {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (y0, x0) = (4 * (oy / 2) as i64 - 1, 4 * (ox / 2) as i64 - 1);
                    let (i, j) = (oy % 2, ox % 2);
                    let mut s = 0.0;
                    for c in 0..c_in {
                        let mut d = [[0.0; 5]; 5];
                        for (a, row) in d.iter_mut().enumerate() {
                            for (b, v) in row.iter_mut().enumerate() {
                                *v = x.pad(nn, c, y0 + a as i64, x0 + b as i64);
                            }
                        }
                        let mut tg = [[0.0; 3]; 5];
                        for a in 0..5 {
                            for b in 0..3 {
                                tg[a][b] = (0..3).map(|m| G[a][m] * w.at(k, c, m, b)).sum();
                            }
                        }
                        let mut u = [[0.0; 5]; 5];
                        let mut td = [[0.0; 5]; 5];
                        for a in 0..5 {
                            for b in 0..5 {
                                u[a][b] = (0..3).map(|m| tg[a][m] * G[b][m]).sum();
                                td[a][b] = (0..5).map(|m| B[a][m] * d[m][b]).sum();
                            }
                        }
                        for a in 0..5 {
                            for b in 0..5 {
                                let v: f64 = (0..5).map(|m| td[a][m] * B[b][m]).sum();
                                s += A[i][a] * A[j][b] * u[a][b] * v;
                            }
                        }
                    }
                    if let Some(b) = bias {
                        s += b[k];
                    }
                    out.push((finite(s), c_in + 9 + usize::from(bias.is_some())));
                }
            }
        }
    }
    out
}

/// The stride-2 polyphase input gradient (`winograd_s2b_bound`): length K + 9.
fn sw_s2_bwd(dy: &Abs, w: &Abs, h: usize, wd: usize) -> Scale {
    const B: [[f64; 3]; 5] = [
        [1., 0., 0.],
        [0., 1., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 1., 1.],
    ];
    const G: [[f64; 3]; 5] = [
        [0., 1., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 0., 0.],
    ];
    const A: [[f64; 5]; 4] = [
        [1., 0., 0., 0., 0.],
        [0., 0., 1., 1., 0.],
        [0., 1., 0., 0., 0.],
        [0., 0., 0., 1., 1.],
    ];
    let [n, k_in, _, _] = dy.d;
    let c_out = w.d[1];
    let mut out = Vec::new();
    for nn in 0..n {
        for c in 0..c_out {
            for iy in 0..h {
                for ix in 0..wd {
                    let (y0, x0) = (2 * (iy / 4) as i64, 2 * (ix / 4) as i64);
                    let (i, j) = (iy % 4, ix % 4);
                    let mut s = 0.0;
                    for k in 0..k_in {
                        let mut d = [[0.0; 3]; 3];
                        for (a, row) in d.iter_mut().enumerate() {
                            for (b, v) in row.iter_mut().enumerate() {
                                *v = dy.pad(nn, k, y0 + a as i64, x0 + b as i64);
                            }
                        }
                        let mut tg = [[0.0; 3]; 5];
                        let mut td = [[0.0; 3]; 5];
                        for a in 0..5 {
                            for b in 0..3 {
                                tg[a][b] = (0..3).map(|m| G[a][m] * w.at(k, c, m, b)).sum();
                                td[a][b] = (0..3).map(|m| B[a][m] * d[m][b]).sum();
                            }
                        }
                        for a in 0..5 {
                            for b in 0..5 {
                                let u: f64 = (0..3).map(|m| tg[a][m] * G[b][m]).sum();
                                let v: f64 = (0..3).map(|m| td[a][m] * B[b][m]).sum();
                                s += A[i][a] * A[j][b] * u * v;
                            }
                        }
                    }
                    out.push((finite(s), k_in + 9));
                }
            }
        }
    }
    out
}

/// The F(2, 3) weight gradient (`winograd_wrw_bound`): S_W over the 2 x 2 dY tiles and their
/// 4 x 4 input patches, `sum_t sum_ab |G|[a][r] |G|[b][s] Y[k][t][ab] V[c][t][ab]` with
/// Y = |A| |dY_t| |A|^T and V = |B^T| |d_t| |B|; length N T + 13.
// The transforms index rows and columns of several matrices at once, as rocm-exp's
// conv_ref.cpp does.
#[allow(clippy::needless_range_loop)]
fn sw_wrw(x: &Abs, dy: &Abs) -> Scale {
    const AY: [[f64; 2]; 4] = [[1., 0.], [1., 1.], [1., 1.], [0., 1.]];
    let [n, c_in, h, wd] = x.d;
    let k_out = dy.d[1];
    let (th, tw) = (h.div_ceil(2), wd.div_ceil(2));
    let tiles = n * th * tw;
    // Y[k][t][16], V[c][t][16].
    let mut yt = vec![0.0; k_out * tiles * 16];
    let mut vt = vec![0.0; c_in * tiles * 16];
    for nn in 0..n {
        for ty in 0..th {
            for tx in 0..tw {
                let t = (nn * th + ty) * tw + tx;
                for k in 0..k_out {
                    let e = |a: usize, b: usize| {
                        dy.pad(nn, k, (2 * ty + a) as i64, (2 * tx + b) as i64)
                    };
                    for a in 0..4 {
                        for b in 0..4 {
                            let mut v = 0.0;
                            for i in 0..2 {
                                for j in 0..2 {
                                    v += AY[a][i] * AY[b][j] * e(i, j);
                                }
                            }
                            yt[(k * tiles + t) * 16 + a * 4 + b] = v;
                        }
                    }
                }
                for c in 0..c_in {
                    let mut d = [[0.0; 4]; 4];
                    for (a, row) in d.iter_mut().enumerate() {
                        for (b, v) in row.iter_mut().enumerate() {
                            *v = x.pad(
                                nn,
                                c,
                                2 * ty as i64 - 1 + a as i64,
                                2 * tx as i64 - 1 + b as i64,
                            );
                        }
                    }
                    let mut tmp = [[0.0; 4]; 4];
                    for a in 0..4 {
                        for b in 0..4 {
                            tmp[a][b] = (0..4).map(|m| B23[a][m] * d[m][b]).sum();
                        }
                    }
                    for a in 0..4 {
                        for b in 0..4 {
                            vt[(c * tiles + t) * 16 + a * 4 + b] =
                                (0..4).map(|m| tmp[a][m] * B23[b][m]).sum();
                        }
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(k_out * c_in * 9);
    for k in 0..k_out {
        for c in 0..c_in {
            let mut m = [0.0; 16];
            for t in 0..tiles {
                let (y, v) = (
                    &yt[(k * tiles + t) * 16..][..16],
                    &vt[(c * tiles + t) * 16..][..16],
                );
                for q in 0..16 {
                    m[q] += y[q] * v[q];
                }
            }
            for rr in 0..3 {
                for ss in 0..3 {
                    let mut s = 0.0;
                    for a in 0..4 {
                        for b in 0..4 {
                            s += G23[a][rr] * G23[b][ss] * m[a * 4 + b];
                        }
                    }
                    out.push((finite(s), tiles + 13));
                }
            }
        }
    }
    out
}

/// The transform-class judgement: an element with a finite `S_W` against
/// `2 L 2^-24 S_W + ulp`, the others against the GEMM bound `2 K 2^-24 sum|p| + ulp`. Returns the
/// largest ratio |gpu - cpu| / bound (to show what the bound admits).
#[track_caller]
fn check_wino(
    gpu: &Tensor,
    cpu: &Tensor,
    scale: &Scale,
    gemm_abs: &Tensor,
    gemm_k: usize,
    what: &str,
) -> f64 {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    let eps = unit_roundoff(DType::F32);
    let (g, c, a) = (floats(gpu), floats(cpu), floats(gemm_abs));
    assert_eq!(g.len(), scale.len(), "{what}: scale length");
    let mut worst: f64 = 0.0;
    for i in 0..g.len() {
        let u = ulp(DType::F32, g[i].abs().max(c[i].abs()));
        let bound = match scale[i] {
            (Some(s), l) => 2.0 * l as f64 * eps * s + u,
            (None, _) => 2.0 * gemm_k as f64 * eps * a[i] + u,
        };
        let diff = (g[i] - c[i]).abs();
        assert!(
            diff <= bound,
            "{what}: element {i}: gpu {} cpu {} bound {bound}",
            g[i],
            c[i]
        );
        worst = worst.max(diff / bound);
    }
    worst
}

/// The direct (GEMM) bound's largest ratio, without asserting.
fn gemm_ratio(gpu: &Tensor, cpu: &Tensor, gemm_abs: &Tensor, gemm_k: usize) -> f64 {
    let eps = unit_roundoff(DType::F32);
    let (g, c, a) = (floats(gpu), floats(cpu), floats(gemm_abs));
    (0..g.len())
        .map(|i| {
            let bound =
                2.0 * gemm_k as f64 * eps * a[i] + ulp(DType::F32, g[i].abs().max(c[i].abs()));
            (g[i] - c[i]).abs() / bound
        })
        .fold(0.0, f64::max)
}

fn abs_vec(t: &Tensor) -> Vec<f64> {
    floats(t).into_iter().map(f64::abs).collect()
}

/// The direction a path computes, from its name ("<program>:<d>:<configuration>"): 'f' for the
/// forward pass (f, and c8s9_wino's g / s), 'b' for the input's gradient (b, and v / x), 'w' for
/// the weight's (z).
fn dir_of(name: &str) -> char {
    match name.split(':').nth(1).unwrap().chars().next().unwrap() {
        'f' | 'g' | 's' => 'f',
        'b' | 'v' | 'x' => 'b',
        'z' => 'w',
        d => panic!("unknown direction {d} of {name}"),
    }
}

/// Runs `name` (forced) on `c` with random data and with small exact data, for the direction of
/// the path: transform class for the first, the CPU's bits for the second.
fn check_path(id: i32, name: &str, c: Conv, seed: u64) {
    let x = normal(&c.x, seed);
    let w = normal(&c.weight(), seed + 1);
    let b = normal(&[c.k], seed + 2);
    let dy = normal(&c.out(), seed + 3);
    let what = format!("{name} {c:?}");
    let out = c.out();
    match dir_of(name) {
        'f' => {
            let cpu = c.forward(&x, &w, &b);
            let abs = c.forward(&x.abs(), &w.abs(), &b.abs());
            let gpu = {
                let _f = force(id);
                c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                    .to(Device::Cpu)
            };
            let bias = c.bias.then(|| abs_vec(&b));
            let scale = if c.stride == 1 {
                sw_f23(&Abs::of(&x), &Abs::of(&w), bias.as_deref(), false)
            } else {
                sw_s2_fwd(&Abs::of(&x), &Abs::of(&w), bias.as_deref(), out[2], out[3])
            };
            let k = c.x[1] * 9 + usize::from(c.bias);
            check_wino(&gpu, &cpu, &scale, &abs, k, &what);
        }
        'b' => {
            let cpu = backward_one(c, &x, &w, &dy, true, None);
            let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), true, None);
            let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id))
                .to(Device::Cpu);
            let scale = if c.stride == 1 {
                sw_f23(&Abs::of(&dy), &Abs::of(&w), None, true)
            } else {
                sw_s2_bwd(&Abs::of(&dy), &Abs::of(&w), c.x[2], c.x[3])
            };
            check_wino(&gpu, &cpu, &scale, &abs, c.k * 9, &what);
        }
        _ => {
            let cpu = backward_one(c, &x, &w, &dy, false, None);
            let abs = backward_one(c, &x.abs(), &w.abs(), &dy.abs(), false, None);
            let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), false, Some(id))
                .to(Device::Cpu);
            let scale = sw_wrw(&Abs::of(&x), &Abs::of(&dy));
            check_wino(&gpu, &cpu, &scale, &abs, out[0] * out[2] * out[3], &what);
        }
    }
    // Small exact data: the CPU's bits.
    let xs = small_exact(&c.x, seed + 10);
    let ws = small_exact(&c.weight(), seed + 11);
    let bs = small_exact(&[c.k], seed + 12);
    let dys = small_exact(&c.out(), seed + 13);
    let what = format!("{name} exact {c:?}");
    match dir_of(name) {
        'f' => {
            let cpu = c.forward(&xs, &ws, &bs);
            let _f = force(id);
            let gpu = c.forward(&xs.to(GPU), &ws.to(GPU), &bs.to(GPU));
            assert_bitwise(&gpu, &cpu, &what);
        }
        'b' => {
            let cpu = backward_one(c, &xs, &ws, &dys, true, None);
            let gpu = backward_one(c, &xs.to(GPU), &ws.to(GPU), &dys.to(GPU), true, Some(id));
            assert_bitwise(&gpu, &cpu, &what);
        }
        _ => {
            let cpu = backward_one(c, &xs, &ws, &dys, false, None);
            let gpu = backward_one(c, &xs.to(GPU), &ws.to(GPU), &dys.to(GPU), false, Some(id));
            assert_bitwise(&gpu, &cpu, &what);
        }
    }
}

/// Shapes for a path of stride `s`: whole tiles and odd tails of the plane, channel counts that
/// are not multiples of the tiles, one to five images, with and without bias.
fn shapes(s: usize) -> Vec<Conv> {
    if s == 1 {
        vec![
            conv([1, 13, 7, 7], 21, 1, true),
            conv([3, 19, 13, 14], 37, 1, false),
            conv([2, 16, 28, 28], 32, 1, true),
            conv([5, 8, 6, 9], 70, 1, false),
            // K % 16 == 0 with an odd tile count (75): c8s9_wino's general NN loader.
            conv([3, 32, 10, 10], 32, 1, true),
        ]
    } else {
        vec![
            conv([1, 13, 14, 14], 21, 2, true),
            conv([3, 19, 13, 15], 37, 2, false),
            conv([2, 16, 28, 28], 32, 2, true),
            conv([5, 8, 9, 6], 70, 2, false),
            // K % 16 == 0 with an odd tile count (27).
            conv([3, 32, 10, 10], 32, 2, true),
        ]
    }
}

fn stride_of(name: &str) -> usize {
    if name.starts_with("k5w:") || name.contains(":s:") || name.contains(":x:") {
        2
    } else {
        1
    }
}

const WINO_PREFIXES: [&str; 6] = ["k2w:", "k2g:", "k5w:", "k3fw:", "c8s9_wino:", "c8n:x:"];

fn wino_paths() -> Vec<(i32, String)> {
    let mut v = paths_matching(&WINO_PREFIXES);
    v.extend(paths_matching(&["c8n:z:"]));
    v
}

/// Every Winograd path, forced, matches the CPU: transform class on random data, bits on small
/// exact data, over whole tiles and tails; and the weight-gradient paths on shapes where the
/// rules split their reduction (k3fw /s8 and /s4, c8n z: /s4).
#[test]
fn wino_all_paths_match_cpu() {
    let all = wino_paths();
    assert_eq!(all.len(), 20, "the Winograd paths");
    for (id, name) in &all {
        for (i, c) in shapes(stride_of(name)).into_iter().enumerate() {
            check_path(*id, name, c, 1000 + 100 * i as u64);
        }
    }
    for (name, c) in [
        ("k3fw:z:k32c32t8", conv([16, 16, 28, 28], 24, 1, false)),
        ("k3fw:z:k64c32t8", conv([16, 72, 28, 28], 16, 1, false)),
        ("c8n:z:64x64t4x4k16", conv([1, 16, 56, 56], 20, 1, false)),
    ] {
        check_path(path_id(name), name, c, 3000);
    }
}

/// The transform class admits what the GEMM bound does not: rocm-exp conv/k2_wino_props.py's
/// construction (a weight with only g00 = 1/3, an input of 0.1 with one 1e-3) exceeds the GEMM
/// bound on F(2, 3) and stays inside the transform class; and a tile with a 2^20 dynamic range
/// stays inside it.
#[test]
fn wino_transform_class_admits_the_construction_and_dynamic_range() {
    let c = conv([1, 1, 6, 6], 1, 1, false);
    let x = from_fn(
        c.x,
        |_, _, y, xx| if (y, xx) == (1, 1) { 1e-3 } else { 0.1 },
    );
    let w = from_fn(
        c.weight(),
        |_, _, r, s| if (r, s) == (0, 0) { 1.0 / 3.0 } else { 0.0 },
    );
    let b = homura::zeros([1]);
    let cpu = c.forward(&x, &w, &b);
    let abs = c.forward(&x.abs(), &w.abs(), &b);
    let mut worst_gemm: f64 = 0.0;
    for name in ["k2w:f:k32t32", "k2g:f:k16t16c4g4"] {
        let gpu = {
            let _f = force(path_id(name));
            c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                .to(Device::Cpu)
        };
        let scale = sw_f23(&Abs::of(&x), &Abs::of(&w), None, false);
        check_wino(&gpu, &cpu, &scale, &abs, 9, name);
        worst_gemm = worst_gemm.max(gemm_ratio(&gpu, &cpu, &abs, 9));
    }
    assert!(
        worst_gemm > 1.0,
        "the construction should exceed the GEMM bound (ratio {worst_gemm})"
    );

    // Dynamic range 2^20 inside the tiles.
    let c = conv([2, 16, 14, 14], 24, 1, true);
    let x = &normal(&c.x, 77)
        * &from_fn(c.x, |_, ch, y, xx| {
            if (ch + y + xx) % 5 == 0 {
                1048576.0
            } else {
                1.0
            }
        });
    let w = normal(&c.weight(), 78);
    let b = normal(&[c.k], 79);
    let cpu = c.forward(&x, &w, &b);
    let abs = c.forward(&x.abs(), &w.abs(), &b.abs());
    for name in ["k2w:f:k64t32w", "k2g:f:k32t16c8g2"] {
        let gpu = {
            let _f = force(path_id(name));
            c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU))
                .to(Device::Cpu)
        };
        let scale = sw_f23(&Abs::of(&x), &Abs::of(&w), Some(&abs_vec(&b)), false);
        check_wino(&gpu, &cpu, &scale, &abs, 16 * 9 + 1, name);
    }
}

/// The transform-class judgement itself fails on wrong bounds: without the transforms' depth,
/// with the GEMM scale in place of S_W, or on offset / zeroed outputs.
#[test]
fn wino_judgement_rejects_wrong_results() {
    let c = conv([1, 4, 8, 8], 4, 1, false);
    let x = normal(&c.x, 91);
    let w = normal(&c.weight(), 92);
    let b = homura::zeros([4]);
    let cpu = c.forward(&x, &w, &b);
    let abs = c.forward(&x.abs(), &w.abs(), &b);
    let scale = sw_f23(&Abs::of(&x), &Abs::of(&w), None, false);
    // A result off by 1e-3 of the largest output fails.
    let wrong = &cpu + 1e-3;
    let r = std::panic::catch_unwind(|| check_wino(&wrong, &cpu, &scale, &abs, 36, "wrong"));
    assert!(r.is_err(), "an offset result must fail");
    // Output zeroed fails.
    let zero = homura::zeros(cpu.shape());
    let r = std::panic::catch_unwind(|| check_wino(&zero, &cpu, &scale, &abs, 36, "zero"));
    assert!(r.is_err(), "a zero result must fail");
    // Using the GEMM bound (scale = None) in place of S_W fails on the construction example.
    let cc = conv([1, 1, 6, 6], 1, 1, false);
    let xc = from_fn(
        cc.x,
        |_, _, y, xx| if (y, xx) == (1, 1) { 1e-3 } else { 0.1 },
    );
    let wc = from_fn(
        cc.weight(),
        |_, _, r, s| if (r, s) == (0, 0) { 1.0 / 3.0 } else { 0.0 },
    );
    let bc = homura::zeros([1]);
    let cpuc = cc.forward(&xc, &wc, &bc);
    let absc = cc.forward(&xc.abs(), &wc.abs(), &bc);
    let gpuc = {
        let _f = force(path_id("k2w:f:k32t32"));
        cc.forward(&xc.to(GPU), &wc.to(GPU), &bc.to(GPU))
            .to(Device::Cpu)
    };
    let gemm_only: Scale = vec![(None, 9); cpuc.num_elements()];
    let r = std::panic::catch_unwind(|| check_wino(&gpuc, &cpuc, &gemm_only, &absc, 9, "gemm"));
    assert!(
        r.is_err(),
        "applying the GEMM bound to the Winograd construction must fail"
    );
    // Dropping the transform depth (+13) rejects an error that the full transform bound admits.
    let full = sw_f23(&Abs::of(&xc), &Abs::of(&wc), None, false);
    let (s0, l0) = full[0];
    let s0 = s0.unwrap();
    let eps = unit_roundoff(DType::F32);
    let mut vals: Vec<f32> = cpuc.to_vec();
    let u0 = ulp(DType::F32, vals[0].abs() as f64);
    let mid = (2.0 * (l0 - 13) as f64 * eps * s0 + 2.0 * l0 as f64 * eps * s0) * 0.5 + u0;
    vals[0] += mid as f32;
    let nudged = Tensor::from_vec(vals, cpuc.shape());
    check_wino(&nudged, &cpuc, &full, &absc, 9, "full depth");
    let no_depth: Scale = full
        .iter()
        .map(|&(s, l)| (s, l.saturating_sub(13)))
        .collect();
    let r = std::panic::catch_unwind(|| check_wino(&nudged, &cpuc, &no_depth, &absc, 9, "nodepth"));
    assert!(
        r.is_err(),
        "dropping the transform depth (+13) must reject an in-bound error"
    );
}

/// Non-finite values and R135 (review/M4.md step 6 item 2, step 10 plan section 3): on every
/// fused path, the classes (finite / Inf / NaN) and the bits of the CPU, for an Inf weight
/// (first and last), an Inf input (x or dY), a NaN bias, the transform overflow of 3e38 (the
/// direct sum is finite) and, for the input gradient, an Inf weight on terms that don't exist.
#[test]
fn wino_non_finite_values_take_the_direct_sum() {
    for (id, name) in wino_paths() {
        let s = stride_of(&name);
        let c = conv([2, 5, 9, 10], 6, s, true);
        let x = small_exact(&c.x, 51);
        let w = small_exact(&c.weight(), 52);
        let b = small_exact(&[c.k], 53);
        let dy = small_exact(&c.out(), 54);
        let nw = c.weight().iter().product::<usize>();
        let set = |t: &Tensor, i: usize, v: f32| {
            let mut d: Vec<f32> = t.to_vec();
            d[i] = v;
            Tensor::from_vec(d, t.shape())
        };
        let run = |x: &Tensor, w: &Tensor, b: &Tensor, dy: &Tensor, what: &str| match dir_of(&name)
        {
            'f' => {
                let cpu = c.forward(x, w, b);
                let _f = force(id);
                let gpu = c.forward(&x.to(GPU), &w.to(GPU), &b.to(GPU));
                assert_bitwise(&gpu, &cpu, &format!("{name} {what}"));
            }
            'b' => {
                let cpu = backward_one(c, x, w, dy, true, None);
                let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), true, Some(id));
                assert_bitwise(&gpu, &cpu, &format!("{name} {what}"));
            }
            _ => {
                let cpu = backward_one(c, x, w, dy, false, None);
                let gpu = backward_one(c, &x.to(GPU), &w.to(GPU), &dy.to(GPU), false, Some(id));
                assert_bitwise(&gpu, &cpu, &format!("{name} {what}"));
            }
        };
        run(&x, &set(&w, 0, f32::INFINITY), &b, &dy, "infw");
        run(
            &x,
            &set(&w, nw - 1, f32::NEG_INFINITY),
            &b,
            &dy,
            "infw-last",
        );
        run(&set(&x, 37, f32::INFINITY), &w, &b, &dy, "infx");
        run(&x, &w, &b, &set(&dy, 23, f32::INFINITY), "infdy");
        run(
            &set(&x, 11, f32::NAN),
            &w,
            &b,
            &set(&dy, 5, f32::NAN),
            "nan",
        );
        if dir_of(&name) == 'f' && c.bias {
            run(&x, &w, &set(&b, 2, f32::NAN), &dy, "nan bias");
        }
        // The transform overflow: two inputs of 3e38 on a tile's diagonal and only the centre
        // weight (the direct sum is 3e38 or 0, the transformed values overflow).
        let big = from_fn(c.x, |_, _, y, xx| {
            if (y, xx) == (1, 1) || (y, xx) == (2, 2) {
                3e38
            } else {
                0.0
            }
        });
        let centre = from_fn(c.weight(), |k, ch, r, s2| {
            if k == ch && (r, s2) == (1, 1) {
                1.0
            } else {
                0.0
            }
        });
        let bigdy = from_fn(c.out(), |_, _, y, xx| {
            if (y, xx) == (1, 1) || (y, xx) == (2, 2) {
                3e38
            } else {
                0.0
            }
        });
        run(&big, &centre, &homura::zeros([c.k]), &bigdy, "overflow");
    }
    // Padding: one input of 1 and an Inf in the corner tap: the padded zeros give NaN (fwd).
    for name in ["k2w:f:k32t32", "k2g:f:k16t16c4g4", "k5w:f:k32t16c8r4x2"] {
        let s = stride_of(name);
        let c = conv([1, 1, 5, 5], 1, s, false);
        let x = from_fn(c.x, |_, _, y, xx| if (y, xx) == (2, 2) { 1.0 } else { 0.0 });
        let w = from_fn(c.weight(), |_, _, r, s2| {
            if (r, s2) == (0, 0) {
                f32::INFINITY
            } else {
                1.0
            }
        });
        let cpu = conv2d(&x, &w, None, c.options());
        let _f = force(path_id(name));
        let gpu = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
        assert_bitwise(&gpu, &cpu, &format!("{name} padding 0 * inf"));
    }
}

/// Without a bias the transformed value is written as it is: the result equals the one with a
/// bias of -0 (x + -0 = x for every x, -0 included), and the data give some -0 outputs (F(2, 3)).
#[test]
fn wino_no_bias_keeps_negative_zero() {
    for (id, name) in wino_paths().into_iter().filter(|(_, n)| dir_of(n) == 'f') {
        let c = conv([2, 16, 8, 8], 16, stride_of(&name), true);
        // Products of 2^-80 * -2^-80 underflow to -0.
        let x = from_fn(c.x, |_, _, _, _| 8.271806e-25);
        let w = from_fn(c.weight(), |_, _, _, _| -8.271806e-25);
        let _f = force(id);
        let plain = conv2d(&x.to(GPU), &w.to(GPU), None, c.options());
        let mz = Tensor::from_vec(vec![-0.0f32; c.k], [c.k]);
        let biased = conv2d(&x.to(GPU), &w.to(GPU), Some(&mz.to(GPU)), c.options()).to(Device::Cpu);
        assert_bitwise(&plain, &biased, &format!("{name} no bias = bias -0"));
        // The polyphase output sums m0 + m2 + m3 with positions whose products are exact zeros
        // (+0): it can't give -0 here, so only F(2, 3) checks the power of the comparison.
        if stride_of(&name) == 2 {
            continue;
        }
        let v: Vec<f32> = plain.to(Device::Cpu).to_vec();
        assert!(
            v.iter().any(|z| z.to_bits() == (-0.0f32).to_bits()),
            "{name}: no -0 output, the check has no power"
        );
    }
}

/// Unaligned 4-byte input views and blocks added along x are taken by every fused path.
#[test]
fn wino_unaligned_views_and_extra_blocks() {
    fn unaligned(t: &Tensor) -> Tensor {
        let n = t.num_elements();
        let mut buf = vec![f32::NAN; n + 3];
        let v: Vec<f32> = t.to_vec();
        buf[1..1 + n].copy_from_slice(&v);
        Tensor::from_vec(buf, [n + 3])
            .to(GPU)
            .narrow(0, 1, n)
            .reshape(t.shape())
    }
    for extra in [0u32, 1, 37] {
        let _eb = extra_blocks(extra);
        for (id, name, c) in wino_paths().into_iter().flat_map(|(id, name)| {
            let s = stride_of(&name);
            let f = dir_of(&name) == 'f';
            // The weight transforms of the multi-dispatch paths stride by their fixed 64 blocks:
            // K C past 64 x 256 elements takes more than one step of every block.
            let big = name.starts_with("c8s9_wino") || name.starts_with("c8n:x");
            let mut v = vec![(id, name.clone(), conv([2, 11, 10, 9], 13, s, f))];
            if big {
                v.push((id, name, conv([1, 136, 6, 6], 136, s, f)));
            }
            v
        }) {
            let x = small_exact(&c.x, 61);
            let w = small_exact(&c.weight(), 62);
            let b = small_exact(&[c.k], 63);
            let dy = small_exact(&c.out(), 64);
            let (xu, wu, bu, dyu) = (unaligned(&x), unaligned(&w), unaligned(&b), unaligned(&dy));
            let what = format!("{name} unaligned extra={extra}");
            match dir_of(&name) {
                'f' => {
                    let cpu = c.forward(&x, &w, &b);
                    let _f = force(id);
                    assert_bitwise(&c.forward(&xu, &wu, &bu), &cpu, &what);
                }
                'b' => {
                    let cpu = backward_one(c, &x, &w, &dy, true, None);
                    assert_bitwise(
                        &backward_one(c, &xu, &wu, &dyu, true, Some(id)),
                        &cpu,
                        &what,
                    );
                }
                _ => {
                    let cpu = backward_one(c, &x, &w, &dy, false, None);
                    assert_bitwise(
                        &backward_one(c, &xu, &wu, &dyu, false, Some(id)),
                        &cpu,
                        &what,
                    );
                }
            }
        }
    }
}

/// Second derivatives through the rules' 3 x 3 paths (Winograd where the rules choose it):
/// small exact data give the CPU's bits.
#[test]
fn wino_second_order_derivatives_match_cpu() {
    for c in [
        conv([2, 16, 8, 8], 16, 1, true),
        conv([1, 8, 14, 14], 16, 2, true),
    ] {
        let x = small_exact(&c.x, 801);
        let w = small_exact(&c.weight(), 802);
        let b = small_exact(&[c.k], 803);
        let go = small_exact(&c.out(), 804);
        let gx2 = small_exact(&c.x, 805);
        let gw2 = small_exact(&c.weight(), 806);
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
            (dx, dw, g2[0].clone().unwrap(), g2[1].clone().unwrap())
        };
        let (cdx, cdw, cd2x, cd2w) = run(Device::Cpu);
        let (gdx, gdw, gd2x, gd2w) = run(GPU);
        // Small exact data: every path (Winograd or direct) gives the CPU's bits.
        assert_bitwise(&gdx, &cdx, "2nd dx");
        assert_bitwise(&gdw, &cdw, "2nd dw");
        assert_bitwise(&gd2x, &cd2x, "2nd d2x");
        assert_bitwise(&gd2w, &cd2w, "2nd d2w");
    }
}

/// The split weight-gradient paths give the same bits in two processes.
#[test]
fn wino_split_is_bitwise_deterministic_across_processes() {
    let run_once = || -> Vec<u32> {
        let mut bits = Vec::new();
        for (id, name) in wino_paths().into_iter().filter(|(_, n)| dir_of(n) == 'w') {
            let c = conv([16, 32, 28, 28], 32, 1, false);
            let dw = backward_one(
                c,
                &normal(&c.x, 901).to(GPU),
                &normal(&c.weight(), 902).to(GPU),
                &normal(&c.out(), 903).to(GPU),
                false,
                Some(id),
            )
            .to(Device::Cpu);
            let _ = name;
            bits.extend(dw.to_vec::<f32>().into_iter().take(256).map(f32::to_bits));
        }
        bits
    };
    if std::env::var("HOMURA_WINO_DET_CHILD").as_deref() == Ok("1") {
        let line: Vec<String> = run_once().iter().map(|b| format!("{b:08x}")).collect();
        println!("WINO_DET:{}", line.join(","));
        return;
    }
    let mine = run_once();
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "wino_split_is_bitwise_deterministic_across_processes",
            "--nocapture",
        ])
        .env("HOMURA_WINO_DET_CHILD", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "child failed: {out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("WINO_DET:"))
        .expect("missing WINO_DET line");
    let theirs: Vec<u32> = if line.is_empty() {
        vec![]
    } else {
        line.split(',')
            .map(|s| u32::from_str_radix(s, 16).unwrap())
            .collect()
    };
    assert_eq!(mine, theirs, "Winograd split differed across processes");
}
