//! Matrix products on a ROCm GPU against the CPU (M4 step 5a): `matmul` and the scaled products
//! (`addmm`, `addmv`, `baddbmm`, `addbmm`), with the factors in every layout (row-major,
//! transposed, strided, broadcast batches) and shapes that cross the tiles of the paths. Integer
//! results have the CPU's bits; float results are within M4.12's classes (GEMM for products,
//! scaled products for the writeback); products that are exact on both have the same bits.
//! `addr`, an elementwise kernel, has the CPU's bits in every dtype (a NaN only has to be a NaN).
#![cfg(feature = "rocm")]

use std::panic::{AssertUnwindSafe, catch_unwind};

#[path = "common/rocm.rs"]
mod rocm;

use homura::{DType, Device, Scalar, Tensor};
use rocm::{GPU, assert_bitwise, assert_same, floats, ulp, unit_roundoff, values};

const INTS: [DType; 5] = [DType::U8, DType::I8, DType::I16, DType::I32, DType::I64];

/// (M, K, N) of the products: 1, odd sizes, sizes around the generic path's 64 x 64 tiles and
/// its 16 steps of k, and an empty dimension.
const SHAPES: [[usize; 3]; 10] = [
    [1, 1, 1],
    [1, 7, 1],
    [3, 5, 7],
    [16, 16, 16],
    [63, 17, 65],
    [64, 64, 64],
    [65, 33, 129],
    [130, 1, 3],
    [2, 0, 3],
    [0, 4, 5],
];

/// The factors `[B, M, K] @ [B, K, N]` on the CPU in a layout, with the same views on the GPU.
/// `values` makes the elements.
fn factors(
    shape: [usize; 3],
    batch: usize,
    layout: &str,
    values: &dyn Fn(usize, u64) -> Tensor,
) -> [(Tensor, Tensor); 2] {
    let [m, k, n] = shape;
    let make = |rows: usize, cols: usize, seed: u64, transposed: bool| {
        let base = values(batch * rows * cols * 2 + 3, seed);
        let view = |t: &Tensor| match layout {
            // Stored transposed: a unit stride along the rows.
            _ if transposed => t
                .narrow(0, 0, batch * rows * cols)
                .reshape([batch, cols, rows])
                .transpose(1, 2),
            // Every other element, from an offset: no unit stride.
            "strided" => t
                .narrow(0, 3, batch * rows * cols * 2)
                .reshape([batch, rows, cols, 2])
                .select(3, 1),
            _ => t
                .narrow(0, 1, batch * rows * cols)
                .reshape([batch, rows, cols]),
        };
        (view(&base), view(&base.to(GPU)))
    };
    let (ta, tb) = match layout {
        "NT" => (false, true),
        "TN" => (true, false),
        "TT" => (true, true),
        _ => (false, false),
    };
    [make(m, k, 11, ta), make(k, n, 12, tb)]
}

const LAYOUTS: [&str; 5] = ["NN", "NT", "TN", "TT", "strided"];

/// The entries, on 3-D factors: the result for (input, x, y, beta, alpha). `addmm` and `addmv`
/// take the first batch.
type Entry = (
    &'static str,
    fn(&Tensor, &Tensor, &Tensor, Scalar, Scalar) -> Tensor,
);

const ENTRIES: [Entry; 5] = [
    ("matmul", |_, x, y, _, _| x.matmul(y)),
    ("addmm", |c, x, y, b, a| {
        c.addmm(&x.select(0, 0), &y.select(0, 0), b, a)
    }),
    ("addmv", |c, x, y, b, a| {
        c.addmv(&x.select(0, 0), &y.select(0, 0).select(1, 0), b, a)
    }),
    ("baddbmm", |c, x, y, b, a| c.baddbmm(x, y, b, a)),
    ("addbmm", |c, x, y, b, a| c.addbmm(x, y, b, a)),
];

/// The input of an entry, broadcast from a smaller shape where the result allows it.
fn input_shape(entry: &str, batch: usize, m: usize, n: usize) -> Vec<usize> {
    match entry {
        "addmv" => vec![m],
        "baddbmm" => vec![batch, 1, n],
        _ => vec![n],
    }
}

#[test]
fn integer_products_have_the_cpus_bits() {
    let coefficients = [(1, 1), (0, 1), (1, 0), (-1, 3), (2, -1)];
    for dtype in INTS {
        let v = |n: usize, seed: u64| values(dtype, n, seed);
        for shape in SHAPES {
            let [m, _, n] = shape;
            for batch in [1, 3] {
                for layout in LAYOUTS {
                    let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &v);
                    for (entry, f) in ENTRIES {
                        if entry == "addmv" && n == 0 {
                            continue;
                        }
                        let input = values(dtype, n.max(m) * batch + 1, 13);
                        let shape_c = input_shape(entry, batch, m, n);
                        let count: usize = shape_c.iter().product();
                        let cc = input.narrow(0, 0, count).reshape(shape_c.clone());
                        let cg = cc.to(GPU);
                        for (beta, alpha) in coefficients {
                            let what = format!(
                                "{entry} {dtype} {shape:?} batch {batch} {layout} beta {beta} alpha {alpha}"
                            );
                            let (b, a) = (Scalar::Int(beta), Scalar::Int(alpha));
                            assert_same(&f(&cg, &xg, &yg, b, a), &f(&cc, &xc, &yc, b, a), &what);
                        }
                    }
                }
            }
        }
    }
}

/// Moderate finite values of a float dtype (normal, of both signs, no overflow in a product).
fn moderate(dtype: DType) -> impl Fn(usize, u64) -> Tensor {
    move |n, seed| {
        homura::manual_seed(seed);
        homura::randn([n]).mul(3.0).to(dtype)
    }
}

const FLOATS: [DType; 4] = [DType::F16, DType::BF16, DType::F32, DType::F64];

/// The computation type of a float dtype (the CPU's opmath, and the GPU's accumulator): f32 for
/// half precision.
fn op(dtype: DType) -> DType {
    match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    }
}

/// `|gpu - cpu| <= c * K * eps * sum_k |a_ik * b_kj| + u_out(max(|gpu|, |cpu|))` (M4.12, GEMM),
/// with `abs` the CPU's `|a| @ |b|` in f64 and `eps` the unit roundoff of the accumulator.
#[track_caller]
fn check_gemm(gpu: &Tensor, cpu: &Tensor, abs: &Tensor, k: usize, what: &str) {
    assert_eq!(gpu.device(), GPU, "{what}");
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}");
    let dtype = cpu.dtype();
    let eps = unit_roundoff(op(dtype));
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

#[test]
fn float_products_are_within_the_gemm_class() {
    for dtype in FLOATS {
        let v = moderate(dtype);
        for shape in SHAPES {
            for batch in [1, 3] {
                for layout in LAYOUTS {
                    let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &v);
                    let what = format!("matmul {dtype} {shape:?} batch {batch} {layout}");
                    let abs = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                    check_gemm(&xg.matmul(&yg), &xc.matmul(&yc), &abs, shape[1], &what);
                }
            }
        }
    }
}

/// The scaled products (M4.12, scaled products): the product within the GEMM class `E_P`, then
/// one rounding of `alpha * P` and one of the sum in the computation type, and one of the output.
/// `p_abs` is `sum_k |a_ik * b_kj|` (summed over the batches for `addbmm`), `p` the CPU's product
/// (in f64), `batches` the number of batches summed (1 otherwise).
#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check_scaled(
    gpu: &Tensor,
    cpu: &Tensor,
    p_abs: &Tensor,
    p: &Tensor,
    k: usize,
    batches: usize,
    (beta, alpha): (f64, f64),
    what: &str,
) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}");
    let dtype = cpu.dtype();
    // The intermediate steps round to the computation type, the result to the dtype.
    let o = op(dtype);
    let eps = unit_roundoff(o);
    let (g, c, pa, pv) = (floats(gpu), floats(cpu), floats(p_abs), floats(p));
    for i in 0..g.len() {
        let mut e_p = 2.0 * k as f64 * eps * pa[i] + batches as f64 * ulp(o, pv[i]);
        if batches > 1 {
            e_p += ulp(o, pv[i]) + batches as f64 * 2f64.powi(-53) * pa[i];
        }
        let mut bound = alpha.abs() * e_p + ulp(dtype, g[i].abs().max(c[i].abs()));
        if alpha != 1.0 {
            bound += ulp(o, (alpha * pv[i]).abs());
        }
        if beta != 0.0 {
            bound += ulp(o, c[i].abs().max(g[i].abs()));
        }
        assert!(
            (g[i] - c[i]).abs() <= bound,
            "{what}: element {i}: gpu {} cpu {} bound {bound}",
            g[i],
            c[i]
        );
    }
}

#[test]
fn float_scaled_products_are_within_their_class() {
    let coefficients = [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (-0.5, 3.0), (2.0, 0.1)];
    for dtype in FLOATS {
        let v = moderate(dtype);
        for shape in SHAPES {
            let [m, k, n] = shape;
            for batch in [1, 3] {
                for layout in LAYOUTS {
                    let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &v);
                    let abs3 = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                    let p3 = xc.matmul(&yc).to(DType::F64);
                    for (entry, f) in &ENTRIES[1..] {
                        if *entry == "addmv" && n == 0 {
                            continue;
                        }
                        let shape_c = input_shape(entry, batch, m, n);
                        let cc = v(shape_c.iter().product(), 14).reshape(shape_c.clone());
                        let cg = cc.to(GPU);
                        let (pa, p, batches) = match *entry {
                            "addmm" => (abs3.select(0, 0), p3.select(0, 0), 1),
                            "addmv" => (
                                abs3.select(0, 0).select(1, 0),
                                p3.select(0, 0).select(1, 0),
                                1,
                            ),
                            "baddbmm" => (abs3.clone(), p3.clone(), 1),
                            _ => (abs3.sum_dim(0, false), p3.sum_dim(0, false), batch),
                        };
                        for (beta, alpha) in coefficients {
                            let what = format!(
                                "{entry} {dtype} {shape:?} batch {batch} {layout} beta {beta} alpha {alpha}"
                            );
                            let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                            let gpu = f(&cg, &xg, &yg, b, a);
                            let cpu = f(&cc, &xc, &yc, b, a);
                            check_scaled(&gpu, &cpu, &pa, &p, k, batches, (beta, alpha), &what);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn exact_products_have_the_cpus_bits() {
    // Small integers: every product and sum is exact in f32 and f64, whatever the order (and
    // half precision rounds the same exact f32 values once).
    for dtype in FLOATS {
        let small = |n: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [n]).to(dtype)
        };
        for shape in SHAPES {
            for layout in LAYOUTS {
                let [(xc, xg), (yc, yg)] = factors(shape, 3, layout, &small);
                let what = format!("{dtype} {shape:?} {layout}");
                assert_same(&xg.matmul(&yg), &xc.matmul(&yc), &what);
                let [m, _, n] = shape;
                let cc = small(m * n, 15).reshape([m, n]);
                let cg = cc.to(GPU);
                assert_same(
                    &cg.addbmm(&xg, &yg, 2, -3),
                    &cc.addbmm(&xc, &yc, 2, -3),
                    &what,
                );
            }
        }
    }
    let f32s = |v: &[f32], shape: &[usize]| Tensor::from_slice(v, shape.to_vec());
    let both = |t: Tensor| (t.to(GPU), t);
    // addbmm rounds each batch's product, then adds them in f64: [2^24, 1, -2^24] gives 1.
    let two24 = (1u32 << 24) as f32;
    let (b1g, b1) = both(f32s(&[two24, 1.0, -two24], &[3, 1, 1]));
    let (b2g, b2) = both(f32s(&[1.0; 3], &[3, 1, 1]));
    let (zg, z) = both(f32s(&[0.0], &[1, 1]));
    let out = zg.addbmm(&b1g, &b2g, 1, 1);
    assert_same(&out, &z.addbmm(&b1, &b2, 1, 1), "addbmm cancellation");
    assert_eq!(out.to(Device::Cpu).to_vec::<f32>(), [1.0]);
    // A beta of zero ignores NaN in the input; a zero alpha (F32) doesn't read the factors.
    let (ng, n) = both(f32s(&[f32::NAN], &[1, 1]));
    let (ig, i) = both(f32s(&[f32::INFINITY], &[1, 1]));
    let (tg, t) = both(f32s(&[3.0], &[1, 1]));
    assert_same(&ng.addmm(&tg, &tg, 0, 1), &n.addmm(&t, &t, 0, 1), "beta 0");
    assert_same(&tg.addmm(&ig, &ig, 1, 0), &t.addmm(&i, &i, 1, 0), "alpha 0");
    // An empty inner dimension: the product is an exact zero, and Inf * 0 is NaN.
    let (eg, e) = both(homura::zeros([1, 0]));
    let (fg, f) = both(homura::zeros([0, 1]));
    let out = tg.addmm(&eg, &fg, 1, f64::INFINITY);
    assert_same(&out, &t.addmm(&e, &f, 1, f64::INFINITY), "k = 0");
    // No batches to add.
    let (ng, n) = both(homura::zeros([0, 1, 1]));
    assert_same(
        &tg.addbmm(&ng, &ng, 1, 1),
        &t.addbmm(&n, &n, 1, 1),
        "no batches",
    );
    // Integers wrap in i64: [2^53, 1, -2^53] gives 1, [i64::MAX, 1] wraps to i64::MIN.
    let i64s = |v: &[i64]| Tensor::from_slice(v, [v.len(), 1, 1]);
    let zero = Tensor::from_slice(&[0i64], [1, 1]);
    let p53 = 1i64 << 53;
    for v in [vec![p53, 1, -p53], vec![i64::MAX, 1]] {
        let (xg, x) = both(i64s(&v));
        let (og, o) = both(i64s(&vec![1; v.len()]));
        let (zg, z) = both(zero.clone());
        assert_same(
            &zg.addbmm(&xg, &og, 1, 1),
            &z.addbmm(&x, &o, 1, 1),
            "i64 addbmm",
        );
    }
}

#[test]
fn launches_are_split_at_the_grid_limits() {
    // More than 65535 row tiles of 64 (4,194,240 rows), and more than 65535 batches.
    let v = |n: usize, seed: u64| values(DType::I32, n, seed);
    let rows = 65536 * 64 + 5;
    let x = v(rows, 21).reshape([rows, 1]);
    let y = v(3, 22).reshape([1, 3]);
    assert_same(&x.to(GPU).matmul(&y.to(GPU)), &x.matmul(&y), "rows");
    let batches = 65536 + 7;
    let x = v(batches * 2, 23).reshape([batches, 1, 2]);
    let y = v(batches * 2, 24).reshape([batches, 2, 1]);
    assert_same(&x.to(GPU).matmul(&y.to(GPU)), &x.matmul(&y), "batches");
    let c = v(batches, 25).reshape([batches, 1, 1]);
    assert_same(
        &c.to(GPU).baddbmm(&x.to(GPU), &y.to(GPU), 2, 3),
        &c.baddbmm(&x, &y, 2, 3),
        "scaled batches",
    );
}

/// A factor of `rows x cols` in `dtype`, stored with 3 more columns per row that hold NaN (`inf`:
/// Inf), as a view on the CPU and the same view on the GPU; `transposed` stores it as the
/// transpose of a padded `cols x rows`.
fn padded(
    rows: usize,
    cols: usize,
    transposed: bool,
    dtype: DType,
    seed: u64,
    inf: bool,
) -> (Tensor, Tensor) {
    let (r, c) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let fill = if inf { f64::INFINITY } else { f64::NAN };
    let store = homura::full_with([r, c + 3], fill, dtype);
    homura::manual_seed(seed);
    store
        .narrow(1, 0, c)
        .copy_(&homura::randint(-8, 9, [r, c]).to(dtype));
    let view = |t: &Tensor| {
        let v = t.narrow(1, 0, c);
        if transposed { v.transpose(0, 1) } else { v }
    };
    (view(&store), view(&store.to(GPU)))
}

/// The H paths read whole vectors and rely on zero reads past a factor's range for its rows past
/// M or K; elements of a row past its end (the padding of a leading dimension) must not reach a
/// result. With NaN and Inf in the padding, every H path that takes padded factors, forced, gives
/// the CPU's bits on small integers (exact in f32).
#[test]
fn half_paths_ignore_the_padding_of_their_factors() {
    for (path, name, layout, tiles) in H_PATHS {
        let mut shapes = h_shapes(name, tiles);
        if name == "h06w1_narrow" {
            shapes = vec![[3, 64, 7], [16, 1001, 300], [5, 4096, 257]];
        }
        for (i, [m, k, n]) in shapes.into_iter().enumerate() {
            // h06ntw32 refuses an odd span of A (its range is rounded up to a dword).
            if [m, k, n] == [1, 1, 1] || (name == "h06ntw32" && (m - 1) * (k + 3) % 2 == 1) {
                continue;
            }
            let dtype = if i % 2 == 0 { DType::F16 } else { DType::BF16 };
            let (ta, tb) = (layout == "TN", layout == "NT");
            for inf in [false, true] {
                let (xc, xg) = padded(m, k, ta, dtype, 51, inf);
                let (yc, yg) = padded(k, n, tb, dtype, 52, inf);
                let got = {
                    let _f = force(path);
                    xg.matmul(&yg)
                };
                let what = format!("{name} {dtype} {:?} inf {inf}", [m, k, n]);
                assert_same(&got, &xc.matmul(&yc), &what);
            }
        }
    }
}

/// Infinities and NaN reach the result like on the CPU through every H path, forced (M4.12):
/// small integers with, in the last K element, a column of ones in A against +Inf and -Inf in B
/// (columns of ±Inf), a NaN in A's last row, and an infinity against a zero in the first K
/// element (NaN). A step of zero A against B's last step (which h06ntw32 computed for an odd
/// number of K steps, K = 256 and 768) would turn the infinite columns into NaN.
#[test]
fn half_paths_propagate_infinities_and_nan() {
    for (path, name, layout, tiles) in H_PATHS {
        let mut shapes = h_shapes(name, tiles);
        if name == "h06w1_narrow" {
            shapes = vec![[1, 1, 1], [3, 64, 7], [16, 1001, 300], [5, 4096, 257]];
        }
        for (i, [m, k, n]) in shapes.into_iter().enumerate() {
            if [m, k, n] == [1, 1, 1] && layout != "NN" {
                continue;
            }
            let dtype = if i % 2 == 0 { DType::F16 } else { DType::BF16 };
            let ints = |len: usize, seed: u64| {
                homura::manual_seed(seed);
                homura::randint(-8, 9, [len]).to(DType::F32).to_vec::<f32>()
            };
            let (mut a, mut b) = (ints(m * k, 61), ints(k * n, 62));
            for r in 0..m {
                a[r * k + k - 1] = 1.0;
            }
            b[(k - 1) * n] = f32::INFINITY;
            b[(k - 1) * n + n - 1] = f32::NEG_INFINITY;
            a[(m - 1) * k] = f32::NAN;
            if k > 1 {
                a[0] = 0.0;
                b[n - 1] = f32::INFINITY;
            }
            let x = Tensor::from_slice(&a, [m, k]).to(dtype);
            let y = Tensor::from_slice(&b, [k, n]).to(dtype);
            // Stored as the transpose of a contiguous matrix for TN's A and NT's B.
            let on_gpu = |t: &Tensor, transposed: bool| {
                if transposed {
                    t.transpose(0, 1).contiguous().to(GPU).transpose(0, 1)
                } else {
                    t.to(GPU)
                }
            };
            let (xg, yg) = (on_gpu(&x, layout == "TN"), on_gpu(&y, layout == "NT"));
            let got = {
                let _f = force(path);
                xg.matmul(&yg)
            };
            let what = format!("{name} {dtype} {:?}", [m, k, n]);
            assert_bitwise(&got, &x.matmul(&y), &what);
        }
    }
}

/// The NN paths of any shape read whole tiles along K too: B's rows past K must count as zero
/// however large its leading dimension, A's columns past K as zero whatever lies after them. With
/// K = 2 and B's rows 2^27 elements apart, the byte offset of B's row 16 is 2^32 and wraps onto
/// row 0 (row 17 onto row 1). A (17 x 2, compact) has +Inf at element 20, which the columns past
/// K of rows 0-10 reach (a K tile is 32 wide), and B has -Inf at column 5. A kernel that zeroes
/// only one of the two gives NaN (an infinity times zero).
#[test]
fn nn_rows_past_k_count_as_zero_with_any_leading_dimension() {
    let (m, k, n, ld) = (17usize, 2usize, 17usize, 1usize << 27);
    for dtype in [DType::F16, DType::BF16] {
        homura::manual_seed(73);
        let nonzero = |rows: usize, cols: usize, at: usize, inf: f32| {
            let s = homura::randint(0, 2, [rows * cols]).to(DType::F32) * 2.0 - 1.0;
            let mut v = (homura::randint(1, 9, [rows * cols]).to(DType::F32) * s).to_vec::<f32>();
            v[at] = inf;
            Tensor::from_slice(&v, [rows, cols]).to(dtype)
        };
        let a = nonzero(m, k, 20, f32::INFINITY);
        let b = nonzero(k, n, 5, f32::NEG_INFINITY);
        let flat = homura::zeros_with([ld + n], (dtype, GPU));
        for r in 0..k {
            flat.narrow(0, (r * ld) as i64, n)
                .copy_(&b.select(0, r as i64));
        }
        let bg = flat.unfold(0, n, ld);
        assert_eq!(bg.shape(), b.shape());
        let ag = a.to(GPU);
        let want = a.matmul(&b);
        for path in [-1, 14, 20] {
            let got = {
                let _f = force(path);
                ag.matmul(&bg)
            };
            assert_bitwise(&got, &want, &format!("{dtype} path {path}"));
        }
    }
}

/// The TN paths of any shape read whole tiles along K; the rows of A and B past K must count as
/// zero however large the leading dimension. With K = 2 and rows 2^27 elements apart (each factor
/// 256 MiB), the byte offset of row 16 is 2^32 and wraps onto row 0 (row 17 onto row 1): a read
/// that relies on offsets past the range adds the product a second time. With +Inf in A (row 3)
/// and -Inf in B (column 5), and no zeros, a kernel that zeroes the rows past K of only one
/// factor gives NaN there (the wrapped infinity times zero).
#[test]
fn tn_rows_past_k_count_as_zero_with_any_leading_dimension() {
    let (m, k, n, ld) = (17usize, 2usize, 17usize, 1usize << 27);
    for dtype in [DType::F16, DType::BF16] {
        homura::manual_seed(71);
        // A stored K x M (the transpose of A), B stored K x N, rows `ld` apart.
        let nonzero = |rows: usize, cols: usize, at: usize, inf: f32| {
            let s = homura::randint(0, 2, [rows * cols]).to(DType::F32) * 2.0 - 1.0;
            let mut v = (homura::randint(1, 9, [rows * cols]).to(DType::F32) * s).to_vec::<f32>();
            v[at] = inf;
            Tensor::from_slice(&v, [rows, cols]).to(dtype)
        };
        let at = nonzero(k, m, 3, f32::INFINITY);
        let b = nonzero(k, n, 5, f32::NEG_INFINITY);
        let stored = |t: &Tensor, cols: usize| {
            let flat = homura::zeros_with([ld + cols], (dtype, GPU));
            for r in 0..k {
                flat.narrow(0, (r * ld) as i64, cols)
                    .copy_(&t.select(0, r as i64));
            }
            flat.unfold(0, cols, ld)
        };
        let (atg, bg) = (stored(&at, m), stored(&b, n));
        assert_eq!(atg.shape(), at.shape());
        let want = at.transpose(0, 1).matmul(&b);
        for path in [-1, 16, 21] {
            let got = {
                let _f = force(path);
                atg.transpose(0, 1).matmul(&bg)
            };
            assert_bitwise(&got, &want, &format!("{dtype} path {path}"));
        }
    }
}

/// h06ntw32 takes any A below 2^31 bytes (since round 142; it took less than 2^30 before): two
/// rows of A 2^29 elements apart (A spans 1 GiB and 512 bytes). Its rows past M read from offsets
/// that wrap (row 4 at 2^32 bytes onto row 0) only for rows of the result it doesn't write.
#[test]
fn narrow_nt_takes_a_factor_of_a_gibibyte() {
    let (m, k, n, ld) = (2usize, 256usize, 32usize, 1usize << 29);
    for dtype in [DType::F16, DType::BF16] {
        homura::manual_seed(72);
        let a = homura::randint(-8, 9, [m, k]).to(dtype);
        let b = homura::randint(-8, 9, [n, k]).to(dtype);
        let flat = homura::zeros_with([ld + k], (dtype, GPU));
        for r in 0..m {
            flat.narrow(0, (r * ld) as i64, k)
                .copy_(&a.select(0, r as i64));
        }
        let ag = flat.unfold(0, k, ld);
        assert_eq!(ag.shape(), a.shape());
        let got = {
            let _f = force(28);
            ag.matmul(&b.to(GPU).transpose(0, 1))
        };
        assert_same(&got, &a.matmul(&b.transpose(0, 1)), &format!("{dtype}"));
    }
}

/// A half precision factor of more than 2^31 bytes (the H paths' 32-bit offsets and buffer
/// ranges refuse it): the generic path, with every row read from its own place. Row i of the
/// left factor is i mod 3, so a row read 2^20 rows (2 GiB) off, or from a wrapped offset, gives
/// another value.
#[test]
fn half_factors_past_2_31_bytes_take_the_generic_path() {
    let (k, rows) = (1024usize, 3 * 349_528usize);
    assert!(rows * k * 2 > 1 << 31);
    let pattern = Tensor::from_slice(&[0.0f32, 1.0, 2.0], [3, 1]).expand([3, k]);
    let a = pattern
        .to((DType::F16, GPU))
        .expand([rows / 3, 3, k])
        .contiguous()
        .reshape([rows, k]);
    let b = values(DType::I8, k * 3, 41).reshape([k, 3]).to(DType::F16);
    let sums = b.to(DType::F64).sum_dim(0, false).to_vec::<f64>();
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("panics");
        e.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    let bg = b.to(GPU);
    let m = message(&|| {
        let _f = force(20);
        drop(a.matmul(&bg))
    });
    assert_eq!(
        m,
        "matrix product path 20 can't take this description: a factor spans 2^31 bytes or more"
    );
    let out = a.matmul(&bg);
    for i in [
        0,
        1,
        2,
        rows / 2,
        (1 << 20) - 1,
        1 << 20,
        (1 << 20) + 1,
        rows - 2,
        rows - 1,
    ] {
        let got = out
            .select(0, i as i64)
            .to((DType::F64, Device::Cpu))
            .to_vec::<f64>();
        // Exact in f32, rounded to F16 once.
        let want: Vec<f64> = sums.iter().map(|s| (i % 3) as f64 * s).collect();
        let want = Tensor::from_slice(&want, [3])
            .to(DType::F16)
            .to(DType::F64)
            .to_vec::<f64>();
        assert_eq!(got, want, "row {i}");
    }
}

#[test]
fn bool_products_are_rejected() {
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("panics");
        e.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    let x = Tensor::from_slice(&[true, false], [1, 2]);
    let y = x.reshape([2, 1]);
    let cpu = message(&|| drop(x.matmul(&y)));
    assert_eq!(message(&|| drop(x.to(GPU).matmul(&y.to(GPU)))), cpu);
}

/// (batch dimensions, M, K, N) of products whose right factor is shared by the batches.
const SHARED: [(&[usize], usize, usize, usize); 6] = [
    // Folded: four rows of a long k (a narrow path), and of a short one (a tile path).
    (&[4], 1, 256, 300),
    (&[4], 1, 40, 300),
    (&[3], 5, 40, 70),
    (&[8], 16, 33, 65),
    (&[2, 3], 7, 19, 130),
    (&[2], 130, 17, 9),
];

/// Products whose batches share the right factor (a weight broadcast over the batches of the
/// input, as in `linear` without a bias on 3-D input) are folded by the library into one batch
/// of more rows: the CPU's results (integers bit for bit, floats within the GEMM class), and the
/// same where the left factor's rows don't continue from batch to batch (stored with the batch
/// inside, or broadcast) and nothing folds. The scaled products with a shared `batch2` fold with
/// a whole input or a bias row, not with one `[m, n]` matrix for every batch.
#[test]
fn products_with_a_shared_factor_match_the_cpu() {
    for dtype in [DType::F32, DType::F64, DType::I32, DType::U8] {
        let float = dtype.is_floating_point();
        let v = |n: usize, seed: u64| {
            if float {
                moderate(dtype)(n, seed)
            } else {
                values(dtype, n, seed)
            }
        };
        for (batch, m, k, n) in SHARED {
            let count: usize = batch.iter().product();
            let x_shape: Vec<usize> = batch.iter().copied().chain([m, k]).collect();
            let xc = v(count * m * k, 21).reshape(x_shape.clone());
            let x2 = v(m * k, 22).reshape([m, k]);
            let yc = v(k * n, 23).reshape([k, n]);
            let nd = batch.len() as i64;
            let front: Vec<i64> = [nd].into_iter().chain(0..nd).chain([nd + 1]).collect();
            let back: Vec<i64> = (1..=nd).chain([0, nd + 1]).collect();
            // The left factor as it is, with the batch inside each row ([m, batch..., k] permuted
            // back), and one [m, k] broadcast to every batch; made on each device, since a copy
            // to the GPU is contiguous.
            let views = |x: &Tensor, x2: &Tensor| {
                [
                    ("contiguous", x.clone()),
                    (
                        "batch inside",
                        x.permute(front.clone()).contiguous().permute(back.clone()),
                    ),
                    ("broadcast", x2.expand(x_shape.clone())),
                ]
            };
            let on_gpu = views(&xc.to(GPU), &x2.to(GPU));
            for ((name, x), (_, xg)) in views(&xc, &x2).into_iter().zip(on_gpu) {
                let what = format!("{dtype} {batch:?} x {m}x{k} @ {k}x{n}, x {name}");
                let (gpu, cpu) = (xg.matmul(&yc.to(GPU)), x.matmul(&yc));
                if float {
                    let abs = x.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                    check_gemm(&gpu, &cpu, &abs, k, &what);
                } else {
                    assert_same(&gpu, &cpu, &what);
                }
            }
            if batch.len() > 1 {
                continue;
            }
            // baddbmm with batch2 broadcast: the input whole, a bias row, one matrix for all.
            let b = batch[0];
            let y3 = yc.unsqueeze(0).expand([b, k, n]);
            let y3g = yc.to(GPU).unsqueeze(0).expand([b, k, n]);
            let inputs = [vec![b, m, n], vec![n], vec![m, n]];
            for shape_c in inputs {
                let cc = v(shape_c.iter().product(), 24).reshape(shape_c.clone());
                for (beta, alpha) in [(1.0, 1.0), (0.0, 2.0), (-0.5, 3.0)] {
                    let what = format!(
                        "baddbmm {dtype} [{b}, {m}, {k}] @ shared [{k}, {n}], input {shape_c:?}, beta {beta} alpha {alpha}"
                    );
                    let (bs, al) = if float {
                        (Scalar::Float(beta), Scalar::Float(alpha))
                    } else {
                        (Scalar::Int(beta as i64), Scalar::Int(alpha as i64))
                    };
                    let gpu = cc.to(GPU).baddbmm(&xc.to(GPU), &y3g, bs, al);
                    let cpu = cc.baddbmm(&xc, &y3, bs, al);
                    if float {
                        let pa = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                        let p = xc.matmul(&yc).to(DType::F64);
                        check_scaled(&gpu, &cpu, &pa, &p, k, 1, (beta, alpha), &what);
                    } else {
                        assert_same(&gpu, &cpu, &what);
                    }
                }
            }
        }
    }
}

/// `linear` without a bias on 3-D input (`input.matmul(weight.t())`, folded) and its gradients:
/// within the GEMM class of the CPU's.
#[test]
fn gradients_of_a_linear_without_bias_are_within_the_gemm_class() {
    let v = moderate(DType::F32);
    let abs = |a: &Tensor, b: &Tensor| a.abs().to(DType::F64).matmul(&b.abs().to(DType::F64));
    for (b, t, d, e) in [(4, 1, 300, 70), (3, 9, 40, 130)] {
        let (x, w) = (
            v(b * t * d, 51).reshape([b, t, d]),
            v(e * d, 52).reshape([e, d]),
        );
        let g = v(b * t * e, 53).reshape([b, t, e]);
        let f = |a: &[Tensor]| homura::nn::functional::linear(&a[0], &a[1], None);
        let (yc, gc) = gradients(&f, &[x.clone(), w.clone()], &g, Device::Cpu);
        let (yg, gg) = gradients(&f, &[x.clone(), w.clone()], &g, GPU);
        let what = format!("linear [{b}, {t}, {d}] -> {e}");
        check_gemm(&yg.to(GPU), &yc, &abs(&x, &w.transpose(0, 1)), d, &what);
        check_gemm(
            &gg[0].to(GPU),
            &gc[0],
            &abs(&g, &w),
            e,
            &format!("{what} dx"),
        );
        let dw_abs = abs(&g.flatten(0, 1).transpose(0, 1), &x.flatten(0, 1));
        check_gemm(
            &gg[1].to(GPU),
            &gc[1],
            &dw_abs,
            b * t,
            &format!("{what} dw"),
        );
    }
}

/// The products of the logging test: two of one description (logged once), one of another, and
/// one folded by the library. Inputs are generated locally from `rocm::Words` rather than the
/// process-global RNG so parallel tests in the parent process cannot race on `manual_seed`.
fn logged_products() -> Vec<Tensor> {
    let det = |n: usize, seed: u64, dtype: DType| {
        let mut w = rocm::Words::new(seed);
        let data: Vec<f32> = (0..n)
            .map(|_| {
                let u = ((w.next() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                (u * 2.0 - 1.0) * 3.0
            })
            .collect();
        Tensor::from_slice(&data, [n]).to(dtype)
    };
    let v = |n: usize, seed: u64| det(n, seed, DType::F32);
    let x = v(65 * 33, 31).reshape([65, 33]).to(GPU);
    let y = v(33 * 70, 32).reshape([33, 70]).to(GPU);
    let c = v(70, 33).to(GPU);
    // Four batches of one row that share y: logged as one batch of four rows.
    let s = v(4 * 33, 34).reshape([4, 1, 33]).to(GPU);
    // Half precision: the edge kernel, the narrow NT kernel, split-K in one launch (the slices
    // summed in slice order whichever block finishes last) and staggered K starts.
    let h = |n: usize, seed: u64, dtype: DType| det(n, seed, dtype).to(GPU);
    let xh = x.to(DType::F16);
    let w32 = h(32 * 256, 35, DType::BF16)
        .reshape([32, 256])
        .transpose(0, 1);
    let (r1, b1) = (
        h(4096, 36, DType::F16).reshape([1, 4096]),
        h(4096 * 4096, 37, DType::F16).reshape([4096, 4096]),
    );
    let (r128, b128) = (
        h(128 * 512, 38, DType::BF16).reshape([128, 512]),
        h(512 * 256, 39, DType::BF16).reshape([512, 256]),
    );
    // S9v2 F32 paths (M4 step 5d, R175): non-split-K (NN/NT/TN) and split-K (pws4).
    let s9_a = v(128 * 64, 41).reshape([128, 64]).to(GPU);
    let s9_b = v(64 * 128, 42).reshape([64, 128]).to(GPU);
    let s9_bt = v(128 * 64, 43).reshape([128, 64]).to(GPU).transpose(0, 1);
    let s9_at = v(64 * 256, 44).reshape([64, 256]).to(GPU).transpose(0, 1);
    let s9_b256 = v(64 * 256, 45).reshape([64, 256]).to(GPU);
    let s9_sk_a = v(128 * 4096, 46).reshape([128, 4096]).to(GPU);
    let s9_sk_b = v(4096 * 256, 47).reshape([4096, 256]).to(GPU);
    // TT: the smaller factor transposed into the workspace, then the NT path.
    let tt_a = v(128 * 128, 48).reshape([128, 128]).to(GPU).transpose(0, 1);
    let tt_b = v(256 * 128, 49).reshape([256, 128]).to(GPU).transpose(0, 1);
    vec![
        x.matmul(&y),
        x.matmul(&y),
        c.addmm(&x, &y, 0.5, 2.0),
        s.matmul(&y),
        s9_a.matmul(&s9_b),
        s9_a.matmul(&s9_bt),
        s9_at.matmul(&s9_b256),
        s9_sk_a.matmul(&s9_sk_b),
        xh.matmul(&y.to(DType::F16)),
        h(16 * 256, 40, DType::BF16).reshape([16, 256]).matmul(&w32),
        r1.matmul(&b1),
        r128.matmul(&b128),
        tt_a.matmul(&tt_b),
    ]
}

/// With `HOMURA_ROCM_GEMM_LOG=1` the choice is printed once per description; a second process
/// computes the same bits (the choice depends on the description only).
#[test]
fn the_choice_is_logged_once_and_the_same_in_another_process() {
    const NAME: &str = "the_choice_is_logged_once_and_the_same_in_another_process";
    if std::env::var_os("HOMURA_ROCM_GEMM_LOG").is_some() {
        for t in logged_products() {
            println!("bits {:?}", rocm::bits(&t));
        }
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
        .env("HOMURA_ROCM_GEMM_LOG", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let logged: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("homura: gemm"))
        .collect();
    assert_eq!(
        logged,
        [
            "homura: gemm f32 NN batch=1 m=65 n=70 k=33 sum_batches=0 scaled=0 -> s08a_s7a5_unal",
            "homura: gemm f32 NN batch=1 m=65 n=70 k=33 sum_batches=0 scaled=1 -> s08a_s7a5_unal",
            "homura: gemm f32 NN batch=1 m=4 n=70 k=33 sum_batches=0 scaled=0 -> fs_nn",
            "homura: gemm f32 NN batch=1 m=128 n=128 k=64 sum_batches=0 scaled=0 -> s09v2_ph_bxs_nn",
            "homura: gemm f32 NT batch=1 m=128 n=128 k=64 sum_batches=0 scaled=0 -> s09v2_ph_bxs_nt",
            "homura: gemm f32 TN batch=1 m=256 n=256 k=64 sum_batches=0 scaled=0 -> s09v2_ph_b_tn",
            "homura: gemm f32 NN batch=1 m=128 n=256 k=4096 sum_batches=0 scaled=0 -> s09v2_pws4_bxs_nn",
            "homura: gemm f16 NN batch=1 m=65 n=70 k=33 sum_batches=0 scaled=0 -> hs_nn",
            "homura: gemm bf16 NT batch=1 m=16 n=32 k=256 sum_batches=0 scaled=0 -> h06ntw32",
            "homura: gemm f16 NN batch=1 m=1 n=4096 k=4096 sum_batches=0 scaled=0 -> hs_nn",
            "homura: gemm bf16 NN batch=1 m=128 n=256 k=512 sum_batches=0 scaled=0 -> hs_nn",
            "homura: gemm f32 TT batch=1 m=128 n=256 k=128 sum_batches=0 scaled=0 -> tt_a_nt",
        ]
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    // The harness prints the test's name on the line of the first output, without a newline.
    let theirs: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.find("bits [").map(|i| &l[i..]))
        .collect();
    let ours: Vec<String> = logged_products()
        .iter()
        .map(|t| format!("bits {:?}", rocm::bits(t)))
        .collect();
    assert_eq!(theirs, ours);
}

/// The gradients of `f` at the inputs on `device`, for the output gradient `g`, on the CPU.
fn gradients(
    f: &dyn Fn(&[Tensor]) -> Tensor,
    inputs: &[Tensor],
    g: &Tensor,
    device: Device,
) -> (Tensor, Vec<Tensor>) {
    let xs: Vec<Tensor> = inputs.iter().map(|t| t.to(device).detach()).collect();
    for x in &xs {
        x.requires_grad_(true);
    }
    let y = f(&xs);
    let grads = homura::autograd::grad(
        &[&y],
        &xs.iter().collect::<Vec<_>>(),
        homura::autograd::GradOptions {
            grad_outputs: vec![Some(g.to(device))],
            ..Default::default()
        },
    );
    (
        y.detach().to(Device::Cpu),
        grads
            .into_iter()
            .map(|t| t.expect("a gradient").to(Device::Cpu))
            .collect(),
    )
}

/// `matmul` (with batch broadcasting) and `linear` on the GPU: the forward and every gradient
/// within the GEMM class of the CPU's (the bias gradient is a sum of `M` products of 1).
#[test]
fn gradients_of_products_are_within_the_gemm_class() {
    let v = moderate(DType::F32);
    let abs = |a: &Tensor, b: &Tensor| a.abs().to(DType::F64).matmul(&b.abs().to(DType::F64));
    // matmul [2, 1, 5, 7] @ [3, 7, 6]: the batch broadcasts to [2, 3].
    let (x, y) = (
        v(70, 41).reshape([2, 1, 5, 7]),
        v(126, 42).reshape([3, 7, 6]),
    );
    let g = v(180, 43).reshape([2, 3, 5, 6]);
    let f = |t: &[Tensor]| t[0].matmul(&t[1]);
    let (yc, gc) = gradients(&f, &[x.clone(), y.clone()], &g, Device::Cpu);
    let (yg, gg) = gradients(&f, &[x.clone(), y.clone()], &g, GPU);
    check_gemm(&yg.to(GPU), &yc, &abs(&x, &y), 7, "matmul");
    // dx = sum over the broadcast batch of g @ y^T; dy = sum of x^T @ g.
    let dx_abs = abs(&g, &y.transpose(-1, -2)).sum_dim(1, true);
    let dy_abs = abs(&x.transpose(-1, -2), &g).sum_dim(0, false);
    check_gemm(&gg[0].to(GPU), &gc[0], &dx_abs, 6 * 3, "matmul dx");
    check_gemm(&gg[1].to(GPU), &gc[1], &dy_abs, 5 * 2, "matmul dy");
    // linear: x [33, 65] (rows of 65 features), weight [70, 65], bias [70].
    let (x, w, b) = (
        v(33 * 65, 44).reshape([33, 65]),
        v(70 * 65, 45).reshape([70, 65]),
        v(70, 46),
    );
    let g = v(33 * 70, 47).reshape([33, 70]);
    let f = |t: &[Tensor]| homura::nn::functional::linear(&t[0], &t[1], Some(&t[2]));
    let (yc, gc) = gradients(&f, &[x.clone(), w.clone(), b.clone()], &g, Device::Cpu);
    let (yg, gg) = gradients(&f, &[x.clone(), w.clone(), b.clone()], &g, GPU);
    let y_abs = abs(&x, &w.transpose(0, 1)).add(b.abs().to(DType::F64));
    check_gemm(&yg.to(GPU), &yc, &y_abs, 65 + 1, "linear");
    check_gemm(&gg[0].to(GPU), &gc[0], &abs(&g, &w), 70, "linear dx");
    check_gemm(
        &gg[1].to(GPU),
        &gc[1],
        &abs(&g.transpose(0, 1), &x),
        33,
        "linear dw",
    );
    let db_abs = g.abs().to(DType::F64).sum_dim(0, false);
    check_gemm(&gg[2].to(GPU), &gc[2], &db_abs, 33, "linear db");
}

unsafe extern "C" {
    /// `hmr_gemm_select` on the calling thread chooses `path` (-1: its own rules), or fails if
    /// that path doesn't take the description.
    fn hmr_test_force_gemm_path(path: i32);
    /// The HS paths on the calling thread run the configuration (mr, ct, waves, ks) (mr 0: their
    /// rules'), and refuse descriptions while they lack it.
    fn hmr_test_force_gemm_hs_config(mr: i32, ct: i32, waves: i32, ks: i32);
    fn hmr_test_force_gemm_fs_config(rows: i32, cols: i32, waves: i32);
}

/// Forces `path` on this thread until dropped.
struct Forced;

fn force(path: i32) -> Forced {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_force_gemm_path(path) };
    Forced
}

impl Drop for Forced {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { hmr_test_force_gemm_path(-1) };
    }
}

/// The S series' paths (`HMR_GEMM_*` in csrc/homura_rocm.h), the layout they take and whether
/// they are the M <= 16 kernels.
const S_PATHS: [(i32, &str, &str, bool); 25] = [
    (1, "s08a_s7a5_unal", "NN", false),
    (2, "s07g_bk16", "NN", false),
    (3, "s08c_narrow_t256", "NN", true),
    (4, "s08c_splitk_t128", "NN", false),
    (5, "s08b_s8a1_nt", "NT", false),
    (6, "s08b_narrow_nt", "NT", true),
    (7, "s08b_splitk_nt_t128", "NT", false),
    (8, "s08b_s7g1_nt", "NT", false),
    (9, "s08b_s7g1_tn", "TN", false),
    (10, "s08b_narrow_tn", "TN", true),
    (32, "s09v2_pw_bxs_nn", "NN", false),
    (33, "s09v2_ph_bxs_nn", "NN", false),
    (34, "s09v2_pws4_bxs_nn", "NN", false),
    (35, "s09v2_pw_bxs_nt", "NT", false),
    (36, "s09v2_ph_bxs_nt", "NT", false),
    (37, "s09v2_pws4_bxs_nt", "NT", false),
    (38, "s09v2_p_b_tn", "TN", false),
    (39, "s09v2_ph_b_tn", "TN", false),
    (40, "s09v2_pws4_b_tn", "TN", false),
    (49, "fs_nn", "NN", false),
    (50, "fs_nt", "NT", false),
    (51, "fs_tn", "TN", false),
    (52, "fs_nn_swap", "NN", false),
    (53, "fs_nt_swap", "NT", false),
    (54, "fs_tn_swap", "TN", false),
];

/// The S9v2 paths (`M4 step 5d`) and their layouts.
const S9_PATHS: [(i32, &str, &str); 9] = [
    (32, "s09v2_pw_bxs_nn", "NN"),
    (33, "s09v2_ph_bxs_nn", "NN"),
    (34, "s09v2_pws4_bxs_nn", "NN"),
    (35, "s09v2_pw_bxs_nt", "NT"),
    (36, "s09v2_ph_bxs_nt", "NT"),
    (37, "s09v2_pws4_bxs_nt", "NT"),
    (38, "s09v2_p_b_tn", "TN"),
    (39, "s09v2_ph_b_tn", "TN"),
    (40, "s09v2_pws4_b_tn", "TN"),
];

/// (M, K, N) for the 128 x 128 tile paths: partial tiles, k not a multiple of 16 or 32 (an odd k
/// also makes S7g-1's leading dimension odd: scalar staging), several split-K slices, and one
/// with 128 tiles (a single slice for the split-K paths).
const TILED: [[usize; 3]; 6] = [
    [3, 5, 7],
    [127, 33, 129],
    [128, 64, 128],
    [130, 40, 257],
    [257, 300, 131],
    [1024, 40, 2048],
];

/// (M, K, N) for the M <= 16 paths: every row instance (1, 2, 4, 8, 16), one slice (k <= 16) and
/// several, columns past a block, a k that isn't a multiple of 4.
const NARROW: [[usize; 3]; 6] = [
    [2, 7, 3],
    [3, 40, 300],
    [5, 16, 257],
    [8, 33, 64],
    [9, 300, 513],
    [16, 1001, 31],
];

#[test]
fn every_path_matches_the_cpu() {
    let v = moderate(DType::F32);
    let small = |n: usize, seed: u64| {
        homura::manual_seed(seed);
        homura::randint(-8, 9, [n]).to(DType::F32)
    };
    for (path, name, layout, narrow) in S_PATHS {
        let shapes: &[[usize; 3]] = if narrow { &NARROW } else { &TILED };
        for &shape in shapes {
            let [m, k, n] = shape;
            // The 128-tile shape is there for the split-K paths' single slice; the CPU's
            // reference is slow, so it is checked once, without the writeback entries.
            let big = m * n >= 1 << 20;
            let split_k = name.contains("splitk") || name.contains("pws4");
            if big && !split_k {
                continue;
            }
            for batch in [1, 3] {
                if big && batch > 1 {
                    continue;
                }
                let what = format!("{name} {shape:?} batch {batch}");
                // Exact on both: the same bits.
                let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &small);
                let got = {
                    let _f = force(path);
                    xg.matmul(&yg)
                };
                assert_same(&got, &xc.matmul(&yc), &format!("{what} exact"));
                // Rounded: within the GEMM class, with the writeback of each entry.
                let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &v);
                let abs3 = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                let p3 = xc.matmul(&yc).to(DType::F64);
                let got = {
                    let _f = force(path);
                    xg.matmul(&yg)
                };
                check_gemm(&got, &xc.matmul(&yc), &abs3, k, &what);
                if big {
                    continue;
                }
                for (entry, f) in [ENTRIES[1], ENTRIES[3], ENTRIES[4]] {
                    if entry == "addbmm" && batch > 1 {
                        continue;
                    }
                    let shape_c = input_shape(entry, batch, m, n);
                    let cc = v(shape_c.iter().product(), 14).reshape(shape_c.clone());
                    let cg = cc.to(GPU);
                    let (pa, p) = match entry {
                        "addmm" => (abs3.select(0, 0), p3.select(0, 0)),
                        "baddbmm" => (abs3.clone(), p3.clone()),
                        _ => (abs3.sum_dim(0, false), p3.sum_dim(0, false)),
                    };
                    for (beta, alpha) in [(1.0, 1.0), (-0.5, 3.0), (0.0, 2.0)] {
                        let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                        let gpu = {
                            let _f = force(path);
                            f(&cg, &xg, &yg, b, a)
                        };
                        let cpu = f(&cc, &xc, &yc, b, a);
                        let what = format!("{what} {entry} beta {beta} alpha {alpha}");
                        check_scaled(&gpu, &cpu, &pa, &p, k, 1, (beta, alpha), &what);
                    }
                }
            }
        }
    }
}

/// The H series' paths (`HMR_GEMM_H*` in csrc/homura_rocm.h): the layout they take and the
/// multiples of (M, K, N) they need (`None`: any shape).
const H_PATHS: [(i32, &str, &str, Option<[usize; 3]>); 28] = [
    (11, "h04a", "NN", Some([128, 32, 128])),
    (12, "h06ntn_4a", "NT", Some([128, 32, 128])),
    (13, "h06tn_4a", "TN", Some([128, 32, 128])),
    (14, "h06c_4a", "NN", None),
    (15, "h06fk_nt4a", "NT", None),
    (16, "h06fk_tn4a", "TN", None),
    (17, "h02g_g4l", "NN", Some([128, 32, 128])),
    (18, "h02n256", "NN", Some([128, 32, 256])),
    (19, "h06tn_n256", "TN", Some([128, 32, 256])),
    (20, "h06c_n256", "NN", None),
    (21, "h06fk_tn256", "TN", None),
    (22, "h06ntk_n256", "NT", Some([128, 64, 256])),
    (23, "h06fk_nt256", "NT", None),
    (24, "h06nng_4x", "NN", Some([128, 32, 128])),
    (25, "h06ntgp_4x", "NT", Some([128, 32, 128])),
    (26, "h06tng_4x", "TN", Some([128, 32, 128])),
    // Any M (TN classifies M = 1 as NN).
    (27, "h06tngb_4x", "TN", Some([5, 32, 128])),
    (28, "h06ntw32", "NT", Some([3, 256, 32])),
    (29, "h06w1_narrow", "NN", None),
    (30, "h06tz_4a", "TN", None),
    (31, "h06fz_n256", "NT", None),
    (43, "hs_nn", "NN", None),
    (44, "hs_nt", "NT", None),
    (45, "hs_tn", "TN", None),
    (46, "hs_nn_swap", "NN", None),
    (47, "hs_nt_swap", "NT", None),
    (48, "hs_tn_swap", "TN", None),
    // Any M (more shapes in h_shapes).
    (55, "hnt64", "NT", Some([64, 64, 128])),
];

/// (M, K, N) for a tile multiple path: one tile with one K step, and several tiles and K steps.
fn h_tiles([m, k, n]: [usize; 3]) -> Vec<[usize; 3]> {
    vec![[m, k, n], [2 * m, 3 * k, 3 * n], [3 * m, 2 * k, n]]
}

/// The shapes an H path is tested on: its tile multiples or H_EDGES; hnt64 (any M) also on
/// partial row tiles, and on 10 K steps over 4 column tiles, whose K loops start at steps 0, 7,
/// 4 and 1 and wrap.
fn h_shapes(name: &str, tiles: Option<[usize; 3]>) -> Vec<[usize; 3]> {
    let mut shapes = tiles.map_or(H_EDGES.to_vec(), h_tiles);
    if name == "hnt64" {
        shapes.extend([[5, 64, 128], [70, 640, 512], [130, 128, 384]]);
    }
    shapes
}

/// (M, K, N) for the any-shape paths: single elements, partial tiles and K steps, one K step
/// past a multiple, k odd (the last element of a factor read on its own), a whole tile.
const H_EDGES: [[usize; 3]; 8] = [
    [1, 1, 1],
    [3, 5, 7],
    [17, 31, 9],
    [127, 33, 129],
    [130, 40, 257],
    [257, 65, 131],
    [128, 32, 128],
    [5, 2081, 3],
];

/// The configurations of the HS paths (csrc/gemm_hs.hip, `Compiled`): rows and columns of the
/// tile in 16s, waves, K16 steps per wave and step.
const HS_CONFIGS: [[i32; 4]; 21] = [
    [1, 2, 2, 4],
    [1, 2, 4, 2],
    [1, 2, 4, 4],
    [1, 2, 4, 8],
    [1, 2, 8, 2],
    [1, 2, 8, 4],
    [1, 2, 8, 8],
    [2, 2, 2, 4],
    [2, 2, 4, 1],
    [2, 2, 4, 2],
    [2, 2, 4, 4],
    [2, 2, 8, 2],
    [2, 2, 8, 4],
    [4, 2, 2, 2],
    [4, 2, 4, 1],
    [4, 2, 4, 2],
    [4, 2, 8, 1],
    [4, 2, 8, 2],
    [2, 4, 4, 1],
    [2, 4, 4, 2],
    [2, 4, 8, 1],
];

/// Whether an HS path lacks a configuration: CT = 4 is compiled only for `hs_nn`, KS = 8 only for
/// `hs_nt` and `hs_nt_swap`, and MR = 2 with KS = 4 is omitted where both factors are read
/// transposed (`hs_tn` and `hs_tn_swap`).
fn hs_lacks(name: &str, [mr, ct, _, ks]: [i32; 4]) -> bool {
    if ct == 4 {
        return name != "hs_nn";
    }
    if ks == 8 {
        return !matches!(name, "hs_nt" | "hs_nt_swap");
    }
    matches!(name, "hs_tn" | "hs_tn_swap") && mr == 2 && ks == 4
}

/// Forces an HS configuration on this thread until dropped.
struct HsConfig;

fn hs_config([mr, ct, waves, ks]: [i32; 4]) -> HsConfig {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_force_gemm_hs_config(mr, ct, waves, ks) };
    HsConfig
}

impl Drop for HsConfig {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { hmr_test_force_gemm_hs_config(0, 0, 0, 0) };
    }
}

/// Every configuration of every HS path, forced, gives the CPU's bits on small integers (exact
/// in f32): shapes with partial tiles in both directions, K of one partial step, of several steps
/// with a partial last one (in which whole waves lie past K), and of whole steps, in F16 and BF16,
/// with a batch of 2. A configuration a path lacks (`hs_lacks`) is refused.
#[test]
fn every_hs_configuration_matches_the_cpu() {
    const SHAPES: [[usize; 3]; 4] = [[3, 5, 7], [70, 300, 45], [17, 1031, 100], [33, 2048, 66]];
    for (path, name, layout, _) in H_PATHS.into_iter().filter(|p| (43..=48).contains(&p.0)) {
        for (c, config) in HS_CONFIGS.into_iter().enumerate() {
            let dtype = if c % 2 == 0 { DType::F16 } else { DType::BF16 };
            let small = |n: usize, seed: u64| {
                homura::manual_seed(seed);
                homura::randint(-8, 9, [n]).to(dtype)
            };
            for shape in SHAPES {
                let what = format!("{name} {config:?} {dtype} {shape:?}");
                let [(xc, xg), (yc, yg)] = factors(shape, 2, layout, &small);
                let _c = hs_config(config);
                let _f = force(path);
                if hs_lacks(name, config) {
                    let e =
                        catch_unwind(AssertUnwindSafe(|| drop(xg.matmul(&yg)))).expect_err(&what);
                    assert_eq!(
                        e.downcast_ref::<String>().map(String::as_str),
                        Some(
                            format!(
                                "matrix product path {path} can't take this description: a forced configuration it lacks"
                            )
                            .as_str()
                        ),
                        "{what}"
                    );
                    continue;
                }
                assert_same(&xg.matmul(&yg), &xc.matmul(&yc), &what);
            }
        }
    }
}

/// The configurations of the FS paths (csrc/gemm_fs.hip, `Compiled` and, for NT and its swap,
/// `CompiledK`): rows of the tile, columns a lane, waves.
const FS_CONFIGS: [[i32; 3]; 6] = [
    [8, 2, 16],
    [8, 4, 8],
    [8, 4, 16],
    [16, 4, 8],
    [16, 4, 16],
    [32, 4, 8],
];
const FS_CONFIGS_K: [[i32; 3]; 12] = [
    [4, 4, 1],
    [4, 4, 2],
    [4, 4, 4],
    [4, 4, 8],
    [8, 4, 1],
    [8, 4, 2],
    [8, 4, 4],
    [8, 4, 8],
    [16, 4, 1],
    [16, 4, 2],
    [16, 4, 4],
    [16, 4, 8],
];

/// Forces an FS configuration on this thread until dropped.
struct FsConfig;

fn fs_config([rows, cols, waves]: [i32; 3]) -> FsConfig {
    // SAFETY: sets a thread-local value.
    unsafe { hmr_test_force_gemm_fs_config(rows, cols, waves) };
    FsConfig
}

impl Drop for FsConfig {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { hmr_test_force_gemm_fs_config(0, 0, 0) };
    }
}

/// Every configuration of every FS path, forced, gives the CPU's bits on small integers: shapes
/// with partial tiles in both directions, K of one partial chunk, of several chunks with a partial
/// last one (in which whole waves lie past K), and of whole chunks, with a batch of 2. The
/// configurations of the other kernel (NT and its swap read both factors along k) are refused.
#[test]
fn every_fs_configuration_matches_the_cpu() {
    const SHAPES: [[usize; 3]; 4] = [[3, 5, 7], [70, 300, 45], [17, 1031, 100], [33, 2048, 66]];
    let small = |n: usize, seed: u64| {
        homura::manual_seed(seed);
        homura::randint(-8, 9, [n]).to(DType::F32)
    };
    for (path, name, layout, _) in S_PATHS.into_iter().filter(|p| p.0 >= 49) {
        let along_k = layout == "NT";
        let own: &[[i32; 3]] = if along_k { &FS_CONFIGS_K } else { &FS_CONFIGS };
        let others = FS_CONFIGS_K
            .into_iter()
            .chain(FS_CONFIGS)
            .filter(|c| !own.contains(c));
        for config in own.iter().copied().chain(others) {
            let lacks = !own.contains(&config);
            for shape in SHAPES {
                let what = format!("{name} {config:?} {shape:?}");
                let [(xc, xg), (yc, yg)] = factors(shape, 2, layout, &small);
                let _c = fs_config(config);
                let _f = force(path);
                if lacks {
                    let e =
                        catch_unwind(AssertUnwindSafe(|| drop(xg.matmul(&yg)))).expect_err(&what);
                    assert_eq!(
                        e.downcast_ref::<String>().map(String::as_str),
                        Some(
                            format!(
                                "matrix product path {path} can't take this description: a forced configuration it lacks"
                            )
                            .as_str()
                        ),
                        "{what}"
                    );
                    continue;
                }
                assert_same(&xg.matmul(&yg), &xc.matmul(&yc), &what);
            }
        }
    }
}

/// The FS paths zero the elements past K they read with a row's last chunk (the start of the next
/// row in memory), so that infinities there don't make NaNs of the zeros they meet: rows and
/// columns of odd index start with an infinity, the others' products stay finite.
#[test]
fn fs_paths_ignore_infinities_past_k() {
    for (path, name, layout, _) in S_PATHS.into_iter().filter(|p| p.0 >= 49) {
        for [m, k, n] in [[6, 5, 7], [9, 37, 70], [17, 1031, 100]] {
            let ints = |len: usize, seed: u64| {
                homura::manual_seed(seed);
                homura::randint(-8, 9, [len]).to(DType::F32).to_vec::<f32>()
            };
            let (mut a, mut b) = (ints(m * k, 63), ints(k * n, 64));
            for i in (1..m).step_by(2) {
                a[i * k] = f32::INFINITY;
            }
            for j in (1..n).step_by(2) {
                b[j] = f32::NEG_INFINITY;
            }
            let x = Tensor::from_slice(&a, [m, k]);
            let y = Tensor::from_slice(&b, [k, n]);
            let on_gpu = |t: &Tensor, transposed: bool| {
                if transposed {
                    t.transpose(0, 1).contiguous().to(GPU).transpose(0, 1)
                } else {
                    t.to(GPU)
                }
            };
            let (xg, yg) = (on_gpu(&x, layout == "TN"), on_gpu(&y, layout == "NT"));
            let got = {
                let _f = force(path);
                xg.matmul(&yg)
            };
            let want = x.matmul(&y);
            let finite = want
                .to_vec::<f32>()
                .iter()
                .filter(|v| v.is_finite())
                .count();
            assert!(finite > 0, "{name} {:?}", [m, k, n]);
            assert_bitwise(&got, &want, &format!("{name} {:?}", [m, k, n]));
        }
        // Leading-dimension padding with NaN/Inf must not leak into results.
        let (ta, tb) = (layout == "TN", layout == "NT");
        for [m, k, n] in [[9, 37, 70], [33, 65, 131]] {
            for inf in [false, true] {
                let (xc, xg) = padded(m, k, ta, DType::F32, 85, inf);
                let (yc, yg) = padded(k, n, tb, DType::F32, 86, inf);
                let got = {
                    let _f = force(path);
                    xg.matmul(&yg)
                };
                assert_same(
                    &got,
                    &xc.matmul(&yc),
                    &format!("{name} padded [{m},{k},{n}] inf {inf}"),
                );
            }
        }
        // Broadcast factors (lda == 0 and ldb == 0).
        let (m, k, n) = (17usize, 37usize, 33usize);
        let small = |len: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [len]).to(DType::F32)
        };
        let a_row = small(if ta { m } else { k }, 87);
        let b_row = small(if tb { k } else { n }, 88);
        let make_bcast = |vec: &Tensor, rows: usize, cols: usize, transposed: bool| {
            let expanded = vec.reshape([1, cols]).expand([rows, cols]);
            if transposed {
                expanded.transpose(0, 1)
            } else {
                expanded
            }
        };
        let ac = make_bcast(&a_row, if ta { k } else { m }, if ta { m } else { k }, ta);
        let bc = make_bcast(&b_row, if tb { n } else { k }, if tb { k } else { n }, tb);
        let ag = make_bcast(
            &a_row.to(GPU),
            if ta { k } else { m },
            if ta { m } else { k },
            ta,
        );
        let bg = make_bcast(
            &b_row.to(GPU),
            if tb { n } else { k },
            if tb { k } else { n },
            tb,
        );
        let got = {
            let _f = force(path);
            ag.matmul(&bg)
        };
        assert_same(&got, &ac.matmul(&bc), &format!("{name} broadcast ld=0"));
    }
}

/// The HS and FS paths, whose waves add their partial products in LDS in a fixed tree, and
/// hnt64, whose column tiles start their K loops at different steps, give the same bits in
/// another process on rounded products (uniform factors; K of several chunks a wave or steps, a
/// partial last tile, two batches).
#[test]
fn hs_and_fs_paths_have_the_same_bits_in_another_process() {
    let run = || -> Vec<String> {
        let mut lines = Vec::new();
        let mut one = |path: i32, name: &str, layout: &str, dtype: DType| {
            // From a generator of the test's own: the global one is shared with the tests that
            // run in parallel, which may seed or draw from it between a seed and its draws.
            let uniform = |n: usize, seed: u64| {
                let mut w = rocm::Words::new(seed);
                let v: Vec<f32> = (0..n)
                    .map(|_| ((w.next() >> 11) as f64 * rocm::pow2(-51) - 2.0) as f32)
                    .collect();
                Tensor::from_slice(&v, [n]).to(dtype)
            };
            let shapes = if name == "hnt64" {
                [[33, 2048, 256], [70, 1024, 384]]
            } else {
                [[33, 2048, 66], [5, 1031, 300]]
            };
            for shape in shapes {
                let [(_, xg), (_, yg)] = factors(shape, 2, layout, &uniform);
                let _f = force(path);
                let bits = xg.matmul(&yg).to((DType::F32, Device::Cpu)).to_vec::<f32>();
                let hash = bits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                    (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
                });
                lines.push(format!("{name} {dtype} {shape:?} {hash:016x}"));
            }
        };
        for (path, name, layout, _) in H_PATHS.into_iter().filter(|p| p.0 >= 43) {
            one(path, name, layout, DType::F16);
            one(path, name, layout, DType::BF16);
        }
        for (path, name, layout, _) in S_PATHS.into_iter().filter(|p| p.0 >= 49) {
            one(path, name, layout, DType::F32);
        }
        lines
    };
    if std::env::var_os("HOMURA_SPLIT_BITS_CHILD").is_some() {
        for line in run() {
            println!("BITS {line}");
        }
        return;
    }
    let mine = run();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "hs_and_fs_paths_have_the_same_bits_in_another_process",
            "--nocapture",
        ])
        .env("HOMURA_SPLIT_BITS_CHILD", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let theirs: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix("BITS ").map(str::to_owned))
        .collect();
    // Two shapes of each HS path and hnt64 in two dtypes and of each FS path.
    let h = H_PATHS.iter().filter(|p| p.0 >= 43).count();
    let fs = S_PATHS.iter().filter(|p| p.0 >= 49).count();
    assert_eq!((h, fs), (7, 6));
    assert_eq!(mine.len(), 2 * (2 * h + fs));
    assert_eq!(theirs, mine);
}

/// Every H path, forced, on shapes it takes, in F16 and BF16: exact products have the CPU's bits,
/// rounded ones are within the GEMM class, and the scaled entries within theirs.
#[test]
fn every_half_path_matches_the_cpu() {
    for dtype in [DType::F16, DType::BF16] {
        let v = moderate(dtype);
        let small = |n: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [n]).to(dtype)
        };
        for (path, name, layout, tiles) in H_PATHS {
            let mut shapes = h_shapes(name, tiles);
            if name == "h06w1_narrow" {
                // M <= 16: one row, a K step, several slices with a tail, columns past a block.
                shapes = vec![
                    [1, 1, 1],
                    [3, 64, 7],
                    [16, 1001, 300],
                    [5, 4096, 257],
                    [9, 130, 513],
                ];
            }
            for shape in shapes {
                let [m, k, n] = shape;
                // A 1 x 1 x 1 product has every layout; the library calls it NN.
                if shape == [1, 1, 1] && layout != "NN" {
                    continue;
                }
                for batch in [1, 3] {
                    let what = format!("{name} {dtype} {shape:?} batch {batch}");
                    let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &small);
                    let got = {
                        let _f = force(path);
                        xg.matmul(&yg)
                    };
                    assert_same(&got, &xc.matmul(&yc), &format!("{what} exact"));
                    let [(xc, xg), (yc, yg)] = factors(shape, batch, layout, &v);
                    let abs3 = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                    let p3 = xc.matmul(&yc).to(DType::F64);
                    let got = {
                        let _f = force(path);
                        xg.matmul(&yg)
                    };
                    check_gemm(&got, &xc.matmul(&yc), &abs3, k, &what);
                    for (entry, f) in [ENTRIES[1], ENTRIES[3], ENTRIES[4]] {
                        if entry == "addbmm" && batch > 1 {
                            continue;
                        }
                        let shape_c = input_shape(entry, batch, m, n);
                        let cc = v(shape_c.iter().product(), 14).reshape(shape_c.clone());
                        let cg = cc.to(GPU);
                        let (pa, p) = match entry {
                            "addmm" => (abs3.select(0, 0), p3.select(0, 0)),
                            "baddbmm" => (abs3.clone(), p3.clone()),
                            _ => (abs3.sum_dim(0, false), p3.sum_dim(0, false)),
                        };
                        for (beta, alpha) in [(1.0, 1.0), (-0.5, 3.0), (0.0, 2.0)] {
                            let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                            let gpu = {
                                let _f = force(path);
                                f(&cg, &xg, &yg, b, a)
                            };
                            let cpu = f(&cc, &xc, &yc, b, a);
                            let what = format!("{what} {entry} beta {beta} alpha {alpha}");
                            check_scaled(&gpu, &cpu, &pa, &p, k, 1, (beta, alpha), &what);
                        }
                    }
                }
            }
        }
    }
}

/// Scaled products whose input has rows of unit column stride (a 1-D bias, a full matrix) are
/// written back by vector operations on the S9v2 paths and the H series: with exact products,
/// every input value (non-finite ones, -0.0, subnormals) and coefficient gives the CPU's bits
/// (a NaN only has to be a NaN). Also the split-K reductions, rows that aren't a multiple of 4
/// or 8 wide, and an input strided along the columns (written back one element at a time).
#[test]
fn vector_writebacks_of_scaled_products_have_the_cpus_bits() {
    // (M, K, N): partial tiles; N % 4 == 0 with several split-K slices; N % 4 != 0 with several,
    // the last also with M * N % 4 == 0 (4-wide sums without a scale would cross rows).
    const SHAPES_W: [[usize; 3]; 6] = [
        [3, 5, 7],
        [17, 64, 132],
        [128, 64, 256],
        [130, 300, 260],
        [129, 200, 259],
        [132, 200, 259],
    ];
    const COEFFICIENTS: [(f64, f64); 5] =
        [(1.0, 1.0), (1.0, 0.5), (0.5, 1.0), (-3.0, 2.0), (0.0, 2.0)];
    let s9 = S9_PATHS.map(|(path, _, layout)| (DType::F32, path, layout));
    let half: Vec<(DType, i32, &str)> = H_PATHS
        .iter()
        .filter(|(path, ..)| [14, 15, 16, 20, 21, 23, 43, 44, 45, 46, 47, 48].contains(path))
        .flat_map(|&(path, _, layout, _)| {
            [DType::F16, DType::BF16].map(|dtype| (dtype, path, layout))
        })
        .collect();
    for (dtype, path, layout) in s9.into_iter().chain(half) {
        let small = |n: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [n]).to(dtype)
        };
        for [m, k, n] in SHAPES_W {
            let [(xc, xg), (yc, yg)] = factors([m, k, n], 1, layout, &small);
            let (xc, xg) = (xc.select(0, 0), xg.select(0, 0));
            let (yc, yg) = (yc.select(0, 0), yg.select(0, 0));
            // A 1-D bias, a full matrix, and one stored transposed.
            let inputs = [
                values(dtype, n, 21),
                values(dtype, m * n, 22).reshape([m, n]),
                values(dtype, m * n, 23).reshape([n, m]).transpose(0, 1),
            ];
            for (i, input) in inputs.iter().enumerate() {
                let input_gpu = if i == 2 {
                    input.transpose(0, 1).to(GPU).transpose(0, 1)
                } else {
                    input.to(GPU)
                };
                for (beta, alpha) in COEFFICIENTS {
                    let what = format!("path {path} {dtype} {m}x{k}x{n} input {i} {beta} {alpha}");
                    let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                    let got = {
                        let _f = force(path);
                        input_gpu.addmm(&xg, &yg, b, a)
                    };
                    assert_bitwise(&got, &input.addmm(&xc, &yc, b, a), &what);
                }
            }
        }
        // Multi-batch (`baddbmm`, `ob > 0`): exercises batch offsets in `write_scaled_s9`,
        // `reduce_slices_v4_scaled` (split-K) and `Out::scaled8`.
        for [m, k, n] in [[17, 64, 132], [128, 300, 260]] {
            let batch = 2;
            let [(xc, xg), (yc, yg)] = factors([m, k, n], batch, layout, &small);
            let binputs = [
                values(dtype, batch * m * n, 24).reshape([batch, m, n]),
                values(dtype, n, 25)
                    .reshape([1, 1, n])
                    .expand([batch, m, n]),
            ];
            for (i, input) in binputs.iter().enumerate() {
                let input_gpu = if i == 1 {
                    values(dtype, n, 25)
                        .to(GPU)
                        .reshape([1, 1, n])
                        .expand([batch, m, n])
                } else {
                    input.to(GPU)
                };
                for (beta, alpha) in [(1.0, 1.0), (-3.0, 2.0), (0.0, 2.0)] {
                    let what = format!(
                        "path {path} {dtype} b={batch} {m}x{k}x{n} binput {i} {beta} {alpha}"
                    );
                    let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                    let got = {
                        let _f = force(path);
                        input_gpu.baddbmm(&xg, &yg, b, a)
                    };
                    assert_bitwise(&got, &input.baddbmm(&xc, &yc, b, a), &what);
                }
            }
        }
    }
    // `hnt64` (path 55, N a multiple of 128 and K of 64) also uses `Out::scaled8`: check full and
    // partial row tiles with 1-D bias, full matrix, transposed C, and multi-batch `baddbmm`.
    for dtype in [DType::F16, DType::BF16] {
        let small = |n: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [n]).to(dtype)
        };
        for [m, k, n] in [[64usize, 64, 128], [70, 128, 256]] {
            let [(xc, xg), (yc, yg)] = factors([m, k, n], 1, "NT", &small);
            let (xc, xg) = (xc.select(0, 0), xg.select(0, 0));
            let (yc, yg) = (yc.select(0, 0), yg.select(0, 0));
            let inputs = [
                values(dtype, n, 26),
                values(dtype, m * n, 27).reshape([m, n]),
                values(dtype, m * n, 28).reshape([n, m]).transpose(0, 1),
            ];
            for (i, input) in inputs.iter().enumerate() {
                let input_gpu = if i == 2 {
                    input.transpose(0, 1).to(GPU).transpose(0, 1)
                } else {
                    input.to(GPU)
                };
                for (beta, alpha) in COEFFICIENTS {
                    let what = format!("hnt64 {dtype} {m}x{k}x{n} input {i} {beta} {alpha}");
                    let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                    let got = {
                        let _f = force(55);
                        input_gpu.addmm(&xg, &yg, b, a)
                    };
                    assert_bitwise(&got, &input.addmm(&xc, &yc, b, a), &what);
                }
            }
            let batch = 2;
            let [(xc, xg), (yc, yg)] = factors([m, k, n], batch, "NT", &small);
            let binput = values(dtype, n, 29)
                .reshape([1, 1, n])
                .expand([batch, m, n]);
            let binput_gpu = values(dtype, n, 29)
                .to(GPU)
                .reshape([1, 1, n])
                .expand([batch, m, n]);
            for (beta, alpha) in [(1.0, 1.0), (-3.0, 2.0), (0.0, 2.0)] {
                let what = format!("hnt64 {dtype} b={batch} {m}x{k}x{n} {beta} {alpha}");
                let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                let got = {
                    let _f = force(55);
                    binput_gpu.baddbmm(&xg, &yg, b, a)
                };
                assert_bitwise(&got, &binput.baddbmm(&xc, &yc, b, a), &what);
            }
        }
    }
}

/// The TT paths (`HMR_GEMM_TT_*`: one factor transposed into the workspace, then NT or TN),
/// forced, with the batches of either factor broadcast or not: exact products have the CPU's
/// bits, rounded ones are within the GEMM class, and the scaled entries within theirs.
#[test]
fn transposed_factor_paths_match_the_cpu() {
    const SHAPES_TT: [[usize; 3]; 7] = [
        [3, 5, 7],
        [17, 31, 9],
        [16, 256, 32],
        [128, 32, 128],
        [130, 40, 257],
        [257, 65, 131],
        [300, 4100, 20],
    ];
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let v = moderate(dtype);
        let small = |n: usize, seed: u64| {
            homura::manual_seed(seed);
            homura::randint(-8, 9, [n]).to(dtype)
        };
        for (path, name) in [(41, "tt_a_nt"), (42, "tt_b_tn")] {
            for shape in SHAPES_TT {
                let [m, k, n] = shape;
                for batch in [1, 3] {
                    // Neither factor broadcast, then a, then b.
                    for broadcast in 0..if batch == 1 { 1 } else { 3 } {
                        let what = format!("{name} {dtype} {shape:?} batch {batch} {broadcast}");
                        let one = |[c, g]: [(Tensor, Tensor); 2], which: usize| {
                            if broadcast == which {
                                [(c.0.narrow(0, 0, 1), c.1.narrow(0, 0, 1)), g]
                            } else {
                                [c, g]
                            }
                        };
                        let views = |values: &dyn Fn(usize, u64) -> Tensor| {
                            let [a, b] = factors(shape, batch, "TT", values);
                            let [a, b] = one([a, b], 1);
                            let [b, a] = one([b, a], 2);
                            [a, b]
                        };
                        let [(xc, xg), (yc, yg)] = views(&small);
                        let got = {
                            let _f = force(path);
                            xg.matmul(&yg)
                        };
                        assert_same(&got, &xc.matmul(&yc), &format!("{what} exact"));
                        let [(xc, xg), (yc, yg)] = views(&v);
                        let abs3 = xc.abs().to(DType::F64).matmul(&yc.abs().to(DType::F64));
                        let p3 = xc.matmul(&yc).to(DType::F64);
                        let got = {
                            let _f = force(path);
                            xg.matmul(&yg)
                        };
                        check_gemm(&got, &xc.matmul(&yc), &abs3, k, &what);
                        if broadcast != 0 {
                            continue;
                        }
                        for (entry, f) in [ENTRIES[1], ENTRIES[3], ENTRIES[4]] {
                            if entry == "addbmm" && batch > 1 {
                                continue;
                            }
                            let shape_c = input_shape(entry, batch, m, n);
                            let cc = v(shape_c.iter().product(), 14).reshape(shape_c.clone());
                            let cg = cc.to(GPU);
                            let (pa, p) = match entry {
                                "addmm" => (abs3.select(0, 0), p3.select(0, 0)),
                                "baddbmm" => (abs3.clone(), p3.clone()),
                                _ => (abs3.sum_dim(0, false), p3.sum_dim(0, false)),
                            };
                            for (beta, alpha) in [(1.0, 1.0), (-0.5, 3.0)] {
                                let (b, a) = (Scalar::Float(beta), Scalar::Float(alpha));
                                let gpu = {
                                    let _f = force(path);
                                    f(&cg, &xg, &yg, b, a)
                                };
                                let cpu = f(&cc, &xc, &yc, b, a);
                                let what = format!("{what} {entry} beta {beta} alpha {alpha}");
                                check_scaled(&gpu, &cpu, &pa, &p, k, 1, (beta, alpha), &what);
                            }
                        }
                    }
                }
            }
        }
    }
    // End-to-end check of TT fallback to the other factor: B has zero column stride so `tt_a_nt`
    // is refused in F16 while `tt_b_tn` transposes B into the workspace and succeeds.
    homura::manual_seed(77);
    let ac = homura::randint(-4, 5, [256, 128])
        .to(DType::F16)
        .transpose(0, 1);
    let bc_col = homura::randint(-4, 5, [1, 256]).to(DType::F16);
    let bc = bc_col.expand([256, 256]).transpose(0, 1);
    let ag = ac.transpose(0, 1).to(GPU).transpose(0, 1);
    let bg = bc_col.to(GPU).expand([256, 256]).transpose(0, 1);
    assert_same(
        &ag.matmul(&bg),
        &ac.matmul(&bc),
        "tt fallback to other factor",
    );
}

/// A forced path that doesn't take the description is an error, not a wrong result.
#[test]
fn forced_paths_refuse_what_they_dont_take() {
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("panics");
        e.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    let x = homura::ones_with([17, 4], GPU);
    let y = homura::ones_with([4, 5], GPU);
    let m = message(&|| {
        let _f = force(3);
        drop(x.matmul(&y))
    });
    assert_eq!(
        m,
        "matrix product path 3 can't take this description: M > 16"
    );
    let m = message(&|| {
        let _f = force(5);
        drop(x.matmul(&y))
    });
    assert_eq!(
        m,
        "matrix product path 5 can't take this description: another layout"
    );
    let xd = x.to(DType::F64);
    let m = message(&|| {
        let _f = force(1);
        drop(xd.matmul(&y.to(DType::F64)))
    });
    assert_eq!(
        m,
        "matrix product path 1 can't take this description: an F32 path"
    );
    // The TT paths (`41`, `42`) refuse non-TT layouts, unsupported dtypes, and `sum_batches`.
    for path in [41, 42] {
        let m = message(&|| {
            let _f = force(path);
            drop(x.matmul(&y))
        });
        assert_eq!(
            m,
            format!("matrix product path {path} can't take this description: another layout")
        );
        let td_x = homura::ones_with([4, 17], GPU)
            .to(DType::F64)
            .transpose(0, 1);
        let td_y = homura::ones_with([5, 4], GPU)
            .to(DType::F64)
            .transpose(0, 1);
        let m = message(&|| {
            let _f = force(path);
            drop(td_x.matmul(&td_y))
        });
        assert_eq!(
            m,
            format!(
                "matrix product path {path} can't take this description: an F16, BF16 or F32 path"
            )
        );
        let bx = homura::ones_with([2, 4, 17], GPU).transpose(1, 2);
        let by = homura::ones_with([2, 5, 4], GPU).transpose(1, 2);
        let bc = homura::ones_with([17, 5], GPU);
        let m = message(&|| {
            let _f = force(path);
            drop(bc.addbmm(&bx, &by, 1.0, 1.0))
        });
        assert_eq!(
            m,
            format!("matrix product path {path} can't take this description: a sum of batches")
        );
    }
    // HS (43..=48) and hnt64 (55): refuse F32, wrong layouts, and (for hnt64) non-multiple N / K.
    for path in [43, 44, 45, 46, 47, 48, 55] {
        let m = message(&|| {
            let _f = force(path);
            drop(x.matmul(&y))
        });
        assert_eq!(
            m,
            format!("matrix product path {path} can't take this description: an F16 or BF16 path")
        );
    }
    let hx = homura::ones_with([64, 64], GPU).to(DType::F16);
    let hy_nt = homura::ones_with([128, 64], GPU)
        .to(DType::F16)
        .transpose(0, 1);
    let hy_nn = homura::ones_with([64, 128], GPU).to(DType::F16);
    // Wrong layout for HS NN (43) on NT, and HS NT (44) / hnt64 (55) on NN.
    assert_eq!(
        message(&|| {
            let _f = force(43);
            drop(hx.matmul(&hy_nt))
        }),
        "matrix product path 43 can't take this description: another layout"
    );
    for path in [44, 55] {
        assert_eq!(
            message(&|| {
                let _f = force(path);
                drop(hx.matmul(&hy_nn))
            }),
            format!("matrix product path {path} can't take this description: another layout")
        );
    }
    // hnt64 refuses N not a multiple of 128 and K not a multiple of 64.
    let hy_bad_n = homura::ones_with([64, 64], GPU)
        .to(DType::F16)
        .transpose(0, 1);
    assert_eq!(
        message(&|| {
            let _f = force(55);
            drop(hx.matmul(&hy_bad_n))
        }),
        "matrix product path 55 can't take this description: sizes that aren't multiples of 1, 128, 64"
    );
    let hx_bad_k = homura::ones_with([64, 32], GPU).to(DType::F16);
    let hy_bad_k = homura::ones_with([128, 32], GPU)
        .to(DType::F16)
        .transpose(0, 1);
    assert_eq!(
        message(&|| {
            let _f = force(55);
            drop(hx_bad_k.matmul(&hy_bad_k))
        }),
        "matrix product path 55 can't take this description: sizes that aren't multiples of 1, 128, 64"
    );
    // FS (49..=54): refuse F16 and wrong layouts.
    for path in 49..=54 {
        let m = message(&|| {
            let _f = force(path);
            drop(hx.matmul(&hy_nn))
        });
        assert_eq!(
            m,
            format!("matrix product path {path} can't take this description: an F32 path")
        );
    }
    assert_eq!(
        message(&|| {
            let _f = force(50);
            drop(x.matmul(&y))
        }),
        "matrix product path 50 can't take this description: another layout"
    );
}

/// The writeback rounds `beta * c` before adding `alpha * p` (`-ffp-contract=off`, no fused
/// multiply-add): with c = beta = 1 + 2^-23 and alpha * p = -(1 + 2^-22), the CPU rounds
/// beta * c to 1 + 2^-22 and gets 0, a fused `fma(c, beta, -(1 + 2^-22))` gets 2^-46 (F64: the
/// same with 2^-52 and 2^-51, 2^-104). On every path that takes the 1 x 1 product, plus 1 x 4
/// (including K = 64 split-K) so the S9v2 vectorized scaled writebacks are hit too.
#[test]
fn the_writeback_rounds_each_step() {
    let e = 1.0 + f32::EPSILON;
    let alpha = -(1.0 + 2.0 * f32::EPSILON as f64);
    let c = Tensor::from_slice(&[e], [1, 1]);
    let one = Tensor::from_slice(&[1.0f32], [1, 1]);
    let cpu = c.addmm(&one, &one, e as f64, alpha);
    assert_eq!(cpu.to_vec::<f32>(), [0.0]);
    let (cg, og) = (c.to(GPU), one.to(GPU));
    assert_same(
        &cg.addmm(&og, &og, e as f64, alpha),
        &cpu,
        "rule-chosen path",
    );
    for path in [0, 1, 2, 3, 4, 32, 33, 34] {
        let _f = force(path);
        assert_same(
            &cg.addmm(&og, &og, e as f64, alpha),
            &cpu,
            &format!("path {path}"),
        );
    }
    // N = 4 satisfies s9_can_buf (`N >= 4`) and `reduce_slices_v4_scaled` (`N % 4 == 0`).
    for k in [1usize, 64] {
        let mut av = vec![0.0f32; k];
        av[0] = 1.0;
        let mut bv = vec![0.0f32; k * 4];
        bv[0..4].fill(1.0);
        let c4 = Tensor::from_slice(&[e; 4], [1, 4]);
        let a4 = Tensor::from_slice(&av, [1, k]);
        let b4 = Tensor::from_slice(&bv, [k, 4]);
        let cpu4 = c4.addmm(&a4, &b4, e as f64, alpha);
        assert_eq!(cpu4.to_vec::<f32>(), [0.0; 4]);
        let (c4g, a4g, b4g) = (c4.to(GPU), a4.to(GPU), b4.to(GPU));
        for path in [32, 33, 34] {
            let _f = force(path);
            assert_same(
                &c4g.addmm(&a4g, &b4g, e as f64, alpha),
                &cpu4,
                &format!("path {path} k={k} vec"),
            );
        }
    }
    let e64 = 1.0 + f64::EPSILON;
    let alpha64 = -(1.0 + 2.0 * f64::EPSILON);
    let cd = Tensor::from_slice(&[e64], [1, 1]);
    let od = Tensor::from_slice(&[1.0f64], [1, 1]);
    let cpu = cd.addmm(&od, &od, e64, alpha64);
    assert_eq!(cpu.to_vec::<f64>(), [0.0]);
    let got = cd.to(GPU).addmm(&od.to(GPU), &od.to(GPU), e64, alpha64);
    assert_same(&got, &cpu, "f64");
}

/// Half precision: the writeback computes in f32 and rounds to the dtype once, a zero alpha
/// doesn't skip the product (`0 * Inf` is NaN), and a long k of ones accumulates exactly in f32
/// (an output left at zero would fail).
#[test]
fn half_products_round_once_in_f32() {
    for dtype in [DType::F16, DType::BF16] {
        // e is the dtype's epsilon: alpha * x = 1 + 2e + e^2 in f32, and the input's -(1 + 2e)
        // leaves e^2; rounding alpha * x to the dtype first would leave 0.
        let e = if dtype == DType::F16 {
            2f64.powi(-10)
        } else {
            2f64.powi(-7)
        };
        let t = |v: f64| Tensor::from_slice(&[v], [1, 1]).to(dtype);
        let (x, one, c) = (t(1.0 + e), t(1.0), t(-(1.0 + 2.0 * e)));
        let cpu = c.addmm(&one, &x, 1, 1.0 + e);
        assert_eq!(cpu.to(DType::F64).to_vec::<f64>(), [e * e], "{dtype}");
        let inf = t(f64::INFINITY);
        let nan = c.addmm(&inf, &one, 1, 0);
        assert!(nan.to(DType::F64).to_vec::<f64>()[0].is_nan(), "{dtype}");
        // The rules' path, and every H path that takes a 1 x 1 product (h06c_4a, h06c_n256,
        // h06w1_narrow), forced.
        for path in [-1, 14, 20, 29] {
            let _f = force(path);
            let gpu = c.to(GPU).addmm(&one.to(GPU), &x.to(GPU), 1, 1.0 + e);
            assert_same(&gpu, &cpu, &format!("{dtype} writeback, path {path}"));
            // A zero alpha computes the product: Inf gives NaN, as on the CPU.
            let gpu = c.to(GPU).addmm(&inf.to(GPU), &one.to(GPU), 1, 0);
            assert_same(&gpu, &nan, &format!("{dtype} alpha 0, path {path}"));
        }
        // addbmm adds the batches' f32 products in f64: [2^24, 1, -2^24] gives 1 (BF16 holds
        // 2^24; in f32 the sum would be 0).
        if dtype == DType::BF16 {
            let b1 = Tensor::from_slice(&[16777216.0f32, 1.0, -16777216.0], [3, 1, 1]).to(dtype);
            let b2 = homura::ones([3, 1, 1]).to(dtype);
            let z = homura::zeros([1, 1]).to(dtype);
            let cpu = z.addbmm(&b1, &b2, 1, 1);
            assert_eq!(cpu.to(DType::F64).to_vec::<f64>(), [1.0]);
            let gpu = z.to(GPU).addbmm(&b1.to(GPU), &b2.to(GPU), 1, 1);
            assert_same(&gpu, &cpu, "addbmm cancellation");
        }
        // beta * c is rounded to f32 before alpha * p is added (no fused multiply-add): with
        // c = 1 + 2^-7, beta = 1 + 2^-23 and alpha * p = -(1 + 2^-7 + 2^-23), the CPU gets 0, a
        // fused one 2^-30 (BF16 has f32's exponents; F16 would flush it to zero).
        if dtype == DType::BF16 {
            let (b, a) = (
                1.0 + 2f64.powi(-23),
                -(1.0 + 2f64.powi(-7) + 2f64.powi(-23)),
            );
            let c = t(1.0 + 2f64.powi(-7));
            let cpu = c.addmm(&one, &one, b, a);
            assert_eq!(cpu.to(DType::F64).to_vec::<f64>(), [0.0]);
            for path in [-1, 14, 20, 29] {
                let _f = force(path);
                let gpu = c.to(GPU).addmm(&one.to(GPU), &one.to(GPU), b, a);
                assert_same(&gpu, &cpu, &format!("beta * c rounded, path {path}"));
            }
        }
        // A sum past the dtype's range is infinite after the one rounding.
        let big = t(300.0);
        let cpu = big.matmul(&big);
        let expected = if dtype == DType::F16 {
            f64::INFINITY
        } else {
            90112.0
        };
        assert_eq!(cpu.to(DType::F64).to_vec::<f64>(), [expected], "{dtype}");
        assert_same(&big.to(GPU).matmul(&big.to(GPU)), &cpu, "overflow");
        // Ones over a long k: exactly k in f32, rounded to the dtype once (4097 to 4096).
        for k in [1024, 2080, 4097] {
            let a = homura::ones([5, k]).to((dtype, GPU));
            let b = homura::ones([k, 7]).to((dtype, GPU));
            let got = a.matmul(&b).to((DType::F64, Device::Cpu)).to_vec::<f64>();
            let rounded = t(k as f64).to(DType::F64).item::<f64>();
            assert_eq!(got, vec![rounded; 35], "{dtype} k {k}");
        }
    }
}

const ALL: [DType; 10] = [
    DType::Bool,
    DType::U8,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

/// Coefficients of `addr` in `dtype` that every dtype of the kind takes (floats: special values,
/// a tiny one that rounds to zero in half precision, one that doesn't round exactly).
fn addr_coefficients(dtype: DType) -> Vec<Scalar> {
    if dtype == DType::Bool {
        vec![Scalar::Bool(false), Scalar::Bool(true)]
    } else if dtype.is_floating_point() {
        [
            0.0,
            1.0,
            -1.0,
            0.5,
            -1.5,
            0.1,
            1e-30,
            f64::INFINITY,
            f64::NAN,
        ]
        .map(Scalar::Float)
        .to_vec()
    } else {
        let mut c = [0i64, 1, -1, 2, 3, 127].map(Scalar::Int).to_vec();
        if dtype == DType::U8 {
            // Negative coefficients down to -255 wrap for U8.
            c.push(Scalar::Int(-255));
        }
        c
    }
}

/// The layout of `v2` in [`addr_case`]: contiguous from an aligned start (the vector kernel
/// when the output's rows are aligned), from one element into its storage, or every other
/// element (the scalar kernel).
#[derive(Clone, Copy, Debug)]
enum V2 {
    Aligned,
    Offset,
    Strided,
}

/// `v1` `[n]`, `v2` `[m]` and the inputs that broadcast to `[n, m]`, on the CPU and the same
/// views on the GPU: random bit patterns (NaN payloads, subnormals) after the special values,
/// `v1` every other element from an offset, `v2` as `kind` says, the inputs full (from an
/// offset), stored transposed, every other column, a row, a column, one element and
/// zero-dimensional.
fn addr_case(dtype: DType, (n, m, kind): (usize, usize, V2), seed: u64) -> Vec<[Tensor; 6]> {
    let b1 = values(dtype, 2 * n + 1, seed);
    let b2 = values(dtype, 2 * m + 1, seed + 1);
    let bc = values(dtype, 2 * n * m + n + m + 1, seed + 2);
    let v1 = |t: &Tensor| t.narrow(0, 1, 2 * n).reshape([n, 2]).select(1, 0);
    let v2 = |t: &Tensor| match kind {
        V2::Aligned => t.narrow(0, 0, m),
        V2::Offset => t.narrow(0, 1, m),
        V2::Strided => t.narrow(0, 0, 2 * m).reshape([m, 2]).select(1, 0),
    };
    let inputs: [fn(&Tensor, usize, usize) -> Tensor; 7] = [
        |t, n, m| t.narrow(0, 1, n * m).reshape([n, m]),
        |t, n, m| t.narrow(0, 0, n * m).reshape([m, n]).transpose(0, 1),
        // Every other column: aligned rows (for even `m`) without a unit column stride.
        |t, n, m| t.narrow(0, 0, 2 * n * m).reshape([n, m, 2]).select(2, 0),
        |t, _, m| t.narrow(0, 0, m),
        |t, n, _| t.narrow(0, 0, n).reshape([n, 1]),
        |t, _, _| t.narrow(0, 0, 1),
        |t, _, _| t.narrow(0, 0, 1).reshape(()),
    ];
    let (g1, g2, gc) = (b1.to(GPU), b2.to(GPU), bc.to(GPU));
    inputs
        .iter()
        .map(|input| {
            [
                input(&bc, n, m),
                v1(&b1),
                v2(&b2),
                input(&gc, n, m),
                v1(&g1),
                v2(&g2),
            ]
        })
        .collect()
}

/// `addr` on the GPU has the CPU's bits in every dtype, layout and coefficient: all pairs of
/// coefficients on two small shapes (rows of four columns take the vector kernel when aligned),
/// a few on shapes that cross the block's columns and rows (one column, one row with a scalar
/// tail, 257 columns, more rows than a block holds, rows that are multiples of four columns,
/// with `v2` aligned, misaligned or strided) and empty ones.
#[test]
fn addr_has_the_cpus_bits() {
    use V2::*;
    let shapes = [
        (3, 5, Aligned),
        (3, 8, Aligned),
        (1, 1, Aligned),
        (1, 1031, Aligned),
        (1031, 1, Offset),
        (17, 257, Strided),
        (300, 3, Aligned),
        (5, 1028, Aligned),
        (5, 1028, Offset),
        (5, 1028, Strided),
        (300, 4, Aligned),
        (0, 4, Aligned),
        (4, 0, Aligned),
    ];
    let mut checked = 0;
    for dtype in ALL {
        let coefficients = addr_coefficients(dtype);
        let at = |i: usize| coefficients[i % coefficients.len()];
        let few = [
            (at(1), at(1)),
            (at(0), at(2)),
            (at(3), at(0)),
            (at(8), at(5)),
        ];
        for (k, &(n, m, kind)) in shapes.iter().enumerate() {
            for [c, v1, v2, gc, g1, g2] in addr_case(dtype, (n, m, kind), k as u64 + 3) {
                let pairs: Vec<(Scalar, Scalar)> = if k < 2 {
                    coefficients
                        .iter()
                        .flat_map(|&a| coefficients.iter().map(move |&b| (a, b)))
                        .collect()
                } else {
                    few.to_vec()
                };
                for (alpha, beta) in pairs {
                    let what = format!(
                        "{dtype} [{n}, {m}] {kind:?} {:?} alpha {alpha} beta {beta}",
                        c.shape()
                    );
                    let want = c.addr(&v1, &v2, beta, alpha);
                    assert_bitwise(&gc.addr(&g1, &g2, beta, alpha), &want, &what);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 2500, "{checked}");
}

/// `addr` promotes its inputs, and rejects the coefficients the CPU rejects with its messages.
#[test]
fn addr_promotes_and_checks_like_the_cpu() {
    let x = Tensor::from_slice(&[1i32, -2, 3], [3]);
    let y = Tensor::from_slice(&[0.5f32, 2.0], [2]);
    let c = Tensor::from_slice(&[1u8], [1]);
    let want = c.addr(&x, &y, 2, 3);
    assert_eq!(want.dtype(), DType::F32);
    assert_bitwise(
        &c.to(GPU).addr(&x.to(GPU), &y.to(GPU), 2, 3),
        &want,
        "promoted",
    );
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).expect_err("panics");
        e.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    let rejected: [(Scalar, Scalar); 3] = [
        (Scalar::Float(0.5), Scalar::Int(1)),
        (Scalar::Int(1), Scalar::Bool(true)),
        (Scalar::Int(1), Scalar::Int(300)),
    ];
    let (xi, ci) = (x.to(DType::I8), Tensor::from_slice(&[1i8], [1]));
    for (beta, alpha) in rejected {
        let cpu = message(&|| drop(ci.addr(&xi, &xi, beta, alpha)));
        let (xg, cg) = (xi.to(GPU), ci.to(GPU));
        assert_eq!(message(&|| drop(cg.addr(&xg, &xg, beta, alpha))), cpu);
    }
}

/// The grid's limits, for the scalar kernel (a strided `v2`, or one column) and the vector
/// kernel (four columns per thread): more rows than 65535 blocks hold, and more columns (or
/// groups of four) than 65536 blocks of 256 threads.
#[test]
fn addr_crosses_the_grid_limits() {
    let blocks = 65536 * 256;
    for (n, m, strided) in [
        (65535 * 256 + 5, 1, false),
        (65535 + 3, 256, true),
        (blocks / 4 + 5, 4, false),
        (1, blocks + 5, true),
        (1, 4 * blocks + 7, false),
    ] {
        let v1 = values(DType::U8, n, 31);
        let b2 = values(DType::I8, 2 * m, 32).to(DType::U8);
        let v2 = if strided {
            b2.reshape([m, 2]).select(1, 0)
        } else {
            b2.narrow(0, 0, m)
        };
        let c = values(DType::U8, m, 33);
        let want = c.addr(&v1, &v2, 2, 3);
        let g2 = if strided {
            b2.to(GPU).reshape([m, 2]).select(1, 0)
        } else {
            b2.to(GPU).narrow(0, 0, m)
        };
        let got = c.to(GPU).addr(&v1.to(GPU), &g2, 2, 3);
        assert_same(&got, &want, &format!("[{n}, {m}] strided {strided}"));
    }
}

/// The gradients of `addr` on the GPU (through the matrix products) within the GEMM class of the
/// CPU's.
#[test]
fn gradients_of_addr_are_within_the_gemm_class() {
    let v = moderate(DType::F32);
    let (c, x, y) = (v(70, 51), v(33, 52), v(70, 53));
    let g = v(33 * 70, 54).reshape([33, 70]);
    let f = |t: &[Tensor]| t[0].addr(&t[1], &t[2], 2.0, 0.5);
    let (yc, gc) = gradients(&f, &[c.clone(), x.clone(), y.clone()], &g, Device::Cpu);
    let (yg, gg) = gradients(&f, &[c.clone(), x.clone(), y.clone()], &g, GPU);
    assert_bitwise(&yg.to(GPU), &yc, "addr");
    let ga = g.abs().to(DType::F64);
    // dc = beta * sum over the rows of g; dx = alpha * g @ y; dy = alpha * g^T @ x.
    let dc_abs = ga.sum_dim(0, false).mul(2.0);
    let dx_abs = ga.matmul(&y.abs().to(DType::F64)).mul(0.5);
    let dy_abs = ga.transpose(0, 1).matmul(&x.abs().to(DType::F64)).mul(0.5);
    check_gemm(&gg[0].to(GPU), &gc[0], &dc_abs, 33, "addr dc");
    check_gemm(&gg[1].to(GPU), &gc[1], &dx_abs, 70, "addr dx");
    check_gemm(&gg[2].to(GPU), &gc[2], &dy_abs, 33, "addr dy");
}

/// S9v2 edge semantics (M4 step 5d):
/// - `k_guard` for exact-multiple K (16, 32) with non-multiple-of-4 M/N;
/// - split-K dynamic slice counts across K = 1, 15, 16, 17, 32, 48, 64, 65, 80 (no zero-length
///   slices even at K = 65 where per = 32 leaves 3 slices);
/// - broadcast factors (lda == 0 or ldb == 0) falling back safely from raw buffer loads to 64-bit
///   scalar staging;
/// - NaN/Inf in leading-dimension padding ignored across all 9 paths, and Inf/NaN values in valid
///   positions propagated as on the CPU;
/// - `reduce_slices_v4` matching `reduce_slices` bit-for-bit on `-0.0f` and falling back on scaled
///   writeback.
#[test]
fn s9v2_edge_semantics_match_the_cpu() {
    let small = |len: usize, seed: u64| {
        homura::manual_seed(seed);
        homura::randint(-8, 9, [len]).to(DType::F32)
    };

    // 1. K-tail, k_guard (K = 16/32 with odd M/N), and split-K slice counts (incl. K = 1, 2, 15, 17, 65).
    for (path, name, layout) in S9_PATHS {
        for shape in [
            [129, 1, 129],
            [129, 2, 129],
            [129, 15, 129],
            [129, 16, 129],
            [129, 17, 129],
            [131, 32, 130],
            [128, 48, 256],
            [129, 65, 257],
            [257, 80, 131],
        ] {
            // With K == 1, `layout_of` treats any stride along K as NN (`d.k <= 1`).
            if shape[1] == 1 && layout != "NN" {
                continue;
            }
            let [(xc, xg), (yc, yg)] = factors(shape, 1, layout, &small);
            let got = {
                let _f = force(path);
                xg.matmul(&yg)
            };
            assert_same(&got, &xc.matmul(&yc), &format!("{name} {shape:?}"));
        }
    }

    // 2. Broadcast factors (lda == 0 and/or ldb == 0): `s9_can_buf` must fall back to scalar loads
    //    instead of building a 0-byte buffer resource that silently returns zeros.
    for (path, name, layout) in S9_PATHS {
        let (m, k, n) = (129usize, 64usize, 131usize);
        let a_row = small(if layout == "TN" { m } else { k }, 71);
        let b_row = small(if layout == "NT" { k } else { n }, 72);
        let make_bcast = |vec: &Tensor, rows: usize, cols: usize, transposed: bool| {
            let expanded = vec.reshape([1, cols]).expand([rows, cols]);
            if transposed {
                expanded.transpose(0, 1)
            } else {
                expanded
            }
        };
        let (ta, tb) = (layout == "TN", layout == "NT");
        let ac = make_bcast(&a_row, if ta { k } else { m }, if ta { m } else { k }, ta);
        let bc = make_bcast(&b_row, if tb { n } else { k }, if tb { k } else { n }, tb);
        let ag = make_bcast(
            &a_row.to(GPU),
            if ta { k } else { m },
            if ta { m } else { k },
            ta,
        );
        let bg = make_bcast(
            &b_row.to(GPU),
            if tb { n } else { k },
            if tb { k } else { n },
            tb,
        );
        let got = {
            let _f = force(path);
            ag.matmul(&bg)
        };
        assert_same(&got, &ac.matmul(&bc), &format!("{name} broadcast ld=0"));
    }

    // 3. NaN/Inf in leading-dimension padding must not leak into results.
    for (path, name, layout) in S9_PATHS {
        let (ta, tb) = (layout == "TN", layout == "NT");
        for [m, k, n] in [[129, 16, 129], [131, 65, 257]] {
            for inf in [false, true] {
                let (xc, xg) = padded(m, k, ta, DType::F32, 81, inf);
                let (yc, yg) = padded(k, n, tb, DType::F32, 82, inf);
                let got = {
                    let _f = force(path);
                    xg.matmul(&yg)
                };
                assert_same(
                    &got,
                    &xc.matmul(&yc),
                    &format!("{name} padded [{m},{k},{n}] inf {inf}"),
                );
            }
        }
    }

    // 4. Inf and NaN in valid elements propagate identically to the CPU (including non-multiple
    //    sizes and split-K slices).
    for (path, name, layout) in S9_PATHS {
        let (m, k, n) = (129usize, 65usize, 131usize);
        let mut a = small(m * k, 83).to_vec::<f32>();
        let mut b = small(k * n, 84).to_vec::<f32>();
        // Last K step: column of 1s in A against +Inf / -Inf in B -> columns of ±Inf.
        for i in 0..m {
            a[i * k + (k - 1)] = 1.0;
        }
        b[(k - 1) * n] = f32::INFINITY;
        b[(k - 1) * n + (n - 1)] = f32::NEG_INFINITY;
        // Last row of A carries NaN; first K step has 0 * Inf -> NaN in column 1.
        a[(m - 1) * k] = f32::NAN;
        a[0] = 0.0;
        b[1] = f32::INFINITY;
        let ac_base = Tensor::from_slice(&a, [m, k]);
        let bc_base = Tensor::from_slice(&b, [k, n]);
        let ac = if layout == "TN" {
            ac_base.transpose(0, 1).contiguous().transpose(0, 1)
        } else {
            ac_base
        };
        let bc = if layout == "NT" {
            bc_base.transpose(0, 1).contiguous().transpose(0, 1)
        } else {
            bc_base
        };
        let ag = if layout == "TN" {
            ac.transpose(0, 1).to(GPU).transpose(0, 1)
        } else {
            ac.to(GPU)
        };
        let bg = if layout == "NT" {
            bc.transpose(0, 1).to(GPU).transpose(0, 1)
        } else {
            bc.to(GPU)
        };
        let got = {
            let _f = force(path);
            ag.matmul(&bg)
        };
        assert_same(&got, &ac.matmul(&bc), &format!("{name} inf/nan"));
    }

    // 5. Split-K `reduce_slices_v4`: `-0.0f` sign bit matches `reduce_slices`, and scaled
    //    writeback (`addmm`) falls back on both full-tile non-split-K (`s9_fast_out`) and split-K
    //    (`s9_can_reduce_v4`). Using `-1e-30f * 1e-30f` makes every FMA slice underflow to `-0.0f`,
    //    so only initializing the reduction sum to `+0.0f` produces `+0.0f` (0x0000_0000) matching
    //    `reduce_slices` (exercised with `out_strides[1] != N` via a wider padded target, or odd
    //    `M * N` = 129 * 255).
    let neg_sub_a = Tensor::from_slice(&vec![-1e-30f32; 128 * 64], [128, 64]);
    let pos_sub_b = Tensor::from_slice(&vec![1e-30f32; 64 * 256], [64, 256]);
    let neg_sub_odd_a = Tensor::from_slice(&vec![-1e-30f32; 129 * 64], [129, 64]);
    let pos_sub_odd_b = Tensor::from_slice(&vec![1e-30f32; 64 * 255], [64, 255]);
    for (path, name, layout) in [
        (34, "s09v2_pws4_bxs_nn", "NN"),
        (37, "s09v2_pws4_bxs_nt", "NT"),
        (40, "s09v2_pws4_b_tn", "TN"),
    ] {
        let make_gpu = |a: &Tensor, b: &Tensor, m: usize, k: usize, n: usize| {
            let ag = if layout == "TN" {
                a.reshape([k, m]).to(GPU).transpose(0, 1)
            } else {
                a.to(GPU)
            };
            let bg = if layout == "NT" {
                b.reshape([n, k]).to(GPU).transpose(0, 1)
            } else {
                b.to(GPU)
            };
            (ag, bg)
        };
        let (ag, bg) = make_gpu(&neg_sub_a, &pos_sub_b, 128, 64, 256);
        let (oag, obg) = make_gpu(&neg_sub_odd_a, &pos_sub_odd_b, 129, 64, 255);
        let (got_v4, got_scalar) = {
            let _f = force(path);
            (ag.matmul(&bg), oag.matmul(&obg))
        };
        assert_eq!(
            got_scalar.to(Device::Cpu).to_vec::<f32>()[0].to_bits(),
            0u32,
            "{name} scalar reduce_slices +0.0f sign"
        );
        assert!(
            got_v4
                .to(Device::Cpu)
                .to_vec::<f32>()
                .iter()
                .all(|x| x.to_bits() == 0u32),
            "{name} reduce_slices_v4 +0.0f sign must match reduce_slices"
        );
    }
    // Full-tile (256x64x256 covers 128x256, 128x128, and 256x128 tiles) scaled `addmm` across all
    // 9 S9v2 paths exercises `!d.scaled` in both `s9_fast_out` and `s9_can_reduce_v4`.
    let bias256 = small(256, 91).reshape([256]);
    let ones_a = homura::ones([256, 64]);
    let ones_b = homura::ones([64, 256]);
    for (path, name, layout) in S9_PATHS {
        let (oa, oag) = if layout == "TN" {
            let base = ones_a.reshape([64, 256]);
            (base.transpose(0, 1), base.to(GPU).transpose(0, 1))
        } else {
            (ones_a.clone(), ones_a.to(GPU))
        };
        let (ob, obg) = if layout == "NT" {
            let base = ones_b.reshape([256, 64]);
            (base.transpose(0, 1), base.to(GPU).transpose(0, 1))
        } else {
            (ones_b.clone(), ones_b.to(GPU))
        };
        let want_s = bias256.addmm(&oa, &ob, 2.0, 0.5);
        let got_s = {
            let _f = force(path);
            bias256.to(GPU).addmm(&oag, &obg, 2.0, 0.5)
        };
        assert_same(&got_s, &want_s, &format!("{name} full-tile scaled addmm"));
    }
}
