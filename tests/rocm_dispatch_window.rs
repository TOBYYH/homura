//! Dispatch-window avoidance (M4 step 5c): natural grids landing inside the ROCm 10.2 / gfx1201
//! slow window `(k * 65536 - 4096, k * 65536 + 6144]` (for `k = 1, 2`, below and above the
//! multiple) are padded by `hmr::pad_grid` inside `hmr::launch`, so extra blocks execute and must
//! leave every kernel's output identical to the CPU.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use homura::nn::functional::{self as F, MaxPool2dOptions};
use homura::{DType, Device, Tensor};
use rocm::{GPU, assert_bitwise, assert_same, check_within, values};

/// Copy, conversion, fill, and elementwise kernels with natural 1-D and 2-D grids in the k = 1
/// and k = 2 dispatch windows (below, at, and above multiples of 65536).
#[test]
fn copy_fill_and_elementwise_in_dispatch_window() {
    // k = 1: 241*256 = 61696 (below), 256*256 = 65536 (at), 280*256 = 71680 (upper edge).
    // k = 2: 497*256 = 127232 (below), 512*256 = 131072 (at), 536*256 = 137216 (upper edge).
    for blocks in [241usize, 256, 280, 497, 512, 536] {
        let n = blocks * 256;
        let a_cpu = values(DType::F32, n + 1, blocks as u64 + 1);
        let b_cpu = values(DType::F32, n + 1, blocks as u64 + 101);
        let a_gpu = a_cpu.to(GPU);
        let b_gpu = b_cpu.to(GPU);

        // Flat unaligned (offset 1 -> map_flat_kernel & copy_flat_kernel).
        let au_cpu = a_cpu.narrow(0, 1, n);
        let bu_cpu = b_cpu.narrow(0, 1, n);
        let au_gpu = a_gpu.narrow(0, 1, n);
        let bu_gpu = b_gpu.narrow(0, 1, n);
        assert_same(
            &au_gpu.deep_clone(),
            &au_cpu.deep_clone(),
            &format!("copy flat blocks={blocks}"),
        );
        assert_same(
            &au_gpu.to(DType::F16),
            &au_cpu.to(DType::F16),
            &format!("cast flat blocks={blocks}"),
        );
        assert_same(
            &(&au_gpu + &bu_gpu),
            &(&au_cpu + &bu_cpu),
            &format!("add flat blocks={blocks}"),
        );
        assert_same(
            &au_gpu.neg(),
            &au_cpu.neg(),
            &format!("neg flat blocks={blocks}"),
        );
        assert_same(
            &au_gpu.flip([0]),
            &au_cpu.flip([0]),
            &format!("flip flat blocks={blocks}"),
        );

        // Fill kernel in window.
        let f_cpu = homura::full_with([n], 3.25f32, DType::F32);
        let f_gpu = homura::full_with([n], 3.25f32, (DType::F32, GPU));
        assert_same(&f_gpu, &f_cpu, &format!("fill blocks={blocks}"));
    }

    // vec4 paths: blocks_for((n + 3) / 4) in window -> n = blocks * 1024.
    for blocks in [241usize, 256, 280, 512] {
        let n = blocks * 1024;
        let a_cpu = values(DType::F32, n, blocks as u64 + 200);
        let b_cpu = values(DType::F32, n, blocks as u64 + 300);
        let a_gpu = a_cpu.to(GPU);
        let b_gpu = b_cpu.to(GPU);
        assert_same(
            &a_gpu.deep_clone(),
            &a_cpu.deep_clone(),
            &format!("copy vec4 blocks={blocks}"),
        );
        assert_same(
            &(&a_gpu + &b_gpu),
            &(&a_cpu + &b_cpu),
            &format!("add vec4 blocks={blocks}"),
        );
    }

    // Strided map_kernel & triangle_kernel: [256, 256] (k = 1) and [512, 256] (k = 2).
    for rows in [256usize, 512] {
        let x_cpu = values(DType::F32, rows * 256, rows as u64 + 400).reshape([rows, 256]);
        let x_gpu = x_cpu.to(GPU);
        let xt_cpu = x_cpu.transpose(0, 1);
        let xt_gpu = x_gpu.transpose(0, 1);
        assert_same(
            &xt_gpu.neg(),
            &xt_cpu.neg(),
            &format!("strided neg rows={rows}"),
        );
        assert_same(&x_gpu.tril(0), &x_cpu.tril(0), &format!("tril rows={rows}"));
        assert_same(&x_gpu.triu(1), &x_cpu.triu(1), &format!("triu rows={rows}"));
    }

    // addr 2-D grid: (1, 255, 1)*256 = 65280 (below k=1, pads y) and (1, 256, 1)*256 = 65536 (at k=1).
    for rows in [1020usize, 1024] {
        let inp_cpu = values(DType::F32, rows * 256, rows as u64 + 500).reshape([rows, 256]);
        let v1_cpu = values(DType::F32, rows, rows as u64 + 501);
        let v2_cpu = values(DType::F32, 256, rows as u64 + 502);
        let got = inp_cpu
            .to(GPU)
            .addr(&v1_cpu.to(GPU), &v2_cpu.to(GPU), 0.5, 1.5);
        let want = inp_cpu.addr(&v1_cpu, &v2_cpu, 0.5, 1.5);
        assert_bitwise(&got, &want, &format!("addr rows={rows}"));
    }
}

/// Random generators (uniform, normal, randint direct & rejection) in the dispatch window:
/// uniform and randint match the CPU bit for bit; normal is deterministic and finite.
#[test]
fn random_in_dispatch_window() {
    for n in [241 * 1024, 256 * 1024, 280 * 1024, 512 * 1024] {
        homura::manual_seed(42);
        let u_cpu = homura::rand_with([n], (DType::F32, Device::Cpu));
        homura::manual_seed(42);
        let u_gpu = homura::rand_with([n], (DType::F32, GPU));
        assert_same(&u_gpu, &u_cpu, &format!("rand n={n}"));

        homura::manual_seed(43);
        let n1 = homura::randn_with([n], (DType::F32, GPU));
        homura::manual_seed(43);
        let n2 = homura::randn_with([n], (DType::F32, GPU));
        assert_same(&n1, &n2.to(Device::Cpu), &format!("randn n={n}"));
    }

    // randint direct (power-of-2 range [0, 16)) and rejection (range [0, 3)):
    // kIntTile = 1024 -> tiles = 241, 256, 280, 512 hit k = 1 (below, at, above) and k = 2.
    for (tiles, trim) in [(241usize, 13usize), (256, 0), (280, 0), (512, 0)] {
        let n = tiles * 1024 - trim;
        for high in [16i64, 3i64] {
            homura::manual_seed(99);
            let r_cpu = homura::randint_with(0, high, [n], (DType::I64, Device::Cpu));
            homura::manual_seed(99);
            let r_gpu = homura::randint_with(0, high, [n], (DType::I64, GPU));
            assert_same(
                &r_gpu,
                &r_cpu,
                &format!("randint high={high} tiles={tiles}"),
            );
        }
    }
}

/// Reductions (1-D and 2-D split-chunk), var, argmax, and softmax in the dispatch window.
#[test]
fn reduce_and_softmax_in_dispatch_window() {
    // 1-D reductions (group = 256, splits = 1): grid = (nout, 1) * 256 in k = 1 and k = 2.
    for nout in [241usize, 256, 280, 497, 512] {
        // Exact integer values in F32 keep sum and var exact across reduction orders.
        let vals: Vec<f32> = (0..nout * 256).map(|i| ((i * 17 + 3) % 7) as f32).collect();
        let x_cpu = Tensor::from_slice(&vals, [nout, 256]);
        let x_gpu = x_cpu.to(GPU);
        assert_same(
            &x_gpu.sum_dim(1, false),
            &x_cpu.sum_dim(1, false),
            &format!("sum 1d nout={nout}"),
        );
        assert_same(
            &x_gpu.var_dim(1, 0, false),
            &x_cpu.var_dim(1, 0, false),
            &format!("var 1d nout={nout}"),
        );
        assert_same(
            &x_gpu.argmax_dim(1, false),
            &x_cpu.argmax_dim(1, false),
            &format!("argmax 1d nout={nout}"),
        );
        let sm_gpu = x_gpu.softmax(1);
        let sm_cpu = x_cpu.softmax(1);
        check_within(&sm_gpu, &sm_cpu, &vec![1e-5; nout * 256]).unwrap();
    }

    // 2-D split reductions (grid.y = splits in window: 241, 256, 512): exercises `c >= p.splits`.
    for (nout, nred) in [(1usize, 241 * 256 * 16), (1, 1_048_576), (2, 1_048_576)] {
        let x_cpu = values(DType::I32, nout * nred, nred as u64 + 700).reshape([nout, nred]);
        let x_gpu = x_cpu.to(GPU);
        assert_same(
            &x_gpu.sum_dim(1, false),
            &x_cpu.sum_dim(1, false),
            &format!("sum split nout={nout} nred={nred}"),
        );
        assert_same(
            &x_gpu.argmax_dim(1, false),
            &x_cpu.argmax_dim(1, false),
            &format!("argmax split nout={nout} nred={nred}"),
        );
    }

    // Split softmax (1 row of 1_048_576 elements -> RowMax/RowExpSum split grid (1, 256)*256).
    let s_vals: Vec<f32> = (0..1_048_576)
        .map(|i| ((i * 7 + 1) % 5) as f32 * 0.25)
        .collect();
    let s_cpu = Tensor::from_slice(&s_vals, [1, 1_048_576]);
    let s_gpu = s_cpu.to(GPU);
    check_within(&s_gpu.softmax(1), &s_cpu.softmax(1), &vec![1e-6; 1_048_576]).unwrap();
    check_within(
        &s_gpu.log_softmax(1),
        &s_cpu.log_softmax(1),
        &vec![1e-5; 1_048_576],
    )
    .unwrap();
}

/// Index, radix sort, device scan, and mask compaction in the dispatch window.
#[test]
fn index_sort_scan_and_mask_in_dispatch_window() {
    // Mask compaction: kMaskTile = 4096 -> tiles = 241, 256, 280, 512 hit k = 1 and k = 2.
    for (tiles, trim) in [(241usize, 17usize), (256, 0), (280, 0), (512, 0)] {
        let n = tiles * 4096 - trim;
        let mask_data: Vec<bool> = (0..n).map(|i| (i * 7 + 3) % 11 == 0).collect();
        let src_data: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let m_cpu = Tensor::from_slice(&mask_data, [n]);
        let x_cpu = Tensor::from_slice(&src_data, [n]);
        let got = x_cpu.to(GPU).index(m_cpu.to(GPU));
        let want = x_cpu.index(&m_cpu);
        assert_same(&got, &want, &format!("mask index tiles={tiles}"));
    }

    // Radix sort & device scan via scatter_add: kSortTile = 1024.
    // tiles = 241, 256, 280, 512 hit k=1/k=2 on radix_count/radix_scatter;
    // tiles = 1024 ALSO hits k=1 on scan_chunks_kernel (256 chunks * 256 = 65536).
    for (tiles, trim) in [(241usize, 11usize), (256, 0), (280, 0), (512, 0), (1024, 0)] {
        let n = tiles * 1024 - trim;
        let out_len = 1024usize;
        let idx_data: Vec<i64> = (0..n)
            .map(|i| ((i.wrapping_mul(2654435761)) >> 16) as i64 % out_len as i64)
            .collect();
        let idx_cpu = Tensor::from_slice(&idx_data, [n]);
        let src_cpu = values(DType::I32, n, tiles as u64 + 800);
        let dst_cpu = homura::zeros_with([out_len], DType::I32);
        let got = dst_cpu
            .to(GPU)
            .scatter_add(0, &idx_cpu.to(GPU), &src_cpu.to(GPU));
        let want = dst_cpu.scatter_add(0, &idx_cpu, &src_cpu);
        assert_same(&got, &want, &format!("scatter_add tiles={tiles}"));
    }

    // Gather in window: n = 256*256 (k=1) and 512*256 (k=2).
    for blocks in [256usize, 512] {
        let n = blocks * 256;
        let src_cpu = values(DType::I32, n, blocks as u64 + 900);
        let idx_data: Vec<i64> = (0..n).map(|i| ((i * 37 + 5) % n) as i64).collect();
        let idx_cpu = Tensor::from_slice(&idx_data, [n]);
        assert_same(
            &src_cpu.to(GPU).gather(0, &idx_cpu.to(GPU)),
            &src_cpu.gather(0, &idx_cpu),
            &format!("gather blocks={blocks}"),
        );
    }
}

/// Fused optimizers must ignore blocks beyond the parameter and moment arrays.
#[test]
fn optimizer_steps_in_dispatch_window() {
    use homura::nn::Parameter;
    use homura::optim::{AdamW, Optimizer, Sgd};

    for n in [241 * 256, 256 * 256, 512 * 256] {
        let initial = values(DType::F32, n, n as u64);
        let grad = values(DType::F32, n, n as u64 + 1);
        for adam in [false, true] {
            let run = |device| {
                let p = Parameter::new(initial.to(device).deep_clone());
                p.set_grad(Some(grad.to(device)));
                let mut opt: Box<dyn Optimizer> = if adam {
                    Box::new(AdamW::new([p.clone()], 0.01).amsgrad(true))
                } else {
                    Box::new(Sgd::new([p.clone()], 0.01).momentum(0.9).nesterov(true))
                };
                opt.step();
                opt.step();
                p
            };
            assert_bitwise(
                &run(GPU),
                &run(Device::Cpu),
                &format!("optimizer {adam}, N={n}"),
            );
        }
    }
}

/// Pooling (forward, 3-D gather backward, adaptive avg pool) in the dispatch window.
#[test]
fn pool_in_dispatch_window() {
    // 3-D tile_blocks(planes, h, w) with kTileW=32, kTileH=8 (256 threads/block):
    // - (16, 32, 128) -> grid (4, 4, 16) * 256 = 65536 (k=1)
    // - (16, 64, 128) -> grid (4, 8, 16) * 256 = 131072 (k=2)
    // - (241, 8, 32)  -> grid (1, 1, 241) * 256 = 61696 (below k=1, pads z)
    let opts = MaxPool2dOptions::new([2, 2]);
    for (c, h, w) in [(16usize, 32usize, 128usize), (16, 64, 128), (241, 8, 32)] {
        let x_cpu = values(DType::F32, c * h * w, (c * 1000 + h) as u64).reshape([1, c, h, w]);
        let x_gpu = x_cpu.to(GPU);
        let (y_cpu, idx_cpu) = F::max_pool2d_with_indices(&x_cpu, opts);
        let (y_gpu, idx_gpu) = F::max_pool2d_with_indices(&x_gpu, opts);
        assert_same(&y_gpu, &y_cpu, &format!("max_pool2d ({c},{h},{w})"));
        assert_same(&idx_gpu, &idx_cpu, &format!("max_pool2d idx ({c},{h},{w})"));

        // The saved forward indices take max_pool_gather_kernel on the 3-D grid.
        let x_c = x_cpu.deep_clone();
        x_c.requires_grad_(true);
        let x_g = x_gpu.deep_clone();
        x_g.requires_grad_(true);
        let g_cpu =
            values(DType::F32, y_cpu.num_elements(), (c * 1000 + w) as u64).reshape(y_cpu.shape());
        let (yc, _) = F::max_pool2d_with_indices(&x_c, opts);
        let (yg, _) = F::max_pool2d_with_indices(&x_g, opts);
        (&yc * &g_cpu).sum().backward();
        (&yg * &g_cpu.to(GPU)).sum().backward();
        assert_same(
            &x_g.grad().unwrap(),
            &x_c.grad().unwrap(),
            &format!("max_pool2d backward ({c},{h},{w})"),
        );
    }

    // Adaptive avg pool forward & backward: n = 256*256 (k=1) and 512*256 (k=2).
    for c in [4usize, 8] {
        let x_cpu = values(DType::F32, c * 128 * 128, c as u64 + 1200).reshape([1, c, 128, 128]);
        x_cpu.requires_grad_(true);
        let x_gpu = x_cpu.detach().to(GPU);
        x_gpu.requires_grad_(true);
        let y_cpu = F::adaptive_avg_pool2d(&x_cpu, [128, 128]);
        let y_gpu = F::adaptive_avg_pool2d(&x_gpu, [128, 128]);
        assert_same(&y_gpu, &y_cpu, &format!("adaptive_avg_pool2d c={c}"));
        let g = values(DType::F32, y_cpu.num_elements(), c as u64 + 1300).reshape(y_cpu.shape());
        (&y_cpu * &g).sum().backward();
        (&y_gpu * &g.to(GPU)).sum().backward();
        assert_same(
            &x_gpu.grad().unwrap(),
            &x_cpu.grad().unwrap(),
            &format!("adaptive_avg_pool2d backward c={c}"),
        );
    }
}

/// GEMM paths (generic, S-series, H-series including kw1 atomic-counter split-K) in the dispatch
/// window, checked bit for bit against exact expected products.
#[test]
fn gemm_in_dispatch_window() {
    // Exact rank-2 factors `A[b,i,k] = u[b,i]*p[k] + v[b,i]*q[k]` and
    // `B[b,k,j] = r[k]*w[b,j] + s[k]*z[b,j]` whose exact product is computed in O(B*M*N) (fast
    // even in unoptimized debug builds) while giving every (b,i,j) a distinct value and touching
    // k = 0, K - 1, and every split-K slice.
    let check_gemm_rank2 =
        |dtype: DType, batch: usize, m: usize, k: usize, n: usize, layout: &str| {
            let hash = |x: usize, seed: u64| -> i32 {
                (((x as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed)
                    >> 61) as i32
                    % 5)
                    - 2
            };
            // Pick up to 8 active k positions spread evenly across [0, k), always including 0 and k-1.
            let mut p = vec![0i32; k];
            let mut q = vec![0i32; k];
            let mut r = vec![0i32; k];
            let mut s = vec![0i32; k];
            let step = (k / 8).max(1);
            for kk in (0..k).step_by(step) {
                p[kk] = 1;
                r[kk] = 1;
                if kk % 2 == 0 {
                    s[kk] = 1;
                }
            }
            p[0] = 1;
            r[0] = 1;
            q[k - 1] = 1;
            r[k - 1] = 1;
            s[k - 1] = 1;
            if k > 2 {
                q[k / 2] = 1;
                r[k / 2] = 1;
            }
            let mut pr = 0i32;
            let mut ps = 0i32;
            let mut qr = 0i32;
            let mut qs = 0i32;
            for kk in 0..k {
                pr += p[kk] * r[kk];
                ps += p[kk] * s[kk];
                qr += q[kk] * r[kk];
                qs += q[kk] * s[kk];
            }
            let u: Vec<i32> = (0..batch * m).map(|idx| hash(idx, 101)).collect();
            let v: Vec<i32> = (0..batch * m).map(|idx| hash(idx, 202)).collect();
            let w: Vec<i32> = (0..batch * n).map(|idx| hash(idx, 303)).collect();
            let z: Vec<i32> = (0..batch * n).map(|idx| hash(idx, 404)).collect();

            let mut a_data = vec![0i32; batch * m * k];
            let mut b_data = vec![0i32; batch * k * n];
            for bi in 0..batch {
                for i in 0..m {
                    let ui = u[bi * m + i];
                    let vi = v[bi * m + i];
                    for kk in 0..k {
                        let val = ui * p[kk] + vi * q[kk];
                        if val != 0 {
                            if layout == "TN" {
                                a_data[(bi * k + kk) * m + i] = val;
                            } else {
                                a_data[(bi * m + i) * k + kk] = val;
                            }
                        }
                    }
                }
                for j in 0..n {
                    let wj = w[bi * n + j];
                    let zj = z[bi * n + j];
                    for kk in 0..k {
                        let val = r[kk] * wj + s[kk] * zj;
                        if val != 0 {
                            if layout == "NT" {
                                b_data[(bi * n + j) * k + kk] = val;
                            } else {
                                b_data[(bi * k + kk) * n + j] = val;
                            }
                        }
                    }
                }
            }
            let mut c_data = vec![0i32; batch * m * n];
            for bi in 0..batch {
                for i in 0..m {
                    let ui = u[bi * m + i];
                    let vi = v[bi * m + i];
                    let row = (bi * m + i) * n;
                    let base_j = bi * n;
                    for j in 0..n {
                        let wj = w[base_j + j];
                        let zj = z[base_j + j];
                        c_data[row + j] = ui * wj * pr + ui * zj * ps + vi * wj * qr + vi * zj * qs;
                    }
                }
            }

            let (a_gpu, b_gpu, c_want) = if batch == 1 {
                let a = if layout == "TN" {
                    Tensor::from_slice(&a_data, [k, m])
                        .to(dtype)
                        .to(GPU)
                        .transpose(0, 1)
                } else {
                    Tensor::from_slice(&a_data, [m, k]).to(dtype).to(GPU)
                };
                let b = if layout == "NT" {
                    Tensor::from_slice(&b_data, [n, k])
                        .to(dtype)
                        .to(GPU)
                        .transpose(0, 1)
                } else {
                    Tensor::from_slice(&b_data, [k, n]).to(dtype).to(GPU)
                };
                (a, b, Tensor::from_slice(&c_data, [m, n]).to(dtype))
            } else {
                let a = if layout == "TN" {
                    Tensor::from_slice(&a_data, [batch, k, m])
                        .to(dtype)
                        .to(GPU)
                        .transpose(1, 2)
                } else {
                    Tensor::from_slice(&a_data, [batch, m, k]).to(dtype).to(GPU)
                };
                let b = if layout == "NT" {
                    Tensor::from_slice(&b_data, [batch, n, k])
                        .to(dtype)
                        .to(GPU)
                        .transpose(1, 2)
                } else {
                    Tensor::from_slice(&b_data, [batch, k, n]).to(dtype).to(GPU)
                };
                (a, b, Tensor::from_slice(&c_data, [batch, m, n]).to(dtype))
            };
            let got = a_gpu.matmul(&b_gpu);
            assert_same(
                &got,
                &c_want,
                &format!("gemm {dtype} {layout} [{batch},{m},{k},{n}]"),
            );
        };

    // 1. Generic path (I32): 64x64 tiles, 256 threads -> grid (16,16,1)*256 = 65536 (k=1),
    //    batched grid (16,16,2)*256 = 131072 (k=2).
    check_gemm_rank2(DType::I32, 1, 1024, 16, 1024, "NN");
    check_gemm_rank2(DType::I32, 2, 1024, 16, 1024, "NN");

    // 2. S-series (F32): s8a, s8a split-K + reduce_slices, s7g TN, narrow_nt, narrow batched,
    //    plus S9v2 (M4 step 5d) pw_bxs / ph_bxs / pws4_bxs / p_b window shapes (tile-multiple and
    //    non-multiple).
    check_gemm_rank2(DType::F32, 1, 1024, 32, 1024, "NN");
    check_gemm_rank2(DType::F32, 1, 1000, 37, 1000, "NN");
    check_gemm_rank2(DType::F32, 1, 1024, 32, 1024, "NT");
    check_gemm_rank2(DType::F32, 1, 127, 8192, 1024, "NN");
    check_gemm_rank2(DType::F32, 1, 2048, 32, 2048, "TN");
    check_gemm_rank2(DType::F32, 1, 4, 64, 8192, "NT");
    check_gemm_rank2(DType::F32, 64, 4, 128, 4096, "NN");
    // FS kernel_k (fs_nt): R=8, CPL=4, W=4 -> grid (512, 1, 1) * 128 = 65536 (k=1).
    check_gemm_rank2(DType::F32, 1, 16, 256, 4096, "NT");
    // S9v2: pw_bxs NN/NT (grid 16x16x1 * 256 = 65536), ph_bxs NN (32x1x16 * 128 = 65536),
    // p_b TN (16x16x1 * 256 = 65536), pws4_bxs NN (reduce_slices_v4 512 * 256 = 131072),
    // and non-multiple edge shapes (ph_bxs / ph_b).
    check_gemm_rank2(DType::F32, 1, 2048, 64, 4096, "NN");
    check_gemm_rank2(DType::F32, 1, 2048, 64, 4096, "NT");
    check_gemm_rank2(DType::F32, 1, 4096, 64, 2048, "TN");
    check_gemm_rank2(DType::F32, 16, 128, 64, 4096, "NN");
    check_gemm_rank2(DType::F32, 1, 128, 4096, 4096, "NN");
    check_gemm_rank2(DType::F32, 1, 2049, 65, 3841, "NN");
    check_gemm_rank2(DType::F32, 1, 2049, 65, 3841, "NT");
    check_gemm_rank2(DType::F32, 1, 3841, 65, 2049, "TN");

    // 3. H-series (F16 & BF16): kw1 (atomic split-K counter), k4a, kg (incl. H1), knt, k4x, kw32.
    for dtype in [DType::F16, DType::BF16] {
        // hs_nn: [4, 1, 4096]@[4, 4096, 4096] NN -> MR=1, CT=2, W=4, grid (128, 1, 4) * 128 = 65536 (k=1).
        check_gemm_rank2(dtype, 4, 1, 4096, 4096, "NN");
        // hnt64: [16, 64, 64]@[16, 64, 4096] NT -> grid (32, 1, 16) * 128 = 65536 (k=1).
        check_gemm_rank2(dtype, 16, 64, 64, 4096, "NT");
        // k4a (edge) batched: grid (8, 8, 8) * 128 = 65536 (k=1).
        check_gemm_rank2(dtype, 8, 1000, 33, 1000, "NN");
        // kg NN/TN and knt NT (tile-multiple and non-multiple edge, including H1 shapes).
        check_gemm_rank2(dtype, 1, 2048, 32, 4096, "NN");
        check_gemm_rank2(dtype, 1, 2049, 33, 3841, "NN");
        check_gemm_rank2(dtype, 1, 2048, 32, 4096, "TN");
        check_gemm_rank2(dtype, 1, 2049, 33, 3841, "TN");
        check_gemm_rank2(dtype, 1, 2048, 64, 4096, "NT");
        check_gemm_rank2(dtype, 1, 2049, 65, 3841, "NT");
        // k4x batched: grid (32, 1, 16) * 128 = 65536 (k=1).
        check_gemm_rank2(dtype, 16, 128, 64, 4096, "NN");
        // kw32 batched: grid (128, 1, 4) * 128 = 65536 (k=1).
        check_gemm_rank2(dtype, 4, 16, 256, 4096, "NT");
    }
}

/// Small integers in [-2, 2] as F32 of `shape`: every sum of products is exact on both sides.
fn small_ints(shape: &[usize], seed: u64) -> Tensor {
    let mut w = rocm::Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| (w.next() % 5) as f32 - 2.0).collect();
    Tensor::from_vec(v, shape)
}

/// The three directions of the convolution with natural grids in the k = 1 and k = 2 windows:
/// the forward pass writes `blocks * 256` outputs, the input's gradient `blocks * 256` inputs
/// and the weight's gradient `blocks * 256` weights. Exact values give the CPU's bits.
#[test]
fn conv_in_dispatch_window() {
    use homura::autograd::{self, GradOptions};
    use homura::nn::functional::{Conv2dOptions, conv2d};
    let grads = |x: &Tensor, w: &Tensor, options: Conv2dOptions, device: Device, seed: u64| {
        let (x, w) = (x.to(device), w.to(device));
        x.requires_grad_(true);
        w.requires_grad_(true);
        let y = conv2d(&x, &w, None, options);
        let g = small_ints(&y.shape(), seed).to(device);
        let gs = autograd::grad(
            &[&y],
            &[&x, &w],
            GradOptions {
                grad_outputs: vec![Some(g)],
                ..Default::default()
            },
        );
        [y.detach(), gs[0].clone().unwrap(), gs[1].clone().unwrap()]
    };
    let padded = Conv2dOptions {
        padding: 1.into(),
        ..Default::default()
    };
    let strided = Conv2dOptions {
        stride: [2, 2],
        padding: 1.into(),
        ..Default::default()
    };
    for blocks in [241usize, 256, 280, 497, 512, 536] {
        let shapes = [
            // The forward pass: [1, blocks, 16, 16] outputs.
            ([1, 2, 16, 16], [blocks, 2, 3, 3], padded),
            // The input's gradient (stride 1): [1, blocks, 16, 16] inputs.
            ([1, blocks, 16, 16], [2, blocks, 3, 3], padded),
            // The input's gradient (stride 2, phase-grouped kernel): [1, blocks, 16, 16] inputs.
            ([1, blocks, 16, 16], [2, blocks, 3, 3], strided),
            // The weight's gradient: [blocks, 16, 4, 4] weights.
            ([1, 16, 5, 5], [blocks, 16, 4, 4], Conv2dOptions::default()),
        ];
        for (j, (xs, ws, options)) in shapes.into_iter().enumerate() {
            let seed = (blocks * 10 + j) as u64;
            let (x, w) = (small_ints(&xs, seed), small_ints(&ws, seed + 1));
            let cpu = grads(&x, &w, options, Device::Cpu, seed + 2);
            let gpu = grads(&x, &w, options, GPU, seed + 2);
            for (k, name) in ["y", "gx", "gw"].iter().enumerate() {
                assert_same(
                    &gpu[k],
                    &cpu[k],
                    &format!("conv2d {name} blocks={blocks} shape {j}"),
                );
            }
        }
    }
}

/// BatchNorm kernels (`stats_kernel`, `eval_stats_kernel`, `apply_slice_kernel` G=32 & G=256,
/// `backward_reduce`, `input_grad_slice_kernel`) with natural grids inside the k = 1 and k = 2
/// slow dispatch windows.
#[test]
fn batch_norm_in_dispatch_window() {
    use homura::autograd::{self, GradOptions};
    use homura::nn::functional::{BatchNormOptions, batch_norm};
    unsafe extern "C" {
        fn hmr_test_force_batch_norm_composite(on: i32);
    }
    let shapes: &[&[usize]] = &[
        // G=256 slice path (inner = 1024, bps = 1 for F32): nc = 256 -> 256 blocks (k = 1).
        &[4, 64, 32, 32],
        // G=256 slice path (inner = 1024, bps = 1 for F32): nc = 512 -> 512 blocks (k = 2).
        &[8, 64, 32, 32],
        // G=32 slice path (inner = 196, 8 slices/block): nc = 2048 -> 256 blocks (k = 1).
        &[4, 512, 14, 14],
        // eval_stats_kernel: C = 65536 -> 256 blocks (k = 1).
        &[2, 65536],
    ];
    for (j, &shape) in shapes.iter().enumerate() {
        let x_cpu = small_ints(shape, 700 + j as u64);
        let g_cpu = small_ints(shape, 800 + j as u64);
        let c = shape[1];
        for training in [true, false] {
            let run = |composite: bool| {
                // SAFETY: sets a thread-local test flag.
                unsafe { hmr_test_force_batch_norm_composite(if composite { 1 } else { 2 }) };
                let x = x_cpu.to(GPU);
                x.requires_grad_(true);
                let w = homura::ones([c]).to(GPU);
                w.requires_grad_(true);
                let b = homura::zeros([c]).to(GPU);
                b.requires_grad_(true);
                let (rm, rv) = (homura::zeros([c]).to(GPU), homura::ones([c]).to(GPU));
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
                // SAFETY: restores the thread-local test flag.
                unsafe { hmr_test_force_batch_norm_composite(0) };
                [
                    y.detach(),
                    rm,
                    rv,
                    gs[0].clone().unwrap(),
                    gs[1].clone().unwrap(),
                    gs[2].clone().unwrap(),
                ]
            };
            let kern = run(false);
            let comp = run(true);
            for (k, name) in ["y", "rm", "rv", "gx", "gw", "gb"].iter().enumerate() {
                assert_same(
                    &kern[k],
                    &comp[k],
                    &format!("batch_norm {name} shape={shape:?} training={training}"),
                );
            }
        }
    }
}
