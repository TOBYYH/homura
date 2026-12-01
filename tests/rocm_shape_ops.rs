//! M4 step 12 (the check of the device migration table): shape operations whose ROCm path is
//! the dispatch layer's copy, on a ROCm GPU against the CPU, bit for bit in every dtype and in
//! strided layouts:
//!
//! - constant padding (`F::pad`, `constant_pad_nd`) with positive, negative and mixed pads, and
//!   its gradient;
//! - `concat` and `stack` of views with different layouts, with an empty part, and the gradient
//!   of `concat`;
//! - `select_scatter` and `slice_scatter` (the forward pass of `scatter_into`).
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use homura::nn::functional as F;
use homura::{DType, Tensor};
use rocm::{DTYPES, GPU, assert_bitwise, layouts, values};

/// The pads to try on a tensor of `shape`: one or two of its last dimensions padded, cropped, or
/// both, keeping every size non-negative.
fn pads(shape: &[usize]) -> Vec<Vec<i64>> {
    let candidates: [&[i64]; 6] = [
        &[1, 2],
        &[0, 0],
        &[-1, 1],
        &[2, -1],
        &[1, 0, 0, 2],
        &[0, -1, -1, 3],
    ];
    candidates
        .iter()
        .filter(|p| p.len() / 2 <= shape.len())
        .filter(|p| {
            p.chunks(2).enumerate().all(|(i, pair)| {
                let size = shape[shape.len() - 1 - i] as i64;
                size + pair[0] + pair[1] >= 0 && size + pair[0].min(0) + pair[1].min(0) >= 0
            })
        })
        .map(|p| p.to_vec())
        .collect()
}

#[test]
fn constant_padding_matches_the_cpu() {
    let mut count = 0;
    for dtype in DTYPES {
        for (seed, pair) in layouts(dtype, 31).into_iter().enumerate() {
            let shape = pair.cpu.shape().to_vec();
            for p in pads(&shape) {
                let what = format!("{dtype:?} {} pad {p:?}", pair.name);
                assert_bitwise(&F::pad(&pair.gpu, &p, 1), &F::pad(&pair.cpu, &p, 1), &what);
                if dtype.is_floating_point() {
                    let v = -2.5 + seed as f64;
                    assert_bitwise(
                        &F::pad(&pair.gpu, &p, v),
                        &F::pad(&pair.cpu, &p, v),
                        &format!("{what} value {v}"),
                    );
                }
                count += 1;
            }
        }
    }
    assert!(count > 100, "{count} cases");
}

#[test]
fn constant_padding_gradients_match_the_cpu() {
    for p in pads(&[3, 4]) {
        let x = values(DType::F32, 12, 7).reshape([4, 3]).transpose(0, 1);
        let run = |x: Tensor| {
            let x = x.detach();
            x.requires_grad_(true);
            let y = F::pad(&x, &p, 0.5);
            let w = values(DType::F32, y.num_elements(), 8)
                .reshape(y.shape().iter().map(|&n| n as i64).collect::<Vec<_>>())
                .to(x.device());
            (&y * &w).sum().backward();
            x.grad().unwrap()
        };
        // Finite upstream values: the gradient only moves them.
        let (gpu, cpu) = (run(x.to(GPU)), run(x.clone()));
        assert_bitwise(&gpu, &cpu, &format!("pad {p:?}"));
    }
}

/// Three `[3, 4]` operands of `dtype` in different layouts (contiguous, transposed, a view with
/// an offset), on the CPU and on the GPU.
fn operands(dtype: DType, seed: u64) -> Vec<(Tensor, Tensor)> {
    let base = values(dtype, 40, seed);
    let views: [fn(&Tensor) -> Tensor; 3] = [
        |t| t.narrow(0, 0, 12).reshape([3, 4]),
        |t| t.narrow(0, 12, 12).reshape([4, 3]).transpose(0, 1),
        |t| t.narrow(0, 24, 16).reshape([4, 4]).narrow(0, 1, 3),
    ];
    let gpu_base = base.to(GPU);
    views.iter().map(|v| (v(&gpu_base), v(&base))).collect()
}

#[test]
fn concat_and_stack_match_the_cpu() {
    for dtype in DTYPES {
        let ops = operands(dtype, 5);
        let (gpu, cpu): (Vec<Tensor>, Vec<Tensor>) = ops.into_iter().unzip();
        for dim in [0, 1, -1, -2] {
            let what = format!("{dtype:?} dim {dim}");
            assert_bitwise(
                &homura::concat(&gpu, dim),
                &homura::concat(&cpu, dim),
                &format!("concat {what}"),
            );
            assert_bitwise(
                &homura::stack(&gpu, dim),
                &homura::stack(&cpu, dim),
                &format!("stack {what}"),
            );
        }
        // An empty part along the concatenated dimension.
        let empty_cpu = values(dtype, 0, 1).reshape([0, 4]);
        let empty_gpu = empty_cpu.to(GPU);
        assert_bitwise(
            &homura::concat(&[&gpu[1], &empty_gpu, &gpu[2]], 0),
            &homura::concat(&[&cpu[1], &empty_cpu, &cpu[2]], 0),
            &format!("concat {dtype:?} with an empty part"),
        );
    }
}

#[test]
fn concat_gradients_match_the_cpu() {
    let run = |on_gpu: bool| {
        let parts: Vec<Tensor> = operands(DType::F32, 9)
            .into_iter()
            .map(|(g, c)| {
                let t = if on_gpu { g } else { c }.detach();
                t.requires_grad_(true);
                t
            })
            .collect();
        let y = homura::concat(&parts, 1);
        let w = values(DType::F32, y.num_elements(), 10)
            .reshape([3, 12])
            .to(y.device());
        (&y * &w).sum().backward();
        parts.iter().map(|p| p.grad().unwrap()).collect::<Vec<_>>()
    };
    for (i, (gpu, cpu)) in run(true).iter().zip(run(false)).enumerate() {
        assert_bitwise(gpu, &cpu, &format!("part {i}"));
    }
}

#[test]
fn select_and_slice_scatter_match_the_cpu() {
    for dtype in DTYPES {
        let ops = operands(dtype, 13);
        let src = values(dtype, 12, 14);
        for (gpu, cpu) in &ops {
            // A row and a column, from a strided source.
            let row = src.narrow(0, 0, 8).reshape([4, 2]).select(1, 1);
            let col = src.narrow(0, 8, 3);
            for (dim, index, s) in [(0, 1, &row), (1, -1, &col)] {
                assert_bitwise(
                    &gpu.select_scatter(&s.to(GPU), dim, index),
                    &cpu.select_scatter(s, dim, index),
                    &format!("{dtype:?} select_scatter dim {dim}"),
                );
            }
            // Every other column, and rows from the second on.
            let cols = src.narrow(0, 0, 6).reshape([2, 3]).transpose(0, 1);
            assert_bitwise(
                &gpu.slice_scatter(&cols.to(GPU), 1, Some(1), None, 2),
                &cpu.slice_scatter(&cols, 1, Some(1), None, 2),
                &format!("{dtype:?} slice_scatter columns"),
            );
            let rows = src.narrow(0, 0, 8).reshape([2, 4]);
            assert_bitwise(
                &gpu.slice_scatter(&rows.to(GPU), 0, Some(-2), None, 1),
                &cpu.slice_scatter(&rows, 0, Some(-2), None, 1),
                &format!("{dtype:?} slice_scatter rows"),
            );
        }
    }
}
