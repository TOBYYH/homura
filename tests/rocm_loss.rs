//! nll_loss and cross_entropy on a ROCm GPU, whose loss and gradient have kernels of their own
//! (M5 step 4B).
//!
//! - Every option against the composite of general operations that the other devices use, on the
//!   same GPU: the same bits for F32 and F64; for F16 and BF16 the bits of the F32 composite
//!   rounded once (D34). Sizes on both sides of every fold plan, inputs and targets as views, and
//!   weights in any layout.
//! - The gradient for special values: ignored positions stay zero whatever the input, the weight
//!   and the upstream gradient hold.
//! - More targets than an F16 can count.
//! - Logits with the classes last, transposed: the bits of the flattened ones (M5 OPT-5).
//! - Second derivatives against the CPU, targets out of range, and version checks.
#![cfg(feature = "rocm")]

#[path = "common/rocm.rs"]
mod rocm;

use homura::autograd::{GradOptions, grad};
use homura::nn::functional::{self as F, Reduction};
use homura::{DType, Device, Tensor, where_};
use rocm::{GPU, Words, assert_bitwise};

const REDUCTIONS: [Reduction; 3] = [Reduction::None, Reduction::Sum, Reduction::Mean];

fn panic_message(f: impl FnOnce()) -> String {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("no panic");
    match e.downcast::<String>() {
        Ok(s) => *s,
        Err(e) => e.downcast_ref::<&str>().unwrap().to_string(),
    }
}

fn dims(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&n| n as i64).collect()
}

/// Values in (-8, 8) that no two orders of adding give the same F32 sum.
fn noise(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut w = Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| (w.next() >> 11) as f64 / (1u64 << 49) as f64 - 8.0)
        .collect();
    Tensor::from_slice(&v, [n])
        .to(dtype)
        .reshape(dims(shape))
        .to(GPU)
}

/// Classes below `classes`, one in five of them `ignore`.
fn classes(shape: &[usize], classes: usize, ignore: i64, seed: u64) -> Tensor {
    let mut w = Words::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<i64> = (0..n)
        .map(|_| match w.next() % 5 {
            0 => ignore,
            _ => (w.next() % classes as u64) as i64,
        })
        .collect();
    Tensor::from_slice(&v, [n]).reshape(dims(shape)).to(GPU)
}

/// The gradient of `out` with respect to `x` for the upstream gradient `g`.
fn gradient(out: &Tensor, x: &Tensor, g: &Tensor, create_graph: bool) -> Tensor {
    let options = GradOptions {
        grad_outputs: vec![Some(g.clone())],
        create_graph,
        ..Default::default()
    };
    grad(&[out], &[x], options)[0].clone().unwrap()
}

struct Loss<'a> {
    input: &'a Tensor,
    target: &'a Tensor,
    weight: Option<&'a Tensor>,
    ignore: i64,
    reduction: Reduction,
}

impl Loss<'_> {
    /// Whether the input has its classes last in memory, but not in the shape.
    fn classes_are_innermost(&self) -> bool {
        let (sizes, strides) = (self.input.shape(), self.input.stride());
        sizes[1] > 1 && sizes[2..].iter().any(|&n| n > 1) && strides[1] == 1
    }

    fn kernel(&self, input: &Tensor) -> Tensor {
        F::nll_loss(input, self.target, self.weight, self.ignore, self.reduction)
    }

    /// The loss and its gradient for `g`, from the operations the CPU composes them of, rounded
    /// to the input's dtype at the end.
    fn composite(&self, g: &Tensor) -> (Tensor, Tensor) {
        let dtype = self.input.dtype();
        let wide = if dtype == DType::F64 {
            dtype
        } else {
            DType::F32
        };
        let x = self.input.to(wide);
        let dim = if x.num_dims() == 1 { 0 } else { 1 };
        let target = self.target.to(DType::I64);
        let valid = target.not_equal(self.ignore);
        let ignored = valid.logical_not();
        let index = where_(&valid, &target, 0i64);
        let along = if dim == 0 {
            index.reshape([1])
        } else {
            index.unsqueeze(1)
        };
        let losses = x.gather(dim, &along).reshape(index.shape()).neg();
        let weights = self.weight.map(|w| {
            w.to(wide)
                .reshape([-1])
                .gather(0, &index.reshape([-1]))
                .reshape(index.shape())
        });
        let (losses, total) = match &weights {
            Some(w) => (losses.mul(w), w.masked_fill(&ignored, 0.0).sum()),
            None => (losses, valid.sum().to(wide)),
        };
        let losses = losses.masked_fill(&ignored, 0.0);
        let out = match self.reduction {
            Reduction::None if dim == 0 => losses.reshape(homura::Shape::new(&[])),
            Reduction::None => losses,
            Reduction::Sum => losses.sum(),
            Reduction::Mean => losses.sum().div(&total),
        };
        let g = match self.reduction {
            Reduction::Mean => g.to(wide).div(&total).neg(),
            _ => g.to(wide).neg(),
        };
        let g = match &weights {
            Some(w) => w.mul(&g),
            None => g.expand(index.shape()),
        };
        let g = where_(&valid, &g, 0.0).reshape(along.shape());
        let grad = homura::zeros_with(x.shape(), (wide, GPU)).scatter_add(dim, &along, &g);
        (out.to(dtype), grad.to(dtype))
    }

    /// Compares the kernels with the composite, for an upstream gradient from `seed`.
    fn check(&self, what: &str, seed: u64) {
        let what = format!(
            "{what} {:?} {} ignoring {} {}",
            self.reduction,
            self.input.dtype(),
            self.ignore,
            if self.weight.is_some() {
                "weighted"
            } else {
                ""
            }
        );
        let x = self.input.detach();
        x.requires_grad_(true);
        let out = self.kernel(&x);
        let g = noise(&out.shape(), out.dtype(), seed);
        let (expected, expected_grad) = self.composite(&g);
        assert_bitwise(&out, &expected, &what);
        let actual = &gradient(&out, &x, &g, false);
        assert_eq!(actual.shape(), x.shape());
        if x.num_dims() > 2 {
            let last = x.num_dims() - 1;
            let mut order: Vec<i64> = (0..=last as i64).collect();
            // The input's layout, except that its elements have no gaps.
            if self.classes_are_innermost() {
                let class_dim = order.remove(1);
                order.push(class_dim);
            }
            assert!(actual.permute(order).is_contiguous(), "layout of {what}");
        }
        assert_bitwise(actual, &expected_grad, &format!("gradient of {what}"));
    }
}

/// Every fold plan: one lane (fewer than 32 positions), 32 lanes, 256 lanes in one block, and
/// several blocks (8192 and more), at and next to their limits.
#[test]
fn batches_match_the_composite() {
    let sizes = [
        1, 2, 31, 32, 33, 255, 256, 257, 1000, 8191, 8192, 12289, 100_003,
    ];
    for (k, n) in sizes.into_iter().enumerate() {
        // Class counts that divide the four or eight elements a thread of the gradient writes, or
        // don't, below and above them.
        let c = [1, 3, 4, 7, 10, 37, 64][k % 7];
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let seed = (k * 10) as u64;
            let input = noise(&[n, c], dtype, seed);
            let weight = noise(&[c], dtype, seed + 1);
            // An ignored index that is no class, or one.
            for ignore in [-100, 0, c as i64 - 1] {
                let target = classes(&[n], c, ignore, seed + 2);
                for reduction in REDUCTIONS {
                    for weight in [None, Some(&weight)] {
                        let loss = Loss {
                            input: &input,
                            target: &target,
                            weight,
                            ignore,
                            reduction,
                        };
                        loss.check(&format!("[{n}, {c}]"), seed + 3);
                    }
                }
            }
        }
    }
}

/// Inputs and targets as strided views, targets of both dtypes, weights in any layout.
#[test]
fn views_match_the_composite() {
    let (n, c) = (301, 6);
    for dtype in [DType::F16, DType::F32, DType::F64] {
        let columns = noise(&[c, n], dtype, 1).transpose(0, 1);
        let rows = noise(&[2 * n, c + 2], dtype, 2);
        let every_other = rows
            .reshape([n as i64, 2, c as i64 + 2])
            .select(1, 1)
            .narrow(1, 1, c);
        let one_row = noise(&[1, c], dtype, 3).expand([n, c]);
        let target = classes(&[n], c, 2, 4);
        let pairs = classes(&[n, 2], c, 2, 5);
        let weights = noise(&[c, 3], dtype, 6);
        let targets = [
            target.clone(),
            target.to(DType::U8),
            pairs.select(1, 1),
            pairs.to(DType::U8).select(1, 0),
            target.narrow(0, 0, 1).expand([n]),
        ];
        for (i, input) in [columns, every_other, one_row].iter().enumerate() {
            for (j, target) in targets.iter().enumerate() {
                for (k, weight) in [None, Some(weights.select(1, 1))].iter().enumerate() {
                    for reduction in REDUCTIONS {
                        let loss = Loss {
                            input,
                            target,
                            weight: weight.as_ref(),
                            ignore: 2,
                            reduction,
                        };
                        loss.check(&format!("input {i}, target {j}, weight {k}"), 7);
                    }
                }
            }
        }
    }
}

/// Inputs of one, three, four and five dimensions, contiguous and as `[batch, sequence, classes]`
/// logits transposed to nll_loss's layout.
#[test]
fn spatial_inputs_and_single_samples_match_the_composite() {
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        let shapes: [&[usize]; 5] = [
            &[5, 4, 9],
            &[3, 5, 1],
            &[2, 7, 6, 5],
            &[2, 3, 1, 4],
            &[2, 4, 3, 2, 5],
        ];
        for (k, shape) in shapes.into_iter().enumerate() {
            let c = shape[1];
            let mut positions = shape.to_vec();
            positions.remove(1);
            let mut channels_last = positions.clone();
            channels_last.push(c);
            let last = shape.len() as i64 - 1;
            let mut order = vec![0, last];
            order.extend(1..last);
            let contiguous = noise(shape, dtype, k as u64);
            let permuted = noise(&channels_last, dtype, k as u64 + 20).permute(order);
            assert_eq!(permuted.shape(), contiguous.shape());
            let target = classes(&positions, c, 1, k as u64 + 40);
            let transposed = classes(&positions, c, 1, k as u64 + 50)
                .transpose(0, 1)
                .contiguous()
                .transpose(0, 1);
            // `nll_loss2d` takes weights of any shape.
            let weight = noise(&[c, 1], dtype, k as u64 + 60);
            for input in [&contiguous, &permuted] {
                for target in [&target, &transposed] {
                    for reduction in REDUCTIONS {
                        for weight in [None, Some(&weight)] {
                            let loss = Loss {
                                input,
                                target,
                                weight,
                                ignore: 1,
                                reduction,
                            };
                            loss.check(&format!("{shape:?}"), k as u64 + 70);
                        }
                    }
                }
            }
        }
        let sample = noise(&[6], dtype, 80);
        let strided = noise(&[6, 3], dtype, 81).select(1, 2);
        let weight = noise(&[6], dtype, 82);
        for input in [&sample, &strided] {
            for class in [4i64, 5] {
                let t = homura::tensor([class]).to(GPU);
                for target in [&t, &t.select(0, 0), &t.to(DType::U8)] {
                    for reduction in REDUCTIONS {
                        for weight in [None, Some(&weight)] {
                            let loss = Loss {
                                input,
                                target,
                                weight,
                                ignore: 5,
                                reduction,
                            };
                            // The mean of nothing is NaN; its gradient has nothing to divide.
                            loss.check("a single sample", 83);
                        }
                    }
                }
            }
        }
    }
    // Weights that no view flattens.
    let weight = noise(&[2, 3], DType::F32, 90).transpose(0, 1);
    let loss = Loss {
        input: &noise(&[4, 6, 5], DType::F32, 91),
        target: &classes(&[4, 5], 6, -1, 92),
        weight: Some(&weight),
        ignore: -1,
        reduction: Reduction::Mean,
    };
    loss.check("a transposed weight", 93);
}

/// An ignored position has a zero loss and a zero gradient even where the input, the weight and
/// the upstream gradient are infinite or NaN, and the zeros around a class are +0.
#[test]
fn ignored_positions_are_zero_for_special_values() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[nan, inf, -inf, 1.0, -0.0, 2.0, nan, nan], [4, 2]);
        let x = x.to(dtype).to(GPU);
        x.requires_grad_(true);
        let t = homura::tensor([1i64, 1, 0, 1]).to(GPU);
        let w = homura::tensor([2.0, nan]).to(dtype).to(GPU);
        let loss = F::nll_loss(&x, &t, Some(&w), 1, Reduction::None);
        assert_eq!(loss.to(DType::F64).to_vec::<f64>(), [0.0; 4]);
        for g in [
            [inf, nan, 3.0, -inf],
            [nan, inf, inf, nan],
            [1.0, 1.0, 0.0, 1.0],
        ] {
            let up = homura::tensor(g).to(dtype).to(GPU);
            let loss = F::nll_loss(&x, &t, Some(&w), 1, Reduction::None);
            let grads = gradient(&loss, &x, &up, false).to(DType::F64);
            let expected = [0.0, 0.0, 0.0, 0.0, 0.0 - 2.0 * g[2], 0.0, 0.0, 0.0];
            let actual = grads.to_vec::<f64>();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.map(f64::to_bits),
                "{dtype} for {g:?}: {actual:?}"
            );
        }
        let total = F::nll_loss(&x, &t, Some(&w), 1, Reduction::Mean);
        assert_eq!(total.to(DType::F64).item::<f64>(), 0.0);
    }
}

/// The number of targets stays in f32: a mean over more than an F16 holds (65504) is right, and so
/// is its gradient.
#[test]
fn a_half_mean_over_many_targets_doesnt_overflow() {
    let n = 1 << 17;
    let x = homura::full_with([n, 2], -1.5, (DType::F16, GPU));
    x.requires_grad_(true);
    let t = homura::zeros_with([n], (DType::I64, GPU));
    let loss = F::nll_loss(&x, &t, None, -100, Reduction::Mean);
    assert_eq!(loss.to(DType::F32).item::<f32>(), 1.5);
    let g = homura::full_with([], 2048.0, (DType::F16, GPU));
    let dx = gradient(&loss, &x, &g, false).narrow(0, n as i64 - 1, 1);
    assert_eq!(dx.to(DType::F32).to_vec::<f32>(), [-1.0 / 64.0, 0.0]);
    // Recorded, the general operations compute the same.
    let loss = F::nll_loss(&x, &t, None, -100, Reduction::Mean);
    let dx = gradient(&loss, &x, &g, true).narrow(0, n as i64 - 1, 1);
    assert_eq!(dx.to(DType::F32).to_vec::<f32>(), [-1.0 / 64.0, 0.0]);
}

/// With `create_graph` the gradient depends on the upstream gradient, as on the CPU.
#[test]
fn second_derivatives_match_the_cpu() {
    let x = noise(&[5, 4], DType::F64, 1);
    let w = noise(&[4], DType::F64, 2);
    let t = homura::tensor([3i64, 0, -100, 1, 0]).to(GPU);
    let dg = |device: Device, weight: bool, reduction| {
        let x = x.to(device).detach();
        x.requires_grad_(true);
        let w = w.to(device);
        let loss = F::nll_loss(&x, &t.to(device), weight.then_some(&w), -100, reduction);
        let g = homura::full_with(loss.shape(), 0.75, (DType::F64, device));
        g.requires_grad_(true);
        let dx = gradient(&loss, &x, &g, true);
        assert!(dx.requires_grad());
        let v = noise(&[5, 4], DType::F64, 3).to(device);
        (dx.detach(), gradient(&dx, &g, &v, false))
    };
    for reduction in REDUCTIONS {
        for weight in [false, true] {
            let (gpu, cpu) = (
                dg(GPU, weight, reduction),
                dg(Device::Cpu, weight, reduction),
            );
            for (g, c) in [(&gpu.0, &cpu.0), (&gpu.1, &cpu.1)] {
                let (g, c) = (g.to_vec::<f64>(), c.to_vec::<f64>());
                assert_eq!(g.len(), c.len());
                for (g, c) in g.iter().zip(&c) {
                    assert!((g - c).abs() <= 1e-13 * c.abs().max(1.0), "{g} != {c}");
                }
            }
        }
    }
}

/// The first target out of range in the logical order, on the device and with an uploaded target
/// alike, for both dtypes; nothing is computed then.
#[test]
fn targets_out_of_range_are_reported() {
    let x = noise(&[2, 3, 2], DType::F32, 1);
    let bad = homura::tensor([[1i64, -100], [5, 3]]).to(GPU);
    let on_device = bad.add(0i64);
    let transposed = homura::tensor([[1i64, 5], [-100, 3]])
        .to(GPU)
        .transpose(0, 1);
    for t in [&bad, &on_device, &transposed] {
        for reduction in REDUCTIONS {
            let message = panic_message(|| drop(F::nll_loss(&x, t, None, -100, reduction)));
            assert_eq!(message, "Target 5 is out of bounds.");
        }
    }
    let message = panic_message(|| drop(F::nll_loss(&x, &bad, None, 5, Reduction::Sum)));
    assert_eq!(message, "Target -100 is out of bounds.");
    let bytes = homura::tensor([[1i64, 255], [2, 3]]).to(DType::U8).to(GPU);
    let message = panic_message(|| drop(F::nll_loss(&x, &bytes, None, 255, Reduction::Sum)));
    assert_eq!(message, "Target 3 is out of bounds.");
}

/// The gradient reads the caller's target, weight and the forward pass's results: a later write to
/// one of the former fails, as on the CPU.
#[test]
fn saved_operands_are_version_checked() {
    let x = noise(&[3, 4], DType::F32, 1);
    x.requires_grad_(true);
    let t = homura::tensor([1i64, 0, 3]).to(GPU);
    let w = noise(&[4], DType::F32, 2);
    for (k, modified) in [&t, &w].into_iter().enumerate() {
        let loss = F::nll_loss(&x, &t, Some(&w), -100, Reduction::Mean);
        modified.mul_(1);
        let message = panic_message(|| loss.backward());
        assert!(
            message.contains("modified by an inplace operation"),
            "operand {k}: {message}"
        );
    }
}

/// cross_entropy and its gradient, through the fused log_softmax and its gradient, against the
/// CPU.
#[test]
fn cross_entropy_matches_the_cpu() {
    let logits = noise(&[64, 10], DType::F64, 1);
    let w = noise(&[10], DType::F64, 2).abs();
    let t = classes(&[64], 10, -100, 3);
    for label_smoothing in [0.0, 0.1] {
        for reduction in REDUCTIONS {
            let run = |device: Device| {
                let x = logits.to(device).detach();
                x.requires_grad_(true);
                let options = F::CrossEntropyOptions {
                    weight: Some(w.to(device)),
                    reduction,
                    label_smoothing,
                    ..Default::default()
                };
                let loss = F::cross_entropy(&x, &t.to(device), options);
                let g = homura::ones_with(loss.shape(), (DType::F64, device));
                let dx = gradient(&loss, &x, &g, false);
                (loss.detach().to_vec::<f64>(), dx.to_vec::<f64>())
            };
            let (gpu, cpu) = (run(GPU), run(Device::Cpu));
            for (g, c) in gpu.0.iter().zip(&cpu.0).chain(gpu.1.iter().zip(&cpu.1)) {
                assert!((g - c).abs() <= 1e-12 * c.abs().max(1.0), "{g} != {c}");
            }
        }
    }
}

/// cross_entropy of logits with the classes last, transposed to `[N, C, d1, ...]`: the loss and the
/// gradient have the bits of the flattened logits, on both sides of the fold plans of the rows (32
/// and 256 lanes, rows split over several blocks) and of the loss (8192 positions). So do
/// smoothed and probability targets, laid out like the logits or not.
#[test]
fn transposed_logits_match_flattened_ones() {
    let cases: [(&[usize], usize); 8] = [
        (&[2, 3], 5),
        (&[3, 1, 7], 2),
        (&[4, 33], 100),
        (&[2, 130], 1000),
        (&[2, 3], 9001),
        (&[1, 2], 70_000),
        (&[3, 4096], 3),
        (&[2, 16, 17], 21),
    ];
    for (k, (positions, c)) in cases.into_iter().enumerate() {
        let n: usize = positions.iter().product();
        let mut shape = positions.to_vec();
        shape.push(c);
        let last = positions.len() as i64;
        let mut order = vec![0, last];
        order.extend(1..last);
        let seed = 100 * k as u64;
        let target = classes(positions, c, -100, seed);
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let weight = noise(&[c], dtype, seed + 1).abs();
            // Whole logits, and part of the classes of larger ones.
            let whole = noise(&shape, dtype, seed + 2);
            let mut wide = shape.clone();
            wide[positions.len()] += 3;
            let part = noise(&wide, dtype, seed + 3).narrow(-1, 2, c);
            for logits in [&whole, &part] {
                for (reduction, weight) in [
                    (Reduction::Mean, None),
                    (Reduction::Sum, Some(&weight)),
                    (Reduction::None, None),
                ] {
                    let what = format!("{positions:?} {c} {dtype} {reduction:?}");
                    let options = || F::CrossEntropyOptions {
                        weight: weight.cloned(),
                        reduction,
                        ..Default::default()
                    };
                    let x = logits.detach();
                    x.requires_grad_(true);
                    let transposed = x.permute(order.clone());
                    let loss = F::cross_entropy(&transposed, &target, options());
                    let flat = x.reshape([n as i64, c as i64]);
                    let expected = F::cross_entropy(&flat, &target.reshape([-1]), options());
                    assert_bitwise(&loss, &expected.reshape(loss.shape()), &what);
                    let g = noise(&loss.shape(), dtype, seed + 4);
                    let dx = gradient(&loss, &x, &g, false);
                    let expected = gradient(&expected, &x, &g.reshape(expected.shape()), false);
                    assert!(dx.is_contiguous(), "{what}");
                    assert_bitwise(&dx, &expected, &format!("gradient of {what}"));
                }
                if std::ptr::eq(logits, &part) && dtype != DType::F32 {
                    continue;
                }
                let p = noise(&shape, dtype, seed + 7).softmax(-1);
                let transposed = p.permute(order.clone());
                for (what, target, flat_target) in [
                    ("classes", &target, &target.reshape([-1])),
                    (
                        "probabilities",
                        &transposed,
                        &p.reshape([n as i64, c as i64]),
                    ),
                    (
                        "contiguous probabilities",
                        &transposed.contiguous(),
                        &p.reshape([n as i64, c as i64]),
                    ),
                ] {
                    for (label_smoothing, weight, reduction) in [
                        (0.1, None, Reduction::Mean),
                        (0.1, Some(&weight), Reduction::Sum),
                        (0.0, Some(&weight), Reduction::None),
                        (0.0, None, Reduction::Mean),
                    ] {
                        let what = format!(
                            "{positions:?} {c} {dtype} {what} {label_smoothing} {reduction:?}"
                        );
                        let options = || F::CrossEntropyOptions {
                            weight: weight.cloned(),
                            reduction,
                            label_smoothing,
                            ..Default::default()
                        };
                        let run = |target: &Tensor, flat: bool| {
                            let x = logits.detach();
                            x.requires_grad_(true);
                            let input = match flat {
                                true => x.reshape([n as i64, c as i64]),
                                false => x.permute(order.clone()),
                            };
                            let loss = F::cross_entropy(&input, target, options());
                            let g = noise(&[loss.num_elements()], dtype, seed + 4);
                            let dx = gradient(&loss, &x, &g.reshape(loss.shape()), false);
                            (loss.detach().reshape([-1]), dx)
                        };
                        let ((loss, dx), (flat_loss, flat_dx)) =
                            (run(target, false), run(flat_target, true));
                        assert_bitwise(&loss, &flat_loss, &what);
                        assert_bitwise(&dx, &flat_dx, &format!("gradient of {what}"));
                    }
                }
            }
        }
        let logits = noise(&shape, DType::F64, seed + 5);
        let p = noise(&shape, DType::F64, seed + 6)
            .softmax(-1)
            .permute(order.clone());
        for (target, label_smoothing) in [(&target, 0.1), (&p, 0.0), (&p, 0.1)] {
            let run = |x: Tensor| {
                x.requires_grad_(true);
                let options = F::CrossEntropyOptions {
                    label_smoothing,
                    ..Default::default()
                };
                let loss = F::cross_entropy(&x, target, options);
                let g = homura::ones_with(loss.shape(), (DType::F64, GPU));
                let dx = gradient(&loss, &x, &g, false);
                (loss.item::<f64>(), dx.reshape([-1]).to_vec::<f64>())
            };
            let x = logits.permute(order.clone());
            let (a, b) = (run(x.detach()), run(x.contiguous().detach()));
            for (a, b) in std::iter::once((&a.0, &b.0)).chain(a.1.iter().zip(&b.1)) {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1e-3), "{a} != {b}");
            }
        }
    }
}
