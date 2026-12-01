//! M2 step 9b: ten steps of training the small CNN of step 9 with `Sgd` and `AdamW`, compared
//! step by step with PyTorch: the batch norm output (the ReLU input) and the max pooling
//! indices, the loss, every gradient, every parameter after the update, the optimizer state and
//! the batch norm buffers, then an evaluation pass. The data, the initial weights and PyTorch's
//! values are in `tests/golden/m2_cnn_training.safetensors` from
//! `tools/golden/gen_m2_cnn_training.py`; `tools/golden/check_m2_cnn_training.py` checks the
//! file against a fresh run. `tools/golden/measure_m2_tolerances.py` measures how much of the
//! tolerances the errors use (with `HOMURA_TOLERANCE_LOG` set, this test writes its
//! measurements there).

mod common;
#[path = "common/m2.rs"]
mod m2;

use std::io::Write;

use common::{Case, Golden, assert_close_tol};
use homura::nn::functional::{CrossEntropyOptions, cross_entropy};
use homura::nn::{Module, Sequential};
use homura::{DType, Tensor};
use m2::{
    CNN_BUFFERS as BUFFERS, CNN_FROZEN as FROZEN, CNN_KEYS as KEYS, STEPS, cnn,
    cnn_forward as forward, cnn_initial_state as initial_state, cnn_optimizer as optimizer,
};

/// `(rtol, atol)` of the comparisons: an element may differ by `rtol·|expected| + atol·m`, where
/// `m` is the largest magnitude of the expected tensor (gradients and optimizer states have
/// elements near zero whose errors come from the larger terms they are computed from). F64 is
/// the bound of the MLP's test; homura's errors are below 5e-15·m. In F32 they are below 3.1e-6·m
/// over the ten steps (the gradient of the second convolution's bias), as large as the distance
/// between PyTorch's own F32 and F64 runs (3.4e-6·m); `measure_m2_tolerances.py` reports both.
/// The bound leaves a factor of three.
fn tolerance(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F64 => (1e-10, 1e-12),
        DType::F32 => (1e-6, 1e-5),
        _ => unreachable!(),
    }
}

/// The largest magnitude of `t`, at least the smallest normal number.
fn scale(t: &Tensor) -> f64 {
    t.to(DType::F64)
        .to_vec::<f64>()
        .iter()
        .fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()))
}

/// Appends the largest errors of `actual` against `expected` (absolute, relative to nonzero
/// expected values, relative to the largest expected magnitude, and the fraction of the
/// allowance used) as a line of JSON to the file that `HOMURA_TOLERANCE_LOG` names, if it is
/// set.
fn log_measurement(case: &str, tensor: &str, actual: &Tensor, expected: &Tensor, tol: (f64, f64)) {
    let Ok(path) = std::env::var("HOMURA_TOLERANCE_LOG") else {
        return;
    };
    let a = actual.to(DType::F64).to_vec::<f64>();
    let e = expected.to(DType::F64).to_vec::<f64>();
    let m = scale(expected);
    let (mut abs, mut rel, mut used) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(&e) {
        let error = (x - y).abs();
        abs = abs.max(error);
        if *y != 0.0 {
            rel = rel.max(error / y.abs());
        }
        used = used.max(error / (tol.0 * y.abs() + tol.1 * m));
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("can't open the tolerance log");
    writeln!(
        file,
        r#"{{"case": "{case}", "tensor": "{tensor}", "abs": {abs:e}, "rel": {rel:e}, "norm": {:e}, "used": {used:e}}}"#,
        abs / m
    )
    .unwrap();
}

#[test]
fn cnn_training_matches_pytorch() {
    let golden = Golden::load("m2_cnn_training.safetensors");
    let data = Case::new(&golden, "data");
    for kind in ["sgd", "adamw"] {
        for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
            let name = format!("{kind}_{tag}");
            let c = Case::new(&golden, &name);
            let (rtol, atol) = tolerance(dtype);
            let check = |key: &str, t: &Tensor| {
                c.check_with(key, t, |a, e| {
                    assert_close_tol(a, e, rtol, atol * scale(e), &format!("{name}/{key}"));
                    log_measurement(&name, key, a, e, (rtol, atol));
                })
            };
            // The ReLU and the max pooling select the same elements as PyTorch's.
            let check_selection = |suffix: &str, pre: &Tensor, indices: &Tensor| {
                check(&format!("pre{suffix}"), pre);
                let positive = |t: &Tensor| t.greater(0.0).to_vec::<bool>();
                let expected = c.input(&format!("pre{suffix}"));
                assert_eq!(positive(pre), positive(&expected), "{name}: ReLU {suffix}");
                c.check(&format!("indices{suffix}"), indices);
            };

            let model = cnn();
            model.to(dtype);
            model.load_state_dict(&initial_state(&data, dtype)).unwrap();
            let params = model.named_parameters();
            params[1].1.requires_grad_(false);
            let keys: Vec<&str> = params.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, KEYS, "PyTorch's parameter order");
            let buffers: Vec<String> = model.named_buffers().into_iter().map(|(k, _)| k).collect();
            assert_eq!(buffers, BUFFERS);

            let mut opt = optimizer(kind, &c, &params);
            for t in 0..STEPS {
                opt.zero_grad();
                assert!(params.iter().all(|(_, p)| p.grad().is_none()));
                let x = data.input(&format!("x{t}")).to(dtype);
                let target = data.input(&format!("target{t}"));
                let (logits, pre, indices) = forward(&model, &x);
                check_selection(&t.to_string(), &pre, &indices);
                let loss = cross_entropy(&logits, &target, CrossEntropyOptions::default());
                check(&format!("loss{t}"), &loss);
                loss.backward();
                for (k, p) in &params {
                    match p.grad() {
                        Some(g) => check(&format!("grad{t}.{k}"), &g),
                        None => assert_eq!(k, FROZEN),
                    }
                }

                opt.step();
                for (k, p) in &params {
                    assert!(p.is_leaf() && p.grad_fn().is_none());
                    check(&format!("after{t}.{k}"), p);
                    let state = opt.state(p);
                    let mut names: Vec<String> = state
                        .iter()
                        .map(|(s, _)| format!("after{t}.{k}.{s}"))
                        .collect();
                    let mut expected: Vec<String> = golden
                        .names(&name)
                        .into_iter()
                        .filter(|n| n.starts_with(&format!("after{t}.{k}.")))
                        .collect();
                    names.sort();
                    expected.sort();
                    assert_eq!(names, expected, "{name}: the state of {k}");
                    for (s, v) in &state {
                        assert!(!v.requires_grad() && v.grad_fn().is_none());
                        check(&format!("after{t}.{k}.{s}"), v);
                    }
                }
                for (k, b) in model.named_buffers() {
                    assert!(!b.requires_grad());
                    check(&format!("after{t}.{k}"), &b);
                }
            }

            model.eval();
            let x = data.input("x_eval").to(dtype);
            let (out, pre, indices) = {
                let _no_grad = homura::no_grad();
                forward(&model, &x)
            };
            check_selection("_eval", &pre, &indices);
            check("out_eval", &out);
            // Sequential's forward computes the same, and evaluation passes don't count.
            let count = |m: &Sequential| m.state_dict().get(BUFFERS[2]).unwrap().item::<i64>();
            assert_eq!(count(&model), STEPS as i64);
            assert_close_tol(&model.forward(&x), &out, 0.0, 0.0, "Sequential::forward");
            assert_eq!(count(&model), STEPS as i64);
            c.assert_all_used();
        }
    }
    data.assert_all_used();
}
