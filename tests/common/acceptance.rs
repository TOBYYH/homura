//! The comparison of the M4 end-to-end acceptance tests (M4.11): a result computed on the GPU
//! against the same computation on the CPU, `|gpu - cpu| <= rtol·|cpu| + atol·m`, where `m` is
//! the largest magnitude of the CPU tensor's finite elements (at least the smallest normal
//! number). Gradients and optimizer states have elements near zero whose errors come from the
//! larger terms they are computed from, so `atol` scales with the tensor. NaNs and infinities
//! must be in the same places with the same signs; the bound and the logged errors cover the
//! finite elements.
//!
//! With `HOMURA_TOLERANCE_LOG` set, every comparison appends its largest errors as a line of
//! JSON to that file, and so does [`log_reference`] for the GPU against PyTorch's values (which
//! has no bound).
//!
//! Include it with `#[path = "common/acceptance.rs"] mod acceptance;` next to
//! `common/rocm.rs`.

#![allow(dead_code)]

use std::io::Write;

use homura::{DType, Device, Tensor};

/// The largest magnitude of the finite `values`, at least the smallest normal number.
fn scale(values: &[f64]) -> f64 {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()))
}

fn host_f64(t: &Tensor) -> Vec<f64> {
    t.to((DType::F64, Device::Cpu)).to_vec::<f64>()
}

/// The largest absolute error, the largest error relative to `m`, and the largest fraction of
/// the allowance `rtol·|e| + atol·m` used, over the elements where `e` is finite. An infinite
/// `a` there gives infinite errors.
fn errors(a: &[f64], e: &[f64], tol: (f64, f64)) -> (f64, f64, f64) {
    let m = scale(e);
    let (mut abs, mut used) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(e) {
        if !y.is_finite() {
            continue;
        }
        let error = if x.is_nan() {
            f64::INFINITY
        } else {
            (x - y).abs()
        };
        abs = abs.max(error);
        used = used.max(error / (tol.0 * y.abs() + tol.1 * m));
    }
    (abs, abs / m, used)
}

/// The line of JSON that the log gets for one comparison.
pub fn log_line(
    case: &str,
    tensor: &str,
    kind: &str,
    abs: f64,
    norm: f64,
    used: Option<f64>,
) -> String {
    // JSON has no infinities or NaNs: a non-finite value is written as `null`.
    let number = |v: f64| {
        if v.is_finite() {
            format!("{v:e}")
        } else {
            "null".to_string()
        }
    };
    let (abs, norm, used) = (
        number(abs),
        number(norm),
        used.map_or("null".to_string(), number),
    );
    format!(
        r#"{{"case": "{case}", "tensor": "{tensor}", "kind": "{kind}", "abs": {abs}, "norm": {norm}, "used": {used}}}"#
    )
}

fn log(case: &str, tensor: &str, kind: &str, abs: f64, norm: f64, used: Option<f64>) {
    let Ok(path) = std::env::var("HOMURA_TOLERANCE_LOG") else {
        return;
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("can't open the tolerance log");
    writeln!(file, "{}", log_line(case, tensor, kind, abs, norm, used)).unwrap();
}

/// Asserts that `gpu` is on `device`, `cpu` on the CPU, both of the same shape and dtype, and
/// that they agree within `tol = (rtol, atol)` as described in the module documentation: NaNs in
/// the same places, infinities in the same places with the same signs, integers and bools
/// exactly. Returns the largest fraction of the allowance used (0 for integers).
#[track_caller]
pub fn check_gpu(
    device: Device,
    gpu: &Tensor,
    cpu: &Tensor,
    tol: (f64, f64),
    case: &str,
    tensor: &str,
) -> f64 {
    let what = format!("{case}/{tensor}");
    assert_eq!(gpu.device(), device, "{what}: the GPU result's device");
    assert_eq!(cpu.device(), Device::Cpu, "{what}: the CPU result's device");
    assert_eq!(gpu.shape(), cpu.shape(), "{what}: shape");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}: dtype");
    if !cpu.dtype().is_floating_point() {
        let exact = |t: &Tensor| t.to((DType::I64, Device::Cpu)).to_vec::<i64>();
        assert_eq!(exact(gpu), exact(cpu), "{what}: integer values");
        log(case, tensor, "gpu-cpu", 0.0, 0.0, Some(0.0));
        return 0.0;
    }
    let (a, e) = (host_f64(gpu), host_f64(cpu));
    let m = scale(&e);
    for (i, (&x, &y)) in a.iter().zip(&e).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            // NaN in both, or the same infinity.
            assert!(
                (x.is_nan() && y.is_nan()) || x == y,
                "{what}: element {i}: gpu {x:e}, cpu {y:e}"
            );
            continue;
        }
        let bound = tol.0 * y.abs() + tol.1 * m;
        assert!(
            (x - y).abs() <= bound,
            "{what}: element {i}: gpu {x:e}, cpu {y:e}, error {:e} > {bound:e} (rtol {:e}, atol \
             {:e}·{m:e})",
            (x - y).abs(),
            tol.0,
            tol.1
        );
    }
    let (abs, norm, used) = errors(&a, &e, tol);
    log(case, tensor, "gpu-cpu", abs, norm, Some(used));
    used
}

/// Logs the largest errors of `gpu` against PyTorch's `reference` (no bound).
pub fn log_reference(gpu: &Tensor, reference: &Tensor, case: &str, tensor: &str) {
    if std::env::var_os("HOMURA_TOLERANCE_LOG").is_none() || !reference.is_floating_point() {
        return;
    }
    let (a, e) = (host_f64(gpu), host_f64(reference));
    let (abs, norm, _) = errors(&a, &e, (1.0, 1.0));
    log(case, tensor, "gpu-pytorch", abs, norm, None);
}
