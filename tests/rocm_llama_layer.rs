//! M4 step 12 (M4.11 item 3, M4.15 item 13): the Llama decoder layer of M0 / M1
//! (`tests/llama_layer.rs`) on a ROCm GPU against the same layer on the CPU: the forward pass
//! (the attention residual and the output) and a backward pass from both outputs (the gradients
//! of the input and of every weight, and the retained gradients of the attention residual and
//! the probabilities), in F64 and F32. The bounds are those of the plan (`review/M4.md` step 12
//! plan, section 2). With `HOMURA_TOLERANCE_LOG` set, the errors against the CPU and, in F32,
//! against PyTorch's values are written there.
#![cfg(feature = "rocm")]

#[path = "common/acceptance.rs"]
mod acceptance;
mod common;
#[path = "../src/autograd/test_support/llama.rs"]
mod llama;
#[path = "common/rocm.rs"]
mod rocm;

use acceptance::{check_gpu, log_reference};
use common::Golden;
use homura::autograd::{self, BackwardOptions};
use homura::{DType, Device, Tensor};
use llama::{Forward, Layer, WEIGHT_NAMES};
use rocm::GPU;

/// `(rtol, atol)` of the GPU against the CPU (M4.11 item 3: the initial values; the upper limits
/// are `(1e-4, 1e-5)` in F32). F64 accumulates in F64 on both devices; its exponentials come
/// from the device library, a few ulps from the CPU's.
fn tolerance(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F64 => (1e-10, 1e-12),
        DType::F32 => (1e-5, 1e-6),
        _ => unreachable!(),
    }
}

/// `t` on `options` as a new leaf that requires grad.
fn leaf(t: &Tensor, dtype: DType, device: Device) -> Tensor {
    let t = t.to((dtype, device)).detach();
    t.requires_grad_(true);
    t
}

/// The layer of the golden file and its input on `device`, the forward pass and the backward
/// pass from both outputs with the golden file's upstream gradients.
fn run(g: &Golden, grads: &Golden, dtype: DType, device: Device) -> (Layer, Tensor, Forward) {
    let layer = Layer::from_fn(|name| g.get(&format!("layer.{name}.weight")))
        .map(|w| leaf(w, dtype, device));
    let x = leaf(&g.get("input"), dtype, device);
    let f = layer.forward(&x);
    f.h.retain_grad();
    f.probs.retain_grad();
    let upstream = |key: &str| grads.get(key).to((dtype, device));
    autograd::backward(
        &[&f.h, &f.out],
        &[
            Some(&upstream("grad_output.attention_residual")),
            Some(&upstream("grad_output.output")),
        ],
        BackwardOptions::default(),
    );
    (layer, x, f)
}

#[test]
fn llama_decoder_layer_on_rocm_matches_the_cpu() {
    let g = Golden::load("llama_layer.safetensors");
    let grads = Golden::load("llama_layer_grads.safetensors");
    for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
        let case = format!("llama_{tag}");
        let tol = tolerance(dtype);
        let (cpu_layer, cpu_x, cpu) = run(&g, &grads, dtype, Device::Cpu);
        let (gpu_layer, gpu_x, gpu) = run(&g, &grads, dtype, GPU);
        let check = |tensor: &str, gpu: &Tensor, cpu: &Tensor, reference: Option<Tensor>| {
            check_gpu(GPU, gpu, cpu, tol, &case, tensor);
            if let (DType::F32, Some(r)) = (dtype, reference) {
                log_reference(gpu, &r, &case, tensor);
            }
        };

        check(
            "attention residual",
            &gpu.h,
            &cpu.h,
            Some(g.get("attention_residual")),
        );
        check("output", &gpu.out, &cpu.out, Some(g.get("output")));
        check("probabilities", &gpu.probs, &cpu.probs, None);
        let grad = |t: &Tensor| t.grad().expect("a gradient");
        check(
            "grad.input",
            &grad(&gpu_x),
            &grad(&cpu_x),
            Some(grads.get("grad.input")),
        );
        for ((name, gw), cw) in WEIGHT_NAMES
            .iter()
            .zip(gpu_layer.weights())
            .zip(cpu_layer.weights())
        {
            let key = format!("grad.layer.{name}.weight");
            check(&key, &grad(gw), &grad(cw), Some(grads.get(&key)));
        }
        check(
            "retained.attention_residual",
            &grad(&gpu.h),
            &grad(&cpu.h),
            Some(grads.get("retained.attention_residual")),
        );
        check(
            "retained.probs",
            &grad(&gpu.probs),
            &grad(&cpu.probs),
            Some(grads.get("retained.probs")),
        );
    }
}
