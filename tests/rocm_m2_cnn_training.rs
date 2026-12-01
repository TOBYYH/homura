//! M4 step 12 (M4.11 item 1): the small CNN training of M2 step 9b
//! (`tests/m2_cnn_training.rs`: Conv2d, BatchNorm2d, ReLU, MaxPool2d, AdaptiveAvgPool2d,
//! Linear, cross_entropy) on a ROCm GPU against the same training on the CPU. Both start from
//! the golden file's weights and buffers and get the same data; after every one of the ten steps
//! the batch norm output, the max pooling indices, the loss, every gradient, every parameter, the
//! optimizer state and the batch norm buffers must agree within the bounds of the plan
//! (`review/M4.md` step 12 plan, section 2, decision 12-1), and so must an evaluation pass at
//! the end. With `HOMURA_TOLERANCE_LOG` set, the errors against the CPU and against PyTorch's
//! values are written there.
#![cfg(feature = "rocm")]

#[path = "common/acceptance.rs"]
mod acceptance;
mod common;
#[path = "common/m2.rs"]
mod m2;
#[path = "common/rocm.rs"]
mod rocm;

use acceptance::{check_gpu, log_reference};
use common::{Case, Golden};
use homura::nn::functional::{CrossEntropyOptions, cross_entropy};
use homura::nn::{Module, Sequential};
use homura::{DType, Device, Tensor};
use m2::{
    CNN_BUFFERS, CNN_FROZEN, CNN_KEYS, STEPS, cnn, cnn_forward, cnn_initial_state, cnn_optimizer,
};
use rocm::GPU;

/// `(rtol, atol)` of the GPU against the CPU. F32: decision 12-1, initial values `(1e-5, 1e-5)`
/// with upper limits `(1e-4, 1e-4)`; the CPU's own distance to PyTorch is 3.1e-6·m and PyTorch's
/// F32 run is 3.4e-6·m from its F64 run, and the GPU sums the convolutions and the batch norm
/// statistics in another order still. F64 accumulates in F64 on both devices.
fn tolerance(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F64 => (1e-10, 1e-12),
        DType::F32 => (1e-5, 1e-5),
        _ => unreachable!(),
    }
}

/// The model of a case on `device`, with the golden file's initial weights and buffers, and the
/// first convolution's bias frozen as in `m2_cnn_training.rs`.
fn model(data: &Case, dtype: DType, device: Device) -> Sequential {
    let model = cnn();
    model.to(dtype);
    model
        .load_state_dict(&cnn_initial_state(data, dtype))
        .unwrap();
    model.to(device);
    model.named_parameters()[1].1.requires_grad_(false);
    model
}

/// The names of an optimizer state.
fn names(state: &[(&'static str, Tensor)]) -> Vec<&'static str> {
    state.iter().map(|(n, _)| *n).collect()
}

#[test]
fn cnn_training_on_rocm_matches_the_cpu() {
    let golden = Golden::load("m2_cnn_training.safetensors");
    let data = Case::new(&golden, "data");
    for kind in ["sgd", "adamw"] {
        for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
            let name = format!("{kind}_{tag}");
            let c = Case::new(&golden, &name);
            let label = format!("cnn/{name}");
            let tol = tolerance(dtype);
            let check = |key: &str, gpu: &Tensor, cpu: &Tensor| {
                check_gpu(GPU, gpu, cpu, tol, &label, key);
                log_reference(gpu, &golden.get(&format!("{name}/{key}")), &label, key);
            };
            // The batch norm outputs agree, and the ReLU and the max pooling select the same
            // elements.
            let check_selection = |suffix: &str, gpu: &(Tensor, Tensor), cpu: &(Tensor, Tensor)| {
                check(&format!("pre{suffix}"), &gpu.0, &cpu.0);
                let positive = |t: &Tensor| t.greater(0.0).to(Device::Cpu).to_vec::<bool>();
                assert_eq!(positive(&gpu.0), positive(&cpu.0), "{name}: ReLU {suffix}");
                check(&format!("indices{suffix}"), &gpu.1, &cpu.1);
            };

            let (cpu, gpu) = (model(&data, dtype, Device::Cpu), model(&data, dtype, GPU));
            let (cpu_params, gpu_params) = (cpu.named_parameters(), gpu.named_parameters());
            let keys: Vec<&str> = gpu_params.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, CNN_KEYS);
            let buffers: Vec<String> = gpu.named_buffers().into_iter().map(|(k, _)| k).collect();
            assert_eq!(buffers, CNN_BUFFERS);
            for (k, t) in gpu.state_dict() {
                assert_eq!(t.device(), GPU, "{name}: {k}");
            }
            let mut cpu_opt = cnn_optimizer(kind, &c, &cpu_params);
            let mut gpu_opt = cnn_optimizer(kind, &c, &gpu_params);

            for t in 0..STEPS {
                cpu_opt.zero_grad();
                gpu_opt.zero_grad();
                let x = data.input(&format!("x{t}")).to(dtype);
                let target = data.input(&format!("target{t}"));
                let (cpu_logits, cpu_pre, cpu_indices) = cnn_forward(&cpu, &x);
                let (gpu_logits, gpu_pre, gpu_indices) = cnn_forward(&gpu, &x.to(GPU));
                check_selection(
                    &t.to_string(),
                    &(gpu_pre, gpu_indices),
                    &(cpu_pre, cpu_indices),
                );
                let cpu_loss = cross_entropy(&cpu_logits, &target, CrossEntropyOptions::default());
                let gpu_loss =
                    cross_entropy(&gpu_logits, &target.to(GPU), CrossEntropyOptions::default());
                check(&format!("loss{t}"), &gpu_loss, &cpu_loss);
                cpu_loss.backward();
                gpu_loss.backward();
                for ((k, cp), (_, gp)) in cpu_params.iter().zip(&gpu_params) {
                    match (gp.grad(), cp.grad()) {
                        (Some(g), Some(c)) => check(&format!("grad{t}.{k}"), &g, &c),
                        (None, None) => assert_eq!(k, CNN_FROZEN),
                        _ => panic!("{name}: grad{t}.{k} exists on one device only"),
                    }
                }

                cpu_opt.step();
                gpu_opt.step();
                for ((k, cp), (_, gp)) in cpu_params.iter().zip(&gpu_params) {
                    check(&format!("after{t}.{k}"), gp, cp);
                    let (cs, gs) = (cpu_opt.state(cp), gpu_opt.state(gp));
                    assert_eq!(names(&gs), names(&cs), "{name}: the state of {k}");
                    for ((s, cv), (_, gv)) in cs.iter().zip(&gs) {
                        let key = format!("after{t}.{k}.{s}");
                        if *s == "step" {
                            // The step count stays on the CPU, as in PyTorch without
                            // `capturable`.
                            check_gpu(Device::Cpu, gv, cv, (0.0, 0.0), &label, &key);
                        } else {
                            check(&key, gv, cv);
                        }
                    }
                }
                for ((k, cb), (_, gb)) in cpu.named_buffers().iter().zip(gpu.named_buffers()) {
                    check(&format!("after{t}.{k}"), &gb, cb);
                }
            }

            cpu.eval();
            gpu.eval();
            let x = data.input("x_eval").to(dtype);
            let _no_grad = homura::no_grad();
            let (cpu_out, cpu_pre, cpu_indices) = cnn_forward(&cpu, &x);
            let (gpu_out, gpu_pre, gpu_indices) = cnn_forward(&gpu, &x.to(GPU));
            check_selection("_eval", &(gpu_pre, gpu_indices), &(cpu_pre, cpu_indices));
            check("out_eval", &gpu_out, &cpu_out);
        }
    }
}
