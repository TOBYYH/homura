//! M4 step 11 (M4.10 items 3, 4 and 6): optimizers and checkpoints with ROCm tensors. The
//! optimizers' steps on the GPU equal the CPU's bit for bit, their state dicts go from the GPU
//! through a `.pt` file to a CPU optimizer and back, and saving ROCm tensors writes the same
//! `.pt` and safetensors files as saving the same values from the CPU. `files_for_python` writes
//! `target/tmp/rocm_pt_written/` for `tools/golden/check_m3_pt_written.py --require-rocm`.
//! Needs a ROCm GPU; built only with the `rocm` feature.
#![cfg(feature = "rocm")]

use std::fs;
use std::path::Path;

use homura::io::{self, Dict, Value};
use homura::nn::{Module, Parameter, StateDict};
use homura::optim::{Adam, AdamW, Optimizer, OptimizerStateDict, Sgd};
use homura::{DType, Device, Tensor};

const GPU: Device = Device::Rocm(0);

/// Deterministic values with a spread of magnitudes and signs, exact in every float dtype.
fn values(shape: &[usize], seed: usize) -> Vec<f32> {
    let n: usize = shape.iter().product();
    (0..n)
        .map(|i| ((i * 37 + seed * 11) % 101) as f32 / 16.0 - 3.0)
        .collect()
}

fn param(shape: &[usize], seed: usize, device: Device) -> Parameter {
    Parameter::new(Tensor::from_vec(values(shape, seed), shape.to_vec()).to(device))
}

const SHAPES: [&[usize]; 3] = [&[3, 4], &[5], &[2, 3, 3, 3]];

fn params(device: Device) -> Vec<Parameter> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(i, s)| param(s, i, device))
        .collect()
}

/// The same gradient on every device for step `t`; one parameter skips every third step.
fn set_grads(ps: &[Parameter], t: usize) {
    for (i, p) in ps.iter().enumerate() {
        if i == 1 && t % 3 == 2 {
            p.set_grad(None);
            continue;
        }
        let g = Tensor::from_vec(values(&p.shape(), 7 * t + i), p.shape()).to(p.device());
        p.set_grad(Some(g));
    }
}

fn bits(t: &Tensor) -> Vec<u64> {
    t.detach()
        .to((DType::F64, Device::Cpu))
        .to_vec::<f64>()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn assert_same_params(a: &[Parameter], b: &[Parameter], what: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(bits(x), bits(y), "{what}: parameter {i}");
    }
}

fn optimizer(kind: &str, ps: Vec<Parameter>) -> Box<dyn Optimizer> {
    match kind {
        "sgd" => Box::new(
            Sgd::new(ps, 0.05)
                .momentum(0.9)
                .nesterov(true)
                .weight_decay(0.01),
        ),
        "adam" => Box::new(Adam::new(ps, 0.01).amsgrad(true).weight_decay(0.02)),
        "adamw" => Box::new(AdamW::new(ps, 0.01).weight_decay(0.1)),
        _ => unreachable!("{kind}"),
    }
}

fn steps(opt: &mut dyn Optimizer, ps: &[Parameter], range: std::ops::Range<usize>) {
    for t in range {
        set_grads(ps, t);
        opt.step();
    }
}

/// The state tensors of a state dict with their names: `step` on the CPU, the others where
/// `device` says.
fn check_state_devices(sd: &OptimizerStateDict, device: Device, what: &str) {
    assert!(!sd.state.is_empty(), "{what}: no state");
    for (index, entries) in &sd.state {
        for (name, value) in entries {
            let Value::Tensor(t) = value else { continue };
            let expected = if name == "step" { Device::Cpu } else { device };
            assert_eq!(t.device(), expected, "{what}: state {index} {name}");
        }
    }
}

fn through_a_file(sd: &OptimizerStateDict) -> OptimizerStateDict {
    let bytes = io::save_value_to_bytes(&Value::from(sd)).unwrap();
    OptimizerStateDict::try_from(&io::load_value_from_bytes(&bytes).unwrap()).unwrap()
}

/// Ten steps on the GPU equal ten on the CPU; the GPU's state dict saves to the same file as the
/// CPU's, goes through it to a CPU optimizer, and both continue equally; a CPU state dict loads
/// into a GPU optimizer with the moments on the GPU and the step counts on the CPU.
#[test]
fn optimizers_match_the_cpu_and_move_their_state_through_files() {
    for kind in ["sgd", "adam", "adamw"] {
        let (cpu, gpu) = (params(Device::Cpu), params(GPU));
        let mut on_cpu = optimizer(kind, cpu.clone());
        let mut on_gpu = optimizer(kind, gpu.clone());
        for t in 0..10 {
            set_grads(&cpu, t);
            set_grads(&gpu, t);
            on_cpu.step();
            on_gpu.step();
            assert_same_params(&gpu, &cpu, &format!("{kind} step {t}"));
        }
        let (sd_cpu, sd_gpu) = (on_cpu.state_dict(), on_gpu.state_dict());
        check_state_devices(&sd_gpu, GPU, kind);
        check_state_devices(&sd_cpu, Device::Cpu, kind);
        assert_eq!(
            io::save_value_to_bytes(&Value::from(&sd_gpu)).unwrap(),
            io::save_value_to_bytes(&Value::from(&sd_cpu)).unwrap(),
            "{kind}: the GPU's state dict saves to another file"
        );

        // GPU -> file -> a CPU optimizer of copies of the parameters.
        let copies: Vec<Parameter> = gpu
            .iter()
            .map(|p| Parameter::new(p.detach().to(Device::Cpu)))
            .collect();
        let mut resumed = optimizer(kind, copies.clone());
        resumed.load_state_dict(&through_a_file(&sd_gpu)).unwrap();
        check_state_devices(&resumed.state_dict(), Device::Cpu, kind);
        steps(&mut *on_gpu, &gpu, 10..15);
        steps(&mut *resumed, &copies, 10..15);
        assert_same_params(&gpu, &copies, &format!("{kind} resumed on the CPU"));

        // CPU -> a GPU optimizer.
        let uploaded: Vec<Parameter> = copies
            .iter()
            .map(|p| Parameter::new(p.detach().to(GPU)))
            .collect();
        let mut back = optimizer(kind, uploaded.clone());
        back.load_state_dict(&through_a_file(&resumed.state_dict()))
            .unwrap();
        check_state_devices(&back.state_dict(), GPU, kind);
        steps(&mut *back, &uploaded, 15..20);
        steps(&mut *resumed, &copies, 15..20);
        assert_same_params(&uploaded, &copies, &format!("{kind} resumed on the GPU"));
    }
}

/// State made for CPU parameters doesn't follow `Module::to`: the next step panics before
/// updating anything, as PyTorch's does with tensors on two devices.
#[test]
fn state_left_behind_by_module_to_is_refused() {
    let ps = params(Device::Cpu);
    let mut opt = Adam::new(ps.clone(), 0.01);
    steps(&mut opt, &ps, 0..1);
    ps.to(GPU);
    let before: Vec<Vec<u64>> = ps.iter().map(|p| bits(p)).collect();
    set_grads(&ps, 1);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| opt.step()));
    let message = match failed {
        Err(e) => e.downcast_ref::<String>().cloned().unwrap_or_default(),
        Ok(()) => panic!("the step ran with the state on the CPU"),
    };
    assert!(message.contains("device"), "{message}");
    assert_eq!(ps.iter().map(|p| bits(p)).collect::<Vec<_>>(), before);
}

/// A value with every kind of tensor saving handles: views of one storage (a transpose, a slice
/// with an offset), each dtype, an empty tensor, `requires_grad`, nesting, all on `device`.
fn value(device: Device) -> Value {
    let base = Tensor::from_vec(values(&[4, 5], 3), [4, 5]).to(device);
    let p = Tensor::from_vec(values(&[3], 4), [3]).to(device);
    p.requires_grad_(true);
    let mut inner = Dict::new_ordered();
    inner.insert("slice", base.narrow(0, 1, 2));
    inner.insert("half", base.to(DType::F16));
    inner.insert("bf16", base.to(DType::BF16).transpose(0, 1));
    let mut top = Dict::new();
    top.insert("base", base.clone());
    top.insert("t", base.transpose(0, 1));
    top.insert("f64", base.to(DType::F64).narrow(1, 2, 3));
    top.insert("i64", homura::arange_with(6, device).reshape([2, 3]));
    top.insert("bool", base.greater(0.0));
    top.insert("empty", homura::zeros_with([0, 3], device));
    top.insert("param", p);
    top.insert("nested", Value::list([Value::Dict(inner), Value::Int(5)]));
    Value::Dict(top)
}

fn state_dict(device: Device) -> StateDict {
    let base = Tensor::from_vec(values(&[6, 2], 5), [6, 2]).to(device);
    [
        ("w", base.clone()),
        ("w_t", base.transpose(0, 1)),
        ("rows", base.narrow(0, 2, 3)),
        ("count", homura::full_with([], 7, (DType::I64, device))),
        ("h", base.to(DType::F16)),
    ]
    .into_iter()
    .collect()
}

/// Saving ROCm tensors copies them to the host and writes the bytes that saving the same
/// values from the CPU writes: `.pt` values and state dicts (storage locations "cpu", one record
/// per shared storage) and safetensors files; meta tensors are still refused.
#[test]
fn saving_rocm_tensors_writes_the_cpus_files() {
    // The saved tensors are on the GPU, so saving reads ROCm storage.
    let Value::Dict(top) = value(GPU) else {
        panic!("a dict")
    };
    let Some(Value::Tensor(base)) = top.get("base") else {
        panic!("a tensor")
    };
    assert_eq!(base.device(), GPU);
    for (k, t) in state_dict(GPU).iter() {
        assert_eq!(t.device(), GPU, "{k}");
    }
    assert_eq!(
        io::save_value_to_bytes(&value(GPU)).unwrap(),
        io::save_value_to_bytes(&value(Device::Cpu)).unwrap()
    );
    let (gpu, cpu) = (state_dict(GPU), state_dict(Device::Cpu));
    assert_eq!(
        io::save_value_to_bytes(&Value::from(&gpu)).unwrap(),
        io::save_value_to_bytes(&Value::from(&cpu)).unwrap()
    );
    assert_eq!(
        io::save_safetensors_to_bytes(gpu.iter()).unwrap(),
        io::save_safetensors_to_bytes(cpu.iter()).unwrap()
    );
    // Loaded back: CPU tensors with the values.
    let loaded =
        homura::io::load_value_from_bytes(&io::save_value_to_bytes(&Value::from(&gpu)).unwrap())
            .unwrap();
    let loaded = StateDict::try_from(&loaded).unwrap();
    for (k, t) in loaded.iter() {
        assert_eq!(t.device(), Device::Cpu, "{k}");
        assert_eq!(bits(t), bits(gpu.get(k).unwrap()), "{k}");
    }
    let meta = homura::zeros_with([2], Device::Meta);
    assert!(io::save_value_to_bytes(&Value::Tensor(meta.clone())).is_err());
    assert!(io::save_safetensors_to_bytes([("m", &meta)]).is_err());
}

/// Writes `target/tmp/rocm_pt_written/`: for each of `value`, `state_dict` (`.pt`, through
/// `homura::save`), `state_dict.safetensors` and `optimizer` (an Adam state dict after three
/// steps), the file saved from the GPU and the same values saved from the CPU (`_cpu`).
#[test]
fn files_for_python() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("rocm_pt_written");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for (device, suffix) in [(GPU, ""), (Device::Cpu, "_cpu")] {
        io::save_value(&value(device), dir.join(format!("value{suffix}.pt"))).unwrap();
        let sd = state_dict(device);
        homura::save(&sd, dir.join(format!("state_dict{suffix}.pt"))).unwrap();
        io::save_safetensors(
            sd.iter(),
            dir.join(format!("state_dict{suffix}.safetensors")),
        )
        .unwrap();
        let ps = params(device);
        let mut opt = Adam::new(ps.clone(), 0.01).amsgrad(true);
        steps(&mut opt, &ps, 0..3);
        io::save_value(
            &Value::from(&opt.state_dict()),
            dir.join(format!("optimizer{suffix}.pt")),
        )
        .unwrap();
    }
    for name in [
        "value.pt",
        "state_dict.pt",
        "state_dict.safetensors",
        "optimizer.pt",
    ] {
        let cpu_name = name.replacen('.', "_cpu.", 1);
        assert_eq!(
            fs::read(dir.join(name)).unwrap(),
            fs::read(dir.join(&cpu_name)).unwrap(),
            "{name}"
        );
    }
}
