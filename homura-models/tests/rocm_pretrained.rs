//! M4 step 11 (M4.10 item 5, D30): `PretrainedOptions::device` loads the small repositories of
//! tests/golden/repos onto a ROCm GPU. The parameters and buffers equal the CPU's bit for bit
//! (also converted to F16 on the way), from safetensors and from PyTorch's format, and the GPU's
//! logits agree with the CPU's. Needs a ROCm GPU; built only with the `rocm` feature.
#![cfg(feature = "rocm")]

use std::error::Error as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use homura::nn::Module;
use homura::{DType, Device, Tensor};
use homura_models::hub::{Repo, WeightFormat};
use homura_models::pretrained::{FromPretrained, LoadedModel, PretrainedError, PretrainedOptions};
use homura_models::resnet::ResNetForImageClassification;

unsafe extern "C" {
    /// The ROCm layer's testing hook: the calling thread's next `n` data operations fail, out of
    /// memory if `out_of_memory` is nonzero (csrc/homura_rocm.h).
    fn hmr_test_fail_data(n: i32, out_of_memory: i32);
}

/// Serializes tests in this binary so GPU `memory_stats().allocated` checks are deterministic.
static GPU_LOCK: Mutex<()> = Mutex::new(());

const GPU: Device = Device::Rocm(0);
const REPOS: [&str; 4] = [
    "basic",
    "basic_no_labels",
    "bottleneck",
    "bottleneck_downsample",
];

fn golden(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(path)
}

fn load_with_info(
    repo: &str,
    options: PretrainedOptions,
) -> LoadedModel<ResNetForImageClassification> {
    let repo = Repo::local(golden(&format!("repos/{repo}"))).unwrap();
    ResNetForImageClassification::from_pretrained_with_info(&repo, options).unwrap()
}

fn load(repo: &str, options: PretrainedOptions) -> ResNetForImageClassification {
    load_with_info(repo, options).model
}

fn bits(t: &Tensor) -> Vec<u8> {
    let c = t.detach().to(Device::Cpu).contiguous();
    let mut out = vec![];
    match c.dtype() {
        DType::I64 => {
            for v in c.to_vec::<i64>() {
                out.extend(v.to_le_bytes());
            }
        }
        _ => {
            for v in c.to((DType::F64, Device::Cpu)).to_vec::<f64>() {
                out.extend(v.to_bits().to_le_bytes());
            }
        }
    }
    out
}

/// Every parameter and buffer of `found` is on `device` and equals `expected`'s, with the same
/// dtype.
fn assert_same_model(
    found: &ResNetForImageClassification,
    expected: &ResNetForImageClassification,
    device: Device,
    what: &str,
) {
    let (found, expected) = (found.state_dict(), expected.state_dict());
    assert_eq!(found.len(), expected.len(), "{what}");
    for (k, t) in found.iter() {
        let e = expected.get(k).unwrap();
        assert_eq!(t.device(), device, "{what} {k}");
        assert_eq!(t.dtype(), e.dtype(), "{what} {k}");
        assert_eq!(bits(t), bits(e), "{what} {k}");
    }
}

#[test]
fn models_load_onto_the_gpu() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let x = homura::load(golden("resnet/inputs.safetensors"))
        .unwrap()
        .get("pixel_values")
        .unwrap()
        .clone();
    for repo in REPOS {
        let cpu = load(repo, PretrainedOptions::default());
        let gpu_loaded = load_with_info(repo, PretrainedOptions::default().device(GPU));
        assert!(!gpu_loaded.report.converted, "{repo}: device only");
        let gpu = gpu_loaded.model;
        assert_same_model(&gpu, &cpu, GPU, repo);
        // Non-persistent buffers and every other tensor `Module::to` moves.
        for t in gpu.buffers() {
            assert_eq!(t.device(), GPU, "{repo}: a buffer");
        }

        // Converted on the host and uploaded at once: the same as converting the CPU's model.
        let half_loaded = load_with_info(
            repo,
            PretrainedOptions::default().dtype(DType::F16).device(GPU),
        );
        assert!(half_loaded.report.converted, "{repo}: F16");
        let half = half_loaded.model;
        let reference = load(repo, PretrainedOptions::default());
        reference.to((DType::F16, GPU));
        assert_same_model(&half, &reference, GPU, &format!("{repo} F16"));

        // Inference on the GPU: the CPU's top-1, and logits within the end-to-end bound of
        // M4.11 item 2 (initial value 1e-4 of the largest logit).
        let (found, expected) = homura::with_no_grad(|| (gpu.forward(&x.to(GPU)), cpu.forward(&x)));
        assert_eq!(found.device(), GPU);
        let found = found.to((DType::F64, Device::Cpu));
        let expected = expected.to(DType::F64);
        let scale = expected.abs().max().item::<f64>();
        let error = (&found - &expected).abs().max().item::<f64>() / scale;
        println!("{repo}: logits error {error:e}");
        assert!(error <= 1e-4, "{repo}: logits error {error:e}");
        assert_eq!(
            found.argmax_dim(1, false).to_vec::<i64>(),
            expected.argmax_dim(1, false).to_vec::<i64>(),
            "{repo}: top-1"
        );
    }

    // Memory-mapped loading with a target device uploads from the mapped pages and releases them.
    let basic_repo = Repo::local(golden("repos/basic")).unwrap();
    let cpu = load("basic", PretrainedOptions::default());
    // SAFETY: the golden fixture files aren't modified while the tests run.
    let mapped = unsafe {
        ResNetForImageClassification::from_pretrained_mmap(
            &basic_repo,
            PretrainedOptions::default().device(GPU),
        )
    }
    .unwrap();
    assert!(!mapped.report.converted);
    assert_same_model(&mapped.model, &cpu, GPU, "basic mmap");
}

/// Without a device, nothing moves; explicit `Device::Cpu` matches the default; `Device::Meta`
/// drops the data like `Module::to`.
/// PyTorch's format (`pytorch_model.bin`, read by `io::pt`) loads onto the GPU too: the
/// repositories have both files and the default prefers safetensors (the device migration
/// table's `pt::read` row, M4 step 12).
#[test]
fn pytorch_files_load_onto_the_gpu() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for repo in REPOS {
        for dtype in [None, Some(DType::F16)] {
            let mut options = PretrainedOptions::default()
                .format(WeightFormat::PyTorch)
                .device(GPU);
            if let Some(dtype) = dtype {
                options = options.dtype(dtype);
            }
            let loaded = load_with_info(repo, options);
            assert_eq!(
                loaded.report.weights.format,
                WeightFormat::PyTorch,
                "{repo}"
            );
            let reference = load(repo, PretrainedOptions::default());
            match dtype {
                Some(dtype) => reference.to((dtype, GPU)),
                None => reference.to(GPU),
            }
            assert_same_model(&loaded.model, &reference, GPU, &format!("{repo} {dtype:?}"));
        }
    }
}

#[test]
fn the_device_is_optional() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cpu = load("basic", PretrainedOptions::default());
    let same = load("basic", PretrainedOptions::default().device(Device::Cpu));
    assert_same_model(&same, &cpu, Device::Cpu, "basic on the CPU");
    let cpu_half = load("basic", PretrainedOptions::default().dtype(DType::F16));
    let same_half = load(
        "basic",
        PretrainedOptions::default()
            .dtype(DType::F16)
            .device(Device::Cpu),
    );
    assert_same_model(&same_half, &cpu_half, Device::Cpu, "basic F16 on the CPU");
    let meta = load("basic", PretrainedOptions::default().device(Device::Meta));
    for (k, t) in meta.state_dict().iter() {
        assert_eq!(t.device(), Device::Meta, "{k}");
    }
}

/// A GPU running out of memory while moving weights returns `PretrainedError::OutOfMemory` with
/// the device, requested bytes, Display and source, leaks no device memory, and a retry succeeds.
#[test]
fn out_of_memory_is_returned() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let repo = Repo::local(golden("repos/basic")).unwrap();
    let before = GPU.memory_stats().allocated;
    for options in [
        PretrainedOptions::default().device(GPU),
        PretrainedOptions::default().dtype(DType::F16).device(GPU),
    ] {
        // SAFETY: a testing hook without preconditions.
        unsafe { hmr_test_fail_data(1, 1) };
        let result = ResNetForImageClassification::from_pretrained(&repo, options);
        // SAFETY: clears the hook even if loading failed before hitting it.
        unsafe { hmr_test_fail_data(0, 0) };
        let err = match result {
            Err(err) => err,
            Ok(_) => panic!("loading succeeded despite injected out-of-memory"),
        };
        match &err {
            PretrainedError::OutOfMemory(oom) => {
                assert_eq!(oom.device(), GPU);
                assert!(oom.requested() > 0);
            }
            other => panic!("expected OutOfMemory, got {other}"),
        }
        let message = err.to_string();
        assert!(
            message.contains("rocm:0") && message.contains("MiB"),
            "{message}"
        );
        assert!(err.source().is_some());
        assert_eq!(GPU.memory_stats().allocated, before);
    }
    let loaded = ResNetForImageClassification::from_pretrained(
        &repo,
        PretrainedOptions::default().device(GPU),
    )
    .unwrap();
    assert!(loaded.parameters().iter().all(|p| p.device() == GPU));
}
