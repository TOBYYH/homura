//! The M3 acceptance (step 4b): microsoft/resnet-18 and microsoft/resnet-50, loaded with
//! `from_pretrained` from a Hugging Face cache, give transformers' logits
//! (tests/golden/hf_resnet_logits.safetensors, written by tools/golden/gen_m3_hf_resnet.py with
//! transformers 5.20.2).
//!
//! The repositories (about 300 MB) aren't part of the tests: tools/golden/fetch_hf_repos.py
//! downloads them at pinned commits into target/hf-cache, and the test, ignored by default, runs in
//! release builds (it returns at once in debug builds, where a forward pass takes minutes):
//!
//! ```text
//! HF_HUB_CACHE=$PWD/target/hf-cache cargo test --release -p homura-models --test hf_resnet -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use homura::nn::StateDict;
use homura::{DType, Tensor};
use homura_models::hub::{Repo, Revision, WeightFormat};
use homura_models::pretrained::{FromPretrained, LoadedModel, PretrainedOptions};
use homura_models::resnet::ResNetForImageClassification;

const MODELS: [&str; 2] = ["microsoft/resnet-18", "microsoft/resnet-50"];

fn golden(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(path)
}

/// FNV-1a, 64 bits.
fn fnv1a64(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The input of gen_m3_hf_resnet.py, `((i·7919 + 13) mod 1021) / 1024 − 0.5`, in F64 (exact in
/// F32 too).
fn pixel_values() -> Tensor {
    let values: Vec<f64> = (0..2 * 3 * 224 * 224_i64)
        .map(|i| ((i * 7919 + 13) % 1021) as f64 / 1024.0 - 0.5)
        .collect();
    Tensor::from_vec(values, [2, 3, 224, 224])
}

/// Checks the bytes of `x` (little-endian) against the digest and length that the generator
/// recorded for its input in this dtype.
fn check_input(x: &Tensor, metadata: &BTreeMap<String, String>, name: &str) {
    let bytes: Vec<u8> = match x.dtype() {
        DType::F32 => x
            .to_vec::<f32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::F64 => x
            .to_vec::<f64>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        dtype => panic!("no input in {dtype:?}"),
    };
    assert_eq!(
        bytes.len().to_string(),
        metadata[&format!("input.{name}.bytes")]
    );
    assert_eq!(
        format!("{:016x}", fnv1a64(bytes)),
        metadata[&format!("input.{name}.fnv1a64")],
        "the {name} input isn't the generator's"
    );
}

/// The indices of the 5 largest values of each row of a `[n, classes]` tensor, largest first.
fn top5(logits: &Tensor) -> Vec<Vec<usize>> {
    let [rows, classes] = logits.shape()[..] else {
        panic!("logits of shape {:?}", logits.shape());
    };
    let values = logits.to(DType::F64).to_vec::<f64>();
    (0..rows)
        .map(|r| {
            let row = &values[r * classes..(r + 1) * classes];
            let mut indices: Vec<usize> = (0..classes).collect();
            indices.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            indices.truncate(5);
            indices
        })
        .collect()
}

/// The largest `|found - expected| / (1 + |expected|)`, or an error if a value of either isn't
/// finite (a NaN would otherwise drop out of the maximum, and a negative NaN out of the top 5).
fn error(found: &Tensor, expected: &Tensor) -> Result<f64, String> {
    assert_eq!(found.shape(), expected.shape());
    assert_eq!(found.dtype(), expected.dtype());
    let found = found.to(DType::F64).to_vec::<f64>();
    let expected = expected.to(DType::F64).to_vec::<f64>();
    for (what, values) in [("found", &found), ("expected", &expected)] {
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(format!("non-finite {what} logit {} at {i}", values[i]));
        }
    }
    Ok(found
        .iter()
        .zip(&expected)
        .map(|(f, e)| (f - e).abs() / (1.0 + e.abs()))
        .fold(0.0, f64::max))
}

fn assert_bits(what: &str, a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    let bits = |t: &Tensor| -> Vec<u64> {
        t.to(DType::F64)
            .to_vec::<f64>()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    assert!(bits(a) == bits(b), "{what}: the logits differ");
}

/// The largest errors measured on x86-64 (`--nocapture` prints them) are 2.9e-6 in F32 and
/// 4.6e-15 in F64; the reference's own F32 logits are 3.3e-6 from its F64 logits.
const F32_TOLERANCE: f64 = 1e-5;
const F64_TOLERANCE: f64 = 1e-13;

/// How the model is loaded.
#[derive(Clone, Copy, Debug)]
enum Reading {
    Safetensors,
    PyTorch,
    /// `model.safetensors` mapped by `from_pretrained_mmap`.
    Mapped,
}

fn load(
    repo: &Repo,
    path: Reading,
    dtype: Option<DType>,
) -> LoadedModel<ResNetForImageClassification> {
    let options = match dtype {
        Some(dtype) => PretrainedOptions::default().dtype(dtype),
        None => PretrainedOptions::default(),
    };
    match path {
        Reading::Safetensors => ResNetForImageClassification::from_pretrained_with_info(
            repo,
            options.format(WeightFormat::Safetensors),
        ),
        Reading::PyTorch => ResNetForImageClassification::from_pretrained_with_info(
            repo,
            options.format(WeightFormat::PyTorch),
        ),
        // SAFETY: the mapped weight file is a read-only blob of the cache that
        // fetch_hf_repos.py wrote, and nothing modifies the cache while the tests run.
        Reading::Mapped => unsafe {
            ResNetForImageClassification::from_pretrained_mmap(repo, options)
        },
    }
    .unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

#[test]
#[ignore = "needs the repositories of tools/golden/fetch_hf_repos.py and a release build: \
            HF_HUB_CACHE=$PWD/target/hf-cache cargo test --release -p homura-models \
            --test hf_resnet -- --ignored"]
fn microsoft_resnets_give_the_logits_of_transformers() {
    if cfg!(debug_assertions) {
        eprintln!("skipped: the acceptance of microsoft/resnet-18 and -50 runs in release builds");
        return;
    }
    assert!(
        std::env::var_os("HF_HUB_CACHE").is_some(),
        "set HF_HUB_CACHE to the cache of tools/golden/fetch_hf_repos.py (target/hf-cache)"
    );
    let file = golden("hf_resnet_logits.safetensors");
    let expected: StateDict = homura::load(&file).unwrap();
    let metadata = homura::io::safetensors_metadata(&file).unwrap();
    let x64 = pixel_values();
    let x32 = x64.to(DType::F32);
    check_input(&x32, &metadata, "f32");
    check_input(&x64, &metadata, "f64");

    for repo_id in MODELS {
        let name = repo_id.split_once('/').unwrap().1;
        let repo = Repo::cached(repo_id, Revision::main()).unwrap();
        assert_eq!(
            repo.commit(),
            Some(metadata[&format!("{name}.commit")].as_str())
        );
        for (dtype, x, label, tolerance) in [
            (None, &x32, "f32", F32_TOLERANCE),
            (Some(DType::F64), &x64, "f64", F64_TOLERANCE),
        ] {
            let want = expected.get(&format!("{name}.{label}.logits")).unwrap();
            let mut first: Option<Tensor> = None;
            for path in [Reading::Safetensors, Reading::PyTorch, Reading::Mapped] {
                let start = Instant::now();
                let LoadedModel {
                    model,
                    config,
                    report,
                    ..
                } = load(&repo, path, dtype);
                let loaded = start.elapsed();
                let bin = matches!(path, Reading::PyTorch);
                assert_eq!(
                    report.weights.path.file_name().unwrap(),
                    if bin {
                        "pytorch_model.bin"
                    } else {
                        "model.safetensors"
                    }
                );
                assert!(!report.weights.sharded);
                assert_eq!(
                    (report.prefix_removed, report.prefix_added),
                    (0, 0),
                    "{name}"
                );
                assert!(report.unused_keys.is_empty(), "{:?}", report.unused_keys);
                assert!(
                    report.config_warnings.is_empty(),
                    "{:?}",
                    report.config_warnings
                );
                assert_eq!(report.converted, dtype.is_some());
                assert_eq!(config.common.dtype, Some(dtype.unwrap_or(DType::F32)));
                assert_eq!(config.common.num_labels(), 1000);
                let start = Instant::now();
                let logits = homura::with_no_grad(|| model.forward(x));
                let forward = start.elapsed();
                let e =
                    error(&logits, want).unwrap_or_else(|e| panic!("{name} {label} {path:?}: {e}"));
                println!(
                    "{name} {label} {path:?}: error {e:.2e}, load {:.2} s, forward {:.2} s",
                    loaded.as_secs_f64(),
                    forward.as_secs_f64()
                );
                assert!(
                    e <= tolerance,
                    "{name} {label} {path:?}: error {e:e} above {tolerance:e}"
                );
                assert_eq!(top5(&logits), top5(want), "{name} {label} {path:?}");
                match &first {
                    None => first = Some(logits),
                    Some(first) => assert_bits(&format!("{name} {label} {path:?}"), &logits, first),
                }
            }
        }
    }
}

/// The comparison of the acceptance refuses non-finite logits wherever they are, also outside the
/// top 5 and as negative NaN, which `total_cmp` sorts below every finite value. It needs no
/// repository, so it runs in every build.
#[test]
fn logit_comparisons_refuse_non_finite_values() {
    let expected: Vec<f32> = (0..2 * 10).map(|i| (i % 10) as f32 - 4.5).collect();
    let expected = Tensor::from_vec(expected, [2, 10]);
    let with = |t: &Tensor, i: usize, v: f32| {
        let mut values = t.to_vec::<f32>();
        values[i] = v;
        Tensor::from_vec(values, [2, 10])
    };
    // Controls: equal logits, and a finite error above the tolerance that is reported as such.
    assert_eq!(error(&expected, &expected), Ok(0.0));
    let off = error(&with(&expected, 3, 0.0), &expected).unwrap();
    assert!(off > F32_TOLERANCE, "{off}");
    // The smallest logit of the first image (index 0) is outside its top 5.
    assert!(!top5(&expected)[0].contains(&0));
    let negative_nan = f32::from_bits(f32::NAN.to_bits() | 0x8000_0000);
    assert!(negative_nan.is_nan() && negative_nan.is_sign_negative());
    for (name, v) in [
        ("NaN", f32::NAN),
        ("negative NaN", negative_nan),
        ("infinity", f32::INFINITY),
        ("negative infinity", f32::NEG_INFINITY),
    ] {
        let bad = with(&expected, 0, v);
        if v.is_sign_negative() {
            // Below every finite value: the top 5 alone wouldn't notice.
            assert_eq!(top5(&bad), top5(&expected), "{name} changes the top 5");
        }
        let found = error(&bad, &expected);
        assert!(
            found
                .as_ref()
                .is_err_and(|e| e.starts_with("non-finite found")),
            "{name}: {found:?}"
        );
        let found = error(&expected, &bad);
        assert!(
            found
                .as_ref()
                .is_err_and(|e| e.starts_with("non-finite expected")),
            "{name}: {found:?}"
        );
        let found = error(&bad.to(DType::F64), &expected.to(DType::F64));
        assert!(found.is_err(), "{name} in F64: {found:?}");
    }
}

/// For each row of `[n, classes]` logits, the largest `|found - expected|` divided by the
/// largest `|expected|` of the row (M4.11 item 2), or an error if a value isn't finite.
fn row_errors(found: &Tensor, expected: &Tensor) -> Result<Vec<f64>, String> {
    let [rows, classes] = expected.shape()[..] else {
        panic!("logits of shape {:?}", expected.shape());
    };
    assert_eq!(found.shape(), expected.shape());
    let host = |t: &Tensor| t.to((DType::F64, homura::Device::Cpu)).to_vec::<f64>();
    let (found, expected) = (host(found), host(expected));
    for (what, values) in [("found", &found), ("expected", &expected)] {
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(format!("non-finite {what} logit {} at {i}", values[i]));
        }
    }
    Ok((0..rows)
        .map(|r| {
            let range = r * classes..(r + 1) * classes;
            let scale = expected[range.clone()]
                .iter()
                .fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
            let error = found[range.clone()]
                .iter()
                .zip(&expected[range])
                .fold(0.0, |m: f64, (f, e)| m.max((f - e).abs()));
            error / scale
        })
        .collect())
}

#[cfg(feature = "rocm")]
fn list(values: &[f64]) -> String {
    let values: Vec<String> = values.iter().map(|v| format!("{v:.2e}")).collect();
    values.join(", ")
}

/// The top 5 of each row as a set (sorted indices).
fn top5_sets(logits: &Tensor) -> Vec<Vec<usize>> {
    top5(&logits.to(homura::Device::Cpu))
        .into_iter()
        .map(|mut row| {
            row.sort_unstable();
            row
        })
        .collect()
}

/// The top 1 of each row.
fn top1(logits: &Tensor) -> Vec<usize> {
    top5(&logits.to(homura::Device::Cpu))
        .iter()
        .map(|r| r[0])
        .collect()
}

/// The judgement of M4.11 item 2 on the logits `found` of a GPU against the CPU's `expected`:
/// every row within `bound` of its largest expected logit, the same top 1 and the same top 5
/// set. Returns the errors of the rows.
fn check_logits(found: &Tensor, expected: &Tensor, bound: f64) -> Result<Vec<f64>, String> {
    let errors = row_errors(found, expected)?;
    if let Some((row, e)) = errors.iter().enumerate().find(|(_, e)| **e > bound) {
        return Err(format!("input {row}: error {e:e} above {bound:e}"));
    }
    if top1(found) != top1(expected) {
        return Err(format!(
            "top-1 {:?}, expected {:?}",
            top1(found),
            top1(expected)
        ));
    }
    if top5_sets(found) != top5_sets(expected) {
        return Err(format!(
            "top-5 {:?}, expected {:?}",
            top5_sets(found),
            top5_sets(expected)
        ));
    }
    Ok(errors)
}

/// `check_logits` refuses logits within the bound whose top 5 set or top 1 differs, and
/// measures the errors against the expected logits, not the found ones (no GPU needed).
#[test]
fn the_logit_check_refuses_other_rankings() {
    let expected = [10.0, 9.0, 8.0, 7.0, 6.0, 5.9995, 0.0, -1.0];
    let logits = |row: &[f64]| Tensor::from_slice(row, [1, 8]);
    let check = |found: &[f64]| check_logits(&logits(found), &logits(&expected), 1e-4);
    let errors = check(&expected).unwrap();
    assert_eq!(errors, [0.0]);
    // The 5th and 6th swap with an error of 6e-4 ≤ 1e-4·10.
    let mut swapped = expected;
    swapped[4] = 5.9994;
    let message = check(&swapped).unwrap_err();
    assert!(message.starts_with("top-5"), "{message}");
    // The 1st and 2nd swap within the bound.
    let close = [10.0, 9.9995, 8.0, 7.0, 6.0, 5.0, 0.0, -1.0];
    let mut top = close;
    top[1] = 10.0004;
    let message = check_logits(&logits(&top), &logits(&close), 1e-4).unwrap_err();
    assert!(message.starts_with("top-1"), "{message}");
    // An error just above 1e-4 of the largest expected logit is refused, though it is below
    // 1e-4 of the largest found one.
    let mut larger = expected;
    larger[0] += 1.00005e-3;
    let message = check(&larger).unwrap_err();
    assert!(message.starts_with("input 0: error"), "{message}");
    let mut within = expected;
    within[0] += 0.99e-3;
    assert!(check(&within).unwrap()[0] > 0.98e-4);
}

/// M4 step 12 (M4.11 item 2): microsoft/resnet-18 and -50 loaded straight onto the GPU with
/// `PretrainedOptions::device` give the CPU's top-1 and top-5 for each input, with logits within
/// 1e-4 of the input's largest CPU logit (the initial value of the plan; its upper limit is
/// 1e-3). The errors against transformers' logits, and the F16 model's against the GPU's F32
/// logits, are printed without a bound.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "needs the repositories of tools/golden/fetch_hf_repos.py, a ROCm GPU and a release \
            build: HF_HUB_CACHE=$PWD/target/hf-cache cargo test --release -p homura-models \
            --features rocm --test hf_resnet -- --ignored"]
fn microsoft_resnets_on_rocm_match_the_cpu() {
    const GPU: homura::Device = homura::Device::Rocm(0);
    const BOUND: f64 = 1e-4;
    if cfg!(debug_assertions) {
        eprintln!("skipped: the acceptance of microsoft/resnet-18 and -50 runs in release builds");
        return;
    }
    assert!(
        std::env::var_os("HF_HUB_CACHE").is_some(),
        "set HF_HUB_CACHE to the cache of tools/golden/fetch_hf_repos.py (target/hf-cache)"
    );
    let file = golden("hf_resnet_logits.safetensors");
    let expected: StateDict = homura::load(&file).unwrap();
    let metadata = homura::io::safetensors_metadata(&file).unwrap();
    let x = pixel_values().to(DType::F32);
    check_input(&x, &metadata, "f32");

    for repo_id in MODELS {
        let name = repo_id.split_once('/').unwrap().1;
        let repo = Repo::cached(repo_id, Revision::main()).unwrap();
        assert_eq!(
            repo.commit(),
            Some(metadata[&format!("{name}.commit")].as_str())
        );
        let want = expected.get(&format!("{name}.f32.logits")).unwrap();
        let cpu = load(&repo, Reading::Safetensors, None).model;
        let cpu_logits = homura::with_no_grad(|| cpu.forward(&x));

        let load_on_gpu = |options: PretrainedOptions| {
            let start = Instant::now();
            let loaded = ResNetForImageClassification::from_pretrained_with_info(&repo, options)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            for (key, t) in homura::nn::Module::state_dict(&loaded.model) {
                assert_eq!(t.device(), GPU, "{name}: {key}");
            }
            (loaded.model, start.elapsed())
        };
        let (gpu, loaded) = load_on_gpu(PretrainedOptions::default().device(GPU));
        let x_gpu = x.to(GPU);
        GPU.synchronize();
        let start = Instant::now();
        let logits = homura::with_no_grad(|| gpu.forward(&x_gpu));
        GPU.synchronize();
        let forward = start.elapsed();
        assert_eq!(logits.device(), GPU);
        assert_eq!(logits.dtype(), DType::F32);
        let errors =
            check_logits(&logits, &cpu_logits, BOUND).unwrap_or_else(|e| panic!("{name} F32: {e}"));
        let reference = error(&logits.to(homura::Device::Cpu), want)
            .unwrap_or_else(|e| panic!("{name} against transformers: {e}"));
        println!(
            "{name} F32 on {GPU}: errors {} of the largest CPU logit, {reference:.2e} against \
             transformers, load {:.2} s, first forward {:.3} s",
            list(&errors),
            loaded.as_secs_f64(),
            forward.as_secs_f64()
        );
        // F16, reported only.
        let (half, _) = load_on_gpu(PretrainedOptions::default().dtype(DType::F16).device(GPU));
        let half_logits = homura::with_no_grad(|| half.forward(&x.to((DType::F16, GPU))));
        assert_eq!(half_logits.dtype(), DType::F16);
        let half_errors = row_errors(&half_logits.to(DType::F32), &logits)
            .unwrap_or_else(|e| panic!("{name} F16: {e}"));
        println!(
            "{name} F16 on {GPU} against F32: errors {}, same top-1 {}, same top-5 {}",
            list(&half_errors),
            top1(&half_logits) == top1(&logits),
            top5_sets(&half_logits) == top5_sets(&logits)
        );
    }
}
