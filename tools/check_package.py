"""Checks the packages of the workspace before a release, as `cargo publish --workspace` will
upload them:

1. `cargo package --workspace --locked` packages homura-derive, homura and homura-models and
   builds each package; homura is built against the packaged homura-derive and homura-models
   against the packaged homura, which Cargo serves from a temporary registry since the versions
   aren't on crates.io yet.
2. The packaged homura depends on exactly the workspace version of homura-derive, and the
   packaged homura-models on exactly that of homura (`=0.y.z`, without a path), and no package
   contains the tests, the tools, the framework comparison (benches/), the benchmark report
   (docs/) or the timing program of the ROCm baseline; homura-models
   contains its ResNet example.
3. The tests of the unpacked packages pass (homura's unit tests and doctests, homura-derive's
   unit tests, homura-models' doctests and example), each built against the unpacked crates it
   depends on.
4. A crate outside the workspace that depends on the unpacked homura and homura-models under
   other names (`hm = { package = "homura", ... }`, `hmm = { package = "homura-models", ... }`)
   derives `Module` with `#[module(crate = "hm")]` and an `extra_repr`, a version and an
   `added_in` buffer, writes a ResNet repository and loads it back with `from_pretrained` from
   safetensors and PyTorch's format, builds and runs.
5. Steps 3 and 4 run as on a machine without ROCm: `ROCM_PATH` and the other ROCm variables are
   removed from the environment, and so are the ROCm directories from `PATH` and
   `LD_LIBRARY_PATH`. The commands run in their own user and mount namespaces (`unshare`) in
   which an empty file system covers every `/opt/rocm*` directory, so that nothing finds the
   SDK by an absolute path either (`build.rs` looks at `/opt/rocm` and `/usr`). ROCm's tools
   that are left in `/usr/bin` are covered by failing tools that leave a mark, and so are the
   ones found on `PATH`, which comes first with a directory of them; the tool checks in the
   namespace that the SDK's `hipcc` can't be found any other way, and after the builds that
   none of them ran.
6. In the same environment, with `DOCS_RS=1` as on docs.rs, the documentation of the unpacked
   homura and homura-models builds with the `rocm` feature (warnings are errors).
7. With ROCm (the caller's environment), the unpacked homura, which must contain `build.rs` and
   `csrc/` but not `csrc/tests/`, builds with the `rocm` feature and its unit tests pass on the
   GPU (release). Then two crates outside the workspace link it and run on the GPU, finding the
   HIP runtime the two ways the README describes: one depends only on homura (`features =
   ["rocm"]`; its build script sets an rpath from `DEP_HOMURA_ROCM_LIB`) and computes a matrix
   product against the CPU's, a convolution with its backward pass, and saves GPU tensors; the
   other only on homura-models (`features = ["rocm"]`; run with the ROCm library directory in
   `LD_LIBRARY_PATH`, since `DEP_` variables reach only crates that depend on homura directly)
   and loads a ResNet repository of homura-models' tests straight onto the GPU, whose logits
   agree with the CPU's.

The working tree must be clean, as for `cargo publish` (the tool never passes `--allow-dirty`).
The packages are unpacked into a temporary directory outside the workspace; the build output goes
to target/check-package. Every failing command makes the tool fail.

Usage: python3 tools/check_package.py (needs Cargo 1.90 or later, network access to crates.io,
ROCm and a ROCm GPU for step 7; no Python packages besides the standard library).
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target" / "check-package"
CRATES = ["homura-derive", "homura", "homura-models"]

EXTERNAL_MANIFEST = """\
[package]
name = "external"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
hm = {{ package = "homura", path = {homura} }}
hmm = {{ package = "homura-models", path = {models} }}

[patch.crates-io]
homura = {{ path = {homura} }}
homura-derive = {{ path = {derive} }}
"""

EXTERNAL_MAIN = """\
use hm::Tensor;
use hm::nn::{self, Module};

#[derive(nn::Module)]
#[module(crate = "hm", extra_repr = Self::describe, version = 2)]
struct Net {
    conv: nn::Conv2d,
    bn: nn::BatchNorm2d,
    #[module(rename = "fc")]
    head: nn::Linear,
    #[module(non_persistent)]
    scale: Tensor,
    #[module(added_in = 2)]
    steps: Option<Tensor>,
}

impl Net {
    fn describe(&self) -> String {
        "classes=2".into()
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.bn.forward(&self.conv.forward(x)).relu();
        self.head.forward(&x.flatten(1, -1)) * &self.scale
    }
}

/// A ResNet written as a local repository and loaded back from both weight formats.
fn models() {
    use hm::nn::Module;
    use hmm::hub::{Repo, WeightFormat};
    use hmm::pretrained::{FromPretrained, PretrainedOptions};
    use hmm::resnet::{ResNetConfig, ResNetForImageClassification};

    let json = r#"{"model_type": "resnet", "layer_type": "bottleneck", "embedding_size": 8,
        "hidden_sizes": [8, 16], "depths": [1, 1], "num_labels": 3}"#;
    let config = ResNetConfig::from_json(json).unwrap();
    let model = ResNetForImageClassification::new(&config);
    model.eval();
    std::fs::create_dir_all("repo").unwrap();
    std::fs::write("repo/config.json", json).unwrap();
    hm::save(&model.state_dict(), "repo/model.safetensors").unwrap();
    hm::save(&model.state_dict(), "repo/pytorch_model.bin").unwrap();
    let repo = Repo::local("repo").unwrap();
    let x = hm::randn([2, 3, 32, 32]);
    let expected = hm::with_no_grad(|| model.forward(&x)).to_vec::<f32>();
    for format in [WeightFormat::Safetensors, WeightFormat::PyTorch] {
        let options = PretrainedOptions::default().format(format);
        let loaded = ResNetForImageClassification::from_pretrained(&repo, options).unwrap();
        assert_eq!(hm::with_no_grad(|| loaded.forward(&x)).to_vec::<f32>(), expected);
    }
}

fn main() {
    models();
    let net = Net {
        conv: nn::Conv2d::new(3, 4, 3).padding(1),
        bn: nn::BatchNorm2d::new(4),
        head: nn::Linear::new(64, 2),
        scale: hm::tensor(2.0),
        steps: None,
    };
    let keys: Vec<&str> = vec![
        "conv.weight",
        "conv.bias",
        "bn.weight",
        "bn.bias",
        "bn.running_mean",
        "bn.running_var",
        "bn.num_batches_tracked",
        "fc.weight",
        "fc.bias",
    ];
    assert_eq!(net.state_dict().keys().collect::<Vec<_>>(), keys);
    assert_eq!(net.named_buffers().len(), 4);
    assert_eq!(net.num_parameters(), 108 + 4 + 8 + 130);
    assert_eq!((net.version(), net.added_in("steps")), (2, Some(2)));
    let mut sd = net.state_dict();
    assert_eq!(sd.module_version(""), Some(2));
    assert_eq!(sd.module_version("bn"), Some(2));
    sd.remove("bn.num_batches_tracked");
    sd.set_module_version("bn", 1);
    net.load_state_dict(&sd).unwrap();
    let text = net.display().to_string();
    assert!(text.starts_with("Net(\n  classes=2\n  (conv): Conv2d(3, 4, kernel_size=(3, 3)"), "{text}");
    assert!(text.contains("\n  (fc): Linear(in_features=64, out_features=2, bias=True)\n)"), "{text}");

    net.forward(&hm::randn([2, 3, 4, 4])).sum().backward();
    assert!(net.parameters().iter().all(|p| p.grad().is_some()));
    let shards = hm::io::ShardOptions::default().max_shard_size(256);
    hm::io::save_sharded(&net.state_dict(), "shards", shards).unwrap();
    let loaded = hm::load("shards/model.safetensors.index.json").unwrap();
    assert_eq!(loaded.keys().collect::<Vec<_>>(), keys);
    net.load_state_dict(&loaded).unwrap();
    // SAFETY: nothing modifies the shards while the program runs.
    let mapped = unsafe { hm::io::load_mmap("shards/model.safetensors.index.json") }.unwrap();
    assert_eq!(mapped.keys().collect::<Vec<_>>(), keys);
    net.load_state_dict_with(&mapped, hm::nn::LoadOptions::default().assign(true)).unwrap();
    drop(mapped);
    net.eval();
    assert_eq!(net.forward(&hm::randn([1, 3, 4, 4])).shape(), [1, 2]);
    println!("external crate: ok");
}
"""


EXTERNAL_ROCM_HOMURA_MANIFEST = """\
[package]
name = "external-rocm-homura"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
homura = {{ path = {homura}, features = ["rocm"] }}

[patch.crates-io]
homura-derive = {{ path = {derive} }}
"""

# The way the README describes for crates that depend on homura: an rpath to the directory of
# the HIP runtime, which homura's build script passes on.
EXTERNAL_ROCM_HOMURA_BUILD = """\
fn main() {
    let lib = std::env::var("DEP_HOMURA_ROCM_LIB").expect("homura passes DEP_HOMURA_ROCM_LIB");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
}
"""

EXTERNAL_ROCM_HOMURA_MAIN = """\
use homura::nn::{Conv2d, Module};
use homura::{Device, Tensor};

fn close(found: &Tensor, expected: &Tensor) {
    let found = found.to(Device::Cpu).to_vec::<f32>();
    let expected = expected.to_vec::<f32>();
    assert_eq!(found.len(), expected.len());
    for (f, e) in found.iter().zip(&expected) {
        assert!((f - e).abs() <= 1e-4 * (1.0 + e.abs()), "{f} against {e}");
    }
}

fn main() {
    let gpu = Device::Rocm(0);
    assert!(Device::rocm_count() >= 1, "no ROCm GPU");
    let a = homura::randn([64, 48]);
    let b = homura::randn([48, 16]);
    let product = a.to(gpu).matmul(&b.to(gpu));
    assert_eq!(product.device(), gpu);
    close(&product, &a.matmul(&b));

    let conv = Conv2d::new(3, 4, 3).padding(1);
    let x = homura::randn([2, 3, 8, 8]);
    let expected = conv.forward(&x);
    conv.to(gpu);
    let xg = x.to(gpu);
    xg.requires_grad_(true);
    let y = conv.forward(&xg);
    close(&y, &expected);
    y.relu().sum().backward();
    assert_eq!(xg.grad().unwrap().device(), gpu);
    assert_eq!(conv.weight.grad().unwrap().device(), gpu);

    homura::save(&conv.state_dict(), "conv.safetensors").unwrap();
    let back = homura::load("conv.safetensors").unwrap();
    close(&conv.weight, &back.get("weight").unwrap().clone());
    println!("external crate on rocm:0 (homura only): ok");
}
"""

EXTERNAL_ROCM_MODELS_MANIFEST = """\
[package]
name = "external-rocm-models"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
homura-models = {{ path = {models}, features = ["rocm"] }}

[patch.crates-io]
homura = {{ path = {homura} }}
homura-derive = {{ path = {derive} }}
"""

# Only homura-models: the device comes from its text, and the tensors through the model's
# public fields (a `Parameter` dereferences to a `Tensor`).
EXTERNAL_ROCM_MODELS_MAIN = """\
use homura_models::hub::Repo;
use homura_models::pretrained::{FromPretrained, PretrainedOptions};
use homura_models::resnet::ResNetForImageClassification;

fn main() {
    let repo = Repo::local("repo").unwrap();
    let cpu = ResNetForImageClassification::from_pretrained(&repo, PretrainedOptions::default())
        .unwrap();
    let options = PretrainedOptions::default().device("rocm:0".parse().unwrap());
    let gpu = ResNetForImageClassification::from_pretrained(&repo, options).unwrap();
    let weight = |m: &ResNetForImageClassification| m.resnet.embedder.embedder.convolution.weight.clone();
    assert_eq!(weight(&gpu).device().to_string(), "rocm:0");
    // An input made from the stem's weights on each device: [1, 3, k, k].
    let input = |m: &ResNetForImageClassification| weight(m).detach().sum_dim(0, true);
    let found = gpu.forward(&input(&gpu));
    assert_eq!(found.device().to_string(), "rocm:0");
    let found = found.to_vec::<f32>();
    let expected = cpu.forward(&input(&cpu)).to_vec::<f32>();
    assert_eq!(found.len(), expected.len());
    for (f, e) in found.iter().zip(&expected) {
        assert!((f - e).abs() <= 1e-4 * (1.0 + e.abs()), "{f} against {e}");
    }
    println!("external crate on rocm:0 (homura-models only): ok");
}
"""

ROCM_VARIABLES = ["ROCM_PATH", "ROCM_HOME", "HIP_PATH", "HIP_PLATFORM", "HIP_CLANG_PATH",
                  "HOMURA_OFFLOAD_ARCH", "HOMURA_ROCM_CHECK_ONLY", "DEP_HOMURA_ROCM_LIB"]


def run(args, cwd, env=None, isolation=()):
    where = f"(in {cwd}{', without ROCm' if isolation else ''})"
    print("$", " ".join(str(a) for a in args), where, flush=True)
    subprocess.run([*isolation, *args], cwd=cwd, check=True, env=env)


ROCM_TOOLS = ["hipcc", "hipconfig", "amdclang++"]


ROCM_SYSTEM_TOOLS = [Path("/usr/bin") / tool for tool in ROCM_TOOLS]

# Run in the namespaces of `isolation` with the environment of `without_rocm`: the SDK must be
# unreachable by the paths build.rs tries and by PATH, and the tools left must be the shims.
ISOLATION_PROBE = """\
import os, shutil, sys
shims = sys.argv[1]
for root in ["/opt/rocm", "/usr"]:
    hipcc = os.path.join(root, "bin", "hipcc")
    if os.path.isfile(hipcc) and not os.path.samefile(hipcc, os.path.join(shims, "hipcc")):
        sys.exit(f"{hipcc} is still reachable without ROCm")
for tool in ["hipcc", "hipconfig", "amdclang++"]:
    found = shutil.which(tool)
    if found != os.path.join(shims, tool):
        sys.exit(f"{tool} resolves to {found} without ROCm, not to the failing shim")
for name in sorted(os.listdir("/opt")) if os.path.isdir("/opt") else []:
    if name.startswith("rocm") and os.listdir(os.path.join("/opt", name)):
        sys.exit(f"/opt/{name} is not empty without ROCm")
print("ROCm is out of reach: no SDK under /opt/rocm or /usr, its tools on PATH are the shims")
"""


def without_rocm(tmp):
    """The caller's environment as on a machine without ROCm (step 5), the command prefix that
    runs a command in namespaces where the SDK's directories are covered, and the file that a
    ROCm tool run in them creates."""
    env = {k: v for k, v in os.environ.items() if k not in ROCM_VARIABLES}
    for name in ["PATH", "LD_LIBRARY_PATH"]:
        if name in env:
            env[name] = os.pathsep.join(
                d for d in env[name].split(os.pathsep) if d and "rocm" not in d.lower()
            )
    shims = tmp / "no-rocm-bin"
    shims.mkdir()
    used = tmp / "rocm-tool-used"
    for tool in ROCM_TOOLS:
        shim = shims / tool
        shim.write_text(f"#!/bin/sh\necho \"$0 $*\" >> {shlex.quote(str(used))}\n"
                        f"echo \"{tool}: ROCm is not installed (check_package.py)\" >&2\nexit 127\n")
        shim.chmod(0o755)
    env["PATH"] = os.pathsep.join([str(shims), env.get("PATH", "")])
    if any(k in env for k in ROCM_VARIABLES):
        sys.exit("a ROCm variable is still set without ROCm")

    # Mapped to root in a first user namespace, the script may mount; the command then runs in a
    # second one as the caller again, so that file permissions apply to it as usual.
    covers = [f"/opt/{d}" for d in sorted(os.listdir("/opt")) if d.startswith("rocm")] \
        if os.path.isdir("/opt") else []
    script = "set -e\n"
    for d in covers:
        script += f"mount -t tmpfs -o ro,size=4k none {shlex.quote(d)}\n"
    for tool in ROCM_SYSTEM_TOOLS:
        shim = shlex.quote(str(shims / tool.name))
        script += f"if [ -e {tool} ]; then mount --bind {shim} {tool}; fi\n"
    script += f'exec unshare --user --map-user={os.getuid()} --map-group={os.getgid()} -- "$@"\n'
    isolation = ["unshare", "--user", "--map-root-user", "--mount", "--", "sh", "-c", script, "sh"]
    try:
        subprocess.run([*isolation, sys.executable, "-I", "-c", ISOLATION_PROBE, str(shims)],
                       check=True, env=env)
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"can't run commands without ROCm in namespaces (unshare): {e}")
    return env, isolation, used


def rocm_library_dir():
    """The library directory of the ROCm that homura's build.rs finds: `ROCM_PATH`, else
    `hipconfig --rocmpath`, else `/opt/rocm` or `/usr`, the first with `bin/hipcc`."""
    def has_hipcc(root):
        return (Path(root) / "bin" / "hipcc").is_file()

    roots = []
    if os.environ.get("ROCM_PATH"):
        roots = [os.environ["ROCM_PATH"]]
    else:
        try:
            out = subprocess.run(["hipconfig", "--rocmpath"], capture_output=True, text=True)
            if out.returncode == 0:
                roots.append(out.stdout.strip())
        except OSError:
            pass
        roots += ["/opt/rocm", "/usr"]
    root = next((r for r in roots if has_hipcc(r)), None)
    if root is None:
        sys.exit(f"no ROCm found in {roots}")
    for lib in [Path(root) / "lib", Path(root) / "lib64"]:
        if (lib / "libamdhip64.so").exists():
            return lib
    sys.exit(f"no HIP runtime in {root}/lib or {root}/lib64")


def check_rocm_unused(used):
    if used.exists():
        sys.exit(f"a build without ROCm ran ROCm's tools:\n{used.read_text()}")
    print("no ROCm tool ran in the builds without ROCm")


def toml_string(path):
    # A JSON string of a path is a valid TOML basic string.
    return json.dumps(str(path))


def check_cargo():
    version = subprocess.run(["cargo", "--version"], check=True, capture_output=True, text=True).stdout
    match = re.match(r"cargo (\d+)\.(\d+)", version)
    if not match or (int(match[1]), int(match[2])) < (1, 90):
        sys.exit(f"Cargo 1.90 or later is needed to package a workspace, found: {version.strip()}")


def check_manifest(unpacked, dependency, version):
    manifest = tomllib.loads((unpacked / "Cargo.toml").read_text())
    found = manifest["dependencies"][dependency]
    name = manifest["package"]["name"]
    if found != {"version": f"={version}"}:
        sys.exit(f"the packaged {name} depends on {dependency} as {found}, expected version ={version}")
    print(f"the packaged {name} depends on {dependency} ={version}")


def check_contents(crate, required=()):
    with tarfile.open(crate) as tar:
        names = [n.split("/", 1)[1] for n in tar.getnames() if "/" in n]
    # The examples are published, except the timing program of the ROCm baseline.
    unexpected = [n for n in names
                  if n.startswith(("tests/", "tools/", "csrc/tests/", "benches/", "docs/", "examples/rocm_baseline"))]
    if unexpected:
        sys.exit(f"{crate.name} contains {unexpected}")
    missing = [r for r in required if not any(n == r or n.startswith(r) for n in names)]
    if missing:
        sys.exit(f"{crate.name} lacks {missing}")


def main():
    check_cargo()
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    target = ["--target-dir", str(TARGET)]
    run(["cargo", "package", "--workspace", "--locked", *target], ROOT)

    crates = {name: TARGET / "package" / f"{name}-{version}.crate" for name in CRATES}
    for name, crate in crates.items():
        required = {"homura": ["build.rs", "csrc/"], "homura-models": ["examples/resnet.rs"]}
        check_contents(crate, required.get(name, []))
    with tempfile.TemporaryDirectory(prefix="homura-check-package-") as tmp:
        tmp = Path(tmp)
        plain, isolation, used = without_rocm(tmp)
        for crate in crates.values():
            with tarfile.open(crate) as tar:
                tar.extractall(tmp, filter="data")
        derive = tmp / f"homura-derive-{version}"
        homura = tmp / f"homura-{version}"
        models = tmp / f"homura-models-{version}"
        check_manifest(homura, "homura-derive", version)
        check_manifest(models, "homura", version)

        run(["cargo", "test", "--locked", *target], derive, plain, isolation)
        # The lock file of the package names the derive crate of the temporary registry, which the
        # patch replaces, so it can't be used as is.
        patch = f"patch.crates-io.homura-derive.path={toml_string(derive)}"
        run(["cargo", "test", "--config", patch, *target], homura, plain, isolation)
        patch_homura = f"patch.crates-io.homura.path={toml_string(homura)}"
        patches = ["--config", patch, "--config", patch_homura]
        run(["cargo", "test", *patches, *target], models, plain, isolation)

        external = tmp / "external"
        (external / "src").mkdir(parents=True)
        manifest = EXTERNAL_MANIFEST.format(
            homura=toml_string(homura), derive=toml_string(derive), models=toml_string(models)
        )
        (external / "Cargo.toml").write_text(manifest)
        (external / "src" / "main.rs").write_text(EXTERNAL_MAIN)
        run(["cargo", "run", *target], external, plain, isolation)

        # Step 6: docs.rs.
        docs = dict(plain, DOCS_RS="1", RUSTDOCFLAGS="-D warnings")
        docs_target = ["--target-dir", str(TARGET / "docs")]
        run(["cargo", "doc", "--no-deps", "--features", "rocm", "--config", patch, *docs_target],
            homura, docs, isolation)
        run(["cargo", "doc", "--no-deps", "--features", "rocm", *patches, *docs_target],
            models, docs, isolation)
        check_rocm_unused(used)

        # Step 7: with ROCm, on the GPU.
        rocm_target = ["--target-dir", str(TARGET / "rocm")]
        run(["cargo", "test", "--release", "--features", "rocm", "--lib", "--config", patch,
             *rocm_target], homura)
        rocm_lib = rocm_library_dir()
        library_path = os.pathsep.join(
            p for p in [str(rocm_lib), os.environ.get("LD_LIBRARY_PATH", "")] if p
        )
        for name, manifest, main, build, repo, env in [
            ("external-rocm-homura", EXTERNAL_ROCM_HOMURA_MANIFEST, EXTERNAL_ROCM_HOMURA_MAIN,
             EXTERNAL_ROCM_HOMURA_BUILD, None, None),
            ("external-rocm-models", EXTERNAL_ROCM_MODELS_MANIFEST, EXTERNAL_ROCM_MODELS_MAIN,
             None, ROOT / "homura-models/tests/golden/repos/bottleneck",
             dict(os.environ, LD_LIBRARY_PATH=library_path)),
        ]:
            crate = tmp / name
            (crate / "src").mkdir(parents=True)
            (crate / "Cargo.toml").write_text(manifest.format(
                homura=toml_string(homura), derive=toml_string(derive), models=toml_string(models)
            ))
            (crate / "src" / "main.rs").write_text(main)
            if build is not None:
                (crate / "build.rs").write_text(build)
            if repo is not None:
                shutil.copytree(repo, crate / "repo")
            run(["cargo", "run", "--release", *rocm_target], crate, env)
    print(f"the packages of homura {version} are ready to publish")


if __name__ == "__main__":
    main()
