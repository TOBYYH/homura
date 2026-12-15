# homura documentation

## API guide

The guide is organized by task. Use the generated Rustdoc for full signatures, trait bounds,
feature requirements, and per-item examples. The API is still under development.

| Topic | Public API | Use it to |
| --- | --- | --- |
| [Tensors](tensors.md) | `homura::Tensor`, `TensorOptions`, `DType` | Create, inspect, reshape, index, and compute with tensors. |
| [Devices and runtime](runtime.md) | `homura::Device` and crate-level runtime functions | Select a device, move tensors and modules, and inspect memory. |
| [Automatic differentiation](autograd.md) | `homura::autograd` and gradient methods on `Tensor` | Run backward passes, control gradient recording, and define differentiable operations. |
| [Neural networks](nn.md) | `homura::nn` | Build modules, use layers and losses, and manage model state. |
| [Optimizers](optim.md) | `homura::optim` | Update parameters, configure parameter groups, and restore optimizer state. |
| [Checkpoint I/O](io.md) | `homura::io`, `homura::load`, `homura::save` | Read and write model weights and training checkpoints. |
| [Pretrained models](models.md) | `homura_models` | Load models and weights from a local directory or the Hugging Face cache. |

### Build the Rustdoc reference

Run this command from the repository root for the default feature set.

```sh
cargo doc --workspace --no-deps
```

To include the ROCm backend without compiling native GPU kernels, run the documentation build
with the workspace features enabled.

```sh
HOMURA_ROCM_CHECK_ONLY=1 cargo doc --workspace --all-features --no-deps
```

With Cargo's default target directory, the crate entry points are `target/doc/homura/index.html`,
`target/doc/homura_models/index.html`, and `target/doc/homura_derive/index.html`. Applications
import the `Module` derive macro from `homura::nn`. See [Neural networks](nn.md) for its place
in the module API.

## Benchmarks

- [Benchmark overview](benchmarks.md) describes the single-GPU comparison of homura,
  PyTorch (eager and `torch.compile`), and Burn. It covers the test environment, measurement
  method, main findings, and steps to reproduce the run.
- [Detailed benchmark results](benchmark-results.md) provides the full per-case tables from
  that run, including inference and training timings, peak VRAM, startup, first calls with new
  shapes, matrix multiplication, and convolution.

## Adding to the API guide

For each API family, start with the public import path and a short example. Where applicable,
record shape requirements, dtype and device support, storage sharing or mutation, and `Result`
and panic behavior. Keep detailed signatures and executable examples in Rustdoc.
