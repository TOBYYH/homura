# homura, PyTorch and Burn on one GPU

A reproducible comparison of homura's ROCm backend with PyTorch (eager and `torch.compile`) and
Burn on an AMD GPU. This directory is outside the Cargo workspace and the published packages.

## Requirements

- Linux with ROCm 10.2 and a gfx1201 GPU (the programs were written for and run on one).
- PyTorch in a virtual environment, by default `.venv` in the directory that holds the repository
  (`--python` selects another). It uses the system Python (3.14 on Fedora 44), and Triton needs
  that Python's headers (`python3-devel`). From that directory:
  `uv venv --python /usr/bin/python3.14 .venv`, then
  `uv pip install --python .venv/bin/python --index https://stable.repo.amd.com/rocm/whl-next/
  "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision==0.29.2+rocm10.2.0" safetensors numpy`
- Rust 1.95 or later for Burn 0.22.1. `burn/.cargo/config.toml` holds the two settings it needs
  on ROCm 10.2: HIP 7.14 bindings on the 7.17 runtime, and ROCm's lld as the linker.

## Use

```console
python3 run.py data      # weights and inputs, ~1.2 GB, under target/bench-compare/data
python3 run.py build     # the homura and Burn programs
python3 run.py run       # all suites, 3 rounds
python3 summarize.py --csv summary.csv ../../target/bench-compare/results/<run>
python3 resources.py size ../../target/bench-compare/results/<run>
python3 resources.py build-time
```

Each process measures one case (one dtype for the gemm and conv suites). Before the measured
rounds, `run.py` runs every process once to fill the on-disk caches, so that autotuning and
compilation don't fall into the measurements. The `startup` and `newshape` suites measure them:
they empty the caches before each process. The OS page cache is not dropped (it needs root), so
"empty caches" means the frameworks' own. The HIP runtime itself compiles a few small kernels
with `comgr` on a cold start, in all three programs.

`run.py run` takes `--suites`, `--frameworks`, `--variants`, `--only PATTERN`, `--rounds`,
`--warmup` and `--iters`. Everything it writes goes under `target/bench-compare/`, including
every on-disk cache (Triton, Inductor, comgr, MIOpen, Burn's autotune database); the user's own
caches are neither read nor cleared.

`resources.py size` reports, for each program, the size of the shared libraries it had mapped
(system, system ROCm, or the Python environment's) and the size of the program or of the whole
virtual environment. `resources.py build-time` times a release build into an empty target
directory with the dependencies already downloaded.

## What is measured

`cases.py` lists the cases and their name grammar.

| suite | cases |
| --- | --- |
| `inference` | ResNet-18 / -50 (batch 1, 8, 32; F32, F16); one Llama-2 7B sized decoder layer at batch 1 and sequence length 1, 128, 512 (F32, F16, BF16) |
| `training` | one step of an MLP, a small CNN, ResNet-50 and the decoder layer (SGD with momentum and AdamW) |
| `newshape` | the first call of a shape not seen before, after warming up on another |
| `startup` | process start to the first result, with empty and with filled caches |
| `gemm` | matrix products: NN, NT, TN, TT; squares, 7B layer shapes, attention, ResNet's implicit GEMMs |
| `conv` | forward pass of the convolutions of ResNet-18 / -50, depthwise and grouped |

For every case:

- **first**: the first run in the process, synchronized before and after;
- **latency**: median and quartiles of `--iters` runs, each started after a synchronization and
  ended by one, after `--warmup` runs;
- **back to back**: median of three bursts of `ceil(iters / 3)` runs submitted without waiting
  (each burst ended by one synchronization), divided by the burst length, after an untimed burst;
- GEMM only, **cold**: single runs after reading a 256 MiB buffer;
- peak VRAM of the process as the driver counts it (sampled every 10 ms) and, where the framework
  reports it, its own peak; board temperature and power.

`--first-only` runs (the `startup` suite) time from process start, so they include loading the
libraries, reading the weights and any compilation.

## Fairness and known differences

- All three load the same weights and inputs (`gen_data.py`). `summarize.py` compares 64 output
  elements of every case, and the losses of the first three training steps, with PyTorch eager.
- Precision: PyTorch's TF32 and reduced-precision matmul are off. There is no autocast anywhere:
  an F16 or BF16 case has its parameters and activations in that type. homura accumulates GPU
  reductions, BatchNorm statistics and softmax in F64; PyTorch uses F32.
- Optimizers: SGD (lr 0.01, momentum 0.9, no dampening); AdamW (lr 1e-3, betas 0.9 / 0.999,
  weight decay 0.01, eps 1e-8, or 1e-4 for half types, where 1e-8 is zero). PyTorch runs them
  with `fused=True`. Burn has no `zero_grad`: each backward returns new gradients. Burn's
  BatchNorm updates the running variance with the biased batch variance, PyTorch and homura with
  the unbiased one; training losses don't depend on it.
- Decoder layer: pre-norm, rotary embedding, 32 heads, SwiGLU of width 11008; no KV cache, so
  sequence length 1 attends to one position. `homura-models` has no Llama model: each program
  builds the layer from its framework's operations (explicit attention: matmul, mask, softmax).
  The `sdpa` variants use the fused attention of PyTorch and Burn; homura has none.
- The decoder layer's training loss is the squared error summed over the 4096 features and
  averaged over the positions (MSE × 4096). With a plain mean, its gradients are around 1e-4 and
  their squares vanish in F16: AdamW diverges to NaN in homura, in Burn and in PyTorch's
  `foreach` and single-tensor implementations (not in its fused one). No other loss scaling is
  done. In pure F16 the fused and non-fused implementations still differ by a few percent.
- ResNet: torchvision's layout (`homura-models` ResNet, loaded under transformers' names;
  Burn's is written here from its own layers).
- PyTorch variants: `eager`, `compile` (`torch.compile`'s default mode), `-cl` (channels_last),
  `-sdpa`. Burn: `fusion` and `autotune` on, autotune level at its default. Building Burn with
  `--no-default-features` turns fusion off.
- Burn's fusion may skip work whose result is dropped unsynchronized, so its program keeps every
  result alive until the synchronization that ends the timing.
- The PyTorch wheels run on their own ROCm libraries from the virtual environment; the Rust
  programs on the system's `/opt/rocm`.
- Run-to-run drift between sessions is 3–6%; smaller differences are ties.
