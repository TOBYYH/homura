# Benchmarks: homura, PyTorch and Burn on one GPU

This page compares homura's ROCm backend with PyTorch (eager and `torch.compile`) and Burn on the
same machine, with the programs, inputs and statistics described below. The programs are in
[`benches/compare`](../benches/compare), so that anyone with a gfx1201 GPU can repeat the
measurements. Unless stated otherwise, the numbers on this page come from one full run on 2026-12-05; the
complete per-case tables of that run are in [benchmark-results.md](benchmark-results.md).

## Summary

What the measurements support:

- **Start-up and first calls are far faster.** From process start to the first result, homura
  needs 0.25–0.96 s with empty caches and 0.13–0.82 s with filled ones. PyTorch eager needs
  1.5–8.8 s (cold) and 1.3–2.3 s (warm), `torch.compile` 2.9–15.3 s and 2.0–3.5 s, Burn 5.6–47 s and
  0.6–6.2 s. A new input shape costs homura 1–13 ms, where `torch.compile` recompiled a decoder
  layer for up to 386 s.
- **Deployment is small.** homura's executable is 59 MiB and, besides system libraries, loads
  the 178 MiB of the system's ROCm runtime. The PyTorch environment is 6.7 GiB, of which 3.5 GiB
  were loaded. homura does not use libtorch, hipBLASLt, rocBLAS or MIOpen. A clean release build
  takes 78 s (Burn: 123 s).
- **ResNet-50 training, small-model training and batch-1 ResNet inference are faster than PyTorch
  eager.** ResNet-50 training steps (batch 32) are 1.09–1.29× faster than eager in all six
  configurations, and 1.11–1.18× faster than `torch.compile` in F32 and BF16 (0.92–0.93× in F16).
  ResNet-18 inference is slower than eager in F32 at batch 8 and 32 (0.78×, 0.87×) and in F16 at
  batch 32 (0.92×). Convolutions and matrix products are on median 1.07–2.2× faster than PyTorch's
  MIOpen and hipBLASLt, with slower shapes in most groups (listed below).
- **Small jobs need less VRAM than in PyTorch eager**, and large training jobs need about as
  much.
- **Results repeat exactly across processes.** Three independent processes gave bitwise equal
  outputs, losses and final losses in every measured case. PyTorch eager did too in this setup;
  `torch.compile` and Burn did not.

What it does not support: homura is **not** faster everywhere. A decoder layer of a Llama 7B
model trains at 0.67–0.89× the speed of PyTorch eager, and runs half-precision inference with 512
tokens at 0.64–0.66× of its speed. In half-precision ResNet inference, `torch.compile` is 1.2–1.6×
faster, because it fuses the normalization, the activation and the residual addition, which homura
does not do yet (every operation runs a kernel of its own). The causes of each loss are in
[Where homura is behind](#where-homura-is-behind-and-why).

## Setup

| | |
| --- | --- |
| GPU | AMD Radeon AI PRO R9700 (gfx1201), power limit 240 W |
| System | Linux 7.3.6 (Fedora 44), CPU processes pinned to cores 0–7 |
| ROCm | 10.2.0, HIP 7.17.26434 (`/opt/rocm/core-10.2`) |
| homura | commit `38ba0df` (the 0.5.0 release plus the ROCm performance work of the next release), `rocm` feature, release build, Rust 1.100.0 |
| PyTorch | 2.15.0+rocm10.2.0 with torchvision 0.29.2, Triton 3.9.0, Python 3.13.15; eager and `torch.compile` (default mode); the wheel's own ROCm libraries (hipBLASLt, MIOpen) |
| Burn | 0.22.1 (cubecl 0.11.4) with the `rocm`, `fusion` and `autotune` features, default autotune level |

Two settings were needed for Burn to build on ROCm 10.2, without changing its source: HIP 7.14
bindings (the newest it has) on the 7.17 runtime, and ROCm's lld as the linker. They are in
`benches/compare/burn/.cargo/config.toml`.

## Method

**Cases.** The cases are the programs' own `cases.py`:

| group | cases |
| --- | --- |
| inference | ResNet-18 and ResNet-50 (batch 1, 8, 32; F32 and F16); one decoder layer of Llama 2 7B size (`hidden=4096`, `ffn=11008`, 32 heads) at batch 1 with 1, 128 and 512 tokens (F32, F16, BF16), without a KV cache |
| training | one step (`zero_grad`, forward, loss, backward, optimizer step) of an MLP (784-512-512-10, batch 128), a small CNN (batch 64), ResNet-50 (batch 32; SGD and AdamW; F32, F16, BF16) and the decoder layer (128 tokens; AdamW; F32, F16, BF16) |
| new shape | the first call of an input shape the process hasn't seen, after warming up on another |
| start-up | process start to the first result, with empty and with filled caches |
| matrix products | 59 shapes per dtype (F32, F16, BF16): squares from 1024³ to 4096³ and shapes of the 7B layer with `M` of 1, 16 and 128, each in the layouts NN, NT, TN and TT, batched attention (NN and NT), the implicit matrix products of ResNet's convolutions (NN) |
| convolutions | forward pass of 16 convolutions of ResNet-18 and ResNet-50 (also depthwise and grouped ones) at batch 1 and 32, in F32, F16 and BF16 |

**Same inputs, same arithmetic.** The three programs read the same weights and inputs from
safetensors files. Before any timing, the analysis compares 64 output elements of every case and
the losses of the first three training steps with PyTorch eager: all 736 comparisons were within
tolerance. PyTorch ran without TF32 or any reduced-precision matrix product (`allow_tf32=False`,
`matmul_precision="highest"`), and there is no autocast in any program: an F16 case keeps its
parameters and activations in F16. PyTorch ran with `cudnn.benchmark=False` and without
deterministic algorithms (the defaults), AdamW with `fused=True`, tensors in NCHW (`channels_last`
variants were measured and are in the full tables; they were not faster). Differences in
accumulation remain: homura accumulates reductions, normalization statistics and softmax on the GPU
in F64 so that they equal the CPU's results, PyTorch uses F32. The decoder layer is built from each
framework's basic operations (explicit attention); a variant with the fused attention of PyTorch
and Burn is in the full tables (homura has no fused attention yet). The training loss of the layer
is the squared error summed over the features and averaged over positions, because with a plain
mean the gradients vanish in F16 and AdamW diverges in every framework except PyTorch's fused
implementation.

**Timing.** Every case ran in its own process, after a warm-up of 5 runs, 30 timed runs per
measurement, in three rounds that alternated between the frameworks (plus an unrecorded first
round that fills the on-disk caches, so that autotuning and compilation fall outside the
timings). Rounds are separate processes. This page uses the median of the three rounds of
**back to back** time: 30 runs submitted without waiting, in 3 bursts after one untimed burst, each
burst ended by one synchronization, divided by the number of runs. The tables with each run
synchronized (**latency**) are in the full tables: the ratios against eager are mostly higher
than the back-to-back ones, against Burn they are higher for matrix products and lower for
convolutions, and the conclusions do not change. Matrix products also have a **cold** time, after
reading a 256 MiB buffer so that operands aren't in the cache. A difference of less than 6% is
called a tie: drift between sessions on this machine, in earlier measurements, was 3–6%. Between
the rounds, the median spread of `back to back` times was 0.9%; the GPU junction temperature
peaked at 85 °C and the mean power of a process was 19–229 W.

**Caches.** All on-disk caches (Triton, Inductor, comgr, MIOpen, Burn's autotune database) were
redirected into the benchmark's own directory; the start-up and new-shape groups empty them before
every process. The operating system's page cache was not dropped. On a cold start the HIP runtime
itself compiles a few small kernels with comgr, in all three programs.

**Memory and sizes.** *Process peak VRAM* is the driver's account of the process's VRAM, sampled
every 10 ms (`vram_process_peak`); *allocated peak* is what the framework reports (homura's and
PyTorch's allocator statistics; Burn doesn't report one). Deployment size is the size of the
program plus the shared libraries it had mapped (taken from a run), or of the whole Python
environment.

**Short kernels and GPU clocks.** The GPU raises and lowers its clock in steps. A kernel of less
than about 0.1 ms that follows a long pause on the CPU can run at a lower clock, and the 2 ms of a
timing loop may not be enough to raise it. The effect shows in homura and in PyTorch (the same
1024³ matrix product ran in 0.171, 0.078, 0.044 and 0.046 ms in four processes of homura, and PyTorch's
latency of one case crossed 0.05–0.17 ms within one process). PyTorch pauses 92–268 ms on the
first call of a 1024³ matrix product in a new layout; the two cases it affected
(`gemm_bf16_tn_1024³`, `gemm_f16_tt_1024³`) show PyTorch 3.4–4.1× slower than homura in the
median table, while at full clock PyTorch took 0.0246–0.0248 ms, slightly less than homura. For
this reason no 1024³ case is used as evidence in the text, and the cold (256 MiB) matrix product
times, which are steadier (median spread 0.8%), are given next to the hot ones.

## Results

In the tables of this section, the number in parentheses is the other framework's time divided by
homura's: above 1, homura is faster, and **bold** marks the cases where homura is more than 6%
slower. Times are milliseconds.

### Models

Inference, back to back time per forward pass:

| case | homura | PyTorch eager | `torch.compile` | Burn |
| --- | ---: | ---: | ---: | ---: |
| `resnet18_infer_f32_b1` | 0.722 | 1.02 (1.41×) | 0.809 (1.12×) | 3.97 (5.50×) |
| `resnet18_infer_f32_b8` | 2.25 | **1.76 (0.78×)** | **1.47 (0.66×)** | 46.7 (20.77×) |
| `resnet18_infer_f32_b32` | 7.11 | **6.16 (0.87×)** | **5.22 (0.73×)** | 182 (25.61×) |
| `resnet18_infer_f16_b1` | 0.568 | 0.750 (1.32×) | **0.458 (0.81×)** | 0.922 (1.62×) |
| `resnet18_infer_f16_b8` | 1.22 | 1.33 (1.09×) | **0.809 (0.66×)** | 1.69 (1.39×) |
| `resnet18_infer_f16_b32` | 3.36 | **3.10 (0.92×)** | **2.06 (0.61×)** | 4.50 (1.34×) |
| `resnet50_infer_f32_b1` | 2.03 | 2.73 (1.34×) | 2.13 (1.05×) | 6.70 (3.30×) |
| `resnet50_infer_f32_b8` | 6.37 | 6.87 (1.08×) | **5.67 (0.89×)** | 64.2 (10.07×) |
| `resnet50_infer_f32_b32` | 23.2 | 28.0 (1.21×) | 22.2 (0.96×) | 246 (10.60×) |
| `resnet50_infer_f16_b1` | 1.38 | 1.97 (1.43×) | **1.15 (0.84×)** | 1.89 (1.37×) |
| `resnet50_infer_f16_b8` | 3.09 | 3.50 (1.13×) | **2.02 (0.65×)** | 3.24 (1.05×) |
| `resnet50_infer_f16_b32` | 10.2 | 10.4 (1.02×) | **6.73 (0.66×)** | 9.90 (0.97×) |
| `llama_infer_f32_s1` | 1.65 | **1.51 (0.92×)** | **1.47 (0.90×)** | 1.99 (1.21×) |
| `llama_infer_f32_s128` | 2.98 | 4.18 (1.40×) | 4.04 (1.35×) | 4.56 (1.53×) |
| `llama_infer_f32_s512` | 11.1 | 10.7 (0.96×) | **10.3 (0.93×)** | 19.2 (1.73×) |
| `llama_infer_f16_s1` | 0.805 | 0.772 (0.96×) | **0.717 (0.89×)** | 1.02 (1.27×) |
| `llama_infer_f16_s128` | 1.18 | 1.13 (0.96×) | **0.869 (0.74×)** | 1.40 (1.19×) |
| `llama_infer_f16_s512` | 4.32 | **2.76 (0.64×)** | **2.24 (0.52×)** | 4.12 (0.95×) |
| `llama_infer_bf16_s1` | 0.804 | 0.778 (0.97×) | **0.726 (0.90×)** | 1.02 (1.27×) |
| `llama_infer_bf16_s128` | 1.18 | 1.13 (0.96×) | **0.871 (0.74×)** | 1.42 (1.20×) |
| `llama_infer_bf16_s512` | 4.23 | **2.78 (0.66×)** | **2.27 (0.54×)** | 4.15 (0.98×) |

Training, back to back time per step:

| case | homura | PyTorch eager | `torch.compile` | Burn |
| --- | ---: | ---: | ---: | ---: |
| `mlp_train_sgd_f32_b128` | 0.448 | 0.562 (1.25×) | 0.630 (1.40×) | **0.382 (0.85×)** |
| `mlp_train_adamw_f32_b128` | 0.459 | 0.555 (1.21×) | 0.657 (1.43×) | 0.467 (1.02×) |
| `cnn_train_sgd_f32_b64` | 1.29 | 1.54 (1.19×) | 1.52 (1.18×) | 1.95 (1.51×) |
| `cnn_train_adamw_f32_b64` | 1.30 | 1.54 (1.19×) | 1.53 (1.17×) | 1.98 (1.52×) |
| `resnet50_train_sgd_f32_b32` | 84.5 | 105 (1.24×) | 99.5 (1.18×) | 678 (8.02×) |
| `resnet50_train_sgd_f16_b32` | 44.2 | 48.5 (1.10×) | **41.1 (0.93×)** | 163 (3.70×) |
| `resnet50_train_sgd_bf16_b32` | 44.8 | 58.0 (1.29×) | 50.1 (1.12×) | 166 (3.69×) |
| `resnet50_train_adamw_f32_b32` | 84.8 | 106 (1.25×) | 100 (1.18×) | 688 (8.11×) |
| `resnet50_train_adamw_f16_b32` | 43.9 | 47.9 (1.09×) | **40.6 (0.92×)** | 164 (3.72×) |
| `resnet50_train_adamw_bf16_b32` | 45.4 | 58.2 (1.28×) | 50.3 (1.11×) | 166 (3.66×) |
| `llama_train_f32_s128` | 23.5 | **20.8 (0.89×)** | **20.4 (0.87×)** | 24.5 (1.04×) |
| `llama_train_f16_s128` | 13.7 | **9.11 (0.67×)** | **8.57 (0.63×)** | **8.95 (0.65×)** |
| `llama_train_bf16_s128` | 12.1 | **9.39 (0.77×)** | **8.80 (0.73×)** | **9.19 (0.76×)** |

Burn runs the ResNets with its own BatchNorm and convolution layers; its ResNet-18 F32 results
(46.7 ms at batch 8) are far slower than the other frameworks'. Disabling Burn's fusion didn't
change ResNet-50 (ResNet-18 was not checked separately) and the program makes no host read-backs
in the timed region, but no Burn-specific tuning was attempted, and they may reflect how Burn runs
on ROCm 10.2 with HIP 7.14 bindings rather than what it can do on this GPU.

### Convolutions and matrix products

The median of homura's speed relative to PyTorch eager and to Burn over the shapes of each group
(back to back time), and the number of shapes in which homura is more than 6% faster or slower:

| operator | shapes | vs PyTorch eager | vs Burn |
| --- | ---: | --- | --- |
| Convolution forward, batch 1, F32 | 16 | 1.58× (14 faster, 1 slower) | 5.08× (16 faster, 0 slower) |
| Convolution forward, batch 1, F16 | 16 | 2.04× (14 faster, 1 slower) | 5.56× (16 faster, 0 slower) |
| Convolution forward, batch 1, BF16 | 16 | 2.20× (16 faster, 0 slower) | 6.23× (16 faster, 0 slower) |
| Convolution forward, batch 32, F32 | 16 | 1.21× (9 faster, 4 slower) | 6.62× (16 faster, 0 slower) |
| Convolution forward, batch 32, F16 | 16 | 1.20× (11 faster, 3 slower) | 2.59× (16 faster, 0 slower) |
| Convolution forward, batch 32, BF16 | 16 | 1.45× (15 faster, 0 slower) | 2.73× (16 faster, 0 slower) |
| Matrix product, F32 | 59 | 1.16× (39 faster, 4 slower) | 2.38× (57 faster, 1 slower) |
| Matrix product, F16 | 59 | 1.09× (32 faster, 13 slower) | 1.75× (59 faster, 0 slower) |
| Matrix product, BF16 | 59 | 1.08× (31 faster, 11 slower) | 1.74× (59 faster, 0 slower) |

Matrix products, 256 MiB evicted before each run (cold):

| operator | shapes | vs PyTorch eager | vs Burn |
| --- | ---: | --- | --- |
| Matrix product, F32 | 59 | 1.25× (44 faster, 4 slower) | 2.46× (59 faster, 0 slower) |
| Matrix product, F16 | 59 | 1.09× (36 faster, 4 slower) | 2.11× (59 faster, 0 slower) |
| Matrix product, BF16 | 59 | 1.09× (36 faster, 7 slower) | 2.19× (59 faster, 0 slower) |

Single operators were measured with PyTorch eager and Burn only. The 59-shape matrix product rows
above include the four 1024³ layouts; excluding them (55 shapes per dtype), the back-to-back
medians against PyTorch eager are 1.21× in F32 (38 faster, 4 slower), 1.09× in F16 (30 faster, 12
slower) and 1.07× in BF16 (28 faster, 11 slower). Shapes where homura is more than 6% slower than
eager (back to back time):

- convolutions at batch 32: the 7×7 stride-2 stem in F32 (0.64×), 3×3 stride-1 64→64 at 56×56
  (F32 0.65×, F16 0.65×), 128→128 at 28×28 (F32 0.70×, F16 0.74×), 256→256 at 14×14 in F16
  (0.76×), 64→128 stride-2 in F32 (0.87×); at batch 1: 3×3 64→64 in F32 (0.79×), 128→128 in F16
  (0.88×);
- matrix products: tall and thin im2col-like shapes (`401408×64×147` F32 0.57×, half precision
  0.88×; `100352×64×256` half precision 0.66×; `100352×64×576` F32 0.81×), `1568×512×4608` in half
  precision (0.82×), batched `512×128×512` ×32 in half precision (0.83×), half-precision 2048³
  and 4096³ in NT and TT (0.81–0.90×), NN 4096³ (0.91×) and F16 TN 2048³ (0.94×), F16 NT 1024³
  (0.92×, a case within the clock effect described above), `128×4096×4096` in half precision TT and TN
  (0.81–0.90×) and F32 `1×11008×4096` NT and TT (0.89×; Burn is faster on the TT case, 0.92×).

### Start-up, first calls and new shapes

Process start to the first result (reading the weights and the inputs included), median of three
rounds, milliseconds:

| case | caches | homura | PyTorch eager | `torch.compile` | Burn |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet-18 inference, F32, batch 1 | empty | 572 | 2744 | 6115 | 5605 |
| | filled | 442 | 1867 | 2786 | 592 |
| ResNet-18 inference, F16, batch 1 | empty | 591 | 3438 | 7206 | 10547 |
| | filled | 461 | 2275 | 3169 | 1074 |
| Llama layer inference, F32, 1 token | empty | 577 | 2114 | 3799 | 7547 |
| | filled | 443 | 1788 | 2153 | 1898 |
| MLP training step, F32 | empty | 252 | 1456 | 2929 | 11083 |
| | filled | 127 | 1328 | 2048 | 849 |
| ResNet-50 training step, F32, batch 32 | empty | 959 | 8812 | 15342 | 47099 |
| | filled | 820 | 2183 | 3527 | 6214 |

With filled caches, Burn still needs 0.6–6.2 s: it stores the decisions of its autotuner and
some metadata (230 KB), but not compiled kernels, so each process compiles every kernel again
with HIPRTC.

The first run in a process (caches filled), over the 21 inference and 13
training cases:

| | homura | PyTorch eager | `torch.compile` | Burn |
| --- | ---: | ---: | ---: | ---: |
| inference, ms | 60–85 | 205–1119 | 495–2048 | 373–2474 |
| training step, ms | 76–134 | 187–1726 | 546–2737 | 787–7178 |

The first call of an input shape that the process has not seen (7 shapes per case: median /
maximum, milliseconds):

| case | homura | PyTorch eager | `torch.compile` | Burn |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18, F32 | 1.8 / 3.6 | 18 / 2782 | 163 / 2781 | 112 / 2075 |
| ResNet-18, F16 | 1.1 / 1.9 | 175 / 2336 | 181 / 2732 | 42 / 4722 |
| Llama layer, F32 | 4.6 / 7.8 | 5.1 / 531 | 5.0 / 225752 | 1129 / 5967 |
| Llama layer, F16 | 1.7 / 13 | 2.1 / 531 | 1.2 / 386276 | 3322 / 13127 |

The two `torch.compile` maxima are real: the second new sequence length makes it recompile with
dynamic shapes, 222 s of it in Triton's kernel compiler (31 kernels), also with one compile thread.

### Memory

Peak VRAM of the process in MiB (the driver's account), median of three rounds:

| case | homura | PyTorch eager | `torch.compile` | Burn |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 inference, F32, batch 1 | 288 | 513 | 499 | 312 |
| ResNet-50 inference, F32, batch 32 | 838 | 942 | 807 | 727 |
| Llama layer inference, F16, 1 token | 610 | 779 | 773 | 1341 |
| Llama layer inference, F16, 512 tokens | 746 | 905 | 880 | 1341 |
| MLP training step, SGD, F32 | 229 | 407 | 396 | 215 |
| small CNN training step, SGD, F32 | 297 | 637 | 652 | 358 |
| ResNet-50 training step, SGD, F32, batch 32 | 3690 | 3826 | 3625 | 9699 |
| ResNet-50 training step, SGD, F16, batch 32 | 1942 | 2259 | 2384 | 4860 |
| Llama layer training step, F32 | 3585 | 3602 | 3577 | 3952 |
| Llama layer training step, F16 | 1912 | 2099 | 2076 | 2391 |

Small jobs need less VRAM than in PyTorch, most likely because PyTorch's runtime and its caching
allocator take a share that doesn't depend on the job (we did not measure this). Burn is below
homura in two cases (ResNet-50 F32 batch 32 inference and the MLP), about 20% above it with the
small CNN, about twice as high with the decoder layer's inference, and far above it in the
ResNet-50 training steps. Large jobs need about the same as PyTorch; ResNet-50 F32 batch 32
inference needs 4% more than `torch.compile` (838 against 807 MiB). Counting
only what the allocators hand to tensors, homura is a little higher at large batch sizes
(ResNet-50 SGD F32 training: 3047 MiB against PyTorch eager's 2920 MiB).

### Deployment and build

| | homura | PyTorch | Burn |
| --- | ---: | ---: | ---: |
| program | 59.0 MiB | – | 244.6 MiB |
| system ROCm libraries loaded | 177.9 MiB | – | 179.0 MiB |
| other system libraries loaded | 7.4 MiB | 9.2 MiB | 7.4 MiB |
| Python packages loaded (PyTorch and others / ROCm) | – | 1.58 GiB / 1.91 GiB | – |
| whole Python environment | – | 6.71 GiB | – |
| clean release build, 24 threads, dependencies downloaded | 77.6 s (501 MiB in `target`) | – | 122.5 s (2.83 GiB) |

homura and Burn link the system's HIP runtime (`libamdhip64.so`) and run on the ROCm installation
of the machine, while PyTorch's wheels bring their own copy of ROCm, hipBLASLt and MIOpen. The
sizes are therefore not the same thing: the ROCm runtime of the system is needed by the first two
as well, and is not part of an application's own deployment if the target machine has it.

### Reproducibility across processes

With the same build, GPU, inputs and seeds, three independent processes gave, for homura, bitwise
equal results in all 304 output checks, all 17 sets of first-three-step training losses and all 13
final losses after 35 steps. PyTorch eager (with its defaults, `cudnn.benchmark=False`) did the
same. `torch.compile` drifted in ResNet-50 F32 training (the first three losses of AdamW differed
by up to 7.3e-3, SGD by up to 9.8e-3, and the final losses too), and Burn differed in 2 of 304
output checks and in 2 of 17 loss sets (6.6e-7 to 6.2e-6).

## Where homura is behind, and why

The losses above were profiled with `rocprofv3 --kernel-trace`, in the way described here: each
case ran twice (30 and 60 runs) with the same warm-up, and the kernels' times were subtracted by
name, which leaves the time and the number of dispatches of exactly 70 runs. These are **GPU
kernel times**, not the back-to-back times of the tables (which also contain the time in which the
GPU waits for the next dispatch); they show where the difference comes from. The profiling
scripts are not part of the repository.

| cause | affected results | size |
| --- | --- | --- |
| **No operator fusion.** Every operation runs a kernel: batch norm, ReLU and the residual addition in ResNet, the rotary embedding, RMSNorm (about 8 kernels) and SwiGLU in the decoder layer, `cross_entropy` (about 25 dispatches). Batch norm in inference is two kernels, the backward of ReLU two. | half-precision ResNet and decoder-layer inference against `torch.compile`; MLP against Burn; small-batch and decode cases, which are limited by dispatches (ResNet-50 F16 batch 1 inference: 246 kernels against 113, 0.92 ms of the GPU waiting) | ResNet-50 F16 batch 32: normalization, ReLU, addition and pooling take 5.77 ms in homura, 1.65 ms in `torch.compile`'s fused kernels |
| **F64 accumulation** of softmax, reductions and batch-norm statistics, to equal the CPU's results. RDNA4 has few FP64 units, and PyTorch accumulates in F32. | decoder layer with 512 tokens; batch-norm statistics in ResNet-50 training (which is still faster) | softmax of the 512-token layer 0.88 ms against 0.045 ms in PyTorch eager; about 4 ms of ResNet-50 F16 training (estimated) |
| **Weight gradients of linear layers are copied in transposed form** (the gradient of `x @ W.T` is not contiguous, and accumulating it into an empty `.grad` copies it); PyTorch computes it directly in the weight's layout. | decoder-layer training, and (estimated) all of its F32 gap | 7 copies per layer: 1.78 ms in F16, 6.02 ms in F32 |
| **Half-precision AdamW** reads and writes 2 bytes per element and rounds after each tensor operation of the update (the contract of its results), 340–420 GB/s against 565 GB/s for PyTorch's fused one. | half-precision decoder-layer training | F16 layer: 8.3 ms against 5.0 ms |
| **MIOpen's Winograd assembly kernels and hipBLASLt's tiles** are better than homura's kernels in a few shapes: 3×3 convolutions in half precision (homura has no half-precision Winograd), stride-2 and stem convolutions in F32, and tall and thin or very large half-precision matrix products. | the slow shapes listed above; ResNet-18 F32 inference | ResNet-18 F32 batch 32: convolutions 4.51 ms against 4.01 ms |
| **Smaller items**: the weights of the Winograd convolutions are transformed again on every inference (0.13 ms for ResNet-18), and max pooling is not vectorized (F16 0.43 ms against 0.18 ms). | ResNet-18 inference | 0.1–0.25 ms |

Without these, homura's matrix products and convolutions are mostly not the cause: inside the
layer and the networks they are as fast as or faster than PyTorch's (per forward pass of the
decoder layer, matrix products take 2.50 ms against 3.91 ms in F32 with 128 tokens, and 2.17 ms
against 2.23 ms in F16 with 512 tokens; ResNet-50 batch-32 convolutions with their helper
kernels take 11.4 ms against 17.2 ms in F32, and 3.90 ms against 4.77 ms in F16 compared with
`torch.compile`). The two items that are neither fusion nor F64 accumulation (the weight-gradient
copy and the half-precision AdamW kernel) cost 5.1 ms of the F16 decoder-layer training step,
about as much as the 4.7 ms by which it is behind PyTorch eager in that profile (4.6 ms in the
table above; the layer's matrix products are faster, 2.21 ms against 3.16 ms).

## Limits of these measurements

- One GPU model, one machine, one day, ROCm 10.2 only; the cases are the ones listed above. Other
  shapes, batch sizes or models may rank differently.
- The decoder layer is a single layer without a KV cache, built from basic operations in each
  framework; it is not an end-to-end language model benchmark.
- PyTorch's `torch.compile` runs in its default mode; other modes (e.g. `max-autotune`) were not
  measured. Burn was run with default settings on a ROCm version it doesn't officially list.
- From earlier measurements on this machine, session-to-session drift is 3–6%. The median spread
  between the three rounds of back to back times was 0.9% (p90 12.9%), but it exceeded 10% in 6
  of homura's 307 cases, 23 of PyTorch eager's, 2 of 34 `torch.compile` cases and 83 of Burn's,
  mostly short kernels, for the reason given in "Short kernels and GPU clocks".
- homura's F64 accumulation and PyTorch's F32 accumulation give different results, so "same
  output" means equal within a tolerance, not bitwise.

## Reproducing

```console
cd benches/compare
python3 run.py data      # weights and inputs, about 1.2 GB
python3 run.py build     # the homura and Burn programs
python3 run.py run       # every group, 3 rounds
python3 summarize.py --csv summary.csv ../../target/bench-compare/results/<run>
python3 resources.py size ../../target/bench-compare/results/<run>
python3 resources.py build-time
```

The [README of `benches/compare`](../benches/compare/README.md) lists the requirements (a gfx1201
GPU, ROCm 10.2, a PyTorch environment, Rust 1.95 for Burn) and the options. A full run took
2 h 04 min on the machine above, which should otherwise be idle.
