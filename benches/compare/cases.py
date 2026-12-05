"""The cases of the comparison. Every program parses the case names; this file lists them.

    resnet{18,50}_infer_{dtype}_b{N}
    resnet50_train_{sgd,adamw}_{dtype}_b32
    llama_infer_{dtype}_s{S}          one decoder layer at batch 1, no KV cache
    llama_train_{dtype}_s{S}          forward, MSE loss, backward, AdamW step
    {mlp,cnn}_train_{sgd,adamw}_f32_b{N}
    gemm_{dtype}_{nn,nt,tn,tt}_{M}x{N}x{K}[_b{B}]
    conv_{dtype}_i{in}_o{out}_k{k}_s{s}_p{p}_g{groups}_h{size}_b{B}
    newshape_{resnet18,llama}_{dtype}
"""

HALF = ("f16", "bf16")

LLAMA_SHAPES = [(4096, 4096), (11008, 4096), (4096, 11008)]  # (N, K)
# Implicit GEMMs of ResNet-50's convolutions at batch 32.
RESNET_GEMMS = [
    (100352, 256, 64), (100352, 64, 256), (100352, 64, 576), (25088, 128, 1152),
    (6272, 256, 2304), (1568, 512, 4608), (401408, 64, 147),
]
# (in, out, kernel, stride, padding, groups, input size)
CONVS = [
    (3, 64, 7, 2, 3, 1, 224), (64, 64, 3, 1, 1, 1, 56), (64, 128, 3, 2, 1, 1, 56),
    (128, 128, 3, 1, 1, 1, 28), (256, 256, 3, 1, 1, 1, 14), (512, 512, 3, 1, 1, 1, 7),
    (64, 64, 1, 1, 0, 1, 56), (256, 64, 1, 1, 0, 1, 56), (64, 256, 1, 1, 0, 1, 56),
    (256, 512, 1, 2, 0, 1, 56), (512, 128, 1, 1, 0, 1, 28), (1024, 2048, 1, 2, 0, 1, 14),
    (2048, 512, 1, 1, 0, 1, 7),
    (128, 128, 3, 1, 1, 128, 56), (512, 512, 3, 1, 1, 512, 14), (256, 256, 3, 1, 1, 32, 28),
]


def inference():
    resnet = [f"resnet{d}_infer_{t}_b{b}"
              for d in (18, 50) for t in ("f32", "f16") for b in (1, 8, 32)]
    llama = [f"llama_infer_{t}_s{s}" for t in ("f32",) + HALF for s in (1, 128, 512)]
    return resnet + llama


def training():
    small = [f"{m}_train_{o}_f32_b{b}"
             for m, b in (("mlp", 128), ("cnn", 64)) for o in ("sgd", "adamw")]
    resnet = [f"resnet50_train_{o}_{t}_b32"
              for t in ("f32",) + HALF for o in ("sgd", "adamw")]
    llama = [f"llama_train_{t}_s128" for t in ("f32",) + HALF]
    return small + resnet + llama


def newshape():
    return [f"newshape_{m}_{t}" for m in ("resnet18", "llama") for t in ("f32", "f16")]


def gemm(dtype):
    cases = []
    for trans in ("nn", "nt", "tn", "tt"):
        cases += [f"gemm_{dtype}_{trans}_{n}x{n}x{n}" for n in (1024, 2048, 4096)]
        cases += [f"gemm_{dtype}_{trans}_{m}x{n}x{k}"
                  for m in (1, 16, 128) for n, k in LLAMA_SHAPES]
    # Attention with 32 heads of 128: the scores (NT) and the values (NN).
    for s in (128, 512):
        cases += [f"gemm_{dtype}_nt_{s}x{s}x128_b32", f"gemm_{dtype}_nn_{s}x128x{s}_b32"]
    cases += [f"gemm_{dtype}_nn_{m}x{n}x{k}" for m, n, k in RESNET_GEMMS]
    return cases


def conv(dtype):
    return [f"conv_{dtype}_i{i}_o{o}_k{k}_s{s}_p{p}_g{g}_h{h}_b{b}"
            for b in (1, 32) for i, o, k, s, p, g, h in CONVS]


# Process start to the first result, with empty and with filled caches.
STARTUP = ["resnet18_infer_f32_b1", "resnet18_infer_f16_b1", "llama_infer_f32_s1",
           "mlp_train_adamw_f32_b128", "resnet50_train_adamw_f32_b32"]

# framework -> variants. `sdpa` replaces the explicit attention of the Llama layer with the
# framework's fused attention; `cl` is channels_last (convolutional models).
VARIANTS = {
    "torch": ["eager", "compile", "eager-sdpa", "compile-sdpa", "eager-cl", "compile-cl"],
    "homura": ["default"],
    "burn": ["default", "sdpa"],
}


def applies(framework, variant, case):
    """Whether the variant of the framework measures the case."""
    if variant.endswith("sdpa"):
        return case.startswith("llama_")
    if variant.endswith("-cl"):
        return case.startswith(("resnet", "cnn_"))
    if variant == "compile":
        return not case.startswith(("gemm_", "conv_"))
    return True
