# Checkpoint I/O

[API guide](README.md)

`homura::load` and `homura::save` work with model state dicts. `homura::io` also exposes
format-specific functions and APIs for full checkpoints.

| Section | API covered |
| --- | --- |
| Model weights | `load` and `save` for safetensors and supported PyTorch `.pt` files. |
| Safetensors bytes and metadata | `load_safetensors_from_bytes`, `save_safetensors_to_bytes`, `safetensors_metadata`, and `save_safetensors_with_metadata`. |
| Sharded weights | `load_index`, `save_sharded`, and `ShardOptions`. |
| Full PyTorch checkpoints | `load_value`, `save_value`, `Value`, `Dict`, and `Key`. |
| Memory-mapped loading | `unsafe io::load_mmap` and `unsafe io::load_index_mmap`. Mapped files must remain unchanged while tensors use them. |

See [Neural networks](nn.md) for applying a state dict to a module and
[Pretrained models](models.md) for resolving model repositories.
