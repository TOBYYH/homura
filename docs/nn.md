# Neural networks

[API guide](README.md)

`homura::nn` provides the module tree, parameters, buffers, layers, and functional operations
used to build models.

| Section | API covered |
| --- | --- |
| Modules and traversal | `Module`, `Member`, `Parameter`, `Training`, `Module::named_parameters`, and `Module::named_buffers`. |
| Deriving a module | `#[derive(Module)]` via `homura::nn::Module`, with `#[module(...)]` attributes for naming, persistence, and versioning. |
| Layers and composition | `Linear`, `Conv2d`, `Embedding`, normalization and pooling layers, activations, `Sequential`, and `Forward`. |
| Functional operations and initialization | `nn::functional` for layers and losses, including `cross_entropy` and `mse_loss`, and `nn::init` for parameter initialization. |
| Model state and modes | `Module::train`, `Module::eval`, `StateDict`, `Module::state_dict`, `Module::load_state_dict`, and `LoadOptions`. |

See [Checkpoint I/O](io.md) for persisting state dicts and [Devices and runtime](runtime.md) for
moving modules between devices or dtypes.
