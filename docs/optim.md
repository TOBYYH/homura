# Optimizers

[API guide](README.md)

`homura::optim` provides optimizers that update `nn::Parameter` values using gradients from a
backward pass.

| Section | API covered |
| --- | --- |
| Optimizer selection | `Sgd`, `Adam`, `AdamW`, `SgdOptions`, and `AdamOptions`. |
| Training steps | `Optimizer::zero_grad` and `Optimizer::step`. |
| Parameter groups | `ParamGroup` and `TypedOptimizer` for per-group options. |
| Saving and restoring optimizer state | `OptimizerStateDict`, `Optimizer::state_dict`, and `Optimizer::load_state_dict`. |

See [Neural networks](nn.md) for collecting model parameters and [Checkpoint I/O](io.md) for
writing a training checkpoint that includes both model and optimizer state.
