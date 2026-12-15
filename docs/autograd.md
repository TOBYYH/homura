# Automatic differentiation

[API guide](README.md)

Tensor methods expose gradient state and start backward passes. The `homura::autograd` module
provides explicit gradient queries, gradient modes, and custom differentiable operations.

| Section | API covered |
| --- | --- |
| Gradient state | `Tensor::requires_grad_`, `Tensor::grad`, `Tensor::retain_grad`, and `Tensor::detach`. |
| Backward and accumulation | `Tensor::backward`, `Tensor::backward_with`, `autograd::backward`, and `BackwardOptions`. |
| Explicit and higher-order gradients | `autograd::grad`, `grad_array`, and `GradOptions`, including graph creation and retention. |
| Recording modes | `no_grad`, `enable_grad`, `with_no_grad`, and `GradModeGuard`. |
| Custom operations and gradient checks | `Function`, `ForwardContext`, `BackwardContext`, `gradcheck`, and `gradgradcheck`. |

See [Tensors](tensors.md) for views and in-place operations, and [Optimizers](optim.md) for
clearing parameter gradients between training steps.
