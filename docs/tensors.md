# Tensors

[API guide](README.md)

`homura::Tensor` is an n-dimensional array with a shape, dtype, and device. Tensor constructors,
option types, and standalone operations such as `concat` are available at the `homura` crate root.

## Creation

For constructors that take a shape, pass an array or slice of `usize`, a `Vec<usize>`, a `Shape`,
or `()` for a scalar. A scalar has zero dimensions and one element. A shape with a dimension
of size zero has zero elements.

| Input | Constructors | Default dtype |
| --- | --- | --- |
| Scalar or nested data | `tensor`, `tensor_with` | `tensor` maps Rust `f64` to `default_dtype()` and `i32` to `I64`. Other types retain their dtype. `tensor_with` preserves the Rust element dtype when its options omit the dtype. |
| Flat data and a shape | `Tensor::from_slice`, `Tensor::from_vec` | The Rust element dtype. |
| Constants | `zeros`, `ones`, `full` | `zeros` and `ones` use `default_dtype()`. `full` uses `default_dtype()` for floats, `I64` for integers, and `Bool` for booleans. |
| Ranges and identity matrices | `arange`, `arange_step`, `linspace`, `eye` | `arange` and `arange_step` use `I64` for integer ranges and `default_dtype()` for floating-point ranges. `linspace` and `eye` use `default_dtype()`. |
| Random samples | `rand`, `randn`, `randint` | `rand` and `randn` use `default_dtype()` and require a floating-point dtype. `randint` defaults to `I64`. |

`tensor` and `tensor_with` infer the shape from nested arrays, vectors, or slices and panic on
ragged data. `from_slice` and `from_vec` require the value count to match the shape. `arange(end)`
starts at zero with step one. `arange_step(start, end, step)` excludes `end` and requires a
nonzero step in the direction of `end`. `linspace(start, end, steps)` includes both endpoints
when there are at least two steps. `eye(n)` creates an `n × n` identity matrix.

The `_with` constructors accept `TensorOptions`, a `DType`, a `Device`, or a tuple containing
both in either order. An omitted device uses `default_device()`, initially `Device::Cpu`.
The initial floating-point default is `DType::F32`. `zeros_like`, `ones_like`, `full_like`,
`rand_like`, and `randn_like` use the input's shape, dtype, and device. The methods `new_zeros`,
`new_ones`, and `new_full` inherit dtype and device while taking an explicit shape.

```rust
use homura::{DType, Device, Tensor, arange_step, tensor, tensor_with, zeros_with};

let inferred = tensor([[1, 2], [3, 4]]);
assert_eq!(inferred.shape(), [2, 2]);
assert_eq!(inferred.dtype(), DType::I64);

let exact = tensor_with([[1, 2], [3, 4]], Device::Cpu);
assert_eq!(exact.dtype(), DType::I32);
assert_eq!(Tensor::from_slice(&[1.0f64, 2.0], [2, 1]).dtype(), DType::F64);
assert_eq!(zeros_with([2, 2], (DType::F32, Device::Cpu)).dtype(), DType::F32);
assert_eq!(arange_step(5, 0, -2).to_vec::<i64>(), [5, 3, 1]);
```

`rand` samples uniformly from `[0, 1)`, `randn` samples from the standard normal distribution,
and `randint(low, high, shape)` samples integers uniformly from `[low, high)`. `randint_with`
checks that this interval is nonempty and representable in the requested dtype. `uniform_`
and `normal_` fill an existing floating-point tensor. `manual_seed` seeds the global generator
shared by the devices.

`try_zeros_with`, `try_ones_with`, and `try_full_with` return `Error::OutOfMemory` when the
device reports an allocation failure. Invalid arguments still panic, for example a shape whose
byte size exceeds `isize::MAX` or an out-of-range fill value on a device with data.

## Shape, dtype, and inspection

| Inspect | Methods |
| --- | --- |
| Dimensions | `shape()`, `num_dims()`, `num_elements()`, and `size(dim)`. `size(-1)` reads the last dimension of a tensor with at least one dimension. |
| Layout | `stride()` and `storage_offset()` both count elements. `is_contiguous()` checks for row-major storage without gaps, ignoring size-one dimensions. |
| Element type and placement | `dtype()`, `is_floating_point()`, `element_size()` in bytes, and `device()`. |
| Host values | `to_vec::<T>()` reads in logical row-major order. `item::<T>()` requires exactly one element, including a scalar or a tensor such as `[1, 1]`. |

The supported `DType` variants are `Bool`, `U8`, `I8`, `I16`, `I32`, `I64`, `F16`, `BF16`,
`F32`, and `F64`. Host reads require the corresponding Rust type from `Element`. `F16` and
`BF16` values can also be read as `f32`. `item` and `to_vec` synchronize queued ROCm work and
panic on meta tensors, which only carry metadata.

`Tensor::to` accepts a dtype, a device, or both through `TensorOptions`. Omitted fields keep
the current dtype or device. When both match, `to` returns another handle to the same tensor.
Otherwise it applies the requested dtype or device conversion. `try_to` returns device memory
failures as `Error::OutOfMemory`. Copying out of the meta device to a device with data panics.
See [Devices and runtime](runtime.md) for device configuration and synchronization.

```rust
use homura::{DType, Device, tensor};

let x = tensor([[1, 2], [3, 4]]);
let t = x.transpose(0, 1);
assert_eq!(t.size(-1), 2);
assert_eq!(t.stride().as_slice(), &[1, 2]);
assert_eq!(t.to_vec::<i64>(), [1, 3, 2, 4]);
assert_eq!(t.sum().to(DType::F32).item::<f32>(), 10.0);
assert_eq!(t.to(Device::Meta).shape(), [2, 2]);
```

## Storage and views

`Tensor::clone` makes another handle to the same tensor. Both handles share data and gradient
state. `is_same` checks handle identity. A view has its own layout and shares the underlying
storage, so writes to the selected elements also affect the source. `deep_clone` copies the
values into independent contiguous storage and preserves the connection for backpropagation.
`contiguous` returns a handle to the original tensor when it is already contiguous and copies
otherwise.

| Operation | Result |
| --- | --- |
| `view`, `reshape`, `flatten` | `view` requires a compatible layout. `reshape` returns a view when the layout permits and a contiguous copy otherwise. `view` and `reshape` each accept one inferred dimension `-1`. `flatten(start_dim, end_dim)` uses `reshape` to merge an inclusive range of dimensions. |
| `transpose`, `permute` | Views that swap two axes or reorder all axes. `permute` requires every axis to appear once. |
| `squeeze`, `squeeze_dim`, `unsqueeze` | Remove all size-one axes, remove selected size-one axes, or insert a size-one axis. An empty axis list in `squeeze_dim` keeps every axis. |
| `select`, `narrow` | Views that remove an axis by choosing one position or keep an axis by taking a span. |
| `expand`, `expand_as` | Views that broadcast size-one axes and can add leading axes. `-1` in `expand` keeps the size of an existing axis. |
| `unfold` | A sliding window view of one axis. For an axis of length `n`, that axis counts `(n - size) / step + 1` windows, and a new final axis of length `size` holds each window. The step must be positive. |
| `split`, `split_with_sizes`, `chunk` | Partition an axis into views. `split_with_sizes` requires the sizes to sum to the axis length. `chunk` can return fewer pieces than requested. |
| `as_strided` | A view with an explicit shape, strides, and absolute storage offset in elements. The shape and strides must have equal rank, and each addressed element must fit within storage. |
| `repeat`, `flip` | Create copies with tiled values or reversed axes. |

`view` and `reshape` require the same element count and panic when `-1` is ambiguous, such as
`[0, -1]` on an empty tensor. Writes to overlapping layouts, such as expanded axes of stride
zero or overlapping `unfold` windows, can panic because multiple logical elements refer to one
storage location.

```rust
use homura::arange;

let x = arange(6).view([2, -1]);
let alias = x.clone();
let copy = x.deep_clone();
assert!(x.is_same(&alias));
x.narrow(0, 1, 1).fill_(9);
assert_eq!(alias.to_vec::<i64>(), [0, 1, 2, 9, 9, 9]);
assert_eq!(copy.to_vec::<i64>(), [0, 1, 2, 3, 4, 5]);

let transposed = copy.transpose(0, 1);
assert!(!transposed.is_contiguous());
assert_eq!(transposed.reshape([-1]).to_vec::<i64>(), [0, 3, 1, 4, 2, 5]);
```

## Indexing and mutation

`Tensor::index` takes an `IndexSpec`. Pass a single `IndexItem`, a tuple of up to eight items,
or a `Vec<TensorIndex>` for an index assembled at runtime.

| Index item | Behavior |
| --- | --- |
| Integer position | Selects and removes an axis. Negative positions count from the end. An out-of-range position panics. A zero-dimensional `I32` or `I64` tensor also selects one position. |
| Rust range or stepped range | Retains the axis. Negative bounds count from the end, out-of-range bounds are clamped, and a slice step must be positive. Open stepped ranges of the form `(start..).step_by(n)` require `i64` bounds. |
| `NewAxis`, `Ellipsis` | Insert a size-one axis or cover the remaining axes needed by the expression. At most one `Ellipsis` is allowed. |
| `I32` or `I64` tensor with one or more axes | Picks positions along one axis, including negative positions, and inserts the index tensor's shape. Several index tensors broadcast together. Their broadcast axes replace adjacent indexed axes in place, or move to the front when the indexed axes are separated. |
| `Bool` tensor or Rust `bool` | A mask must match the axes it covers and selects `true` entries in row-major order. A scalar bool inserts an axis of length one for `true` or zero for `false`. |

Basic indexing returns a view. Advanced indexing, including integer arrays and masks, returns
a copy. Index tensors for `index` may be on the CPU or the input device. On a meta input,
non-scalar meta integer indices work by shape alone. Meta masks and scalar meta indices
require values, so these cases panic.

```rust
use homura::{Ellipsis, NewAxis, arange, tensor};

let x = arange(6).view([2, 3]);
assert_eq!(x.index((Ellipsis, -1)).to_vec::<i64>(), [2, 5]);
assert_eq!(x.index((0, NewAxis, ..)).shape(), [1, 3]);

let rows = tensor([1, 0, 1]);
let picked = x.index(&rows);
picked.fill_(9);
assert_eq!(x.to_vec::<i64>(), [0, 1, 2, 3, 4, 5]);
assert_eq!(x.index(&x.greater(2)).to_vec::<i64>(), [3, 4, 5]);
```

For assignment, `index_put` returns a new tensor and `index_put_` writes into the receiver.
These methods accept tensor indices, full slices `..`, and at most one `Ellipsis`, with at
least one tensor index. They reject scalar bool masks and treat scalar integer tensors as
advanced indices. The replacement values must match the receiver's dtype and device and
broadcast to the selected shape. When indices repeat, `index_put_accumulate` and
`index_put_accumulate_` add all contributions. Plain assignment leaves the winning write
unspecified. `index_put_` and `index_put_accumulate_` also reject indices or values that may
share memory with the receiver.

Use `index_select` to take slices along an axis using a scalar or 1-D integer index. `gather`
selects positions along an axis with an output shaped like its index tensor and uses indices
on the same device. Both methods require `I32` or `I64` indices with nonnegative positions.
`index_add` and `scatter_add` accumulate contributions at indexed positions.

Methods ending in `_`, such as `add_`, `relu_`, `copy_`, and `fill_`, write to the receiver and return
`&Self`. In-place arithmetic requires the broadcast result to have the receiver's existing
shape and the result dtype to pass `can_cast` for the receiver's dtype. `copy_` broadcasts its
source and handles dtype and device conversion. In grad mode, recorded writes to a leaf
requiring gradients or a view are rejected. A backward pass can also reject a saved tensor
whose storage was modified in place. See
[Automatic differentiation](autograd.md).

```rust
use homura::{tensor, zeros};

let x = zeros([4]);
x.index_put_accumulate_(&tensor([1, 3, 1]), &tensor(2.0));
assert_eq!(x.to_vec::<f32>(), [0.0, 4.0, 0.0, 2.0]);
```

## Computation

### Elementwise operations

Use borrowed operands such as `&a + &b` and `&x * 2.0` to keep both tensor handles available.
Tensor methods such as `add`, `mul`, `pow`, `exp`, and `relu` also return result tensors.
Binary elementwise operations align shapes from the right. Aligned dimensions must be equal
or one must have size one, and missing leading dimensions act like size-one dimensions.
Tensor operands for binary elementwise operations must share a device. Rust scalar operands
are applied on the tensor's device.

Arithmetic selects a common dtype based on the operand categories `Bool`, integer, and float.
Within a category, tensors with dimensions take precedence over zero-dimensional tensors,
which take precedence over Rust scalars. Use `promote_types` to combine two `DType` values
directly. True division with an integral or bool common dtype uses `default_dtype()`.
Comparisons such as `greater` and `equal` produce `Bool` tensors, and `where_` selects from two
broadcastable operands using a `Bool` condition.

### Reductions, matrix products, and joining tensors

| Operation | Shape and dtype rules |
| --- | --- |
| `sum`, `prod`, `mean`, and axis-specific variants | Full reductions return scalars. In methods that accept a dimension list, such as `sum_dim` and `mean_dim`, an empty list selects every axis. `keepdim` retains reduced axes at size one. `sum` and `prod` produce `I64` for integer or bool inputs, and `mean` requires a floating-point input. |
| `max_dim`, `min_dim`, `argmax_dim`, `argmin_dim` | `max_dim` and `min_dim` return `ValuesAndIndices`, with `I64` indices. The `arg*` methods return just the indices. Ties choose the first occurrence. |
| `var`, `std`, `var_dim`, `std_dim` | Compute variance or standard deviation on floating-point inputs with an explicit degrees-of-freedom correction. |
| `all`, `any`, `all_dim`, `any_dim` | Test whether all or any values are nonzero. The result uses `Bool`, or `U8` for a `U8` input. |
| `softmax`, `log_softmax` | Normalize along one axis of a floating-point tensor, preserving the shape and dtype. |
| `matmul` | Inputs must be at least 1-D, share dtype and device, and agree on the contracting dimension. `[M, K] × [K, N]` gives `[M, N]`. Two vectors give a scalar dot product. One vector omits its added row or column axis from the result. In higher ranks, leading batch dimensions broadcast. |
| `concat`, `stack` | `concat` joins along an existing axis, requires all other dimensions to match, and skips 1-D empty inputs when joining values. `stack` inserts a new axis and requires all input shapes to match. Both require at least one input, use a common device, and promote the dtype. |

```rust
use homura::{concat, stack, tensor};

let x = tensor([[1.0, 2.0], [3.0, 4.0]]);
let bias = tensor([10.0, 20.0]);
let y = &x + &bias;
assert_eq!(y.to_vec::<f32>(), [11.0, 22.0, 13.0, 24.0]);
assert_eq!(y.sum_dim(1, true).shape(), [2, 1]);
assert_eq!(x.matmul(&tensor([1.0, 2.0])).to_vec::<f32>(), [5.0, 11.0]);
assert_eq!(concat(&[&x, &y], 0).shape(), [4, 2]);
assert_eq!(stack(&[&x, &y], 0).shape(), [2, 2, 2]);
```
