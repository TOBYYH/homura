//! The [`Tensor`] type.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use crate::autograd::{AutogradMeta, ViewInfo};
use crate::backend;
use crate::shape::{contiguous_strides, is_contiguous};
use crate::storage::{Fill, Storage};
use crate::{DType, Device, Element, Shape, Strides};

mod convert;
mod create;
mod fmt;
mod index;
mod view;

pub(crate) use convert::{conversion_error, convert_data, try_convert_data};
pub use create::*;
pub use index::{Ellipsis, IndexItem, IndexSpec, NewAxis, TensorIndex};
pub(crate) use view::{select_position, slice_bounds};

/// An n-dimensional array with reference semantics, like a PyTorch tensor.
///
/// `Clone` copies the handle, not the data: the clone refers to the same tensor, and in-place
/// operations through either handle are visible through both, just like `y = x` in Python. The
/// clone shares the autograd state too: history, `requires_grad` and `.grad`. Use
/// [`Tensor::deep_clone`] for PyTorch's `x.clone()`.
///
/// Programming errors (mismatched shapes, dtypes or devices) panic with PyTorch's error messages.
///
/// `{:?}` prints a tensor like PyTorch's `repr`, including the autograd suffix
/// `grad_fn=<MulBackward0>` or `requires_grad=True`:
///
/// ```
/// let x = homura::tensor([1.0, 2.0]);
/// x.requires_grad_(true);
/// assert_eq!(format!("{x:?}"), "tensor([1., 2.], requires_grad=True)");
/// assert_eq!(format!("{:?}", &x * 2.0), "tensor([2., 4.], grad_fn=<MulBackward0>)");
/// ```
///
/// # Threads
///
/// `Tensor` is `Send + Sync`. Reading tensors from several threads and operating on distinct
/// tensors in parallel need no synchronization. In-place operations are not atomic, though: if
/// several threads mutate tensors that share storage, or one mutates while another reads, the
/// results are unspecified (updates can be lost) but memory-safe. As in PyTorch, synchronize such
/// accesses yourself, for example with a `Mutex`.
#[derive(Clone)]
pub struct Tensor(Arc<TensorImpl>);

struct TensorImpl {
    data: RwLock<TensorData>,
    /// `None` for tensors that don't take part in autograd. Lock it only briefly: never run a
    /// tensor operation or take another tensor's lock while holding it.
    autograd: Mutex<Option<AutogradMeta>>,
    /// Set when the tensor is created as a view of another one; never changes afterwards, so it
    /// is read without a lock.
    view: Option<ViewInfo>,
    /// The number of times the data was replaced (`set_data`, `assign_data`), changed while the
    /// data lock is held for writing. Graphs and views recorded before a replacement compare it
    /// with the value they recorded and refuse the new data.
    data_gen: AtomicU64,
}

/// A weak handle to a tensor: it doesn't keep the tensor alive. Saved tensors use it to describe
/// the original in error messages, nodes to find the tensors whose gradient they store
/// (`retain_grad`), and tests to check when tensors are destroyed.
#[derive(Clone)]
pub(crate) struct WeakTensor(std::sync::Weak<TensorImpl>);

impl WeakTensor {
    pub(crate) fn upgrade(&self) -> Option<Tensor> {
        self.0.upgrade().map(Tensor)
    }

    /// Whether this is a handle to `t`.
    pub(crate) fn points_to(&self, t: &Tensor) -> bool {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(&t.0))
    }
}

/// How a tensor's elements are placed in its storage.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub shape: Shape,
    pub strides: Strides,
    /// Offset of the first element, in elements.
    pub offset: usize,
}

/// A snapshot of a tensor's data: storage, layout and dtype.
#[derive(Clone, Debug)]
pub(crate) struct TensorData {
    pub storage: Arc<Storage>,
    pub layout: Layout,
    pub dtype: DType,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tensor>();
};

impl Layout {
    pub fn contiguous(shape: Shape) -> Layout {
        let strides = contiguous_strides(&shape);
        Layout {
            shape,
            strides,
            offset: 0,
        }
    }

    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    pub fn is_contiguous(&self) -> bool {
        is_contiguous(&self.shape, &self.strides)
    }

    /// Whether the elements along dimension `dim` are closer together in memory than those along
    /// every other dimension, although dimensions that aren't of size 1 follow it in the shape:
    /// the channels of an NHWC image seen as `[N, C, H, W]`, for example, but no dimension of a
    /// contiguous layout. Results laid out alike, with `dim` innermost
    /// ([`uninit_with_innermost`](Tensor::uninit_with_innermost)), are written line by line along
    /// `dim` instead of element by element across memory.
    pub fn is_innermost(&self, dim: usize) -> bool {
        // A 0-D layout has no dimension 0, which softmax still accepts.
        let (Some(&n), Some(&stride)) = (self.shape.get(dim), self.strides.get(dim)) else {
            return false;
        };
        let line = n.saturating_mul(stride);
        n > 1
            && self.shape[dim + 1..].iter().any(|&n| n > 1)
            && (0..self.shape.len())
                .all(|d| d == dim || self.shape[d] <= 1 || self.strides[d] >= line)
    }

    /// This layout with dimension `from` moved to position `to` of the result.
    pub fn move_dim(&self, from: usize, to: usize) -> Layout {
        let mut l = self.clone();
        let (n, stride) = (l.shape.remove(from), l.strides.remove(from));
        l.shape.insert(to, n);
        l.strides.insert(to, stride);
        l
    }

    /// This layout with a dimension of size 1 inserted at position `dim` (at most the number of
    /// dimensions).
    pub fn unsqueeze(&self, dim: usize) -> Layout {
        let mut l = self.clone();
        // The stride of a size-1 dimension is never used to address memory; fall back to 1 in
        // the unlikely case that PyTorch's choice doesn't fit.
        let stride = if dim < l.shape.len() {
            l.shape[dim].checked_mul(l.strides[dim]).unwrap_or(1)
        } else {
            1
        };
        l.shape.insert(dim, 1);
        l.strides.insert(dim, stride);
        l
    }

    /// Broadcasts this layout to `shape` by giving new and size-1 dimensions a stride of 0.
    #[track_caller]
    pub fn expand_to(&self, shape: &Shape) -> Layout {
        let n = shape.len();
        let m = self.shape.len();
        assert!(
            m <= n,
            "cannot broadcast shape {:?} to {:?}",
            self.shape,
            shape
        );
        let mut strides = vec![0; n];
        for i in 0..m {
            let (src, dst) = (self.shape[i], shape[n - m + i]);
            if src == dst {
                strides[n - m + i] = self.strides[i];
            } else if src != 1 {
                panic!(
                    "The expanded size of the tensor ({dst}) must match the existing size ({src}) \
                     at non-singleton dimension {}. Target sizes: {:?}. Tensor sizes: {:?}",
                    n - m + i,
                    shape,
                    self.shape
                );
            }
        }
        Layout {
            shape: shape.clone(),
            strides: Strides::new(&strides),
            offset: self.offset,
        }
    }

    /// One past the largest element offset this layout touches (0 for an empty layout, which
    /// touches no memory), or `None` if that doesn't fit in `usize`.
    pub fn checked_end(&self) -> Option<usize> {
        if crate::shape::checked_num_elements(&self.shape)? == 0 {
            return Some(0);
        }
        self.shape
            .iter()
            .zip(self.strides.iter())
            .try_fold(self.offset, |acc, (&n, &s)| {
                acc.checked_add((n - 1).checked_mul(s)?)
            })?
            .checked_add(1)
    }

    /// The range of element offsets this layout can touch, or `None` if it has no elements.
    ///
    /// # Panics
    ///
    /// Panics if the range doesn't fit in `usize`; layouts of existing tensors always fit.
    pub fn span(&self) -> Option<(usize, usize)> {
        let end = self
            .checked_end()
            .expect("layout reaches beyond the addressable range");
        (end > 0).then_some((self.offset, end))
    }

    /// Panics unless every element of this layout, with elements of `item_size` bytes, lies
    /// inside a storage of `nbytes` bytes and the number of elements is representable.
    #[track_caller]
    pub fn check_bounds(&self, item_size: usize, nbytes: usize) {
        let needed = self
            .checked_end()
            .and_then(|end| end.checked_mul(item_size));
        if needed.is_none_or(|n| n > nbytes) {
            panic!(
                "setStorage: sizes {:?}, strides {:?}, storage offset {}, and itemsize \
                 {item_size} requiring a storage size of {} are out of bounds for storage of size \
                 {nbytes}",
                self.shape,
                self.strides,
                self.offset,
                needed.map_or("more than usize::MAX".to_string(), |n| n.to_string()),
            );
        }
    }

    /// The storage offset of index `i` along dimension `dim`.
    ///
    /// # Panics
    ///
    /// Panics if the offset doesn't fit in `usize`, which only happens for an index one past
    /// the end of a dimension with an unusually large stride.
    pub fn offset_at(&self, dim: usize, i: usize) -> usize {
        i.checked_mul(self.strides[dim])
            .and_then(|o| o.checked_add(self.offset))
            .expect("storage offset overflows usize")
    }

    /// This layout at index `i` along `dim`, with that dimension removed.
    pub fn select(&self, dim: usize, i: usize) -> Layout {
        let mut l = self.clone();
        l.offset = l.offset_at(dim, i);
        l.shape.remove(dim);
        l.strides.remove(dim);
        l
    }

    /// The `len` positions `start`, `start + step`, ... of this layout along `dim`.
    ///
    /// # Panics
    ///
    /// Panics if the new stride doesn't fit in `usize`.
    pub fn slice(&self, dim: usize, start: usize, len: usize, step: usize) -> Layout {
        let mut l = self.clone();
        l.offset = l.offset_at(dim, start);
        l.shape[dim] = len;
        // With fewer than two elements the stride is never used, and a huge step may not fit.
        if len > 1 {
            l.strides[dim] = l.strides[dim]
                .checked_mul(step)
                .expect("slice stride overflows usize");
        }
        l
    }

    /// Whether distinct indices of this layout might refer to the same storage element.
    ///
    /// Conservative: `false` means the elements are proven distinct. Dimensions of size greater
    /// than 1 are sorted by stride; the layout is distinct if each stride exceeds the largest
    /// offset reachable through the dimensions with smaller strides. This accepts contiguous and
    /// permuted tensors, stepped slices and empty layouts, but rejects some exotic `as_strided`
    /// layouts that happen to be distinct, such as sizes `[3, 2]` with strides `[2, 3]`.
    pub fn may_overlap_internally(&self) -> bool {
        if self.shape.contains(&0) {
            return false;
        }
        let mut dims: Vec<(usize, usize)> = self
            .shape
            .iter()
            .zip(self.strides.iter())
            .filter(|&(&n, _)| n > 1)
            .map(|(&n, &s)| (s, n))
            .collect();
        dims.sort_unstable();
        // The largest offset (relative to the first element) reachable so far.
        let mut reach: usize = 0;
        for (stride, n) in dims {
            if stride <= reach {
                return true;
            }
            // Fits: the layout of an existing tensor spans less than `usize::MAX`.
            reach += (n - 1) * stride;
        }
        false
    }
}

impl TensorData {
    pub fn device(&self) -> Device {
        self.storage.device()
    }

    /// Whether `self` and `other` may refer to the same memory without being the exact same view.
    pub fn partially_overlaps(&self, other: &TensorData) -> bool {
        if !Arc::ptr_eq(&self.storage, &other.storage) {
            return false;
        }
        let (Some((a0, a1)), Some((b0, b1))) = (self.layout.span(), other.layout.span()) else {
            return false;
        };
        let disjoint = a1 * self.dtype.size_in_bytes() <= b0 * other.dtype.size_in_bytes()
            || b1 * other.dtype.size_in_bytes() <= a0 * self.dtype.size_in_bytes();
        let same = self.dtype == other.dtype
            && self.layout.offset == other.layout.offset
            && self.layout.shape == other.layout.shape
            && self.layout.strides == other.layout.strides;
        !disjoint && !same
    }

    /// Whether `self` and `other` may refer to the same memory: they share a storage and the
    /// byte ranges they can touch intersect, including when they are the exact same view.
    /// Conservative: views that interleave without sharing an element, such as the even and the
    /// odd elements of a vector, count as sharing. Unlike
    /// [`partially_overlaps`](TensorData::partially_overlaps), views of nothing share nothing.
    pub fn may_share_memory(&self, other: &TensorData) -> bool {
        if !Arc::ptr_eq(&self.storage, &other.storage) {
            return false;
        }
        let (Some((a0, a1)), Some((b0, b1))) = (self.layout.span(), other.layout.span()) else {
            return false;
        };
        let (sa, sb) = (self.dtype.size_in_bytes(), other.dtype.size_in_bytes());
        a0 * sa < b1 * sb && b0 * sb < a1 * sa
    }

    /// The same data broadcast to `shape`.
    pub fn expand_to(&self, shape: &Shape) -> TensorData {
        TensorData {
            storage: self.storage.clone(),
            layout: self.layout.expand_to(shape),
            dtype: self.dtype,
        }
    }
}

/// The size in bytes of a new contiguous tensor of `shape` and `dtype`, or why it can't be
/// created: on every device, it must not exceed `isize::MAX`.
pub(crate) fn checked_nbytes(shape: &Shape, dtype: DType) -> Result<usize, String> {
    crate::shape::checked_num_elements(shape)
        .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| format!("a tensor of shape {shape:?} and dtype {dtype} would be too large"))
}

impl Tensor {
    pub(crate) fn from_data(data: TensorData) -> Tensor {
        Tensor::from_parts(data, None, None)
    }

    pub(crate) fn from_parts(
        data: TensorData,
        autograd: Option<AutogradMeta>,
        view: Option<ViewInfo>,
    ) -> Tensor {
        Tensor(Arc::new(TensorImpl {
            data: RwLock::new(data),
            autograd: Mutex::new(autograd),
            view,
            data_gen: AtomicU64::new(0),
        }))
    }

    /// How many times the data of this tensor was replaced (see `TensorImpl::data_gen`).
    pub(crate) fn data_gen(&self) -> u64 {
        self.0.data_gen.load(Ordering::Acquire)
    }

    /// Replaces the data under the data lock and counts the replacement, returning the old data
    /// (dropped by the caller, after the lock is released).
    pub(crate) fn replace_data(&self, data: TensorData, continue_version: bool) -> TensorData {
        let mut guard = self.0.data.write().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            guard.layout.shape, data.layout.shape,
            "internal error: replacing the data of a tensor with another shape"
        );
        if continue_version {
            data.storage.continue_version(guard.storage.version());
        }
        self.0.data_gen.fetch_add(1, Ordering::Release);
        std::mem::replace(&mut *guard, data)
    }

    /// The autograd state, locked. See `TensorImpl::autograd` for the locking rules.
    pub(crate) fn autograd_meta(&self) -> MutexGuard<'_, Option<AutogradMeta>> {
        self.0.autograd.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How this tensor is a view of another one, if it is.
    pub(crate) fn view_info(&self) -> Option<&ViewInfo> {
        self.0.view.as_ref()
    }

    /// Whether this is the only handle to the tensor: no other `Tensor` and no `WeakTensor`
    /// refers to it, so nothing else can reach it while the caller holds this handle.
    pub(crate) fn is_sole_handle(&self) -> bool {
        Arc::strong_count(&self.0) == 1 && Arc::weak_count(&self.0) == 0
    }

    /// A snapshot of the storage, layout and dtype.
    pub(crate) fn data(&self) -> TensorData {
        self.0
            .data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// A new contiguous tensor for an operation that writes every element before anything reads
    /// it: on a ROCm device its memory isn't zeroed first (zero on the CPU). Debug builds fill it
    /// with NaN for floating point dtypes, -1 (255 for `U8`) for integers and `true` for `Bool`,
    /// so that an element left unwritten shows in the tests. Use
    /// [`try_zeroed_on`](Tensor::try_zeroed_on) for an operation that relies on zeros.
    ///
    /// # Panics
    ///
    /// Panics if the size in bytes exceeds `isize::MAX`, on every device.
    #[track_caller]
    pub(crate) fn uninit_on(shape: Shape, dtype: DType, device: Device) -> Tensor {
        match Tensor::try_uninit_on(shape, dtype, device) {
            Ok(t) => t,
            Err(e) => e.raise(),
        }
    }

    /// Like [`uninit_on`](Tensor::uninit_on), but with dimension `dim` innermost in memory: the
    /// contiguous tensor whose last dimension it is, with that dimension moved to `dim`. For
    /// results computed from a tensor whose layout [is alike](Layout::is_innermost).
    ///
    /// # Panics
    ///
    /// Panics if the size in bytes exceeds `isize::MAX`, on every device.
    #[track_caller]
    pub(crate) fn uninit_with_innermost(
        shape: Shape,
        dim: usize,
        dtype: DType,
        device: Device,
    ) -> Tensor {
        let last = shape.len() - 1;
        let lines = Layout::contiguous(shape).move_dim(dim, last).shape;
        Tensor::uninit_on(lines, dtype, device).with_dim_moved(last, dim)
    }

    /// Like [`uninit_on`](Tensor::uninit_on), returning the device's refusal of the memory
    /// instead of panicking for it.
    ///
    /// # Panics
    ///
    /// Panics if the size in bytes exceeds `isize::MAX` (an argument error, not a refusal).
    #[track_caller]
    pub(crate) fn try_uninit_on(
        shape: Shape,
        dtype: DType,
        device: Device,
    ) -> Result<Tensor, crate::storage::AllocError> {
        // Every byte 0xff is a NaN of each floating point dtype and -1 of each signed integer
        // one; a `Bool` byte must be 0 or 1.
        let poison = if dtype == DType::Bool { 1 } else { 0xff };
        Tensor::try_alloc_on(shape, dtype, device, Fill::Unset { poison })
    }

    /// A new contiguous, zero-filled tensor, on every device, or the device's refusal of the
    /// memory.
    ///
    /// # Panics
    ///
    /// Panics if the size in bytes exceeds `isize::MAX` (an argument error, not a refusal).
    #[track_caller]
    pub(crate) fn try_zeroed_on(
        shape: Shape,
        dtype: DType,
        device: Device,
    ) -> Result<Tensor, crate::storage::AllocError> {
        Tensor::try_alloc_on(shape, dtype, device, Fill::Zero)
    }

    #[track_caller]
    fn try_alloc_on(
        shape: Shape,
        dtype: DType,
        device: Device,
        fill: Fill,
    ) -> Result<Tensor, crate::storage::AllocError> {
        let nbytes = match checked_nbytes(&shape, dtype) {
            Ok(nbytes) => nbytes,
            Err(e) => panic!("{e}"),
        };
        let storage = Arc::new(Storage::try_new(nbytes, device, fill)?);
        Ok(Tensor::from_data(TensorData {
            storage,
            layout: Layout::contiguous(shape),
            dtype,
        }))
    }

    /// A view of this tensor with `layout`, as the public view operations create it: unlike
    /// [`with_layout`](Tensor::with_layout), the result records its root base (see `ViewInfo`),
    /// so that it is known to share storage with it.
    ///
    /// # Panics
    ///
    /// Panics if the layout reaches outside the storage.
    #[track_caller]
    pub(crate) fn make_view(&self, layout: Layout) -> Tensor {
        crate::autograd::view_of(self, layout)
    }

    /// A new tensor that shares this tensor's storage with a different layout, without being
    /// recorded as a view of it: for an operation that reshapes a result it has just allocated,
    /// see `unsafe_view`. The public view operations use [`make_view`](Tensor::make_view).
    ///
    /// # Panics
    ///
    /// Panics if the layout reaches outside the storage. `make_view` checks the same, so the CPU
    /// kernels can rely on all layouts lying inside their storage.
    pub(crate) fn with_layout(&self, layout: Layout) -> Tensor {
        let data = self.data();
        layout.check_bounds(data.dtype.size_in_bytes(), data.storage.nbytes());
        Tensor::from_data(TensorData {
            storage: data.storage,
            layout,
            dtype: data.dtype,
        })
    }

    /// This tensor's elements with dimension `from` moved to position `to`, sharing its storage
    /// without being recorded as a view of it, like [`with_layout`](Tensor::with_layout).
    pub(crate) fn with_dim_moved(&self, from: usize, to: usize) -> Tensor {
        self.with_layout(self.layout().move_dim(from, to))
    }

    /// Creates a tensor from host data with an exact dtype.
    #[track_caller]
    pub(crate) fn from_host<T: Element>(values: &[T], shape: Shape, device: Device) -> Tensor {
        assert_eq!(
            values.len(),
            shape.num_elements(),
            "{} values can't fill a tensor of shape {:?}",
            values.len(),
            shape
        );
        let t = Tensor::uninit_on(shape, T::DTYPE, device);
        if device != Device::Meta {
            backend::write_host(&t.data(), values);
        }
        t
    }

    pub(crate) fn layout(&self) -> Layout {
        self.0
            .data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .layout
            .clone()
    }

    /// The size of each dimension.
    #[track_caller]
    pub fn shape(&self) -> Shape {
        self.0
            .data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .layout
            .shape
            .clone()
    }

    /// The size of dimension `dim` (negative values count from the end).
    #[track_caller]
    pub fn size(&self, dim: i64) -> usize {
        let shape = self.shape();
        shape[crate::shape::normalize_dim(dim, shape.len())]
    }

    /// The strides of each dimension, in elements.
    #[track_caller]
    pub fn stride(&self) -> Strides {
        self.layout().strides
    }

    /// Offset of the first element in the underlying storage, in elements.
    #[track_caller]
    pub fn storage_offset(&self) -> usize {
        self.layout().offset
    }

    /// Number of dimensions (PyTorch's `dim()`).
    #[track_caller]
    pub fn num_dims(&self) -> usize {
        self.shape().len()
    }

    /// Total number of elements (PyTorch's `numel()`).
    #[track_caller]
    pub fn num_elements(&self) -> usize {
        self.shape().num_elements()
    }

    /// The element type.
    #[track_caller]
    pub fn dtype(&self) -> DType {
        self.0.data.read().unwrap_or_else(|e| e.into_inner()).dtype
    }

    /// The device holding the data.
    #[track_caller]
    pub fn device(&self) -> Device {
        self.0
            .data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .device()
    }

    /// Whether the elements are laid out in row-major order without gaps.
    #[track_caller]
    pub fn is_contiguous(&self) -> bool {
        self.layout().is_contiguous()
    }

    /// Whether the dtype is a floating point type.
    #[track_caller]
    pub fn is_floating_point(&self) -> bool {
        self.dtype().is_floating_point()
    }

    /// Size of one element in bytes.
    #[track_caller]
    pub fn element_size(&self) -> usize {
        self.dtype().size_in_bytes()
    }

    /// Whether `self` and `other` are handles to the same tensor (Python's `x is y`).
    #[track_caller]
    pub fn is_same(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether writing to one of `self` and `other` may change the other: views of one storage
    /// whose elements lie in overlapping ranges.
    #[doc(hidden)]
    #[track_caller]
    pub fn may_share_memory(&self, other: &Tensor) -> bool {
        self.data().may_share_memory(&other.data())
    }

    /// An address that identifies this tensor while a handle to it is alive, for collections
    /// that deduplicate tensors by identity ([`is_same`](Tensor::is_same)).
    pub(crate) fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(crate) fn downgrade(&self) -> WeakTensor {
        WeakTensor(Arc::downgrade(&self.0))
    }

    /// The version counter of the storage, bumped by every in-place operation.
    pub(crate) fn version(&self) -> u64 {
        self.0
            .data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .storage
            .version()
    }

    /// Copies the data into a new contiguous tensor (PyTorch's `x.clone()`). The copy is
    /// connected to the graph: gradients flow through it to `self`.
    #[track_caller]
    pub fn deep_clone(&self) -> Tensor {
        let out = Tensor::from_data(crate::ops::clone_data(&self.data()));
        crate::autograd::formulas::deep_clone(self, &out);
        out
    }
}
