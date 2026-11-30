//! Version counters around `Module::to` and failed loads, which the public API doesn't show,
//! `Module::try_to`'s all-or-nothing conversion under injected allocation failures (M4 step 11),
//! and `#[derive(Module)]` inside the crate.

use super::{Member, Module, Parameter, StateDict, Visitor};
use crate::Tensor;
use crate::{DType, Device};

fn bumped(values: &[f32], writes: usize) -> Parameter {
    let p = Parameter::new(crate::tensor(values.to_vec()));
    let _guard = crate::no_grad();
    for _ in 0..writes {
        p.add_(0.0);
    }
    p
}

#[test]
fn conversion_continues_the_version_in_new_storage() {
    let w = bumped(&[1.0, 2.0], 3);
    w.set_grad(Some(crate::ones([2])));
    let grad = w.grad().unwrap();
    let alias = w.detach();
    assert_eq!((w.version(), grad.version()), (3, 0));
    [w.clone()].to(DType::F64);
    // The gradient was replaced by a new tensor; the old one is untouched.
    assert_eq!(
        (w.version(), grad.version(), w.grad().unwrap().version()),
        (4, 0, 0)
    );
    // The old storage keeps its version; the alias doesn't share the new one.
    assert_eq!(alias.version(), 3);
    {
        let _guard = crate::no_grad();
        w.add_(1.0);
    }
    assert_eq!((w.version(), alias.version()), (5, 3));
    [w.clone()].to(Device::Meta);
    assert_eq!(w.version(), 6);
}

#[test]
fn failed_loads_and_conversions_keep_every_version() {
    let a = bumped(&[1.0, 2.0], 1);
    let b = bumped(&[1.0, 2.0], 2);
    let modules: Vec<Parameter> = vec![a.clone(), b.clone()];
    let versions = |ps: &[&Parameter]| ps.iter().map(|p| p.version()).collect::<Vec<_>>();
    let before = versions(&[&a, &b]);

    let sd: StateDict = [
        ("0", crate::ones([2])),
        ("1", crate::zeros_with([2], Device::Meta)),
    ]
    .into_iter()
    .collect();
    assert!(modules.load_state_dict(&sd).is_err());
    assert_eq!(versions(&[&a, &b]), before);

    let x = crate::ones([2]);
    x.requires_grad_(true);
    b.set_grad(Some(&x * 1.0));
    let failed = std::panic::catch_unwind(|| modules.to(DType::F64));
    assert!(failed.is_err());
    assert_eq!(versions(&[&a, &b]), before);
    assert_eq!(a.dtype(), DType::F32);
    b.set_grad(None);

    // A target too large for the dtype is found before anything is converted, on the meta
    // device without allocating.
    let mixed = Mixed {
        a: Parameter::new(crate::ones_with([1], Device::Meta)),
        huge: crate::zeros_with([isize::MAX as usize / 2], (DType::F16, Device::Meta)),
    };
    let before = (mixed.a.version(), mixed.huge.version());
    let failed = std::panic::catch_unwind(|| mixed.to(DType::F64));
    assert!(failed.is_err());
    assert_eq!((mixed.a.version(), mixed.huge.version()), before);
    assert_eq!(
        (mixed.a.dtype(), mixed.huge.dtype()),
        (DType::F32, DType::F16)
    );

    // A successful load bumps each target once per key.
    let sd: StateDict = [("0", crate::ones([2])), ("1", crate::ones([2]))]
        .into_iter()
        .collect();
    modules.load_state_dict(&sd).unwrap();
    assert_eq!(versions(&[&a, &b]), [2, 3]);
}

struct Mixed {
    a: Parameter,
    huge: Tensor,
}

impl Module for Mixed {
    fn visit<'a>(&'a self, v: &mut dyn Visitor<'a>) {
        self.a.visit_as("a", v);
        self.huge.visit_as("huge", v);
    }
}

impl Member for Mixed {
    fn visit_as<'a>(&'a self, name: &str, v: &mut dyn Visitor<'a>) {
        v.module(name, self, None);
    }
}

/// The expansion names the crate `::homura`, which `extern crate self` declares here.
#[derive(super::Module)]
struct Derived {
    weight: Parameter,
    #[module(non_persistent)]
    cache: Tensor,
}

#[test]
fn modules_derive_inside_the_crate() {
    let m = Derived {
        weight: Parameter::new(crate::zeros([1])),
        cache: crate::zeros([1]),
    };
    assert_eq!(m.state_dict().keys().collect::<Vec<_>>(), ["weight"]);
    assert_eq!(m.named_buffers()[0].0, "cache");
}

/// A module with every kind of tensor `Module::try_to` converts: a parameter whose `.grad` is
/// another parameter of the module (taken when checked), the same parameter under two keys, a
/// strided parameter (its conversion needs a contiguous copy), a parameter without `.grad`, a
/// non-persistent buffer and an integer buffer.
#[derive(super::Module)]
pub(crate) struct Transaction {
    pub(crate) w: Parameter,
    pub(crate) w_again: Parameter,
    pub(crate) g: Parameter,
    pub(crate) strided: Parameter,
    pub(crate) b: Parameter,
    #[module(non_persistent)]
    pub(crate) cache: Tensor,
    pub(crate) count: Tensor,
}

impl Transaction {
    /// The module on the CPU in F32, moved to `device`.
    pub(crate) fn new(device: Device) -> Transaction {
        let w = Parameter::new(crate::tensor(vec![1.5f32, -2.0, 0.25]));
        let g = Parameter::new(crate::tensor(vec![0.5f32, 3.0, -1.0]));
        let strided = Parameter::new(crate::zeros([2, 3]));
        let b = Parameter::new(crate::tensor(vec![-0.0f32, 7.0]));
        let m = Transaction {
            w_again: w.clone(),
            w,
            g,
            strided,
            b,
            cache: crate::tensor(vec![1e-3f32, 2e30]),
            count: crate::tensor(vec![3i64]),
        };
        m.to(device);
        // A transposed [3, 2] in storage that nothing else uses.
        let source = crate::arange_with(6, (DType::F32, device)).reshape([3, 2]);
        let data = source.transpose(0, 1).data();
        drop(source);
        m.strided.set_data(data);
        assert!(!m.strided.is_contiguous());
        m.w.set_grad(Some(m.g.as_tensor().clone()));
        m.strided
            .set_grad(Some(crate::full_with([2, 3], 0.125, device)));
        m
    }

    fn tensors(&self) -> [&Tensor; 6] {
        [
            self.w.as_tensor(),
            self.g.as_tensor(),
            self.strided.as_tensor(),
            self.b.as_tensor(),
            &self.cache,
            &self.count,
        ]
    }
}

/// What `Module::try_to` must leave unchanged when it fails: for each tensor its identity,
/// dtype, device, bytes, version and data generation, and the same of its `.grad` with its
/// `requires_grad`.
#[derive(Debug, PartialEq)]
pub(crate) struct Snapshot(Vec<TensorState>);

#[derive(Debug, PartialEq)]
struct TensorState {
    id: usize,
    dtype: DType,
    device: Device,
    bytes: Vec<u8>,
    version: u64,
    data_gen: u64,
    grad: Option<Box<TensorState>>,
    requires_grad: bool,
}

fn bytes(t: &Tensor) -> Vec<u8> {
    let c = t.detach().to(Device::Cpu).contiguous();
    crate::backend::read_bytes(&c.data())
}

fn tensor_state(t: &Tensor) -> TensorState {
    TensorState {
        id: t.id(),
        dtype: t.dtype(),
        device: t.device(),
        bytes: bytes(t),
        version: Tensor::version(t),
        data_gen: t.data_gen(),
        grad: t.grad().map(|g| Box::new(tensor_state(&g))),
        requires_grad: t.requires_grad(),
    }
}

impl Snapshot {
    pub(crate) fn of(m: &Transaction) -> Snapshot {
        Snapshot(m.tensors().into_iter().map(tensor_state).collect())
    }
}

/// Converts a fresh [`Transaction`] on `source` to `target` with the `n`-th allocation on each
/// of `fault_devices` failing, for n = 1, 2, ... until it succeeds: every failure must return
/// `Error::OutOfMemory` for that device and leave the module as it was, an old graph still
/// runs, and `memory_allocated` (the ROCm device's `allocated`, when given) is back where it
/// was. Then the converted module must equal one converted by `Module::to`, with the same
/// tensors, versions and data generations one past the old, new `.grad` tensors with the old
/// `requires_grad`, and old graphs refused. Returns the number of allocations of the
/// conversion for each fault device.
#[track_caller]
pub(crate) fn check_try_to_is_all_or_nothing(
    source: Device,
    target: crate::TensorOptions,
    fault_devices: &[Device],
    memory_allocated: &dyn Fn() -> Option<u64>,
) -> Vec<u32> {
    use crate::storage::alloc_faults::{clear, fail_nth};
    let mut counts = vec![];
    for &fault in fault_devices {
        let m = Transaction::new(source);
        let before = Snapshot::of(&m);
        // A graph of `b`, recorded before: runs after every failure, not after the conversion.
        let old = (&*m.b * 2.0).sum();
        let allocated = memory_allocated();
        let mut n = 1;
        loop {
            assert!(n < 200, "no success after {n} failed allocations");
            fail_nth(fault, n);
            let result = m.try_to(target);
            clear();
            match result {
                Ok(()) => break,
                Err(crate::Error::OutOfMemory(e)) => {
                    assert_eq!(
                        e.device(),
                        fault,
                        "{fault}: the refusal of allocation {n} is reported for another device"
                    );
                    assert!(
                        e.requested() > 0,
                        "{fault}: allocation {n} reported 0 requested bytes"
                    );
                }
                Err(e) => panic!("not out of memory: {e}"),
            }
            assert_eq!(
                Snapshot::of(&m),
                before,
                "{fault}: allocation {n} failed and changed the module"
            );
            assert_eq!(
                memory_allocated(),
                allocated,
                "{fault}: allocation {n} leaked"
            );
            n += 1;
        }
        counts.push(n - 1);
        assert!(n > 1, "{fault}: the conversion allocated nothing there");

        // Converted like `Module::to`, keeping the tensors and the `requires_grad` of `.grad`.
        let reference = Transaction::new(source);
        reference.to(target);
        let after = Snapshot::of(&m);
        let expected = Snapshot::of(&reference);
        for ((a, b), e) in after.0.iter().zip(&before.0).zip(&expected.0) {
            // Every tensor at the target, not only like `to`: floats in the target dtype.
            let dtype = match target.dtype {
                Some(dtype) if b.dtype.is_floating_point() => dtype,
                _ => b.dtype,
            };
            assert_eq!(
                (a.dtype, a.device),
                (dtype, target.device.unwrap_or(b.device))
            );
            assert_eq!(a.id, b.id);
            assert_eq!((a.dtype, a.device, &a.bytes), (e.dtype, e.device, &e.bytes));
            // Only a tensor whose dtype or device changes gets new data.
            let changed = usize::from((e.dtype, e.device) != (b.dtype, b.device));
            assert_eq!(
                (a.version, a.data_gen),
                (b.version + changed as u64, b.data_gen + changed as u64)
            );
            assert_eq!(a.requires_grad, b.requires_grad);
            match (&a.grad, &b.grad, &e.grad) {
                (None, None, None) => {}
                (Some(a), Some(b), Some(e)) => {
                    assert_ne!(a.id, b.id, "the .grad is a new tensor");
                    assert_eq!((a.dtype, a.device, &a.bytes), (e.dtype, e.device, &e.bytes));
                    assert_eq!(a.requires_grad, b.requires_grad);
                }
                _ => panic!("a .grad appeared or disappeared"),
            }
        }
        assert_eq!(m.w.id(), m.w_again.id());
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| old.backward()));
        assert!(refused.is_err(), "an old graph ran after the conversion");
    }
    counts
}

#[test]
fn try_to_converts_all_or_nothing_on_the_cpu() {
    // F32 -> F64 on the CPU: the new data of every tensor and `.grad`, and the contiguous copy.
    let counts =
        check_try_to_is_all_or_nothing(Device::Cpu, DType::F64.into(), &[Device::Cpu], &|| None);
    // 4 parameters, 1 float buffer, 2 `.grad`s (the integer buffer keeps its dtype).
    assert!(counts[0] >= 7, "{counts:?}");
}

#[test]
fn failed_try_to_leaves_an_old_graph_working() {
    use crate::storage::alloc_faults::{clear, fail_nth};
    let m = Transaction::new(Device::Cpu);
    let old = (&*m.b * 2.0).sum();
    fail_nth(Device::Cpu, 3);
    assert!(matches!(
        m.try_to(DType::F64),
        Err(crate::Error::OutOfMemory(_))
    ));
    clear();
    old.backward();
    assert_eq!(m.b.grad().unwrap().to_vec::<f32>(), [2.0, 2.0]);
}

#[test]
fn try_to_panics_like_to_before_allocating() {
    use crate::storage::alloc_faults::{clear, fail_nth};
    let m = Transaction::new(Device::Cpu);
    let before = Snapshot::of(&m);
    // Any allocation would fail and be returned: a panic shows that the checks come first.
    let message = |r: std::thread::Result<crate::Result<()>>| match r {
        Err(e) => e.downcast_ref::<String>().cloned().unwrap_or_default(),
        Ok(_) => panic!("no panic"),
    };
    fail_nth(Device::Cpu, 1);
    let integer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.try_to(DType::I32)));
    clear();
    assert!(message(integer).starts_with("Module::try_to only accepts floating point dtypes"));
    let history = crate::ones([2]);
    history.requires_grad_(true);
    m.b.set_grad(Some(&history * 1.0));
    fail_nth(Device::Cpu, 1);
    let grad_history =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.try_to(DType::F64)));
    clear();
    let text = message(grad_history);
    assert!(
        text.starts_with("Module::try_to can't convert parameter \"b\": its .grad has a history"),
        "{text}"
    );
    m.b.set_grad(None);
    assert_eq!(Snapshot::of(&m), before);
}
