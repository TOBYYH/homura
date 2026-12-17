//! M4 step 3: the optimizers' steps on a ROCm GPU. The multi-step and edge-value cases of M2
//! step 4a (`tests/golden/m2_optim*.safetensors`, which the CPU matches bit for bit) run with the
//! parameters, gradients and state on the GPU; the step counts of Adam and AdamW stay on the
//! CPU, as in PyTorch without `capturable`. The `F32` and `F64` cases must give the golden bits.
//! A GPU step of `F16` or `BF16` tensors computes in `F32` and rounds each tensor it writes once
//! (decision D34, M5 step 1), where PyTorch's per-tensor kernels and the CPU round after every
//! operation: those cases must give, bit for bit, the `F32` step of the CPU on the widened
//! values, rounded to the dtype (`Shadow`).
#![cfg(feature = "rocm")]

mod common;
#[path = "common/rocm.rs"]
mod rocm;

use common::{Case, Golden};
use homura::nn::Parameter;
use homura::optim::{
    Adam, AdamOptions, AdamState, AdamW, Optimizer, ParamGroup, Sgd, SgdOptions, SgdState,
    TypedOptimizer,
};
use homura::{DType, Device, Tensor};
use rocm::GPU;

const STEPS: usize = 5;
const PARAMS: [&str; 3] = ["a", "b", "c"];

fn values(t: &Tensor) -> Vec<f64> {
    t.to((DType::F64, Device::Cpu)).to_vec::<f64>()
}

/// Asserts that `actual` has the dtype, shape and bits of `expected` (`-0.0` isn't `0.0`, NaNs
/// must be in the same places): for `F32` and `F64` the optimizers compute what PyTorch's
/// vectorized CPU kernels do.
fn assert_same(actual: &Tensor, expected: &Tensor, what: &str) {
    assert_eq!(actual.dtype(), expected.dtype(), "{what}: dtype");
    assert_eq!(actual.shape(), expected.shape(), "{what}: shape");
    let (a, e) = (values(actual), values(expected));
    for (i, (x, y)) in a.iter().zip(&e).enumerate() {
        let same = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        assert!(same, "{what}: element {i} is {x:e}, PyTorch's is {y:e}");
    }
}

/// The optimizers of the golden file, built from a case's options and driven through
/// `dyn Optimizer`; their state is read through the concrete type.
trait CaseOptimizer: Optimizer {
    /// The state tensors of `p`, by PyTorch's names.
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)>;
}

/// The state tensors of an Adam or AdamW parameter.
fn adam_tensors(s: Option<&AdamState>) -> Vec<(&'static str, Tensor)> {
    s.map(|s| {
        let mut out = vec![
            ("step", s.step().clone()),
            ("exp_avg", s.exp_avg().clone()),
            ("exp_avg_sq", s.exp_avg_sq().clone()),
        ];
        if let Some(m) = s.max_exp_avg_sq() {
            out.push(("max_exp_avg_sq", m.clone()));
        }
        out
    })
    .unwrap_or_default()
}

impl CaseOptimizer for Sgd {
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)> {
        Sgd::state(self, p)
            .map(|s: &SgdState| vec![("momentum_buffer", s.momentum_buffer().clone())])
            .unwrap_or_default()
    }
}

impl CaseOptimizer for Adam {
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)> {
        adam_tensors(Adam::state(self, p))
    }
}

impl CaseOptimizer for AdamW {
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)> {
        adam_tensors(AdamW::state(self, p))
    }
}

/// The optimizer of a case, with the group `first` and, if given, a group `second` with twice
/// the learning rate.
fn build(
    kind: &str,
    case: &Case,
    first: Vec<Parameter>,
    second: Option<Parameter>,
) -> Box<dyn CaseOptimizer> {
    let opt = |name: &str| case.input(&format!("opt.{name}")).item::<f64>();
    let flag = |name: &str| opt(name) != 0.0;
    match kind {
        "sgd" => {
            let mut o = Sgd::new(first, opt("lr"))
                .momentum(opt("momentum"))
                .dampening(opt("dampening"))
                .weight_decay(opt("weight_decay"))
                .nesterov(flag("nesterov"))
                .maximize(flag("maximize"));
            let options = SgdOptions {
                lr: 2.0 * opt("lr"),
                ..*o.defaults()
            };
            if second.is_some() {
                o.add_param_group(ParamGroup::new(second, options));
            }
            Box::new(o)
        }
        "adam" | "adamw" => {
            let betas = (opt("beta1"), opt("beta2"));
            let options = |defaults: &AdamOptions| AdamOptions {
                lr: 2.0 * opt("lr"),
                ..*defaults
            };
            macro_rules! adam {
                ($t:ident) => {{
                    let mut o = $t::new(first, opt("lr"))
                        .betas(betas)
                        .eps(opt("eps"))
                        .weight_decay(opt("weight_decay"))
                        .amsgrad(flag("amsgrad"))
                        .maximize(flag("maximize"));
                    if second.is_some() {
                        let group = ParamGroup::new(second.clone(), options(o.defaults()));
                        o.add_param_group(group);
                    }
                    o
                }};
            }
            if kind == "adam" {
                Box::new(adam!(Adam))
            } else {
                Box::new(adam!(AdamW))
            }
        }
        _ => unreachable!("{kind}"),
    }
}

/// The reference of one GPU step of `F16` or `BF16` parameters: the same step of an optimizer
/// of `F32` parameters on the CPU, which gives the golden `F32` bits, loaded with the GPU
/// optimizer's options and state converted to `F32` and given the gradients converted to
/// `F32`. The GPU computes exactly that arithmetic on the widened values and rounds each tensor
/// it writes once, so its results are this step's, rounded to the dtype.
struct Shadow {
    params: Vec<Parameter>,
    opt: Box<dyn CaseOptimizer>,
    dtype: DType,
}

impl Shadow {
    /// Runs the step, before the GPU optimizer `opt` of `params` runs its own; `make` builds an
    /// optimizer with the case's groups for the given parameters.
    fn step(
        params: &[Parameter],
        opt: &dyn CaseOptimizer,
        make: impl Fn(&[Parameter]) -> Box<dyn CaseOptimizer>,
    ) -> Shadow {
        let f32_cpu = (DType::F32, Device::Cpu);
        let shadow: Vec<Parameter> = params
            .iter()
            .map(|p| Parameter::new(p.to(f32_cpu)))
            .collect();
        let mut o = make(&shadow);
        o.load_state_dict(&opt.state_dict())
            .expect("the GPU optimizer's state loads into the shadow");
        for (s, p) in shadow.iter().zip(params) {
            s.set_grad(p.grad().map(|g| g.to(f32_cpu)));
        }
        o.step();
        Shadow {
            params: shadow,
            opt: o,
            dtype: params[0].dtype(),
        }
    }

    /// What the GPU's parameter `k` holds after its step.
    fn param(&self, k: usize) -> Tensor {
        self.params[k].to(self.dtype)
    }

    /// What the GPU's state tensor `name` of parameter `k` holds after its step (Adam's step
    /// count is the same `F32` count).
    fn state(&self, k: usize, name: &str) -> Tensor {
        let (_, t) = self
            .opt
            .state(&self.params[k])
            .into_iter()
            .find(|(s, _)| *s == name)
            .expect("the shadow has the same state");
        if name == "step" { t } else { t.to(self.dtype) }
    }
}

fn is_half(p: &Parameter) -> bool {
    matches!(p.dtype(), DType::F16 | DType::BF16)
}

/// Asserts where a state tensor lives: the step count on the CPU, the others with the parameter.
fn check_device(name: &str, s: &str, value: &Tensor) {
    let expected = if s == "step" { Device::Cpu } else { GPU };
    assert_eq!(value.device(), expected, "{name}: device of {s}");
}

#[test]
fn multi_step_golden_on_the_gpu() {
    let golden = Golden::load("m2_optim.safetensors");
    let cases = golden.cases();
    assert_eq!(cases.len(), 4 * 10);
    for name in &cases {
        let case = Case::new(&golden, name);
        let (prefix, _) = name.split_once('.').unwrap();
        let (kind, _) = prefix.split_once('_').unwrap();
        let params: Vec<Parameter> = PARAMS
            .iter()
            .map(|p| Parameter::new(case.input(&format!("init.{p}")).to(GPU)))
            .collect();
        let make = |ps: &[Parameter]| {
            build(
                kind,
                &case,
                vec![ps[0].clone(), ps[2].clone()],
                Some(ps[1].clone()),
            )
        };
        let mut opt = make(&params);
        for t in 0..STEPS {
            if t == 2 {
                opt.set_lr(0, opt.lr(0) * 0.5);
            }
            for (p, n) in params.iter().zip(PARAMS) {
                let key = format!("grad{t}.{n}");
                let has = golden.names(name).contains(&key);
                p.set_grad(has.then(|| case.input(&key).to(GPU)));
            }
            let shadow = is_half(&params[0]).then(|| Shadow::step(&params, &*opt, make));
            opt.step();
            for (k, (p, n)) in params.iter().zip(PARAMS).enumerate() {
                assert_eq!(p.device(), GPU);
                // The golden value, or the shadow's for half precision.
                let compare = |what: String, actual: &Tensor, expected: Option<Tensor>| {
                    case.check_with(&what, actual, |a, e| {
                        assert_same(a, expected.as_ref().unwrap_or(e), &format!("{name}/{what}"));
                    });
                };
                compare(
                    format!("after{t}.{n}"),
                    p,
                    shadow.as_ref().map(|s| s.param(k)),
                );
                for (s, value) in opt.state(p) {
                    check_device(name, s, &value);
                    let expected = shadow.as_ref().map(|sh| sh.state(k, s));
                    compare(format!("after{t}.{n}.{s}"), &value, expected);
                }
            }
        }
        case.assert_all_used();
    }
}

#[test]
fn edge_values_golden_on_the_gpu() {
    let golden = Golden::load("m2_optim_edges.safetensors");
    let cases = golden.cases();
    assert_eq!(cases.len(), 18);
    for name in &cases {
        let case = Case::new(&golden, name);
        let (prefix, _) = name.split_once('.').unwrap();
        let (kind, _) = prefix.split_once('_').unwrap();
        let p = Parameter::new(case.input("init.p").to(GPU));
        let make = |ps: &[Parameter]| build(kind, &case, vec![ps[0].clone()], None);
        let mut opt = make(std::slice::from_ref(&p));
        let names = golden.names(name);
        for t in 0.. {
            let key = format!("grad{t}.p");
            if !names.contains(&key) {
                break;
            }
            p.set_grad(Some(case.input(&key).to(GPU)));
            let shadow = is_half(&p).then(|| Shadow::step(std::slice::from_ref(&p), &*opt, make));
            opt.step();
            let expected = shadow.as_ref().map(|s| s.param(0));
            case.check_with(&format!("after{t}.p"), &p, |a, e| {
                assert_same(
                    a,
                    expected.as_ref().unwrap_or(e),
                    &format!("{name}/after{t}.p"),
                )
            });
            for (s, value) in opt.state(&p) {
                check_device(name, s, &value);
                let expected = shadow.as_ref().map(|sh| sh.state(0, s));
                case.check_with(&format!("after{t}.p.{s}"), &value, |a, e| {
                    assert_same(
                        a,
                        expected.as_ref().unwrap_or(e),
                        &format!("{name}/after{t}.p.{s}"),
                    )
                });
            }
        }
        case.assert_all_used();
    }
}

#[test]
fn aliased_momentum_and_strided_parameters_use_ordered_steps() {
    let run = |device| {
        let data = homura::tensor([[2.0f32, 3.0], [4.0, 5.0]]).to(device);
        let mut result = Vec::new();
        for p in [
            Parameter::new(data.deep_clone()),
            Parameter::new(data.deep_clone().transpose(0, 1)),
        ] {
            let mut opt = Sgd::new([p.clone()], 0.25).momentum(0.5).nesterov(true);
            p.set_grad(Some(homura::ones_with([2, 2], device)));
            opt.step();
            let buf = opt.state(&p).unwrap().momentum_buffer().clone();
            // The old step multiplies this buffer in place before reading it as the gradient.
            p.set_grad(Some(buf.clone()));
            opt.step();
            result.extend([p.as_tensor().clone(), buf]);
        }
        result
    };
    for (actual, expected) in run(GPU).iter().zip(run(Device::Cpu)) {
        assert_same(
            actual,
            &expected,
            "SGD aliased gradient and momentum buffer",
        );
    }
}

/// The fused steps load and store 16 bytes per lane where every tensor starts at the same
/// offset from a 16-byte boundary, and one element per lane before the first boundary, after the
/// last whole vector and everywhere when the offsets differ. Every element computes the same
/// thing on each path: parameters and gradients that start one or more elements into their
/// buffers, with lengths that leave tails, step bit for bit like fresh contiguous tensors.
#[test]
fn misaligned_and_odd_length_tensors_step_like_aligned_ones() {
    fn run(dtype: DType, n: usize, offsets: Option<(i64, i64)>, adam: bool) -> Vec<Tensor> {
        let make = |seed: usize, offset: Option<i64>| {
            let pad = offset.unwrap_or(0);
            // Element i of the view has the value of element i of the aligned tensor.
            let values: Vec<f32> = (0..n + pad as usize)
                .map(|i| i.wrapping_sub(pad as usize))
                .map(|i| ((i.wrapping_mul(37) + seed * 11) % 23) as f32 / 8.0 - 1.375)
                .collect();
            let t = Tensor::from_slice(&values, [values.len()]).to((dtype, GPU));
            match offset {
                Some(o) => t.narrow(0, o, n),
                None => t,
            }
        };
        let p = Parameter::new(make(1, offsets.map(|o| o.0)));
        let mut out = Vec::new();
        if adam {
            let mut opt = AdamW::new([p.clone()], 0.01)
                .weight_decay(0.1)
                .amsgrad(true);
            for step in 0..2 {
                p.set_grad(Some(make(2 + step, offsets.map(|o| o.1))));
                opt.step();
            }
            out.extend(
                adam_tensors(AdamW::state(&opt, &p))
                    .into_iter()
                    .map(|(_, t)| t),
            );
        } else {
            let mut opt = Sgd::new([p.clone()], 0.25).momentum(0.5).weight_decay(0.1);
            for step in 0..2 {
                p.set_grad(Some(make(2 + step, offsets.map(|o| o.1))));
                opt.step();
            }
            out.push(Sgd::state(&opt, &p).unwrap().momentum_buffer().clone());
        }
        out.push(p.as_tensor().clone());
        out
    }
    for dtype in [DType::F32, DType::F16, DType::BF16, DType::F64] {
        let width = 16 / dtype.size_in_bytes() as i64;
        for n in [1usize, 5, 37, 1029] {
            for adam in [false, true] {
                let expected = run(dtype, n, None, adam);
                // The same offsets (a scalar head, then vectors), different ones (all scalar).
                for offsets in [(1, 1), (width - 1, width - 1), (1, 0), (0, 2)] {
                    let actual = run(dtype, n, Some(offsets), adam);
                    for (a, e) in actual.iter().zip(&expected) {
                        let what = format!("{dtype:?} n {n} adam {adam} offsets {offsets:?}");
                        assert_same(a, e, &what);
                    }
                }
            }
        }
    }
}

/// AMSGrad keeps a NaN of `max_exp_avg_sq` (PyTorch's `maximum` propagates it) even where the
/// new second moment is a number, on the GPU as on the CPU.
#[test]
fn amsgrad_keeps_a_nan_maximum() {
    let run = |device| {
        let p = Parameter::new(homura::tensor([1.0f32, 2.0, 3.0]).to(device));
        let mut opt = AdamW::new([p.clone()], 0.1).amsgrad(true);
        p.set_grad(Some(homura::ones_with([3], device)));
        opt.step();
        let max = AdamW::state(&opt, &p)
            .unwrap()
            .max_exp_avg_sq()
            .unwrap()
            .clone();
        let mask = homura::tensor([true, false, false]).to(device);
        max.masked_fill_(&mask, f64::NAN);
        opt.step();
        let mut out = adam_tensors(AdamW::state(&opt, &p));
        out.push(("param", p.as_tensor().clone()));
        out
    };
    for ((name, actual), (_, expected)) in run(GPU).iter().zip(run(Device::Cpu)) {
        if matches!(*name, "max_exp_avg_sq" | "param") {
            assert!(values(actual)[0].is_nan(), "{name}: the NaN is kept");
        }
        assert_same(actual, &expected, &format!("AMSGrad NaN maximum: {name}"));
    }
}

fn panic_message(f: impl FnOnce()) -> String {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("a panic");
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// R66 of review/M2.md on the GPU (the device migration table's optimizer row, M4.3): a step
/// rejects the coefficients that overflow their type with the CPU's message, before updating
/// anything, for GPU parameters too.
#[test]
fn coefficients_that_overflow_are_rejected_on_the_gpu() {
    let overflow =
        |dtype: DType| format!("value cannot be converted to type {dtype} without overflow");
    for device in [Device::Cpu, GPU] {
        let ones = |dtype: DType| Parameter::new(homura::ones_with([32], (dtype, device)));
        let with_grad =
            |p: &Parameter| p.set_grad(Some(homura::ones_with([32], (p.dtype(), device))));
        for (dtype, big) in [(DType::F16, 1e5), (DType::BF16, 1e40), (DType::F32, 1e40)] {
            let p = ones(dtype);
            with_grad(&p);
            let mut opt = Sgd::new([p.clone()], big).momentum(0.9);
            assert_eq!(
                panic_message(|| opt.step()),
                overflow(dtype),
                "{device} {dtype}"
            );
            assert!(values(&p).iter().all(|&v| v == 1.0));
            assert!(opt.state(&p).is_none());
        }
        for dtype in [DType::F32, DType::F16] {
            let p = ones(dtype);
            with_grad(&p);
            let mut adam = Adam::new([p.clone()], 1e38);
            assert_eq!(
                panic_message(|| adam.step()),
                overflow(DType::F32),
                "{device} {dtype}"
            );
            assert!(values(&p).iter().all(|&v| v == 1.0));
            let mut adamw = AdamW::new([p.clone()], 3e38).weight_decay(0.0);
            assert_eq!(
                panic_message(|| adamw.step()),
                overflow(DType::F32),
                "{device} {dtype}"
            );
            assert!(values(&p).iter().all(|&v| v == 1.0));
        }
    }
}
