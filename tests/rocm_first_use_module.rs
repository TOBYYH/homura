//! `Module::try_to` on a ROCm device's first use: the context (stream and probe) can run out of
//! memory, which `try_to` returns, leaving the module unchanged, and the next call creates the
//! context (M4 step 11, M4.10 item 6). A binary of its own with one test, so that nothing else
//! creates the context first, like `rocm_first_use`. Needs a ROCm GPU; built only with the
//! `rocm` feature.
#![cfg(feature = "rocm")]

use homura::nn::{Linear, Module};
use homura::{DType, Device, Error};

unsafe extern "C" {
    /// The ROCm layer's testing hook: the calling thread's next `n` stream creations fail with
    /// `HMR_OUT_OF_MEMORY` (csrc/homura_rocm.h).
    fn hmr_test_fail_stream_create(n: i32);
}

const GPU: Device = Device::Rocm(0);

#[test]
fn a_failed_first_use_leaves_the_module_and_is_retried() {
    let model = Linear::new(3, 2);
    let weight = model.weight.to_vec::<f32>();
    let bias = model.bias.as_ref().unwrap().to_vec::<f32>();
    model.weight.set_grad(Some(homura::ones([2, 3])));
    // SAFETY: a testing hook without preconditions.
    unsafe { hmr_test_fail_stream_create(2) };
    let targets: [homura::TensorOptions; 2] = [GPU.into(), (DType::F16, GPU).into()];
    for options in targets {
        match model.try_to(options) {
            Err(Error::OutOfMemory(e)) => assert_eq!(e.device(), GPU),
            Err(e) => panic!("not out of memory: {e}"),
            Ok(()) => panic!("the context was created"),
        }
        assert_eq!(model.weight.device(), Device::Cpu);
        assert_eq!(model.weight.dtype(), DType::F32);
        assert_eq!(model.weight.to_vec::<f32>(), weight);
        assert_eq!(model.weight.grad().unwrap().device(), Device::Cpu);
    }
    assert_eq!(GPU.memory_stats().allocated, 0);
    // The failure isn't cached.
    model.try_to(GPU).unwrap();
    assert_eq!(model.weight.device(), GPU);
    assert_eq!(model.weight.grad().unwrap().device(), GPU);
    assert_eq!(model.weight.to_vec::<f32>(), weight);
    assert_eq!(model.bias.as_ref().unwrap().to_vec::<f32>(), bias);
}
