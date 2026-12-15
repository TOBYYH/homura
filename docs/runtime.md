# Devices and runtime

[API guide](README.md)

`homura::Device` identifies the CPU, a ROCm GPU, or the meta device used for shape and dtype
inference. ROCm execution requires the `rocm` feature. See the project README for the toolchain
and runtime setup. [Building with ROCm](../../README.md#building-with-rocm)

| Section | API covered |
| --- | --- |
| Defaults and scopes | `default_device`, `set_default_device`, `device_scope`, `with_device`, `default_dtype`, and `set_default_dtype`. |
| Device and dtype conversion | `Tensor::to`, `Tensor::try_to`, `Module::to`, and `Module::try_to`. |
| Device discovery and synchronization | `Device::rocm_count`, `Device::properties`, and `Device::synchronize`. |
| Memory and allocation | `Device::mem_get_info`, `memory_stats`, `reset_peak_memory_stats`, `empty_cache`, and `OutOfMemoryError`. |
| CPU threads and random seeds | `num_threads`, `set_num_threads`, and `manual_seed`. |
