// Runtime compilation (hipRTC) and module loading/launching for JIT kernels (M5).
#include <hip/hiprtc.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "common.hpp"
#include "kernel.hpp"

struct hmr_kernel {
    int device = -1;
    hipModule_t module = nullptr;
    hipFunction_t func = nullptr;
};

namespace hmr {
namespace {

hmr_status hiprtc_fail(hiprtcResult err, const char *call, const std::string &log = {}) {
    std::string msg = std::string(call) + ": " + hiprtcGetErrorString(err);
    if (!log.empty()) {
        msg += "\n";
        msg += log;
    }
    return fail(err == HIPRTC_ERROR_OUT_OF_MEMORY ? HMR_OUT_OF_MEMORY : HMR_HIP_ERROR,
                std::move(msg));
}

class OwnedProgram {
  public:
    OwnedProgram() = default;
    OwnedProgram(const OwnedProgram &) = delete;
    OwnedProgram &operator=(const OwnedProgram &) = delete;
    ~OwnedProgram() {
        if (prog_) (void)hiprtcDestroyProgram(&prog_);
    }

    hiprtcProgram *slot() { return &prog_; }
    hiprtcProgram get() const { return prog_; }

  private:
    hiprtcProgram prog_ = nullptr;
};

class OwnedModule {
  public:
    OwnedModule() = default;
    OwnedModule(const OwnedModule &) = delete;
    OwnedModule &operator=(const OwnedModule &) = delete;
    ~OwnedModule() {
        if (mod_) {
            (void)hipModuleUnload(mod_);
            (void)hipGetLastError();
        }
    }

    hipModule_t *slot() { return &mod_; }
    hipModule_t get() const { return mod_; }
    hipModule_t release() {
        hipModule_t m = mod_;
        mod_ = nullptr;
        return m;
    }

  private:
    hipModule_t mod_ = nullptr;
};

std::string program_log(hiprtcProgram prog) {
    size_t len = 0;
    if (hiprtcGetProgramLogSize(prog, &len) != HIPRTC_SUCCESS || len <= 1) {
        return {};
    }
    std::string log(len, '\0');
    if (hiprtcGetProgramLog(prog, log.data()) != HIPRTC_SUCCESS) {
        return {};
    }
    while (!log.empty() && log.back() == '\0') {
        log.pop_back();
    }
    return log;
}

}  // namespace
}  // namespace hmr

using hmr::fail;
using hmr::guarded;

extern "C" {

hmr_status hmr_jit_version(int32_t *major, int32_t *minor, int32_t *runtime_version) {
    return guarded([&] {
        if (!major || !minor || !runtime_version) {
            return fail(HMR_INVALID, "hmr_jit_version: null output pointer");
        }
        int maj = 0, min = 0, rt = 0;
        hiprtcResult r = hiprtcVersion(&maj, &min);
        if (r != HIPRTC_SUCCESS) return hmr::hiprtc_fail(r, "hiprtcVersion");
        HMR_HIP(hipRuntimeGetVersion(&rt));
        *major = maj;
        *minor = min;
        *runtime_version = rt;
        return HMR_OK;
    });
}

hmr_status hmr_jit_compile(const char *arch, const char *source, const char *name_expr,
                           const char *const *options, int32_t n_options, uint8_t **code_out,
                           size_t *code_len_out, char *lowered_out, size_t lowered_cap) {
    return guarded([&] {
        if (!arch || !arch[0] || !source || !code_out || !code_len_out) {
            return fail(HMR_INVALID, "hmr_jit_compile: invalid null argument");
        }
        if (n_options < 0 || (n_options > 0 && !options)) {
            return fail(HMR_INVALID, "hmr_jit_compile: invalid options array");
        }
        if (name_expr && (!lowered_out || lowered_cap == 0)) {
            return fail(HMR_INVALID, "hmr_jit_compile: name_expr requires lowered_out buffer");
        }
        *code_out = nullptr;
        *code_len_out = 0;

        hmr::OwnedProgram prog;
        hiprtcResult r = hiprtcCreateProgram(prog.slot(), source, "homura_jit.hip", 0, nullptr,
                                             nullptr);
        if (r != HIPRTC_SUCCESS) return hmr::hiprtc_fail(r, "hiprtcCreateProgram");

        if (name_expr) {
            r = hiprtcAddNameExpression(prog.get(), name_expr);
            if (r != HIPRTC_SUCCESS) return hmr::hiprtc_fail(r, "hiprtcAddNameExpression");
        }

        std::string arch_opt = std::string("--offload-arch=") + arch;
        std::vector<const char *> argv;
        argv.reserve(4 + static_cast<size_t>(n_options));
        argv.push_back(arch_opt.c_str());
        argv.push_back("-O3");
        argv.push_back("-std=c++17");
        argv.push_back("-ffp-contract=off");
        for (int32_t i = 0; i < n_options; ++i) {
            if (!options[i]) {
                return fail(HMR_INVALID, "hmr_jit_compile: null option string");
            }
            argv.push_back(options[i]);
        }

        r = hiprtcCompileProgram(prog.get(), static_cast<int>(argv.size()), argv.data());
        if (r != HIPRTC_SUCCESS) {
            return hmr::hiprtc_fail(r, "hiprtcCompileProgram", hmr::program_log(prog.get()));
        }

        if (name_expr) {
            const char *lowered = nullptr;
            r = hiprtcGetLoweredName(prog.get(), name_expr, &lowered);
            if (r != HIPRTC_SUCCESS || !lowered) {
                return hmr::hiprtc_fail(r, "hiprtcGetLoweredName");
            }
            size_t len = std::strlen(lowered);
            if (len + 1 > lowered_cap) {
                return fail(HMR_INVALID, "hmr_jit_compile: lowered name exceeds buffer capacity");
            }
            std::memcpy(lowered_out, lowered, len + 1);
        }

        size_t code_len = 0;
        r = hiprtcGetCodeSize(prog.get(), &code_len);
        if (r != HIPRTC_SUCCESS) return hmr::hiprtc_fail(r, "hiprtcGetCodeSize");
        if (code_len == 0) {
            return fail(HMR_INTERNAL_ERROR, "hiprtcGetCodeSize returned 0 bytes");
        }

        auto *buf = static_cast<uint8_t *>(std::malloc(code_len));
        if (!buf) {
            return hmr::fail_static(HMR_OUT_OF_MEMORY, "host allocation failed");
        }
        r = hiprtcGetCode(prog.get(), reinterpret_cast<char *>(buf));
        if (r != HIPRTC_SUCCESS) {
            std::free(buf);
            return hmr::hiprtc_fail(r, "hiprtcGetCode");
        }
        *code_out = buf;
        *code_len_out = code_len;
        return HMR_OK;
    });
}

void hmr_jit_free_code(uint8_t *code) { std::free(code); }

hmr_status hmr_jit_load(int32_t device, const uint8_t *code, size_t code_len,
                        const char *kernel_name, hmr_kernel_t *out) {
    return guarded([&] {
        if (!code || code_len == 0 || !kernel_name || !kernel_name[0] || !out) {
            return fail(HMR_INVALID, "hmr_jit_load: invalid argument");
        }
        *out = nullptr;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(device)) return s;

        auto kernel = std::make_unique<hmr_kernel>();
        hmr::OwnedModule mod;
        HMR_HIP(hipModuleLoadData(mod.slot(), code));
        hipFunction_t func = nullptr;
        HMR_HIP(hipModuleGetFunction(&func, mod.get(), kernel_name));

        kernel->device = device;
        kernel->module = mod.release();
        kernel->func = func;
        *out = kernel.release();
        return HMR_OK;
    });
}

hmr_status hmr_jit_unload(hmr_kernel_t kernel) {
    return guarded([&] {
        if (!kernel) return HMR_OK;
        std::unique_ptr<hmr_kernel> owned(kernel);
        if (!owned->module) return HMR_OK;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(owned->device)) return s;
        hipModule_t mod = owned->module;
        owned->module = nullptr;
        owned->func = nullptr;
        HMR_HIP(hipModuleUnload(mod));
        return HMR_OK;
    });
}

hmr_status hmr_jit_launch(hmr_context_t ctx, hmr_kernel_t kernel, const uint32_t grid[3],
                          const uint32_t block[3], uint32_t shared_mem, void **args,
                          int32_t n_args) {
    return guarded([&] {
        if (!ctx || !kernel || !kernel->func || !grid || !block) {
            return fail(HMR_INVALID, "hmr_jit_launch: invalid null argument");
        }
        if (kernel->device != ctx->device) {
            return fail(HMR_INVALID, "hmr_jit_launch: kernel device does not match context");
        }
        if (n_args < 0 || (n_args > 0 && !args)) {
            return fail(HMR_INVALID, "hmr_jit_launch: invalid args array");
        }
        if (grid[0] == 0 || grid[1] == 0 || grid[2] == 0 || block[0] == 0 || block[1] == 0 ||
            block[2] == 0) {
            return fail(HMR_INVALID, "hmr_jit_launch: zero grid or block dimension");
        }
        if (hmr_status s = hmr::injected_data_failure("hipModuleLaunchKernel")) return s;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        dim3 g = hmr::pad_grid(dim3(grid[0], grid[1], grid[2]), dim3(block[0], block[1], block[2]));
        HMR_HIP(hipModuleLaunchKernel(kernel->func, g.x, g.y, g.z, block[0], block[1], block[2],
                                      shared_mem, ctx->stream, args, nullptr));
        return HMR_OK;
    });
}

}  // extern "C"
