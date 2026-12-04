// Device memory and the copies between it and host memory.
#include <cstdint>
#include <cstring>

#include "common.hpp"

using hmr::guarded;

namespace hmr {

hmr_status release_uploads(hmr_context_t ctx) noexcept {
    if (!ctx->upload_buffer) return HMR_OK;
    hipError_t wait = hipStreamSynchronize(ctx->stream);
    hmr_status status = wait == hipSuccess ? HMR_OK : hip_fail(wait, "hipStreamSynchronize");
    auto cleanup = [&](hipError_t error, const char *name) {
        if (error == hipSuccess) return;
        if (status == HMR_OK) {
            status = hip_fail(error, name);
        } else {
            (void)hipGetLastError();
        }
    };
    for (const auto &slot : ctx->uploads) {
        if (slot.done) cleanup(hipEventDestroy(slot.done), "hipEventDestroy");
    }
    // If the stream couldn't be drained, DMA may still be reading this allocation.
    if (wait == hipSuccess) cleanup(hipHostFree(ctx->upload_buffer), "hipHostFree");
    return status;
}

namespace {

uint8_t *acquire_upload(hmr_context_t ctx) {
    if (!ctx->upload_buffer) {
        auto e = hipHostMalloc(&ctx->upload_buffer, ctx->uploads.size() * ctx->upload_slot_bytes,
                               hipHostMallocDefault);
        if (e != hipSuccess) {
            ctx->upload_buffer = nullptr;
            (void)hipGetLastError();
            return nullptr;
        }
    }
    for (size_t n = 0; n < ctx->uploads.size(); ++n) {
        auto &slot = ctx->uploads[ctx->next_upload];
        if (!slot.untracked) {
            if (slot.done && hipEventQuery(slot.done) == hipSuccess)
                return ctx->upload_buffer + ctx->next_upload * ctx->upload_slot_bytes;
            if (!slot.done) {
                hipEvent_t done = nullptr;
                if (hipEventCreateWithFlags(&done, hipEventDisableTiming) == hipSuccess) {
                    slot.done = done;
                    return ctx->upload_buffer + ctx->next_upload * ctx->upload_slot_bytes;
                }
            }
            (void)hipGetLastError();
        }
        ctx->next_upload = (ctx->next_upload + 1) % ctx->uploads.size();
    }
    return nullptr;
}

}  // namespace
}  // namespace hmr

extern "C" {

hmr_status hmr_malloc(int32_t device, uint64_t nbytes, void **out) {
    return guarded([&] {
        *out = nullptr;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(device)) return s;
        void *ptr = nullptr;
        // On failure, hip_fail also clears the thread's last HIP error.
        HMR_HIP(hipMalloc(&ptr, nbytes));
        *out = ptr;
        return HMR_OK;
    });
}

hmr_status hmr_free(int32_t device, void *ptr) {
    return guarded([&] {
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(device)) return s;
        HMR_HIP(hipFree(ptr));
        return HMR_OK;
    });
}

hmr_status hmr_memset(hmr_context_t ctx, void *ptr, uint8_t value, uint64_t nbytes) {
    return guarded([&] {
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        HMR_HIP(hipMemsetAsync(ptr, value, nbytes, ctx->stream));
        return HMR_OK;
    });
}

hmr_status hmr_copy_to_host(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes) {
    return guarded([&] {
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        if (hmr_status s = hmr::injected_data_failure("hipMemcpyAsync(DeviceToHost)")) return s;
        HMR_HIP(hipMemcpyAsync(dst, src, nbytes, hipMemcpyDeviceToHost, ctx->stream));
        HMR_HIP(hipStreamSynchronize(ctx->stream));
        return HMR_OK;
    });
}

hmr_status hmr_copy_from_host(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes) {
    return guarded([&] {
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        if (hmr_status s = hmr::injected_data_failure("hipMemcpyAsync(HostToDevice)")) return s;
        if (nbytes != 0 && nbytes <= ctx->upload_slot_bytes) {
            if (auto *staging = hmr::acquire_upload(ctx)) {
                std::memcpy(staging, src, nbytes);
                HMR_HIP(hipMemcpyAsync(dst, staging, nbytes, hipMemcpyHostToDevice, ctx->stream));
                auto &slot = ctx->uploads[ctx->next_upload];
                if (hipEventRecord(slot.done, ctx->stream) != hipSuccess) {
                    // The copy is already queued. Keep this slot alive and report success.
                    slot.untracked = true;
                    (void)hipGetLastError();
                }
                ctx->next_upload = (ctx->next_upload + 1) % ctx->uploads.size();
                return HMR_OK;
            }
        }
        HMR_HIP(hipMemcpyAsync(dst, src, nbytes, hipMemcpyHostToDevice, ctx->stream));
        HMR_HIP(hipStreamSynchronize(ctx->stream));
        for (auto &slot : ctx->uploads) slot.untracked = false;
        return HMR_OK;
    });
}

}  // extern "C"
