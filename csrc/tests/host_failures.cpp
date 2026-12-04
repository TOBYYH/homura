// Failure paths of the ROCm layer's host code that a real GPU can't produce on demand: HIP calls
// failing during cleanup or for lack of device memory, the thread's last HIP error that failures
// leave, and host memory running out for good (review rounds 119, R139 and R140, and 122, R145
// and R146). runtime.hip and memory.hip are compiled against the stand-in HIP of fake_hip/, and
// operator new is replaced so that a test can make every host allocation fail. Each mode runs in
// its own process, so that an abort (a C++ exception escaping a noexcept function) fails only that
// mode.
//
// Built and run by tools/check_rocm_host_failures.py; not part of the library.

// GCC takes the replaced operator delete's free for a mismatch with operator new.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include "../runtime.hip"
#include "../memory.hip"

void *operator new(std::size_t n) {
    if (fake::deny_new) throw std::bad_alloc();
    if (void *p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

namespace {

int failures = 0;

// Checks without allocating (some checks run while operator new throws).
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

#define CHECK_ERROR(expected)                                                                      \
    do {                                                                                           \
        const char *actual_ = hmr_last_error();                                                    \
        if (std::strcmp(actual_, expected) != 0) {                                                 \
            std::fprintf(stderr, "%s:%d: last error is \"%s\", expected \"%s\"\n", __FILE__,      \
                         __LINE__, actual_, expected);                                             \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// The streams HIP holds agree with what hmr_test_live_streams reports.
#define CHECK_STREAMS(n)                                                                           \
    do {                                                                                           \
        CHECK(fake::live_streams == (n));                                                          \
        CHECK(hmr_test_live_streams() == (n));                                                     \
    } while (0)

// A context can still be created and destroyed, leaving the thread on its device.
void create_and_destroy() {
    // The failures before left nothing as the thread's last HIP error (review round 122, R145).
    CHECK(fake::last_error == hipSuccess);
    fake::launch_error = hipSuccess;
    fake::destroy_error = hipSuccess;
    int before = fake::live_streams;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    CHECK(ctx != nullptr);
    CHECK_STREAMS(before + 1);
    CHECK(hmr_context_destroy(ctx) == HMR_OK);
    CHECK_STREAMS(before);
    CHECK(fake::current_device == 1);
}

// Context creation fails after the stream exists: the stream is destroyed on device 0, before the
// thread is put back on device 1.
void late_failure() {
    hmr_test_fail_after_probe(1);
    hmr_context_t ctx = reinterpret_cast<hmr_context_t>(1);
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("host allocation failed");
    CHECK_STREAMS(0);
    CHECK(fake::destroyed_on == 0);
    CHECK(fake::current_device == 1);
    create_and_destroy();
}

void probe_failure() {
    fake::launch_error = hipErrorOutOfMemory;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("rocm:0: running the probe kernel: out of memory");
    CHECK_STREAMS(0);
    CHECK(fake::destroyed_on == 0);
    CHECK(fake::current_device == 1);
    create_and_destroy();
}

// The probe fails and so does destroying the stream: the probe's error is the one reported, and
// the stream HIP still holds is counted (R139).
void probe_then_destroy_failure() {
    fake::launch_error = hipErrorOutOfMemory;
    fake::destroy_error = hipErrorInvalidHandle;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("rocm:0: running the probe kernel: out of memory");
    CHECK_STREAMS(1);
    CHECK(fake::current_device == 1);
    create_and_destroy();
}

// Destroying the stream fails while no host memory is left: no exception escapes the cleanup (it
// would abort), and the original error stands (R139).
void destroy_failure_without_memory() {
    hmr_test_fail_after_probe(1);
    fake::destroy_error = hipErrorInvalidHandle;
    fake::deny_new_after_destroy = true;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("host allocation failed");
    CHECK_STREAMS(1);
    CHECK(fake::current_device == 1);
    fake::deny_new_after_destroy = false;
    fake::deny_new = false;
    create_and_destroy();
}

// The explicit destroy reports its own failure, and counts the stream HIP kept.
void destroy_failure() {
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    fake::destroy_error = hipErrorInvalidHandle;
    CHECK(hmr_context_destroy(ctx) == HMR_HIP_ERROR);
    CHECK_ERROR("hipStreamDestroy(ctx->stream): invalid resource handle");
    CHECK_STREAMS(1);
    CHECK(fake::current_device == 1);
    create_and_destroy();
}

// The explicit destroy fails while no host memory is left: the status stays the HIP error's,
// with HIP's text for it (review round 120, R143).
void destroy_failure_without_memory_explicit() {
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    fake::destroy_error = hipErrorInvalidHandle;
    fake::deny_new_after_destroy = true;
    CHECK(hmr_context_destroy(ctx) == HMR_HIP_ERROR);
    CHECK_ERROR("invalid resource handle");
    CHECK_STREAMS(1);
    CHECK(fake::current_device == 1);
    fake::deny_new_after_destroy = false;
    fake::deny_new = false;
    create_and_destroy();
}

// The probe fails and host memory runs out from then on: neither the probe's message nor the
// context's longer one can be stored, and the status stays the HIP error's (R143).
void probe_failure_without_memory() {
    fake::launch_error = hipErrorInvalidHandle;
    fake::deny_new_after_launch = true;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_HIP_ERROR);
    CHECK(ctx == nullptr);
    CHECK_ERROR("invalid resource handle");
    CHECK_STREAMS(0);
    CHECK(fake::current_device == 1);
    fake::deny_new_after_launch = false;
    fake::deny_new = false;
    create_and_destroy();
}

// Host memory runs out for good: entry points return HMR_OUT_OF_MEMORY instead of aborting in
// guarded's handler (R140); once memory is back, messages are stored again.
void persistent_oom() {
    fake::deny_new = true;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("host allocation failed");
    CHECK(hmr_test_fail("a message that needs a host allocation to be stored") ==
          HMR_OUT_OF_MEMORY);
    CHECK_ERROR("host allocation failed");
    CHECK_STREAMS(0);
    fake::deny_new = false;
    CHECK(hmr_test_fail("a message stored once memory is back") == HMR_INVALID);
    CHECK_ERROR("a message stored once memory is back");
    create_and_destroy();
}

// Another exception, whose message can't be stored without memory.
void exception_without_memory() {
    const std::runtime_error error("the body's error");
    auto body = [&]() -> hmr_status { throw error; };
    CHECK(hmr::guarded(body) == HMR_INTERNAL_ERROR);
    CHECK_ERROR("internal error: the body's error");
    fake::deny_new = true;
    CHECK(hmr::guarded(body) == HMR_INTERNAL_ERROR);
    CHECK_ERROR("internal error (and its message couldn't be stored: host allocation failed)");
    fake::deny_new = false;
}

// The probe's own hipMalloc fails: out of memory, and the retry right after it on this thread
// succeeds, since the failure doesn't stay as the last error that the next probe's launch check
// reads (review round 122, R145).
void probe_malloc_failure_then_retry() {
    fake::malloc_failures = 1;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OUT_OF_MEMORY);
    CHECK(ctx == nullptr);
    CHECK_ERROR("rocm:0: hipMalloc(&d, sizeof(uint32_t)): out of memory");
    CHECK_STREAMS(0);
    create_and_destroy();
}

// An error that the caller's own HIP calls left on this thread doesn't fail the probe's launch
// check (R145).
void earlier_error_before_the_probe() {
    fake::last_error = hipErrorInvalidHandle;
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    CHECK(hmr_context_destroy(ctx) == HMR_OK);
    create_and_destroy();
}

void malloc_failure() {
    fake::malloc_failures = 1;
    void *p = reinterpret_cast<void *>(1);
    CHECK(hmr_malloc(0, 4096, &p) == HMR_OUT_OF_MEMORY);
    CHECK(p == nullptr);
    CHECK_ERROR("hipMalloc(&ptr, nbytes): out of memory");
    CHECK(fake::current_device == 1);
    CHECK(fake::last_error == hipSuccess);
    CHECK(hmr_malloc(0, 4096, &p) == HMR_OK);
    CHECK(p != nullptr);
    CHECK(hmr_free(0, p) == HMR_OK);
    create_and_destroy();
}

// Queuing a fill fails for lack of memory: HMR_OUT_OF_MEMORY, nothing left as the last error,
// and the next submission works (review round 122, R146); the byte is the one asked for.
void memset_failure() {
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    void *p = nullptr;
    CHECK(hmr_malloc(0, 64, &p) == HMR_OK);
    std::memset(p, 0xab, 64);
    fake::memset_error = hipErrorOutOfMemory;
    CHECK(hmr_memset(ctx, p, 0, 64) == HMR_OUT_OF_MEMORY);
    CHECK_ERROR("hipMemsetAsync(ptr, value, nbytes, ctx->stream): out of memory");
    CHECK(fake::last_error == hipSuccess);
    CHECK(fake::current_device == 1);
    fake::memset_error = hipSuccess;
    CHECK(hmr_memset(ctx, p, 0, 64) == HMR_OK);
    const unsigned char zeros[64] = {};
    CHECK(std::memcmp(p, zeros, 64) == 0);
    CHECK(hmr_memset(ctx, p, 0xff, 64) == HMR_OK);
    unsigned char ones[64];
    std::memset(ones, 0xff, 64);
    CHECK(std::memcmp(p, ones, 64) == 0);
    CHECK(hmr_free(0, p) == HMR_OK);
    CHECK(hmr_context_destroy(ctx) == HMR_OK);
    create_and_destroy();
}

void small_uploads() {
    hmr_context_t ctx = nullptr;
    CHECK(hmr_context_create(0, &ctx) == HMR_OK);
    auto waits = fake::stream_waits;
    fake::defer_uploads = true;
    unsigned char source = 42;
    unsigned char fallback = 0;
    fake::fail_host_malloc = true;
    CHECK(hmr_copy_from_host(ctx, &fallback, &source, 1) == HMR_OK);
    CHECK(fallback == 42 && fake::stream_waits == ++waits);
    CHECK(fake::last_error == hipSuccess);
    fake::fail_host_malloc = false;

    // All slots remain live until a synchronization; the first also loses its event.
    unsigned char dest[18]{};
    for (size_t i = 0; i < 16; ++i) {
        source = static_cast<unsigned char>(i + 1);
        fake::fail_event_record = i == 0;
        CHECK(hmr_copy_from_host(ctx, &dest[i], &source, 1) == HMR_OK);
        CHECK(dest[i] == 0 && fake::stream_waits == waits);
        CHECK(fake::last_error == hipSuccess);
    }
    source = 17;
    CHECK(hmr_copy_from_host(ctx, &dest[16], &source, 1) == HMR_OK);
    CHECK(fake::stream_waits == ++waits);
    for (size_t i = 0; i < 17; ++i) CHECK(dest[i] == i + 1);

    // A synchronized ring can be reused. The final transfer still needs its bytes at teardown.
    source = 18;
    CHECK(hmr_copy_from_host(ctx, &dest[17], &source, 1) == HMR_OK);
    CHECK(fake::stream_waits == waits);
    source = 0;
    CHECK(hmr_context_destroy(ctx) == HMR_OK);
    CHECK(dest[17] == 18 && fake::stream_waits == waits + 1);
    CHECK(fake::live_events == 0 && fake::host_allocations == 0);
}

// Unit tests for the ROCm dispatch-window detector and grid padder in csrc/kernel.hpp.
void pad_grid_tests() {
    auto tot = [](dim3 g, dim3 b) -> uint64_t {
        return uint64_t{g.x} * uint64_t{g.y} * uint64_t{g.z} * uint64_t{b.x} * uint64_t{b.y} *
               uint64_t{b.z};
    };

    // Window boundaries: (k * 65536 - 4096, k * 65536 + 6144] for k >= 1 (open lower, closed upper).
    CHECK(!hmr::in_dispatch_window(0));
    CHECK(!hmr::in_dispatch_window(1));
    CHECK(!hmr::in_dispatch_window(6144));
    CHECK(!hmr::in_dispatch_window(65536 - 4096));
    CHECK(hmr::in_dispatch_window(65536 - 4096 + 1));
    CHECK(hmr::in_dispatch_window(65536));
    CHECK(hmr::in_dispatch_window(65536 + 6144));
    CHECK(!hmr::in_dispatch_window(65536 + 6144 + 1));
    CHECK(!hmr::in_dispatch_window(2 * 65536 - 4096));
    CHECK(hmr::in_dispatch_window(2 * 65536 - 4096 + 1));
    CHECK(hmr::in_dispatch_window(2 * 65536));
    CHECK(hmr::in_dispatch_window(2 * 65536 + 6144));
    CHECK(!hmr::in_dispatch_window(2 * 65536 + 6144 + 1));

    // kMaxBlocks * kThreads must stay outside the window.
    CHECK(!hmr::in_dispatch_window(static_cast<uint64_t>(hmr::kMaxBlocks) * hmr::kThreads));
    CHECK(hmr::kMaxBlocks < 65536);

    // 1D grids inside window (below and above multiples): padded on x only; y and z stay 1.
    for (unsigned bx : {241u, 256u, 280u, 497u, 512u, 536u, 1024u}) {
        dim3 g(bx, 1, 1), b(256);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x > g.x);
        CHECK(p.y == 1 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
        CHECK(hmr::in_dispatch_window(tot(dim3(p.x - 1, 1, 1), b)));
    }
    // 1D grids outside window: unchanged.
    for (unsigned bx : {1u, 240u, 281u, 496u, 537u, static_cast<unsigned>(hmr::kMaxBlocks)}) {
        dim3 g(bx, 1, 1), b(256);
        CHECK(!hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == g.y && p.z == g.z);
    }

    // 2D grid (16, 16, 1) * 256 = 65536: outer axis y pads (16, 18, 1) to append dummy blocks at end.
    {
        dim3 g(16, 16, 1), b(256);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 16 && p.y == 18 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 2D GEMM grid (16, 32, 1) * 256 = 131072: outer axis y pads (16, 34, 1) instead of interleaving x.
    {
        dim3 g(16, 32, 1), b(32, 8, 1);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 16 && p.y == 34 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 2D grid (1, 255, 1) * 256 = 65280: outer axis y adds 26 blocks (vs 4080 on x).
    {
        dim3 g(1, 255, 1), b(256);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 1 && p.y == 281 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 2D grid (255, 2, 1) * 256 = 130560: y would add 3570 blocks (> 256), falls back to x (54 blocks).
    {
        dim3 g(255, 2, 1), b(256);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x > 255 && p.y == 2 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 2D grid (256, 2, 1) * 256 = 131072: x*256 is 0 mod 65536 so y cannot leave window; x must pad.
    {
        dim3 g(256, 2, 1), b(256);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x > 256 && p.y == 2 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 3D split-K GEMM grid (32, 1, 4) * 1024 = 131072: outer axis z adds 32 blocks (<= 128), avoids x.
    {
        dim3 g(32, 1, 4), b(32, 32, 1);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 32 && p.y == 1 && p.z == 5);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 3D grid (16, 16, 2) * 128 = 65536: outer axis z adds 256 blocks (<= 256 and <= 512).
    {
        dim3 g(16, 16, 2), b(32, 4, 1);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 16 && p.y == 16 && p.z == 3);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 3D grid (256, 1, 2) * 128: z*128 != 0 mod 65536, y == 1 is unused so must NOT expand y.
    {
        dim3 g(256, 1, 2), b(32, 4, 1);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.y == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 3D grid (2, 2, 128) * 128 = 65536: padding z adds 13*4=52 blocks; x/y add 1*256=256 -> z wins.
    {
        dim3 g(2, 2, 128), b(32, 4, 1);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == 2 && p.y == 2 && p.z == 141);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // Unpaddable grids: (256, 256, 1) * 256 (both x*256 and y*256 are 0 mod 65536) and zero dims.
    {
        dim3 g(256, 256, 1), b(256);
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == g.y && p.z == g.z);
        dim3 z0(0, 1, 1);
        dim3 pz = hmr::pad_grid(z0, b);
        CHECK(pz.x == 0 && pz.y == 1 && pz.z == 1);
        dim3 p0 = hmr::pad_grid(dim3(256, 1, 1), dim3(0, 1, 1));
        CHECK(p0.x == 256 && p0.y == 1 && p0.z == 1);
    }
    // Grid at y limit (65535): (1, 65535, 1) * 256 = 255*65536 + 65280 -> y cannot grow, x pads.
    {
        dim3 g(1, 65535, 1), b(256);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x > 1 && p.y == 65535 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
    }
    // 1D grid at x limit (0x7FFFFFFF) with block(1): x cannot grow, and unused y==1/z==1 stay 1.
    {
        dim3 g(0x7FFFFFFFu, 1, 1), b(1);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == 1 && p.z == 1);
    }
    // Review round 144 (R165): HIP per-axis work-item limit gridDim[axis] * blockDim[axis] < 2^32.
    // 1D block=1024 at 2^22 - 1 (4194303 * 1024 = 2^32 - 1024, in window): cannot pad past 2^32.
    {
        dim3 g((1u << 22) - 1, 1, 1), b(1024);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == 1 && p.z == 1);
        CHECK(uint64_t{p.x} * b.x < (uint64_t{1} << 32));
    }
    // 1D block=1024 at 2^22 - 2: +1 block still stays in window, +2 crosses 2^32 -> must keep orig.
    {
        dim3 g((1u << 22) - 2, 1, 1), b(1024);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == 1 && p.z == 1);
    }
    // 1D block=1024 at 2^22 - 64 (65535 * 65536, in window): +7 leaves window below 2^32.
    {
        dim3 g((1u << 22) - 64, 1, 1), b(1024);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x + 7 && p.y == 1 && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
        CHECK(uint64_t{p.x} * b.x < (uint64_t{1} << 32));
    }
    // 1D block=256 at 2^24 - 1 (2^32 - 256, in window): cannot pad past 2^32.
    {
        dim3 g((1u << 24) - 1, 1, 1), b(256);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y == 1 && p.z == 1);
    }
    // 2D block (32, 8, 1): x axis uses block.x (32), not total threads (256).
    // At 2^27 - 1 (x * 32 = 2^32 - 32, tot in window): cannot pad x.
    // At 2^27 - 256 (x * 256 >= 2^32, but x * 32 < 2^32, tot in window): x can safely pad.
    {
        dim3 b(32, 8, 1);
        dim3 g_cap((1u << 27) - 1, 1, 1);
        CHECK(hmr::in_dispatch_window(tot(g_cap, b)));
        dim3 p_cap = hmr::pad_grid(g_cap, b);
        CHECK(p_cap.x == g_cap.x && p_cap.y == 1 && p_cap.z == 1);

        dim3 g_ok((1u << 27) - 256, 1, 1);
        CHECK(hmr::in_dispatch_window(tot(g_ok, b)));
        dim3 p_ok = hmr::pad_grid(g_ok, b);
        CHECK(p_ok.x > g_ok.x && p_ok.y == 1 && p_ok.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p_ok, b)));
        CHECK(uint64_t{p_ok.x} * b.x < (uint64_t{1} << 32));
    }
    // 2D grid ((1<<22)-1, 2, 1) with block(1024, 1, 1): x is capped, active y pads cleanly.
    {
        dim3 g((1u << 22) - 1, 2, 1), b(1024, 1, 1);
        CHECK(hmr::in_dispatch_window(tot(g, b)));
        dim3 p = hmr::pad_grid(g, b);
        CHECK(p.x == g.x && p.y > g.y && p.z == 1);
        CHECK(!hmr::in_dispatch_window(tot(p, b)));
        CHECK(uint64_t{p.x} * b.x < (uint64_t{1} << 32));
        CHECK(uint64_t{p.y} * b.y < (uint64_t{1} << 32));
    }
}

struct Mode {
    const char *name;
    void (*run)();
};

const Mode modes[] = {
    {"late-failure", late_failure},
    {"probe-failure", probe_failure},
    {"probe-then-destroy-failure", probe_then_destroy_failure},
    {"destroy-failure-without-memory", destroy_failure_without_memory},
    {"destroy-failure", destroy_failure},
    {"destroy-failure-without-memory-explicit", destroy_failure_without_memory_explicit},
    {"probe-failure-without-memory", probe_failure_without_memory},
    {"persistent-oom", persistent_oom},
    {"exception-without-memory", exception_without_memory},
    {"probe-malloc-failure-then-retry", probe_malloc_failure_then_retry},
    {"earlier-error-before-the-probe", earlier_error_before_the_probe},
    {"malloc-failure", malloc_failure},
    {"memset-failure", memset_failure},
    {"small-uploads", small_uploads},
    {"pad-grid", pad_grid_tests},
};

}  // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Mode &m : modes) std::printf("%s\n", m.name);
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s (--list | MODE)\n", argv[0]);
        return 2;
    }
    for (const Mode &m : modes) {
        if (std::strcmp(argv[1], m.name) == 0) {
            m.run();
            return failures == 0 ? 0 : 1;
        }
    }
    std::fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
