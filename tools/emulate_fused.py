#!/usr/bin/env python3
"""Runs generated kernels of the ROCm fusion engine on the CPU and checks their results.

The unit test `write_emulation_cases` (src/backend/rocm/fusion/emulation.rs) plans random groups
and writes each kernel's source, arguments and grid, its buffers' contents before the launch and
the expected contents after it. This script compiles every source for the host (the kernels use
plain C++ apart from the thread indices, barriers and shared memory, which HOST supplies), runs
all threads of all blocks (as coroutines that switch at barriers) and compares every buffer bit
for bit (any NaN equals any NaN). Buffers end at a protected page, so a read or write past them
fails the case. Each case runs with its grid and again with a third of its blocks along x and one
more along y, which the kernels' loops and guards must make up for.

It needs no GPU and doesn't replace the tests that run on one: it knows nothing of the device
compiler or of the threads running at the same time.

  python3 tools/emulate_fused.py [--cases N] [--first SEED] [--keep DIR]
"""

import argparse
import concurrent.futures
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

# What the generated source finds instead of hipRTC's environment.
HOST = r"""
#define __HIPCC_RTC__ 1
#define __device__
#define __host__
#define __global__ __attribute__((visibility("default")))
#define __launch_bounds__(n)
#define __shared__ static
#define __CLK_LOCAL_MEM_FENCE 0
typedef __SIZE_TYPE__ size_t;
static inline float __double2float_rn(double v) { return float(v); }
struct emu_dim { unsigned x, y, z; };
extern "C" emu_dim emu_thread, emu_block, emu_grid;
extern "C" void emu_barrier();
#define threadIdx emu_thread
#define blockIdx emu_block
#define gridDim emu_grid
static constexpr emu_dim blockDim{256, 1, 1};
#define __barrier(x) emu_barrier()
extern "C" {
#define EMU_F(n) float n##f(float); double n(double);
EMU_F(sqrt) EMU_F(exp) EMU_F(log) EMU_F(sin) EMU_F(cos) EMU_F(erf) EMU_F(tanh) EMU_F(fabs)
EMU_F(floor) EMU_F(trunc) EMU_F(log1p) EMU_F(expm1) EMU_F(log2) EMU_F(exp2)
float powf(float, float); double pow(double, double);
float fmaf(float, float, float); double fma(double, double, double);
float copysignf(float, float); double copysign(double, double);
float fmodf(float, float); double fmod(double, double);
}
static inline float __uint_as_float(unsigned v) { return __builtin_bit_cast(float, v); }
static inline unsigned __float_as_uint(float v) { return __builtin_bit_cast(unsigned, v); }
static inline double __longlong_as_double(long long v) { return __builtin_bit_cast(double, v); }
static inline long long __double_as_longlong(double v) { return __builtin_bit_cast(long long, v); }
"""

DRIVER = r"""
#include <dlfcn.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
struct dim { unsigned x, y, z; };
extern "C" { dim emu_thread, emu_block, emu_grid; void emu_barrier(); }
struct Words { unsigned long w[512]; };
// A thread starts by a context switch; later ones jump, without swapcontext's system calls.
static ucontext_t start, fibers[256];
static jmp_buf scheduler, waiting[256];
static bool begun[256];
static char *stacks;
static bool finished[256];
static int running;
static void (*body)(const unsigned long *);
static const unsigned long *arguments;
void emu_barrier() { if (!_setjmp(waiting[running])) _longjmp(scheduler, 1); }
static void fiber() { body(arguments); finished[running] = true; _longjmp(scheduler, 1); }
static void __attribute__((noinline)) resume(int t) {
    if (_setjmp(scheduler)) return;
    if (begun[t]) _longjmp(waiting[t], 1);
    begun[t] = true;
    swapcontext(&start, &fibers[t]);
}
static const char *current = "?";
static void crash(int) { printf("CRASH %s: a read or write outside the buffers\n", current); fflush(stdout); _exit(1); }
static bool run_block() {
    constexpr size_t kStack = 256 << 10;
    if (!stacks) stacks = (char *)mmap(nullptr, 256 * kStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    static ucontext_t here;
    static bool have = false;
    if (!have) { getcontext(&here); have = true; }
    for (int t = 0; t < 256; ++t) {
        fibers[t] = here;
        // The copied context points at its own floating-point state.
        fibers[t].uc_mcontext.fpregs = &fibers[t].__fpregs_mem;
        begun[t] = false;
        fibers[t].uc_stack.ss_sp = stacks + t * kStack;
        fibers[t].uc_stack.ss_size = kStack;
        fibers[t].uc_link = nullptr;
        makecontext(&fibers[t], fiber, 0);
        finished[t] = false;
    }
    for (;;) {
        int done = 0;
        for (int t = 0; t < 256; ++t) {
            running = t;
            emu_thread = {unsigned(t), 0, 0};
            resume(t);
            done += finished[t];
        }
        if (done == 256) return true;
        if (done) return false;
    }
}
struct Buffer { size_t bytes; char *at; std::string before, after; bool scratch; };
static std::string unhex(const std::string &h) {
    std::string b(h.size() / 2, 0);
    auto v = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (size_t i = 0; i < b.size(); ++i) b[i] = char(v(h[2 * i]) << 4 | v(h[2 * i + 1]));
    return b;
}
static char *map_buffer(unsigned long id, size_t bytes) {
    // The base lies at the address the arguments use; the end is checked with a poisoned tail
    // and the page after it.
    size_t page = 4096, size = (bytes + page - 1) / page * page;
    char *at = (char *)(id << 40);
    void *p = mmap(at, size + page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != at) { perror("mmap"); exit(2); }
    mprotect(at, size, PROT_READ | PROT_WRITE);
    return at;
}
int main(int argc, char **argv) {
    stack_t alt{}; static char altstack[1 << 16]; alt.ss_sp = altstack; alt.ss_size = sizeof altstack;
    sigaltstack(&alt, nullptr);
    struct sigaction sa{}; sa.sa_handler = crash; sa.sa_flags = SA_ONSTACK;
    sigaction(SIGSEGV, &sa, nullptr); sigaction(SIGBUS, &sa, nullptr);
    std::string name = argv[1];
    current = argv[1];
    std::ifstream f(name + ".case");
    std::map<unsigned long, Buffer> buffers;
    struct Launch { std::string kernel; dim grid; };
    std::vector<Launch> launches;
    std::vector<unsigned long> words;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string what; is >> what;
        if (what == "buffer") {
            unsigned long id; std::string a, b; is >> id >> a >> b;
            Buffer &x = buffers[id]; x.before = unhex(a); x.after = unhex(b); x.bytes = x.before.size(); x.scratch = false;
            x.at = map_buffer(id, x.bytes);
        } else if (what == "scratch") {
            unsigned long id; size_t n; is >> id >> n;
            Buffer &x = buffers[id]; x.bytes = n; x.scratch = true; x.at = map_buffer(id, n);
        } else if (what == "launch") {
            Launch l; is >> l.kernel >> l.grid.x >> l.grid.y >> l.grid.z; launches.push_back(l);
        } else if (what == "args") {
            std::string w; while (is >> w) words.push_back(std::stoul(w, nullptr, 16));
        }
    }
    void *lib = dlopen((name + ".so").c_str(), RTLD_NOW);
    if (!lib) { printf("FAIL %s: %s\n", argv[1], dlerror()); return 1; }
    int bad = 0;
    for (int round = 0; round < 2; ++round) {
        for (auto &[id, x] : buffers) {
            if (x.scratch) memset(x.at, 0xA5, x.bytes); else memcpy(x.at, x.before.data(), x.bytes);
            // The rest of the last page.
            memset(x.at + x.bytes, 0x5A, (4096 - x.bytes % 4096) % 4096);
        }
        for (const Launch &l : launches) {
            body = (void (*)(const unsigned long *))dlsym(lib, ("emu_" + l.kernel).c_str());
            if (!body) { printf("FAIL %s: no kernel\n", argv[1]); return 1; }
            arguments = words.data();
            dim g = l.grid;
            if (round) { g.x = (g.x + 2) / 3; if (l.grid.y > 1) g.y += 1; }
            emu_grid = g;
            for (unsigned y = 0; y < g.y; ++y)
                for (unsigned x = 0; x < g.x; ++x) {
                    emu_block = {x, y, 0};
                    if (!run_block()) { printf("FAIL %s: threads at different barriers\n", argv[1]); return 1; }
                }
        }
        for (auto &[id, x] : buffers) {
            for (size_t i = x.bytes; i % 4096; ++i)
                if (x.at[i] != 0x5A) { printf("FAIL %s round %d: buffer %lu written past its end\n", argv[1], round, id); bad = 1; break; }
            if (x.scratch || !memcmp(x.at, x.after.data(), x.bytes)) continue;
            size_t at = 0; while (x.at[at] == x.after[at]) ++at;
            printf("FAIL %s round %d: buffer %lu of %zu bytes differs at byte %zu\n", argv[1], round, id, x.bytes, at);
            bad = 1;
        }
    }
    if (!bad) printf("ok %s\n", argv[1]);
    return bad;
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=200, help="random cases of each kind")
    ap.add_argument("--first", type=int, default=0, help="the first seed")
    ap.add_argument("--keep", type=pathlib.Path, help="write the cases here and keep them")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--clang", default=None, help="a clang++ (default: ROCM_PATH's)")
    args = ap.parse_args()
    rocm = pathlib.Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    clang = args.clang or str(rocm / "lib/llvm/bin/clang++")
    out = args.keep or pathlib.Path(tempfile.mkdtemp(prefix="homura-emulate-"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run(args, clang, out)
    finally:
        if not args.keep:
            shutil.rmtree(out)


def run(args, clang, out):
    env = dict(
        os.environ,
        HOMURA_TEST_EMULATE=str(out),
        HOMURA_TEST_EMULATE_CASES=str(args.cases),
        HOMURA_TEST_EMULATE_FIRST=str(args.first),
    )
    subprocess.run(
        ["cargo", "test", "-q", "--features", "rocm", "--locked", "--lib", "write_emulation_cases"],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (out / "driver.cpp").write_text(DRIVER)
    subprocess.run(
        [clang, "-O2", "-std=c++17", "-rdynamic", "driver.cpp", "-o", "driver", "-ldl"], cwd=out, check=True
    )
    names = [line.split()[0] for line in (out / "index.txt").read_text().splitlines()]

    def case(name):
        source = (out / f"{name}.hip").read_text()
        kernels = [k for k in ("homura_fused_pointwise", "homura_fused_reduce_combine", "homura_fused_reduce")
                   if f"void {k}(Args a)" in source]
        glue = "".join(
            f'extern "C" __global__ void emu_{k}(const unsigned long *w) {{ Args a; '
            f"__builtin_memcpy(&a, w, sizeof a); {k}(a); }}\n"
            for k in kernels
        )
        (out / f"{name}.cpp").write_text(HOST + source + glue)
        flags = ["-O1", "-std=c++17", "-ffp-contract=off", "-mf16c", "-w", "-fPIC", "-shared", "-fno-math-errno"]
        r = subprocess.run(
            [clang, *flags, f"{name}.cpp", "-o", f"{name}.so"], cwd=out, capture_output=True, text=True
        )
        if r.returncode:
            return f"FAIL {name}: doesn't compile\n{r.stderr[:2000]}"
        r = subprocess.run(["./driver", f"./{name}"], cwd=out, capture_output=True, text=True, timeout=300)
        return r.stdout.strip() or f"FAIL {name}: exit {r.returncode}"

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(case, names))
    bad = [r for r in results if not r.startswith("ok")]
    print("\n".join(bad[:20]))
    print(f"{len(results) - len(bad)} of {len(results)} fused kernels give the expected bits")
    return 1 if bad or not results else 0


if __name__ == "__main__":
    sys.exit(main())
