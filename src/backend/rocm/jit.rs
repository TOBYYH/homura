//! hipRTC JIT compilation, two-level kernel cache (in-memory + atomic disk cache), and process
//! environment switches (`HOMURA_JIT`, `HOMURA_FUSION_LOG`, `HOMURA_JIT_DUMP`,
//! `HOMURA_JIT_CACHE`, `HOMURA_JIT_CACHE_DIR`).

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::context::{Context, holds_exec};
use super::{Failure, call, ffi};
use crate::backend::locks::{self, Rank};

/// Binary header magic for homura's on-disk JIT code object cache.
const DISK_MAGIC: &[u8; 8] = b"HMRJIT01";
/// Fixed header size: 8 magic + 32 key + 4 lowered_name_len + 8 code_len + 32 payload_sha256.
const DISK_HEADER_LEN: usize = 8 + 32 + 4 + 8 + 32;
/// Maximum lowered C++ symbol name buffer passed to `hmr_jit_compile`.
const MAX_LOWERED_NAME_LEN: usize = 4096;

/// Process-wide JIT configuration read once from environment variables so runtime toggles cannot
/// alter fusion boundaries mid-run.
#[derive(Debug)]
struct JitConfig {
    enabled: bool,
    fusion_log: bool,
    dump_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
}

fn config() -> &'static JitConfig {
    static CONFIG: OnceLock<JitConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let enabled = std::env::var("HOMURA_JIT").ok().as_deref() != Some("0");
        let fusion_log = std::env::var("HOMURA_FUSION_LOG").ok().as_deref() == Some("1");
        let dump_dir = std::env::var_os("HOMURA_JIT_DUMP")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let cache_disabled = std::env::var("HOMURA_JIT_CACHE").ok().as_deref() == Some("0");
        let cache_dir = if cache_disabled {
            None
        } else if let Some(dir) = std::env::var_os("HOMURA_JIT_CACHE_DIR") {
            if dir.is_empty() {
                None
            } else {
                Some(PathBuf::from(dir))
            }
        } else if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
            Some(PathBuf::from(xdg).join("homura").join("jit"))
        } else {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| {
                    PathBuf::from(home)
                        .join(".cache")
                        .join("homura")
                        .join("jit")
                })
        };
        JitConfig {
            enabled,
            fusion_log,
            dump_dir,
            cache_dir,
        }
    })
}

/// Whether JIT fusion is enabled (`HOMURA_JIT` != `"0"`). When `false`, operations still pass
/// through the lazy queue as single-node groups without calling hipRTC.
pub(super) fn jit_enabled() -> bool {
    config().enabled
}

/// Whether fusion grouping and cache hits are logged (`HOMURA_FUSION_LOG=1`).
pub(super) fn fusion_log_enabled() -> bool {
    config().fusion_log
}

/// Default on-disk cache directory, or `None` when disk caching is disabled.
#[allow(dead_code)]
pub(super) fn default_cache_dir() -> Option<&'static Path> {
    config().cache_dir.as_deref()
}

/// Directory to dump generated HIP C++ sources into (`HOMURA_JIT_DUMP`), if set.
#[allow(dead_code)]
pub(super) fn dump_dir() -> Option<&'static Path> {
    config().dump_dir.as_deref()
}

/// Linked hipRTC `(major, minor)` and HIP runtime build version (`hipRuntimeGetVersion`),
/// cached once. Including `hip_runtime` distinguishes ROCm upgrades even when `hiprtcVersion`
/// stays fixed across releases (R240).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct JitVersion {
    pub(crate) hiprtc_major: i32,
    pub(crate) hiprtc_minor: i32,
    pub(crate) hip_runtime: i32,
}

#[allow(dead_code)]
pub(super) fn hiprtc_version() -> Result<JitVersion, Failure> {
    static VERSION: OnceLock<JitVersion> = OnceLock::new();
    if let Some(&v) = VERSION.get() {
        return Ok(v);
    }
    let (mut major, mut minor, mut runtime) = (0i32, 0i32, 0i32);
    // SAFETY: `major`, `minor`, and `runtime` are valid output locations.
    call(unsafe { ffi::hmr_jit_version(&mut major, &mut minor, &mut runtime) })?;
    Ok(*VERSION.get_or_init(|| JitVersion {
        hiprtc_major: major,
        hiprtc_minor: minor,
        hip_runtime: runtime,
    }))
}

/// Content-addressed key for a JIT kernel: SHA-256 over architecture, compiler version, homura
/// version, options, kernel name / name expression, and source.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct KernelKey([u8; 32]);

impl KernelKey {
    pub(crate) fn hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Everything needed to compile or load a JIT kernel.
#[derive(Clone, Debug)]
pub(crate) struct KernelSpec {
    /// Base GPU architecture without target feature suffix (e.g., `"gfx1201"`).
    pub(crate) arch: String,
    /// Self-contained HIP C++ source.
    pub(crate) source: String,
    /// Symbol name when `name_expr` is `None` (an `extern "C"` kernel).
    pub(crate) kernel_name: String,
    /// Optional C++ template name expression passed to `hiprtcAddNameExpression`.
    pub(crate) name_expr: Option<String>,
    /// Extra hipRTC flags beyond `--offload-arch`, `-O3`, `-std=c++17`, `-ffp-contract=off`.
    pub(crate) options: Vec<String>,
}

impl KernelSpec {
    /// Strips target feature suffixes (e.g. `gfx1201:xnack-` -> `gfx1201`).
    fn normalized_arch(&self) -> &str {
        self.arch.split(':').next().unwrap_or(&self.arch)
    }

    /// Computes the deterministic content-addressed cache key for this specification.
    #[allow(dead_code)] // Used by step 3's fused kernel compilation path and step 2 tests.
    pub(crate) fn key(&self, ver: JitVersion) -> KernelKey {
        let mut h = Sha256::new();
        h.update(b"homura-jit-key-v2");
        h.update_len_prefixed(env!("CARGO_PKG_VERSION").as_bytes());
        h.update(&ver.hiprtc_major.to_le_bytes());
        h.update(&ver.hiprtc_minor.to_le_bytes());
        h.update(&ver.hip_runtime.to_le_bytes());
        h.update_len_prefixed(self.normalized_arch().as_bytes());
        h.update(&(self.options.len() as u64).to_le_bytes());
        for opt in &self.options {
            h.update_len_prefixed(opt.as_bytes());
        }
        h.update_len_prefixed(self.kernel_name.as_bytes());
        match &self.name_expr {
            Some(expr) => {
                h.update(&[1]);
                h.update_len_prefixed(expr.as_bytes());
            }
            None => h.update(&[0]),
        }
        h.update_len_prefixed(self.source.as_bytes());
        KernelKey(h.finalize())
    }
}

/// Loaded GPU module and function handle. Unloaded on drop (entries kept in the process-lifetime
/// global cache stay alive until exit so unloading never races HIP teardown).
#[derive(Debug)]
pub(crate) struct JitKernel {
    raw: ffi::hmr_kernel_t,
}

// SAFETY: `hmr_kernel_t` holds immutable `device`, `hipModule_t`, and `hipFunction_t` handles
// that HIP allows launching from any thread (serialized per context by `RocmExec`).
unsafe impl Send for JitKernel {}
// SAFETY: see above.
unsafe impl Sync for JitKernel {}

impl JitKernel {
    /// Launches this kernel on `ctx`'s stream (must be called inside `RocmExec`).
    ///
    /// # Safety
    ///
    /// `args` must point to valid kernel argument values matching this kernel's ABI for the
    /// duration of the `hipModuleLaunchKernel` call, and all device pointers inside `args` must
    /// remain live on `ctx`'s device in stream order.
    #[allow(dead_code)] // Used by step 3's fused kernel submission and step 2 tests.
    pub(crate) unsafe fn launch(
        &self,
        ctx: &Context,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), Failure> {
        debug_assert!(
            holds_exec(ctx.index()),
            "internal error: JitKernel::launch called outside RocmExec({})",
            ctx.index()
        );
        let ptr = if args.is_empty() {
            std::ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: caller upholds `args` validity; `self.raw` and `ctx.raw()` are live handles.
        call(unsafe {
            ffi::hmr_jit_launch(
                ctx.raw(),
                self.raw,
                grid.as_ptr(),
                block.as_ptr(),
                shared_mem,
                ptr,
                args.len() as i32,
            )
        })
    }
}

impl Drop for JitKernel {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a live kernel handle owned exclusively by `self`.
            let _ = call(unsafe { ffi::hmr_jit_unload(self.raw) });
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Where a kernel came from on load, for diagnostics (`HOMURA_FUSION_LOG=1`) and tests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CacheSource {
    Memory,
    Disk,
    Compiled,
}

#[derive(Debug)]
struct InFlight {
    state: Mutex<InFlightState>,
    ready: Condvar,
}

#[derive(Debug)]
enum InFlightState {
    Pending,
    Done(Result<Arc<JitKernel>, (ffi::hmr_status, String)>),
}

#[derive(Debug)]
enum CacheEntry {
    Ready(Arc<JitKernel>),
    InFlight(Arc<InFlight>),
}

/// Two-level kernel cache: per-(device, key) in-memory map protected by `Rank::JitCache`, backed
/// by an atomic on-disk code object cache.
#[derive(Debug)]
pub(crate) struct KernelCache {
    entries: Mutex<HashMap<(u32, KernelKey), CacheEntry>>,
}

impl KernelCache {
    pub(crate) fn new() -> Self {
        KernelCache {
            entries: Mutex::new(HashMap::new()),
        }
    }

    #[allow(dead_code)] // Used by step 3's fused kernel compilation path.
    pub(crate) fn global() -> &'static KernelCache {
        static CACHE: OnceLock<KernelCache> = OnceLock::new();
        CACHE.get_or_init(KernelCache::new)
    }

    /// Fast lookup of an already-loaded kernel. Safe to call while holding `RocmExec` because
    /// `Rank::RocmExec < Rank::JitCache`.
    #[allow(dead_code)] // Used by step 3's fast-path cache lookup and step 2 tests.
    pub(crate) fn get_ready(&self, device: u32, key: KernelKey) -> Option<Arc<JitKernel>> {
        let _rank = locks::acquire(Rank::JitCache);
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match guard.get(&(device, key)) {
            Some(CacheEntry::Ready(k)) => Some(Arc::clone(k)),
            _ => None,
        }
    }

    /// Compiles (or loads from disk) and inserts the kernel for `(device, key)`.
    ///
    /// Must be called **outside** `RocmExec` so hipRTC compilation never blocks unrelated threads.
    /// Concurrent callers requesting the same `(device, key)` deduplicate compilation.
    pub(crate) fn get_or_compile(
        &self,
        device: u32,
        spec: &KernelSpec,
        key: KernelKey,
        cache_dir: Option<&Path>,
    ) -> Result<(Arc<JitKernel>, CacheSource), Failure> {
        debug_assert!(
            !holds_exec(device),
            "internal error: hipRTC compile/load called while holding RocmExec({device})"
        );
        let waiter = {
            let _rank = locks::acquire(Rank::JitCache);
            let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            match guard.get(&(device, key)) {
                Some(CacheEntry::Ready(k)) => {
                    if fusion_log_enabled() {
                        eprintln!(
                            "homura: jit hit=memory device=rocm:{device} key={}",
                            key.hex()
                        );
                    }
                    return Ok((Arc::clone(k), CacheSource::Memory));
                }
                Some(CacheEntry::InFlight(inflight)) => Some(Arc::clone(inflight)),
                None => {
                    let inflight = Arc::new(InFlight {
                        state: Mutex::new(InFlightState::Pending),
                        ready: Condvar::new(),
                    });
                    guard.insert((device, key), CacheEntry::InFlight(Arc::clone(&inflight)));
                    None
                }
            }
        };

        if let Some(inflight) = waiter {
            // Wait outside `Rank::JitCache` for the owner thread to finish compiling.
            let mut st = inflight.state.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(*st, InFlightState::Pending) {
                st = inflight.ready.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            return match &*st {
                InFlightState::Done(Ok(k)) => Ok((Arc::clone(k), CacheSource::Memory)),
                InFlightState::Done(Err((status, msg))) => Err(Failure {
                    status: *status,
                    message: msg.clone(),
                    deferred: false,
                }),
                InFlightState::Pending => unreachable!(),
            };
        }

        // We own the `InFlight` slot. Use a drop guard so even a panic cleans up and wakes
        // any waiting threads instead of deadlocking them.
        struct FinishGuard<'a> {
            cache: &'a KernelCache,
            device: u32,
            key: KernelKey,
            finished: bool,
        }
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                if !self.finished {
                    self.cache.finish_inflight(
                        self.device,
                        self.key,
                        Err((
                            ffi::HMR_INTERNAL_ERROR,
                            "JIT compilation panicked".to_string(),
                        )),
                    );
                }
            }
        }
        let mut guard = FinishGuard {
            cache: self,
            device,
            key,
            finished: false,
        };

        let outcome = compile_or_load_uncached(device, spec, key, cache_dir);
        guard.finished = true;
        match outcome {
            Ok((kernel, src)) => {
                self.finish_inflight(device, key, Ok(Arc::clone(&kernel)));
                if fusion_log_enabled() {
                    let tag = match src {
                        CacheSource::Disk => "disk",
                        CacheSource::Compiled => "compile",
                        CacheSource::Memory => "memory",
                    };
                    eprintln!(
                        "homura: jit hit={tag} device=rocm:{device} key={}",
                        key.hex()
                    );
                }
                Ok((kernel, src))
            }
            Err(f) => {
                self.finish_inflight(device, key, Err((f.status, f.message.clone())));
                Err(f)
            }
        }
    }

    fn finish_inflight(
        &self,
        device: u32,
        key: KernelKey,
        outcome: Result<Arc<JitKernel>, (ffi::hmr_status, String)>,
    ) {
        let inflight = {
            let _rank = locks::acquire(Rank::JitCache);
            let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let prev = match &outcome {
                Ok(kernel) => guard.insert((device, key), CacheEntry::Ready(Arc::clone(kernel))),
                Err(_) => guard.remove(&(device, key)),
            };
            match prev {
                Some(CacheEntry::InFlight(f)) => Some(f),
                _ => None,
            }
        };
        if let Some(inflight) = inflight {
            let mut st = inflight.state.lock().unwrap_or_else(|e| e.into_inner());
            *st = InFlightState::Done(outcome);
            inflight.ready.notify_all();
        }
    }
}

/// Compiles or loads a batch of missing kernels off `RocmExec`, running multiple misses in
/// parallel across threads.
#[allow(dead_code)]
pub(super) fn compile_batch(
    cache: &KernelCache,
    device: u32,
    jobs: &[(KernelSpec, KernelKey)],
    cache_dir: Option<&Path>,
) -> Result<Vec<(KernelKey, Arc<JitKernel>)>, Failure> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    if jobs.len() == 1 {
        let (spec, key) = &jobs[0];
        let (k, _) = cache.get_or_compile(device, spec, *key, cache_dir)?;
        return Ok(vec![(*key, k)]);
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(spec, key)| {
                let key = *key;
                scope.spawn(move || {
                    cache
                        .get_or_compile(device, spec, key, cache_dir)
                        .map(|(k, _)| (key, k))
                })
            })
            .collect();
        let mut results = Vec::with_capacity(jobs.len());
        let mut first_err: Option<Failure> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(pair)) => results.push(pair),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Failure {
                            status: ffi::HMR_INTERNAL_ERROR,
                            message: "JIT compiler thread panicked".to_string(),
                            deferred: false,
                        });
                    }
                }
            }
        }
        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(results)
        }
    })
}

fn compile_or_load_uncached(
    device: u32,
    spec: &KernelSpec,
    key: KernelKey,
    cache_dir: Option<&Path>,
) -> Result<(Arc<JitKernel>, CacheSource), Failure> {
    if let Some(dir) = dump_dir() {
        let _ = dump_source(dir, key, &spec.source);
    }
    if let Some(dir) = cache_dir
        && let Some(entry) = read_disk_cache(dir, key)
    {
        match load_code_object(device, &entry.code, &entry.lowered_name) {
            Ok(kernel) => return Ok((Arc::new(kernel), CacheSource::Disk)),
            Err(_) => {
                // Treat an unloadable cached object (e.g., corrupted ELF) as a cache miss.
                let _ = fs::remove_file(disk_cache_path(dir, key));
            }
        }
    }

    let entry = compile_to_code_object(spec)?;
    if let Some(dir) = cache_dir {
        let _ = write_disk_cache(dir, key, &entry);
    }
    let kernel = load_code_object(device, &entry.code, &entry.lowered_name)?;
    Ok((Arc::new(kernel), CacheSource::Compiled))
}

fn dump_source(dir: &Path, key: KernelKey, source: &str) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.hip", key.hex()));
    if !path.exists() {
        atomic_write(&path, source.as_bytes())?;
    }
    Ok(())
}

/// Compiled code object plus its resolved ELF symbol name.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DiskEntry {
    lowered_name: String,
    code: Vec<u8>,
}

fn compile_to_code_object(spec: &KernelSpec) -> Result<DiskEntry, Failure> {
    let c_arch = CString::new(spec.normalized_arch()).map_err(|_| Failure {
        status: ffi::HMR_INVALID,
        message: "hmr_jit_compile: arch contains NUL byte".to_string(),
        deferred: false,
    })?;
    let c_source = CString::new(spec.source.as_str()).map_err(|_| Failure {
        status: ffi::HMR_INVALID,
        message: "hmr_jit_compile: source contains NUL byte".to_string(),
        deferred: false,
    })?;
    let c_expr = spec
        .name_expr
        .as_deref()
        .map(|s| {
            CString::new(s).map_err(|_| Failure {
                status: ffi::HMR_INVALID,
                message: "hmr_jit_compile: name_expr contains NUL byte".to_string(),
                deferred: false,
            })
        })
        .transpose()?;
    let c_opts: Vec<CString> = spec
        .options
        .iter()
        .map(|o| {
            CString::new(o.as_str()).map_err(|_| Failure {
                status: ffi::HMR_INVALID,
                message: "hmr_jit_compile: option contains NUL byte".to_string(),
                deferred: false,
            })
        })
        .collect::<Result<_, _>>()?;
    let opt_ptrs: Vec<*const std::ffi::c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

    let mut code_ptr: *mut u8 = std::ptr::null_mut();
    let mut code_len: usize = 0;
    let mut lowered_buf = if c_expr.is_some() {
        vec![0u8; MAX_LOWERED_NAME_LEN]
    } else {
        Vec::new()
    };

    // SAFETY: all C strings are NUL-terminated and live across the call; output pointers are valid.
    call(unsafe {
        ffi::hmr_jit_compile(
            c_arch.as_ptr(),
            c_source.as_ptr(),
            c_expr.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            if opt_ptrs.is_empty() {
                std::ptr::null()
            } else {
                opt_ptrs.as_ptr()
            },
            opt_ptrs.len() as i32,
            &mut code_ptr,
            &mut code_len,
            if lowered_buf.is_empty() {
                std::ptr::null_mut()
            } else {
                lowered_buf.as_mut_ptr().cast()
            },
            lowered_buf.len(),
        )
    })?;

    struct CodeGuard(*mut u8);
    impl Drop for CodeGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `hmr_jit_compile`.
                unsafe { ffi::hmr_jit_free_code(self.0) };
            }
        }
    }
    let _free = CodeGuard(code_ptr);

    // SAFETY: `hmr_jit_compile` returned `HMR_OK`, so `code_ptr` holds `code_len` readable bytes.
    let code = unsafe { std::slice::from_raw_parts(code_ptr, code_len) }.to_vec();

    let lowered_name = if c_expr.is_some() {
        // SAFETY: `hmr_jit_compile` NUL-terminated `lowered_buf` on success.
        unsafe { CStr::from_ptr(lowered_buf.as_ptr().cast()) }
            .to_str()
            .map_err(|_| Failure {
                status: ffi::HMR_INTERNAL_ERROR,
                message: "hmr_jit_compile returned non-UTF-8 lowered name".to_string(),
                deferred: false,
            })?
            .to_string()
    } else {
        spec.kernel_name.clone()
    };

    Ok(DiskEntry { lowered_name, code })
}

fn load_code_object(device: u32, code: &[u8], kernel_name: &str) -> Result<JitKernel, Failure> {
    let c_name = CString::new(kernel_name).map_err(|_| Failure {
        status: ffi::HMR_INVALID,
        message: "hmr_jit_load: kernel_name contains NUL byte".to_string(),
        deferred: false,
    })?;
    let mut raw: ffi::hmr_kernel_t = std::ptr::null_mut();
    // SAFETY: `code` is non-empty valid memory, `c_name` is NUL-terminated, `raw` is a valid out slot.
    call(unsafe {
        ffi::hmr_jit_load(
            device as i32,
            code.as_ptr(),
            code.len(),
            c_name.as_ptr(),
            &mut raw,
        )
    })?;
    Ok(JitKernel { raw })
}

fn disk_cache_path(dir: &Path, key: KernelKey) -> PathBuf {
    dir.join(format!("{}.hsaco.cache", key.hex()))
}

fn encode_disk_entry(key: KernelKey, entry: &DiskEntry) -> Vec<u8> {
    let name_bytes = entry.lowered_name.as_bytes();
    let mut payload_hash = Sha256::new();
    payload_hash.update_len_prefixed(name_bytes);
    payload_hash.update_len_prefixed(&entry.code);
    let digest = payload_hash.finalize();

    let mut out = Vec::with_capacity(DISK_HEADER_LEN + name_bytes.len() + entry.code.len());
    out.extend_from_slice(DISK_MAGIC);
    out.extend_from_slice(&key.0);
    out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(entry.code.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(name_bytes);
    out.extend_from_slice(&entry.code);
    out
}

fn decode_disk_entry(expected_key: KernelKey, bytes: &[u8]) -> Option<DiskEntry> {
    if bytes.len() < DISK_HEADER_LEN {
        return None;
    }
    if &bytes[0..8] != DISK_MAGIC {
        return None;
    }
    if bytes[8..40] != expected_key.0 {
        return None;
    }
    let name_len = u32::from_le_bytes(bytes[40..44].try_into().ok()?) as usize;
    let code_len = u64::from_le_bytes(bytes[44..52].try_into().ok()?) as usize;
    if code_len == 0 {
        return None;
    }
    let expected_digest = &bytes[52..84];
    let total = DISK_HEADER_LEN
        .checked_add(name_len)?
        .checked_add(code_len)?;
    if bytes.len() != total {
        return None;
    }
    let name_bytes = &bytes[DISK_HEADER_LEN..DISK_HEADER_LEN + name_len];
    let code_bytes = &bytes[DISK_HEADER_LEN + name_len..];
    let mut payload_hash = Sha256::new();
    payload_hash.update_len_prefixed(name_bytes);
    payload_hash.update_len_prefixed(code_bytes);
    if payload_hash.finalize().as_slice() != expected_digest {
        return None;
    }
    let lowered_name = std::str::from_utf8(name_bytes).ok()?.to_string();
    Some(DiskEntry {
        lowered_name,
        code: code_bytes.to_vec(),
    })
}

fn read_disk_cache(dir: &Path, key: KernelKey) -> Option<DiskEntry> {
    let path = disk_cache_path(dir, key);
    let bytes = fs::read(&path).ok()?;
    match decode_disk_entry(key, &bytes) {
        Some(entry) => Some(entry),
        None => {
            // Corrupt or truncated cache file: delete so the caller recompiles cleanly.
            let _ = fs::remove_file(&path);
            None
        }
    }
}

fn write_disk_cache(dir: &Path, key: KernelKey, entry: &DiskEntry) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = disk_cache_path(dir, key);
    let encoded = encode_disk_entry(key, entry);
    atomic_write(&path, &encoded)
}

/// Writes `bytes` to a unique temporary file in the same directory as `dst` and atomically
/// renames it into place so concurrent readers never observe partial files.
fn atomic_write(dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".tmp.{}.{seq}", std::process::id()));
    let write_res = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Minimal FIPS 180-4 SHA-256 implementation (no external crate dependency).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Sha256 {
            state: Self::H0,
            buf: [0; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn update_len_prefixed(&mut self, data: &[u8]) {
        self.update(&(data.len() as u64).to_le_bytes());
        self.update(data);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let pad = [0u8; 56];
        if self.buf_len < 56 {
            self.update(&pad[..56 - self.buf_len]);
        }
        self.update(&bit_len.to_be_bytes());
        debug_assert_eq!(self.buf_len, 0);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: [u8; 32]) -> String {
        KernelKey(bytes).hex()
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            hex(h.finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex(h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex(h.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cache_key_normalizes_arch_and_distinguishes_fields() {
        let v1 = JitVersion {
            hiprtc_major: 9,
            hiprtc_minor: 0,
            hip_runtime: 71_726_434,
        };
        let v_minor = JitVersion {
            hiprtc_minor: 1,
            ..v1
        };
        let v_runtime = JitVersion {
            hip_runtime: 71_626_385,
            ..v1
        };
        let base = KernelSpec {
            arch: "gfx1201:sramecc+:xnack-".into(),
            source: "extern \"C\" __global__ void k() {}".into(),
            kernel_name: "k".into(),
            name_expr: None,
            options: vec!["-DFOO=1".into()],
        };
        let mut same_arch = base.clone();
        same_arch.arch = "gfx1201".into();
        assert_eq!(base.key(v1), same_arch.key(v1));

        assert_ne!(base.key(v1), base.key(v_minor));
        assert_ne!(base.key(v1), base.key(v_runtime));
        let mut diff_opt = base.clone();
        diff_opt.options = vec!["-DFOO=2".into()];
        assert_ne!(base.key(v1), diff_opt.key(v1));
        let mut extra_opt = base.clone();
        extra_opt.options.push("-DBAR=2".into());
        assert_ne!(base.key(v1), extra_opt.key(v1));

        let mut diff_expr = base.clone();
        diff_expr.name_expr = Some("k<float>".into());
        assert_ne!(base.key(v1), diff_expr.key(v1));
    }

    #[test]
    fn disk_cache_roundtrip_and_corruption_cleanup() {
        let dir =
            std::env::temp_dir().join(format!("homura-jit-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let key = KernelKey([0x42; 32]);
        let entry = DiskEntry {
            lowered_name: "_Z1kIfEvPT_".into(),
            code: vec![0x7f, b'E', b'L', b'F', 1, 2, 3, 4],
        };
        write_disk_cache(&dir, key, &entry).unwrap();
        assert_eq!(read_disk_cache(&dir, key), Some(entry.clone()));
        // A valid entry encoded for a different key must be rejected.
        let encoded = encode_disk_entry(key, &entry);
        assert_eq!(decode_disk_entry(KernelKey([0x43; 32]), &encoded), None);

        // Shifting (name_len, code_len) with the same total payload length must be rejected (R240).
        let mut shifted = encoded.clone();
        let new_name_len = (entry.lowered_name.len() as u32) + 1;
        let new_code_len = (entry.code.len() as u64) - 1;
        shifted[40..44].copy_from_slice(&new_name_len.to_le_bytes());
        shifted[44..52].copy_from_slice(&new_code_len.to_le_bytes());
        assert_eq!(decode_disk_entry(key, &shifted), None);

        // Corrupt a payload byte: reader must reject and remove the file.
        let path = disk_cache_path(&dir, key);
        let mut raw = fs::read(&path).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        fs::write(&path, &raw).unwrap();
        assert_eq!(read_disk_cache(&dir, key), None);
        assert!(!path.exists(), "corrupt disk cache entry should be removed");

        // Truncated file is also rejected and removed.
        fs::write(&path, b"HMRJIT01short").unwrap();
        assert_eq!(read_disk_cache(&dir, key), None);
        assert!(!path.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
