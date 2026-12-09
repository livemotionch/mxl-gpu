//! GPU copies of MXL flows: Rust bindings to `libmxl-gpu` (see `include/mxl-gpu/gpu.h`
//! and `docs/protocol.md` in the repository).
//!
//! The library is loaded at run time (`libmxl-gpu.so.0`), so a crate using it builds
//! without it and runs without it (then [`Api::load`] fails and the caller keeps
//! reading host grains).
//!
//! Reader contract: [`Reader::wait_grain`] gives the slot's byte offset in the imported
//! memory; use it on the GPU, wait for that work, then [`Reader::check_grain`]: only
//! then is what was read valid. Writer contract: [`Writer::begin_grain`], write the slot
//! on the GPU, wait for it, then [`Writer::commit_grain`].
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};
use std::sync::Arc;

use libloading::Library;

/// `mxlGpuStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    NotReady,
    TooLate,
    Timeout,
    Stale,
    InvalidArg,
    System,
    Locked,
    NoCuda,
    OtherGpu,
    Unknown(i32),
}

impl Status {
    fn from(code: c_int) -> Result<(), Status> {
        Err(match code {
            0 => return Ok(()),
            1 => Status::NotReady,
            2 => Status::TooLate,
            3 => Status::Timeout,
            4 => Status::Stale,
            5 => Status::InvalidArg,
            6 => Status::System,
            7 => Status::Locked,
            8 => Status::NoCuda,
            9 => Status::OtherGpu,
            c => Status::Unknown(c),
        })
    }
}

impl std::fmt::Display for Status {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Status {}

pub const HANDLE_CUDA_VMM_POSIX_FD: u32 = 1;
pub const WRITER_NATIVE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMemory {
    version: u32,
    handle_type: u32,
    fd: i32,
    slot_count: u32,
    slot_stride: u64,
    grain_size: u64,
    alloc_size: u64,
    generation: u64,
    device_uuid: [u8; 16],
    reserved: [u8; 64],
}

/// `mxlGpuWriterConfig`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawWriterConfig {
    pub version: u32,
    pub flags: u32,
    pub handle_type: u32,
    pub fd: i32,
    pub slot_count: u32,
    pub pad: u32,
    pub slot_stride: u64,
    pub grain_size: u64,
    pub alloc_size: u64,
    pub device_uuid: [u8; 16],
    pub reserved: [u8; 64],
}

const _: () = assert!(std::mem::size_of::<RawMemory>() == 128);
const _: () = assert!(std::mem::size_of::<RawWriterConfig>() == 128);

type P = *mut c_void;

struct Fns {
    status_name: unsafe extern "C" fn(c_int) -> *const c_char,
    create_reader: unsafe extern "C" fn(*const c_char, *const c_char, *const u8, *const c_char, *mut P) -> c_int,
    reader_get_memory: unsafe extern "C" fn(P, *mut RawMemory) -> c_int,
    reader_wait_grain: unsafe extern "C" fn(P, u64, u64, u64, *mut u64, *mut u64) -> c_int,
    reader_check_grain: unsafe extern "C" fn(P, u64, u64) -> c_int,
    reader_get_head: unsafe extern "C" fn(P, *mut u64) -> c_int,
    release_reader: unsafe extern "C" fn(P),
    reader_want_host: unsafe extern "C" fn(P, bool) -> c_int,
    /// 0.3; absent in older libraries (then every copy counts as an agent's).
    reader_is_native: Option<unsafe extern "C" fn(P, *mut bool) -> c_int>,
    writer_wanted_slots: unsafe extern "C" fn(P, *mut u32) -> c_int,
    wanted_slots: unsafe extern "C" fn(*const c_char, *const c_char, *const u8, *mut u32) -> c_int,
    create_host_demand_ex: unsafe extern "C" fn(P, *const c_char, *const c_char, *mut P) -> c_int,
    create_writer: unsafe extern "C" fn(*const c_char, *const c_char, *const RawWriterConfig, u64, *mut P) -> c_int,
    writer_begin: unsafe extern "C" fn(P, u64, *mut u64) -> c_int,
    writer_commit: unsafe extern "C" fn(P, u64) -> c_int,
    writer_heartbeat: unsafe extern "C" fn(P),
    writer_has_readers: unsafe extern "C" fn(P, *mut bool) -> c_int,
    writer_generation: unsafe extern "C" fn(P) -> u64,
    release_writer: unsafe extern "C" fn(P),
    create_host_demand: unsafe extern "C" fn(P, *const c_char, *mut P) -> c_int,
    host_wanted: unsafe extern "C" fn(P, u64) -> bool,
    release_host_demand: unsafe extern "C" fn(P),
    cuda_ordinal: unsafe extern "C" fn(*const u8, *mut c_int) -> c_int,
    cuda_uuid: unsafe extern "C" fn(c_int, *mut u8) -> c_int,
    cuda_allocate: unsafe extern "C" fn(c_int, u64, u32, *mut RawWriterConfig, *mut u64, *mut P) -> c_int,
    cuda_import: unsafe extern "C" fn(c_int, *mut RawMemory, *mut u64, *mut P) -> c_int,
    cuda_free: unsafe extern "C" fn(P),
}

/// The loaded library. Cheap to clone.
#[derive(Clone)]
pub struct Api {
    fns: Arc<Fns>,
    _lib: Arc<Library>,
}

impl Api {
    /// Loads `libmxl-gpu.so.0` (or `$MXL_GPU_LIB`).
    pub fn load() -> Result<Api, String> {
        let name = std::env::var("MXL_GPU_LIB").unwrap_or_else(|_| "libmxl-gpu.so.0".into());
        Self::load_from(&name)
    }

    pub fn load_from(path: &str) -> Result<Api, String> {
        // SAFETY: loading a C library whose symbols are looked up with their exact types below.
        let lib = unsafe { Library::new(path) }.map_err(|e| format!("{path}: {e}"))?;
        macro_rules! sym {
            ($n:literal) => {
                // SAFETY: the type matches the declaration in gpu.h.
                *unsafe { lib.get(concat!($n, "\0").as_bytes()) }.map_err(|e| format!("{path}: {}: {e}", $n))?
            };
        }
        let fns = Fns {
            status_name: sym!("mxlGpuStatusName"),
            create_reader: sym!("mxlGpuCreateReader"),
            reader_get_memory: sym!("mxlGpuReaderGetMemory"),
            reader_wait_grain: sym!("mxlGpuReaderWaitGrain"),
            reader_check_grain: sym!("mxlGpuReaderCheckGrain"),
            reader_get_head: sym!("mxlGpuReaderGetHead"),
            release_reader: sym!("mxlGpuReleaseReader"),
            reader_want_host: sym!("mxlGpuReaderWantHost"),
            // SAFETY: the type matches the declaration in gpu.h.
            reader_is_native: unsafe { lib.get::<unsafe extern "C" fn(P, *mut bool) -> c_int>(b"mxlGpuReaderIsNative\0") }.ok().map(|f| *f),
            writer_wanted_slots: sym!("mxlGpuWriterWantedSlots"),
            wanted_slots: sym!("mxlGpuWantedSlots"),
            create_host_demand_ex: sym!("mxlGpuCreateHostDemandEx"),
            create_writer: sym!("mxlGpuCreateWriter"),
            writer_begin: sym!("mxlGpuWriterBeginGrain"),
            writer_commit: sym!("mxlGpuWriterCommitGrain"),
            writer_heartbeat: sym!("mxlGpuWriterHeartbeat"),
            writer_has_readers: sym!("mxlGpuWriterHasReaders"),
            writer_generation: sym!("mxlGpuWriterGeneration"),
            release_writer: sym!("mxlGpuReleaseWriter"),
            create_host_demand: sym!("mxlGpuCreateHostDemand"),
            host_wanted: sym!("mxlGpuHostWanted"),
            release_host_demand: sym!("mxlGpuReleaseHostDemand"),
            cuda_ordinal: sym!("mxlGpuCudaOrdinal"),
            cuda_uuid: sym!("mxlGpuCudaUuid"),
            cuda_allocate: sym!("mxlGpuCudaAllocate"),
            cuda_import: sym!("mxlGpuCudaImport"),
            cuda_free: sym!("mxlGpuCudaFree"),
        };
        Ok(Api { fns: Arc::new(fns), _lib: Arc::new(lib) })
    }

    pub fn status_name(&self, s: Status) -> String {
        let code = match s {
            Status::NotReady => 1,
            Status::TooLate => 2,
            Status::Timeout => 3,
            Status::Stale => 4,
            Status::InvalidArg => 5,
            Status::System => 6,
            Status::Locked => 7,
            Status::NoCuda => 8,
            Status::OtherGpu => 9,
            Status::Unknown(c) => c,
        };
        // SAFETY: returns a static string.
        unsafe { CStr::from_ptr((self.fns.status_name)(code)) }.to_string_lossy().into_owned()
    }

    /// The CUDA ordinal of the GPU with this UUID, as this process sees it.
    pub fn cuda_ordinal(&self, uuid: &[u8; 16]) -> Result<i32, Status> {
        let mut o: c_int = -1;
        // SAFETY: valid pointers.
        Status::from(unsafe { (self.fns.cuda_ordinal)(uuid.as_ptr(), &mut o) })?;
        Ok(o)
    }

    /// The largest ring readers of a copy ask for (0.2), without being its filler.
    pub fn wanted_slots(&self, domain: &str, flow_id: &str, device_uuid: &[u8; 16]) -> Result<u32, Status> {
        let (d, f) = (cstr(domain)?, cstr(flow_id)?);
        let mut n = 0u32;
        // SAFETY: valid C strings and pointers.
        Status::from(unsafe { (self.fns.wanted_slots)(d.as_ptr(), f.as_ptr(), device_uuid.as_ptr(), &mut n) })?;
        Ok(n)
    }

    pub fn cuda_uuid(&self, ordinal: i32) -> Result<[u8; 16], Status> {
        let mut u = [0u8; 16];
        // SAFETY: valid pointers.
        Status::from(unsafe { (self.fns.cuda_uuid)(ordinal, u.as_mut_ptr()) })?;
        Ok(u)
    }
}

fn cstr(s: &str) -> Result<CString, Status> {
    CString::new(s).map_err(|_| Status::InvalidArg)
}

/// The memory of a copy, for a reader to import (CUDA: `cuMemImportFromShareableHandle`;
/// Vulkan: `VkImportMemoryFdInfoKHR` with `OPAQUE_FD`, `allocation_size` = `alloc_size`).
#[derive(Debug)]
pub struct Memory {
    pub fd: OwnedFd,
    pub handle_type: u32,
    pub slot_count: u32,
    pub slot_stride: u64,
    pub grain_size: u64,
    pub alloc_size: u64,
    pub generation: u64,
    pub device_uuid: [u8; 16],
}

/// A reader of one GPU copy. Holds the demand while it lives.
pub struct Reader {
    api: Api,
    raw: P,
}

// SAFETY: the C reader is thread-safe (its state is atomics and a mutex).
unsafe impl Send for Reader {}
unsafe impl Sync for Reader {}

impl Reader {
    pub fn new(api: &Api, domain: &str, flow_id: &str, device_uuid: &[u8; 16], options: Option<&str>) -> Result<Reader, Status> {
        let (d, f) = (cstr(domain)?, cstr(flow_id)?);
        let o = options.map(cstr).transpose()?;
        let mut raw: P = std::ptr::null_mut();
        // SAFETY: valid C strings and pointers.
        Status::from(unsafe {
            (api.fns.create_reader)(d.as_ptr(), f.as_ptr(), device_uuid.as_ptr(), o.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), &mut raw)
        })?;
        Ok(Reader { api: api.clone(), raw })
    }

    /// The current memory (a new fd), or `NotReady`.
    pub fn memory(&self) -> Result<Memory, Status> {
        // SAFETY: plain old data, all-zero is valid.
        let mut m: RawMemory = unsafe { std::mem::zeroed() };
        // SAFETY: valid pointers.
        Status::from(unsafe { (self.api.fns.reader_get_memory)(self.raw, &mut m) })?;
        Ok(Memory {
            // SAFETY: the library hands us a new fd.
            fd: unsafe { OwnedFd::from_raw_fd(m.fd) },
            handle_type: m.handle_type,
            slot_count: m.slot_count,
            slot_stride: m.slot_stride,
            grain_size: m.grain_size,
            alloc_size: m.alloc_size,
            generation: m.generation,
            device_uuid: m.device_uuid,
        })
    }

    /// Waits for grain `index`; returns (slot offset, TAI time it was published).
    pub fn wait_grain(&self, generation: u64, index: u64, timeout_ns: u64) -> Result<(u64, u64), Status> {
        let (mut off, mut ready) = (0u64, 0u64);
        // SAFETY: valid pointers.
        Status::from(unsafe { (self.api.fns.reader_wait_grain)(self.raw, generation, index, timeout_ns, &mut off, &mut ready) })?;
        Ok((off, ready))
    }

    /// After the GPU work that read the slot completed: is it still grain `index`?
    pub fn check_grain(&self, generation: u64, index: u64) -> Result<(), Status> {
        // SAFETY: plain call.
        Status::from(unsafe { (self.api.fns.reader_check_grain)(self.raw, generation, index) })
    }

    /// Whether this reader needs the flow's host payload too (0.2; see gpu.h).
    pub fn want_host(&self, want: bool) -> Result<(), Status> {
        // SAFETY: plain call.
        Status::from(unsafe { (self.api.fns.reader_want_host)(self.raw, want) })
    }

    /// Whether the copy is filled by the flow's own writer (0.3; see gpu.h): it is
    /// then ready no later than the host grain and worth waiting for. An agent's
    /// copy lags the host grain; a reader with no slack should not wait for it.
    /// False with a library older than 0.3.
    pub fn is_native(&self) -> bool {
        let Some(f) = self.api.fns.reader_is_native else { return false };
        let mut n = false;
        // SAFETY: valid pointer.
        let rc = unsafe { f(self.raw, &mut n) };
        rc == 0 && n
    }

    pub fn head(&self) -> Result<u64, Status> {
        let mut h = 0u64;
        // SAFETY: valid pointer.
        Status::from(unsafe { (self.api.fns.reader_get_head)(self.raw, &mut h) })?;
        Ok(h)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // SAFETY: created by create_reader, released once.
        unsafe { (self.api.fns.release_reader)(self.raw) }
    }
}

/// What a filler publishes: an exported allocation.
pub struct WriterConfig {
    pub raw: RawWriterConfig,
    /// The exported memory; the library keeps its own duplicate.
    pub fd: OwnedFd,
}

/// The filler of one GPU copy.
pub struct Writer {
    api: Api,
    raw: P,
}

// SAFETY: begin/commit/heartbeat touch atomics in shared memory only.
unsafe impl Send for Writer {}
unsafe impl Sync for Writer {}

impl Writer {
    pub fn new(api: &Api, domain: &str, flow_id: &str, config: &WriterConfig, native: bool, lock_timeout_ns: u64) -> Result<Writer, Status> {
        let (d, f) = (cstr(domain)?, cstr(flow_id)?);
        let mut c = config.raw;
        c.fd = std::os::fd::AsRawFd::as_raw_fd(&config.fd);
        if native {
            c.flags |= WRITER_NATIVE;
        }
        let mut raw: P = std::ptr::null_mut();
        // SAFETY: valid C strings and pointers; the library dups the fd.
        Status::from(unsafe { (api.fns.create_writer)(d.as_ptr(), f.as_ptr(), &c, lock_timeout_ns, &mut raw) })?;
        Ok(Writer { api: api.clone(), raw })
    }

    /// Marks the slot of `index` as being written; returns its byte offset.
    pub fn begin_grain(&self, index: u64) -> Result<u64, Status> {
        let mut off = 0u64;
        // SAFETY: valid pointer.
        Status::from(unsafe { (self.api.fns.writer_begin)(self.raw, index, &mut off) })?;
        Ok(off)
    }

    /// Publishes grain `index` (after the GPU work writing it completed).
    pub fn commit_grain(&self, index: u64) -> Result<(), Status> {
        // SAFETY: plain call.
        Status::from(unsafe { (self.api.fns.writer_commit)(self.raw, index) })
    }

    pub fn heartbeat(&self) {
        // SAFETY: plain call.
        unsafe { (self.api.fns.writer_heartbeat)(self.raw) }
    }

    pub fn has_readers(&self) -> bool {
        let mut r = false;
        // SAFETY: valid pointer.
        unsafe { (self.api.fns.writer_has_readers)(self.raw, &mut r) };
        r
    }

    pub fn generation(&self) -> u64 {
        // SAFETY: plain call.
        unsafe { (self.api.fns.writer_generation)(self.raw) }
    }

    /// The largest ring readers ask for (0.2); allocate a bigger one and become the filler again when it exceeds yours.
    pub fn wanted_slots(&self) -> u32 {
        let mut n = 0u32;
        // SAFETY: valid pointer.
        unsafe { (self.api.fns.writer_wanted_slots)(self.raw, &mut n) };
        n
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // SAFETY: created by create_writer, released once.
        unsafe { (self.api.fns.release_writer)(self.raw) }
    }
}

/// Whether core MXL readers read a GPU writer's own host flow lately.
pub struct HostDemand {
    api: Api,
    raw: P,
}

// SAFETY: a core reader used for runtime info only.
unsafe impl Send for HostDemand {}

impl HostDemand {
    /// `mxl_instance`: the writer's `mxlInstance` (libmxl must be loaded in the process).
    pub unsafe fn new(api: &Api, mxl_instance: *mut c_void, flow_id: &str) -> Result<HostDemand, Status> {
        let f = cstr(flow_id)?;
        let mut raw: P = std::ptr::null_mut();
        Status::from((api.fns.create_host_demand)(mxl_instance, f.as_ptr(), &mut raw))?;
        Ok(HostDemand { api: api.clone(), raw })
    }

    /// As [`HostDemand::new`], also counting GPU readers that want the host payload (0.2).
    pub unsafe fn new_ex(api: &Api, mxl_instance: *mut c_void, domain: &str, flow_id: &str) -> Result<HostDemand, Status> {
        let (d, f) = (cstr(domain)?, cstr(flow_id)?);
        let mut raw: P = std::ptr::null_mut();
        Status::from((api.fns.create_host_demand_ex)(mxl_instance, d.as_ptr(), f.as_ptr(), &mut raw))?;
        Ok(HostDemand { api: api.clone(), raw })
    }

    pub fn wanted(&self, window_ns: u64) -> bool {
        // SAFETY: plain call.
        unsafe { (self.api.fns.host_wanted)(self.raw, window_ns) }
    }
}

impl Drop for HostDemand {
    fn drop(&mut self) {
        // SAFETY: released once.
        unsafe { (self.api.fns.release_host_demand)(self.raw) }
    }
}

/// A CUDA VMM allocation or import (unmapped and released on drop; imports made by
/// other processes stay valid).
pub struct CudaMemory {
    api: Api,
    raw: P,
    /// The address in the device's primary context (CUDA users only).
    pub device_ptr: u64,
}

// SAFETY: an opaque handle released once.
unsafe impl Send for CudaMemory {}
unsafe impl Sync for CudaMemory {}

impl CudaMemory {
    /// Allocates an exportable ring of `slot_count` slots on GPU `ordinal`.
    pub fn allocate(api: &Api, ordinal: i32, grain_size: u64, slot_count: u32) -> Result<(CudaMemory, WriterConfig), Status> {
        // SAFETY: plain old data.
        let mut c: RawWriterConfig = unsafe { std::mem::zeroed() };
        let (mut ptr, mut raw) = (0u64, std::ptr::null_mut());
        // SAFETY: valid pointers.
        Status::from(unsafe { (api.fns.cuda_allocate)(ordinal, grain_size, slot_count, &mut c, &mut ptr, &mut raw) })?;
        // SAFETY: the library hands us the exported fd.
        let fd = unsafe { OwnedFd::from_raw_fd(c.fd) };
        Ok((CudaMemory { api: api.clone(), raw, device_ptr: ptr }, WriterConfig { raw: c, fd }))
    }

    /// Imports a reader's memory into GPU `ordinal` (consumes the fd).
    pub fn import(api: &Api, ordinal: i32, memory: Memory) -> Result<CudaMemory, Status> {
        let mut m = RawMemory {
            version: 1,
            handle_type: memory.handle_type,
            fd: memory.fd.into_raw_fd(),
            slot_count: memory.slot_count,
            slot_stride: memory.slot_stride,
            grain_size: memory.grain_size,
            alloc_size: memory.alloc_size,
            generation: memory.generation,
            device_uuid: memory.device_uuid,
            reserved: [0; 64],
        };
        let (mut ptr, mut raw) = (0u64, std::ptr::null_mut());
        // SAFETY: valid pointers; the library takes the fd.
        Status::from(unsafe { (api.fns.cuda_import)(ordinal, &mut m, &mut ptr, &mut raw) })?;
        Ok(CudaMemory { api: api.clone(), raw, device_ptr: ptr })
    }
}

impl Drop for CudaMemory {
    fn drop(&mut self) {
        // SAFETY: released once.
        unsafe { (self.api.fns.cuda_free)(self.raw) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    // Runs against the C library built in ../../build (cmake), else skipped.
    fn api() -> Option<Api> {
        let p = std::env::var("MXL_GPU_LIB")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/libmxl-gpu.so.0").to_string());
        Api::load_from(&p).ok()
    }

    #[test]
    fn reader_and_writer_with_a_memfd() {
        let Some(api) = api() else {
            eprintln!("libmxl-gpu not built: skipped");
            return;
        };
        let dir = format!("/dev/shm/mxl-gpu-rust-{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let flow = "5fbec3b1-1b0f-417d-9059-8b94a4710009";
        let uuid = [7u8; 16];
        // SAFETY: memfd_create with a static name.
        let fd = unsafe { libc_memfd() };
        let cfg = WriterConfig {
            raw: RawWriterConfig {
                version: 1,
                flags: 0,
                handle_type: HANDLE_CUDA_VMM_POSIX_FD,
                fd: -1,
                slot_count: 4,
                pad: 0,
                slot_stride: 4096,
                grain_size: 4000,
                alloc_size: 4 * 4096,
                device_uuid: uuid,
                reserved: [0; 64],
            },
            fd,
        };
        let r = Reader::new(&api, &dir, flow, &uuid, Some(r#"{"slots": 15}"#)).unwrap();
        let w = Writer::new(&api, &dir, flow, &cfg, false, 0).unwrap();
        assert!(w.has_readers());
        assert_eq!(w.wanted_slots(), 15);
        assert_eq!(api.wanted_slots(&dir, flow, &uuid).unwrap(), 15);
        r.want_host(true).unwrap();
        r.want_host(false).unwrap();
        let mut mem = Err(Status::NotReady);
        for _ in 0..200 {
            mem = r.memory();
            if mem.is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let mem = mem.unwrap();
        assert!(mem.fd.as_raw_fd() >= 0);
        assert_eq!(mem.generation, w.generation());
        let off = w.begin_grain(6).unwrap();
        assert_eq!(off, 2 * 4096);
        w.commit_grain(6).unwrap();
        assert_eq!(r.wait_grain(mem.generation, 6, 0).unwrap().0, off);
        r.check_grain(mem.generation, 6).unwrap();
        w.begin_grain(10).unwrap();
        assert_eq!(r.check_grain(mem.generation, 6), Err(Status::TooLate));
        drop(w);
        assert_eq!(r.wait_grain(mem.generation, 11, 0), Err(Status::NotReady));
        drop(r);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    unsafe fn libc_memfd() -> OwnedFd {
        extern "C" {
            fn memfd_create(name: *const c_char, flags: u32) -> c_int;
            fn ftruncate(fd: c_int, len: i64) -> c_int;
        }
        let fd = memfd_create(c"t".as_ptr(), 1);
        assert!(fd >= 0 && ftruncate(fd, 4 * 4096) == 0);
        OwnedFd::from_raw_fd(fd)
    }
}
