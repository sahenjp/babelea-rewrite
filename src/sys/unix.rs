#[cfg(target_pointer_width = "64")]
use std::ffi::{c_char, c_int, c_long, c_void};
use std::fs::{File, OpenOptions};
#[cfg(target_pointer_width = "64")]
use std::io::Error;
use std::io::{ErrorKind, Result};
#[cfg(target_pointer_width = "64")]
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(target_pointer_width = "64")]
extern "C" {
    // `off_t` is `long` on 64-bit Linux and Darwin.
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    // `time_t` is `long` only on 64-bit targets.
    fn localtime_r(time: *const c_long, out: *mut Tm) -> *mut Tm;
}

#[cfg(target_pointer_width = "64")]
const PROT_READ: c_int = 1;
#[cfg(target_pointer_width = "64")]
const MAP_PRIVATE: c_int = 2;

/// `struct tm` as laid out by glibc, musl, and Darwin.
#[cfg(target_pointer_width = "64")]
#[repr(C)]
struct Tm {
    fields: [c_int; 9],
    gmtoff: c_long,
    zone: *const c_char,
}

/// Converts Unix seconds to days since 1970-01-01 in the local time zone.
#[cfg(target_pointer_width = "64")]
pub fn local_day(secs: i64) -> i32 {
    let mut tm = Tm { fields: [0; 9], gmtoff: 0, zone: std::ptr::null() };
    // SAFETY: both pointers are valid; on failure `gmtoff` stays 0, which means UTC.
    unsafe { localtime_r(&(secs as c_long), &mut tm) };
    secs.saturating_add(tm.gmtoff).div_euclid(86_400) as i32
}

/// Converts Unix seconds to UTC days since 1970-01-01.
///
/// The width of `time_t` varies across narrow libcs, so local time is not queried.
#[cfg(not(target_pointer_width = "64"))]
pub fn local_day(secs: i64) -> i32 {
    secs.div_euclid(86_400) as i32
}

pub(super) fn unix_now_secs() -> Option<i64> {
    SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs() as i64)
}

pub(super) fn monotonic_ns() -> Option<u64> {
    // Written once: `Instant` has no epoch of its own.
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    Some(ANCHOR.get_or_init(Instant::now).elapsed().as_nanos() as u64)
}

/// The width of `off_t` varies across 32-bit libcs, so the file is read instead of mapped.
#[cfg(not(target_pointer_width = "64"))]
pub struct Map(super::Aligned);

#[cfg(not(target_pointer_width = "64"))]
impl Map {
    pub fn new(f: &File) -> Result<Self> {
        let mut data = super::Aligned::zeroed(super::heap_len(f.metadata()?.len())?)?;
        f.read_exact_at(data.as_mut_slice(), 0)?;
        Ok(Self(data))
    }
}

#[cfg(not(target_pointer_width = "64"))]
impl std::ops::Deref for Map {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// Read-only private mapping of a whole file.
#[cfg(target_pointer_width = "64")]
pub struct Map {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: the mapping is never written through and lives until drop.
#[cfg(target_pointer_width = "64")]
unsafe impl Send for Map {}
#[cfg(target_pointer_width = "64")]
unsafe impl Sync for Map {}

#[cfg(target_pointer_width = "64")]
impl Map {
    /// Index files are replaced by rename, never rewritten, so the mapping stays valid.
    pub fn new(f: &File) -> Result<Self> {
        let len = super::map_len(f.metadata()?.len())?;
        if len == 0 {
            return Ok(Self { ptr: std::ptr::null_mut(), len });
        }
        // SAFETY: a fresh read-only private mapping of an open descriptor.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }
}

#[cfg(target_pointer_width = "64")]
impl std::ops::Deref for Map {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: the mapping covers `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len) }
    }
}

#[cfg(target_pointer_width = "64")]
impl Drop for Map {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: exactly the region returned by `mmap`.
            unsafe { munmap(self.ptr, self.len) };
        }
    }
}

/// Fills `buf` from offset `off`.
pub fn read_exact_at(f: &File, buf: &mut [u8], off: u64) -> Result<()> {
    f.read_exact_at(buf, off)
}

pub(crate) fn write_all_at(f: &File, buf: &[u8], off: u64) -> Result<()> {
    f.write_all_at(buf, off)
}

/// Blocks until this handle holds the writer lock; closing it releases the lock.
pub(crate) fn lock_exclusive(f: &File) -> Result<()> {
    f.lock()
}

/// Returns `(device, inode)` of the file at `path`, or `None` if there is none.
pub fn file_identity(path: &Path) -> Result<Option<(u64, u64)>> {
    match std::fs::metadata(path) {
        Ok(m) => Ok(Some((m.dev(), m.ino()))),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Returns `(device, inode)` of an open file.
pub fn file_identity_handle(f: &File) -> Result<(u64, u64)> {
    f.metadata().map(|m| (m.dev(), m.ino()))
}

/// Options that create files readable by their owner only.
pub fn private_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.mode(0o600);
    options
}

/// Makes the creation or renaming of `path` durable.
pub fn sync_dir(path: &Path) -> Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    File::open(dir)?.sync_all()
}

pub(crate) fn rename(from: &Path, to: &Path) -> Result<()> {
    std::fs::rename(from, to)
}
