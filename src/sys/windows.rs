use super::Aligned;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Result};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime as WallClock, UNIX_EPOCH};

#[link(name = "kernel32")]
extern "system" {
    fn FileTimeToSystemTime(file: *const FileTime, system: *mut SystemTime) -> i32;
    fn SystemTimeToTzSpecificLocalTime(zone: *const c_void, utc: *const SystemTime, local: *mut SystemTime) -> i32;
    fn GetFileInformationByHandle(file: *mut c_void, info: *mut FileInformation) -> i32;
    fn LockFileEx(file: *mut c_void, flags: u32, reserved: u32, low: u32, high: u32, at: *mut Overlapped) -> i32;
    fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    fn ReadFile(
        file: *mut c_void,
        buf: *mut c_void,
        to_read: u32,
        read: *mut u32,
        at: *mut Overlapped,
    ) -> i32;
}

const FILE_SHARE_ALL: u32 = 0x7;
const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

/// 100 ns ticks since 1601-01-01.
#[repr(C)]
struct FileTime {
    low: u32,
    high: u32,
}

#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

/// `BY_HANDLE_FILE_INFORMATION`.
#[repr(C)]
#[derive(Default)]
struct FileInformation {
    attributes: u32,
    times: [u32; 6],
    volume: u32,
    size: [u32; 2],
    links: u32,
    index_high: u32,
    index_low: u32,
}

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: *mut c_void,
}

/// Returns the local `(year, month, day)`, or `None` outside the `FILETIME` range.
fn local_date(secs: i64) -> Option<(i32, u32, u32)> {
    let ticks = secs.checked_add(11_644_473_600)?.checked_mul(10_000_000)?;
    let ticks = u64::try_from(ticks).ok()?;
    let file = FileTime { low: ticks as u32, high: (ticks >> 32) as u32 };
    let (mut utc, mut local) = (SystemTime::default(), SystemTime::default());
    // SAFETY: all pointers are valid; a null zone selects the current one.
    let ok = unsafe {
        FileTimeToSystemTime(&file, &mut utc) != 0
            && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) != 0
    };
    ok.then(|| (local.year.into(), local.month.into(), local.day.into()))
}

/// Converts Unix seconds to days since 1970-01-01 in the local time zone.
pub fn local_day(secs: i64) -> i32 {
    local_date(secs).map_or(secs.div_euclid(86_400) as i32, |(y, m, d)| crate::text::day_number(y, m, d))
}

pub(super) fn unix_now_secs() -> Option<i64> {
    WallClock::now().duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs() as i64)
}

pub(super) fn monotonic_ns() -> Option<u64> {
    // Written once: `Instant` has no epoch of its own.
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    Some(ANCHOR.get_or_init(Instant::now).elapsed().as_nanos() as u64)
}

/// Heap copy of a whole file.
///
/// A live view would stop other processes from replacing the file.
pub struct Map(Aligned);

impl Map {
    pub fn new(f: &File) -> Result<Self> {
        let len = super::heap_len(f.metadata()?.len())?;
        // Read directly into uninitialised storage to avoid a full-file zeroing pass.
        let bytes = Aligned::from_len_and_init(len, |buf| read_exact_uninit_at(f, buf, 0))?;
        Ok(Self(bytes))
    }
}

fn read_exact_uninit_at(f: &File, mut buf: &mut [std::mem::MaybeUninit<u8>], mut off: u64) -> Result<()> {
    while !buf.is_empty() {
        let chunk = buf.len().min(u32::MAX as usize) as u32;
        let mut read = 0u32;
        let mut at = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: off as u32,
            offset_high: (off >> 32) as u32,
            event: std::ptr::null_mut(),
        };
        // SAFETY: `f` is a synchronous handle and `buf` holds at least `chunk` writable bytes.
        let ok = unsafe { ReadFile(f.as_raw_handle(), buf.as_mut_ptr().cast(), chunk, &mut read, &mut at) };
        if ok == 0 {
            let e = Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if read == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[read as usize..];
        off += read as u64;
    }
    Ok(())
}

impl std::ops::Deref for Map {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// Fills `buf` from offset `off`; moves the file cursor.
pub fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> Result<()> {
    while !buf.is_empty() {
        match f.seek_read(buf, off) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) fn write_all_at(f: &File, mut buf: &[u8], mut off: u64) -> Result<()> {
    while !buf.is_empty() {
        match f.seek_write(buf, off) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => {
                buf = &buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Blocks until this handle holds the writer lock; closing it releases the lock.
pub(crate) fn lock_exclusive(f: &File) -> Result<()> {
    // Windows locks are mandatory, so lock one byte far past any data to keep readers working.
    let mut at = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0x7fff_ffff, event: std::ptr::null_mut() };
    // SAFETY: the handle is open and synchronous, so `at` is not used after the call returns.
    let ok = unsafe { LockFileEx(f.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut at) };
    (ok != 0).then_some(()).ok_or_else(Error::last_os_error)
}

/// Returns `(volume, file index)` of the file at `path`, or `None` if there is none.
pub fn file_identity(path: &Path) -> Result<Option<(u64, u64)>> {
    // Attribute-only access never conflicts with another handle's share mode.
    match OpenOptions::new().access_mode(0).share_mode(FILE_SHARE_ALL).open(path) {
        Ok(f) => file_identity_handle(&f).map(Some),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Returns `(volume, file index)` of an open file.
pub fn file_identity_handle(f: &File) -> Result<(u64, u64)> {
    let mut info = FileInformation::default();
    // SAFETY: the handle is open and `info` matches the API layout.
    if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
        return Err(Error::last_os_error());
    }
    Ok((info.volume.into(), u64::from(info.index_high) << 32 | u64::from(info.index_low)))
}

/// Options whose handles let others read, write, rename, and delete the file.
pub fn private_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.share_mode(FILE_SHARE_ALL);
    options
}

/// Does nothing: renames are written through instead.
pub fn sync_dir(_path: &Path) -> Result<()> {
    Ok(())
}

/// Replaces `to`, retrying while another handle briefly blocks it.
pub(crate) fn rename(from: &Path, to: &Path) -> Result<()> {
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
    let (wide_from, wide_to) = (wide(from), wide(to));
    let mut wait = Duration::from_millis(1);
    loop {
        let flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;
        // SAFETY: both strings are null-terminated and outlive the call.
        if unsafe { MoveFileExW(wide_from.as_ptr(), wide_to.as_ptr(), flags) } != 0 {
            return Ok(());
        }
        // std also handles long paths and can use POSIX rename semantics over open targets.
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            // Access denied and sharing violation clear once the other handle closes.
            Err(e) if matches!(e.raw_os_error(), Some(5 | 32)) && wait < Duration::from_secs(1) => {
                std::thread::sleep(wait);
                wait *= 2;
            }
            Err(e) => return Err(e),
        }
    }
}
