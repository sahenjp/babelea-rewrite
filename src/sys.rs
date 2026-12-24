//! The few Linux calls std does not expose, plus CRC-32C.

use std::fs::File;
use std::io::{Error, Result};
use std::os::fd::AsRawFd;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn localtime_r(time: *const i64, out: *mut Tm) -> *mut Tm;
}

/// `struct tm` on 64-bit Linux.
#[repr(C)]
struct Tm {
    fields: [i32; 9],
    gmtoff: i64,
    zone: *const u8,
}

/// Converts Unix seconds to days since 1970-01-01 in the local time zone.
pub fn local_day(secs: i64) -> i32 {
    let mut tm = Tm { fields: [0; 9], gmtoff: 0, zone: std::ptr::null() };
    // SAFETY: both pointers are valid; on failure `gmtoff` stays 0, which means UTC.
    unsafe { localtime_r(&secs, &mut tm) };
    (secs + tm.gmtoff).div_euclid(86_400) as i32
}

/// Read-only private mapping of a whole file.
pub struct Map {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is never written through and lives until drop.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    /// Index files are replaced by rename, never rewritten, so the mapping stays valid.
    pub fn new(f: &File) -> Result<Self> {
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self { ptr: std::ptr::null_mut(), len });
        }
        // SAFETY: a fresh PROT_READ, MAP_PRIVATE mapping of an open descriptor.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: exactly the region returned by `mmap`.
            unsafe { munmap(self.ptr, self.len) };
        }
    }
}

/// Index bytes, 8-byte aligned in both forms.
pub enum Bytes {
    Mapped(Map),
    Owned(Aligned),
}

/// Heap bytes with 8-byte alignment.
pub struct Aligned {
    words: Vec<u64>,
    len: usize,
}

impl<T: AsRef<[u8]>> From<T> for Aligned {
    fn from(b: T) -> Self {
        let b = b.as_ref();
        let mut words = vec![0u64; b.len().div_ceil(8)];
        // SAFETY: `words` holds at least `b.len()` bytes and does not overlap `b`.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), words.as_mut_ptr() as *mut u8, b.len()) };
        Self { words, len: b.len() }
    }
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) if m.len == 0 => &[],
            // SAFETY: the mapping covers `len` readable bytes for the lifetime of `m`.
            Bytes::Mapped(m) => unsafe { std::slice::from_raw_parts(m.ptr, m.len) },
            // SAFETY: `words` owns at least `len` initialised bytes.
            Bytes::Owned(a) => unsafe { std::slice::from_raw_parts(a.words.as_ptr() as *const u8, a.len) },
        }
    }
}

/// Computes CRC-32C with the SSE4.2 instruction.
pub fn crc32c(b: &[u8]) -> u32 {
    #[target_feature(enable = "sse4.2")]
    unsafe fn go(b: &[u8]) -> u32 {
        use core::arch::x86_64::*;
        let mut c = !0u64;
        let (words, rest) = b.as_chunks::<8>();
        for w in words {
            c = _mm_crc32_u64(c, u64::from_le_bytes(*w));
        }
        rest.iter().fold(c as u32, |c, &x| _mm_crc32_u8(c, x))
    }
    // SAFETY: every CPU with AVX2, which `require_cpu` enforces, has SSE4.2.
    !unsafe { go(b) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(super::crc32c(b"123456789"), 0xe306_9283);
    }
}
