//! The few OS calls std does not expose or unify, plus CRC-32C.

#[cfg(unix)]
#[path = "sys/unix.rs"]
mod os;
#[cfg(windows)]
#[path = "sys/windows.rs"]
mod os;
#[cfg(not(any(unix, windows)))]
#[path = "sys/fallback.rs"]
mod os;

pub use os::{file_identity, file_identity_handle, local_day, private_options, read_exact_at, sync_dir, Map};
pub(crate) use os::{lock_exclusive, rename, write_all_at};

use std::io::{Result, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Returns the wall clock in Unix seconds, or `None` without a clock or before 1970.
pub fn unix_now_secs() -> Option<i64> {
    os::unix_now_secs()
}

/// Returns nanoseconds since the first call, or `None` without a clock.
pub fn monotonic_ns() -> Option<u64> {
    os::monotonic_ns()
}

/// Checks that a file of `len` bytes can be viewed as one slice.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
fn map_len(len: u64) -> Result<usize> {
    usize::try_from(len)
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "file too large to map"))
}

/// Returns the modification time in Unix seconds, rounded down; 0 if unknown.
pub fn file_mtime_secs(meta: &std::fs::Metadata) -> i64 {
    let Ok(time) = meta.modified() else { return 0 };
    match time.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(before) => {
            let d = before.duration();
            -(d.as_secs() as i64) - i64::from(d.subsec_nanos() > 0)
        }
    }
}

/// Renders a path with `/` separators, so stored names match across platforms.
pub fn slash_path(path: &Path) -> String {
    let s = path.to_string_lossy();
    // A backslash is an ordinary file name character elsewhere.
    if cfg!(windows) {
        s.replace('\\', "/")
    } else {
        s.into_owned()
    }
}

/// Writes `bytes` beside `path`, syncs, and renames over it.
///
/// Callers hold the lock, so one fixed temporary name is enough and never piles up.
pub fn replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let write = || {
        let mut f = private_options().write(true).create(true).truncate(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        // Windows cannot rename a file that is still open without delete sharing.
        drop(f);
        rename(&tmp, path)?;
        sync_dir(path)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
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

impl Aligned {
    fn zeroed(len: usize) -> Self {
        Self { words: vec![0; len.div_ceil(8)], len }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `words` owns at least `len` initialised bytes, borrowed mutably here.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

impl<T: AsRef<[u8]>> From<T> for Aligned {
    fn from(b: T) -> Self {
        let b = b.as_ref();
        let mut a = Self::zeroed(b.len());
        a.as_mut_slice().copy_from_slice(b);
        a
    }
}

impl std::ops::Deref for Aligned {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `words` owns at least `len` initialised bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) => m,
            Bytes::Owned(a) => a,
        }
    }
}

/// Computes CRC-32C, in hardware where the CPU supports it.
pub fn crc32c(b: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 was just detected.
        return unsafe { crc32c_sse42(b) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: the CRC extension was just detected.
        return unsafe { crc32c_arm(b) };
    }
    crc32c_scalar(b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(b: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let (words, rest) = b.as_chunks::<8>();
    let c = words.iter().fold(!0u64, |c, w| _mm_crc32_u64(c, u64::from_le_bytes(*w)));
    !rest.iter().fold(c as u32, |c, &x| _mm_crc32_u8(c, x))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_arm(b: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    let (words, rest) = b.as_chunks::<8>();
    let c = words.iter().fold(!0u32, |c, w| __crc32cd(c, u64::from_le_bytes(*w)));
    !rest.iter().fold(c, |c, &x| __crc32cb(c, x))
}

/// Byte-at-a-time table for the reflected Castagnoli polynomial.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = (c >> 1) ^ (0x82f6_3b78 & (c & 1).wrapping_neg());
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32c_scalar(b: &[u8]) -> u32 {
    !b.iter().fold(!0, |c, &x| CRC_TABLE[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::ErrorKind;
    use std::time::Duration;

    struct Tmp(PathBuf);
    impl Tmp {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!("bab-sys-{}-{tag}", std::process::id()));
            std::fs::create_dir(&d).unwrap();
            Self(d)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn local_day_stays_within_a_day_of_utc() {
        for secs in [0, 951_782_400, 1_798_113_600, 4_102_444_800] {
            let utc = (secs / 86_400) as i32;
            assert!((local_day(secs) - utc).abs() <= 1, "{secs}");
        }
        assert_eq!(local_day(1_798_113_600 + 86_400), local_day(1_798_113_600) + 1);
    }

    #[test]
    fn clocks_are_present_and_ordered() {
        assert!(unix_now_secs().is_some_and(|s| s > 1_700_000_000));
        let (a, b) = (monotonic_ns().unwrap(), monotonic_ns().unwrap());
        assert!(a <= b);
    }

    #[test]
    fn oversized_mappings_are_invalid_data() {
        assert_eq!(map_len(0).unwrap(), 0);
        assert_eq!(map_len(isize::MAX as u64).unwrap(), isize::MAX as usize);
        for len in [isize::MAX as u64 + 1, u64::MAX] {
            assert_eq!(map_len(len).unwrap_err().kind(), ErrorKind::InvalidData);
        }
    }

    #[cfg(not(target_pointer_width = "64"))]
    #[test]
    fn narrow_targets_use_utc_days() {
        assert_eq!(local_day(1_798_113_600), 20_811);
        assert_eq!(local_day(-1), -1);
    }

    #[test]
    fn replace_file_changes_identity_under_a_live_map() {
        let t = Tmp::new("replace");
        let path = t.0.join("f");
        assert_eq!(file_identity(&path).unwrap(), None);
        replace_file(&path, b"old bytes").unwrap();
        let reader = File::open(&path).unwrap();
        let old = file_identity_handle(&reader).unwrap();
        let map = Map::new(&reader).unwrap();
        drop(reader);
        assert_eq!(file_identity(&path).unwrap(), Some(old));
        replace_file(&path, b"new").unwrap();
        assert_ne!(file_identity(&path).unwrap(), Some(old));
        assert_eq!((&map[..], std::fs::read(&path).unwrap()), (&b"old bytes"[..], b"new".to_vec()));
        assert!(!t.0.join("f.tmp").exists());
    }

    #[test]
    fn replace_file_outlasts_a_briefly_open_reader() {
        let t = Tmp::new("busy");
        let path = t.0.join("f");
        replace_file(&path, b"old").unwrap();
        let reader = File::open(&path).unwrap();
        let close = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(reader);
        });
        replace_file(&path, b"new").unwrap();
        close.join().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn positioned_io_under_a_lock_leaves_other_readers_working() {
        let t = Tmp::new("io");
        let path = t.0.join("f");
        let f = private_options().read(true).write(true).create_new(true).open(&path).unwrap();
        lock_exclusive(&f).unwrap();
        write_all_at(&f, b"world", 6).unwrap();
        write_all_at(&f, b"hello ", 0).unwrap();
        let other = File::open(&path).unwrap();
        let mut buf = [0; 5];
        read_exact_at(&other, &mut buf, 6).unwrap();
        assert_eq!(&buf, b"world");
        assert_eq!(read_exact_at(&other, &mut buf, 7).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        assert!(Map::new(&private_options().write(true).read(true).create(true).truncate(true).open(t.0.join("e")).unwrap())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn mtime_rounds_down_on_both_sides_of_the_epoch() {
        let t = Tmp::new("mtime");
        let f = File::create(t.0.join("f")).unwrap();
        let half = Duration::from_millis(1500);
        for (time, secs) in [(UNIX_EPOCH + half, 1), (UNIX_EPOCH - half, -2)] {
            f.set_modified(time).unwrap();
            assert_eq!(file_mtime_secs(&f.metadata().unwrap()), secs);
        }
    }

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c_scalar(b"123456789"), 0xe306_9283);
    }

    #[test]
    fn scalar_crc_matches_the_dispatched_one() {
        let data: Vec<u8> = (0..100_003u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for from in 0..9 {
            for len in (0..=72).chain([4096, data.len() - 9]) {
                let b = &data[from..from + len];
                assert_eq!(crc32c_scalar(b), crc32c(b), "offset {from} length {len}");
            }
        }
    }
}
