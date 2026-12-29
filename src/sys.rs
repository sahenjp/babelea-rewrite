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

/// Largest file copied to the heap where it cannot be mapped.
#[cfg(any(test, windows, all(unix, not(target_pointer_width = "64"))))]
const MAX_HEAP_MAP: u64 = 1 << 30;

/// Checks that a file of `len` bytes may be copied to the heap.
#[cfg(any(test, windows, all(unix, not(target_pointer_width = "64"))))]
fn heap_len(len: u64) -> Result<usize> {
    if len > MAX_HEAP_MAP {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "file too large to load"));
    }
    map_len(len)
}

/// Returns an empty vector holding `n` words, or an error instead of aborting.
#[cfg(any(test, windows, all(unix, not(target_pointer_width = "64"))))]
fn try_words(n: usize) -> Result<Vec<u64>> {
    let mut words = Vec::new();
    words.try_reserve_exact(n).map_err(|_| std::io::Error::from(std::io::ErrorKind::OutOfMemory))?;
    Ok(words)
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
    // `create_new` never follows a planted link or keeps a stale file's permissions.
    let _ = std::fs::remove_file(&tmp);
    let write = || {
        let mut f = private_options().write(true).create_new(true).open(&tmp)?;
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
    #[cfg(windows)]
    pub(crate) fn from_len_and_init(len: usize, f: impl FnOnce(&mut [std::mem::MaybeUninit<u8>]) -> Result<()>) -> Result<Self> {
        let word_len = len.div_ceil(8);
        let mut words = try_words(word_len)?;
        // SAFETY: `words` owns `word_len * 8 >= len` writable bytes; tail bytes are zeroed below.
        unsafe {
            let base = words.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>();
            f(std::slice::from_raw_parts_mut(base, len))?;
            let tail = word_len * 8 - len;
            if tail > 0 {
                std::ptr::write_bytes(base.add(len).cast::<u8>(), 0, tail);
            }
            words.set_len(word_len);
        }
        Ok(Self { words, len })
    }

    #[cfg(any(test, all(unix, not(target_pointer_width = "64"))))]
    fn zeroed(len: usize) -> Result<Self> {
        let n = len.div_ceil(8);
        let mut words = try_words(n)?;
        words.resize(n, 0);
        Ok(Self { words, len })
    }

    #[cfg(all(unix, not(target_pointer_width = "64")))]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `words` owns at least `len` initialised bytes, borrowed mutably here.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

impl<T: AsRef<[u8]>> From<T> for Aligned {
    fn from(b: T) -> Self {
        let b = b.as_ref();
        let word_len = b.len().div_ceil(8);
        let mut words: Vec<u64> = Vec::with_capacity(word_len);
        // SAFETY: `words` has `word_len * 8 >= b.len()` bytes; every byte is written before `set_len`.
        unsafe {
            let dst = words.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(b.as_ptr(), dst, b.len());
            let tail = word_len * 8 - b.len();
            if tail > 0 {
                std::ptr::write_bytes(dst.add(b.len()), 0, tail);
            }
            words.set_len(word_len);
        }
        Self { words, len: b.len() }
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
    crc32c_update(0, b)
}

/// Extends a running CRC-32C checksum with `b`, avoiding buffer copies across non-contiguous slices.
pub fn crc32c_update(crc: u32, b: &[u8]) -> u32 {
    let init = !crc;
    #[cfg(target_arch = "x86_64")]
    {
        if b.len() >= 3 * CRC_SHORT
            && std::arch::is_x86_feature_detected!("sse4.2")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
        {
            // SAFETY: SSE4.2 and PCLMULQDQ were just detected.
            return unsafe { crc32c_sse42_pclmul(init as u64, b) };
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 was just detected.
            return unsafe { crc32c_sse42_step(init as u64, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if b.len() >= 3 * CRC_SHORT
            && std::arch::is_aarch64_feature_detected!("crc")
            && std::arch::is_aarch64_feature_detected!("pmull")
        {
            // SAFETY: ARM CRC and PMULL were just detected.
            return unsafe { crc32c_arm_pmull(init, b) };
        }
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: the CRC extension was just detected.
            return unsafe { crc32c_arm_step(init, b) };
        }
    }
    crc32c_scalar_step(init, b)
}

const CRC_POLY: u32 = 0x82f6_3b78;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const CRC_LONG: usize = 1024;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const CRC_SHORT: usize = 128;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const fn crc_mul_mod(mut a: u32, mut b: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0;
    while i < 32 {
        if b & 0x8000_0000 != 0 {
            out ^= a;
        }
        a = (a >> 1) ^ (CRC_POLY & (a & 1).wrapping_neg());
        b <<= 1;
        i += 1;
    }
    out
}

/// Reflected GF(2) constant `x^(8*bytes - 33) mod P` for CLMUL + `crc32q` folding.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const fn crc_shift_key(bytes: usize) -> u64 {
    let mut exp = 8 * bytes - 33;
    let mut base = 0x4000_0000u32;
    let mut acc = 0x8000_0000u32;
    while exp > 0 {
        if exp & 1 != 0 {
            acc = crc_mul_mod(acc, base);
        }
        base = crc_mul_mod(base, base);
        exp >>= 1;
    }
    acc as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42_step(mut c: u64, b: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let (words, rest) = b.as_chunks::<8>();
    for &w in words {
        c = _mm_crc32_u64(c, u64::from_le_bytes(w));
    }
    !rest.iter().fold(c as u32, |c, &x| _mm_crc32_u8(c, x))
}

/// Three-way interleaved hardware CRC-32C to saturate 3-cycle `crc32` latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_sse42_pclmul(mut c: u64, mut b: &[u8]) -> u32 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "sse4.2,pclmulqdq")]
    unsafe fn fold3(c0: u64, c1: u64, c2: u64, k_2b: u64, k_b: u64) -> u64 {
        let p0 = _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(c0 as i64), _mm_cvtsi64_si128(k_2b as i64), 0)) as u64;
        let p1 = _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(c1 as i64), _mm_cvtsi64_si128(k_b as i64), 0)) as u64;
        _mm_crc32_u64(0, p0 ^ p1) ^ c2
    }

    const K_LONG_2: u64 = crc_shift_key(2 * CRC_LONG);
    const K_LONG_1: u64 = crc_shift_key(CRC_LONG);
    const K_SHORT_2: u64 = crc_shift_key(2 * CRC_SHORT);
    const K_SHORT_1: u64 = crc_shift_key(CRC_SHORT);

    while b.len() >= 3 * CRC_LONG {
        let (mut c0, mut c1, mut c2) = (c, 0u64, 0u64);
        let p = b.as_ptr();
        let mut off = 0usize;
        while off < CRC_LONG {
            // SAFETY: `b.len() >= 3 * CRC_LONG` and `off + 8 <= CRC_LONG`.
            unsafe {
                c0 = _mm_crc32_u64(c0, p.add(off).cast::<u64>().read_unaligned().to_le());
                c1 = _mm_crc32_u64(c1, p.add(CRC_LONG + off).cast::<u64>().read_unaligned().to_le());
                c2 = _mm_crc32_u64(c2, p.add(2 * CRC_LONG + off).cast::<u64>().read_unaligned().to_le());
            }
            off += 8;
        }
        // SAFETY: SSE4.2 and PCLMULQDQ are active.
        c = unsafe { fold3(c0, c1, c2, K_LONG_2, K_LONG_1) };
        b = &b[3 * CRC_LONG..];
    }
    while b.len() >= 3 * CRC_SHORT {
        let (mut c0, mut c1, mut c2) = (c, 0u64, 0u64);
        let p = b.as_ptr();
        let mut off = 0usize;
        while off < CRC_SHORT {
            // SAFETY: `b.len() >= 3 * CRC_SHORT` and `off + 8 <= CRC_SHORT`.
            unsafe {
                c0 = _mm_crc32_u64(c0, p.add(off).cast::<u64>().read_unaligned().to_le());
                c1 = _mm_crc32_u64(c1, p.add(CRC_SHORT + off).cast::<u64>().read_unaligned().to_le());
                c2 = _mm_crc32_u64(c2, p.add(2 * CRC_SHORT + off).cast::<u64>().read_unaligned().to_le());
            }
            off += 8;
        }
        // SAFETY: SSE4.2 and PCLMULQDQ are active.
        c = unsafe { fold3(c0, c1, c2, K_SHORT_2, K_SHORT_1) };
        b = &b[3 * CRC_SHORT..];
    }
    // SAFETY: SSE4.2 is active.
    unsafe { crc32c_sse42_step(c, b) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_arm_step(mut c: u32, b: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    let (words, rest) = b.as_chunks::<8>();
    for &w in words {
        c = __crc32cd(c, u64::from_le_bytes(w));
    }
    !rest.iter().fold(c, |c, &x| __crc32cb(c, x))
}

/// Three-way interleaved ARMv8 CRC-32C folded with PMULL.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc,aes")]
unsafe fn crc32c_arm_pmull(mut c: u32, mut b: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cd, vmull_p64};

    #[inline]
    #[target_feature(enable = "crc,aes")]
    unsafe fn fold3(c0: u32, c1: u32, c2: u32, k_2b: u64, k_b: u64) -> u32 {
        let p0 = vmull_p64(c0 as u64, k_2b) as u64;
        let p1 = vmull_p64(c1 as u64, k_b) as u64;
        __crc32cd(0, p0 ^ p1) ^ c2
    }

    const K_LONG_2: u64 = crc_shift_key(2 * CRC_LONG);
    const K_LONG_1: u64 = crc_shift_key(CRC_LONG);
    const K_SHORT_2: u64 = crc_shift_key(2 * CRC_SHORT);
    const K_SHORT_1: u64 = crc_shift_key(CRC_SHORT);

    while b.len() >= 3 * CRC_LONG {
        let (mut c0, mut c1, mut c2) = (c, 0u32, 0u32);
        let p = b.as_ptr();
        let mut off = 0usize;
        while off < CRC_LONG {
            // SAFETY: `b.len() >= 3 * CRC_LONG` and `off + 8 <= CRC_LONG`.
            unsafe {
                c0 = __crc32cd(c0, p.add(off).cast::<u64>().read_unaligned().to_le());
                c1 = __crc32cd(c1, p.add(CRC_LONG + off).cast::<u64>().read_unaligned().to_le());
                c2 = __crc32cd(c2, p.add(2 * CRC_LONG + off).cast::<u64>().read_unaligned().to_le());
            }
            off += 8;
        }
        // SAFETY: ARM CRC and PMULL are active.
        c = unsafe { fold3(c0, c1, c2, K_LONG_2, K_LONG_1) };
        b = &b[3 * CRC_LONG..];
    }
    while b.len() >= 3 * CRC_SHORT {
        let (mut c0, mut c1, mut c2) = (c, 0u32, 0u32);
        let p = b.as_ptr();
        let mut off = 0usize;
        while off < CRC_SHORT {
            // SAFETY: `b.len() >= 3 * CRC_SHORT` and `off + 8 <= CRC_SHORT`.
            unsafe {
                c0 = __crc32cd(c0, p.add(off).cast::<u64>().read_unaligned().to_le());
                c1 = __crc32cd(c1, p.add(CRC_SHORT + off).cast::<u64>().read_unaligned().to_le());
                c2 = __crc32cd(c2, p.add(2 * CRC_SHORT + off).cast::<u64>().read_unaligned().to_le());
            }
            off += 8;
        }
        // SAFETY: ARM CRC and PMULL are active.
        c = unsafe { fold3(c0, c1, c2, K_SHORT_2, K_SHORT_1) };
        b = &b[3 * CRC_SHORT..];
    }
    // SAFETY: ARM CRC is active.
    unsafe { crc32c_arm_step(c, b) }
}

/// Slice-by-4 table for the reflected Castagnoli polynomial.
const CRC_TABLE: [[u32; 256]; 4] = {
    let mut table = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = (c >> 1) ^ (CRC_POLY & (c & 1).wrapping_neg());
            bit += 1;
        }
        table[0][i] = c;
        i += 1;
    }
    let mut t = 1;
    while t < 4 {
        let mut i = 0;
        while i < 256 {
            let prev = table[t - 1][i];
            table[t][i] = table[0][(prev & 0xff) as usize] ^ (prev >> 8);
            i += 1;
        }
        t += 1;
    }
    table
};

fn crc32c_scalar_step(mut c: u32, b: &[u8]) -> u32 {
    let (chunks, rest) = b.as_chunks::<4>();
    for &w in chunks {
        let x = c ^ u32::from_le_bytes(w);
        c = CRC_TABLE[3][(x & 0xff) as usize]
            ^ CRC_TABLE[2][((x >> 8) & 0xff) as usize]
            ^ CRC_TABLE[1][((x >> 16) & 0xff) as usize]
            ^ CRC_TABLE[0][(x >> 24) as usize];
    }
    for &x in rest {
        c = CRC_TABLE[0][((c ^ x as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
fn crc32c_scalar(b: &[u8]) -> u32 {
    crc32c_scalar_step(!0u32, b)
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
    fn heap_copies_are_capped() {
        assert_eq!(heap_len(8).unwrap(), 8);
        assert!(heap_len(MAX_HEAP_MAP + 1).is_err() && heap_len(u64::MAX).is_err());
        assert!(Aligned::zeroed(usize::MAX).is_err());
        assert_eq!(&Aligned::zeroed(3).unwrap()[..], [0; 3]);
    }

    #[cfg(unix)]
    #[test]
    fn replace_file_never_follows_a_planted_link() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("bab-sys-link-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let (path, victim) = (dir.join("f"), dir.join("victim"));
        std::fs::write(&victim, b"keep").unwrap();
        std::os::unix::fs::symlink(&victim, dir.join("f.tmp")).unwrap();
        replace_file(&path, b"new").unwrap();
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        // A stale temporary file must not lend the target its mode.
        std::fs::write(dir.join("f.tmp"), b"stale").unwrap();
        std::fs::set_permissions(dir.join("f.tmp"), std::fs::Permissions::from_mode(0o666)).unwrap();
        replace_file(&path, b"newer").unwrap();
        assert_eq!(std::fs::symlink_metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::remove_dir_all(&dir).unwrap();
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
