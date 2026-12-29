//! Lexer, stemmer and token counter.

/// One stemmed term: a 64-bit hash and its byte range in the source text.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Term {
    pub hash: u64,
    pub pos: u32,
    pub end: u32,
}

/// 64 KiB of cached stems: stays hot in L2 while leaving room for `VOCAB` and `dict`.
const MEMO_BITS: u32 = 12;
const WORD_MAX: usize = 32;
/// Longest vocabulary entry considered, in bytes.
const TOKEN_MAX: usize = 24;

/// Lowercase word, zero-filled past its length.
type Word = [u8; WORD_MAX];

/// A window starting at `WORD_MAX - len` keeps the first `len` bytes.
const KEEP: [u8; 2 * WORD_MAX] = {
    let mut keep = [0; 2 * WORD_MAX];
    let mut i = 0;
    while i < WORD_MAX {
        keep[i] = 0xff;
        i += 1;
    }
    keep
};

const STOP: &str = "a an the is are was were be been being have has had do does did will would could should can may \
    might to of in for on at by with from as into about that this these those it its and or but if so \
    not no yes what when where who whom which why how i you he she we they me him her us them my your \
    his our their there here just very really also too some any all both each get got like know think \
    going went go one two much many more most other out up down over after before then than now well oh \
    hey hi yeah wow thanks thank sure okay ok";

/// Pairs of inflected form and stem.
const IRREGULAR: &str = "broke break broken break bought buy ate eat eaten eat saw see seen see took tak taken tak \
    gave giv given giv made mak ran run swam swim swum swim wrote writ written writ drove driv driven driv \
    flew fly flown fly found find won win met meet spent spend built build grew grow grown grow held hold \
    kept keep left leav lost los paid pay sent send sold sell taught teach wore wear worn wear sang sing \
    sung sing chose choos chosen choos spoke speak spoken speak fell fall fallen fall felt feel children \
    child mice mous teeth tooth feet foot";

/// Instruction set chosen once per lexer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Isa {
    /// Picks the widest instruction set this CPU supports.
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon;
        }
        Self::Scalar
    }
}

/// Classifies 32 bytes at once.
///
/// # Safety
/// All methods require the implementor's CPU features.
trait Classify {
    /// The block with ASCII letters lowercased.
    type Low: Copy;

    /// Returns `(low, alnum, upper, non_ascii)` masks for 32 bytes.
    unsafe fn classify(b: &[u8; 32]) -> (Self::Low, u32, u32, u32);

    /// Stores the 32 lowercased bytes into `dst`.
    unsafe fn store_low(low: Self::Low, dst: &mut [u8; 32]);

    /// Returns the first `len <= 32` bytes, zero-filled.
    unsafe fn keep(low: Self::Low, len: usize) -> Word;
}

struct Scalar;

impl Classify for Scalar {
    type Low = [u8; 32];

    unsafe fn classify(b: &[u8; 32]) -> (Self::Low, u32, u32, u32) {
        let (mut low, mut alnum, mut upper, mut non_ascii) = (*b, 0, 0, 0);
        for (i, c) in low.iter_mut().enumerate() {
            non_ascii |= ((*c >= 0x80) as u32) << i;
            upper |= (c.is_ascii_uppercase() as u32) << i;
            c.make_ascii_lowercase();
            alnum |= (c.is_ascii_alphanumeric() as u32) << i;
        }
        (low, alnum, upper, non_ascii)
    }

    unsafe fn store_low(low: Self::Low, dst: &mut [u8; 32]) {
        *dst = low;
    }

    unsafe fn keep(low: Self::Low, len: usize) -> Word {
        std::array::from_fn(|k| low[k] & KEEP[WORD_MAX - len + k])
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Classify for Avx2 {
    type Low = std::arch::x86_64::__m256i;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn classify(b: &[u8; 32]) -> (Self::Low, u32, u32, u32) {
        use std::arch::x86_64::*;

        // Signed compares also reject every byte above 0x7f.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn in_range(v: __m256i, lo: u8, hi: u8) -> __m256i {
            let above = _mm256_cmpgt_epi8(v, _mm256_set1_epi8(lo as i8 - 1));
            _mm256_and_si256(above, _mm256_cmpgt_epi8(_mm256_set1_epi8(hi as i8 + 1), v))
        }

        // SAFETY: the pointer covers exactly 32 bytes and the load is unaligned.
        unsafe {
            let v = _mm256_loadu_si256(b.as_ptr().cast());
            let up = in_range(v, b'A', b'Z');
            let low = _mm256_or_si256(v, _mm256_and_si256(up, _mm256_set1_epi8(0x20)));
            let alnum = _mm256_or_si256(in_range(low, b'a', b'z'), in_range(v, b'0', b'9'));
            (
                low,
                _mm256_movemask_epi8(alnum) as u32,
                _mm256_movemask_epi8(up) as u32,
                _mm256_movemask_epi8(v) as u32,
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_low(low: Self::Low, dst: &mut [u8; 32]) {
        // SAFETY: `dst` holds exactly 32 writable bytes.
        unsafe { std::arch::x86_64::_mm256_storeu_si256(dst.as_mut_ptr().cast(), low) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn keep(low: Self::Low, len: usize) -> Word {
        use std::arch::x86_64::*;
        let mut w = [0; WORD_MAX];
        let mask = &KEEP[WORD_MAX - len..][..32];
        // SAFETY: `mask` and `w` both hold 32 bytes.
        unsafe {
            let m = _mm256_loadu_si256(mask.as_ptr().cast());
            _mm256_storeu_si256(w.as_mut_ptr().cast(), _mm256_and_si256(low, m));
        }
        w
    }
}

#[cfg(target_arch = "aarch64")]
struct Neon;

#[cfg(target_arch = "aarch64")]
impl Classify for Neon {
    type Low = [std::arch::aarch64::uint8x16_t; 2];

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn classify(b: &[u8; 32]) -> (Self::Low, u32, u32, u32) {
        use std::arch::aarch64::*;

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn in_range(v: uint8x16_t, lo: u8, hi: u8) -> uint8x16_t {
            vcleq_u8(vsubq_u8(v, vdupq_n_u8(lo)), vdupq_n_u8(hi - lo))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn movemask(m: uint8x16_t) -> u32 {
            const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            // SAFETY: `BITS` holds 16 bytes.
            let t = vandq_u8(m, unsafe { vld1q_u8(BITS.as_ptr()) });
            vaddv_u8(vget_low_u8(t)) as u32 | (vaddv_u8(vget_high_u8(t)) as u32) << 8
        }

        let mut low = [vdupq_n_u8(0); 2];
        let (mut alnum, mut upper, mut non_ascii) = (0, 0, 0);
        for (half, out) in low.iter_mut().enumerate() {
            // SAFETY: `16 * half + 16 <= 32`, the length of `b`.
            unsafe {
                let v = vld1q_u8(b.as_ptr().add(16 * half));
                let hi = vcgeq_u8(v, vdupq_n_u8(0x80));
                let up = in_range(v, b'A', b'Z');
                *out = vorrq_u8(v, vandq_u8(up, vdupq_n_u8(0x20)));
                let al = vorrq_u8(in_range(*out, b'a', b'z'), in_range(v, b'0', b'9'));
                alnum |= movemask(al) << (16 * half);
                upper |= movemask(up) << (16 * half);
                non_ascii |= movemask(hi) << (16 * half);
            }
        }
        (low, alnum, upper, non_ascii)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_low(low: Self::Low, dst: &mut [u8; 32]) {
        use std::arch::aarch64::vst1q_u8;
        // SAFETY: `dst` holds two 16-byte halves.
        unsafe {
            vst1q_u8(dst.as_mut_ptr(), low[0]);
            vst1q_u8(dst.as_mut_ptr().add(16), low[1]);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn keep(low: Self::Low, len: usize) -> Word {
        use std::arch::aarch64::*;
        let mask = &KEEP[WORD_MAX - len..][..32];
        let mut w = [0; WORD_MAX];
        for (half, v) in low.into_iter().enumerate() {
            // SAFETY: `mask` and `w` both hold two 16-byte halves.
            unsafe {
                let m = vld1q_u8(mask.as_ptr().add(16 * half));
                vst1q_u8(w.as_mut_ptr().add(16 * half), vandq_u8(v, m));
            }
        }
        w
    }
}

#[inline]
fn mix(a: u64, b: u64) -> u64 {
    let r = a as u128 * b as u128;
    r as u64 ^ (r >> 64) as u64
}

#[inline]
fn hash_word(w: &Word, len: usize) -> u64 {
    let lanes = w.as_chunks::<8>().0;
    let a: [u64; 4] = std::array::from_fn(|i| u64::from_le_bytes(lanes[i]));
    let mut h = mix(a[0] ^ 0x9e37_79b9_7f4a_7c15, a[1] ^ 0xe703_7ed1_a0b4_28db ^ len as u64);
    if len > 16 {
        h = mix(h ^ a[2], a[3] ^ 0x8ebc_6af0_9c88_c6e3);
    }
    h | 1 // 0 marks "no term" everywhere.
}

#[inline]
fn hash_cp(a: u32, b: u32) -> u64 {
    mix(((a as u64) << 32 | b as u64) ^ 0xa076_1d64_78bd_642f, 0x5899_65cc_7537_4cc3) | 1
}

/// Packs a word of at most 8 bytes from `s[a..b]` into a little-endian `u64`.
const fn key_bytes(s: &[u8], mut a: usize, b: usize) -> u64 {
    let mut out = 0u64;
    let mut shift = 0u32;
    while a < b {
        out |= (s[a] as u64) << shift;
        shift += 8;
        a += 1;
    }
    out
}

const STOP_CAP: usize = 512;
const STOP_MASK: usize = STOP_CAP - 1;
const IRR_CAP: usize = 256;
const IRR_MASK: usize = IRR_CAP - 1;

/// Compile-time open-addressed set of packed stop words.
const STOP_TABLE: [u64; STOP_CAP] = {
    let bytes = STOP.as_bytes();
    let mut t = [0u64; STOP_CAP];
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != b' ' {
            i += 1;
        }
        if i > start {
            let k = key_bytes(bytes, start, i);
            let mut slot = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize;
            while t[slot] != 0 {
                slot = (slot + 1) & STOP_MASK;
            }
            t[slot] = k;
        }
    }
    t
};

/// Compile-time open-addressed map of `(inflected, stem, stem_len)`.
const IRR_TABLE: [(u64, u64, u8); IRR_CAP] = {
    let bytes = IRREGULAR.as_bytes();
    let mut t = [(0u64, 0u64, 0u8); IRR_CAP];
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        let s1 = i;
        while i < bytes.len() && bytes[i] != b' ' {
            i += 1;
        }
        let e1 = i;
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        let s2 = i;
        while i < bytes.len() && bytes[i] != b' ' {
            i += 1;
        }
        let e2 = i;
        if e1 > s1 && e2 > s2 {
            let k = key_bytes(bytes, s1, e1);
            let v = key_bytes(bytes, s2, e2);
            let mut slot = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize;
            while t[slot].0 != 0 {
                slot = (slot + 1) & IRR_MASK;
            }
            t[slot] = (k, v, (e2 - s2) as u8);
        }
    }
    t
};

#[inline(always)]
fn is_stop(k: u64) -> bool {
    let mut slot = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize;
    loop {
        let entry = STOP_TABLE[slot];
        if entry == k {
            return true;
        }
        if entry == 0 {
            return false;
        }
        slot = (slot + 1) & STOP_MASK;
    }
}

/// Replaces an irregular form in place and returns the new length.
#[inline(always)]
fn lookup_irregular(w: &mut Word, n: usize) -> Option<usize> {
    if n > 8 {
        return None;
    }
    let head = w.first_chunk_mut::<8>()?;
    let k = u64::from_le_bytes(*head);
    let mut slot = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize;
    loop {
        let (ek, ev, elen) = IRR_TABLE[slot];
        if ek == k {
            *head = ev.to_le_bytes();
            return Some(elen as usize);
        }
        if ek == 0 {
            return None;
        }
        slot = (slot + 1) & IRR_MASK;
    }
}

/// Suffix rules partitioned by final byte, preserving `SUFFIX` priority order.
#[inline(always)]
fn match_suffix(w: &[u8]) -> Option<(&'static [u8], &'static [u8], bool)> {
    let n = w.len();
    if n < 5 {
        return None;
    }
    let rules: &[(&[u8], &[u8], usize, bool)] = match w[n - 1] {
        b'l' => &[(b"ational", b"ate", 9, false), (b"tional", b"tion", 8, false), (b"ical", b"", 6, false), (b"al", b"", 5, false)],
        b'n' => &[(b"ization", b"ize", 9, false), (b"ation", b"", 7, false), (b"ition", b"", 7, false), (b"tion", b"", 6, false), (b"sion", b"", 6, false)],
        b's' => &[(b"fulness", b"ful", 9, false), (b"iveness", b"ive", 9, false), (b"ousness", b"ous", 9, false), (b"ness", b"", 6, false), (b"ious", b"", 6, false), (b"ous", b"", 5, false)],
        b't' => &[(b"ologist", b"olog", 9, false), (b"ement", b"", 7, false), (b"ment", b"", 6, false), (b"ist", b"", 5, false)],
        b'y' => &[(b"ology", b"olog", 7, false), (b"graphy", b"graph", 8, false), (b"ically", b"ic", 8, false), (b"ity", b"", 5, false), (b"ly", b"", 5, false)],
        b'r' => &[(b"grapher", b"graph", 9, false), (b"er", b"", 5, true), (b"or", b"", 5, false)],
        b'd' => &[(b"hood", b"", 7, false)],
        b'p' => &[(b"ship", b"", 7, false)],
        b'e' => &[(b"able", b"", 6, false), (b"ible", b"", 6, false), (b"ance", b"", 6, false), (b"ence", b"", 6, false), (b"ive", b"", 5, false)],
        b'm' => &[(b"ism", b"", 5, false)],
        b'c' => &[(b"ic", b"", 5, false)],
        _ => return None,
    };
    for &(suf, rep, min_len, undouble) in rules {
        if n >= min_len && w.ends_with(suf) {
            return Some((suf, rep, undouble));
        }
    }
    None
}

/// Stems the word in place and returns its new length.
fn stem_word(w: &mut Word, mut n: usize) -> usize {
    if let Some(k) = lookup_irregular(w, n) {
        return k;
    }
    let full = n;
    let vowel = |c: u8| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u');
    // uses/use, ages/age and dies/die: two letters are too few to drop the `e`.
    if n >= 4 && w[n - 1] == b's' {
        if n == 4 && w[2] == b'e' && w[1] != b'o' {
            n -= 1;
        } else if (n >= 5 && w[n - 3] == b'i' && w[n - 2] == b'e') || w[n - 2] == b'e' {
            n -= 2;
        } else if !matches!(w[n - 2], b's' | b'u' | b'i') {
            n -= 1;
        }
        w[n..full].fill(0);
        if let Some(k) = lookup_irregular(w, n) {
            return k;
        }
    }

    let mut dbl = false;
    if n >= 4 {
        match w[n - 1] {
            b'd' if w[n - 2] == b'e' => {
                if n >= 5 && w[n - 3] == b'i' {
                    n -= 2;
                } else if n == 4 && (vowel(w[0]) || w[1] == b'i') {
                    // used, aged, died.
                    n -= 1;
                } else {
                    (n, dbl) = (n - 2, true);
                }
            }
            b'g' if n >= 5 && w[n - 2] == b'n' && w[n - 3] == b'i' => {
                if n == 5 && vowel(w[0]) && !vowel(w[1]) {
                    // using, aging.
                    w[2] = b'e';
                    n = 3;
                } else if n == 5 && w[1] == b'y' {
                    // dying, lying, tying.
                    (w[1], w[2]) = (b'i', b'e');
                    n = 3;
                } else {
                    (n, dbl) = (n - 3, true);
                }
            }
            _ => {}
        }
    }

    if let Some((suf, rep, undouble)) = match_suffix(&w[..n]) {
        let at = n - suf.len();
        w[at..at + rep.len()].copy_from_slice(rep);
        n = at + rep.len();
        dbl |= undouble;
    }
    if dbl && n >= 4 && w[n - 1] == w[n - 2] && matches!(w[n - 1], b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't') {
        n -= 1;
    }
    if n >= 4 && w[n - 1] == b'e' && !matches!(w[n - 2], b'e' | b'o' | b'y') {
        n -= 1;
    }
    if n >= 4 && w[n - 1] == b'y' {
        w[n - 1] = b'i';
    }
    w[n..full].fill(0);
    n
}

/// Returns the stem's hash, or 0 for a stop word.
#[inline(never)]
fn resolve_word(w: &Word, len: usize) -> u64 {
    if len <= 8 && w.first_chunk::<8>().is_some_and(|&h| is_stop(u64::from_le_bytes(h))) {
        return 0;
    }
    let mut b = *w;
    let n = stem_word(&mut b, len);
    hash_word(&b, n)
}

/// Whether the mark at `j` sits inside one word: e-mail, don't, O'Brien, 1,000.
#[inline(always)]
fn joins(s: &[u8], j: usize) -> bool {
    // Rejecting other bytes first keeps the common case to one test.
    if !matches!(s[j], b'-' | b'\'' | b',') {
        return false;
    }
    let n = s.len();
    let alnum = |i: usize| s[i].is_ascii_alphanumeric();
    let digit = |i: usize| s[i].is_ascii_digit();
    let upper = |i: usize| s[i].is_ascii_uppercase();
    if j == 0 || j + 1 >= n || !alnum(j - 1) || !alnum(j + 1) {
        return false;
    }
    match s[j] {
        b'-' => true,
        // Other contractions would collide with words: she'll, we're, it's.
        b'\'' => {
            (s[j + 1] | 0x20 == b't' && (j + 2 == n || !alnum(j + 2)))
                || (upper(j - 1) && (j == 1 || !alnum(j - 2)) && upper(j + 1))
        }
        b',' => {
            digit(j - 1) && n - j > 3 && digit(j + 1) && digit(j + 2) && digit(j + 3) && (j + 4 == n || !digit(j + 4))
        }
        _ => false,
    }
}

/// Decodes one scalar at `i`; malformed bytes decode to 0 with length 1.
#[inline]
fn decode(s: &[u8], i: usize) -> (u32, usize) {
    let c = s[i] as u32;
    let k = match c {
        0..0x80 => return (c, 1),
        0xc2..0xe0 => 2,
        0xe0..0xf0 => 3,
        0xf0..=0xf4 => 4,
        _ => return (0, 1),
    };
    let Some(tail) = s.get(i + 1..i + k) else { return (0, 1) };
    let mut v = c & (0x7f >> k);
    for &b in tail {
        if b & 0xc0 != 0x80 {
            return (0, 1);
        }
        v = v << 6 | (b & 0x3f) as u32;
    }
    (v, k)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Sep,
    Latin,
    Wide,
    Kanji,
    Kata,
    Hira,
    Other,
}

#[inline]
fn kind(c: u32) -> Kind {
    // Arm order matters: earlier ranges carve exceptions out of later ones.
    match c {
        0x4e00..=0x9fff => Kind::Kanji,
        0x3041..=0x309f => Kind::Hira,
        // U+30FB, the middle dot, falls through to `Other`.
        0x30a1..=0x30fa | 0x30fc..=0x30ff => Kind::Kata,
        0..0xc0 | 0xd7 | 0xf7 => Kind::Sep,
        0xc0..=0x24f | 0x1e00..=0x1eff => Kind::Latin,
        0xff10..=0xff19 | 0xff21..=0xff3a | 0xff41..=0xff5a => Kind::Wide,
        0xff66..=0xff9f => Kind::Kata,
        0x3400..=0x4dbf | 0xf900..=0xfaff | 0x3005 | 0x20000..=0x323af => Kind::Kanji,
        0x2000..=0x2bff | 0x3000..=0x303f | 0xfe00.. => Kind::Sep,
        _ => Kind::Other,
    }
}

fn particle(c: u32) -> bool {
    matches!(
        c,
        0x306e
            | 0x306b
            | 0x3092
            | 0x306f
            | 0x304c
            | 0x3067
            | 0x3068
            | 0x3082
            | 0x3078
            | 0x3084
            | 0x304b
            | 0x306d
            | 0x3088
            | 0x306a
    )
}

/// こと もの ため これ それ よう
fn stop_bigram(a: u32, b: u32) -> bool {
    matches!(a << 16 | b, 0x3053_3068 | 0x3082_306e | 0x305f_3081 | 0x3053_308c | 0x305d_308c | 0x3088_3046)
}

/// Base letters of U+00C0..U+00FF, so that cafe finds café.
const BASE: &[u8; 64] = b"aaaaaaaceeeeiiiidnooooo ouuuuytsaaaaaaaceeeeiiiidnooooo ouuuuyty";

/// Full-width forms of U+FF66..U+FF9D as offsets from U+3000.
const WIDE_KATA: [u8; 56] = [
    0xf2, 0xa1, 0xa3, 0xa5, 0xa7, 0xa9, 0xe3, 0xe5, 0xe7, 0xc3, 0xfc, 0xa2, 0xa4, 0xa6, 0xa8, 0xaa, 0xab, 0xad, 0xaf,
    0xb1, 0xb3, 0xb5, 0xb7, 0xb9, 0xbb, 0xbd, 0xbf, 0xc1, 0xc4, 0xc6, 0xc8, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf, 0xd2,
    0xd5, 0xd8, 0xdb, 0xde, 0xdf, 0xe0, 0xe1, 0xe2, 0xe4, 0xe6, 0xe8, 0xe9, 0xea, 0xeb, 0xec, 0xed, 0xef, 0xf3,
];

/// Decodes a scalar, folding half-width katakana and a following sound mark.
#[inline(always)]
fn decode_wide(s: &[u8], i: usize) -> (u32, usize) {
    // Leads E3..E9 cover kana and common kanji, none of which fold.
    if let Some(&[a @ 0xe3..=0xe9, b @ 0x80..=0xbf, c @ 0x80..=0xbf]) = s[i..].first_chunk() {
        return (((a & 0x0f) as u32) << 12 | ((b & 0x3f) as u32) << 6 | (c & 0x3f) as u32, 3);
    }
    decode_fold(s, i)
}

/// Handles every scalar outside the `decode_wide` fast path.
#[inline(never)]
fn decode_fold(s: &[u8], i: usize) -> (u32, usize) {
    let (c, len) = decode(s, i);
    if !(0xff66..=0xff9d).contains(&c) {
        return (c, len);
    }
    let c = 0x3000 + WIDE_KATA[(c - 0xff66) as usize] as u32;
    let next = i + len;
    let (mark, mark_len) = if s.get(next).is_some_and(|&b| b >= 0x80) { decode(s, next) } else { (0, 0) };
    let ha = (0x30cf..=0x30db).contains(&c);
    let folded = match mark {
        0xff9e if c == 0x30a6 => 0x30f4,
        0xff9e if ha || (0x30ab..=0x30c8).contains(&c) => c + 1,
        0xff9f if ha => c + 2,
        _ => return (c, len),
    };
    (folded, len + mark_len)
}

type Memo = [(u64, u64); 1 << MEMO_BITS];

/// Lexer with a private stem cache; create one per thread.
pub struct Lexer {
    /// Direct-mapped `(word hash, stem hash)` pairs.
    memo: Box<Memo>,
    isa: Isa,
    buf: Vec<Term>,
}

impl Default for Lexer {
    fn default() -> Self {
        Self::new()
    }
}

impl Lexer {
    pub fn new() -> Self {
        let memo = vec![(0, 0); 1 << MEMO_BITS].into_boxed_slice();
        // The length is exact, so the conversion cannot fail.
        let memo = memo.try_into().unwrap_or_else(|_| unreachable!());
        Self { memo, isa: Isa::detect(), buf: Vec::new() }
    }

    /// Returns the terms of `text` in order; text past 4 GiB is ignored.
    pub fn terms(&mut self, text: &[u8]) -> &[Term] {
        let text = &text[..text.len().min(u32::MAX as usize)];
        self.buf.clear();
        self.buf.reserve(text.len() / 4 + 16);
        match self.isa {
            // SAFETY: the scalar classifier needs no CPU feature.
            Isa::Scalar => unsafe { self.lex::<Scalar>(text) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Isa::detect` yields `Avx2` only after detecting AVX2.
            Isa::Avx2 => unsafe { self.terms_avx2(text) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Isa::detect` yields `Neon` only after detecting NEON.
            Isa::Neon => unsafe { self.terms_neon(text) },
        }
        &self.buf
    }

    /// Returns the hash of the first term, if `word` has one.
    pub fn hash(&mut self, word: &str) -> Option<u64> {
        self.terms(word.as_bytes()).first().map(|t| t.hash)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn terms_avx2(&mut self, text: &[u8]) {
        // SAFETY: the caller guarantees AVX2.
        unsafe { self.lex::<Avx2>(text) }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn terms_neon(&mut self, text: &[u8]) {
        // SAFETY: the caller guarantees NEON.
        unsafe { self.lex::<Neon>(text) }
    }

    #[inline(always)]
    fn push(&mut self, hash: u64, pos: usize, end: usize) {
        self.buf.push(Term { hash, pos: pos as u32, end: end as u32 });
    }

    /// Emits the stem of a lowercase ASCII word; stop words produce no term.
    #[inline(always)]
    fn word(&mut self, w: &Word, len: usize, pos: usize, end: usize) {
        let key = hash_word(w, len);
        let slot = &mut self.memo[(key >> (64 - MEMO_BITS)) as usize];
        if slot.0 != key {
            *slot = (key, resolve_word(w, len));
        }
        let val = slot.1;
        if self.buf.len() == self.buf.capacity() {
            self.buf.reserve(16);
        }
        let n = self.buf.len();
        // Stored unconditionally: whether a word is a stop word is hard to predict.
        // SAFETY: `n < capacity`, so slot `n` is writable; kept only when `val != 0`.
        unsafe {
            self.buf.as_mut_ptr().add(n).write(Term { hash: val, pos: pos as u32, end: end as u32 });
            self.buf.set_len(n + (val != 0) as usize);
        }
    }

    /// Fast path for a lowercase ASCII slice of length `2..=31` inside a 64-byte zero-padded buffer.
    #[inline(always)]
    fn word_short(&mut self, low64: &[u8; 64], off: usize, len: usize, pos: usize, end: usize) {
        // SAFETY: `off < 32` and `low64` has 64 bytes with `[32..64]` zeroed.
        let (a0, a1, key) = unsafe {
            let p = low64.as_ptr().add(off);
            let m = KEEP.as_ptr().add(WORD_MAX - len);
            let a0 = p.cast::<u64>().read_unaligned().to_le() & m.cast::<u64>().read_unaligned().to_le();
            let a1 = p.add(8).cast::<u64>().read_unaligned().to_le() & m.add(8).cast::<u64>().read_unaligned().to_le();
            let mut h = mix(a0 ^ 0x9e37_79b9_7f4a_7c15, a1 ^ 0xe703_7ed1_a0b4_28db ^ len as u64);
            if len > 16 {
                let a2 = p.add(16).cast::<u64>().read_unaligned().to_le() & m.add(16).cast::<u64>().read_unaligned().to_le();
                let a3 = p.add(24).cast::<u64>().read_unaligned().to_le() & m.add(24).cast::<u64>().read_unaligned().to_le();
                h = mix(h ^ a2, a3 ^ 0x8ebc_6af0_9c88_c6e3);
            }
            (a0, a1, h | 1)
        };
        let slot = &mut self.memo[(key >> (64 - MEMO_BITS)) as usize];
        if slot.0 != key {
            let mut w = [0u8; WORD_MAX];
            w[0..8].copy_from_slice(&a0.to_le_bytes());
            w[8..16].copy_from_slice(&a1.to_le_bytes());
            if len > 16 {
                w[16..len].copy_from_slice(&low64[off + 16..off + len]);
            }
            *slot = (key, resolve_word(&w, len));
        }
        let val = slot.1;
        if self.buf.len() == self.buf.capacity() {
            self.buf.reserve(16);
        }
        let n = self.buf.len();
        // SAFETY: `n < capacity`, so slot `n` is writable; kept only when `val != 0`.
        unsafe {
            self.buf.as_mut_ptr().add(n).write(Term { hash: val, pos: pos as u32, end: end as u32 });
            self.buf.set_len(n + (val != 0) as usize);
        }
    }

    /// `s[a..b]` must be ASCII alphanumeric.
    fn lower_word(&mut self, s: &[u8], a: usize, b: usize) {
        let n = (b - a).min(WORD_MAX);
        // Setting bit 5 lowercases letters and leaves digits unchanged.
        let w: Word = match s[a..].first_chunk::<WORD_MAX>() {
            Some(src) => std::array::from_fn(|k| (src[k] | 0x20) & KEEP[WORD_MAX - n + k]),
            None => {
                let mut w = [0; WORD_MAX];
                w.iter_mut().zip(&s[a..a + n]).for_each(|(o, &c)| *o = c | 0x20);
                w
            }
        };
        self.word(&w, n, a, b);
    }

    /// Emits the parts of getUserById / HTTPServer; the caller emits the whole.
    fn camel(&mut self, s: &[u8], a: usize, b: usize) {
        let upper = |i: usize| s[i].is_ascii_uppercase();
        let mut st = a;
        for i in a + 1..=b {
            let cut =
                i == b || upper(i) && (!upper(i - 1) || (i + 1 < b && !upper(i + 1) && !s[i + 1].is_ascii_digit()));
            if !cut {
                continue;
            }
            if i == b && st == a {
                return;
            }
            if i - st > 1 || s[st].is_ascii_digit() {
                self.lower_word(s, st, i);
            }
            st = i;
        }
    }

    /// Emits the joined spelling of a compound at `i`; parts are emitted apart.
    fn compound(&mut self, s: &[u8], i: usize) {
        let mut w = [0; WORD_MAX];
        let (mut len, mut e) = (0, i);
        while e < s.len() && (s[e].is_ascii_alphanumeric() || joins(s, e)) {
            if s[e].is_ascii_alphanumeric() && len < WORD_MAX {
                w[len] = s[e].to_ascii_lowercase();
                len += 1;
            }
            e += 1;
        }
        if len >= 3 {
            self.word(&w, len, i, e);
        }
    }

    /// Lexes a word with accented or full-width letters; returns its end.
    fn mixed_word(&mut self, s: &[u8], mut i: usize) -> usize {
        // The last scalar may overrun WORD_MAX before truncation.
        let mut buf = [0u8; WORD_MAX + 4];
        let (mut len, st, mut plain) = (0, i, true);
        while i < s.len() {
            let (mut c, cl) = decode(s, i);
            if c < 0x80 {
                if !(c as u8).is_ascii_alphanumeric() {
                    break;
                }
                c = (c as u8).to_ascii_lowercase() as u32;
            } else {
                match kind(c) {
                    Kind::Wide => c = ((c - 0xfee0) as u8).to_ascii_lowercase() as u32,
                    Kind::Latin if c <= 0xff => c = BASE[(c - 0xc0) as usize] as u32,
                    Kind::Latin => {
                        c |= 1;
                        plain = false;
                    }
                    _ => break,
                }
            }
            if len < WORD_MAX {
                // Latin scalars are never surrogates, even with the low bit set.
                if let Some(ch) = char::from_u32(c) {
                    len += ch.encode_utf8(&mut buf[len..]).len();
                }
            }
            i += cl;
        }
        len = len.min(WORD_MAX);
        let mut w = [0; WORD_MAX];
        w.copy_from_slice(&buf[..WORD_MAX]);
        if plain && (len > 1 || w[0].is_ascii_digit()) {
            self.word(&w, len, st, i);
        } else if len > 1 {
            self.push(hash_word(&w, len), st, i);
        }
        i
    }

    /// Emits a same-script run as bigrams, plus single characters for kanji.
    fn cjk_run(&mut self, s: &[u8], mut i: usize, c: u32, cl: usize, kd: Kind) -> usize {
        let (st, mut prev_at, mut count, mut prev) = (i, i, 1, c);
        if kd == Kind::Kanji {
            self.push(hash_cp(c, 0), i, i + cl);
        }
        i += cl;
        while i < s.len() && s[i] >= 0x80 {
            let (c, cl) = decode_wide(s, i);
            if kind(c) != kd {
                break;
            }
            if kd == Kind::Kanji {
                self.push(hash_cp(c, 0), i, i + cl);
            }
            if kd != Kind::Hira || !stop_bigram(prev, c) {
                self.push(hash_cp(prev, c), prev_at, i + cl);
            }
            (prev, prev_at) = (c, i);
            count += 1;
            i += cl;
        }
        if count == 1 && kd != Kind::Kanji && !(kd == Kind::Hira && particle(prev)) {
            self.push(hash_cp(prev, 0), st, i);
        }
        i
    }

    /// # Safety
    /// The CPU must support `C`.
    #[inline(always)]
    unsafe fn lex<C: Classify>(&mut self, s: &[u8]) {
        let n = s.len();
        let mut i = 0usize;
        let mut low64 = [0u8; 64];
        while i < n {
            if let Some(block) = s[i..].first_chunk::<32>() {
                // SAFETY: the caller guarantees `C`'s CPU features.
                let (low, alnum, upper, non_ascii) = unsafe { C::classify(block) };
                if non_ascii == 0 {
                    if alnum == 0 {
                        i += 32;
                        continue;
                    }
                    // SAFETY: `low64[..32]` is 32 writable bytes; `[32..64]` stays zero.
                    unsafe { C::store_low(low, (&mut low64[..32]).try_into().unwrap()) };
                    let non_alnum = (!alnum as u64) | (1u64 << 32);
                    let mut mask = alnum;
                    let mut boundary = false;
                    while mask != 0 {
                        let off = mask.trailing_zeros() as usize;
                        let wlen = (non_alnum >> off).trailing_zeros() as usize;
                        if off + wlen == 32 {
                            // Word reaches block end; re-enter at its start to capture continuation.
                            i += off;
                            // SAFETY: the caller guarantees `C`'s CPU features.
                            i = unsafe { self.ascii_word::<C>(s, i) };
                            boundary = true;
                            break;
                        }
                        let start = i + off;
                        let end = start + wlen;
                        let next = s[end];
                        if matches!(next, b'-' | b'\'' | b',') && joins(s, end) && !(start > 0 && joins(s, start - 1)) {
                            self.compound(s, start);
                        }
                        if wlen == 1 {
                            let c = s[start];
                            let prev = if start > 0 { s[start - 1] } else { b' ' };
                            let alone = prev <= b' ' && next <= b' ';
                            let letter = prev != b'\''
                                && next != b'\''
                                && (alone || c.is_ascii_uppercase())
                                && !matches!(c | 0x20, b'a' | b'i');
                            if c.is_ascii_digit() || letter {
                                self.lower_word(s, start, end);
                            }
                        } else {
                            let word_bits = ((1u32 << wlen) - 1) << off;
                            let ups = upper & word_bits;
                            if ups & !(1u32 << off) != 0 && ups != word_bits {
                                self.camel(s, start, end);
                            }
                            self.word_short(&low64, off, wlen, start, end);
                        }
                        mask &= !(((1u32 << wlen) - 1) << off);
                    }
                    if !boundary {
                        i += 32;
                    }
                    continue;
                }
            }
            if s[i] >= 0x80 {
                let (c, cl) = decode_wide(s, i);
                i = match kind(c) {
                    Kind::Sep => i + cl,
                    Kind::Latin | Kind::Wide => self.mixed_word(s, i),
                    kd => self.cjk_run(s, i, c, cl, kd),
                };
            } else if s[i].is_ascii_alphanumeric() {
                // SAFETY: the caller guarantees `C`'s CPU features.
                i = unsafe { self.ascii_word::<C>(s, i) };
            } else {
                i += 1;
            }
        }
    }

    /// Lexes the word starting with the ASCII alphanumeric at `i`; returns its end.
    ///
    /// # Safety
    /// The CPU must support `C`.
    #[inline(always)]
    unsafe fn ascii_word<C: Classify>(&mut self, s: &[u8], i: usize) -> usize {
        let n = s.len();
        let mut tail = [0; 32];
        let block = match s[i..].first_chunk::<32>() {
            Some(b) => b,
            None => {
                tail[..n - i].copy_from_slice(&s[i..]);
                &tail
            }
        };
        // SAFETY: the caller guarantees `C`'s CPU features.
        let (low, alnum, upper, _) = unsafe { C::classify(block) };
        let len = alnum.trailing_ones() as usize;
        let mut j = i + len;
        if len == 32 {
            while j < n && s[j].is_ascii_alphanumeric() {
                j += 1;
            }
        }
        if j < n && (0xc3..=0xe1).contains(&s[j]) && kind(decode(s, j).0) == Kind::Latin {
            return self.mixed_word(s, i);
        }
        let prev = if i > 0 { s[i - 1] } else { b' ' };
        let next = if j < n { s[j] } else { b' ' };
        if matches!(next, b'-' | b'\'' | b',') && joins(s, j) && !(i > 0 && joins(s, i - 1)) {
            self.compound(s, i);
        }
        if len == 1 {
            let c = s[i];
            let alone = prev <= b' ' && next <= b' ';
            let letter =
                prev != b'\'' && next != b'\'' && (alone || c.is_ascii_uppercase()) && !matches!(c | 0x20, b'a' | b'i');
            if c.is_ascii_digit() || letter {
                self.lower_word(s, i, j);
            }
            return j;
        }
        // Only the first 32 bytes decide whether the word is camel case.
        let in_word = u32::MAX >> (32 - len);
        let ups = upper & in_word;
        if ups & !1 != 0 && ups != in_word {
            self.camel(s, i, j);
        }
        // Masking avoids a variable-length copy per word.
        // SAFETY: the caller guarantees `C`'s CPU features.
        let w = unsafe { C::keep(low, len) };
        self.word(&w, len, i, j);
        j
    }
}

/// Filter over the o200k_base vocabulary; see bench/vocab.py.
static VOCAB: &[u8; 1 << 19] = include_bytes!("o200k.bin");

#[inline(always)]
fn vocab_hash(h: u64) -> u64 {
    let mut h = (h ^ h >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93);
    h ^= h >> 29;
    h
}

#[inline(always)]
fn prefetch_vocab(vh: u64) {
    let b1 = (vh >> 48) as usize;
    // SAFETY: `b1 < 65536` and `VOCAB` has `65536 * 8` bytes.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(VOCAB.as_ptr().add(b1 * 8).cast(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ptr = VOCAB.as_ptr().add(b1 * 8);
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = b1;
}

/// Looks a pre-mixed hash up in the cuckoo filter; about 1 in 10,000 false hits.
#[inline(always)]
fn known_mixed(h: u64) -> bool {
    const ONES: u64 = 0x0001_0001_0001_0001;
    let tag = (h & 0xffff).max(1) * ONES;
    let buckets = VOCAB.as_chunks::<8>().0;
    let x1 = u64::from_le_bytes(buckets[(h >> 48) as usize]) ^ tag;
    if ((x1.wrapping_sub(ONES) & !x1) >> 15) & ONES != 0 {
        return true;
    }
    let x2 = u64::from_le_bytes(buckets[((h >> 32) & 0xffff) as usize]) ^ tag;
    ((x2.wrapping_sub(ONES) & !x2) >> 15) & ONES != 0
}

#[inline(always)]
fn known(h: u64) -> bool {
    known_mixed(vocab_hash(h))
}

/// Computes `(step_len, cost)` for the single token starting at `i`.
///
/// `hashes` is scratch space owned by the caller so it is not zeroed per step.
#[inline(always)]
fn step(text: &[u8], i: usize, hashes: &mut [u64; TOKEN_MAX]) -> (usize, u32) {
    let n = text.len();
    let end = i + (n - i).min(TOKEN_MAX);
    if text[i] < 0x80 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut k = 0usize;
        let mut j = i;
        let mut hit_non_ascii = false;
        while j < end {
            let b = text[j];
            if b >= 0x80 {
                hit_non_ascii = true;
                break;
            }
            h = (h ^ b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hashes[k] = h;
            k += 1;
            j += 1;
            if j < n && text[j] == b' ' && b != b' ' {
                break;
            }
        }
        if !hit_non_ascii {
            // Pure ASCII run: probing longest-first with prefetch overlaps L2/L3 misses.
            let mut best = i + 1;
            if k > 1 {
                let mut m = k - 1;
                let mut cur = vocab_hash(hashes[m]);
                let mut next = if m > 1 { vocab_hash(hashes[m - 1]) } else { 0 };
                if m > 1 {
                    prefetch_vocab(next);
                }
                loop {
                    if m > 2 {
                        prefetch_vocab(vocab_hash(hashes[m - 2]));
                    }
                    if known_mixed(cur) {
                        best = i + m + 1;
                        break;
                    }
                    if m <= 1 {
                        break;
                    }
                    m -= 1;
                    cur = next;
                    if m > 1 {
                        next = vocab_hash(hashes[m - 1]);
                    }
                }
            }
            return (best - i, 1);
        }
    }
    let (mut best, mut misses, mut j) = (i, 0, i);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    while j < end {
        h = (h ^ text[j] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        j += 1;
        if j == n || text[j] & 0xc0 != 0x80 {
            if known(h) {
                (best, misses) = (j, 0);
            } else if text[j - 1] >= 0x80 {
                // Non-ASCII tokens are short; each extra probe risks a long false match.
                misses += 1;
                if misses == 2 {
                    break;
                }
            }
        }
        // No token has a space after another character.
        if j < n && text[j] == b' ' && text[j - 1] != b' ' {
            break;
        }
    }
    let mut cost = 1;
    if best == i {
        // A character outside the vocabulary is spelled with byte tokens.
        let cl = decode(text, i).1;
        best = i + cl;
        cost = if cl > 2 { cl as u32 - 1 } else { cl as u32 };
    }
    (best - i, cost)
}

fn fit<const MEMO: bool>(text: &[u8], limit: u32, memo: &mut [u16]) -> (usize, u32) {
    let n = text.len();
    let (mut i, mut used) = (0, 0);
    let mut hashes = [0u64; TOKEN_MAX];
    // Longest match against the vocabulary tracks real BPE closely.
    while i < n {
        let (step_len, cost) = if MEMO {
            let entry = memo[i];
            if entry != 0 {
                ((entry >> 8) as usize, (entry & 0xff) as u32)
            } else {
                let res = step(text, i, &mut hashes);
                debug_assert!(res.0 > 0 && res.0 <= u8::MAX as usize && res.1 > 0 && res.1 <= u8::MAX as u32);
                memo[i] = ((res.0 as u16) << 8) | res.1 as u16;
                res
            }
        } else {
            step(text, i, &mut hashes)
        };
        if cost > limit - used {
            break;
        }
        used += cost;
        i += step_len;
    }
    if i < n {
        let mut cut = i;
        while cut > 0 && text[cut].is_ascii_alphanumeric() && text[cut - 1].is_ascii_alphanumeric() {
            cut -= 1;
        }
        if cut > 0 {
            i = cut;
        }
        while i > 0 && text[i - 1] == b' ' {
            i -= 1;
        }
    }
    (i, used)
}

/// Counts tokens of the longest prefix within `limit`, close to but not exactly o200k_base.
///
/// Returns `(prefix_len, used)`; the prefix ends on a character boundary and
/// splits an ASCII word only if the text has no earlier break.
pub fn fit_tokens(text: &[u8], limit: u32) -> (usize, u32) {
    fit::<false>(text, limit, &mut [])
}

/// Like [`fit_tokens`], caching `(step_len << 8) | cost` per byte offset in `memo`.
pub(crate) fn fit_tokens_memo(text: &[u8], limit: u32, memo: &mut [u16]) -> (usize, u32) {
    if memo.len() >= text.len() {
        fit::<true>(text, limit, &mut memo[..text.len()])
    } else {
        fit::<false>(text, limit, &mut [])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(l: &mut Lexer, s: &str) -> Vec<u64> {
        l.terms(s.as_bytes()).iter().map(|t| t.hash).collect()
    }

    #[test]
    fn inflections_share_a_stem() {
        let mut l = Lexer::new();
        for set in [
            &["jogging", "jogged", "jogs", "Jog"][..],
            &["running", "ran", "runs"],
            &["parties", "party"],
            &["bought", "buying"],
            &["children", "child"],
            &["use", "uses", "used", "using"],
            &["age", "ages", "aged", "aging", "ageing"],
            &["die", "dies", "died", "dying"],
        ] {
            let first = l.hash(set[0]).unwrap();
            for w in set {
                assert_eq!(l.hash(w), Some(first), "{w}");
            }
        }
        assert_ne!(l.hash("cat"), l.hash("dog"));
    }

    #[test]
    fn stop_words_and_contraction_tails_vanish() {
        let mut l = Lexer::new();
        assert!(h(&mut l, "the was it's I A what").is_empty());
        assert_eq!(h(&mut l, "C 7").len(), 2);
    }

    #[test]
    fn identifiers_split_and_keep_the_whole() {
        let mut l = Lexer::new();
        let id = h(&mut l, "getUserById");
        let user = l.hash("user").unwrap();
        let whole = l.hash("getuserbyid").unwrap();
        assert!(id.contains(&user) && id.contains(&whole));
        let http = h(&mut l, "HTTPServer");
        assert!(http.contains(&l.hash("http").unwrap()) && http.contains(&l.hash("server").unwrap()));
        assert_eq!(h(&mut l, "HTTP").len(), 1);
    }

    #[test]
    fn spelling_variants_meet() {
        let mut l = Lexer::new();
        for (text, query) in [
            ("well-being", "wellbeing"),
            ("Send e-mail", "email"),
            ("The X-ray machine", "xray"),
            ("I can't attend", "cant"),
            ("Ask O'Brien", "obrien"),
            ("1,000,000 rows", "1000000"),
            ("a café", "cafe"),
            ("École", "ecole"),
            ("半角のﾃｽﾄ", "テスト"),
            ("ﾊﾞｯｸｱｯﾌﾟ", "バックアップ"),
            ("ｳﾞｧｲｵﾘﾝ", "ヴァイオリン"),
        ] {
            let have = h(&mut l, text);
            assert!(h(&mut l, query).iter().all(|q| have.contains(q)), "{query} in {text}");
        }
        for (text, not) in [("she'll", "shell"), ("I'll go", "ill"), ("1,2", "12"), ("12,3456", "123456")] {
            let hash = l.hash(not).unwrap();
            assert!(!h(&mut l, text).contains(&hash), "{not} in {text}");
        }
    }

    #[test]
    fn japanese_runs_make_bigrams() {
        let mut l = Lexer::new();
        let a = h(&mut l, "東京都");
        assert_eq!(a.len(), 5);
        assert!(h(&mut l, "京都").iter().all(|x| a.contains(x)));
        assert!(h(&mut l, "の。、").is_empty());
        assert_eq!(h(&mut l, "ＡＢＣ１"), h(&mut l, "abc1"));
        assert_eq!(h(&mut l, "École"), h(&mut l, "école"));
    }

    #[test]
    fn terms_carry_byte_ranges() {
        let mut l = Lexer::new();
        let s = "東京 server";
        let t = *l.terms(s.as_bytes()).last().unwrap();
        assert_eq!(&s[t.pos as usize..t.end as usize], "server");
    }

    #[test]
    fn arbitrary_bytes_are_safe() {
        let mut l = Lexer::new();
        let mut x = 88172645463325252u64;
        for n in 0..400usize {
            let b: Vec<u8> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 20) as u8
                })
                .collect();
            for t in l.terms(&b) {
                assert!(t.hash != 0 && t.pos < t.end && t.end as usize <= n);
            }
            let (k, used) = fit_tokens(&b, 10);
            assert!(k <= n && used <= 10);
        }
    }

    #[test]
    fn token_counts_match_o200k() {
        for (s, n) in [
            ("", 0),
            ("Hello, world!", 4),
            ("in December 2026.", 6),
            ("The glaucophyte chloroplast", 7),
            ("fn getUserById(id: u64)", 10),
            ("東京都の本番環境", 6),
            ("キャッシュを消す", 5),
        ] {
            assert_eq!(fit_tokens(s.as_bytes(), u32::MAX), (s.len(), n), "{s}");
        }
    }

    #[test]
    fn token_prefix_keeps_characters_and_words_whole() {
        let s = "日本語のテキスト and glaucophyte English 🎄 text";
        for lim in 0..40 {
            let cut = fit_tokens(s.as_bytes(), lim).0;
            assert!(s.is_char_boundary(cut));
            assert!(!s[..cut].ends_with("gla") && !s[..cut].ends_with(' '), "{lim}");
        }
    }

    #[test]
    fn fit_tokens_memo_matches_fit_tokens() {
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"Hello, world! This is an ASCII test with supercalifragilisticexpialidocious words.   ",
            "日本語のテキストと英語と絵文字 🎄🚀✨ の混在テスト。本番環境は東京リージョンで動いている。".as_bytes(),
            b"glaucophyte chloroplast fn getUserById(id: u64) -> Option<Result<(), Error>>",
            b"\xff\xfe invalid \x80\xc0 utf8 \xe3\x81 and ascii boundary1234567890 \xf0\x9f\x8e\x84 tail",
        ];
        for &text in samples {
            let mut memo = vec![0u16; text.len()];
            let mut short_memo = vec![0u16; text.len().saturating_sub(1)];
            for limit in 0..=500 {
                // Full pass populates the memo, then overlapping suffixes reuse it.
                let want = fit_tokens(text, limit);
                assert_eq!(fit_tokens_memo(text, limit, &mut memo), want, "limit={limit}");
                assert_eq!(fit_tokens_memo(text, limit, &mut memo), want, "cached limit={limit}");
                if !text.is_empty() {
                    assert_eq!(fit_tokens_memo(text, limit, &mut short_memo), want, "short memo limit={limit}");
                }
            }
            for start in (0..text.len()).step_by(3) {
                for limit in [0, 1, 2, 5, 13, 37, 160, 500] {
                    assert_eq!(
                        fit_tokens_memo(&text[start..], limit, &mut memo[start..]),
                        fit_tokens(&text[start..], limit),
                        "start={start} limit={limit}"
                    );
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn assert_classify_parity<C: Classify>(b: &[u8; 32]) {
        // SAFETY: the caller checked that the CPU supports `C`.
        let (got, want) = unsafe { (C::classify(b), Scalar::classify(b)) };
        assert_eq!((got.1, got.2), (want.1, want.2), "{b:?}");
        for len in 0..=32 {
            // SAFETY: as above.
            assert_eq!(unsafe { C::keep(got.0, len) }, unsafe { Scalar::keep(want.0, len) }, "{b:?} {len}");
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn simd_classification_matches_scalar() {
        for c in 0..=255u8 {
            for at in [0, 15, 16, 31] {
                let mut b = [b'X'; 32];
                b[at] = c;
                match Isa::detect() {
                    Isa::Scalar => {}
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx2 => assert_classify_parity::<Avx2>(&b),
                    #[cfg(target_arch = "aarch64")]
                    Isa::Neon => assert_classify_parity::<Neon>(&b),
                }
            }
        }
    }

    #[test]
    fn simd_lexing_matches_scalar_on_long_and_random_input() {
        let (mut simd, mut scalar) = (Lexer::new(), Lexer::new());
        scalar.isa = Isa::Scalar;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as usize
        };
        let prose = "The servers were restarted; getUserById and HTTPServer2 didn't run for 1,000,000 e-mail \
            rows at O'Brien's café. ÉCOLE ＡＢＣ 東京都の本番環境を再起動した。ﾊﾞｯｸｱｯﾌﾟこともの X-ray I a 7 "
            .repeat(20);
        for _ in 0..1200 {
            let at = next() % prose.len();
            let text = &prose.as_bytes()[at..prose.len().min(at + next() % 200)];
            assert_eq!(simd.terms(text), scalar.terms(text), "{text:?}");
            // Random bytes weighted towards word characters.
            let bytes: Vec<u8> = (0..next() % 200)
                .map(|_| match next() % 4 {
                    0 => next() as u8,
                    1 => b" -',.aZ9"[next() % 8],
                    _ => b'a' + (next() % 26) as u8,
                })
                .collect();
            assert_eq!(simd.terms(&bytes), scalar.terms(&bytes), "{bytes:?}");
        }
        assert_eq!(simd.terms(prose.as_bytes()), scalar.terms(prose.as_bytes()));
    }

    #[test]
    fn decode_fast_path_matches_the_general_decoder() {
        for lead in 0xe0..=0xef {
            for b in 0x70..=0xcf {
                for c in [0x7f, 0x80, 0x9e, 0xbf, 0xc0] {
                    let s = [lead, b, c, 0xef, 0xbe, 0x9e];
                    for n in 1..=s.len() {
                        assert_eq!(decode_wide(&s[..n], 0), decode_fold(&s[..n], 0), "{:x?}", &s[..n]);
                    }
                }
            }
        }
    }

    #[test]
    fn simd_lexing_matches_scalar() {
        const PIECES: &[&str] = &[
            "a",
            "I",
            "Z",
            "7",
            "running",
            "getUserById",
            "HTTPServer",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij",
            " ",
            " ",
            "-",
            "'",
            ",",
            ".",
            "_",
            "000",
            "é",
            "Ｗ",
            "東京",
            "の",
            "ﾊﾞ",
            "🎄",
            "\0",
        ];
        let (mut simd, mut scalar) = (Lexer::new(), Lexer::new());
        scalar.isa = Isa::Scalar;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as usize
        };
        for round in 0..3000 {
            let mut text = Vec::new();
            for _ in 0..next() % 40 {
                // Rounds alternate raw ASCII, valid UTF-8 and UTF-8 with stray bytes.
                match round % 3 {
                    0 => text.push((next() % 128) as u8),
                    2 if next() % 4 == 0 => text.push(next() as u8),
                    _ => text.extend_from_slice(PIECES[next() % PIECES.len()].as_bytes()),
                }
            }
            assert_eq!(simd.terms(&text), scalar.terms(&text), "{text:?}");
        }
    }
}
