//! Allocation-free C ABI; see `include/babelea.h`.

use std::slice;

pub const OK: i32 = 0;
pub const NO_MATCH: i32 = 1;
pub const ERR_NULL_PTR: i32 = -1;
pub const ERR_INVALID_LEN: i32 = -2;
pub const ERR_BUFFER_TOO_SMALL: i32 = -3;

pub const VOCAB_BYTES: usize = 25_000;
const MAX_SUFFIX: usize = 64;
const MIN_SUFFIX: usize = 3;
const MAX_PROPOSAL: usize = 64;

/// `(length, end)` of the best suffix match so far; `(0, 0)` means none.
type Match = (usize, usize);

/// Counts the equal bytes at the ends of `a` and `b`.
fn extend(mut a: &[u8], mut b: &[u8]) -> usize {
    let mut n = 0;
    while let (Some((ah, at)), Some((bh, bt))) = (a.split_last_chunk::<8>(), b.split_last_chunk::<8>()) {
        // Little-endian loads put the last byte on top, on any target.
        let diff = u64::from_le_bytes(*at) ^ u64::from_le_bytes(*bt);
        if diff != 0 {
            return n + diff.leading_zeros() as usize / 8;
        }
        (n, a, b) = (n + 8, ah, bh);
    }
    n + a.iter().rev().zip(b.iter().rev()).take_while(|(a, b)| a == b).count()
}

/// Records a tail match ending at `e`; returns whether it spans all of `suffix`.
#[inline]
fn visit(context: &[u8], suffix: &[u8], e: usize, best: &mut Match) -> bool {
    let shortest = suffix.len().min(MIN_SUFFIX);
    let n = shortest + extend(&context[..e - shortest], &suffix[..suffix.len() - shortest]);
    // Strictly longer only: callers go backwards, so the latest match wins ties.
    if n > best.0 {
        *best = (n, e);
    }
    n == suffix.len()
}

/// Improves `best` with matches ending below `top`, latest first.
fn tail_match(context: &[u8], suffix: &[u8], top: usize, mut best: Match) -> Match {
    let tail = &suffix[suffix.len() - suffix.len().min(MIN_SUFFIX)..];
    for e in (tail.len()..top).rev() {
        if context[..e].ends_with(tail) && visit(context, suffix, e, &mut best) {
            break;
        }
    }
    best
}

/// AVX2 form of `tail_match` over the whole context.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn longest_avx2(context: &[u8], suffix: &[u8]) -> Match {
    use std::arch::x86_64::*;
    const W: usize = 32;
    let longest = suffix.len();
    assert!(longest >= MIN_SUFFIX);
    let splat = |back: usize| _mm256_set1_epi8(suffix[longest - back] as i8);
    let [t3, t2, t1] = [splat(3), splat(2), splat(1)];
    let (mut best, mut top) = ((0, 0), context.len());
    // Lanes are match ends `lo..top`; `best.0 < longest` holds here.
    while top >= W + MIN_SUFFIX.max(best.0 + 1) {
        let lo = top - W;
        let eq = |back: usize, byte: __m256i| {
            // SAFETY: `back <= lo`, and `lo - back + W < top <= context.len()`.
            let v = unsafe { _mm256_loadu_si256(context.as_ptr().add(lo - back).cast()) };
            _mm256_cmpeq_epi8(v, byte)
        };
        // A longer match must also agree on the byte just beyond `best`.
        let deeper = eq(best.0 + 1, splat(best.0 + 1));
        let tail = _mm256_and_si256(_mm256_and_si256(eq(3, t3), eq(2, t2)), eq(1, t1));
        let mut m = _mm256_movemask_epi8(_mm256_and_si256(tail, deeper)) as u32;
        while m != 0 {
            let bit = 31 - m.leading_zeros();
            if visit(context, suffix, lo + bit as usize, &mut best) {
                return best;
            }
            m ^= 1 << bit;
        }
        top = lo;
    }
    tail_match(context, suffix, top, best)
}

/// NEON form of `tail_match` over the whole context.
///
/// # Safety
/// The CPU must support NEON.
// The lane mask assumes little-endian byte order.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn longest_neon(context: &[u8], suffix: &[u8]) -> Match {
    use std::arch::aarch64::*;
    const W: usize = 16;
    let longest = suffix.len();
    assert!(longest >= MIN_SUFFIX);
    let splat = |back: usize| vdupq_n_u8(suffix[longest - back]);
    let [t3, t2, t1] = [splat(3), splat(2), splat(1)];
    let (mut best, mut top) = ((0, 0), context.len());
    // Lanes are match ends `lo..top`; `best.0 < longest` holds here.
    while top >= W + MIN_SUFFIX.max(best.0 + 1) {
        let lo = top - W;
        let eq = |back: usize, byte: uint8x16_t| {
            // SAFETY: `back <= lo`, and `lo - back + W < top <= context.len()`.
            let v = unsafe { vld1q_u8(context.as_ptr().add(lo - back)) };
            vceqq_u8(v, byte)
        };
        // A longer match must also agree on the byte just beyond `best`.
        let deeper = eq(best.0 + 1, splat(best.0 + 1));
        let tail = vandq_u8(vandq_u8(eq(3, t3), eq(2, t2)), eq(1, t1));
        let hits = vreinterpretq_u16_u8(vandq_u8(tail, deeper));
        // Narrowing leaves four mask bits per lane.
        let mut m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(hits)));
        while m != 0 {
            let lane = (63 - m.leading_zeros()) / 4;
            if visit(context, suffix, lo + lane as usize, &mut best) {
                return best;
            }
            m &= !(0xf << (4 * lane));
        }
        top = lo;
    }
    tail_match(context, suffix, top, best)
}

/// Finds the latest occurrence of the longest matching suffix of `suffix`.
///
/// Matches end before the last byte, because nothing would follow them there.
fn longest_match(context: &[u8], suffix: &[u8]) -> Match {
    #[cfg(target_arch = "x86_64")]
    if suffix.len() >= MIN_SUFFIX && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { longest_avx2(context, suffix) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if suffix.len() >= MIN_SUFFIX && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON was detected above.
        return unsafe { longest_neon(context, suffix) };
    }
    tail_match(context, suffix, context.len(), (0, 0))
}

/// Returns the continuation after the latest occurrence of the longest suffix.
fn propose<'a>(context: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    let (best, end) = longest_match(context, &prefix[prefix.len() - prefix.len().min(MAX_SUFFIX)..]);
    if best == 0 {
        return None;
    }
    let rest = &context[end..];
    let mut len = rest.len().min(MAX_PROPOSAL);
    if let Some(line) = rest[..len].iter().position(|&b| b == b'\n') {
        len = line + 1;
    }
    // Do not end inside a UTF-8 sequence.
    while len > 0 && len < rest.len() && rest[len] & 0xc0 == 0x80 {
        len -= 1;
    }
    if len == rest.len() {
        len -= incomplete_tail(rest);
    }
    (len > 0).then(|| &rest[..len])
}

/// Returns how many trailing bytes of `b` start an unfinished UTF-8 sequence.
fn incomplete_tail(b: &[u8]) -> usize {
    let Some(back) = b.iter().rev().take(3).position(|&x| x & 0xc0 != 0x80) else { return 0 };
    let need = match b[b.len() - 1 - back] {
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 1,
    };
    if need > back + 1 {
        back + 1
    } else {
        0
    }
}

/// Proposes bytes likely to follow `prefix`, copied from `context`.
///
/// `out_len` receives the proposal length, also when the buffer is too small.
///
/// # Safety
/// Each non-null pointer must be valid for its stated length, `out_len` for one
/// write, and the outputs must not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_propose(
    context: *const u8,
    context_len: usize,
    prefix: *const u8,
    prefix_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() {
        return ERR_NULL_PTR;
    }
    // SAFETY: non-null and caller-guaranteed writable.
    unsafe { *out_len = 0 };
    if context.is_null() || prefix.is_null() || out_buf.is_null() {
        return ERR_NULL_PTR;
    }
    let limit = isize::MAX as usize;
    if context_len == 0 || prefix_len == 0 || context_len > limit || prefix_len > limit {
        return ERR_INVALID_LEN;
    }
    // SAFETY: both inputs are non-null, bounded and caller-guaranteed readable.
    let (context, prefix) =
        unsafe { (slice::from_raw_parts(context, context_len), slice::from_raw_parts(prefix, prefix_len)) };
    let Some(found) = propose(context, prefix) else { return NO_MATCH };
    // SAFETY: as above.
    unsafe { *out_len = found.len() };
    if found.len() > out_cap {
        return ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: `out_buf` holds `out_cap >= found.len()` bytes and does not overlap.
    unsafe { std::ptr::copy_nonoverlapping(found.as_ptr(), out_buf, found.len()) };
    OK
}

/// Writes a 200,000-bit mask allowing the byte tokens set in the input mask.
///
/// Assumes token id equals byte value below 256; every other token is disallowed.
///
/// # Safety
/// Each non-null pointer must be valid for its stated length, without overlap.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_vocab_mask(
    vocab_bits: *mut u8,
    vocab_bits_len: usize,
    allowed_ascii_mask: *const u8,
    mask_len: usize,
) -> i32 {
    if vocab_bits.is_null() || allowed_ascii_mask.is_null() {
        return ERR_NULL_PTR;
    }
    if mask_len != 16 && mask_len != 32 {
        return ERR_INVALID_LEN;
    }
    if vocab_bits_len < VOCAB_BYTES {
        return ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: the output holds at least `VOCAB_BYTES` and the input `mask_len`.
    unsafe {
        std::ptr::write_bytes(vocab_bits, 0, VOCAB_BYTES);
        std::ptr::copy_nonoverlapping(allowed_ascii_mask, vocab_bits, mask_len);
    }
    OK
}

/// Writes a `vocab_size`-bit mask allowing the tokens of the allowed bytes.
///
/// `byte_to_token_id` has 256 entries; `u32::MAX` marks a byte without a token.
/// An allowed byte mapped to `vocab_size` or above is rejected before any write.
///
/// # Safety
/// `byte_to_token_id` must be aligned and readable for 256 entries; the other
/// pointers must be valid for their stated lengths. The output must not overlap.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_vocab_mask_mapped(
    vocab_bits: *mut u8,
    vocab_bits_len: usize,
    vocab_size: usize,
    byte_to_token_id: *const u32,
    allowed_ascii_mask: *const u8,
    mask_len: usize,
) -> i32 {
    if vocab_bits.is_null() || byte_to_token_id.is_null() || allowed_ascii_mask.is_null() {
        return ERR_NULL_PTR;
    }
    let bytes = vocab_size.div_ceil(8);
    if (mask_len != 16 && mask_len != 32) || vocab_size == 0 || bytes > isize::MAX as usize {
        return ERR_INVALID_LEN;
    }
    if vocab_bits_len < bytes {
        return ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: both inputs are non-null and caller-guaranteed readable.
    let (table, allowed) =
        unsafe { (&*byte_to_token_id.cast::<[u32; 256]>(), slice::from_raw_parts(allowed_ascii_mask, mask_len)) };
    let ids = || {
        (0..mask_len * 8)
            .filter(|&b| allowed[b / 8] & (1 << (b % 8)) != 0)
            .map(|b| table[b])
            .filter(|&id| id != u32::MAX)
    };
    if ids().any(|id| id as usize >= vocab_size) {
        return ERR_INVALID_LEN;
    }
    // SAFETY: the output holds at least `bytes` and does not overlap the inputs.
    let bits = unsafe {
        std::ptr::write_bytes(vocab_bits, 0, bytes);
        slice::from_raw_parts_mut(vocab_bits, bytes)
    };
    for id in ids() {
        bits[id as usize / 8] |= 1 << (id % 8);
    }
    OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    fn draft(context: &[u8], prefix: &[u8], out: &mut [u8]) -> (i32, usize) {
        let mut len = 99;
        // SAFETY: pointers come from live slices.
        let status = unsafe {
            babelea_draft_propose(
                context.as_ptr(),
                context.len(),
                prefix.as_ptr(),
                prefix.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut len,
            )
        };
        (status, len)
    }

    #[test]
    fn drafts() {
        let mut out = [0u8; 80];
        let ctx = "fn main() {\n    let total = sum(items);\n}\n".as_bytes();
        let (status, len) = draft(ctx, b"xx let total", &mut out);
        assert_eq!((status, &out[..len]), (OK, &b" = sum(items);\n"[..]));
        assert_eq!(draft(ctx, b"zzz", &mut out), (NO_MATCH, 0));
        assert_eq!(draft(ctx, b"let total", &mut out[..2]), (ERR_BUFFER_TOO_SMALL, 15));
        assert_eq!(draft(b"", b"a", &mut out).0, ERR_INVALID_LEN);
        let long = "x= ".to_string() + &"あ".repeat(40);
        let (status, len) = draft(long.as_bytes(), b"x= ", &mut out);
        assert!(status == OK && std::str::from_utf8(&out[..len]).is_ok());
        // SAFETY: null arguments must be rejected before any access.
        unsafe {
            let mut n = 0;
            assert_eq!(babelea_draft_propose(null(), 1, null(), 1, null_mut(), 0, &mut n), ERR_NULL_PTR);
            assert_eq!(babelea_draft_propose(null(), 1, null(), 1, null_mut(), 0, null_mut()), ERR_NULL_PTR);
        }
    }

    #[test]
    fn drafts_never_end_inside_a_character() {
        for c in ["é", "あ", "😀"] {
            for cut in 1..c.len() {
                let context = [b"key: ab", &c.as_bytes()[..cut]].concat();
                assert_eq!(propose(&context, b"key: "), Some(&b"ab"[..]), "{c} {cut}");
                // Nothing is left when only the partial character follows.
                assert_eq!(propose(&context, b"key: ab"), None, "{c} {cut}");
            }
            let context = format!("key: {c}");
            assert_eq!(propose(context.as_bytes(), b"key: "), Some(c.as_bytes()));
        }
    }

    /// The straightforward per-length search that `propose` must agree with.
    fn longest_then_latest<'a>(context: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
        let longest = prefix.len().min(MAX_SUFFIX);
        let head = &context[..context.len().checked_sub(1)?];
        (longest.clamp(1, MIN_SUFFIX)..=longest).rev().find_map(|n| {
            let at = head.windows(n).rposition(|w| w == &prefix[prefix.len() - n..])?;
            Some(&context[at + n..])
        })
    }

    #[test]
    fn drafts_match_the_exhaustive_search() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as usize % n
        };
        for _ in 0..20_000 {
            let alphabet = &b"ab\n"[..1 + next(3)];
            let context: Vec<u8> = (0..next(200)).map(|_| alphabet[next(alphabet.len())]).collect();
            let prefix: Vec<u8> = (0..1 + next(80)).map(|_| alphabet[next(alphabet.len())]).collect();
            let want = longest_then_latest(&context, &prefix).map(|rest| {
                let len = rest.len().min(MAX_PROPOSAL);
                &rest[..rest[..len].iter().position(|&b| b == b'\n').map_or(len, |line| line + 1)]
            });
            assert_eq!(propose(&context, &prefix), want);
        }
    }

    #[test]
    fn extend_counts_equal_trailing_bytes() {
        let a: Vec<u8> = (0..70).collect();
        for len in 0..=a.len() {
            assert_eq!(extend(&a, &a[a.len() - len..]), len);
            for at in 0..len {
                let mut b = a[a.len() - len..].to_vec();
                b[at] ^= 0x80;
                assert_eq!(extend(&a, &b), len - 1 - at, "len {len} at {at}");
            }
        }
    }

    #[test]
    fn simd_matches_scalar_search() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as usize % n
        };
        let alphabets: [&[&str]; 4] =
            [&["a"], &["a", "a", "a", "a", "b"], &["a", "b", "c", "\n"], &["é", "あ", "😀", "a"]];
        for round in 0..6000 {
            let alphabet = alphabets[round % alphabets.len()];
            let mut text = |n: usize| -> Vec<u8> {
                let mut out: Vec<u8> = (0..n).flat_map(|_| alphabet[next(alphabet.len())].bytes()).collect();
                // May cut a character in half, as a byte-level caller can.
                out.truncate(n);
                out
            };
            let size = [40, 100, 4097][round % 3];
            let mut context = text(round * 7919 % size);
            let prefix = text(1 + round % MAX_SUFFIX);
            // Plant partial and whole suffixes, so deep matches occur in every alphabet.
            for i in 0..3 {
                let part = &prefix[prefix.len() - 1 - (round * 31 + i * 17) % prefix.len()..];
                if let Some(room) = context.len().checked_sub(part.len()) {
                    let at = (round * 131 + i * 977) % (room + 1);
                    context[at..at + part.len()].copy_from_slice(part);
                }
            }
            let got = longest_match(&context, &prefix);
            assert_eq!(got, tail_match(&context, &prefix, context.len(), (0, 0)), "round {round}");
            let want = longest_then_latest(&context, &prefix).map(|rest| context.len() - rest.len());
            assert_eq!((got.0 > 0).then_some(got.1), want, "round {round}");
        }
    }

    #[test]
    fn matches_at_every_lane_position() {
        for len in 3..=100 {
            for at in 0..len - 3 {
                let mut context = vec![b'.'; len];
                context[at..at + 3].copy_from_slice(b"key");
                assert_eq!(longest_match(&context, b"my key"), (3, at + 3), "len {len} at {at}");
            }
        }
    }

    #[test]
    fn drafts_stay_fast_on_repetitive_input() {
        // Every position nearly matches the longest suffix, the worst case for the scan.
        let context = vec![b'a'; 1 << 20];
        let mut prefix = [b'a'; MAX_SUFFIX];
        prefix[0] = b'b';
        assert_eq!(propose(&context, &prefix), Some(&b"a"[..]));
        prefix[MAX_SUFFIX - 1] = b'b';
        assert_eq!(propose(&context, &prefix), None);
    }

    #[test]
    fn vocab_mask() {
        let mut bits = vec![0xffu8; VOCAB_BYTES];
        let mut allowed = [0u8; 16];
        allowed[6] = 0b10;
        // SAFETY: pointers come from live buffers with exact lengths.
        unsafe {
            assert_eq!(babelea_dfa_vocab_mask(bits.as_mut_ptr(), bits.len(), allowed.as_ptr(), 16), OK);
            assert_eq!(babelea_dfa_vocab_mask(bits.as_mut_ptr(), 10, allowed.as_ptr(), 16), ERR_BUFFER_TOO_SMALL);
            assert_eq!(babelea_dfa_vocab_mask(bits.as_mut_ptr(), bits.len(), allowed.as_ptr(), 5), ERR_INVALID_LEN);
            assert_eq!(babelea_dfa_vocab_mask(null_mut(), 0, allowed.as_ptr(), 16), ERR_NULL_PTR);
        }
        assert_eq!(bits.iter().map(|b| b.count_ones()).sum::<u32>(), 1);
        assert_eq!(bits[6], 0b10);
    }

    fn mapped(bits: &mut [u8], vocab_size: usize, table: &[u32; 256], allowed: &[u8]) -> i32 {
        // SAFETY: pointers come from live buffers with exact lengths.
        unsafe {
            babelea_dfa_vocab_mask_mapped(
                bits.as_mut_ptr(),
                bits.len(),
                vocab_size,
                table.as_ptr(),
                allowed.as_ptr(),
                allowed.len(),
            )
        }
    }

    #[test]
    fn mapped_vocab_mask_uses_tokenizer_ids() {
        const O200K: usize = 200_019;
        let mut table = [u32::MAX; 256];
        // o200k_base ids of "1" and "2", and the last id of the vocabulary.
        (table[b'1' as usize], table[b'2' as usize], table[200]) = (16, 17, O200K as u32 - 1);
        let mut allowed = [0u8; 32];
        for b in [b'1', b'2', b'3', 200] {
            allowed[b as usize / 8] |= 1 << (b % 8);
        }
        let mut bits = vec![0xffu8; 25_004];
        assert_eq!(mapped(&mut bits, O200K, &table, &allowed), OK);
        let set: Vec<usize> = (0..25_003 * 8).filter(|i| bits[i / 8] & (1 << (i % 8)) != 0).collect();
        assert_eq!(set, [16, 17, O200K - 1]);
        // The byte past the mask is untouched.
        assert_eq!(bits[25_003], 0xff);

        assert_eq!(mapped(&mut bits[..25_002], O200K, &table, &allowed), ERR_BUFFER_TOO_SMALL);
        assert_eq!(mapped(&mut bits, 0, &table, &allowed), ERR_INVALID_LEN);
        assert_eq!(mapped(&mut bits, O200K, &table, &allowed[..5]), ERR_INVALID_LEN);
        bits.fill(0xaa);
        assert_eq!(mapped(&mut bits, 17, &table, &allowed), ERR_INVALID_LEN);
        assert!(bits.iter().all(|&b| b == 0xaa));
        // SAFETY: null arguments must be rejected before any access.
        unsafe {
            let status = babelea_dfa_vocab_mask_mapped(null_mut(), 0, 8, table.as_ptr(), allowed.as_ptr(), 16);
            assert_eq!(status, ERR_NULL_PTR);
            let status = babelea_dfa_vocab_mask_mapped(bits.as_mut_ptr(), 1, 8, null(), allowed.as_ptr(), 16);
            assert_eq!(status, ERR_NULL_PTR);
        }
    }
}
