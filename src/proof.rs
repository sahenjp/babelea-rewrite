//! SHA-256, page Merkle trees and `.bproof` evidence certificates.
//!
//! A certificate is unkeyed: it proves integrity only against a root or commitment the
//! verifier obtained from a trusted channel.
//!
//! Layout, little-endian: a 64-byte header (magic, manifest_gen u64, as_of_day i32,
//! flags u32, span_count u32, page_count u32, merkle_root), 16-byte spans (fact_id u64,
//! byte_start u32, byte_len u16, trust_tier u8, flags u8), a u32 proof count with one
//! (page u32, depth u8, depth * 32 bytes) per cited page, then SHA-256 of all that.

use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

pub const PAGE_BYTES: usize = 4096;
pub const MAGIC: [u8; 8] = *b"BPRF\x00\x01\x00\x00";
const HEADER: usize = 64;
const SPAN: usize = 16;
const FLAG_UNSAT_CHECKED: u32 = 1;
const MAX_SPANS: usize = 1 << 16;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

const IV: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

fn compress_scalar(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (word, c) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*c);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut v = *h;
    for i in 0..64 {
        let [a, b, c, d, e, f, g, hh] = v;
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let t1 = hh.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
        v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
    }
    for (x, y) in h.iter_mut().zip(v) {
        *x = x.wrapping_add(y);
    }
}

type Compress = fn(&mut [u32; 8], &[[u8; 64]]);

fn compress_blocks_scalar(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    blocks.iter().for_each(|b| compress_scalar(h, b));
}

/// Compresses two equally long block runs into two states.
type Compress2 = fn(&mut [[u32; 8]; 2], [&[[u8; 64]]; 2]);

/// Picks SHA instructions when this CPU has them.
fn compressor() -> Compress {
    static COMPRESS: OnceLock<Compress> = OnceLock::new();
    *COMPRESS.get_or_init(detect_compressor)
}

/// Returns the interleaved kernel, if this CPU has SHA instructions.
fn compressor2() -> Option<Compress2> {
    static COMPRESS2: OnceLock<Option<Compress2>> = OnceLock::new();
    *COMPRESS2.get_or_init(detect_compressor2)
}

fn detect_compressor2() -> Option<Compress2> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: this closure is only handed out after all three features were detected.
        return Some(|h, b| unsafe { compress2_shani(h, b) });
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("sha2") {
        // SAFETY: this closure is only handed out after SHA-2 was detected.
        return Some(|h, b| unsafe { compress2_armv8(h, b) });
    }
    None
}

fn detect_compressor() -> Compress {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: this closure is only handed out after all three features were detected.
        return |h, b| unsafe { compress_shani(h, b) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("sha2") {
        // SAFETY: this closure is only handed out after SHA-2 was detected.
        return |h, b| unsafe { compress_armv8(h, b) };
    }
    compress_blocks_scalar
}

/// Loads the state as ABEF and CDGH, the order the round instruction takes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,ssse3,sse4.1")]
fn load_state_shani(h: &[u32; 8]) -> [std::arch::x86_64::__m128i; 2] {
    use std::arch::x86_64::*;
    // SAFETY: `h` holds eight words, loaded as two unaligned halves.
    let (dcba, hgfe) = unsafe { (_mm_loadu_si128(h.as_ptr().cast()), _mm_loadu_si128(h.as_ptr().add(4).cast())) };
    let cdab = _mm_shuffle_epi32::<0xb1>(dcba);
    let efgh = _mm_shuffle_epi32::<0x1b>(hgfe);
    [_mm_alignr_epi8::<8>(cdab, efgh), _mm_blend_epi16::<0xf0>(efgh, cdab)]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,ssse3,sse4.1")]
fn store_state_shani(h: &mut [u32; 8], [abef, cdgh]: [std::arch::x86_64::__m128i; 2]) {
    use std::arch::x86_64::*;
    let feba = _mm_shuffle_epi32::<0x1b>(abef);
    let dchg = _mm_shuffle_epi32::<0xb1>(cdgh);
    // SAFETY: `h` holds eight words, stored as two unaligned halves.
    unsafe {
        _mm_storeu_si128(h.as_mut_ptr().cast(), _mm_blend_epi16::<0xf0>(feba, dchg));
        _mm_storeu_si128(h.as_mut_ptr().add(4).cast(), _mm_alignr_epi8::<8>(dchg, feba));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,ssse3,sse4.1")]
fn load_block_shani(block: &[u8; 64]) -> [std::arch::x86_64::__m128i; 4] {
    use std::arch::x86_64::*;
    // Reverses the bytes of each 32-bit word: message words are big-endian.
    let swap = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
    // SAFETY: offsets 0, 16, 32 and 48 each leave 16 bytes inside the block.
    std::array::from_fn(|i| unsafe { _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), swap) })
}

/// Returns schedule plus round constants for group `i < 16`; `w` is a ring of 16 words.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,ssse3,sse4.1")]
fn schedule_shani(w: &mut [std::arch::x86_64::__m128i; 4], i: usize) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    if i >= 4 {
        let [a, b, c, d] = [w[i % 4], w[(i + 1) % 4], w[(i + 2) % 4], w[(i + 3) % 4]];
        let sum = _mm_add_epi32(_mm_sha256msg1_epu32(a, b), _mm_alignr_epi8::<4>(d, c));
        w[i % 4] = _mm_sha256msg2_epu32(sum, d);
    }
    let k: &[u32] = &K[4 * i..4 * i + 4];
    // SAFETY: `k` holds four words.
    _mm_add_epi32(w[i % 4], unsafe { _mm_loadu_si128(k.as_ptr().cast()) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn compress_shani(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::*;
    let [mut abef, mut cdgh] = load_state_shani(h);
    for block in blocks {
        let (abef0, cdgh0) = (abef, cdgh);
        let mut w = load_block_shani(block);
        for i in 0..16 {
            let wk = schedule_shani(&mut w, i);
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0e>(wk));
        }
        abef = _mm_add_epi32(abef, abef0);
        cdgh = _mm_add_epi32(cdgh, cdgh0);
    }
    store_state_shani(h, [abef, cdgh]);
}

/// Runs two streams in lockstep, so one hides the round latency of the other.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn compress2_shani(h: &mut [[u32; 8]; 2], blocks: [&[[u8; 64]]; 2]) {
    use std::arch::x86_64::*;
    let [mut abef0, mut cdgh0] = load_state_shani(&h[0]);
    let [mut abef1, mut cdgh1] = load_state_shani(&h[1]);
    for (block0, block1) in blocks[0].iter().zip(blocks[1]) {
        let saved = [abef0, cdgh0, abef1, cdgh1];
        let (mut w0, mut w1) = (load_block_shani(block0), load_block_shani(block1));
        for i in 0..16 {
            let (wk0, wk1) = (schedule_shani(&mut w0, i), schedule_shani(&mut w1, i));
            cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, wk0);
            cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, wk1);
            abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, _mm_shuffle_epi32::<0x0e>(wk0));
            abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, _mm_shuffle_epi32::<0x0e>(wk1));
        }
        abef0 = _mm_add_epi32(abef0, saved[0]);
        cdgh0 = _mm_add_epi32(cdgh0, saved[1]);
        abef1 = _mm_add_epi32(abef1, saved[2]);
        cdgh1 = _mm_add_epi32(cdgh1, saved[3]);
    }
    store_state_shani(&mut h[0], [abef0, cdgh0]);
    store_state_shani(&mut h[1], [abef1, cdgh1]);
}

// Byte-reversing the message words is correct only on little-endian.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
#[target_feature(enable = "neon,sha2")]
fn load_block_armv8(block: &[u8; 64]) -> [std::arch::aarch64::uint32x4_t; 4] {
    use std::arch::aarch64::*;
    // SAFETY: offsets 0, 16, 32 and 48 each leave 16 bytes inside the block.
    std::array::from_fn(|i| unsafe { vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16 * i)))) })
}

/// Returns schedule plus round constants for group `i < 16`; `w` is a ring of 16 words.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
#[target_feature(enable = "neon,sha2")]
fn schedule_armv8(w: &mut [std::arch::aarch64::uint32x4_t; 4], i: usize) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;
    if i >= 4 {
        let [a, b, c, d] = [w[i % 4], w[(i + 1) % 4], w[(i + 2) % 4], w[(i + 3) % 4]];
        w[i % 4] = vsha256su1q_u32(vsha256su0q_u32(a, b), c, d);
    }
    let k: &[u32] = &K[4 * i..4 * i + 4];
    // SAFETY: `k` holds four words.
    vaddq_u32(w[i % 4], unsafe { vld1q_u32(k.as_ptr()) })
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon,sha2")]
unsafe fn compress_armv8(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::aarch64::*;
    // SAFETY: `h` holds eight words, loaded as two halves.
    let (mut abcd, mut efgh) = unsafe { (vld1q_u32(h.as_ptr()), vld1q_u32(h.as_ptr().add(4))) };
    for block in blocks {
        let (abcd0, efgh0) = (abcd, efgh);
        let mut w = load_block_armv8(block);
        for i in 0..16 {
            let wk = schedule_armv8(&mut w, i);
            let prev = abcd;
            abcd = vsha256hq_u32(abcd, efgh, wk);
            efgh = vsha256h2q_u32(efgh, prev, wk);
        }
        abcd = vaddq_u32(abcd, abcd0);
        efgh = vaddq_u32(efgh, efgh0);
    }
    // SAFETY: as for the loads.
    unsafe {
        vst1q_u32(h.as_mut_ptr(), abcd);
        vst1q_u32(h.as_mut_ptr().add(4), efgh);
    }
}

/// Runs two streams in lockstep, so one hides the round latency of the other.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon,sha2")]
unsafe fn compress2_armv8(h: &mut [[u32; 8]; 2], blocks: [&[[u8; 64]]; 2]) {
    use std::arch::aarch64::*;
    // SAFETY: each state holds eight words, loaded as two halves.
    let load = |h: &[u32; 8]| unsafe { (vld1q_u32(h.as_ptr()), vld1q_u32(h.as_ptr().add(4))) };
    let ((mut abcd0, mut efgh0), (mut abcd1, mut efgh1)) = (load(&h[0]), load(&h[1]));
    for (block0, block1) in blocks[0].iter().zip(blocks[1]) {
        let saved = [abcd0, efgh0, abcd1, efgh1];
        let (mut w0, mut w1) = (load_block_armv8(block0), load_block_armv8(block1));
        for i in 0..16 {
            let (wk0, wk1) = (schedule_armv8(&mut w0, i), schedule_armv8(&mut w1, i));
            let (prev0, prev1) = (abcd0, abcd1);
            abcd0 = vsha256hq_u32(abcd0, efgh0, wk0);
            abcd1 = vsha256hq_u32(abcd1, efgh1, wk1);
            efgh0 = vsha256h2q_u32(efgh0, prev0, wk0);
            efgh1 = vsha256h2q_u32(efgh1, prev1, wk1);
        }
        abcd0 = vaddq_u32(abcd0, saved[0]);
        efgh0 = vaddq_u32(efgh0, saved[1]);
        abcd1 = vaddq_u32(abcd1, saved[2]);
        efgh1 = vaddq_u32(efgh1, saved[3]);
    }
    for (h, (abcd, efgh)) in h.iter_mut().zip([(abcd0, efgh0), (abcd1, efgh1)]) {
        // SAFETY: as for the loads.
        unsafe {
            vst1q_u32(h.as_mut_ptr(), abcd);
            vst1q_u32(h.as_mut_ptr().add(4), efgh);
        }
    }
}

fn hash_parts(parts: &[&[u8]]) -> [u8; 32] {
    hash_parts_with(compressor(), parts)
}

fn hash_parts_with(compress: Compress, parts: &[&[u8]]) -> [u8; 32] {
    let mut h = IV;
    let (mut block, mut fill, mut total) = ([0u8; 64], 0, 0u64);
    for part in parts {
        total += part.len() as u64;
        let mut p = *part;
        while !p.is_empty() {
            if fill == 0 {
                // Whole blocks are compressed in place, without buffering.
                let (blocks, rest) = p.as_chunks::<64>();
                compress(&mut h, blocks);
                p = rest;
            }
            let n = p.len().min(64 - fill);
            block[fill..fill + n].copy_from_slice(&p[..n]);
            (fill, p) = (fill + n, &p[n..]);
            if fill == 64 {
                compress(&mut h, std::slice::from_ref(&block));
                fill = 0;
            }
        }
    }
    block[fill] = 0x80;
    block[fill + 1..].fill(0);
    if fill >= 56 {
        compress(&mut h, std::slice::from_ref(&block));
        block.fill(0);
    }
    block[56..].copy_from_slice(&(total * 8).to_be_bytes());
    compress(&mut h, std::slice::from_ref(&block));
    digest_of(h)
}

fn digest_of(h: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (c, x) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        c.copy_from_slice(&x.to_be_bytes());
    }
    out
}

/// Hashes `tag || m[i]` for both messages.
fn hash_pair(tag: u8, m: [&[u8]; 2]) -> [[u8; 32]; 2] {
    match compressor2() {
        // Lockstep needs equal block counts, and a full first block.
        Some(f) if m[0].len() == m[1].len() && m[0].len() >= 63 => hash_pair_with(f, tag, m),
        _ => m.map(|m| hash_parts(&[&[tag], m])),
    }
}

/// Requires `m[0].len() == m[1].len() >= 63`.
fn hash_pair_with(compress: Compress2, tag: u8, m: [&[u8]; 2]) -> [[u8; 32]; 2] {
    let len = m[0].len();
    assert!(len >= 63 && m[1].len() == len);
    let mut h = [IV; 2];
    let first = m.map(|m| {
        let mut block = [0u8; 64];
        block[0] = tag;
        block[1..].copy_from_slice(&m[..63]);
        block
    });
    compress(&mut h, [std::slice::from_ref(&first[0]), std::slice::from_ref(&first[1])]);
    let split = m.map(|m| m[63..].as_chunks::<64>());
    compress(&mut h, [split[0].0, split[1].0]);
    let fill = split[0].1.len();
    let count = if fill < 56 { 1 } else { 2 };
    let tail = split.map(|(_, rest)| {
        let mut blocks = [[0u8; 64]; 2];
        let bytes = blocks.as_flattened_mut();
        bytes[..fill].copy_from_slice(rest);
        bytes[fill] = 0x80;
        bytes[64 * count - 8..64 * count].copy_from_slice(&((len as u64 + 1) * 8).to_be_bytes());
        blocks
    });
    compress(&mut h, [&tail[0][..count], &tail[1][..count]]);
    h.map(digest_of)
}

/// Computes the FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    hash_parts(&[data])
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[usize::from(b >> 4)] as char);
        out.push(DIGITS[usize::from(b & 15)] as char);
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex(&sha256(data))
}

/// Parses exactly 64 hex digits.
pub fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (o, p) in out.iter_mut().zip(b.as_chunks::<2>().0) {
        *o = ((p[0] as char).to_digit(16)? * 16 + (p[1] as char).to_digit(16)?) as u8;
    }
    Some(out)
}

/// Tree levels, leaves first; an odd last node is carried up unchanged.
fn levels(bsrc: &[u8]) -> Vec<Vec<[u8; 32]>> {
    let mut leaves = Vec::with_capacity(bsrc.len().div_ceil(PAGE_BYTES).max(1));
    for two in bsrc.chunks(2 * PAGE_BYTES) {
        match two.split_at_checked(PAGE_BYTES) {
            Some((a, b)) if !b.is_empty() => leaves.extend(hash_pair(0, [a, b])),
            _ => leaves.push(hash_parts(&[&[0], two])),
        }
    }
    if bsrc.is_empty() {
        leaves.push(hash_parts(&[&[0]]));
    }
    let mut out = vec![leaves];
    while out[out.len() - 1].len() > 1 {
        let level = &out[out.len() - 1];
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for four in level.chunks(4) {
            if four.len() == 4 {
                let (a, b) = four.split_at(2);
                next.extend(hash_pair(1, [a.as_flattened(), b.as_flattened()]));
            } else {
                next.extend(four.chunks(2).map(|p| match p {
                    [a, b] => hash_parts(&[&[1], a, b]),
                    _ => p[0],
                }));
            }
        }
        out.push(next);
    }
    out
}

/// Commits to the page count, so a subtree cannot pose as a page of a smaller tree.
fn bind_root(pages: u32, tree_root: &[u8; 32]) -> [u8; 32] {
    hash_parts(&[&[2], &pages.to_le_bytes(), tree_root])
}

fn root_of(levels: &[Vec<[u8; 32]>]) -> ([u8; 32], u32) {
    let pages = levels[0].len() as u32;
    (bind_root(pages, &levels[levels.len() - 1][0]), pages)
}

/// Returns the root and page count of `bsrc`.
pub fn merkle_root(bsrc: &[u8]) -> ([u8; 32], u32) {
    root_of(&levels(bsrc))
}

fn path(levels: &[Vec<[u8; 32]>], mut index: usize) -> Vec<[u8; 32]> {
    let mut out = vec![];
    for level in &levels[..levels.len() - 1] {
        if let Some(sibling) = level.get(index ^ 1) {
            out.push(*sibling);
        }
        index /= 2;
    }
    out
}

/// Returns the sibling hashes proving page `index`.
pub fn merkle_proof(bsrc: &[u8], index: u32) -> Option<Vec<[u8; 32]>> {
    let l = levels(bsrc);
    ((index as usize) < l[0].len()).then(|| path(&l, index as usize))
}

/// Checks that `page` is page `index` of a `pages`-page tree with `root`.
pub fn verify_inclusion(root: &[u8; 32], page: &[u8], index: u32, pages: u32, proof: &[[u8; 32]]) -> bool {
    let (mut index, mut width) = (index, pages);
    if index >= width {
        return false;
    }
    let mut hash = hash_parts(&[&[0], page]);
    let mut siblings = proof.iter();
    while width > 1 {
        if index ^ 1 < width {
            let Some(s) = siblings.next() else { return false };
            hash = if index & 1 == 0 { hash_parts(&[&[1], &hash, s]) } else { hash_parts(&[&[1], s, &hash]) };
        }
        index /= 2;
        width = width.div_ceil(2);
    }
    siblings.next().is_none() && bind_root(pages, &hash) == *root
}

/// One cited byte range of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofSpan {
    pub fact_id: u64,
    pub byte_start: u32,
    pub byte_len: u16,
    /// Higher is more trusted.
    pub trust_tier: u8,
    pub flags: u8,
}

impl ProofSpan {
    fn in_bounds(&self, len: usize) -> bool {
        self.byte_len > 0 && self.byte_start as u64 + self.byte_len as u64 <= len as u64
    }
}

/// Pages touched by non-empty, in-bounds spans.
fn pages_of(spans: &[ProofSpan]) -> BTreeSet<u32> {
    spans
        .iter()
        .flat_map(|s| {
            let start = s.byte_start as u64;
            let last = start + s.byte_len as u64 - 1;
            (start / PAGE_BYTES as u64) as u32..=(last / PAGE_BYTES as u64) as u32
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
pub struct IssueProofRequest {
    pub spans: Vec<ProofSpan>,
    pub manifest_gen: u64,
    pub as_of_day: i32,
    /// Caller asserts the cited facts passed a consistency check.
    pub unsat_checked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssuedProof {
    pub cert: Vec<u8>,
    pub merkle_root: [u8; 32],
    pub commitment: [u8; 32],
    pub page_count: u32,
}

/// Certifies the cited ranges of `bsrc`.
pub fn issue_proof(bsrc: &[u8], req: &IssueProofRequest) -> Result<IssuedProof, String> {
    if req.spans.len() > MAX_SPANS {
        return Err(format!("more than {MAX_SPANS} spans"));
    }
    if let Some(s) = req.spans.iter().find(|s| !s.in_bounds(bsrc.len())) {
        return Err(format!("fact {} cites an empty or out-of-bounds range", s.fact_id));
    }
    let tree = levels(bsrc);
    let (root, page_count) = root_of(&tree);
    let mut c = MAGIC.to_vec();
    c.extend(req.manifest_gen.to_le_bytes());
    c.extend(req.as_of_day.to_le_bytes());
    c.extend(if req.unsat_checked { FLAG_UNSAT_CHECKED } else { 0 }.to_le_bytes());
    c.extend((req.spans.len() as u32).to_le_bytes());
    c.extend(page_count.to_le_bytes());
    c.extend(root);
    for s in &req.spans {
        c.extend(s.fact_id.to_le_bytes());
        c.extend(s.byte_start.to_le_bytes());
        c.extend(s.byte_len.to_le_bytes());
        c.extend([s.trust_tier, s.flags]);
    }
    let pages = pages_of(&req.spans);
    c.extend((pages.len() as u32).to_le_bytes());
    for p in pages {
        let proof = path(&tree, p as usize);
        c.extend(p.to_le_bytes());
        c.push(proof.len() as u8);
        proof.iter().for_each(|h| c.extend(h));
    }
    let commitment = sha256(&c);
    c.extend(commitment);
    Ok(IssuedProof { cert: c, merkle_root: root, commitment, page_count })
}

#[derive(Clone, Debug, Default)]
pub struct VerifyProofRequest {
    pub expected_merkle_root: Option<[u8; 32]>,
    pub expected_commitment: Option<[u8; 32]>,
    pub manifest_gen: Option<u64>,
    pub as_of_day: Option<i32>,
    pub min_trust_tier: u8,
    pub require_unsat_checked: bool,
    pub revoked_fact_ids: Vec<u64>,
    /// Current `(fact_id, tier)`; a demotion overrides the certified tier.
    /// The lowest tier wins among duplicates.
    pub live_trust_tiers: Vec<(u64, u8)>,
    /// Checks only cited pages, leaving the rest of `bsrc` unverified.
    pub cited_pages_only: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyProofResult {
    pub valid: bool,
    pub failure_code: Option<String>,
    pub verified_spans: Vec<ProofSpan>,
    pub elapsed_ns: u64,
    pub within_100us_sla: bool,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let (head, tail) = self.0.split_at_checked(n).ok_or("TRUNCATED")?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], &'static str> {
        self.take(N)?.try_into().map_err(|_| "TRUNCATED")
    }
}

fn check(cert: &[u8], bsrc: &[u8], req: &VerifyProofRequest) -> Result<Vec<ProofSpan>, &'static str> {
    if cert.len() < HEADER + 4 + 32 {
        return Err("TRUNCATED");
    }
    if cert[..8] != MAGIC {
        return Err("BAD_MAGIC");
    }
    let (body, tail) = cert.split_at(cert.len() - 32);
    let commitment = sha256(body);
    if tail != commitment {
        return Err("COMMITMENT_MISMATCH");
    }
    if req.expected_commitment.is_some_and(|c| c != commitment) {
        return Err("UNEXPECTED_COMMITMENT");
    }
    let mut r = Reader(&body[8..]);
    let manifest_gen = u64::from_le_bytes(r.array()?);
    let as_of_day = i32::from_le_bytes(r.array()?);
    let flags = u32::from_le_bytes(r.array()?);
    let span_count = u32::from_le_bytes(r.array()?) as usize;
    let page_count = u32::from_le_bytes(r.array()?);
    let root: [u8; 32] = r.array()?;
    if span_count > MAX_SPANS || span_count * SPAN > r.0.len() {
        return Err("BAD_BOUNDS");
    }
    if req.expected_merkle_root.is_some_and(|e| e != root) {
        return Err("UNEXPECTED_ROOT");
    }
    if req.manifest_gen.is_some_and(|g| g != manifest_gen) {
        return Err("MANIFEST_GEN_MISMATCH");
    }
    if req.as_of_day.is_some_and(|d| d != as_of_day) {
        return Err("AS_OF_MISMATCH");
    }
    if req.require_unsat_checked && flags & FLAG_UNSAT_CHECKED == 0 {
        return Err("UNSAT_NOT_CHECKED");
    }
    let revoked: BTreeSet<u64> = req.revoked_fact_ids.iter().copied().collect();
    let mut live: HashMap<u64, u8> = HashMap::new();
    for &(id, tier) in &req.live_trust_tiers {
        live.entry(id).and_modify(|t| *t = (*t).min(tier)).or_insert(tier);
    }
    let mut spans = Vec::with_capacity(span_count);
    for _ in 0..span_count {
        let s = ProofSpan {
            fact_id: u64::from_le_bytes(r.array()?),
            byte_start: u32::from_le_bytes(r.array()?),
            byte_len: u16::from_le_bytes(r.array()?),
            trust_tier: r.array::<1>()?[0],
            flags: r.array::<1>()?[0],
        };
        if !s.in_bounds(bsrc.len()) {
            return Err("SPAN_OUT_OF_BOUNDS");
        }
        if revoked.contains(&s.fact_id) {
            return Err("FACT_REVOKED");
        }
        if live.get(&s.fact_id).map_or(s.trust_tier, |&t| t.min(s.trust_tier)) < req.min_trust_tier {
            return Err("TRUST_TOO_LOW");
        }
        spans.push(s);
    }
    if bsrc.len().div_ceil(PAGE_BYTES).max(1) != page_count as usize {
        return Err("PAGE_COUNT_MISMATCH");
    }
    // A full check builds the tree once and reuses it for every inclusion proof.
    let tree = (!req.cited_pages_only).then(|| levels(bsrc));
    if tree.as_ref().is_some_and(|t| root_of(t).0 != root) {
        return Err("ROOT_MISMATCH");
    }
    let pages = pages_of(&spans);
    if u32::from_le_bytes(r.array()?) as usize != pages.len() {
        return Err("BAD_PROOF_SET");
    }
    for p in pages {
        if u32::from_le_bytes(r.array()?) != p {
            return Err("BAD_PROOF_SET");
        }
        let depth = r.array::<1>()?[0] as usize;
        let proof = r.take(depth * 32)?.as_chunks::<32>().0;
        let included = match &tree {
            // The tree matches `root`, so only its own sibling path can prove the page.
            Some(t) => path(t, p as usize) == proof,
            None => {
                let start = p as usize * PAGE_BYTES;
                let page = &bsrc[start..bsrc.len().min(start + PAGE_BYTES)];
                verify_inclusion(&root, page, p, page_count, proof)
            }
        };
        if !included {
            return Err("INCLUSION_FAILED");
        }
    }
    if !r.0.is_empty() {
        return Err("TRAILING_BYTES");
    }
    Ok(spans)
}

/// Verifies a certificate against `bsrc` and the caller's expectations.
pub fn verify_proof(cert_bytes: &[u8], bsrc: &[u8], req: &VerifyProofRequest) -> VerifyProofResult {
    let start = crate::sys::monotonic_ns();
    let outcome = check(cert_bytes, bsrc, req);
    let elapsed = start.zip(crate::sys::monotonic_ns()).map(|(a, b)| b.saturating_sub(a));
    // Without a clock the SLA is unmeasured, so it is not claimed.
    let mut out = VerifyProofResult {
        elapsed_ns: elapsed.unwrap_or(0),
        within_100us_sla: elapsed.is_some_and(|ns| ns <= 100_000),
        ..Default::default()
    };
    match outcome {
        Ok(spans) => (out.valid, out.verified_spans) = (true, spans),
        Err(code) => out.failure_code = Some(code.into()),
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct SigmaDimension {
    pub name: &'static str,
    pub passed: u32,
    pub total: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SigmaBenchReport {
    pub seed: u64,
    /// Share of passed checks, in `0.0..=1.0`.
    pub overall_score: f64,
    pub all_passed: bool,
    pub dimensions: Vec<SigmaDimension>,
    /// Depends only on the seed.
    pub markdown_table: String,
    /// Mean wall-clock verify latency; varies between runs.
    pub mean_verify_ns: u64,
}

/// Runs a seeded smoke suite over the proof, retrieval, solver and FFI paths.
pub fn sigma_bench(seed: u64) -> SigmaBenchReport {
    use crate::spanmdl::{SpanIndex, SpanQuery, SpanRecord, Verdict};
    use crate::whatif::{what_if_evaluate, AtomKind, WhatIfFact};
    const ROUNDS: u32 = 8;
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut dims: Vec<SigmaDimension> = ["proof", "span_retrieval", "what_if", "draft", "dfa"]
        .map(|name| SigmaDimension { name, passed: 0, total: 0 })
        .into();
    let mut record = |d: usize, ok: bool| {
        dims[d].total += 1;
        dims[d].passed += ok as u32;
    };
    let mut verify_ns = 0;
    for _ in 0..ROUNDS {
        let port = 1000 + next() % 60000;
        let text = format!("The service port is {port}. Backups run nightly.");
        let span = ProofSpan { fact_id: next(), byte_start: 0, byte_len: text.len() as u16, trust_tier: 2, flags: 0 };
        let req = IssueProofRequest { spans: vec![span], ..Default::default() };
        if let Ok(p) = issue_proof(text.as_bytes(), &req) {
            let v = VerifyProofRequest { expected_merkle_root: Some(p.merkle_root), ..Default::default() };
            let good = verify_proof(&p.cert, text.as_bytes(), &v);
            verify_ns += good.elapsed_ns;
            record(0, good.valid);
            let mut bad = text.clone().into_bytes();
            let at = next() as usize % bad.len();
            bad[at] ^= 1;
            record(0, !verify_proof(&p.cert, &bad, &v).valid);
        } else {
            record(0, false);
        }

        let index: SpanIndex = [SpanRecord::new("a", text.as_str())].into_iter().collect();
        let pack = index.search(&SpanQuery::new("What is the service port?", 64));
        record(1, pack.spans.iter().any(|s| s.text.contains(&port.to_string())));
        let miss = index.search(&SpanQuery::new(format!("Where is host_{}x?", next() % 1_000_000_000), 64));
        record(1, miss.coverage.verdict == Verdict::Abstain);

        let eq = |id: u64, v: u64| WhatIfFact {
            id,
            atom: AtomKind::Equality { slot: "port".into(), value: v.to_string(), label: id.to_string() },
        };
        record(2, what_if_evaluate(&[eq(1, port)], &[eq(2, port)]).combined.sat);
        record(2, !what_if_evaluate(&[eq(1, port)], &[eq(2, port + 1)]).combined.sat);

        let (context, prefix) = (text.as_bytes(), b"port is ");
        let mut buf = [0u8; 128];
        let mut len = 0;
        // SAFETY: every pointer and length describes a live local buffer.
        let status = unsafe {
            crate::ffi::babelea_draft_propose(
                context.as_ptr(),
                context.len(),
                prefix.as_ptr(),
                prefix.len(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut len,
            )
        };
        record(3, status == 0 && buf[..len.min(buf.len())].starts_with(port.to_string().as_bytes()));

        let mut bits = vec![0u8; crate::ffi::VOCAB_BYTES];
        let mut allowed = [0u8; 16];
        let byte = (next() % 128) as usize;
        allowed[byte / 8] |= 1 << (byte % 8);
        // SAFETY: both buffers are live and their lengths are exact.
        let status = unsafe {
            crate::ffi::babelea_dfa_vocab_mask(bits.as_mut_ptr(), bits.len(), allowed.as_ptr(), allowed.len())
        };
        record(4, status == 0 && bits.iter().map(|b| b.count_ones()).sum::<u32>() == 1);
    }
    let (passed, total) = dims.iter().fold((0, 0), |a, d| (a.0 + d.passed, a.1 + d.total));
    let mut table = String::from("| dimension | passed | total |\n|---|---|---|\n");
    for d in &dims {
        table.push_str(&format!("| {} | {} | {} |\n", d.name, d.passed, d.total));
    }
    SigmaBenchReport {
        seed,
        overall_score: passed as f64 / total.max(1) as f64,
        all_passed: passed == total,
        dimensions: dims,
        markdown_table: table,
        mean_verify_ns: verify_ns / ROUNDS as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_vectors() {
        for (input, digest) in [
            (&b""[..], "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ] {
            assert_eq!(sha256_hex(input), digest);
        }
        let million = vec![b'a'; 1_000_000];
        assert_eq!(sha256_hex(&million), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        assert_eq!(parse_hex32(&sha256_hex(b"abc")), Some(sha256(b"abc")));
        assert_eq!(parse_hex32("zz"), None);
    }

    #[test]
    fn hardware_and_scalar_digests_agree() {
        let scalar = |parts: &[&[u8]]| hash_parts_with(compress_blocks_scalar, parts);
        let data: Vec<u8> = (0..65_537u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for n in (0..=200).chain([4095, 4096, 4097, 65_535, 65_536]) {
            // The offset start exercises unaligned block loads.
            for d in [&data[..n], &data[1..n + 1]] {
                assert_eq!(sha256(d), scalar(&[d]), "len {n}");
            }
        }
        for (a, b) in [(0, 0), (1, 63), (1, 64), (33, 200), (64, 64), (65, 4096), (63, 1)] {
            let joined = [&data[..a], &data[a..a + b]].concat();
            assert_eq!(hash_parts(&[&data[..a], &data[a..a + b]]), sha256(&joined), "{a}+{b}");
            assert_eq!(scalar(&[&data[..a], &data[a..a + b]]), sha256(&joined), "{a}+{b}");
        }
        assert_eq!(scalar(&[b"abc"]), sha256(b"abc"));
    }

    fn scalar_hash(parts: &[&[u8]]) -> [u8; 32] {
        hash_parts_with(compress_blocks_scalar, parts)
    }

    fn test_bytes(n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect()
    }

    #[test]
    fn paired_hashes_match_scalar() {
        let data = test_bytes(2 * 65_536 + 1);
        for n in (0..=200).chain([4095, 4096, 4097, 8192, 12_288, 16_384, 65_536]) {
            // Distinct, unaligned messages catch swapped lanes and aligned-load assumptions.
            let m = [&data[..n], &data[65_537..65_537 + n]];
            for tag in [0, 1, 0xff] {
                let want = m.map(|m| scalar_hash(&[&[tag], m]));
                assert_eq!(hash_pair(tag, m), want, "len {n} tag {tag}");
            }
        }
        let uneven = [&data[..100], &data[..4096]];
        assert_eq!(hash_pair(0, uneven), uneven.map(|m| scalar_hash(&[&[0], m])));
    }

    /// `levels` without pairing or hardware.
    fn scalar_levels(src: &[u8]) -> Vec<Vec<[u8; 32]>> {
        let leaf = |p: &[u8]| scalar_hash(&[&[0], p]);
        let mut out = vec![if src.is_empty() { vec![leaf(&[])] } else { src.chunks(PAGE_BYTES).map(leaf).collect() }];
        while out[out.len() - 1].len() > 1 {
            let next = out[out.len() - 1]
                .chunks(2)
                .map(|p| if p.len() == 2 { scalar_hash(&[&[1], &p[0], &p[1]]) } else { p[0] })
                .collect();
            out.push(next);
        }
        out
    }

    #[test]
    fn trees_match_scalar() {
        let data = test_bytes(20 * PAGE_BYTES + 1);
        let pages = (1..=20).flat_map(|p| [p * PAGE_BYTES - 1, p * PAGE_BYTES, p * PAGE_BYTES + 1]);
        for n in [0, 1, 63, 64, 65_536].into_iter().chain(pages.filter(|&n| n <= data.len())) {
            let want = scalar_levels(&data[..n]);
            assert_eq!(levels(&data[..n]), want, "len {n}");
            let pages = want[0].len() as u32;
            let root = scalar_hash(&[&[2], &pages.to_le_bytes(), &want[want.len() - 1][0]]);
            assert_eq!(merkle_root(&data[..n]), (root, pages), "len {n}");
        }
    }

    /// Recomputes the commitment after tampering, so that the inclusion check is reached.
    fn reseal(mut body: Vec<u8>) -> Vec<u8> {
        let commitment = sha256(&body);
        body.extend(commitment);
        body
    }

    #[test]
    fn corrupted_inclusion_proofs_are_rejected() {
        for pages in [1usize, 2, 3, 5, 7, 8] {
            let src = test_bytes(pages * PAGE_BYTES - 7);
            for page in 0..pages {
                let start = (page * PAGE_BYTES) as u32;
                let span = ProofSpan { fact_id: 1, byte_start: start, byte_len: 8, trust_tier: 2, flags: 0 };
                let p = issue_proof(&src, &IssueProofRequest { spans: vec![span], ..Default::default() }).unwrap();
                let body = &p.cert[..p.cert.len() - 32];
                // Header, one span, proof count and page index precede the depth byte.
                let depth_at = HEADER + SPAN + 8;
                let depth = body[depth_at];
                let mut bad = vec![];
                for at in (depth_at + 1..body.len()).step_by(32) {
                    let mut b = body.to_vec();
                    b[at] ^= 1;
                    bad.push(b);
                }
                let mut longer = body.to_vec();
                longer[depth_at] = depth + 1;
                longer.extend([0; 32]);
                bad.push(longer);
                if depth > 0 {
                    let mut shorter = body[..body.len() - 32].to_vec();
                    shorter[depth_at] = depth - 1;
                    bad.push(shorter);
                }
                for cited_pages_only in [false, true] {
                    let req = VerifyProofRequest { cited_pages_only, ..Default::default() };
                    assert!(verify_proof(&p.cert, &src, &req).valid, "{pages} pages, page {page}");
                    for b in &bad {
                        let got = verify_proof(&reseal(b.clone()), &src, &req);
                        assert_eq!(got.failure_code.as_deref(), Some("INCLUSION_FAILED"), "{pages} pages, {page}");
                    }
                }
            }
        }
    }

    #[test]
    fn inclusion_proofs() {
        for pages in 1..10u32 {
            let src: Vec<u8> = (0..pages as usize * PAGE_BYTES - 7).map(|i| (i / 13) as u8).collect();
            let (root, n) = merkle_root(&src);
            assert_eq!(n, pages);
            for (i, page) in src.chunks(PAGE_BYTES).enumerate() {
                let proof = merkle_proof(&src, i as u32).unwrap();
                assert!(verify_inclusion(&root, page, i as u32, n, &proof));
                assert!(!verify_inclusion(&root, b"x", i as u32, n, &proof));
            }
        }
    }

    #[test]
    fn certificates() {
        let src = vec![b'q'; 3 * PAGE_BYTES + 5];
        let span = ProofSpan { fact_id: 42, byte_start: 4090, byte_len: 20, trust_tier: 2, flags: 0 };
        let p = issue_proof(&src, &IssueProofRequest { spans: vec![span], ..Default::default() }).unwrap();
        let ok = VerifyProofRequest { expected_commitment: Some(p.commitment), ..Default::default() };
        let r = verify_proof(&p.cert, &src, &ok);
        assert!(r.valid, "{r:?}");
        assert_eq!(r.verified_spans, [span]);
        let code =
            |cert: &[u8], src: &[u8], req: &VerifyProofRequest| verify_proof(cert, src, req).failure_code.unwrap();
        let mut bad = src.clone();
        bad[src.len() - 1] = 0;
        assert_eq!(code(&p.cert, &bad, &ok), "ROOT_MISMATCH");
        for i in 0..p.cert.len() {
            let mut cert = p.cert.clone();
            cert[i] ^= 1;
            assert!(!verify_proof(&cert, &src, &Default::default()).valid, "byte {i}");
        }
        for n in 0..p.cert.len() {
            assert!(!verify_proof(&p.cert[..n], &src, &Default::default()).valid);
        }
        let revoked = VerifyProofRequest { revoked_fact_ids: vec![42], ..Default::default() };
        assert_eq!(code(&p.cert, &src, &revoked), "FACT_REVOKED");
        let strict = VerifyProofRequest { min_trust_tier: 3, ..Default::default() };
        assert_eq!(code(&p.cert, &src, &strict), "TRUST_TOO_LOW");
        let demoted = VerifyProofRequest { min_trust_tier: 2, live_trust_tiers: vec![(42, 1)], ..Default::default() };
        assert_eq!(code(&p.cert, &src, &demoted), "TRUST_TOO_LOW");
    }

    #[test]
    fn page_count_is_bound_into_the_root() {
        let src: Vec<u8> = (0..3 * PAGE_BYTES).map(|i| (i / PAGE_BYTES) as u8 + 1).collect();
        let (root, pages) = merkle_root(&src);
        let tree = levels(&src);
        let (left, third) = (tree[1][0], &src[2 * PAGE_BYTES..]);
        assert!(verify_inclusion(&root, third, 2, pages, &[left]));
        assert!(!verify_inclusion(&root, third, 1, 2, &[left]));

        // Present page 3 of 3 as page 2 of 2 under the genuine root.
        let forged = [&src[..PAGE_BYTES], third].concat();
        let span = ProofSpan { fact_id: 1, byte_start: PAGE_BYTES as u32, byte_len: 8, trust_tier: 2, flags: 0 };
        let p = issue_proof(&forged, &IssueProofRequest { spans: vec![span], ..Default::default() }).unwrap();
        let mut cert = p.cert[..p.cert.len() - 32].to_vec();
        cert[32..HEADER].copy_from_slice(&root);
        let sibling = cert.len() - 32;
        cert[sibling..].copy_from_slice(&left);
        let commitment = sha256(&cert);
        cert.extend(commitment);
        let req = VerifyProofRequest { expected_merkle_root: Some(root), cited_pages_only: true, ..Default::default() };
        assert_eq!(verify_proof(&cert, &forged, &req).failure_code.as_deref(), Some("INCLUSION_FAILED"));
    }

    #[test]
    fn duplicate_live_tiers_keep_the_lowest() {
        let span = ProofSpan { fact_id: 7, byte_start: 0, byte_len: 3, trust_tier: 3, flags: 0 };
        let p = issue_proof(b"abc", &IssueProofRequest { spans: vec![span], ..Default::default() }).unwrap();
        for live in [vec![(7, 1), (7, 3)], vec![(7, 3), (7, 1)]] {
            let req = VerifyProofRequest { min_trust_tier: 2, live_trust_tiers: live, ..Default::default() };
            assert_eq!(verify_proof(&p.cert, b"abc", &req).failure_code.as_deref(), Some("TRUST_TOO_LOW"));
        }
    }

    #[test]
    fn sigma_bench_is_deterministic() {
        let (a, b) = (sigma_bench(7), sigma_bench(7));
        assert!(a.all_passed, "{}", a.markdown_table);
        assert_eq!((a.markdown_table, a.overall_score), (b.markdown_table, b.overall_score));
    }
}
