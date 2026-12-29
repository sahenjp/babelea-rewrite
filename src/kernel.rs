//! Score accumulator and the SIMD scan kernel.

use crate::index::Segment;
use std::ops::Range;

/// Slots per chunk; posting lists store `u16` offsets inside one chunk.
pub const CHUNK: usize = 1 << 16;
/// Zeroed lanes kept on each side of an accumulator so the scan may overrun.
const PAD: usize = 32;

/// Every backend has a portable fallback, so any CPU is accepted.
pub fn require_cpu() {}

/// Lanes scanned per vector step.
const STEP: usize = 16;
/// Slots per dirty-tracking block; 64 blocks fill one `CHUNK` (one `u64` mask).
const BLOCK_SHIFT: usize = 10;
const BLOCK: usize = 1 << BLOCK_SHIFT;

/// Scan parameters shared by all backends.
#[derive(Clone, Copy)]
struct Smooth {
    w1: u16,
    w2: u16,
    theta: u16,
}

/// Scans `len` lanes; `win[i + 2]` is lane `i`, padded to whole vector steps.
type Scan = fn(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>);

#[derive(Clone, Copy)]
struct Dispatch {
    smooth: Scan,
    flat: Scan,
    add_capped: fn(&mut [u16], &mut [u16], u16),
}

fn dispatch() -> &'static Dispatch {
    static DISPATCH: std::sync::OnceLock<Dispatch> = std::sync::OnceLock::new();
    DISPATCH.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt") {
            return Dispatch {
                // SAFETY: AVX2 and POPCNT were detected above.
                smooth: |w, n, k, o| unsafe { scan_avx2(w, n, k, o) },
                // SAFETY: AVX2 and POPCNT were detected above.
                flat: |w, n, k, o| unsafe { scan_avx2_flat(w, n, k, o) },
                // SAFETY: AVX2 was detected above.
                add_capped: |d, s, c| unsafe { add_capped_avx2(d, s, c) },
            };
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Dispatch {
                // SAFETY: NEON was detected above.
                smooth: |w, n, k, o| unsafe { scan_neon(w, n, k, o) },
                // SAFETY: NEON was detected above.
                flat: |w, n, k, o| unsafe { scan_neon_flat(w, n, k, o) },
                // SAFETY: NEON was detected above.
                add_capped: |d, s, c| unsafe { add_capped_neon(d, s, c) },
            };
        }
        Dispatch { smooth: scan_scalar, flat: scan_scalar_flat, add_capped: add_capped_scalar }
    })
}

/// Picks the widest scan this CPU supports.
#[cfg(test)]
fn scanner() -> Scan {
    dispatch().smooth
}

fn scan_scalar(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    let mul = |x: u16, w: u16| ((x as u32 * w as u32) >> 16) as u16;
    for (i, p) in win.windows(5).take(len).enumerate() {
        let s1 = mul(p[1].saturating_add(p[3]), k.w1);
        let s2 = mul(p[0].saturating_add(p[4]), k.w2);
        let s = s1.saturating_add(s2).saturating_add(p[2]);
        if s > k.theta {
            out.push((s as u32) << 16 | i as u32);
        }
    }
}

fn scan_scalar_flat(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    for (i, &s) in win[2..2 + len].iter().enumerate() {
        if s > k.theta {
            out.push((s as u32) << 16 | i as u32);
        }
    }
}

fn add_capped_scalar(dst: &mut [u16], src: &mut [u16], cap: u16) {
    for (d, s) in dst.iter_mut().zip(src.iter_mut()) {
        if *s != 0 {
            *d = d.saturating_add((*s).min(cap));
            *s = 0;
        }
    }
}

/// `PACK[m]` lists the set bits of `m` first, in order, as a lane permutation.
#[cfg(target_arch = "x86_64")]
static PACK: [[u32; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut bit, mut n) = (0, 0);
        while bit < 8 {
            if m >> bit & 1 != 0 {
                t[m][n] = bit;
                n += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    t
};

/// Unsigned high half of the lane products.
///
/// As plain intrinsics, LLVM hoists a widening of `w` out of the loop, doubling its cost.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn mulhi(a: std::arch::x86_64::__m256i, w: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    let out;
    // SAFETY: `vpmulhuw` touches only its register operands and AVX2 is enabled here.
    unsafe {
        std::arch::asm!(
            "vpmulhuw {out}, {a}, {w}",
            out = lateout(ymm_reg) out,
            a = in(ymm_reg) a,
            w = in(ymm_reg) w,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn scan_avx2(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    use std::arch::x86_64::*;
    let w1 = _mm256_set1_epi16(k.w1 as i16);
    let w2 = _mm256_set1_epi16(k.w2 as i16);
    let theta = _mm256_set1_epi16(k.theta as i16);
    let iota = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let end = len.next_multiple_of(STEP);
    assert!(len <= CHUNK && win.len() >= end + 4);
    // One slot per scanned lane, so the eight-wide stores below cannot overrun.
    out.reserve(end);
    // SAFETY: `len <= capacity`, so the cursor starts inside the allocation.
    let mut cur = unsafe { out.as_mut_ptr().add(out.len()) };
    let mut base = 0;
    while base < end {
        // SAFETY: the assert keeps offsets below `end + 4` inside `win`.
        let at = |o: usize| unsafe { _mm256_loadu_si256(win.as_ptr().add(base + o).cast()) };
        // All-zero windows score zero, which never exceeds an unsigned threshold.
        if base + 2 * STEP <= end {
            let any = _mm256_or_si256(_mm256_or_si256(at(0), at(16)), at(20));
            if _mm256_testz_si256(any, any) != 0 {
                base += 2 * STEP;
                continue;
            }
        }
        let (a0, a4) = (at(0), at(4));
        let any = _mm256_or_si256(a0, a4);
        if _mm256_testz_si256(any, any) == 0 {
            let s1 = mulhi(_mm256_adds_epu16(at(1), at(3)), w1);
            let s2 = mulhi(_mm256_adds_epu16(a0, a4), w2);
            let s = _mm256_adds_epu16(_mm256_adds_epu16(s1, s2), at(2));
            // Unsigned `s > theta` is `(s -sat theta) != 0`.
            let le = _mm256_cmpeq_epi16(_mm256_subs_epu16(s, theta), _mm256_setzero_si256());
            // Packing puts lanes 0..8 in bits 0..8 and lanes 8..16 in bits 16..24.
            let bytes = !_mm256_movemask_epi8(_mm256_packs_epi16(le, _mm256_setzero_si256())) as u32;
            let mut mask = bytes & 0xff | bytes >> 8 & 0xff00;
            if len - base < STEP {
                mask &= (1 << (len - base)) - 1;
            }
            if mask != 0 {
                // Each output is `score << 16 | offset`; offsets below `CHUNK` fit a lane.
                let idx = _mm256_add_epi16(_mm256_set1_epi16(base as i16), iota);
                let (lo, hi) = (_mm256_unpacklo_epi16(idx, s), _mm256_unpackhi_epi16(idx, s));
                let halves = [_mm256_permute2x128_si256::<0x20>(lo, hi), _mm256_permute2x128_si256::<0x31>(lo, hi)];
                for (v, m) in halves.into_iter().zip([mask & 0xff, mask >> 8]) {
                    // SAFETY: at most `base` hits precede this block, so eight slots remain reserved.
                    unsafe {
                        let order = _mm256_loadu_si256(PACK[m as usize].as_ptr().cast());
                        _mm256_storeu_si256(cur.cast(), _mm256_permutevar8x32_epi32(v, order));
                        cur = cur.add(m.count_ones() as usize);
                    }
                }
            }
        }
        base += STEP;
    }
    // SAFETY: every slot before `cur` was written and lies within the reservation.
    unsafe { out.set_len(cur.offset_from(out.as_ptr()) as usize) };
}

/// Fast path for `w1 == 0 && w2 == 0`: checks 32 lanes per cache line without neighbour loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn scan_avx2_flat(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    use std::arch::x86_64::*;
    let theta = _mm256_set1_epi16(k.theta as i16);
    let zero = _mm256_setzero_si256();
    let iota = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let end = len.next_multiple_of(STEP);
    assert!(len <= CHUNK && win.len() >= end + 4);
    out.reserve(end);
    // SAFETY: `end <= capacity`, so the cursor starts inside the allocation.
    let mut cur = unsafe { out.as_mut_ptr().add(out.len()) };
    // SAFETY: `win.len() >= end + 4 >= 2 + end`.
    let src = unsafe { win.as_ptr().add(2) };
    let mut base = 0usize;
    let emit = |s: __m256i, diff: __m256i, b: usize, cur: &mut *mut u32| {
        let le = _mm256_cmpeq_epi16(diff, zero);
        let bytes = !_mm256_movemask_epi8(_mm256_packs_epi16(le, zero)) as u32;
        let mut mask = (bytes & 0xff) | ((bytes >> 8) & 0xff00);
        if len - b < STEP {
            mask &= (1 << (len - b)) - 1;
        }
        if mask != 0 {
            let idx = _mm256_add_epi16(_mm256_set1_epi16(b as i16), iota);
            let (lo, hi) = (_mm256_unpacklo_epi16(idx, s), _mm256_unpackhi_epi16(idx, s));
            let halves = [_mm256_permute2x128_si256::<0x20>(lo, hi), _mm256_permute2x128_si256::<0x31>(lo, hi)];
            for (v, m) in halves.into_iter().zip([mask & 0xff, mask >> 8]) {
                // SAFETY: `end` slots were reserved and at most `b` hits precede this block.
                unsafe {
                    let order = _mm256_loadu_si256(PACK[m as usize].as_ptr().cast());
                    _mm256_storeu_si256((*cur).cast(), _mm256_permutevar8x32_epi32(v, order));
                    *cur = (*cur).add(m.count_ones() as usize);
                }
            }
        }
    };
    while base + 2 * STEP <= end {
        // SAFETY: `base + 32 <= end` is within `src[..end]`.
        let (v0, v1) =
            unsafe { (_mm256_loadu_si256(src.add(base).cast()), _mm256_loadu_si256(src.add(base + STEP).cast())) };
        let d0 = _mm256_subs_epu16(v0, theta);
        let d1 = _mm256_subs_epu16(v1, theta);
        let any = _mm256_or_si256(d0, d1);
        if _mm256_testz_si256(any, any) == 0 {
            if _mm256_testz_si256(d0, d0) == 0 {
                emit(v0, d0, base, &mut cur);
            }
            if _mm256_testz_si256(d1, d1) == 0 {
                emit(v1, d1, base + STEP, &mut cur);
            }
        }
        base += 2 * STEP;
    }
    if base < end {
        // SAFETY: `base + 16 == end` is within `src[..end]`.
        let v0 = unsafe { _mm256_loadu_si256(src.add(base).cast()) };
        let d0 = _mm256_subs_epu16(v0, theta);
        if _mm256_testz_si256(d0, d0) == 0 {
            emit(v0, d0, base, &mut cur);
        }
    }
    // SAFETY: every slot before `cur` was written and lies within the reservation.
    unsafe { out.set_len(cur.offset_from(out.as_ptr()) as usize) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_capped_avx2(dst: &mut [u16], src: &mut [u16], cap: u16) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vcap = _mm256_set1_epi16(cap as i16);
    let zero = _mm256_setzero_si256();
    let dp = dst.as_mut_ptr();
    let sp = src.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` for both slices.
        unsafe {
            let s0 = _mm256_loadu_si256(sp.add(i).cast());
            let s1 = _mm256_loadu_si256(sp.add(i + 16).cast());
            let any = _mm256_or_si256(s0, s1);
            if _mm256_testz_si256(any, any) == 0 {
                let d0 = _mm256_loadu_si256(dp.add(i).cast());
                let d1 = _mm256_loadu_si256(dp.add(i + 16).cast());
                _mm256_storeu_si256(dp.add(i).cast(), _mm256_adds_epu16(d0, _mm256_min_epu16(s0, vcap)));
                _mm256_storeu_si256(dp.add(i + 16).cast(), _mm256_adds_epu16(d1, _mm256_min_epu16(s1, vcap)));
                _mm256_storeu_si256(sp.add(i).cast(), zero);
                _mm256_storeu_si256(sp.add(i + 16).cast(), zero);
            }
        }
        i += 32;
    }
    add_capped_scalar(&mut dst[i..n], &mut src[i..n], cap);
}

// The lane mask assumes little-endian byte order.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn scan_neon(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    use std::arch::aarch64::*;
    const HALF: usize = STEP / 2;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn mulhi(a: uint16x8_t, w: uint16x8_t) -> uint16x8_t {
        let low = vmull_u16(vget_low_u16(a), vget_low_u16(w));
        vshrn_high_n_u32::<16>(vshrn_n_u32::<16>(low), vmull_high_u16(a, w))
    }

    let w1 = vdupq_n_u16(k.w1);
    let w2 = vdupq_n_u16(k.w2);
    let theta = vdupq_n_u16(k.theta);
    let end = len.next_multiple_of(STEP);
    assert!(len <= CHUNK && win.len() >= end + 4);
    out.reserve(len);
    // SAFETY: `len <= capacity`, so the cursor starts inside the allocation.
    let mut cur = unsafe { out.as_mut_ptr().add(out.len()) };
    let mut base = 0;
    while base < end {
        // SAFETY: the assert keeps offsets below `end + 4` inside `win`.
        let at = |o: usize| unsafe { vld1q_u16(win.as_ptr().add(base + o)) };
        // All-zero windows score zero, which never exceeds an unsigned threshold.
        if base + 4 * HALF <= end {
            let any = vorrq_u16(vorrq_u16(at(0), at(8)), vorrq_u16(at(16), vorrq_u16(at(24), at(28))));
            if vmaxvq_u16(any) == 0 {
                base += 4 * HALF;
                continue;
            }
        }
        let (a0, a4) = (at(0), at(4));
        if vmaxvq_u16(vorrq_u16(a0, a4)) != 0 {
            let s1 = mulhi(vqaddq_u16(at(1), at(3)), w1);
            let s2 = mulhi(vqaddq_u16(a0, a4), w2);
            let s = vqaddq_u16(vqaddq_u16(s1, s2), at(2));
            // Narrowing leaves one byte per lane.
            let gt = vmovn_u16(vcgtq_u16(s, theta));
            let mut mask = vget_lane_u64::<0>(vreinterpret_u64_u8(gt));
            if mask != 0 {
                let mut lanes = [0u16; HALF];
                // SAFETY: `lanes` holds 8.
                unsafe { vst1q_u16(lanes.as_mut_ptr(), s) };
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize / 8;
                    if base + lane >= len {
                        break;
                    }
                    // SAFETY: hits are distinct lanes below `len`, all of them reserved.
                    unsafe {
                        cur.write((lanes[lane] as u32) << 16 | (base + lane) as u32);
                        cur = cur.add(1);
                    }
                    mask &= !(0xff << (lane * 8));
                }
            }
        }
        base += HALF;
    }
    // SAFETY: every slot before `cur` was written and lies within the reservation.
    unsafe { out.set_len(cur.offset_from(out.as_ptr()) as usize) };
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn scan_neon_flat(win: &[u16], len: usize, k: Smooth, out: &mut Vec<u32>) {
    use std::arch::aarch64::*;
    const HALF: usize = STEP / 2;
    let theta = vdupq_n_u16(k.theta);
    let end = len.next_multiple_of(STEP);
    assert!(len <= CHUNK && win.len() >= end + 4);
    out.reserve(len);
    // SAFETY: `len <= capacity`, so the cursor starts inside the allocation.
    let mut cur = unsafe { out.as_mut_ptr().add(out.len()) };
    // SAFETY: `win.len() >= end + 4 >= 2 + end`.
    let src = unsafe { win.as_ptr().add(2) };
    let mut base = 0usize;
    while base < end {
        if base + 4 * HALF <= end {
            // SAFETY: `base + 32 <= end`.
            let any = unsafe {
                let d0 = vqsubq_u16(vld1q_u16(src.add(base)), theta);
                let d1 = vqsubq_u16(vld1q_u16(src.add(base + 8)), theta);
                let d2 = vqsubq_u16(vld1q_u16(src.add(base + 16)), theta);
                let d3 = vqsubq_u16(vld1q_u16(src.add(base + 24)), theta);
                vorrq_u16(vorrq_u16(d0, d1), vorrq_u16(d2, d3))
            };
            if vmaxvq_u16(any) == 0 {
                base += 4 * HALF;
                continue;
            }
        }
        // SAFETY: `base + 8 <= end`.
        let s = unsafe { vld1q_u16(src.add(base)) };
        let gt = vmovn_u16(vcgtq_u16(s, theta));
        let mut mask = vget_lane_u64::<0>(vreinterpret_u64_u8(gt));
        if mask != 0 {
            let mut lanes = [0u16; HALF];
            // SAFETY: `lanes` holds 8 elements.
            unsafe { vst1q_u16(lanes.as_mut_ptr(), s) };
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize / 8;
                if base + lane >= len {
                    break;
                }
                // SAFETY: hits are distinct lanes below `len`, all reserved.
                unsafe {
                    cur.write((lanes[lane] as u32) << 16 | (base + lane) as u32);
                    cur = cur.add(1);
                }
                mask &= !(0xff << (lane * 8));
            }
        }
        base += HALF;
    }
    // SAFETY: every slot before `cur` was written and lies within the reservation.
    unsafe { out.set_len(cur.offset_from(out.as_ptr()) as usize) };
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn add_capped_neon(dst: &mut [u16], src: &mut [u16], cap: u16) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let vcap = vdupq_n_u16(cap);
    let zero = vdupq_n_u16(0);
    let dp = dst.as_mut_ptr();
    let sp = src.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` for both slices.
        unsafe {
            let s0 = vld1q_u16(sp.add(i));
            let s1 = vld1q_u16(sp.add(i + 8));
            if vmaxvq_u16(vorrq_u16(s0, s1)) != 0 {
                let d0 = vld1q_u16(dp.add(i));
                let d1 = vld1q_u16(dp.add(i + 8));
                vst1q_u16(dp.add(i), vqaddq_u16(d0, vminq_u16(s0, vcap)));
                vst1q_u16(dp.add(i + 8), vqaddq_u16(d1, vminq_u16(s1, vcap)));
                vst1q_u16(sp.add(i), zero);
                vst1q_u16(sp.add(i + 8), zero);
            }
        }
        i += 16;
    }
    add_capped_scalar(&mut dst[i..n], &mut src[i..n], cap);
}

/// Dense `u16` score accumulator, one lane per slot.
#[derive(Default)]
pub struct Acc {
    v: Vec<u16>,
    /// One bit per `BLOCK`-slot span inside each `CHUNK`.
    dirty: Vec<u64>,
    n: usize,
}

impl Acc {
    /// Ensures capacity for `slots` lanes without zeroing already-clean storage.
    pub fn ensure(&mut self, slots: usize) {
        let chunks = slots.div_ceil(CHUNK).max(1);
        let need = chunks * CHUNK + 2 * PAD;
        if self.v.len() < need {
            self.v = vec![0; need];
            self.dirty = vec![0; chunks];
        } else if self.dirty.len() < chunks {
            self.dirty.resize(chunks, 0);
        }
        self.n = slots;
    }

    /// Zeroes the accumulator for `slots` slots.
    pub fn reset(&mut self, slots: usize) {
        let chunks = slots.div_ceil(CHUNK).max(1);
        let need = chunks * CHUNK + 2 * PAD;
        if self.v.len() < need {
            self.v = vec![0; need];
            self.dirty = vec![0; chunks];
        } else {
            for (ci, mask) in self.dirty.iter_mut().enumerate() {
                let mut m = *mask;
                if m == 0 {
                    continue;
                }
                if m == u64::MAX {
                    let at = PAD + ci * CHUNK;
                    self.v[at..at + CHUNK].fill(0);
                } else {
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        let at = PAD + ci * CHUNK + b * BLOCK;
                        self.v[at..at + BLOCK].fill(0);
                        m &= m - 1;
                    }
                }
                *mask = 0;
            }
            if self.dirty.len() < chunks {
                self.dirty.resize(chunks, 0);
            }
        }
        self.n = slots;
    }

    #[inline(always)]
    pub fn get(&self, slot: usize) -> u16 {
        self.v[PAD + slot]
    }

    #[inline(always)]
    pub fn clear_slot(&mut self, slot: usize) {
        self.v[PAD + slot] = 0;
    }

    #[inline(always)]
    pub fn slice(&self, r: Range<usize>) -> &[u16] {
        &self.v[PAD + r.start..PAD + r.end]
    }

    /// Adds every posting of a term, scaled by `weight`.
    pub fn add_term(&mut self, seg: &Segment, hash: u64, weight: u16) {
        if weight == 0 {
            return;
        }
        for b in seg.lookup(hash).into_iter().flat_map(|x| x.1) {
            self.accumulate(b.chunk, b.docs, b.imps, weight);
        }
    }

    /// Returns the lanes of one chunk; marks the chunk dirty so `reset` clears external writes.
    pub fn chunk_mut(&mut self, chunk: usize) -> &mut [u16; CHUNK] {
        self.dirty[chunk] = u64::MAX;
        let at = PAD + chunk * CHUNK;
        (&mut self.v[at..at + CHUNK]).try_into().unwrap()
    }

    /// Returns a clean chunk buffer for temporary slot mapping without marking it dirty;
    /// caller must restore modified lanes to zero.
    pub(crate) fn scratch_chunk_mut(&mut self, chunk: usize) -> &mut [u16; CHUNK] {
        let at = PAD + chunk * CHUNK;
        (&mut self.v[at..at + CHUNK]).try_into().unwrap()
    }

    /// Adds `imps[i] * weight >> 8` to each posting's slot in `chunk`, saturating on overflow.
    pub fn accumulate(&mut self, chunk: usize, docs: &[u16], imps: &[u8], weight: u16) {
        let n = docs.len().min(imps.len());
        if n == 0 || weight == 0 {
            return;
        }
        let at = PAD + chunk * CHUNK;
        let lanes: &mut [u16; CHUNK] = (&mut self.v[at..at + CHUNK]).try_into().unwrap();
        let w = weight as u32;
        if n >= 512 {
            self.dirty[chunk] = u64::MAX;
            let mut i = 0;
            while i + 4 <= n {
                let (d0, d1, d2, d3) =
                    (docs[i] as usize, docs[i + 1] as usize, docs[i + 2] as usize, docs[i + 3] as usize);
                lanes[d0] = lanes[d0].saturating_add(((imps[i] as u32 * w) >> 8) as u16);
                lanes[d1] = lanes[d1].saturating_add(((imps[i + 1] as u32 * w) >> 8) as u16);
                lanes[d2] = lanes[d2].saturating_add(((imps[i + 2] as u32 * w) >> 8) as u16);
                lanes[d3] = lanes[d3].saturating_add(((imps[i + 3] as u32 * w) >> 8) as u16);
                i += 4;
            }
            while i < n {
                let d = docs[i] as usize;
                lanes[d] = lanes[d].saturating_add(((imps[i] as u32 * w) >> 8) as u16);
                i += 1;
            }
        } else {
            let mut mask = self.dirty[chunk];
            for (&d, &q) in docs[..n].iter().zip(&imps[..n]) {
                let idx = d as usize;
                lanes[idx] = lanes[idx].saturating_add(((q as u32 * w) >> 8) as u16);
                mask |= 1u64 << (idx >> BLOCK_SHIFT);
            }
            self.dirty[chunk] = mask;
        }
    }

    /// Wrapping accumulation for callers that prove the total across all terms stays `<= u16::MAX`.
    pub(crate) fn accumulate_unchecked(&mut self, chunk: usize, docs: &[u16], imps: &[u8], weight: u16) {
        let n = docs.len().min(imps.len());
        if n == 0 || weight == 0 {
            return;
        }
        let at = PAD + chunk * CHUNK;
        let lanes: &mut [u16; CHUNK] = (&mut self.v[at..at + CHUNK]).try_into().unwrap();
        let w = weight as u32;
        if n >= 512 {
            self.dirty[chunk] = u64::MAX;
            let mut i = 0;
            while i + 4 <= n {
                let (d0, d1, d2, d3) =
                    (docs[i] as usize, docs[i + 1] as usize, docs[i + 2] as usize, docs[i + 3] as usize);
                lanes[d0] = lanes[d0].wrapping_add(((imps[i] as u32 * w) >> 8) as u16);
                lanes[d1] = lanes[d1].wrapping_add(((imps[i + 1] as u32 * w) >> 8) as u16);
                lanes[d2] = lanes[d2].wrapping_add(((imps[i + 2] as u32 * w) >> 8) as u16);
                lanes[d3] = lanes[d3].wrapping_add(((imps[i + 3] as u32 * w) >> 8) as u16);
                i += 4;
            }
            while i < n {
                let d = docs[i] as usize;
                lanes[d] = lanes[d].wrapping_add(((imps[i] as u32 * w) >> 8) as u16);
                i += 1;
            }
        } else {
            let mut mask = self.dirty[chunk];
            let mut i = 0;
            while i + 4 <= n {
                let (d0, d1, d2, d3) =
                    (docs[i] as usize, docs[i + 1] as usize, docs[i + 2] as usize, docs[i + 3] as usize);
                lanes[d0] = lanes[d0].wrapping_add(((imps[i] as u32 * w) >> 8) as u16);
                lanes[d1] = lanes[d1].wrapping_add(((imps[i + 1] as u32 * w) >> 8) as u16);
                lanes[d2] = lanes[d2].wrapping_add(((imps[i + 2] as u32 * w) >> 8) as u16);
                lanes[d3] = lanes[d3].wrapping_add(((imps[i + 3] as u32 * w) >> 8) as u16);
                mask |= (1u64 << (d0 >> BLOCK_SHIFT))
                    | (1u64 << (d1 >> BLOCK_SHIFT))
                    | (1u64 << (d2 >> BLOCK_SHIFT))
                    | (1u64 << (d3 >> BLOCK_SHIFT));
                i += 4;
            }
            while i < n {
                let d = docs[i] as usize;
                lanes[d] = lanes[d].wrapping_add(((imps[i] as u32 * w) >> 8) as u16);
                mask |= 1u64 << (d >> BLOCK_SHIFT);
                i += 1;
            }
            self.dirty[chunk] = mask;
        }
    }

    /// Adds `min(src, cap)` lane by lane and zeroes `src`.
    pub fn add_capped(&mut self, src: &mut Acc, cap: u16) {
        let n = self.n;
        let f = dispatch().add_capped;
        for (ci, smask) in src.dirty.iter_mut().enumerate() {
            let mut m = *smask;
            if m == 0 {
                continue;
            }
            let chunk_start = ci * CHUNK;
            // Adds the lanes below `n` and zeroes the rest, so no lane of `src` outlives its mask.
            let mut span = |off: usize, size: usize| {
                let len = size.min(n.saturating_sub(off));
                let at = PAD + off;
                if len > 0 {
                    f(&mut self.v[at..at + len], &mut src.v[at..at + len], cap);
                }
                src.v[at + len..at + size].fill(0);
            };
            if m == u64::MAX {
                span(chunk_start, CHUNK);
            } else {
                while m != 0 {
                    span(chunk_start + m.trailing_zeros() as usize * BLOCK, BLOCK);
                    m &= m - 1;
                }
            }
            if chunk_start < n {
                self.dirty[ci] |= *smask;
            }
            *smask = 0;
        }
    }

    /// Smooths over neighbours and emits `score << 16 | offset` for lanes above `theta`.
    ///
    /// Covers `len <= CHUNK` slots from `start`; `w1`/`w2` are Q16 neighbour weights.
    pub fn scan(&self, start: usize, len: usize, w1: u16, w2: u16, theta: u16, out: &mut Vec<u32>) {
        assert!(len <= CHUNK && start + len <= self.n);
        if len == 0 {
            return;
        }
        // Lanes outside the range still smooth into it; PAD covers the overrun.
        let from = PAD + start - 2;
        let win = &self.v[from..from + len.next_multiple_of(STEP) + 4];
        let flat = w1 == 0 && w2 == 0;
        let d = dispatch();
        let f = if flat { d.flat } else { d.smooth };
        let k = Smooth { w1, w2, theta };
        // Kernel offsets restart at zero; `lo + offset < CHUNK` never carries into the score.
        let mut emit = |lo: usize, hi: usize| {
            let mark = out.len();
            f(&win[lo..lo + (hi - lo).next_multiple_of(STEP) + 4], hi - lo, k, out);
            if lo > 0 {
                out[mark..].iter_mut().for_each(|x| *x += lo as u32);
            }
        };
        // Only lanes within `reach` of a dirty block can score above zero.
        let reach = if flat { 0 } else { 2 };
        let first = start.saturating_sub(reach) >> BLOCK_SHIFT;
        let last = (start + len - 1 + reach) >> BLOCK_SHIFT;
        let mut run: Option<(usize, usize)> = None;
        for b in first..=last {
            if self.dirty.get(b / 64).is_none_or(|m| m >> (b % 64) & 1 == 0) {
                continue;
            }
            // Range-relative and widened to whole steps, so kernels stay inside `win`.
            let lo = (b << BLOCK_SHIFT).saturating_sub(start + reach) / STEP * STEP;
            let hi = (((b + 1) << BLOCK_SHIFT) + reach - start).next_multiple_of(STEP).min(len);
            run = match run {
                // Overlapping runs merge, so no lane is reported twice.
                Some((from, to)) if lo <= to => Some((from, hi)),
                Some((from, to)) => {
                    emit(from, to);
                    Some((lo, hi))
                }
                None => Some((lo, hi)),
            };
        }
        if let Some((from, to)) = run {
            emit(from, to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize
        }
    }

    #[test]
    fn kernels_match_scalar_reference() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        for round in 0..300 {
            let n = 1 + r.next() % if round % 10 == 0 { 70_000 } else { 300 };
            let (mut a, mut b) = (Acc::default(), Acc::default());
            a.reset(n);
            b.reset(n);
            let (mut ra, mut rb) = (vec![0u16; n], vec![0u16; n]);
            for _ in 0..4 {
                let docs: Vec<usize> = (0..n).filter(|_| r.next().is_multiple_of(3)).collect();
                let imps: Vec<u8> = docs.iter().map(|_| r.next() as u8).collect();
                let w = (r.next() % 8000) as u16;
                let to_b = r.next().is_multiple_of(2);
                for c in 0..n.div_ceil(CHUNK) {
                    let pick: Vec<usize> = (0..docs.len()).filter(|&i| docs[i] / CHUNK == c).collect();
                    let d: Vec<u16> = pick.iter().map(|&i| docs[i] as u16).collect();
                    let q: Vec<u8> = pick.iter().map(|&i| imps[i]).collect();
                    if to_b { &mut b } else { &mut a }.accumulate(c, &d, &q, w);
                }
                let t = if to_b { &mut rb } else { &mut ra };
                for (&d, &q) in docs.iter().zip(&imps) {
                    t[d] += ((q as u32 * w as u32) >> 8) as u16;
                }
            }
            let cap = (r.next() % 9000) as u16;
            a.add_capped(&mut b, cap);
            ra.iter_mut().zip(&rb).for_each(|(a, &b)| *a = a.saturating_add(b.min(cap)));
            assert_eq!(a.slice(0..n), &ra[..]);
            assert!(b.slice(0..n).iter().all(|&x| x == 0));

            let (w1, w2, theta) = (r.next() as u16, r.next() as u16, (r.next() % 20_000) as u16);
            let at = |i: isize| if i < 0 || i >= n as isize { 0 } else { ra[i as usize] };
            let mul = |x: u16, w: u16| ((x as u32 * w as u32) >> 16) as u16;
            let mut want = vec![];
            for (i, &mid) in ra.iter().enumerate() {
                let k = i as isize;
                let s1 = mul(at(k - 1).saturating_add(at(k + 1)), w1);
                let s2 = mul(at(k - 2).saturating_add(at(k + 2)), w2);
                let s = s1.saturating_add(s2).saturating_add(mid);
                if s > theta {
                    want.push((i, s));
                }
            }
            let mut got = vec![];
            for start in (0..n).step_by(CHUNK) {
                let mut o = vec![];
                a.scan(start, CHUNK.min(n - start), w1, w2, theta, &mut o);
                got.extend(o.iter().map(|&x| (start + (x & 0xffff) as usize, (x >> 16) as u16)));
            }
            assert_eq!(got, want);
        }
    }

    #[test]
    fn dispatched_scanner_reports_lanes_in_native_order() {
        // Big-endian ARM must take the scalar path; hit order exposes a swapped mask.
        let mut win = [0u16; 36];
        (win[3], win[9], win[17]) = (100, 200, 300);
        let mut got = vec![];
        scanner()(&win, 32, Smooth { w1: 0, w2: 0, theta: 0 }, &mut got);
        assert_eq!(got, [100 << 16 | 1, 200 << 16 | 7, 300 << 16 | 15]);
    }

    #[test]
    fn sums_saturate_instead_of_wrapping() {
        let mut a = Acc::default();
        a.reset(4);
        (0..3).for_each(|_| a.accumulate(0, &[2], &[255], u16::MAX));
        assert_eq!(a.slice(0..4), [0, 0, u16::MAX, 0]);
    }

    #[test]
    fn add_capped_leaves_nothing_behind_past_the_end() {
        let (mut a, mut b) = (Acc::default(), Acc::default());
        for n in [5, CHUNK + 5] {
            a.reset(n);
            b.reset(n);
            let last = (n - 1) / CHUNK;
            // Sparse and dense masks, plus a block wholly past the end.
            b.accumulate(last, &[1, 700, 5_000], &[255; 3], 512);
            a.add_capped(&mut b, u16::MAX);
            assert!(b.v.iter().all(|&x| x == 0));
            b.chunk_mut(last).fill(9);
            a.add_capped(&mut b, u16::MAX);
            assert!(b.v.iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn reset_clears_a_larger_previous_use() {
        let mut a = Acc::default();
        a.reset(CHUNK + 10);
        a.accumulate(1, &[9], &[255], 60_000);
        a.reset(5);
        a.reset(CHUNK + 10);
        assert!(a.slice(0..CHUNK + 10).iter().all(|&x| x == 0));
    }

    fn assert_scan_parity(a: &Acc, start: usize, len: usize, w1: u16, w2: u16, theta: u16) {
        let win = &a.v[PAD + start - 2..PAD + start + len.next_multiple_of(STEP) + 4 - 2];
        let mut want = vec![];
        scan_scalar(win, len, Smooth { w1, w2, theta }, &mut want);
        let mut got = vec![];
        a.scan(start, len, w1, w2, theta, &mut got);
        assert_eq!(got, want, "start {start} len {len} w {w1},{w2} theta {theta}");
    }

    #[test]
    fn simd_scan_matches_scalar() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let mut a = Acc::default();
        a.reset(2 * CHUNK);
        for x in &mut a.v[PAD..PAD + 2 * CHUNK] {
            // Mostly small scores, with enough extremes to saturate neighbour sums.
            *x = match r.next() % 8 {
                0 => u16::MAX,
                1 => r.next() as u16,
                _ => (r.next() % 500) as u16,
            };
        }
        a.dirty.fill(u64::MAX);
        let edges = [CHUNK - 17, CHUNK - 16, CHUNK - 15, CHUNK - 1, CHUNK];
        for len in (0..=80).chain(edges) {
            for start in [0, 1, CHUNK - 7] {
                for (w1, w2, theta) in [(u16::MAX, u16::MAX, 0), (30_000, 9_000, 700), (0, 0, u16::MAX - 1)] {
                    assert_scan_parity(&a, start, len, w1, w2, theta);
                }
            }
        }
        for _ in 0..300 {
            let len = r.next() % 600;
            let start = r.next() % (2 * CHUNK - len);
            let theta = (r.next() % if r.next().is_multiple_of(2) { 600 } else { 65_536 }) as u16;
            assert_scan_parity(&a, start, len, r.next() as u16, r.next() as u16, theta);
        }
    }

    #[test]
    fn simd_scan_matches_scalar_on_sparse_and_dense_chunks() {
        let mut r = Rng(0xd1b5_4a32_d192_ed03);
        let mut a = Acc::default();
        for round in 0..320 {
            a.reset(2 * CHUNK);
            // From isolated hits between long zero runs up to every lane set.
            let every = [1, 2, 17, 100, 1000, 20_000][round % 6];
            let len = if round % 8 == 0 { CHUNK - r.next() % 40 } else { r.next() % 700 };
            let start = r.next() % (2 * CHUNK - len);
            for x in &mut a.v[PAD + start.saturating_sub(2)..PAD + start + len + 2] {
                if r.next().is_multiple_of(every) {
                    *x = if r.next().is_multiple_of(4) { u16::MAX } else { r.next() as u16 };
                }
            }
            a.dirty.fill(u64::MAX);
            let theta = [0, u16::MAX, u16::MAX - 1, r.next() as u16, (r.next() % 600) as u16][round % 5];
            assert_scan_parity(&a, start, len, r.next() as u16, r.next() as u16, theta);
        }
    }

    #[test]
    fn scan_sees_lone_lanes_at_every_window_position() {
        let mut a = Acc::default();
        for at in 0..100 {
            a.reset(100);
            a.v[PAD + at] = 1000;
            a.dirty.fill(u64::MAX);
            for (start, len) in [(0, 100), (3, 64), (16, 49)] {
                assert_scan_parity(&a, start, len, u16::MAX, u16::MAX, 0);
            }
        }
    }

    #[test]
    fn scan_appends_to_existing_hits() {
        let mut a = Acc::default();
        a.reset(40);
        a.v[PAD + 33] = 7;
        a.dirty.fill(u64::MAX);
        let mut got = vec![1, 2, 3];
        a.scan(0, 40, 0, 0, 0, &mut got);
        assert_eq!(got, [1, 2, 3, 7 << 16 | 33]);
    }

    #[test]
    fn scan_saturates_at_the_maximum() {
        let mut a = Acc::default();
        a.reset(40);
        a.v[PAD..PAD + 40].fill(u16::MAX);
        a.dirty.fill(u64::MAX);
        let mut got = vec![];
        a.scan(0, 40, u16::MAX, u16::MAX, u16::MAX - 1, &mut got);
        assert_eq!(got, (0..40).map(|i| 0xffff_0000 | i).collect::<Vec<u32>>());
    }

    /// Writes a lane and marks its block, as accumulation does.
    fn set(a: &mut Acc, slot: usize, x: u16) {
        a.v[PAD + slot] = x;
        a.dirty[slot / CHUNK] |= 1 << ((slot % CHUNK) >> BLOCK_SHIFT);
    }

    /// Compares `scan` with a full-range scalar pass, smoothed and flat.
    fn assert_skip_parity(a: &Acc, start: usize, len: usize, w1: u16, w2: u16, theta: u16) {
        assert_scan_parity(a, start, len, w1, w2, theta);
        let win = &a.v[PAD + start - 2..PAD + start + len.next_multiple_of(STEP) + 2];
        let (mut want, mut got) = (vec![7], vec![7]);
        scan_scalar_flat(win, len, Smooth { w1: 0, w2: 0, theta }, &mut want);
        a.scan(start, len, 0, 0, theta, &mut got);
        assert_eq!(got, want, "flat start {start} len {len} theta {theta}");
    }

    #[test]
    fn block_skipping_matches_a_full_scan() {
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        let mut a = Acc::default();
        let slots = 3 * CHUNK;
        for round in 0..500 {
            a.reset(slots);
            let len = match round % 4 {
                0 => CHUNK - r.next() % 40,
                1 => r.next() % 5000,
                _ => 1 + r.next() % CHUNK,
            };
            let start = match round % 3 {
                0 => r.next() % (slots - len),
                // Just around a chunk boundary.
                1 => (CHUNK - 3 + r.next() % 7).min(slots - len),
                _ => (r.next() % 100 * BLOCK + r.next() % 5).min(slots - len),
            };
            if round % 5 == 0 {
                // Dense: every block of the neighbourhood is dirty.
                for slot in start.saturating_sub(2)..(start + len + 2).min(slots) {
                    set(&mut a, slot, (r.next() % 900) as u16);
                }
            } else {
                for _ in 0..1 + r.next() % 12 {
                    let edge = (start / BLOCK + r.next() % (len / BLOCK + 2)) * BLOCK;
                    let at = match r.next() % 3 {
                        0 => start + r.next() % (len + 1),
                        _ => (edge + r.next() % 5).saturating_sub(2),
                    };
                    let x = if r.next().is_multiple_of(4) { u16::MAX } else { r.next() as u16 };
                    set(&mut a, at.min(slots - 1), x);
                }
            }
            let theta = [0, (r.next() % 600) as u16, u16::MAX - 1][round % 3];
            assert_skip_parity(&a, start, len, r.next() as u16, r.next() as u16, theta);
        }
    }

    #[test]
    fn block_skipping_keeps_hits_at_block_edges() {
        let mut a = Acc::default();
        for at in [1021, 1022, 1023, 1024, 1025, 1026, 2047, 2048, CHUNK - 1, CHUNK, CHUNK + 1] {
            a.reset(2 * CHUNK);
            set(&mut a, at, 1000);
            for start in [0, 1, 7, 1019, 1022, 1023, 1024, 1025, 1026, CHUNK - 5] {
                for len in [1, 3, 16, 1023, 1024, 1025, 3000, CHUNK] {
                    assert_skip_parity(&a, start, len, u16::MAX, u16::MAX, 0);
                }
            }
        }
    }
}
