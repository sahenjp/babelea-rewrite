//! Score accumulator and the assembly scan kernel.

use crate::index::Segment;
use std::ops::Range;

core::arch::global_asm!(include_str!("kernel.s"));

/// Slots per chunk; posting lists store `u16` offsets inside one chunk.
pub const CHUNK: usize = 1 << 16;
/// Zeroed lanes kept on each side of an accumulator so the scan may overrun.
const PAD: usize = 32;

extern "sysv64" {
    fn bab_scan(acc: *const u16, n: usize, w1: u32, w2: u32, theta: u32, out: *mut u32) -> usize;
}

/// Panics unless the CPU has the instructions the kernels and lexer use.
pub fn require_cpu() {
    let ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2");
    assert!(ok, "this build needs a CPU with AVX2, BMI1 and BMI2");
}

/// Dense `u16` score accumulator, one lane per slot.
#[derive(Default)]
pub struct Acc {
    v: Vec<u16>,
    n: usize,
}

impl Acc {
    /// Zeroes the accumulator for `slots` slots.
    pub fn reset(&mut self, slots: usize) {
        // Round up to whole chunks: any u16 offset in a valid chunk is then in bounds.
        let need = slots.div_ceil(CHUNK).max(1) * CHUNK + 2 * PAD;
        if self.v.len() < need {
            self.v = vec![0; need];
        } else {
            let used = PAD + self.n.max(slots) + PAD;
            self.v[..used].fill(0);
        }
        self.n = slots;
    }

    pub fn get(&self, slot: usize) -> u16 {
        self.v[PAD + slot]
    }

    pub fn clear_slot(&mut self, slot: usize) {
        self.v[PAD + slot] = 0;
    }

    pub fn slice(&self, r: Range<usize>) -> &[u16] {
        &self.v[PAD + r.start..PAD + r.end]
    }

    /// Adds every posting of a term, scaled by `weight`.
    pub fn add_term(&mut self, seg: &Segment, hash: u64, weight: u16) {
        for b in seg.lookup(hash).into_iter().flat_map(|x| x.1) {
            self.accumulate(b.chunk, b.docs, b.imps, weight);
        }
    }

    /// Returns the lanes of one chunk; the fixed size makes any `u16` index in bounds.
    pub fn chunk_mut(&mut self, chunk: usize) -> &mut [u16; CHUNK] {
        let at = PAD + chunk * CHUNK;
        (&mut self.v[at..at + CHUNK]).try_into().unwrap()
    }

    /// Adds `imps[i] * weight >> 8` to each posting's slot in `chunk`.
    pub fn accumulate(&mut self, chunk: usize, docs: &[u16], imps: &[u8], weight: u16) {
        let lanes = self.chunk_mut(chunk);
        for (&d, &q) in docs.iter().zip(imps) {
            lanes[d as usize] = lanes[d as usize].saturating_add(((q as u32 * weight as u32) >> 8) as u16);
        }
    }

    /// Adds `min(src, cap)` lane by lane and zeroes `src`.
    pub fn add_capped(&mut self, src: &mut Acc, cap: u16) {
        let n = self.n;
        for (d, s) in self.v[PAD..PAD + n].iter_mut().zip(&mut src.v[PAD..PAD + n]) {
            *d = d.saturating_add((*s).min(cap));
            *s = 0;
        }
    }

    /// Smooths over neighbours and emits `score << 16 | offset` for lanes above `theta`.
    ///
    /// Covers `len <= CHUNK` slots from `start`; `w1`/`w2` are Q16 neighbour weights.
    pub fn scan(&self, start: usize, len: usize, w1: u16, w2: u16, theta: u16, out: &mut Vec<u32>) {
        assert!(len <= CHUNK && start + len <= self.n);
        out.reserve(len);
        // SAFETY: at most `len` items are written, and PAD covers reads of [-2, len + 18).
        unsafe {
            let acc = self.v.as_ptr().add(PAD + start);
            let dst = out.as_mut_ptr().add(out.len());
            let n = bab_scan(acc, len, w1 as u32, w2 as u32, theta as u32, dst);
            out.set_len(out.len() + n);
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
    fn sums_saturate_instead_of_wrapping() {
        let mut a = Acc::default();
        a.reset(4);
        (0..3).for_each(|_| a.accumulate(0, &[2], &[255], u16::MAX));
        assert_eq!(a.slice(0..4), [0, 0, u16::MAX, 0]);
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
}
