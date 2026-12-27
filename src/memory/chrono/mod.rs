//! ChronoResonance retrieval and causal state tracking for English and Japanese.
pub mod engine;
pub mod features;
pub mod state_ledger;
pub mod temporal;

pub use engine::{ChronoStateEngine, RetrievedTurn, SearchResult, Turn};
pub use temporal::Date;

type FxBuildHasher = std::hash::BuildHasherDefault<FxHasher>;
type FxMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
type FxSet<K> = std::collections::HashSet<K, FxBuildHasher>;

#[derive(Default)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }

    #[inline]
    fn write_u32(&mut self, word: u32) {
        self.write_u64(word as u64);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(byte as u64);
        }
    }
}
