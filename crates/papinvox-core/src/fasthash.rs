//! A small, fast, deterministic hasher for integer keys (FxHash-style). The
//! default SipHash is DoS-resistant but several times slower, and the engine
//! looks up chunks and cells millions of times per edit.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct CellHasher(u64);

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        // (the vectors that most keys are give all of their bytes at once)
        let mut words = bytes.chunks_exact(4);
        for w in &mut words {
            self.write_u32(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
        for &b in words.remainder() {
            self.write_u64(b as u64);
        }
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u32 as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

pub type FastMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<CellHasher>>;
pub type FastSet<T> = std::collections::HashSet<T, BuildHasherDefault<CellHasher>>;
