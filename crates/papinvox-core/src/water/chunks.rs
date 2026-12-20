//! The water chunks by their coordinates. The solver asks for the chunk of
//! a cell many times for every cell it goes over, and nearly always for
//! the one it asked for a moment ago or the one beside it: the last few
//! answers are kept, so that most lookups hash nothing.

use super::WChunk;
use crate::fasthash::FastMap;
use glam::IVec3;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bits of a slot number in a remembered answer.
const SLOT_BITS: u32 = 12;
/// No answer: no coordinates read as this (they take 51 bits).
const NONE: u64 = u64::MAX;

#[derive(Default)]
pub(crate) struct Chunks {
    index: FastMap<IVec3, u32>,
    slab: Vec<WChunk>,
    /// Chunk coordinates and slot of the last lookups, one word each
    /// (whole or not at all, also when read from several threads).
    recent: [Recent; 4],
}

struct Recent(AtomicU64);

impl Default for Recent {
    fn default() -> Self {
        Self(AtomicU64::new(NONE))
    }
}

/// Chunk coordinates in one word (water cells span ±1M: 17 bits an axis).
#[inline]
fn word(c: IVec3) -> u64 {
    let part = |v: i32| (v as u32 & 0x1_FFFF) as u64;
    part(c.x) << 34 | part(c.y) << 17 | part(c.z)
}

impl Chunks {
    #[inline]
    fn slot(&self, c: IVec3) -> Option<usize> {
        let word = word(c);
        // (the chunks next to one another fall in different places)
        let recent = &self.recent[(c.x + 2 * c.y + 3 * c.z) as usize & 3].0;
        let seen = recent.load(Relaxed);
        if seen >> SLOT_BITS == word {
            return Some((seen & ((1 << SLOT_BITS) - 1)) as usize);
        }
        let slot = *self.index.get(&c)?;
        if slot < (1 << SLOT_BITS) - 1 {
            recent.store(word << SLOT_BITS | u64::from(slot), Relaxed);
        }
        Some(slot as usize)
    }

    /// As [`Self::get`], and nothing is kept of the answer.
    pub(crate) fn find(&self, c: &IVec3) -> Option<&WChunk> {
        self.index.get(c).map(|&slot| &self.slab[slot as usize])
    }

    #[inline]
    pub(crate) fn get(&self, c: &IVec3) -> Option<&WChunk> {
        self.slot(*c).map(|slot| &self.slab[slot])
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, c: &IVec3) -> Option<&mut WChunk> {
        self.slot(*c).map(|slot| &mut self.slab[slot])
    }

    /// The chunk at `c`, made empty if it is not there.
    #[inline]
    pub(crate) fn get_or_new(&mut self, c: IVec3) -> &mut WChunk {
        let slot = match self.slot(c) {
            Some(slot) => slot,
            None => {
                self.index.insert(c, self.slab.len() as u32);
                self.slab.push(WChunk::new());
                self.slab.len() - 1
            }
        };
        &mut self.slab[slot]
    }

    pub(crate) fn insert(&mut self, c: IVec3, chunk: WChunk) {
        *self.get_or_new(c) = chunk;
    }

    pub(crate) fn contains_key(&self, c: &IVec3) -> bool {
        self.index.contains_key(c)
    }

    pub(crate) fn len(&self) -> usize {
        self.slab.len()
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &IVec3> {
        self.index.keys()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&IVec3, &WChunk)> {
        self.index.iter().map(|(c, &slot)| (c, &self.slab[slot as usize]))
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &WChunk> {
        self.slab.iter()
    }

    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut WChunk> {
        self.slab.iter_mut()
    }
}

impl std::ops::Index<&IVec3> for Chunks {
    type Output = WChunk;
    fn index(&self, c: &IVec3) -> &WChunk {
        self.get(c).expect("a water chunk")
    }
}
