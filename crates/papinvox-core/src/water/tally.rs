//! A number for every water cell a pass goes over, kept in arrays of a
//! chunk each: the cells a pass looks at lie together, so most of them are
//! found without hashing anything.

use super::{Water, WC};
use crate::fasthash::FastMap;
use glam::IVec3;

const CELLS: usize = (WC * WC * WC) as usize;

pub(super) struct Tally {
    /// What a cell holds before anything is put in it.
    fill: i32,
    index: FastMap<IVec3, u32>,
    slab: Vec<Box<[i32; CELLS]>>,
    /// The chunk asked for last and its slot.
    last: Option<(IVec3, u32)>,
}

impl Tally {
    pub(super) fn new(fill: i32) -> Self {
        Self { fill, index: FastMap::default(), slab: Vec::new(), last: None }
    }

    #[inline]
    fn slot(&mut self, c: IVec3) -> Option<usize> {
        if let Some((at, slot)) = self.last {
            if at == c {
                return Some(slot as usize);
            }
        }
        let slot = *self.index.get(&c)?;
        self.last = Some((c, slot));
        Some(slot as usize)
    }

    #[inline]
    pub(super) fn get(&mut self, w: IVec3) -> i32 {
        let (c, i) = Water::chunk_of(w);
        match self.slot(c) {
            Some(slot) => self.slab[slot][i],
            None => self.fill,
        }
    }

    #[inline]
    pub(super) fn get_mut(&mut self, w: IVec3) -> &mut i32 {
        let (c, i) = Water::chunk_of(w);
        let slot = match self.slot(c) {
            Some(slot) => slot,
            None => {
                let slot = self.slab.len();
                self.slab.push(Box::new([self.fill; CELLS]));
                self.index.insert(c, slot as u32);
                self.last = Some((c, slot as u32));
                slot
            }
        };
        &mut self.slab[slot][i]
    }
}
