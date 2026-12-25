//! Records in rows, worked through on all cores where there is work.
//!
//! The net's nodes and edges stay in their slots for as long as they are
//! there, and most of them lie still. A pass goes over the blocks of a row
//! that hold something to step, straight over the records themselves:
//! nothing is gathered first or put back after.

use rayon::prelude::*;

/// Records that a core takes up at a time.
const BLOCK: usize = 256;
/// Of a list, that is.
const SOME: usize = 64;
/// Fewer records than this are done sooner by one alone.
const FEW: usize = 1024;

/// How many records of each block of a slab there are to step.
#[derive(Default)]
pub(crate) struct Busy {
    blocks: Vec<u16>,
    all: usize,
}

impl Busy {
    pub(crate) fn add(&mut self, i: u32) {
        let block = i as usize / BLOCK;
        if block >= self.blocks.len() {
            self.blocks.resize(block + 1, 0);
        }
        self.blocks[block] += 1;
        self.all += 1;
    }

    pub(crate) fn drop(&mut self, i: u32) {
        self.blocks[i as usize / BLOCK] -= 1;
        self.all -= 1;
    }

    pub(crate) fn len(&self) -> usize {
        self.all
    }

    fn holds(&self, block: usize) -> bool {
        self.blocks.get(block).is_some_and(|&n| n > 0)
    }
}

/// What a pass goes over.
#[derive(Clone, Copy)]
pub(crate) enum Over<'a> {
    /// The blocks with something to step. (Not all in them is.)
    Busy(&'a Busy),
    /// The records with these numbers, each there once.
    These(&'a [u32]),
}

/// `look` at records of a slab and of the one beside it, and `put` what that
/// gives in their place. A look sees nothing of what is put. Returns what
/// the looks noted, by blocks, in the order of the slab.
pub(crate) fn pass_two<A, B, R, F>(
    over: Over,
    a: &mut [A],
    b: &mut [B],
    look: impl Fn(usize, &A, &mut F) -> Option<R> + Sync + Send,
    put: impl Fn(&mut A, &mut B, R) + Sync + Send,
) -> Vec<F>
where
    A: Send + Sync,
    B: Send,
    R: Send,
    F: Default + Send,
{
    match over {
        Over::Busy(busy) => {
            let work = |(k, (a, b)): (usize, (&mut [A], &mut [B]))| {
                let mut noted = F::default();
                for (i, (a, b)) in (k * BLOCK..).zip(a.iter_mut().zip(b)) {
                    if let Some(r) = look(i, a, &mut noted) {
                        put(a, b, r);
                    }
                }
                noted
            };
            if busy.len() < FEW {
                a.chunks_mut(BLOCK).zip(b.chunks_mut(BLOCK)).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
            } else {
                a.par_chunks_mut(BLOCK).zip(b.par_chunks_mut(BLOCK)).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
            }
        }
        Over::These(these) => {
            let seen = &*a;
            let work = |some: &[u32]| {
                let mut noted = F::default();
                let found: Vec<_> = some.iter().filter_map(|&i| Some((i, look(i as usize, &seen[i as usize], &mut noted)?))).collect();
                (found, noted)
            };
            let done: Vec<_> = if these.len() < FEW { these.chunks(SOME).map(work).collect() } else { these.par_chunks(SOME).map(work).collect() };
            let mut out = Vec::with_capacity(done.len());
            for (found, noted) in done {
                found.into_iter().for_each(|(i, r)| put(&mut a[i as usize], &mut b[i as usize], r));
                out.push(noted);
            }
            out
        }
    }
}

/// [`pass_two`] of one slab.
pub(crate) fn pass<A, R, F>(
    over: Over,
    a: &mut [A],
    look: impl Fn(usize, &A, &mut F) -> Option<R> + Sync + Send,
    put: impl Fn(&mut A, R) + Sync + Send,
) -> Vec<F>
where
    A: Send + Sync,
    R: Send,
    F: Default + Send,
{
    // (nothing takes no room, however often it is there)
    pass_two(over, a, &mut vec![(); a.len()], look, |a, (), r| put(a, r))
}

/// Only `look`, and return what that noted.
pub(crate) fn find<A, F>(over: Over, a: &[A], look: impl Fn(usize, &A, &mut F) + Sync + Send) -> Vec<F>
where
    A: Sync,
    F: Default + Send,
{
    let block = |k: usize, a: &[A]| {
        let mut noted = F::default();
        (k * BLOCK..).zip(a).for_each(|(i, a)| look(i, a, &mut noted));
        noted
    };
    let list = |some: &[u32]| {
        let mut noted = F::default();
        some.iter().for_each(|&i| look(i as usize, &a[i as usize], &mut noted));
        noted
    };
    match over {
        Over::Busy(busy) if busy.len() < FEW => a.chunks(BLOCK).enumerate().filter(|(k, _)| busy.holds(*k)).map(|(k, a)| block(k, a)).collect(),
        Over::Busy(busy) => a.par_chunks(BLOCK).enumerate().filter(|(k, _)| busy.holds(*k)).map(|(k, a)| block(k, a)).collect(),
        Over::These(these) if these.len() < FEW => these.chunks(SOME).map(list).collect(),
        Over::These(these) => these.par_chunks(SOME).map(list).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever a pass goes over, few or many, all of it is done once, what
    /// it notes comes in order, and the rest is left alone.
    #[test]
    fn a_pass_goes_over_what_is_busy_and_nothing_else() {
        for (len, every) in [(100, 1), (3000, 700), (9000, 2)] {
            let mut busy = Busy::default();
            let row: Vec<u32> = (0..len).collect();
            (0..len).filter(|i| i.is_multiple_of(every)).for_each(|i| busy.add(i));
            // (one that is no longer)
            busy.add(1);
            busy.drop(1);
            let due: Vec<u32> = (0..len).filter(|i| i.is_multiple_of(every)).collect();
            assert_eq!(busy.len(), due.len());
            let look = |i: usize, v: &u32, noted: &mut Vec<u32>| {
                assert_eq!(i as u32, *v);
                (i as u32).is_multiple_of(every).then(|| {
                    noted.push(i as u32);
                    v + 1_000_000
                })
            };
            let want: Vec<u32> = (0..len).map(|i| if i.is_multiple_of(every) { i + 1_000_000 } else { i }).collect();
            for over in [Over::Busy(&busy), Over::These(&due)] {
                let mut now = row.clone();
                let noted: Vec<u32> = pass(over, &mut now, look, |v, r| *v = r).into_iter().flatten().collect();
                assert_eq!(noted, due);
                assert_eq!(now, want);
            }
            for over in [Over::Busy(&busy), Over::These(&due)] {
                let found = find(over, &row, |i, _, out: &mut Vec<u32>| out.extend((i as u32).is_multiple_of(every).then_some(i as u32)));
                assert_eq!(found.concat(), due);
            }
        }
    }
}
