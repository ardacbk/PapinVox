//! Records in rows, worked through on all cores where there is work.
//!
//! The net's nodes and edges stay in their slots for as long as they are
//! there, and most of them lie still. A pass goes over the blocks of a row
//! that hold something to step, straight over the records themselves:
//! nothing is gathered first or put back after.

use rayon::prelude::*;

/// Records that a core takes up at a time.
const BLOCK: usize = 256;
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

/// Some records of a slab, picked out for a while.
#[derive(Default)]
pub(crate) struct Marks {
    on: Vec<bool>,
    busy: Busy,
}

impl Marks {
    /// Mark those of the records `among` that `picks` says yes to, and no
    /// other. Returns what it noted besides, by blocks.
    pub(crate) fn pick<A: Sync, F: Default + Send>(&mut self, among: &Busy, a: &[A], picks: impl Fn(usize, &A, &mut F) -> bool + Sync + Send) -> Vec<F> {
        self.clear();
        self.on.resize(a.len(), false);
        let found = pass(
            Over::Busy(among),
            &mut self.on,
            |i, _, (block, n, noted): &mut (usize, u16, F)| {
                *block = i / BLOCK;
                picks(i, &a[i], noted).then(|| *n += 1)
            },
            |on, ()| *on = true,
        );
        self.busy.blocks.resize(a.len().div_ceil(BLOCK), 0);
        self.busy.all = found.iter().map(|f| usize::from(f.1)).sum();
        found
            .into_iter()
            .map(|(block, n, noted)| {
                self.busy.blocks[block] = n;
                noted
            })
            .collect()
    }

    pub(crate) fn clear(&mut self) {
        for (on, n) in self.on.chunks_mut(BLOCK).zip(&mut self.busy.blocks) {
            if std::mem::take(n) > 0 {
                on.fill(false);
            }
        }
        self.busy.all = 0;
    }

    #[inline]
    pub(crate) fn has(&self, i: usize) -> bool {
        self.on[i]
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.busy.all == 0
    }
}

/// What a pass goes over.
#[derive(Clone, Copy)]
pub(crate) enum Over<'a> {
    /// The blocks with something to step. (Not all in them is.)
    Busy(&'a Busy),
    /// The records with a mark, and nothing else.
    Marked(&'a Marks),
}

impl<'a> Over<'a> {
    fn busy(self) -> &'a Busy {
        match self {
            Over::Busy(busy) => busy,
            Over::Marked(marks) => &marks.busy,
        }
    }

    #[inline]
    pub(crate) fn takes(self, i: usize) -> bool {
        match self {
            Over::Busy(_) => true,
            Over::Marked(marks) => marks.has(i),
        }
    }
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
    blocks(over, a, b, |from, a, b| {
        let mut noted = F::default();
        for (i, (a, b)) in (from..).zip(a.iter_mut().zip(b)) {
            if over.takes(i) {
                if let Some(r) = look(i, a, &mut noted) {
                    put(a, b, r);
                }
            }
        }
        noted
    })
}

/// Have `work` done on the blocks of a slab and of the one beside it that
/// hold something to step: it gets the number of a block's first record, and
/// has to ask [`Over::takes`] which are meant.
pub(crate) fn blocks<A: Send, B: Send, F: Send>(over: Over, a: &mut [A], b: &mut [B], work: impl Fn(usize, &mut [A], &mut [B]) -> F + Sync + Send) -> Vec<F> {
    let busy = over.busy();
    let work = |(k, (a, b)): (usize, (&mut [A], &mut [B]))| work(k * BLOCK, a, b);
    if busy.len() < FEW {
        a.chunks_mut(BLOCK).zip(b.chunks_mut(BLOCK)).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
    } else {
        a.par_chunks_mut(BLOCK).zip(b.par_chunks_mut(BLOCK)).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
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
    let busy = over.busy();
    let work = |(k, a): (usize, &[A])| {
        let mut noted = F::default();
        (k * BLOCK..).zip(a).filter(|(i, _)| over.takes(*i)).for_each(|(i, a)| look(i, a, &mut noted));
        noted
    };
    if busy.len() < FEW {
        a.chunks(BLOCK).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
    } else {
        a.par_chunks(BLOCK).enumerate().filter(|(k, _)| busy.holds(*k)).map(work).collect()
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
            let mut marks = Marks::default();
            // (what was marked before is no longer)
            for step in [every + 1, every] {
                marks.pick(&busy, &row, |i, _, (): &mut ()| (i as u32).is_multiple_of(step) && (i as u32).is_multiple_of(every));
            }
            assert_eq!((marks.busy.len(), marks.is_empty()), (due.len(), false));
            let want: Vec<u32> = (0..len).map(|i| if i.is_multiple_of(every) { i + 1_000_000 } else { i }).collect();
            for over in [Over::Busy(&busy), Over::Marked(&marks)] {
                let mut now = row.clone();
                let noted: Vec<u32> = pass(over, &mut now, look, |v, r| *v = r).into_iter().flatten().collect();
                assert_eq!(noted, due);
                assert_eq!(now, want);
            }
            let some = pass(
                Over::Marked(&marks),
                &mut row.clone(),
                |_, _, n: &mut u32| -> Option<()> {
                    *n += 1;
                    None
                },
                |_, ()| (),
            );
            assert_eq!(some.iter().sum::<u32>(), due.len() as u32, "only what is marked is looked at");
            for over in [Over::Busy(&busy), Over::Marked(&marks)] {
                let found = find(over, &row, |i, _, out: &mut Vec<u32>| out.extend((i as u32).is_multiple_of(every).then_some(i as u32)));
                assert_eq!(found.concat(), due);
            }
        }
    }
}
