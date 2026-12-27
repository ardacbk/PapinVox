//! Whose turn it is to be worked out.
//!
//! How a structure bears its loads takes the threads up to a second, and when
//! the ground shakes under a village there is always one more that has
//! cracked. A round of cracks through a body that comes down takes them a few
//! hundredths of one, and has to be there before the body has moved on. In
//! one queue the second kind waited behind the first: a house that had been
//! shaken off its ground stood for twenty seconds, sixty ticks of waiting to
//! every five of work, while the cracks that it was to fall to pieces along
//! were still being found.
//!
//! So nothing is lined up. What asks to be worked out goes on asking until a
//! row of threads is free, and is worked out as it is then. One row is for
//! what is loose, the others are for what stands; who has nothing to ask lends
//! his to the other, but never for long.
//!
//! A row is taken for as long as the work takes, and not for whole ticks: of
//! what lies about after a house came down there are hundreds of pieces, each
//! of which is looked through in a millisecond.

use crate::crew::ROWS;
use crate::sim::TICK_HZ;

/// The row of what is loose.
const OWN: usize = ROWS - 1;
/// What takes no more ticks than this may be lent a row.
const SHORT: u64 = 6;

/// Microseconds in a tick.
pub(super) const TICK_US: u64 = 1_000_000 / TICK_HZ as u64;

/// Until when each row of threads has enough to do, in microseconds of the
/// world.
#[derive(Default)]
pub(super) struct Rows([u64; ROWS]);

impl Rows {
    /// A row for something that stands and takes so many ticks, and the tick
    /// by which it is done; None if it has to ask again. `lent`: nothing that
    /// is loose is asking.
    pub fn for_what_stands(&mut self, tick: u64, takes: u64, lent: bool) -> Option<(usize, u64)> {
        let all = if lent && takes <= SHORT { ROWS } else { OWN };
        self.take(0..all, tick, takes * TICK_US)
    }

    /// The same for something loose that takes so many microseconds, once those
    /// that stand had their turn.
    pub fn for_what_is_loose(&mut self, tick: u64, takes: u64) -> Option<(usize, u64)> {
        let first = if takes <= SHORT * TICK_US { 0 } else { OWN };
        self.take((first..ROWS).rev(), tick, takes)
    }

    /// (It begins in this tick, once the row is through with what it has.)
    fn take(&mut self, mut of: impl Iterator<Item = usize>, tick: u64, takes: u64) -> Option<(usize, u64)> {
        let now = tick * TICK_US;
        let row = of.find(|&row| self.0[row] < now + TICK_US)?;
        self.0[row] = self.0[row].max(now) + takes;
        Some((row, self.0[row].div_ceil(TICK_US)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However much there is to do about what stands, what is loose does not
    /// wait for it, and the other way round.
    #[test]
    fn nobody_waits_behind_what_takes_long() {
        let mut rows = Rows::default();
        let (mut stood, mut fell) = (0, 0);
        for tick in 0..600 {
            // more than anyone could do, of both
            while rows.for_what_stands(tick, 70, false).is_some() {
                stood += 70;
            }
            while rows.for_what_is_loose(tick, 5 * TICK_US).is_some() {
                fell += 5;
            }
        }
        assert!(stood >= 2 * 560 && fell >= 595, "{stood} and {fell} ticks of work");
    }

    /// A row that nobody else asks for is lent, for as long as it is not
    /// missed.
    #[test]
    fn a_row_is_lent_and_comes_back() {
        let mut rows = Rows::default();
        assert_eq!([0; ROWS].map(|_| rows.for_what_stands(7, SHORT, true).is_some()), [true; ROWS]);
        assert!(rows.for_what_is_loose(7, TICK_US).is_none());
        assert!(rows.for_what_is_loose(7 + SHORT, SHORT * TICK_US).is_some());
        let mut rows = Rows::default();
        while rows.for_what_stands(7, SHORT + 1, true).is_some() {}
        assert_eq!(rows.for_what_is_loose(7, (SHORT + 1) * TICK_US), Some((OWN, 8 + SHORT)));
        let mut rows = Rows::default();
        while rows.for_what_is_loose(7, (SHORT + 1) * TICK_US).is_some() {}
        assert!(rows.for_what_stands(7, 70, false).is_some());
    }

    /// Small things go by the dozen in a tick, and take the row for no longer
    /// than they last.
    #[test]
    fn what_is_small_takes_little_of_a_row() {
        let mut rows = Rows::default();
        while rows.for_what_stands(7, 70, false).is_some() {}
        let done: Vec<u64> = std::iter::from_fn(|| rows.for_what_is_loose(7, 1_000)).map(|(_, due)| due).collect();
        assert!(done.len() >= 16 && done.iter().filter(|d| **d == 8).count() >= 16, "{done:?}");
        assert!(rows.for_what_is_loose(8, 1_000).is_some());
    }
}
