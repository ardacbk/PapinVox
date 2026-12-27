//! The searches under way while the land goes on changing.
//!
//! What is taken out of the land holds nothing up. So a search that looked at
//! it goes on with the land as it was: what it finds loose there is loose
//! all the same, less what was taken out of it by then ([`Prepared::follow`]),
//! and what is loose only now is asked after by a search of its own. Only
//! something put in where it looked may hold the part up. Then it starts over.
//!
//! A blow to something that was found loose already asks nothing new: it falls
//! anyway, less what the blow took and in as many pieces as that left. So that
//! question waits until the part has left the land ([`Search::is_answered`]).

use super::parts::{Prepared, Ready};
use super::{carries, SupportJob};
use crate::bits::{and, any, less, Bits, ALL};
use crate::crew::Task;
use crate::material::{blocks_ray, ids};
use crate::world::{Swap, World, BRICK};
use glam::IVec3;
use std::sync::Arc;

/// A search, and its parts once they are found.
pub(crate) struct Search {
    pub job: SupportJob,
    /// The tick it was asked for.
    pub since: u64,
    pub ready: Option<Ready>,
    /// The land it goes by, if it looked at something that has changed.
    pub past: Option<Past>,
}

/// The land as it was, and what changed since, in order.
pub(crate) struct Past {
    pub land: Arc<World>,
    pub since: Vec<Swap>,
}

/// May what this put in hold something up? (What burns down does not, though
/// embers count as solid.)
fn props(r: &Swap) -> bool {
    let turned = carries(r.new) && !carries(r.old) && !matches!(r.new, ids::EMBER | ids::CHAR);
    blocks_ray(r.new) && (!blocks_ray(r.old) || turned)
}

/// Does this change concern a search at all?
pub(crate) fn solid(r: &Swap) -> bool {
    r.old != r.new && (blocks_ray(r.old) || blocks_ray(r.new))
}

impl Search {
    pub(crate) fn new(job: SupportJob, since: u64) -> Self {
        Self { job, since, ready: None, past: None }
    }

    /// Has it looked at any of these cells?
    fn read(&self) -> impl Fn(&Swap) -> bool + use<> {
        let (a, b) = self.job.read_box();
        move |r| {
            let (f, l) = crate::bits::span(&r.cells);
            (r.brick * BRICK + f).cmple(b).all() && (r.brick * BRICK + l).cmpge(a).all()
        }
    }

    pub(crate) fn start_over(&mut self) {
        self.job.restart();
        let was = (self.ready.take(), self.past.take());
        if was.0.is_some() || was.1.is_some() {
            // (a house that was built already takes a while to let go of)
            crate::crew::spawn(move || drop(was));
        }
    }

    /// The last of the `changes` since it last looked at the `land`, those
    /// after the first `known`, are news to it. `went_on`: it has looked at
    /// more since it heard of the others.
    fn heed(&mut self, land: Option<&Arc<World>>, changes: &[Swap], known: usize, went_on: bool) {
        if self.job.units == 0 {
            return;
        }
        if let Some(past) = &mut self.past {
            past.since.extend(&changes[known..]);
        } else if changes[known..].iter().any(self.read()) {
            let land = land.expect("it looked at some land").clone();
            self.past = Some(Past { land, since: changes.to_vec() });
        }
        // (it may have come only now to where something was put in before)
        let read = self.read();
        let news = |p: &Past| if went_on { 0 } else { p.since.len() - (changes.len() - known) };
        if self.past.as_ref().is_some_and(|p| p.since[news(p)..].iter().any(|r| props(r) && read(r))) {
            self.start_over();
        }
    }

    /// What an older search found has left the land. If this one looked at it
    /// too it looks again, rather than go all over what is gone.
    pub(crate) fn part_left(&mut self, cells: &[Swap]) {
        if self.job.units == 0 {
            // (it looks at the land as it is when its turn comes)
        } else if cells.iter().any(self.read()) {
            self.start_over();
        } else if let Some(past) = &mut self.past {
            past.since.extend(cells);
        }
    }

    /// Is all that it asks after part of what the `older` ones found loose,
    /// and that is on its way out of the `land`?
    fn is_answered(&self, older: &[Search], land: &World) -> bool {
        let leaving: Vec<&SupportJob> = older.iter().filter(|s| s.ready.is_some()).map(|s| &s.job).collect();
        if leaving.is_empty() || self.job.units > 0 || self.job.of_work() {
            return false;
        }
        let mut asks = false;
        let mut is_leaving = |(b, cells): &(IVec3, Bits)| {
            let solid = and(cells, &land.brick(*b).map_or(ALL, |brick| brick.bits_where(&blocks_ray)));
            asks |= any(&solid);
            !any(&leaving.iter().fold(solid, |left, job| less(&left, &job.loose().of(*b))))
        };
        self.job.seeds().cells().iter().all(&mut is_leaving) && asks
    }

    /// Is it still to be looked into?
    pub(crate) fn open(&self) -> bool {
        self.ready.is_none()
    }
}

/// The searches handed to another thread for this tick's units.
#[derive(Default)]
pub(crate) struct Flight {
    pub running: Option<Task<Vec<Search>>>,
    pub landed: Vec<Search>,
    /// The land they were given last, and what is solid or was and changed
    /// since. Those that landed know of the first so many.
    pub land: Option<Arc<World>>,
    pub changes: Vec<Swap>,
    known: usize,
}

impl Flight {
    /// Are there searches that were not taken home yet?
    pub(crate) fn away(&self) -> bool {
        self.running.is_some() || !self.landed.is_empty()
    }

    /// Off they go, `units` of work for them all, the oldest first.
    pub(crate) fn launch(&mut self, mut searches: Vec<Search>, land: World, units: u64) {
        let land = Arc::new(land);
        self.rest();
        self.land = Some(land.clone());
        self.running = Some(Task::new(move || {
            let mut left = units;
            for i in 0..searches.len() {
                if left == 0 {
                    break;
                }
                let (older, on) = searches.split_at_mut(i);
                let s = &mut on[0];
                if !s.open() || s.is_answered(older, &land) {
                    continue;
                }
                let land = s.past.as_ref().map_or(&land, |p| &p.land);
                // the last step may go a little past its share
                left = left.saturating_sub(s.job.run(land, left));
            }
            searches
        }));
    }

    /// Wait for the searches, and tell them what changed meanwhile.
    pub(crate) fn settle(&mut self) {
        if let Some(h) = self.running.take() {
            self.landed = h.wait();
        }
        for s in &mut self.landed {
            s.heed(self.land.as_ref(), &self.changes, self.known, true);
        }
        self.known = self.changes.len();
    }

    /// The land changed so. Those `at_home` hear of it at once.
    pub(crate) fn note(&mut self, swaps: impl Iterator<Item = Swap>, at_home: &mut [Search]) {
        let known = self.changes.len();
        self.changes.extend(swaps);
        if self.changes.len() > known {
            at_home.iter_mut().for_each(|s| s.heed(self.land.as_ref(), &self.changes, known, false));
        }
    }

    /// There is nothing left to search: let go of the land.
    pub(crate) fn rest(&mut self) {
        if let Some(land) = self.land.take() {
            // (all that has changed in it since goes with it)
            crate::crew::spawn(move || drop(land));
        }
        self.changes.clear();
        self.known = 0;
    }
}

/// Questions that come faster than they are answered wait as one behind the
/// search that is at work. (A whole work is a question of its own: what it
/// changed is much to go through.)
pub(crate) fn queue_up(searches: &mut Vec<Search>) {
    if !searches.iter().any(|s| s.open() && s.job.units > 0) {
        return;
    }
    let mut waiting = searches.extract_if(.., |s| s.open() && s.job.units == 0 && !s.job.of_work()).collect::<Vec<_>>();
    let Some(mut last) = waiting.pop() else { return };
    for older in waiting.into_iter().rev() {
        last.since = last.since.min(older.since);
        last.job.take_over(older.job);
    }
    searches.push(last);
}

/// The parts of a search as [`Prepared`], on the land it went by.
pub(crate) fn build(land: &World, parts: &[super::CellSet], blow: Option<IVec3>) -> Prepared {
    Prepared { blow, ..Prepared::new(land, parts) }
}
