//! Works of several commands, like a castle that goes up or is taken back.
//!
//! One is spread over ticks ([`Sim::submit_work`]) so that none takes long,
//! and begins when the one before it is done. Half of it may well hang in
//! the air, so nothing is asked for its support before the last of it
//! ([`Command::Underway`]). What is planned meanwhile goes by the land as it
//! will be then ([`Coming`]).
use super::*;
use crate::world::Swap;

/// Bricks that the commands of one work write in a tick
/// ([`Sim::submit_work`]), unless one has more by itself: a third of a tick's
/// time.
pub const WORK_SHARE: usize = 2000;

/// The longest a work may keep what it leaves hanging, ticks.
pub(super) const MAX_WORK: u64 = 60 * 60;

/// What the works under way are still to do to the land.
#[derive(Default)]
pub struct Coming {
    steps: Vec<TimedCommand>,
    /// What operations changed, for the undos among the steps.
    made: std::collections::HashMap<u64, UndoRecord>,
}

impl Coming {
    /// Do it to this copy of the land.
    pub fn finish(mut self, world: &mut World) {
        for c in self.steps {
            let (op_id, patches) = match &c.cmd {
                Command::Raise { op_id, cast } => (*op_id, cast.patches()),
                Command::Raze { op_id, cast } => (*op_id, world.left_of(cast)),
                Command::Undo { op_id, target } => match self.made.remove(target) {
                    Some(kept) => (*op_id, kept.restorable(world)),
                    None => continue,
                },
                _ => continue,
            };
            let cs = world.write_over(patches);
            self.made.insert(op_id, UndoRecord::new(&cs));
        }
    }
}

impl Sim {
    /// Schedule the commands of one work, like the parts of a castle: as many
    /// a tick as it has time for, after any work that still goes on. Nothing
    /// is asked for its support before the last of them.
    pub fn submit_work(&mut self, commands: Vec<Command>) {
        let now = self.next_tick();
        let begin = self.queue.iter().map(|c| c.tick).max().filter(|&t| t > now).map_or(now, |t| t + 1);
        let (mut tick, mut load) = (begin, 0);
        let mut timed = Vec::with_capacity(commands.len());
        for cmd in commands {
            let weight = self.weight(&cmd);
            if load > 0 && load + weight > WORK_SHARE {
                (tick, load) = (tick + 1, 0);
            }
            load += weight;
            timed.push((tick, cmd));
        }
        if tick > now {
            self.submit(Command::Underway { until: tick + 1 });
        }
        for (seq, (tick, cmd)) in timed.into_iter().enumerate() {
            if tick == now {
                self.submit(cmd);
            } else {
                self.submit_timed(TimedCommand { tick, seq: seq as u32, cmd });
            }
        }
    }

    /// About how many bricks a command writes.
    fn weight(&self, cmd: &Command) -> usize {
        match cmd {
            Command::Raise { cast, .. } | Command::Raze { cast, .. } => cast.parts().len(),
            Command::Undo { target, .. } => match self.history.get(*target) {
                Some(kept) => kept.swaps().chunk_by(|a, b| a.brick == b.brick).count(),
                // (it is still to come itself)
                None => self.queue.iter().find(|c| c.cmd.op_id() == Some(*target)).map_or(1, |c| self.weight(&c.cmd)),
            },
            _ => 1,
        }
    }

    /// What the undos still to come put back, by the operations they are for
    /// (a checkpoint keeps no other).
    pub(crate) fn to_take_back(&self) -> Vec<(u64, std::sync::Arc<Vec<Swap>>)> {
        let of = |c: &TimedCommand| if let Command::Undo { target, .. } = c.cmd { Some((target, self.history.get(target)?.swaps())) } else { None };
        let mut all: Vec<_> = self.queue.iter().filter_map(of).collect();
        all.sort_unstable_by_key(|(op, _)| *op);
        all.dedup_by_key(|(op, _)| *op);
        all
    }

    pub(crate) fn take_back_later(&mut self, kept: Vec<(u64, Vec<Swap>)>) {
        kept.into_iter().for_each(|(op, swaps)| self.history.insert(op, UndoRecord::Bricks(swaps.into())));
    }

    /// Bytes kept for undo, [`UNDO_ROOM`] at most.
    pub fn undo_bytes(&self) -> usize {
        self.history.bytes
    }

    /// Give undo this much room instead of [`UNDO_ROOM`].
    pub fn set_undo_room(&mut self, bytes: usize) {
        self.history.room = bytes;
    }

    /// Is operation `op` too long ago to be undone? Its record had to make
    /// room, and so had those of all before it.
    pub fn forgot(&self, op: u64) -> bool {
        let to_come = || self.queue.iter().any(|c| c.cmd.op_id() == Some(op));
        op <= self.history.forgotten && self.history.get(op).is_none() && !to_come()
    }

    /// The commands still to come, in no order.
    pub fn queued(&self) -> &[TimedCommand] {
        &self.queue
    }

    /// The works under way, to be done on a [`World::snapshot`] ahead of time.
    pub fn coming(&self) -> Coming {
        let mut steps: Vec<_> =
            self.queue.iter().filter(|c| matches!(c.cmd, Command::Raise { .. } | Command::Raze { .. } | Command::Undo { .. })).cloned().collect();
        steps.sort_by_key(|c| (c.tick, c.seq));
        let made = steps.iter().filter_map(|c| if let Command::Undo { target, .. } = c.cmd { Some((target, self.history.get(target)?.clone())) } else { None });
        Coming { made: made.collect(), steps }
    }

    /// Is a work of several commands ([`Sim::submit_work`]) still going on?
    pub fn at_work(&self) -> bool {
        self.queue.iter().any(|c| c.tick > self.tick || matches!(c.cmd, Command::Underway { .. })) || self.tick < self.underway
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stone on a hill of dirt, and the work that takes the hill away, in
    /// slices: operations 1 and up.
    fn hill() -> (Sim, Vec<Command>) {
        use crate::cast::{Cast, Stock};
        use crate::material::ids;
        use crate::world::BRICK;
        let mut w = World::with_chunks(IVec3::new(24, 5, 24));
        w.fill_box(IVec3::ZERO, IVec3::new(96, 3, 96) * BRICK, ids::DIRT);
        w.fill_box(IVec3::new(16, 3, 16) * BRICK, IVec3::new(80, 13, 80) * BRICK, ids::DIRT);
        w.fill_box(IVec3::new(40, 13, 40) * BRICK, IVec3::new(42, 15, 42) * BRICK, ids::STONE);
        let hill = (3..13).flat_map(|y| (16..80).flat_map(move |z| (16..80).map(move |x| IVec3::new(x, y, z))));
        let gone = Cast::of(hill.map(|b| (b, Stock { cut: [u64::MAX; BRICK as usize], ..Stock::EMPTY })));
        let slices = gone.slices(WORK_SHARE, |b| b.y).into_iter().map(std::sync::Arc::new);
        (Sim::new(w), (1..).zip(slices).map(|(op_id, cast)| Command::Raise { op_id, cast }).collect())
    }

    /// A save taken at any time of a work, or while what it changed is gone
    /// through, loads into the same future: what it left hanging falls on the
    /// same tick.
    #[test]
    fn a_work_saved_half_done_has_the_same_future() {
        let (mut sim, work) = hill();
        sim.submit_work(work);
        let p = crate::gen::GenParams { scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut saved = vec![];
        let mut ticks = 0;
        while sim.counters.detached_cells == 0 {
            if ticks % 4 == 0 || !sim.at_work() {
                let (back, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
                saved.push((ticks, back));
            }
            sim.step();
            ticks += 1;
            for (from, back) in &mut saved {
                back.step();
                let seen = |s: &Sim| (s.world.content_hash(), s.counters.detached_cells, s.support_jobs().len());
                assert_eq!(seen(back), seen(&sim), "saved at {from}, {ticks} ticks on");
            }
            assert!(ticks < 200, "the stone never falls");
        }
        assert!(saved.len() > 6, "saved {} times", saved.len());
    }

    /// A hill is taken away over several ticks, from its foot up. All of it
    /// goes with the work, and nothing falls while the rest still hangs
    /// there. What the work leaves in the air falls when it is done. It is
    /// taken back as it went, and a save in the middle of that goes on.
    #[test]
    fn nothing_falls_while_a_work_is_half_done() {
        use crate::material::ids;
        use crate::world::{BRICK, CELLS_PER_BRICK};
        let (mut sim, work) = hill();
        let ops = 1..=work.len() as u64;
        sim.submit_work(work);
        let high = |sim: &Sim| (3..13).filter(|y| sim.world.material(IVec3::new(79, *y, 79) * BRICK) != AIR).count();
        let mut ticks = 0;
        while sim.at_work() {
            assert_eq!((sim.counters.detached_cells, sim.counters.crumbled_cells), (0, 0), "{ticks} ticks on");
            sim.step();
            ticks += 1;
        }
        assert!(ticks > 15 && high(&sim) == 0, "{ticks} ticks, {} layers left", high(&sim));
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.counters.detached_cells, 8 * CELLS_PER_BRICK as u64, "the stone that stood on it");
        // (it would dent the dirt as the hill comes and goes under it, which
        // no work tells of)
        sim.bodies.clear();
        // taken back at one go, and the same once more behind it
        let undo = |from: u64| ops.clone().rev().map(|k| Command::Undo { op_id: from + k, target: k + if from > 100 { 100 } else { 0 } }).collect();
        sim.submit_work(undo(100));
        sim.submit_work(undo(200));
        sim.submit_work(ops.clone().map(|k| Command::Undo { op_id: 300 + k, target: 200 + k }).collect());
        for _ in 0..10 {
            sim.step();
        }
        assert!(sim.at_work() && high(&sim) > 0);
        let mut ahead = sim.world.snapshot();
        sim.coming().finish(&mut ahead);
        let p = crate::gen::GenParams { scene: crate::gen::Scene::Stored, ..Default::default() };
        let (mut again, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
        assert!(again.at_work());
        for sim in [&mut sim, &mut again] {
            while sim.at_work() {
                sim.step();
            }
            assert_eq!((high(sim), sim.world.material(IVec3::new(40, 8, 40) * BRICK)), (10, ids::DIRT));
        }
        assert_eq!([again.world.content_hash(), ahead.content_hash()], [sim.world.content_hash(); 2]);
        assert_eq!(sim.counters.detached_cells, 8 * CELLS_PER_BRICK as u64);
    }
}
