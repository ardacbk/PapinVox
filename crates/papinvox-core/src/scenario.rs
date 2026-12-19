//! Acceptance flow: open the channel, the water runs from the reservoir
//! into the basin, the walkway's post is cut and the plank drifts downstream.

use crate::gen::AcceptanceLayout;
use crate::sim::{Command, TimedCommand};
use crate::world::{EditShape, AIR};
use glam::IVec3;

/// Tick at which the dam is dug away.
pub const OPEN_TICK: u64 = 30;
/// Tick at which the walkway's post is cut (the channel is flowing by then).
pub const CUT_TICK: u64 = 900;

/// The two edits of the acceptance flow, at `res` cells per 10 cm.
pub fn acceptance_commands(res: i32) -> Vec<TimedCommand> {
    let l = AcceptanceLayout::at_res(res);
    let dig = |tick, op_id, (min, max): (IVec3, IVec3)| TimedCommand {
        tick,
        seq: 0,
        cmd: Command::Edit { op_id, shape: EditShape::Box { min, max }, material: AIR },
    };
    vec![dig(OPEN_TICK, 1, l.dam), dig(CUT_TICK, 2, l.post)]
}

/// Water units inside a box of cells (summed over the water cells it covers).
pub fn water_in(sim: &crate::sim::Sim, (lo, hi): (IVec3, IVec3)) -> i64 {
    let (a, b) = (crate::water::wcell(lo), crate::water::wcell(hi - IVec3::ONE));
    let mut n = 0i64;
    for z in a.z..=b.z {
        for y in a.y..=b.y {
            for x in a.x..=b.x {
                n += sim.water.vol(IVec3::new(x, y, z)) as i64;
            }
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::sim::Sim;

    fn start() -> (GenParams, Sim) {
        let p = GenParams::acceptance(1);
        let mut sim = Sim::new(generate_world(&p));
        for c in acceptance_commands(1) {
            sim.submit_timed(c);
        }
        (p, sim)
    }

    /// No water in the basin before the channel opens, water after;
    /// cutting the last support makes exactly one plank body, which moves
    /// downstream (+x).
    #[test]
    fn p12_t01_end_to_end() {
        let (_, mut sim) = start();
        let l = AcceptanceLayout::at_res(1);
        let total = sim.water.total;
        while sim.tick < OPEN_TICK {
            sim.step();
        }
        assert_eq!(water_in(&sim, l.basin), 0, "basin must be dry before the channel opens");
        while sim.tick < CUT_TICK {
            sim.step();
        }
        let basin_at_cut = water_in(&sim, l.basin);
        let channel_at_cut = water_in(&sim, l.channel);
        println!("at the cut (tick {CUT_TICK}): basin {basin_at_cut} units, channel {channel_at_cut} units, reservoir {}", water_in(&sim, l.reservoir));
        assert!(basin_at_cut > 0, "water must reach the basin");
        assert!(channel_at_cut > 0, "the channel must be flowing when the post is cut");
        sim.step(); // the cut
                    // the walkway leaves the world a few ticks later (a big part: see
                    // sim::PUBLISH_DELAY)
        for _ in 0..1 + crate::sim::PUBLISH_DELAY {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1, "exactly one body: the plank walkway");
        let b = &sim.bodies[0];
        let deck_cells = (l.deck.1 - l.deck.0).element_product() as usize;
        assert_eq!(b.solid, deck_cells, "the body is the walkway, all of it");
        assert!(b.cells.iter().all(|m| m == crate::world::AIR || m == crate::material::ids::PLANKS));
        let x0 = b.com_world().x;
        let mut log = vec![];
        for k in 0..600 {
            sim.step();
            if k % 100 == 99 {
                let b = &sim.bodies[0];
                log.push(format!(
                    "+{} ticks: dx {:+.2} m, y {:.2} m, submerged {:.0} %",
                    k + 1,
                    (b.com_world().x - x0) * crate::body::cell_m(),
                    b.com_world().y * crate::body::cell_m(),
                    100.0 * sim.water_forces.first().map_or(0.0, |w| w.fraction)
                ));
            }
        }
        for line in &log {
            println!("{line}");
        }
        let dx = (sim.bodies[0].com_world().x - x0) * crate::body::cell_m();
        assert!(dx > 0.5, "plank should drift downstream, moved {dx:.2} m");
        assert_eq!(sim.water.held(), total, "water volume is conserved");
        println!("basin after: {} units", water_in(&sim, l.basin));
    }

    /// Save while the water flows and the plank drifts, load. At the
    /// first tick solid cells, water and body id match; after 300 physics
    /// ticks the plank is within 0.1 m of the uninterrupted run.
    #[test]
    fn p12_t02_half_finished_session() {
        for rule in [7, crate::sim::SUPPORT_REV] {
            half_finished_session(rule);
        }
    }

    fn half_finished_session(rule: u8) {
        let (p, mut a) = start();
        a.support_rev = rule;
        while a.tick < CUT_TICK + 120 {
            a.step();
        }
        assert!(a.water.active_count() > 0 && !a.bodies[0].sleeping, "save mid-flow with a moving plank");
        let bytes = crate::save::write_checkpoint(&a, &p);
        let (mut b, info) = crate::save::read_checkpoint(&bytes).unwrap();
        println!("checkpoint {} bytes, {} changed chunks", info.bytes, info.changed_chunks);
        a.step();
        b.step();
        let solid = |s: &Sim| s.world.material_counts().iter().filter(|(m, _)| crate::material::blocks_ray(**m)).map(|(_, n)| *n).sum::<u64>();
        assert_eq!(solid(&a), solid(&b), "solid cells at the first tick");
        assert_eq!(a.water.total, b.water.total, "water at the first tick");
        assert_eq!(a.water.state_hash(), b.water.state_hash(), "water at the first tick");
        assert_eq!(a.bodies.iter().map(|x| x.id).collect::<Vec<_>>(), b.bodies.iter().map(|x| x.id).collect::<Vec<_>>(), "body ids");
        let mut worst = 0f32;
        for _ in 0..300 {
            a.step();
            b.step();
            worst = worst.max((a.bodies[0].com_world() - b.bodies[0].com_world()).length() * crate::body::cell_m());
        }
        println!(
            "plank gap over 300 ticks after the load: worst {worst:.4} m; world same {}, water same {}",
            a.world.content_hash() == b.world.content_hash(),
            a.water.state_hash() == b.water.state_hash()
        );
        assert!(worst <= 0.1, "plank {worst:.3} m from the uninterrupted run");
        assert_eq!(a.water.held(), b.water.held());
        if rule < 8 {
            // from rule 8 on the plank stands in the way of the water, and
            // after its first contact a loaded plank is only that close to
            // the one that went on (the solver's contact cache is not saved)
            assert_eq!(a.water.state_hash(), b.water.state_hash());
        }
    }
}
