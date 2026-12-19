//! Time the simulation with many small loose bodies: rubble poured into a
//! walled yard. Run with cargo run --release -p papinvox-core --example pile
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    material::ids::STONE,
    sim::Sim,
    world::{EditShape, World},
};
use std::time::Instant;

/// A yard of 6.4 m with walls 1 m high and `n` pieces of 1 to 8 cells
/// hanging over it.
fn yard(n: usize, rule: u8) -> Sim {
    papinvox_core::set_res(1);
    let mut w = World::with_chunks(IVec3::new(2, 8, 2));
    w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: IVec3::new(64, 4, 64) }, STONE);
    for (min, max) in [((0, 0), (64, 2)), ((0, 62), (64, 64)), ((0, 0), (2, 64)), ((62, 0), (64, 64))] {
        w.apply_edit(2, EditShape::Box { min: IVec3::new(min.0, 4, min.1), max: IVec3::new(max.0, 14, max.1) }, STONE);
    }
    let mut sim = Sim::new(w);
    sim.support_rev = rule;
    for i in 0..n as i32 {
        // 14 x 14 to a layer, 4 cells apart, the layers 3 cells apart
        let at = IVec3::new(5 + (i % 14) * 4, 16 + (i / 196) * 3, 5 + ((i / 14) % 14) * 4);
        let size = [IVec3::ONE, IVec3::new(2, 1, 1), IVec3::new(2, 1, 2), IVec3::splat(2)][(i as usize * 7 + i as usize / 14) % 4];
        // every third piece of more than one cell lacks a corner
        let cells: Vec<_> = (0..size.x * size.y * size.z)
            .filter(|&k| k > 0 || i % 3 != 0 || size == IVec3::ONE)
            .map(|k| (at + IVec3::new(k % size.x, (k / size.x) % size.y, k / (size.x * size.y)), STONE))
            .collect();
        let mut b = VoxelBody::from_world_cells(0, &cells);
        b.angvel = Vec3::new(0.3, 0.1, 0.2) * ((i % 5) as f32 - 2.0);
        sim.spawn_body(b);
    }
    sim
}

fn main() {
    println!("{:>5} {:>6} {:>10} {:>10} {:>10} {:>10} {:>7}", "rule", "bodies", "mean ms", "worst ms", "rapier ms", "sync ms", "awake");
    for n in [250, 500, 1000, 2000, 4000] {
        // rule 6 collides every piece as a grid of cells, rule 7 the small ones as boxes
        for rule in [6, papinvox_core::sim::SUPPORT_REV] {
            if rule == 6 && n > 2000 {
                continue;
            }
            let mut sim = yard(n, rule);
            let (mut total, mut worst, mut rapier, mut sync) = (0.0f64, 0.0f64, 0u64, 0u64);
            let ticks = 600;
            for _ in 0..ticks {
                let t = Instant::now();
                sim.step();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                total += ms;
                worst = worst.max(ms);
                rapier += sim.rigid.stats.last_step_us;
                sync += sim.rigid.stats.last_sync_us;
            }
            let awake = sim.bodies.iter().filter(|b| !b.sleeping).count();
            println!(
                "{rule:>5} {:>6} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {awake:>7}",
                sim.bodies.len(),
                total / ticks as f64,
                worst,
                rapier as f64 / ticks as f64 / 1e3,
                sync as f64 / ticks as f64 / 1e3
            );
        }
    }
}
