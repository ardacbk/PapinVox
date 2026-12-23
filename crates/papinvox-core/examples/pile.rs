//! Time the simulation with many small loose bodies: rubble poured into a
//! walled yard. Run with cargo run --release -p papinvox-core --example pile
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    material::ids::STONE,
    sim::Sim,
    world::{EditShape, World},
    RES,
};
use std::time::Instant;

/// A yard 6.4 m wide with walls 1 m high and `n` pieces of 1 to 8 dm³
/// hanging over it.
fn yard(n: usize) -> Sim {
    let mut w = World::with_chunks(IVec3::new(16, 20, 16));
    let mut fill = |min: [i32; 3], max: [i32; 3]| w.apply_edit(1, EditShape::Box { min: IVec3::from(min) * RES, max: IVec3::from(max) * RES }, STONE);
    fill([0, 0, 0], [64, 4, 64]);
    for (min, max) in [([0, 4, 0], [64, 14, 2]), ([0, 4, 62], [64, 14, 64]), ([0, 4, 0], [2, 14, 64]), ([62, 4, 0], [64, 14, 64])] {
        fill(min, max);
    }
    let mut sim = Sim::new(w);
    for i in 0..n as i32 {
        // 14 x 14 to a layer, 40 cm apart, the layers 30 cm apart
        let at = IVec3::new(5 + (i % 14) * 4, 16 + (i / 196) * 3, 5 + ((i / 14) % 14) * 4) * RES;
        let size = [IVec3::ONE, IVec3::new(2, 1, 1), IVec3::new(2, 1, 2), IVec3::splat(2)][(i as usize * 7 + i as usize / 14) % 4] * RES;
        // every third piece of more than one decimetre lacks a corner
        let corner = i % 3 == 0 && size != IVec3::splat(RES);
        let cells: Vec<_> = (0..size.element_product())
            .map(|k| IVec3::new(k % size.x, (k / size.x) % size.y, k / (size.x * size.y)))
            .filter(|c| !corner || c.max_element() >= RES)
            .map(|c| (at + c, STONE))
            .collect();
        let mut b = VoxelBody::from_world_cells(0, &cells);
        b.angvel = Vec3::new(0.3, 0.1, 0.2) * ((i % 5) as f32 - 2.0);
        sim.spawn_body(b);
    }
    sim
}

fn main() {
    println!("{:>6} {:>10} {:>10} {:>10} {:>10} {:>7}", "bodies", "mean ms", "worst ms", "rapier ms", "sync ms", "awake");
    for n in [250, 500, 1000, 2000, 4000] {
        let mut sim = yard(n);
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
            "{:>6} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {awake:>7}",
            sim.bodies.len(),
            total / ticks as f64,
            worst,
            rapier as f64 / ticks as f64 / 1e3,
            sync as f64 / ticks as f64 / 1e3
        );
    }
}
