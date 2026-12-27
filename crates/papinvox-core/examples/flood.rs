//! Time a flood: a lake that rises behind a dam and comes down on the land
//! below it. Run with cargo run --release -p papinvox-core --example flood
use glam::IVec3;
use papinvox_core::{
    material::ids::STONE,
    nature::Event,
    sim::{Command, Sim},
    world::{EditShape, World, CHUNK},
    VOXEL_M,
};
use std::time::Instant;

fn main() {
    let m = |x: f32, y: f32, z: f32| (glam::Vec3::new(x, y, z) / VOXEL_M).as_ivec3();
    let mut w = World::with_chunks(m(64.0, 12.8, 32.0) / CHUNK);
    // walls all round, a lake 16 m wide 1.6 m over the land, and a gap in
    // its dam. The land leads the water off at its far end.
    for (min, max) in [
        (m(0.0, 0.0, 0.0), m(60.0, 2.0, 32.0)),
        (m(0.0, 2.0, 0.0), m(16.8, 9.6, 0.8)),
        (m(0.0, 2.0, 0.0), m(0.8, 9.6, 17.6)),
        (m(0.0, 2.0, 16.8), m(16.8, 9.6, 17.6)),
        (m(16.0, 2.0, 0.0), m(16.8, 9.6, 6.4)),
        (m(16.0, 2.0, 11.2), m(16.8, 9.6, 17.6)),
        (m(16.0, 2.0, 6.4), m(16.8, 4.0, 11.2)),
        (m(16.0, 2.0, 0.0), m(60.0, 5.6, 0.8)),
        (m(16.0, 2.0, 31.2), m(60.0, 5.6, 32.0)),
        (m(16.0, 2.0, 17.6), m(16.8, 5.6, 32.0)),
    ] {
        w.apply_edit(1, EditShape::Box { min, max }, STONE);
    }
    let mut sim = Sim::new(w);
    sim.submit(Command::Nature(Event::Flood { a: m(4.4, 4.0, 4.0), b: m(4.4, 4.0, 13.0), m3_s: 50.0, seconds: 30.0 }));
    println!("{:>4} {:>8} {:>8} {:>9} {:>9} {:>16}", "s", "mean ms", "worst ms", "columns", "m3", "digest");
    for s in 0..40 {
        let (mut total, mut worst) = (0.0f64, 0.0f64);
        for _ in 0..60 {
            let t = Instant::now();
            sim.step();
            // (the water of a tick is worked out behind it)
            let _ = sim.water.stats;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            total += ms;
            worst = worst.max(ms);
        }
        let all = sim.water.litres_in(&sim.world, IVec3::ZERO, m(64.0, 12.8, 32.0)) as f64 / 1e3;
        println!("{s:>4} {:>8.2} {worst:>8.2} {:>9} {all:>9.1} {:016x}", total / 60.0, sim.water.stats.columns, sim.digest());
    }
}
