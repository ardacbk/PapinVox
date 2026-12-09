//! Game logic without a window or a GPU: the same [`Engine`] and [`Game`]
//! hooks, stepped by hand. Useful for tests, servers and replays.
//!
//! ```text
//! cargo run --release -p papinvox-app --example headless
//! ```
//!
//! Sand blocks rain onto a stone floor for ten seconds of game time; the
//! run prints the state digest, which is the same on every machine.

use papinvox_app::prelude::*;

struct Rain {
    dropped: u32,
}

impl Game for Rain {
    fn tick(&mut self, engine: &mut Engine) {
        // twice a second, a 30 cm block of sand from 4 m up, at a spot that
        // follows a fixed pattern
        if !engine.sim.tick.is_multiple_of(30) {
            return;
        }
        // integer arithmetic only: the same spots on every platform
        let r = papinvox_core::res();
        let i = self.dropped as i32;
        let at = IVec3::new(30 + (i * 37) % 60, 40, 30 + (i * 53) % 60) * r;
        let n = 3 * r;
        let cells: Vec<(IVec3, MaterialId)> = (0..n * n * n).map(|k| (at + IVec3::new(k % n, k / n % n, k / (n * n)), ids::SAND)).collect();
        engine.spawn_body(&cells);
        self.dropped += 1;
    }
}

fn main() -> Result<(), String> {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 2, 4));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 5, 128), ids::STONE);
    world.compact_all();
    let mut engine = Engine::new(world)?;
    let mut game = Rain { dropped: 0 };
    for _ in 0..600 {
        engine.step(&mut game);
    }
    let resting = engine.sim.bodies.iter().filter(|b| b.linvel.length() < 0.1).count();
    println!("{} blocks dropped, {} bodies, {resting} at rest, digest {:016x}", game.dropped, engine.sim.bodies.len(), engine.sim.digest());
    Ok(())
}
