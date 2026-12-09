//! The generated valley with nothing but the built-in controls.
//!
//! ```text
//! cargo run --release -p papinvox-app --example hello_valley
//! ```
//!
//! Click into the window to look around. WASD walk, Space jumps, C crouches,
//! Shift runs, F switches to flying. The left button digs, the right button
//! builds with the material picked by the wheel. Escape pauses and lists the
//! controls; F5 saves and F9 loads.

use papinvox_app::prelude::*;

struct Valley;

impl Game for Valley {
    fn start(&mut self, engine: &mut Engine) {
        engine.status = "Hello valley! F5 saves, F9 loads".into();
    }
}

fn main() -> Result<(), String> {
    // 5 cm voxels start faster than the demo's 2.5 cm
    let config = Config { title: "Hello valley".into(), res: 2, ..Config::default() };
    // generator parameters rather than a built world: saves then store only
    // what changed
    run(config, || GenParams::at_res(papinvox_core::res()), Valley)
}
