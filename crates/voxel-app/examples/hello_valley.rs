//! The generated valley with nothing but the built-in controls.
//!
//! ```text
//! cargo run --release -p voxel-app --example hello_valley
//! ```
//!
//! Click into the window to look around. WASD walk, Space jumps, C crouches,
//! Shift runs, F switches to flying. The left button digs, the right button
//! builds with the material picked by the wheel. Escape frees the mouse.

use voxel_app::prelude::*;

struct Valley;

impl Game for Valley {
    fn start(&mut self, engine: &mut Engine) {
        engine.status = "click to look · WASD walk · F fly · left dig · right build · Esc frees the mouse".into();
    }
}

fn main() -> Result<(), String> {
    // 5 cm voxels start faster than the demo's 2.5 cm
    let config = Config { title: "Hello valley".into(), res: 2, ..Config::default() };
    run(config, || generate_world(&GenParams::at_res(voxel_core::res())), Valley)
}
