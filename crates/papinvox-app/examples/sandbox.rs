//! A world built in code, and a game that adds its own keys.
//!
//! ```text
//! cargo run --release -p papinvox-app --example sandbox
//! ```
//!
//! On top of the built-in controls: B drops a wooden crate in front of you
//! (it falls, tumbles and floats in the pond), T grows a brick column where
//! you look, one layer every other tick. Cut the column at its foot and it
//! falls over as a body.
//!
//! It also adds two materials of its own: heavy copper with a green patina,
//! and a lantern that glows.

use papinvox_app::prelude::*;
use papinvox_core::material::lookup;

/// A flat island: a metre of stone, dirt, a grass top and a pond.
fn island() -> World {
    let m = Engine::cells_per_metre() as i32;
    // 24 m across, 8 m high
    let (side, height) = (24 * m, 8 * m);
    let chunks = IVec3::new(side / 32, height / 32 + 1, side / 32);
    let mut w = World::with_chunks(chunks);
    let s = chunks.x * 32;
    w.fill_box(IVec3::ZERO, IVec3::new(s, m, s), ids::STONE);
    w.fill_box(IVec3::new(0, m, 0), IVec3::new(s, 2 * m - 1, s), ids::DIRT);
    w.fill_box(IVec3::new(0, 2 * m - 1, 0), IVec3::new(s, 2 * m, s), ids::GRASS);
    // the pond: dug a metre deep, sand at the bottom, water up to 10 cm below the grass
    let (lo, hi) = (IVec3::new(4 * m, m, 14 * m), IVec3::new(10 * m, 2 * m, 20 * m));
    w.fill_box(lo, hi, AIR);
    w.fill_box(lo, IVec3::new(hi.x, lo.y + m / 5, hi.z), ids::SAND);
    w.fill_box(IVec3::new(lo.x, lo.y + m / 5, lo.z), IVec3::new(hi.x, hi.y - m / 10, hi.z), ids::WATER);
    // a copper post with a lantern on it, 4 m ahead of where the player starts
    let (copper, lantern) = (lookup("copper").expect("registered"), lookup("lantern").expect("registered"));
    let at = IVec3::new(s / 2 + 4 * m, 2 * m, s / 2);
    let h = m / 5;
    w.fill_box(at - IVec3::new(h, 0, h), at + IVec3::new(h, 2 * m, h), copper);
    w.fill_box(at + IVec3::new(-2 * h, 2 * m, -2 * h), at + IVec3::new(2 * h, 2 * m + 3 * h, 2 * h), lantern);
    w.compact_all();
    w
}

/// Appearance recipes for the two new materials (`crates/papinvox-render/assets/looks.txt` has the
/// language).
const LOOKS: &str = "
gradient patina_g = 0 #8a4f2a, 0.55 #b8743e, 0.8 #5f9a7c, 1 #7fc0a0

look copper {
    albedo = gradient(patina_g, noise(cell, 8cm) * 0.85 + hash(cell) * 0.15)
}

look lantern {
    albedo = vec3(1.0, 0.85, 0.55)
    emission = vec3(1.0, 0.7, 0.35) * (0.9 + 0.1 * sin(time * 3))
}
";

#[derive(Default)]
struct Sandbox {
    /// A column being built: its foot and how many layers are done.
    growing: Option<(IVec3, i32)>,
}

impl Game for Sandbox {
    fn start(&mut self, engine: &mut Engine) {
        engine.status = "B drops a crate · T grows a column · left dig · right build".into();
        let mine = ["copper", "lantern"].map(|k| lookup(k).expect("registered in main"));
        engine.controls.materials = vec![ids::PLANKS, ids::BRICK, ids::STONE, mine[0], mine[1], ids::WATER];
    }

    fn key(&mut self, engine: &mut Engine, key: KeyCode, pressed: bool) {
        if !pressed {
            return;
        }
        let m = Engine::cells_per_metre();
        match key {
            KeyCode::KeyB => {
                // half a metre of planks, three metres ahead
                let at = (engine.camera.pos + engine.camera.forward() * 3.0 * m).floor().as_ivec3();
                let n = (0.5 * m) as i32;
                let cells: Vec<(IVec3, MaterialId)> =
                    (0..n).flat_map(|z| (0..n).flat_map(move |y| (0..n).map(move |x| IVec3::new(x, y, z)))).map(|c| (at + c, ids::PLANKS)).collect();
                let id = engine.spawn_body(&cells);
                engine.status = format!("crate {id} dropped");
            }
            KeyCode::KeyT => {
                if let Some(hit) = engine.pick(20.0) {
                    self.growing = Some((hit.cell + IVec3::Y, 0));
                }
            }
            _ => {}
        }
    }

    fn tick(&mut self, engine: &mut Engine) {
        let Some((foot, done)) = &mut self.growing else { return };
        let m = Engine::cells_per_metre();
        let (height, r) = ((4.0 * m) as i32, (0.3 * m) as i32);
        if *done >= height {
            self.growing = None;
            return;
        }
        if engine.sim.tick.is_multiple_of(2) {
            let y = foot.y + *done;
            let shape = EditShape::Box { min: IVec3::new(foot.x - r, y, foot.z - r), max: IVec3::new(foot.x + r + 1, y + 1, foot.z + r + 1) };
            engine.edit(shape, ids::BRICK);
            *done += 1;
        }
    }
}

fn main() -> Result<(), String> {
    // own materials first: before the world and the renderer are built
    register(MaterialDef { density: 8900.0, ..MaterialDef::new("copper", [0.72, 0.45, 0.25]) })?;
    // a lantern gives off light: it lights what is around it, with shadows
    register(MaterialDef { density: 900.0, ..MaterialDef::new("lantern", [1.0, 0.85, 0.55]).glowing([4.0, 2.8, 1.2]) })?;
    let config = Config { title: "Sandbox".into(), res: 2, extra_looks: LOOKS.into(), ..Config::default() };
    run(config, island, Sandbox::default())
}
