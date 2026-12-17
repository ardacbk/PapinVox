//! Fire, glass and polished surfaces: a small hall at dusk.
//!
//! ```text
//! cargo run --release -p papinvox-app --example glass_hall
//! ```
//!
//! Torches burn on the pillars and a brazier in the middle of a polished
//! floor; the windows are clear, stained and frosted. T puts a torch where
//! you look, N moves the clock on by three hours. Cut a torch off its pillar
//! and it burns on where it falls; under water it goes out.
//!
//! The materials are ordinary registered ones: [`MaterialDef::burning`] for
//! a wick, [`MaterialDef::glass`] for a pane, [`MaterialDef::polished`] for
//! a floor or for metal.

use papinvox_app::prelude::*;
use papinvox_core::material::lookup;

/// Appearance recipes: `gloss` says how much of a polished material's shine
/// each spot keeps (the joints between the tiles have none).
const LOOKS: &str = "
look hall_tiles {
    let p = vec3(cell.x, 0, cell.z) / 60cm
    let edge = min(min(fract(p.x), 1 - fract(p.x)), min(fract(p.z), 1 - fract(p.z))) * 60cm
    let joint = 1 - step(1.3cm, edge)
    let dark = abs(fract((floor(p.x) + floor(p.z)) / 2) * 2)
    let vein = smoothstep(0.44, 0.5, noise(cell + noise(cell, 40cm) * 30cm, 23cm)) * (1 - smoothstep(0.5, 0.56, noise(cell + noise(cell, 40cm) * 30cm, 23cm)))
    gloss = 1 - joint
    albedo = mix(mix(#e6e0d2, #2d3238, dark) * (0.92 + 0.14 * noise(cell, 9cm)), mix(#b8ab98, #8d9399, dark), vein * 0.5) * (1 - 0.6 * joint)
}

look hall_iron {
    gloss = 0.5 + 0.5 * noise(cell, 7cm)
    albedo = mix(#3a3b40, #56565c, hash(cell))
}

look hall_wick {
    albedo = mix(#1c1310, #59301a, hash(cell))
    emission = vec3(2.2, 0.5, 0.06) * smoothstep(0.55, 0.95, noise(cell + vec3(0, time * 12cm, 0), 5cm))
}
";

const KEYS: [&str; 8] = ["hall_tiles", "hall_iron", "hall_wick", "hall_clear", "hall_frosted", "hall_ruby", "hall_cobalt", "hall_amber"];

fn materials() -> Result<(), String> {
    let of = |key: &str, color| MaterialDef::new(key, color);
    register(MaterialDef { density: 2700.0, hardness: 0.7, ..of(KEYS[0], [0.9, 0.88, 0.82]).polished(0.12, false) })?;
    register(MaterialDef { density: 7800.0, hardness: 0.9, ..of(KEYS[1], [0.33, 0.33, 0.35]).polished(0.45, true) })?;
    // the flame stands 32 cm over the wick
    register(MaterialDef { density: 400.0, ..of(KEYS[2], [0.3, 0.16, 0.1]).glowing([11.0, 5.2, 1.5]).burning(0.32) })?;
    // what is left of white light after 5 cm of the glass, and its frost
    register(of(KEYS[3], [0.86, 0.95, 0.93]).glass([0.90, 0.96, 0.94], 0.0))?;
    register(of(KEYS[4], [0.88, 0.94, 0.95]).glass([0.82, 0.90, 0.90], 0.75))?;
    register(of(KEYS[5], [0.8, 0.1, 0.12]).glass([0.85, 0.035, 0.05], 0.05))?;
    register(of(KEYS[6], [0.12, 0.25, 0.8]).glass([0.04, 0.14, 0.86], 0.05))?;
    register(of(KEYS[7], [0.95, 0.62, 0.15]).glass([0.93, 0.52, 0.06], 0.05))?;
    Ok(())
}

fn mat(key: &str) -> MaterialId {
    lookup(key).expect("registered in main")
}

/// A torch: a wooden shaft in an iron collar and the wick on top. Boxes in
/// cells from its foot.
fn torch(at: IVec3) -> Vec<(IVec3, IVec3, MaterialId)> {
    let r = papinvox_core::res();
    let h = (r / 2).max(1);
    let side = IVec3::new(h, 0, h);
    vec![
        (at - side, at + side + IVec3::Y * 4 * r, ids::POST),
        (at - side - IVec3::new(1, 0, 1) + IVec3::Y * 3 * r, at + side + IVec3::new(1, 0, 1) + IVec3::Y * (3 * r + h), mat("hall_iron")),
        (at - side + IVec3::Y * 4 * r, at + side + IVec3::Y * 5 * r, mat("hall_wick")),
    ]
}

/// The hall: 12 by 8 m, on a lawn with a pond behind it.
fn hall() -> World {
    let r = papinvox_core::res();
    let m = 10 * r;
    let chunks = (IVec3::new(24, 9, 24) * m + 31) / 32;
    let mut w = World::with_chunks(chunks);
    let size = chunks * 32;
    w.fill_box(IVec3::ZERO, IVec3::new(size.x, 2 * m - 1, size.z), ids::DIRT);
    w.fill_box(IVec3::new(0, 2 * m - 1, 0), IVec3::new(size.x, 2 * m, size.z), ids::GRASS);
    let (lo, hi) = (IVec3::new(6, 2, 8) * m, IVec3::new(18, 6, 16) * m);
    let wall = 2 * r;
    w.fill_box(lo - IVec3::new(wall, r, wall), hi + IVec3::new(wall, 0, wall), ids::SANDSTONE);
    w.fill_box(lo, hi, AIR);
    w.fill_box(lo - IVec3::Y * r, IVec3::new(hi.x, lo.y, hi.z), mat("hall_tiles"));
    // a glass roof between beams
    w.fill_box(IVec3::new(lo.x, hi.y, lo.z), hi + IVec3::Y * r, mat("hall_clear"));
    for i in 0..=6 {
        let x = lo.x + i * 2 * m;
        w.fill_box(IVec3::new(x - r, hi.y - r, lo.z - wall), IVec3::new(x + r, hi.y + 2 * r, hi.z + wall), ids::BEAM_Z);
    }
    // windows down the sunny side, one kind of glass each; leaded stained ones
    for i in 0..5 {
        let x = lo.x + m / 2 + i * (2 * m + 3 * r);
        let (a, b) = (IVec3::new(x, lo.y + 8 * r, hi.z), IVec3::new(x + 14 * r, hi.y - 8 * r, hi.z + wall));
        w.fill_box(a, b, AIR);
        let pane = (a + IVec3::Z * (wall / 2), b - IVec3::Z * (wall / 2 - (r / 2).max(1)));
        match i {
            1 | 3 => {
                let p = 3 * r + r / 2;
                for y in 0..(b.y - a.y + p - 1) / p {
                    for c in 0..4 {
                        let glass = ["hall_ruby", "hall_amber", "hall_cobalt", "hall_clear"][((c + y * 3 + y / 2 + i) % 4) as usize];
                        let q = IVec3::new(a.x + c * p, a.y + y * p, pane.0.z);
                        w.fill_box(q, IVec3::new(q.x + p, q.y + p, pane.1.z).min(pane.1), mat(glass));
                        // the lead between them
                        w.fill_box(q, IVec3::new(q.x + 1, q.y + p, pane.1.z).min(pane.1), mat("hall_iron"));
                        w.fill_box(q, IVec3::new(q.x + p, q.y + 1, pane.1.z).min(pane.1), mat("hall_iron"));
                    }
                }
            }
            4 => w.fill_box(pane.0, pane.1, mat("hall_frosted")),
            _ => w.fill_box(pane.0, pane.1, mat("hall_clear")),
        }
    }
    // a doorway at the end
    w.fill_box(IVec3::new(lo.x - wall, lo.y, 11 * m), IVec3::new(lo.x, lo.y + 24 * r, 13 * m), AIR);
    // pillars with a torch on a bracket on each
    for i in 0..4 {
        let x = lo.x + (3 * i + 2) * m - m / 2;
        for z in [lo.z + 2 * m, hi.z - 2 * m] {
            let h = 2 * r;
            w.fill_box(IVec3::new(x - h, lo.y, z - h), IVec3::new(x + h, hi.y - r, z + h), ids::BRICK);
            let out = if z < 12 * m { 1 } else { -1 };
            let foot = IVec3::new(x, lo.y + 15 * r, z + out * (h + r));
            w.fill_box(foot - IVec3::new(r / 2, r / 2, r), foot + IVec3::new(r / 2, 0, r), mat("hall_iron"));
            for (a, b, m) in torch(foot) {
                w.fill_box(a, b, m);
            }
        }
    }
    // the brazier: an iron bowl of embers
    let c = IVec3::new(12 * m, lo.y, 12 * m);
    let flat = |h: i32| IVec3::new(h, 0, h);
    w.fill_box(c - flat(r), c + flat(r) + IVec3::Y * 6 * r, mat("hall_iron"));
    w.fill_box(c - flat(3 * r) + IVec3::Y * 6 * r, c + flat(3 * r) + IVec3::Y * 8 * r, mat("hall_iron"));
    w.fill_box(c - flat(2 * r) + IVec3::Y * 7 * r, c + flat(2 * r) + IVec3::Y * 8 * r, ids::EMBER);
    // and the pond behind the windows
    w.fill_box(IVec3::new(8, 1, 18) * m, IVec3::new(16, 2, 22) * m, AIR);
    w.fill_box(IVec3::new(8, 1, 18) * m, IVec3::new(16 * m, 2 * m - r, 22 * m), ids::WATER);
    w.compact_all();
    w
}

struct Hall;

impl Game for Hall {
    fn start(&mut self, engine: &mut Engine) {
        engine.status = "T places a torch, N moves the clock on".into();
        engine.controls.materials = KEYS.iter().map(|k| mat(k)).collect();
        engine.day = Some(DayNight::at(17.2));
    }

    fn key(&mut self, engine: &mut Engine, key: KeyCode, pressed: bool) {
        match key {
            KeyCode::KeyT if pressed => {
                let Some(hit) = engine.pick(12.0) else { return };
                for (min, max, m) in torch(hit.cell + hit.normal) {
                    engine.edit(EditShape::Box { min, max }, m);
                }
            }
            KeyCode::KeyN if pressed => {
                if let Some(day) = &mut engine.day {
                    day.hour = (day.hour + 3.0) % 24.0;
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), String> {
    materials()?;
    let config = Config { title: "Glass hall".into(), res: 2, extra_looks: LOOKS.into(), ..Config::default() };
    run(config, hall, Hall)
}
