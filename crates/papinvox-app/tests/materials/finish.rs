//! Glass, polish and flames on the GPU, with a test's own materials.
//! Skipped without an adapter.

use papinvox_app::prelude::*;
use papinvox_app::Offscreen;
use papinvox_render::FrameSettings;

pub(crate) const SIZE: (u32, u32) = (160, 120);

/// The materials of these tests, registered once, and the turn on the GPU.
pub(crate) fn turn() -> (std::sync::MutexGuard<'static, ()>, [MaterialId; 6]) {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let of = |key: &str, c| MaterialDef::new(key, c);
    let ids = [
        of("ruby", [0.8, 0.1, 0.1]).glass([0.9, 0.05, 0.05], 0.0),
        of("milk", [0.9, 0.9, 0.9]).glass([0.9, 0.9, 0.9], 1.0),
        of("mirror", [0.9, 0.9, 0.9]).polished(0.0, true),
        of("dull", [0.9, 0.9, 0.9]),
        of("wick", [0.1, 0.1, 0.1]).glowing([9.0, 4.0, 1.0]).burning(0.6),
        of("coal", [0.1, 0.1, 0.1]).glowing([9.0, 4.0, 1.0]),
    ]
    .map(|d| register(d).unwrap());
    (guard, ids)
}

/// One world and its renderer, changed and photographed by turns.
pub(crate) struct Stage {
    pub(crate) engine: Engine,
    off: Offscreen,
}

impl Stage {
    /// None without an adapter.
    pub(crate) fn new(world: World, sun: Vec3) -> Option<Self> {
        let mut engine = Engine::new(world).unwrap();
        // Measure the rendered scene. The default input is uncaptured,
        // which would composite the pause menu across these pixels.
        engine.input.captured = true;
        engine.controls.editing = false;
        engine.controls.carrying = false;
        engine.controls.messages = false;
        let off = match Offscreen::new(&mut engine, SIZE, &Config { render_scale: 1.0, ..Default::default() }) {
            Ok(off) => off,
            Err(e) if e == "no GPU adapter" => {
                eprintln!("render test skipped: {e}");
                return None;
            }
            Err(e) => panic!("offscreen renderer: {e}"),
        };
        engine.settings =
            FrameSettings { sun_dir: sun.normalize(), grass: false, clouds: 0.0, taa: false, bloom: false, shafts: false, sway: 0.0, ..Default::default() };
        Some(Self { engine, off })
    }

    fn fill(&mut self, min: IVec3, max: IVec3, mat: MaterialId) {
        self.engine.edit(EditShape::Box { min, max }, mat);
        self.engine.step(&mut ());
    }

    /// The view from `eye` after `ticks` more of them.
    pub(crate) fn shoot(&mut self, eye: Vec3, at: Vec3, ticks: u32) -> Vec<u8> {
        self.engine.camera = Camera::look_at(eye, at, 70.0);
        for _ in 0..ticks {
            self.engine.step(&mut ());
        }
        let view = self.off.texture().create_view(&Default::default());
        self.engine.frame(&mut (), ticks as f32 / 60.0);
        self.off.gfx.draw(&mut self.engine, 1.0, 0, &view);
        self.off.read_rgba()
    }
}

/// Mean colour of the pixels `x0..x1`, `y0..y1`.
pub(crate) fn mean(shot: &[u8], (x0, x1): (u32, u32), (y0, y1): (u32, u32)) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let i = ((y * SIZE.0 + x) * 4) as usize;
            (0..3).for_each(|c| sum[c] += shot[i + c] as f32);
        }
    }
    sum.map(|v| v / ((x1 - x0) * (y1 - y0)) as f32)
}

pub(crate) fn level(c: [f32; 3]) -> f32 {
    c[0] + c[1] + c[2]
}

pub(crate) const DAY: Vec3 = Vec3::new(0.3, 0.8, -0.5);

/// Read the colours of burning cubes, excluding the background. The dark
/// tips should follow each fuel bed even when one bed sits above the
/// others and the three columns cross different gas-page boundaries.
#[test]
fn flame_tips_cool_relative_to_their_own_fuel() {
    let (_turn, [.., wick, _]) = turn();
    // the beds are 20 cm wide, places in decimetres
    let dm = |x, y, z| IVec3::new(x, y, z) * papinvox_core::RES;
    let unit = papinvox_core::RES as f32;
    let mut w = World::with_chunks(IVec3::splat(16));
    w.fill_box(IVec3::ZERO, dm(64, 4, 64), ids::STONE);
    let beds = [(23, 18), (32, 25), (41, 21)];
    for (x, y) in beds {
        w.fill_box(dm(x - 1, 4, 40), dm(x + 1, y - 1, 42), ids::STONE);
        w.fill_box(dm(x - 1, y - 1, 40), dm(x + 1, y, 42), wick);
    }
    let Some(mut stage) = Stage::new(w, Vec3::new(0.2, -0.6, 0.3)) else { return };
    let eye = Vec3::new(32., 24., 24.) * unit;
    let at = eye + Vec3::Z * 17. * unit;
    let camera = Camera::look_at(eye, at, 70.);
    let (forward, right, up) = camera.basis();
    let mut readings = [[(0u32, 0u32); 2]; 3];
    for _ in 0..24 {
        let s = stage.shoot(eye, at, 2);
        for ((x, y), bands) in beds.into_iter().zip(&mut readings) {
            let ray = Vec3::new(x as f32 * unit, y as f32 * unit, at.z) - eye;
            let scale = unit * 0.5 * SIZE.1 as f32 / ((0.5 * camera.fov_y).tan() * ray.dot(forward));
            let middle = SIZE.0 as f32 * 0.5 + ray.dot(right) / unit * scale;
            let base = SIZE.1 as f32 * 0.5 - ray.dot(up) / unit * scale;
            // One to two decimetres above the fuel, then four to six.
            for ((lo, hi), (sum, count)) in [(1., 2.), (4., 6.)].into_iter().zip(bands) {
                for row in (base - hi * scale) as usize..(base - lo * scale) as usize {
                    for col in middle as usize - 16..middle as usize + 16 {
                        let k = (row * SIZE.0 as usize + col) * 4;
                        let (red, green, blue) = (s[k], s[k + 1], s[k + 2]);
                        if red > 220 && green > 60 && red.saturating_sub(blue) > 50 {
                            *sum += u32::from(green);
                            *count += 1;
                        }
                    }
                }
            }
        }
    }
    let colours = readings.map(|bands| bands.map(|(sum, n)| sum as f32 / n as f32));
    eprintln!("green at bases and tips: {colours:?}");
    for (bed, [base, tip]) in beds.into_iter().zip(colours) {
        assert!(base > tip + 20., "expected a gold base and a redder tip at {bed:?}: {base}, {tip}");
    }
}

/// A stone floor four cells thick.
fn floor() -> World {
    let mut w = World::with_chunks(IVec3::splat(2));
    w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), ids::STONE);
    w
}

/// A ray enters the same vertical sheet on either side of the horizon.
/// Looking slightly upwards used to lose the whole side surface.
#[test]
fn water_shows_the_same_vertical_face_above_and_below_eye_level() {
    let (_turn, [_, _, _, dull, ..]) = turn();
    let mut world = floor();
    world.fill_box(IVec3::new(0, 4, 44), IVec3::new(64, 60, 48), dull);
    world.fill_box(IVec3::new(24, 4, 32), IVec3::new(40, 60, 34), ids::WATER);
    let Some(mut stage) = Stage::new(world, DAY) else {
        return;
    };
    let frame = stage.shoot(Vec3::new(32., 32., 8.), Vec3::new(32., 32., 42.), 0);
    let contrast = |y| {
        let water = mean(&frame, (58, 74), (y, y + 8));
        let dry = mean(&frame, (24, 40), (y, y + 8));
        eprintln!("water side y={y}: {water:?}, bank {dry:?}");
        (water[1] - water[0]) - (dry[1] - dry[0])
    };
    let (above, below) = (contrast(49), contrast(63));
    assert!(above > 10. && below > 10. && (above - below).abs() < 10., "side contrast {above} {below}");
}

#[test]
fn a_cut_through_clear_glass_has_visible_faces_in_front_of_the_sky() {
    let (_turn, _) = turn();
    let clear = register(MaterialDef::new("clear_edge", [0.9; 3]).glass([0.96, 0.99, 0.985], 0.)).unwrap();
    let mut world = floor();
    // Project the two sides of a slit 5.35 pixels from the centre,
    // each exposed voxel occupying another 5.35 pixels.
    for (x0, x1) in [(8, 31), (33, 56)] {
        world.fill_box(IVec3::new(x0, 4, 24), IVec3::new(x1, 56, 25), clear);
    }
    let Some(mut stage) = Stage::new(world, DAY) else {
        return;
    };
    let shot = stage.shoot(Vec3::new(32., 24., 8.), Vec3::new(32., 24., 24.), 0);
    let band = |x| mean(&shot, (x, x + 3), (36, 51));
    let sky = band(78);
    let difference = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / 3.;
    let mut contrast = 0.;
    for (edge, clear) in [(71, 65), (86, 92)] {
        let (rim, pane) = (band(edge), band(clear));
        let step = difference(rim, pane);
        eprintln!("sky {sky:?}, clear {pane:?}, cut {rim:?}, contrast {step:.2}");
        assert!(difference(pane, sky) < 25., "the intact pane stays transparent");
        contrast += step;
    }
    assert!(contrast > 25., "cut edges merged into the background: {contrast}");
}

#[test]
fn clear_glass_tints_what_is_behind_it_and_frost_blurs_it() {
    let (_turn, [ruby, milk, _, dull, ..]) = turn();
    // a wall, white on one side and dark on the other, behind a pane
    let mut w = floor();
    w.fill_box(IVec3::new(0, 4, 44), IVec3::new(32, 60, 46), dull);
    w.fill_box(IVec3::new(32, 4, 44), IVec3::new(64, 60, 46), ids::DIRT);
    let Some(mut stage) = Stage::new(w, DAY) else { return };
    let mut look = |glass| {
        stage.fill(IVec3::new(0, 4, 24), IVec3::new(64, 60, 25), glass);
        stage.shoot(Vec3::new(32.0, 24.0, 8.0), Vec3::new(32.0, 24.0, 44.0), 1)
    };
    let (open, red, frosted) = (look(AIR), look(ruby), look(milk));
    let sides = |s: &[u8]| [mean(s, (20, 60), (40, 80)), mean(s, (100, 140), (40, 80))];
    let (o, r) = (sides(&open), sides(&red));
    let bright = if level(o[0]) > level(o[1]) { 0 } else { 1 };
    assert!(level(o[bright]) > level(o[1 - bright]) * 1.3, "the wall has two halves: {o:?}");
    assert!(level(r[bright]) > level(r[1 - bright]) * 1.2, "and they show through the pane: {r:?}");
    let warmth = |c: [f32; 3]| c[0] / (c[1] + c[2]).max(1.0);
    assert!(warmth(r[bright]) > warmth(o[bright]) * 1.5, "in the pane's colour: {:?} and {:?}", o[bright], r[bright]);
    // the edge between the halves: a step in the open, a slope behind frost
    // (below the crosshair)
    let column = |s: &[u8], x| level(mean(s, (x, x + 3), (70, 90)));
    let step = |s: &[u8]| (60..97).map(|x| (column(s, x) - column(s, x + 3)).abs()).fold(0.0, f32::max);
    assert!(step(&frosted) < step(&open) * 0.6, "frost blurs the edge: {} and {}", step(&frosted), step(&open));
}

#[test]
fn sunlight_falls_through_stained_glass_in_its_colour() {
    let (_turn, [ruby, ..]) = turn();
    let Some(mut stage) = Stage::new(floor(), Vec3::new(0.05, 1.0, 0.05)) else { return };
    let mut look = |roof, view| {
        stage.engine.settings.debug_mode = view;
        stage.fill(IVec3::new(16, 30, 0), IVec3::new(48, 31, 64), roof);
        // (the sun map follows an edit over a few frames)
        let shots: Vec<_> = (0..12).map(|_| stage.shoot(Vec3::new(32.0, 24.0, 8.0), Vec3::new(32.0, 4.0, 32.0), 1)).collect();
        mean(shots.last().unwrap(), (60, 100), (70, 95))
    };
    let (red, shade) = (look(ruby, 0), look(ids::STONE, 0));
    assert!(red[0] > shade[0] * 1.15, "red light comes through, stone stops it: {red:?} and {shade:?}");
    // the sunlight alone, without the sky's
    let (open, red, shade) = (look(AIR, 5), look(ruby, 5), look(ids::STONE, 5));
    assert!(open.iter().all(|c| *c > 150.0) && shade.iter().all(|c| *c < 5.0), "all of it under the sky, none under stone: {open:?} and {shade:?}");
    assert!(red[0] / red[2] > open[0] / open[2] * 1.2, "and only the red of it: {red:?} and {open:?}");
}

#[test]
fn a_polished_floor_mirrors_the_wall_behind_it() {
    let (_turn, [_, _, mirror, dull, ..]) = turn();
    let Some(mut stage) = Stage::new(floor(), DAY) else { return };
    let mut look = |ground, wall| {
        stage.fill(IVec3::ZERO, IVec3::new(64, 4, 64), ground);
        stage.fill(IVec3::new(0, 4, 44), IVec3::new(64, 60, 46), wall);
        level(mean(&stage.shoot(Vec3::new(32.0, 14.0, 6.0), Vec3::new(32.0, 8.0, 44.0), 1), (60, 100), (88, 110)))
    };
    let mirrored = look(mirror, dull) - look(mirror, ids::DIRT);
    let bounced = (look(dull, dull) - look(dull, ids::DIRT)).abs();
    assert!(mirrored > 40.0 && mirrored > 10.0 * bounced, "the wall's brightness shows in the polished floor only: {mirrored} and {bounced}");
}

#[test]
fn a_wick_burns_with_a_moving_flame_that_water_mirrors() {
    let (_turn, [.., wick, coal]) = turn();
    let mut w = floor();
    w.fill_box(IVec3::new(31, 4, 40), IVec3::new(33, 20, 42), ids::STONE);
    let Some(mut stage) = Stage::new(w, Vec3::new(0.2, -0.6, 0.3)) else { return };
    let mut look = |top, ground, eye, at| {
        stage.fill(IVec3::new(1, 2, 1), IVec3::new(63, 4, 30), ground);
        stage.fill(IVec3::new(31, 20, 40), IVec3::new(33, 21, 42), top);
        (0..4).map(|_| stage.shoot(eye, at, 7)).collect::<Vec<_>>()
    };
    // straight at the flame: 1 to 5 cells above the wick
    let (eye, at) = (Vec3::new(32.0, 23.0, 24.0), Vec3::new(32.0, 23.0, 41.0));
    let (fire, embers) = (look(wick, ids::STONE, eye, at), look(coal, ids::STONE, eye, at));
    let above = |s: &[u8]| mean(s, (72, 88), (45, 56));

    for s in &fire {
        let (f, e) = (above(s), above(&embers[0]));
        assert!(f[0] > e[0] + 60.0 && f[0] > f[2] * 1.3, "a flame stands over the wick: {f:?} and {e:?}");
    }
    let moved = fire[0].iter().zip(&fire[1]).filter(|(a, b)| a.abs_diff(**b) > 24).count();
    assert!(moved > 60, "it never stands still ({moved} values changed)");
    // down at the water, with the post's top out of the picture
    let (eye, at) = (Vec3::new(32.0, 14.0, 14.0), Vec3::new(32.0, 4.0, 25.0));
    let (fire, embers) = (look(wick, ids::WATER, eye, at), look(coal, ids::WATER, eye, at));
    // (where its mirror image lies, a little under the crosshair)
    let warmest = |s: &[Vec<u8>]| s.iter().map(|s| mean(s, (74, 86), (66, 76))).map(|c| c[0] - c[2]).fold(f32::MIN, f32::max);
    let (f, e) = (warmest(&fire), warmest(&embers));
    assert!(f > e + 10.0, "the flame shows in the water: {f} and {e}");
}
