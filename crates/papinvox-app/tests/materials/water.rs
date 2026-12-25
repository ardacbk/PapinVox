//! Water seen from inside and from just above it, on the GPU. Skipped
//! without an adapter.

use papinvox_app::prelude::*;
use papinvox_core::effects::{Emitter, Kind};

use crate::finish::{level, mean, turn, Stage, DAY, SIZE};

/// A tank of `stuff` that is full of water up to `top`, open above. The
/// water is 160 cells wide and goes from z 16 to `end`.
fn tank(stuff: MaterialId, floor: i32, top: i32, end: i32) -> World {
    let mut w = World::with_chunks(IVec3::new(6, 5, (end + 47) / 32));
    w.fill_box(IVec3::ZERO, IVec3::new(192, top + 8, end + 16), stuff);
    w.fill_box(IVec3::new(16, floor, 16), IVec3::new(176, top + 8, end), AIR);
    w.fill_box(IVec3::new(16, floor, 16), IVec3::new(176, top, end), ids::WATER);
    w
}

fn red() -> MaterialId {
    static RED: std::sync::OnceLock<MaterialId> = std::sync::OnceLock::new();
    *RED.get_or_init(|| register(MaterialDef::new("bright_red", [0.9, 0.08, 0.08])).unwrap())
}

/// How many pixels are plainly red.
fn reds(shot: &[u8]) -> usize {
    shot.chunks_exact(4).filter(|p| i32::from(p[0]) > i32::from(p[2]) + 40).count()
}

/// The water between the eye and a dark hole is lit by the daylight that
/// falls into it there, not by what reaches the hole (which left it black),
/// and all that is drawn after the land is behind that water too.
#[test]
fn water_round_the_eye_lies_before_all_that_is_drawn() {
    let (_turn, [_, _, _, dull, ..]) = turn();
    let mut world = tank(dull, 16, 100, 400);
    world.fill_box(IVec3::new(48, 16, 240), IVec3::new(144, 100, 400), dull);
    world.fill_box(IVec3::new(76, 35, 240), IVec3::new(116, 75, 390), ids::WATER);
    let Some(mut stage) = Stage::new(world, DAY) else { return };
    let (eye, at) = (Vec3::new(96.0, 55.0, 40.0), Vec3::new(96.0, 55.0, 240.0));
    let mut shot = vec![];
    for _ in 0..8 {
        shot = stage.shoot(eye, at, 0);
    }
    let hole = level(mean(&shot, (74, 86), (54, 66)));
    let round = level(mean(&shot, (4, 20), (54, 66)));
    eprintln!("in front of the hole {hole:.0}, of open water {round:.0}");
    assert!(hole > 0.6 * round && round > 40.0, "a dark hole darkens the water before it: {hole:.0} of {round:.0}");

    // red chips 2.5 m off: seen as they are in air, blue through the water
    let chips = |stage: &mut Stage| {
        let one = Emitter {
            pos: Vec3::new(96.0, 60.0, 236.0),
            spread: Vec3::new(20.0, 10.0, 1.0),
            vel: Vec3::ZERO,
            jitter: 0.0,
            ring: 0.0,
            up: 0.0,
            count: 400,
            kind: Kind::Debris,
            size: 6,
            material: red(),
            life: (5.0, 6.0),
        };
        stage.engine.effects.emit(one);
        (0..3).map(|_| reds(&stage.shoot(eye, at, 1))).max().unwrap()
    };
    let wet = chips(&mut stage);
    let mut dry_world = World::with_chunks(IVec3::new(6, 5, 13));
    dry_world.fill_box(IVec3::new(0, 0, 240), IVec3::new(192, 160, 416), dull);
    let Some(mut stage) = Stage::new(dry_world, DAY) else { return };
    let dry = chips(&mut stage);
    eprintln!("red pixels: {wet} through 2.5 m of water, {dry} in air");
    assert!(dry > 40 && wet == 0, "chips stand out of the water: {wet} red pixels, {dry} in air");
}

/// From below, the surface lets in the sky overhead, and at a slant it
/// mirrors what is in the water.
#[test]
fn the_surface_from_below_is_clear_overhead_and_a_mirror_at_a_slant() {
    let (_turn, [_, _, _, dull, ..]) = turn();
    let look = |bed: MaterialId| {
        let mut world = tank(dull, 16, 32, 400);
        world.fill_box(IVec3::new(16, 8, 16), IVec3::new(176, 16, 400), bed);
        let mut stage = Stage::new(world, Vec3::new(0.1, 1.0, 0.1))?;
        let eye = Vec3::new(96.0, 27.0, 100.0);
        let mut shots = [vec![], vec![]];
        for _ in 0..8 {
            shots = [stage.shoot(eye, eye + Vec3::Z, 0), stage.shoot(eye, eye + Vec3::new(0.0, 1.0, 0.05), 0)];
        }
        // 10 to 25 degrees over the level
        Some((mean(&shots[0], (40, 120), (17, 43)), mean(&shots[1], (70, 90), (50, 70))))
    };
    let (Some((grey, _)), Some((red, sky))) = (look(dull), look(red())) else { return };
    eprintln!("at a slant over a grey bed {grey:?}, over a red one {red:?}; overhead {sky:?}");
    let warmth = |c: [f32; 3]| c[0] / (c[1] + c[2]);
    assert!(warmth(red) > 1.5 * warmth(grey), "no image of the bed in the surface: {red:?}, grey {grey:?}");
    assert!(warmth(sky) < 0.6 * warmth(red) && level(sky) > 300.0, "the bed hides the sky overhead: {sky:?}");
}

/// With the eye close over the water, a mirrored ray passes just over the
/// surface for a long way. It took the water itself for what it met, and
/// the far water was black.
#[test]
fn far_water_mirrors_the_bank_behind_it() {
    let (_turn, [_, _, _, dull, ..]) = turn();
    let mut world = tank(dull, 16, 60, 400);
    world.fill_box(IVec3::new(0, 60, 400), IVec3::new(192, 150, 416), red());
    let Some(mut stage) = Stage::new(world, Vec3::new(0.2, 0.7, -0.7)) else { return };
    let eye = Vec3::new(96.0, 65.0, 24.0);
    let mut shot = vec![];
    for _ in 0..8 {
        shot = stage.shoot(eye, eye + Vec3::Z, 0);
    }
    let bank = mean(&shot, (72, 88), (48, 56));
    let image = mean(&shot, (72, 88), (SIZE.1 / 2 + 2, SIZE.1 / 2 + 5));
    eprintln!("the bank {bank:?}, its image {image:?}");
    assert!(image[0] > 0.35 * bank[0] && image[0] > 1.5 * image[2], "the bank {bank:?} has no image in far water: {image:?}");
}

/// Daylight that comes in from all sides lights the four sides of a post
/// alike. (The way a face looks went through a number too large to be
/// rounded: faces to the east were lit as from inside the post.)
#[test]
fn a_covered_post_is_as_light_on_every_side() {
    let (_turn, [_, _, _, dull, ..]) = turn();
    let mut world = World::with_chunks(IVec3::splat(5));
    world.fill_box(IVec3::ZERO, IVec3::new(160, 4, 160), dull);
    world.fill_box(IVec3::new(20, 100, 20), IVec3::new(140, 104, 140), dull);
    world.fill_box(IVec3::new(64, 4, 64), IVec3::new(96, 100, 96), dull);
    let Some(mut stage) = Stage::new(world, Vec3::Y) else { return };
    let middle = Vec3::new(80.0, 50.0, 80.0);
    let sides = [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z].map(|d| {
        let mut shot = vec![];
        for _ in 0..40 {
            shot = stage.shoot(middle + d * 60.0, middle, 0);
        }
        // the darkest of the squares of 8 x 8 pixels on the post
        let squares = (0..24).map(|i| (64 + 8 * (i % 4), 36 + 8 * (i / 4)));
        squares.map(|(x, y)| level(mean(&shot, (x, x + 8), (y, y + 8)))).fold(f32::MAX, f32::min)
    });
    eprintln!("the darkest on each side: {sides:?}");
    let (lo, hi) = (sides.iter().copied().fold(f32::MAX, f32::min), sides.iter().copied().fold(0.0, f32::max));
    assert!(lo > 0.7 * hi && lo > 30.0, "sides of a post in the same light: {sides:?}");
}
