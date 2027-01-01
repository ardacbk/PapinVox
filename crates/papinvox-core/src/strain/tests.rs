//! Synthetic structures under loads whose effect is known.

use super::*;
use crate::body::VoxelBody;
use crate::material::ids;
use crate::nature::Event;
use crate::sim::{Command, Sim, TICK_HZ};
use crate::world::EditShape;

const M: i32 = 10 * crate::RES;

/// Boxes in centimetres on ground whose top is at y = 0.
fn sim(half_m: i32, boxes: &[([i32; 3], [i32; 3], MaterialId)]) -> Sim {
    let n = (2 * half_m * M + CHUNK - 1) / CHUNK;
    let mut w = World::new();
    for z in -n / 2..n / 2 {
        for x in -n / 2..n / 2 {
            for y in -2..36 {
                w.ensure_chunk(IVec3::new(x, y, z));
            }
        }
    }
    let r = n / 2 * CHUNK;
    w.fill_box(IVec3::new(-r, -2 * CHUNK, -r), IVec3::new(r, 0, r), ids::DIRT);
    for (a, b, m) in boxes {
        let cell = |v: &[i32; 3]| IVec3::from_array(*v) * M / 100;
        w.fill_box(cell(a), cell(b), *m);
    }
    let mut s = Sim::new(w);
    s.submit(Command::Strain { on: true });
    s
}

/// Step until all that stands is known; how many cells broke out meanwhile.
fn known(s: &mut Sim) -> u64 {
    let mut broken = 0;
    for _ in 0..600 {
        s.step();
        broken += s.blows.iter().map(|b| u64::from(b.broken)).sum::<u64>();
        if s.tick > 4 && s.strain.settled() {
            return broken;
        }
    }
    panic!("it never settled");
}

/// Step for so many seconds; how many cells were broken out.
fn wait(s: &mut Sim, seconds: f32) -> u64 {
    let mut broken = 0;
    for _ in 0..(seconds * TICK_HZ as f32) as u32 {
        s.step();
        broken += s.blows.iter().map(|b| u64::from(b.broken)).sum::<u64>();
    }
    broken
}

/// Four walls of brick, `w` by `d` metres and `h` high, 20 cm thick.
fn walls(w: i32, d: i32, h: i32) -> Vec<([i32; 3], [i32; 3], MaterialId)> {
    let (x, z, h) = (w * 50, d * 50, h * 100);
    vec![
        ([-x, 0, -z], [x, h, -z + 20], ids::BRICK),
        ([-x, 0, z - 20], [x, h, z], ids::BRICK),
        ([-x, 0, -z], [-x + 20, h, z], ids::BRICK),
        ([x - 20, 0, -z], [x, h, z], ids::BRICK),
    ]
}

fn iron() -> MaterialId {
    use crate::material::{register, MaterialDef};
    register(MaterialDef { density: 7850.0, hardness: 0.95, ..MaterialDef::new("strain_test_iron", [0.4; 3]) }).expect("there is room")
}

fn quake(magnitude: f32, km: f32) -> Command {
    Command::Nature(Event::Quake { magnitude, km, along: 0.3, seed: 11, aftershocks: false })
}

/// The weight of a pillar on its foot: σ = ρ g h.
#[test]
fn a_pillar_weighs_on_its_foot() {
    let mut s = sim(4, &[([0, 0, 0], [40, 400, 40], ids::BRICK)]);
    known(&mut s);
    let all = s.strain.standing();
    assert_eq!(all.len(), 1, "{all:?}");
    let density = crate::material::density(ids::BRICK);
    let mass = 0.4 * 0.4 * 4.0 * density;
    assert!((all[0].mass_kg - mass).abs() < 0.01 * mass, "{all:?} {mass}");
    // on the ground it is the soil that has to bear it, further up the brick
    let mut faces: Vec<_> = s.strain.loaded(0.0).into_iter().filter(|l| l.axis == 1).collect();
    faces.sort_by(|a, b| a.at.y.total_cmp(&b.at.y));
    assert!(faces.len() > 5 && faces[0].at.y == 0.0, "{faces:?}");
    for (i, f) in faces.iter().enumerate() {
        let strength = if i == 0 { section::SOIL_BEARS as f32 } else { crate::material::strength(ids::BRICK).unwrap().compression };
        let share = density * 9.81 * (4.0 - f.at.y * VOXEL_M) / strength;
        assert!((f.usage - share).abs() < 0.02 * share + 1e-6, "{f:?} instead of {share}");
    }
    assert_eq!(wait(&mut s, 2.0), 0);
}

/// A slender column on the ground bends and rocks on it as the books say:
/// T² = (2π/3.516)² m h⁴ / EI + (2π)² m h³ / 3k (Dunkerley).
#[test]
fn a_column_swings_at_its_own_pace() {
    let mut s = sim(4, &[([0, 0, 0], [40, 600, 40], ids::PLANKS)]);
    known(&mut s);
    let k = crate::material::strength(ids::PLANKS).unwrap();
    let (m, i) = (0.16 * crate::material::density(ids::PLANKS), 0.4f32.powi(4) / 12.0);
    let soil = section::SOIL_STIFFNESS as f32 * i / frame::SOIL_M as f32;
    let (bends, rocks) = (m * 6f32.powi(4) / (k.stiffness * i) / 3.516f32.powi(2), m * 6f32.powi(3) / 3.0 / soil);
    let period = std::f32::consts::TAU * (bends + rocks).sqrt();
    let is = s.strain.standing()[0].period;
    for p in is {
        assert!((0.9..1.1).contains(&(p / period)), "{is:?} instead of {period}");
    }
}

/// A beam between two posts holds, one of boards a hand high over eight
/// metres with a load of stone on it does not.
#[test]
fn too_long_a_beam_breaks() {
    let bridge = |span: i32, load: i32| {
        let (a, b) = (-span / 2, span / 2);
        let mut boxes =
            vec![([a - 40, 0, 0], [a, 200, 40], ids::BRICK), ([b, 0, 0], [b + 40, 200, 40], ids::BRICK), ([a - 40, 200, 0], [b + 40, 210, 40], ids::PLANKS)];
        // (stones side by side: one slab would hold by itself, with the
        // boards for its tie)
        boxes.extend((0..span / 40).map(|k| ([a + 40 * k + 3, 210, 0], [a + 40 * k + 37, 210 + load, 40], ids::SANDSTONE)));
        sim(8, &boxes)
    };
    let mut short = bridge(200, 20);
    assert_eq!(known(&mut short) + wait(&mut short, 1.5), 0);
    let mut long = bridge(800, 100);
    assert!(wait(&mut long, 2.0) > 0, "{:?}", long.strain.standing());
    let stone = |s: &Sim| s.world.material_counts().get(&ids::SANDSTONE).copied().unwrap_or(0);
    assert!(!long.bodies.is_empty(), "it hangs in the air: {} cells of {}", stone(&long), stone(&bridge(800, 100)));

    // what has given way is not shown as loaded until the rest is known
    let mut breaks = bridge(800, 100);
    let broke = (0..240).find_map(|_| {
        breaks.step();
        breaks.blows.first().map(|b| b.at)
    });
    let at = broke.expect("it breaks");
    // (the boards crack across; the bed joint of the post is a face of its own)
    let across = |l: &Loaded| l.axis == 0 && (l.at.x - at.x).abs() < 4.0 && l.at.distance(at) * VOXEL_M < 0.25;
    let there: Vec<_> = breaks.strain.loaded(1.0).into_iter().filter(across).collect();
    assert!(there.is_empty(), "broken at {at}, and {there:?}");
}

/// What nothing breaks holds what is built into it as well as that holds
/// together: a bar of iron stays in the side of it, one of bricks breaks off
/// there, and takes nothing of it along.
#[test]
fn what_nothing_breaks_holds_what_is_built_into_it() {
    use crate::material::{register, MaterialDef};
    let rock = register(MaterialDef { density: 2600.0, hardness: 1.0, ..MaterialDef::new("strain_test_rock", [0.8; 3]) }).expect("there is room");
    let iron = iron();
    let arm = |m: MaterialId| sim(4, &[([-100, 0, -40], [0, 200, 40], rock), ([0, 150, -5], [150, 160, 5], m)]);
    let mut holds = arm(iron);
    assert_eq!(known(&mut holds) + wait(&mut holds, 2.0), 0);
    assert!(holds.bodies.is_empty(), "it is out of the wall");
    let mut breaks = arm(ids::BRICK);
    let had = breaks.world.material_counts()[&rock];
    wait(&mut breaks, 2.0);
    assert!(!breaks.bodies.is_empty(), "{:?}", breaks.strain.standing());
    assert_eq!(breaks.world.material_counts()[&rock], had);
}

/// A wall that stands free is blown over when the wind on it, half its height
/// up, turns it over against its weight, half its thickness in: a tall one by
/// less wind than a low one, and neither from its narrow side. How well it is
/// laid is no matter, it goes over whole.
#[test]
fn a_hurricane_takes_a_free_wall() {
    let (thick, weight) = (0.2, crate::material::density(ids::BRICK) * 9.81);
    let tips = |high: f32| (weight * thick * thick / (high * 0.6125 * 1.3)).sqrt();
    let stands = |h: i32, toward: Vec3| {
        let mut s = sim(8, &[([-200, 0, 0], [200, h, 20], ids::BRICK)]);
        known(&mut s);
        s.submit(Command::Nature(Event::Wind { toward, ramp: 1.0 }));
        wait(&mut s, 8.0) == 0 && s.bodies.is_empty()
    };
    // (its gusts are half as much again)
    let wind = 0.55 * tips(1.0);
    assert!(wind > 1.05 * tips(4.0));
    assert!(stands(100, Vec3::Z * wind) && !stands(400, Vec3::Z * wind), "in {wind} m/s");
    assert!(!stands(100, Vec3::Z * 1.4 * tips(1.0)));
    assert!(stands(400, Vec3::X * 25.0), "from its narrow side");
}

/// Snow a metre and a half deep breaks a roof of thin boards that carries a
/// hand of it.
#[test]
fn deep_snow_breaks_a_weak_roof() {
    let shed = |deep: i32| {
        let mut boxes = walls(5, 4, 2);
        boxes.push(([-250, 200, -200], [250, 205, 200], ids::PLANKS));
        boxes.push(([-250, 205, -200], [250, 205 + deep, 200], ids::SNOW));
        let mut s = sim(8, &boxes);
        known(&mut s) + wait(&mut s, 2.0)
    };
    let (little, much) = (shed(10), shed(250));
    assert!(little == 0 && much > 0, "{little} {much}");
}

/// Leaves that come down on a house one by one do not have all of it looked at
/// again each time: under a tree that sheds them it would never be known. A
/// brick that is put there does.
#[test]
fn leaves_that_come_down_on_a_house_change_nothing_in_it() {
    let asked = |material: MaterialId| {
        let mut boxes = walls(5, 4, 2);
        boxes.push(([-250, 200, -200], [250, 220, 200], ids::BRICK));
        let mut s = sim(6, &boxes);
        known(&mut s);
        let mut asked = 0;
        for k in 0..SNOWS as i32 {
            let at = IVec3::new(k % 50 * 8 - 200, 220, k / 50 * 8 - 20) * M / 100;
            s.submit(Command::Edit { op_id: 100 + k as u64, shape: EditShape::Box { min: at, max: at + IVec3::ONE }, material });
            s.step();
            asked += u64::from(!s.strain.settled());
        }
        asked
    };
    let (leaves, bricks) = (asked(ids::LEAVES_COPPER), asked(ids::BRICK));
    assert!(leaves < SNOWS / 4 && bricks > SNOWS / 2, "{leaves} {bricks} of {SNOWS} ticks");
}

/// What stands loosely on the ground tips over as one piece.
#[test]
fn a_slender_block_topples_whole() {
    let mut s = sim(6, &[([0, 0, 0], [40, 500, 40], ids::PLANKS)]);
    known(&mut s);
    s.submit(Command::Nature(Event::Wind { toward: Vec3::X * 60.0, ramp: 0.5 }));
    wait(&mut s, 6.0);
    assert!(!s.bodies.is_empty(), "{:?}", s.strain.standing());
}

/// Ground that shakes too hard for what stands on it slips to and fro under
/// it and passes on no more than friction does.
#[test]
fn a_heavy_block_rides_out_a_quake() {
    // how hard the ground shook, how hard the block was, how far it slid,
    // and does it still stand?
    let ride = |magnitude: f32, broad: i32| {
        let half = broad / 2;
        let mut s = sim(8, &[([-half, 0, -half], [half, broad / 4, half], ids::SANDSTONE)]);
        known(&mut s);
        s.submit(quake(magnitude, 6.0));
        let (mut shook, mut held, mut slid) = (0f64, 0f64, 0f64);
        for _ in 0..40 * TICK_HZ {
            s.step();
            shook = shook.max(s.nature.shake(s.tick).with_y(0.0).length());
            let Some(b) = s.strain.structures.first() else { return (shook, held, slid, false) };
            held = held.max(b.now[frame::SHAKE].hypot(b.now[frame::SHAKE + 1]));
            slid = slid.max(b.footing.slid.length());
        }
        (shook, held, slid, s.bodies.is_empty())
    };
    // friction holds it as if it were built on the ground
    let (shook, held, slid, stands) = ride(7.0, 400);
    assert!(stands && slid == 0.0 && shook < section::SOIL_FRICTION * G && held == shook, "{shook} {held} {slid}");
    // it slips a little
    let (shook, held, slid, stands) = ride(7.8, 400);
    assert!(stands && slid > 0.002 && slid < 0.05 && held < 0.95 * shook, "{shook} {held} {slid}");
    // much further, but it stays on what it stood on
    let (shook, held, further, stands) = ride(8.6, 400);
    assert!(stands && further > 4.0 * slid && further < SLID * 4.0 && held < 0.75 * shook, "{shook} {held} {further}");
    // a small one goes for a walk, as a block that lies there
    let (shook, held, _, stands) = ride(8.6, 60);
    assert!(!stands && held < 0.75 * shook, "{shook} {held}");
}

/// A joint that opened is known by where it is in the next survey too, and
/// never taken for the ground that the wall stands on.
#[test]
fn a_face_is_found_again_by_its_place() {
    let mut s = sim(4, &walls(4, 3, 2));
    known(&mut s);
    let f = &s.strain.structures[0].frame;
    let places: Vec<_> = (0..f.bonds.len() as u32).map(|i| f.place(i)).collect();
    let mut ground = 0;
    for (i, found) in (0..).zip(f.at_places(places.iter())) {
        if f.bonds[i as usize].section.ground {
            ground += 1;
            assert!(found.is_none_or(|b| !f.bonds[b as usize].section.ground), "{i} {found:?}");
        } else {
            assert_eq!(found, Some(i));
        }
    }
    assert!(ground > 0);
}

/// A quake throws a free wall down across it. A hollow tower as thin cracks
/// in it, and stands on its cracks when all is still again.
#[test]
fn a_quake_fells_a_wall_and_cracks_a_tower() {
    let shaken = |boxes: &[_]| {
        let mut s = sim(8, boxes);
        assert_eq!(known(&mut s), 0);
        s.submit(quake(7.6, 9.0));
        wait(&mut s, 45.0);
        let joints = s.strain.structures.iter().map(|t| t.acting().joints.len()).sum::<usize>();
        let fell = s.bodies.iter().map(|b| b.mass.mass_kg).sum::<f32>();
        (joints, fell, wait(&mut s, 10.0))
    };
    let (_, fell, _) = shaken(&[([-200, 0, 0], [200, 400, 20], ids::BRICK)]);
    assert!(fell > 1000.0, "the wall stands: {fell} kg");
    let (joints, fell, later) = shaken(&walls(4, 4, 7));
    assert!(joints > 0 && fell < 3000.0 && later == 0, "{joints} cracks, {fell} kg fell, {later} cells after the quake");
}

/// A quake does not wait until somebody has worked out what the last crack
/// did: the rest of a house cracks on meanwhile.
#[test]
fn a_house_goes_on_cracking_while_it_is_worked_out() {
    let mut s = sim(8, &walls(8, 6, 4));
    known(&mut s);
    s.submit(quake(8.2, 6.0));
    let mut meanwhile = 0;
    for _ in 0..12 * TICK_HZ {
        let waits = s.strain.structures.iter().all(|t| t.known.is_none());
        s.step();
        meanwhile += if waits { s.blows.iter().map(|b| u64::from(b.broken)).sum::<u64>() } else { 0 };
    }
    assert!(meanwhile > 5_000, "{meanwhile} cells");
}

/// A house that a quake has shaken off its foot stands on the break as one
/// heavy piece. It rubs there too hard to slide, so that it lies as still as
/// the ground does. It is asked how it bears the shaking all the same, and
/// comes down when that is too much.
#[test]
fn what_stands_on_its_broken_foot_is_shaken_to_pieces() {
    let shaken = |magnitude: f32| {
        let mut s = sim(8, &[]);
        let mut cells = vec![];
        for (a, b, m) in walls(8, 6, 4) {
            let [a, b] = [a, b].map(|v| IVec3::from_array(v) * M / 100);
            cells.extend((a.y..b.y).flat_map(|y| (a.z..b.z).flat_map(move |z| (a.x..b.x).map(move |x| (IVec3::new(x, y, z), m)))));
        }
        cells.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        cells.dedup();
        let id = s.spawn_body(VoxelBody::from_world_cells(0, &cells));
        wait(&mut s, 2.0);
        let whole = s.bodies.iter().find(|b| b.id == id).expect("it stands there").mass.mass_kg;
        s.submit(quake(magnitude, 9.0));
        let (from, mut asked) = (s.tick, 0);
        for _ in 0..25 {
            wait(&mut s, 1.0);
            asked = asked.max(s.strain.loose.asked(id).filter(|t| *t > from).unwrap_or(0));
        }
        (s.bodies.iter().map(|b| b.mass.mass_kg).fold(0.0, f32::max) / whole, asked)
    };
    let ((little, more), much) = rayon::join(|| rayon::join(|| shaken(5.5), || shaken(7.8)), || shaken(8.6));
    assert!(little.0 > 0.99, "{little:?} of it is left of a tremor");
    assert!(more.1 > 0, "it is not asked how it bears a quake: {more:?}");
    assert!(much.0 < 0.6, "{much:?} of it stands");
}

/// The bed at 2 m of the only structure there is cracks, or `share` of a
/// hundred faces of it, and the lowest cells go. How heavy the bodies are that
/// have come of it `after` so many seconds, to all of it, the heaviest first.
fn cracked_and_off_its_foot(s: &mut Sim, share: usize, after: f32) -> Vec<f32> {
    known(s);
    let kg = s.strain.standing()[0].mass_kg;
    let kinds = s.strain.kinds.clone().expect("it was looked through");
    let t = &mut s.strain.structures[0];
    let level = |b: &&frame::Bond| b.section.axis == 1 && b.section.plane == 2 * M / CHUNK * CHUNK;
    let bed: Vec<usize> = (0..).zip(&t.frame.bonds).filter(|(_, b)| level(b)).map(|(i, _)| i).collect();
    assert!(!bed.is_empty());
    for &i in &bed[..bed.len() * share / 100] {
        let b = &t.frame.bonds[i];
        let cols = t.frame.columns(b, &Beside::new(&s.world, &b.section, t.frame.nodes[b.a.min(b.b) as usize].chunk), &kinds, false);
        t.joints.push(Joint { bond: i as u32, slip: 0.0, speed: 0.0, open: Opened::new(b, &cols) });
    }
    let foot = EditShape::Box { min: IVec3::new(-3 * M, 0, -2 * M), max: IVec3::new(3 * M, 1, 2 * M) };
    s.submit(Command::Edit { op_id: 1, shape: foot, material: ids::AIR });
    wait(s, after);
    let mut all: Vec<f32> = s.bodies.iter().map(|b| b.mass.mass_kg / kg).collect();
    all.sort_by(|a, b| b.total_cmp(a));
    all
}

/// Where a house has cracked it only stands on itself. When it comes off the
/// ground it falls into the parts that its cracks have made of it, and nothing
/// of it is lost. A crack that does not go all through goes on bearing what
/// presses on it: the house lands on its foot as whole as it was.
#[test]
fn a_cracked_house_leaves_the_ground_in_its_parts() {
    let parts = [0, 50, 100].map(|share| cracked_and_off_its_foot(&mut sim(6, &walls(4, 3, 4)), share, 3.0));
    for (of, parts) in parts.iter().zip([1, 1, 2]) {
        assert_eq!(of.len(), parts, "{of:?}");
        assert!(of.iter().sum::<f32>() > 0.98 && of[parts - 1] > 0.4, "{of:?}");
    }
}

/// Iron that is laid into a wall goes on through a crack in it and holds the
/// two sides together: the wall stays one, on the ground and off it.
#[test]
fn iron_holds_what_has_cracked_together() {
    let pillar = ([-30, 0, -30], [30, 400, 30], ids::BRICK);
    let bar = ([-5, 0, -5], [5, 400, 5], iron());
    let [bare, tied] = [&[pillar][..], &[pillar, bar]].map(|all| cracked_and_off_its_foot(&mut sim(4, all), 100, 1.5));
    assert!(bare.len() == 2 && bare[1] > 0.4, "{bare:?}");
    assert!(tied.len() == 1 && tied[0] > 0.98, "{tied:?}");
}

/// What comes off the ground leaves the land once, though it takes long to be
/// looked at again beside a house that somebody chips away at.
#[test]
fn what_comes_off_the_ground_goes_once() {
    let mut boxes = walls(14, 6, 5);
    let posts = (0..8).map(|k| ([-380 + 100 * k, 0, 305], [-370 + 100 * k, 50, 315], ids::SANDSTONE));
    boxes.extend(posts);
    let mut s = sim(10, &boxes);
    known(&mut s);
    let all = s.strain.structures.len() as u64;
    assert_eq!(all, 9);
    s.submit(quake(8.6, 8.0));
    for k in 0..300 {
        if k % 3 == 0 {
            let at = IVec3::new(-380 + 8 * k, 200 + k, 299) * M / 100;
            s.submit(Command::Edit { op_id: 100 + k as u64, shape: EditShape::Box { min: at, max: at + IVec3::ONE }, material: crate::world::AIR });
        }
        s.step();
    }
    let went = s.strain.gone;
    assert!(went >= 6 && went <= all, "{went} of {all} went");
}

/// The same loads break the same cells, tick for tick.
#[test]
fn it_breaks_the_same_every_time() {
    let run = || {
        let mut s = sim(8, &walls(5, 4, 4));
        known(&mut s);
        s.submit(quake(7.5, 6.0));
        s.submit(Command::Nature(Event::Wind { toward: Vec3::new(30.0, 0.0, 12.0), ramp: 2.0 }));
        let mut digests = vec![];
        for _ in 0..12 {
            wait(&mut s, 0.5);
            digests.push(s.digest());
        }
        digests
    };
    assert_eq!(run(), run());
}

#[test]
fn a_spiral_goes_everywhere_once() {
    let all: std::collections::BTreeSet<_> = (0..81).map(spiral).collect();
    assert_eq!(all.len(), 81);
    assert!(all.iter().all(|p| p.0.abs() <= 4 && p.1.abs() <= 4));
}

/// What stands beside something heavier is dragged along by it as that
/// settles into the ground. Beside a tower of ten metres a wall takes that as
/// it is, and beside one of twelve its mortar gives, which nobody sees and
/// which leaves it as stiff as ever for what comes and goes. Beside one of
/// twenty it cracks, and stands. It is the same wherever the chunks end.
#[test]
fn a_low_wall_beside_a_tower_gives_and_stands() {
    let tower = |high| ([-100, 0, -50], [0, high, 50], ids::SANDSTONE);
    let beside = |high, z: i32| sim(6, &[tower(high), ([0, 0, z], [400, 100, z + 20], ids::BRICK)]);
    let of = |z: i32| {
        let mut low = beside(1000, z);
        assert_eq!(known(&mut low) + wait(&mut low, 1.0), 0);
        let mut s = beside(1200, z);
        assert_eq!(known(&mut s) + wait(&mut s, 1.0), 0);
        let all = s.strain.standing();
        assert!(all.len() == 1 && all[0].usage < 1.0, "{all:?}");
        assert!(s.strain.structures[0].soft.as_ref().is_some_and(|s| !s.is_empty()), "nothing had to give");
        let mut alone = sim(6, &[tower(1200)]);
        known(&mut alone);
        // (it props the tower along, not across)
        let (period, of) = (all[0].period, alone.strain.standing()[0].period);
        assert!(period[0] < of[0] && (0.95..1.05).contains(&(period[1] / of[1])), "{period:?} {of:?}");
        let mut high = beside(2000, z);
        let (cracked, later) = (known(&mut high) + wait(&mut high, 2.0), wait(&mut high, 5.0));
        assert!((1..400 * 100 * 20 * M as u64 * M as u64 * M as u64 / 5_000_000).contains(&cracked) && later == 0, "{cracked} cells went, {later} later");
        assert_eq!(s.bodies.len(), 0);
    };
    rayon::join(|| of(-10), || of(0));
}

/// A thin rod that stands out of a wall swings by itself, and the wall as if
/// it were not there.
#[test]
fn what_hangs_loosely_does_not_sway_the_house() {
    let mut boxes = walls(4, 4, 3);
    let period = |boxes: &[_]| {
        let mut s = sim(6, boxes);
        known(&mut s);
        s.strain.standing()[0].period
    };
    let bare = period(&boxes);
    boxes.push(([200, 200, 0], [350, 203, 3], ids::PLANKS));
    let rod = period(&boxes);
    assert!(rod.iter().zip(bare).all(|(a, b)| (0.9..1.1).contains(&(a / b))), "{rod:?} {bare:?}");
}

/// Every kind of tree carries itself and its leaves. A gale (force 8 of
/// Beaufort) takes twigs off some, a hurricane breaks trees.
#[test]
fn trees_carry_what_they_grew() {
    use crate::flora::{grown, Grown};
    // cells of wood that still stand
    let wood = |s: &Sim| {
        let all = s.world.material_counts();
        [ids::LOG, ids::BARK_BIRCH, ids::BARK_PINE].iter().filter_map(|m| all.get(m)).sum::<u64>() as f64
    };
    let mut torn = 0;
    for (kind, seed) in Grown::ALL.into_iter().zip(1..).chain([(Grown::Birch, 1), (Grown::Copper, 2), (Grown::Lime, 1)]) {
        let tree = grown(kind, seed);
        let mut s = sim(8, &[]);
        s.world.write_runs(&tree.runs);
        assert_eq!(known(&mut s) + wait(&mut s, 1.0), 0, "{kind:?} {seed} does not carry itself");
        assert!(s.strain.structures.iter().all(|t| t.frame.living), "{kind:?} {seed} is no tree");
        let all = wood(&s);
        let mut blown = |speed: f32| {
            s.submit(Command::Nature(Event::Wind { toward: Vec3::X * speed, ramp: 1.0 }));
            wait(&mut s, 3.0);
            1.0 - wood(&s) / all
        };
        let gale = blown(18.0);
        assert!(gale < 0.02, "a gale takes {:.1} % of {kind:?} {seed}", gale * 100.0);
        torn += u32::from(blown(70.0) > 0.1);
    }
    assert!(torn >= 2, "a hurricane breaks only {torn} of them");
}

/// The chunks end somewhere, and a wall does not know where: it is made of as
/// many blocks and bears its loads the same whether that is in the middle of
/// it or beside it.
#[test]
fn a_wall_is_the_same_wherever_the_chunks_end() {
    // 20 cm thick, from 0 or from 10 cm before that
    let of = |from: i32| {
        let mut s = sim(6, &[([-200, 0, from], [200, 300, from + 20], ids::BRICK)]);
        known(&mut s);
        let t = &s.strain.structures[0];
        let k = t.known.as_ref().unwrap();
        // (the face that bears the most, and how it sways across itself)
        (t.frame.blocks.len(), k.top[frame::WEIGHT], k.top[frame::SHAKE + 1], k.sway[1])
    };
    let (a, b) = (of(0), of(-10));
    assert_eq!(a.0, b.0);
    for (a, b) in [(a.1, b.1), (a.2, b.2)] {
        assert!((a / b - 1.0).abs() < 0.1, "{a} and {b}");
    }
    assert!((a.3 / b.3 - 1.0).abs() < 0.1, "it swings {} and {} radians a second", a.3, b.3);
}

/// A slender tower of brick comes down while the ground shakes hard, not some
/// time after that; what is left standing then stands. A weaker quake does not
/// bring it down.
#[test]
fn a_tower_falls_while_it_shakes_or_stands() {
    let quakes = |magnitude: f32| {
        let mut s = sim(8, &walls(4, 4, 12));
        assert_eq!(known(&mut s), 0);
        let stands = |s: &Sim| s.strain.structures.iter().map(|k| k.acting().frame.mass).fold(0.0, f64::max);
        let was = stands(&s);
        s.submit(quake(magnitude, 11.0));
        wait(&mut s, 21.0);
        let shaken = stands(&s) / was;
        wait(&mut s, 9.0);
        (shaken, stands(&s) / was)
    };
    let (weak, strong) = rayon::join(|| quakes(6.3), || quakes(7.8));
    assert!(weak.1 > 0.98, "a weaker quake leaves {:.3} of it", weak.1);
    assert!(strong.0 < 0.1 && strong.1 > strong.0 - 0.01, "{strong:?} of it stand");
}
