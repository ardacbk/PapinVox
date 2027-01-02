//! The river's current in the net: it goes on as it was made, and what is
//! put into it changes it only as far as it matters.

use super::*;
use crate::gen::{GenParams, Scene};
use crate::joint::JointKind;
use crate::material::ids::{AIR, PLANKS, STONE};
use crate::material::{is_falling, is_water};
use crate::river::Fall;
use crate::save;
use crate::sim::{Command, Sim};
use crate::world::MaterialId;
use crate::RES;

/// The land around the first fall of a scene, `along` and `across` it, 10 cm
/// units, and the river's middle there.
pub(super) fn by_the_fall(scene: Scene, along: i32, across: i32) -> (Sim, Fall, i32) {
    let p = GenParams { scene, trees: false, bridge: false, ..Default::default() };
    let f = crate::river::falls(&p, p.size().x as f32 / RES as f32, 1e6)[0];
    let zc = (crate::river::stream_center_z(&p, f.x * RES as f32) / RES as f32) as i32;
    let mut sim = Sim::new(World::new());
    sim.set_terrain(&p);
    let per = CHUNK / RES;
    let xs = (f.x as i32 - along).div_euclid(per)..=(f.x as i32 + along).div_euclid(per);
    let zs = (zc - across).div_euclid(per)..=(zc + across).div_euclid(per);
    sim.load_columns(xs.flat_map(|x| zs.clone().map(move |z| (x, z))).collect());
    (sim, f, zc)
}

impl Water {
    /// Furthest from the land as made: level in cells, speed in m/s.
    fn astray(&self) -> (f32, f32) {
        let level = self.net.awake(|_, n| n.natural().then(|| (n.level - n.base).abs())).into_iter().fold(0.0, f32::max);
        let speed = self.net.awake(|n, _| Some(self.net.ways_on(n).map(|(e, more)| (e.u - more.u0).abs()).fold(0.0, f32::max))).into_iter().fold(0.0, f32::max);
        (level, speed)
    }

    /// Work out the natural water of the columns `xs` by `zs` at `levels`.
    fn rouse_all(&mut self, world: &World, xs: std::ops::Range<i32>, zs: std::ops::Range<i32>, levels: [i32; 2]) {
        let mut ground = Ground::new(world);
        for (x, z) in xs.flat_map(|x| zs.clone().map(move |z| (x, z))) {
            for y in levels.map(|l| l * RES - 1) {
                if world.material(IVec3::new(x * BRICK + 4, y, z * BRICK + 4)) == WATER {
                    if let Some(n) = self.net.node_at(&mut ground, (x, z), y) {
                        self.nature += self.net.wake(n);
                    }
                }
            }
        }
    }
}

/// All the water around a fall is worked out though nothing has touched it:
/// it goes on as it was made, over the ledge, through the air and on, not a
/// cell of the world changes, and it is let go of again.
#[test]
fn a_river_goes_on_as_it_was_made() {
    for scene in [Scene::Alpine, Scene::Wildwood] {
        let (mut sim, f, zc) = by_the_fall(scene, 80, 60);
        let x = f.x as i32;
        sim.water.rouse_all(&sim.world, x - 45..x + 30, zc - 45..zc + 45, [f.over, f.under]);
        let woken = sim.water.active_count();
        assert!(woken > 3000, "{woken}");
        let revision = sim.world.revision;
        for tick in 0..240 {
            sim.step();
            let (level, speed) = sim.water.astray();
            assert!(level < 0.02 && speed < 0.005, "{scene:?} tick {tick}: {level} cells, {speed} m/s off");
            assert!(sim.water.balanced(), "tick {tick}");
        }
        assert_eq!(sim.world.revision, revision, "something was written");
        assert_eq!(sim.water.active_count(), 0);
        assert_eq!(sim.water.airborne(), 0);
        assert!(sim.water.nature.abs() < LITRE, "{} units", sim.water.nature);
    }
}

/// Level (cells over what it was made at) and speed along x of the river's
/// middle, `along` columns from the fall.
fn middle(sim: &Sim, f: &Fall, along: i32) -> (f32, f32) {
    let x = f.x as i32 + along;
    let p = GenParams { scene: Scene::Alpine, ..Default::default() };
    let z = (crate::river::stream_center_z(&p, (x * RES) as f32) / RES as f32) as i32;
    let made = if along > 0 { f.over } else { f.under } * RES;
    let at = Vec3::new((x * RES) as f32 + 4.0, made as f32 - 1.0, (z * RES) as f32 + 4.0);
    let v = sim.water.current(&sim.world, at - Vec3::Y * 40.0);
    (sim.water.surface(&sim.world, at).map_or(f32::NAN, |y| y - made as f32), v.x)
}

fn block(sim: &mut Sim, min: IVec3, max: IVec3, material: MaterialId) {
    sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min, max }, material });
}

/// A rock in the river: it runs around it, a wave goes up and down the
/// river and is gone, and all that is left is the water near the rock.
#[test]
fn a_rock_in_the_river_is_felt_only_near_it() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 160, 100);
    let at = IVec3::new((f.x as i32 - 90) * RES, f.under * RES - 60, zc * RES);
    block(&mut sim, at - IVec3::new(24, 0, 24), at + IVec3::new(24, 80, 24), STONE);
    let mut most = 0;
    for tick in 0..1200 {
        sim.step();
        most = most.max(sim.water.active_count());
        let (level, _) = sim.water.astray();
        assert!(tick < 60 || level < 8.0, "tick {tick}: {level} cells off");
        assert!(tick < 600 || level < 1.0, "tick {tick}: {level} cells off");
    }
    assert!(sim.water.balanced());
    assert!(most > 2000 && sim.water.active_count() < 400, "{most}, then {} columns", sim.water.active_count());
}

/// Units a tick that run down the river between the columns at `x` and
/// the next, and that did when it was made.
fn discharge(sim: &Sim, x: i32, zs: std::ops::Range<i32>) -> (i64, i64) {
    let net = &sim.water.net;
    let river = sim.water.river.as_ref().unwrap();
    let of = |c: Column| {
        net.spans(c).flat_map(|n| net.ways(n).map(move |e| (n, e))).filter(|(n, e)| e.axis() == 0 && e.a == *n).map(|(_, e)| -i64::from(e.q)).sum::<i64>()
    };
    zs.map(|z| (of((x, z)), -i64::from(river.flux((x, z), 0).unwrap_or(0)))).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// A dam over all the river: the water rises behind it until it goes over
/// the top, as much as comes down, and below it runs low meanwhile. The
/// current that sets in again there raises a wave no higher than the one it
/// left behind when it was cut off: its speed times the root of depth over
/// gravity, 15 cm.
#[test]
fn a_dam_holds_the_river_until_it_is_full() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 160, 100);
    let at = IVec3::new((f.x as i32 - 60) * RES, f.under * RES, zc * RES);
    block(&mut sim, at - IVec3::new(8, 150, 60 * RES), at + IVec3::new(8, 16, 60 * RES), STONE);
    for tick in 0..2000 {
        sim.step();
        assert!(sim.water.balanced(), "tick {tick}");
        let (behind, below) = (middle(&sim, &f, -54).0, middle(&sim, &f, -90).0);
        // (at first it has the water the dam took the place of)
        assert!(tick < 100 || below < 12.0, "tick {tick}: {below} cells higher below the dam");
        assert!(tick < 400 || behind > 16.0, "tick {tick}: only {behind} cells behind it");
        assert!(tick != 200 || below < -10.0, "{below} cells below the dam");
    }
    let (over, made) = discharge(&sim, f.x as i32 - 60, zc - 60..zc + 60);
    let head = middle(&sim, &f, -54).0 - 16.0;
    assert!((over - made).abs() < made / 30, "{over} of {made} units");
    assert!((20.0..32.0).contains(&head), "{head} cells over the top");
}

/// The column of the ledge at row `z` of a river that runs along -x.
fn ledge(sim: &Sim, f: &Fall, z: i32) -> Column {
    let river = sim.water.river.as_ref().unwrap();
    (f.x as i32 - 30..f.x as i32 + 30).map(|x| (x, z)).find(|&c| river.falls(c).any(|v| v.axis == 0)).unwrap()
}

/// Cells that show falling water, over the pool.
fn falling(sim: &Sim) -> usize {
    sim.world.chunks.values().flat_map(|c| c.bricks()).map(|b| b.bits_where(&is_falling).iter().map(|w| w.count_ones() as usize).sum::<usize>()).sum()
}

/// A wheel hung into a natural fall is turned by it.
#[test]
fn a_natural_fall_turns_a_wheel_hung_into_it() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 60, 50);
    let hub = IVec3::new(ledge(&sim, &f, zc).0 * RES - 52, f.under * RES + 44, zc * RES);
    let mut cells = vec![];
    for (a, t, z) in (-40..40).flat_map(|a| (-2..2).flat_map(move |t| (0..40).map(move |z| (a, t, z)))) {
        cells.push((hub + IVec3::new(a, t, z), PLANKS));
        if !(-2..2).contains(&a) {
            cells.push((hub + IVec3::new(t, a, z), PLANKS));
        }
    }
    sim.world.write_cells(&[(hub - IVec3::Z, STONE)]);
    sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let ends = [Vec3::NEG_Z, Vec3::Z].map(|d| hub.as_vec3() + d * 0.5);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: ends[0], b: ends[1], length: 0.0, axis: Vec3::Z, strength: 0.0 });
    for tick in 0..240 {
        sim.step();
        assert!(sim.water.balanced(), "tick {tick}");
    }
    assert!(sim.bodies[0].angvel.z > 1.0, "{} rad/s", sim.bodies[0].angvel.z);
    assert!(sim.water.sheets().count() < 20, "{} sheets", sim.water.sheets().count());
}

/// A block on the ledge stops the fall under it. When it is taken away, all
/// comes back as it was made.
#[test]
fn a_ledge_that_was_shut_and_opened_again_heals() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 80, 60);
    let c = ledge(&sim, &f, zc);
    let shown = falling(&sim);
    let min = IVec3::new(c.0 * RES - 8, f.over * RES - 26, (zc - 3) * RES);
    block(&mut sim, min, min + IVec3::new(24, 60, 56), STONE);
    for tick in 0..1800 {
        if tick == 120 {
            let now = falling(&sim);
            assert!(now + 10000 < shown, "{now} of {shown} cells still fall");
            sim.submit(Command::Undo { op_id: 2, target: 1 });
        }
        sim.step();
        assert!(sim.water.balanced(), "tick {tick}");
    }
    assert_eq!((sim.water.active_count(), sim.water.airborne()), (0, 0));
    assert_eq!(falling(&sim), shown);
}

/// What had left a ledge when that was shut falls on to the pool, and does
/// not come out where the way is shut.
#[test]
fn water_in_the_air_falls_on_when_its_ledge_is_shut() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 60, 50);
    let c = ledge(&sim, &f, zc);
    let river = sim.water.river.as_ref().unwrap();
    let v = river.falls(c).next().unwrap();
    // the ledges with the block before them, all of 10 cm
    let shut = (zc - 3..zc + 4).map(|z| ledge(&sim, &f, z)).filter(|l| (c.0..c.0 + 3).contains(&l.0));
    let poured: i64 = shut.flat_map(|l| river.falls(l)).map(|v| i64::from(v.units)).sum();
    let min = IVec3::new(c.0 * RES - 8, f.over * RES - 26, (zc - 3) * RES);
    block(&mut sim, min, min + IVec3::new(24, 60, 56), STONE);
    let mut most = 0;
    for tick in 0..90 {
        sim.step();
        let loose = || sim.water.air.loose.iter();
        most = most.max(loose().map(Sheet::units).sum());
        assert!(loose().all(|s| s.path.last().unwrap().y < v.foot as f32 + 6.0), "tick {tick}");
        assert!(sim.water.balanced(), "tick {tick}");
    }
    // (it takes 40 ticks to come down)
    assert!(most > 30 * poured, "{most} units fell on, {poured} came over the ledges in a tick");
    assert_eq!(sim.water.air.loose.len(), 0);
}

/// A river that is worked out goes on from a save bit for bit.
#[test]
fn a_saved_river_goes_on_bit_for_bit() {
    let (mut a, f, zc) = by_the_fall(Scene::Alpine, 60, 50);
    let c = ledge(&a, &f, zc);
    let min = IVec3::new(c.0 * RES - 8, f.over * RES - 26, (zc - 3) * RES);
    block(&mut a, min, min + IVec3::new(24, 60, 56), STONE);
    let p = GenParams { scene: Scene::Alpine, trees: false, bridge: false, ..Default::default() };
    // while it wakes, while it runs around the block and while it rests
    let mut next: Option<(i32, Sim)> = None;
    for tick in 0..260 {
        a.step();
        if let Some((from, b)) = &mut next {
            b.step();
            assert_eq!(a.water.state_hash(), b.water.state_hash(), "tick {tick}, saved at {from}");
        }
        if [0, 1, 30, 120, 259].contains(&tick) {
            if let Some((from, b)) = &next {
                // (the save brings back all of the land, not only this part)
                for (c, chunk) in a.world.chunks.iter() {
                    let same =
                        b.world.chunk(c).is_some_and(|o| chunk.bricks().zip(o.bricks()).all(|(p, q)| p.bits_where(&is_water) == q.bits_where(&is_water)));
                    assert!(same, "chunk {c} at tick {tick}, saved at {from}");
                }
            }
            let (b, _) = save::read_checkpoint(&save::write_checkpoint(&a, &p)).unwrap();
            assert_eq!(a.water.state_hash(), b.water.state_hash(), "saved at {tick}");
            next = Some((tick, b));
        }
    }
}

/// The water has its turn while the host goes on. Whether that waits for it
/// after every tick, or asks for it now and then, or never does: it is the
/// same water.
#[test]
fn nobody_sees_that_the_water_was_away() {
    let run = |ask: fn(u64) -> bool| {
        let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 60, 50);
        let min = IVec3::new((f.x as i32 - 24) * RES, f.under * RES - 60, (zc - 3) * RES);
        block(&mut sim, min, min + IVec3::new(24, 90, 48), STONE);
        for tick in 0..120 {
            sim.step();
            assert!(!ask(tick) || sim.water.balanced(), "tick {tick}");
        }
        (sim.water.active_count(), sim.digest())
    };
    let each = run(|_| true);
    assert!(each.0 > 500, "{} columns", each.0);
    assert_eq!(run(|_| false), each);
    assert_eq!(run(|tick| tick % 7 == 3), each);
}

/// Water that the net does not hold is counted by its cells, in any box.
#[test]
fn natural_water_is_counted_by_its_cells() {
    let (sim, f, z) = by_the_fall(Scene::Alpine, 60, 40);
    let world = &sim.world;
    let at = IVec3::new(f.x as i32 * BRICK, f.under * BRICK, z * BRICK);
    for (lo, hi) in [([-90, -40, -70], [33, 60, 41]), ([5, -9, 3], [6, 30, 4]), ([-203, -77, -11], [150, 201, 13])] {
        let (lo, hi) = (at + IVec3::from(lo), at + IVec3::from(hi));
        let mut cells = 0;
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                cells += (lo.x..hi.x).filter(|&x| world.material(IVec3::new(x, y, z)) == WATER).count() as i64;
            }
        }
        assert!(cells > 0);
        assert_eq!(sim.water.units_in(world, lo, hi), cells * i64::from(PART), "{lo} to {hi}");
    }
}

/// A trunk of 6 m comes down across the river and lies there: the water finds
/// its way round it, and from then on runs like that without being stepped.
/// The trunk stays where it came to rest: what still ripples does not wake it
/// time and again, or it creeps on and stirs the river for good. A save has
/// it so too, and when the trunk is gone the river is as it was.
#[test]
fn a_trunk_across_the_river_lets_it_come_to_rest() {
    let (mut sim, f, zc) = by_the_fall(Scene::Alpine, 1000, 80);
    let x = (f.x as i32 - 400) * RES;
    let mut cells = vec![];
    for (z, (dx, dy)) in (-240..240).flat_map(|z| (-16..16).flat_map(|x| (-16..16).map(move |y| (x, y))).map(move |p| (z, p))) {
        if dx * dx + dy * dy < 256 {
            cells.push((IVec3::new(x + dx, f.under * RES + 60 + dy, zc * RES + z), crate::material::ids::LOG));
        }
    }
    sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let (mut most, mut wakes, mut tick, mut moved) = (0, 0, 0, 0);
    // (the river has twenty seconds from when the trunk last stirred: that it
    // does once more, when the water has risen behind it)
    while tick < moved + 1200 && tick < 6000 {
        let slept = sim.bodies[0].sleeping;
        sim.step();
        wakes += i32::from(slept && !sim.bodies[0].sleeping);
        most = most.max(sim.water.active_count());
        assert!(tick % 100 != 0 || sim.water.balanced(), "tick {tick}");
        moved = if sim.bodies[0].sleeping { moved } else { tick };
        tick += 1;
    }
    assert!(sim.bodies[0].sleeping && wakes < 5, "the trunk woke {wakes} times");
    assert!(most < 16_000 && sim.water.active_count() < 1500, "{most} columns, then {}", sim.water.active_count());
    let steady = |sim: &Sim| sim.water.net.all().filter(|(_, n)| n.state == State::Steady).count();
    assert!(steady(&sim) > 4000, "{} run steadily", steady(&sim));
    let p = GenParams { scene: Scene::Alpine, trees: false, bridge: false, ..Default::default() };
    let (mut again, _) = save::read_checkpoint(&save::write_checkpoint(&sim, &p)).unwrap();
    // (it has all of the box round the start, where this one has the river)
    let beyond: Vec<_> = again.world.chunk_coords().filter(|&c| sim.world.chunk(c).is_none()).collect();
    beyond.into_iter().for_each(|c| drop(again.world.unload_chunk(c)));
    let runs = |sim: &Sim| sim.water.net.all().filter(|(_, n)| n.runs).count();
    assert_eq!(runs(&sim), runs(&again));
    for tick in 0..30 {
        assert_eq!(sim.water.state_hash(), again.water.state_hash(), "{tick} ticks after the save");
        sim.step();
        again.step();
        // (the trunk is stirred at the same tick, but once it moves the
        // solver goes on from the save within rounding only)
        assert_eq!(sim.bodies[0].sleeping, again.bodies[0].sleeping);
        if !sim.bodies[0].sleeping {
            assert!(tick > 5, "it had come to rest");
            break;
        }
    }
    drop(again);
    sim.bodies.clear();
    for _ in 0..1200 {
        sim.step();
    }
    assert!(sim.water.balanced());
    let off = sim.water.net.all().filter(|(_, n)| n.natural() && n.vol > 0).map(|(_, n)| (n.level - n.base).abs()).fold(0.0, f32::max);
    assert!(off < 1.0, "{off} cells off");
}

/// A beam on an axle, asleep, and water that gathers on one arm of it: in
/// any one tick next to nothing, and it tips all the same.
#[test]
fn a_load_that_grows_drop_by_drop_wakes_what_sleeps() {
    let mut world = World::with_chunks(IVec3::splat(2) * RES);
    world.fill_box(IVec3::ZERO, IVec3::new(60, 60, 4) * RES, STONE);
    let mut sim = Sim::new(world);
    let size = IVec3::new(24, 3, 3) * RES;
    let cells: Vec<_> = (0..size.x * size.y * size.z).map(|i| IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y)).map(|c| (c, PLANKS)).collect();
    sim.spawn_body(VoxelBody::from_local(0, size, &cells, Vec3::new(18., 30., 5.) * RES as f32, glam::Quat::IDENTITY));
    let b = sim.bodies[0].com_world();
    let a = b.with_z(3.5 * RES as f32);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a, b, length: 0.0, axis: Vec3::Z, strength: 0.0 });
    for _ in 0..240 {
        sim.step();
    }
    let id = sim.bodies[0].id;
    let weight = sim.bodies[0].mass.mass_kg * G;
    let level = sim.bodies[0].rot;
    assert!(sim.joints.len() == 1 && sim.bodies[0].sleeping, "it hangs still");
    let mut load = |ticks: std::ops::Range<i32>| {
        for t in ticks {
            // a thousandth of its weight more a tick, 1 m from the axle
            let force = -Vec3::Y * weight * 0.001 * t as f32;
            let mut water = Water::new();
            water.bodies.forces.insert(id, WaterForce { force, torque: Vec3::X.cross(force) * 0.1, ..Default::default() });
            sim.rigid.apply_water(&water, &sim.bodies);
            sim.rigid.step();
            sim.rigid.read_back(&mut sim.bodies);
        }
        (sim.bodies[0].sleeping, sim.bodies[0].rot.angle_between(level).to_degrees())
    };
    assert_eq!(load(0..10), (true, 0.0), "that is nothing yet");
    let (_, turned) = load(10..200);
    assert!(turned > 20.0, "{turned} degrees");
}

/// A tank high over a basin, 28 by 20 columns inside, with a gate in its
/// floor close to one end: columns 25 and 26, 12 across. The water in it is
/// `deep` cells deep and the walls stand 16 over it.
struct Sluice {
    sim: Sim,
    p: GenParams,
    /// What is stored in the land.
    all: i64,
    /// Some of it has run the same for so long that it is left to itself,
    /// like a river. From then on the ends of that are in the books as nature.
    endless: bool,
    top: i32,
}

impl Sluice {
    const FLOOR: i32 = 40 * BRICK;
    const INSIDE: (Column, Column) = ((3, 3), (31, 23));
    const GATE: (Column, Column) = ((28, 7), (30, 19));
    /// Its hole, m².
    const HOLE: f32 = 0.24;

    fn new(deep: i32) -> Self {
        let p = GenParams { scene: Scene::Stored, chunks: IVec3::new(9, 14, 7), ..GenParams::default() };
        let mut w = World::with_chunks(p.chunks);
        let ((x0, z0), (x1, z1)) = Self::INSIDE;
        let top = 42 + deep / BRICK;
        let mut fill = |lo: [i32; 3], hi: [i32; 3], m| w.fill_box(IVec3::from(lo) * BRICK, IVec3::from(hi) * BRICK, m);
        fill([0, 0, 0], [35, 14, 27], STONE);
        fill([1, 2, 1], [34, 14, 26], AIR);
        fill([x0 - 1, 38, z0 - 1], [x1 + 1, top, z1 + 1], STONE);
        fill([x0, 40, z0], [x1, top, z1], AIR);
        fill([x0, 40, z0], [x1, top - 2, z1], WATER);
        for (x, z) in [(2, 2), (31, 2), (2, 23), (31, 23)] {
            fill([x, 2, z], [x + 1, 38, z + 1], STONE);
        }
        let sim = Sim::new(w);
        Self { all: sim.water.all_units(&sim.world), endless: false, sim, p, top: top * BRICK }
    }

    fn gate(&mut self, material: MaterialId) {
        let ((x0, z0), (x1, z1)) = Self::GATE;
        let (min, max) = (IVec3::new(x0 * BRICK, Self::FLOOR - 2 * BRICK, z0 * BRICK), IVec3::new(x1 * BRICK, Self::FLOOR, z1 * BRICK));
        self.sim.submit(Command::Edit { op_id: self.sim.tick + 1, shape: EditShape::Box { min, max }, material });
    }

    fn step(&mut self) {
        self.sim.step();
        let water = &self.sim.water;
        assert!(water.balanced(), "tick {}", self.sim.tick);
        self.endless |= water.net.all().any(|(_, n)| n.endless());
        assert!(self.endless || water.all_units(&self.sim.world) + water.sinks - water.sources == self.all, "tick {}", self.sim.tick);
    }

    /// How deep the water stands in the columns from `lo` to `hi`, cells.
    fn deep(&self, (lo, hi): (Column, Column)) -> Vec<f32> {
        let net = &self.sim.water.net;
        let deep = |c: Column| match net.find(c, Self::FLOOR) {
            Some(n) => (net.nodes[n as usize].level - Self::FLOOR as f32).max(0.0),
            // (what nothing has reached yet, or lies still again, is not in it)
            None => {
                let lo = IVec3::new(c.0 * BRICK, Self::FLOOR, c.1 * BRICK);
                self.sim.water.units_in(&self.sim.world, lo, lo + IVec3::new(BRICK, 200, BRICK)) as f32 / (BRICK * BRICK * PART) as f32
            }
        };
        (lo.0..hi.0).flat_map(|x| (lo.1..hi.1).map(move |z| (x, z))).map(deep).collect()
    }

    /// Water over the top of the walls, units.
    fn spilt(&self) -> i64 {
        let ((x0, z0), (x1, z1)) = Self::INSIDE;
        let units = |k: i32| {
            let (lo, hi) = (IVec3::new((x0 - k) * BRICK, self.top, (z0 - k) * BRICK), IVec3::new((x1 + k) * BRICK, self.top + 200, (z1 + k) * BRICK));
            self.sim.water.units_in(&self.sim.world, lo, hi)
        };
        units(1) - units(0)
    }
}

fn mean(of: &[f32]) -> f32 {
    of.iter().sum::<f32>() / of.len() as f32
}

/// Deep water stands over a hole in the ground as it does beside it, and
/// runs out of it as fast as its weight presses it through. When the hole is
/// shut there is no pit for the water round it to rush into and leap up
/// from: what was on its way there piles up as a wave, and that is all.
#[test]
fn a_sluice_shut_under_deep_water_throws_none_of_it_up() {
    // Water that goes by at `q` m²/s and is stopped, or set going, does that
    // by a wave of q / (g h)^0.5. All of it comes to the gate (2 dm wide)
    // from one side: that is 0.6 * 0.2 * 2^0.5 m, at any depth.
    let wave = 0.6 * 0.2 * 2.0f32.sqrt() / VOXEL_M;
    for deep in [48, 88, 128] {
        let mut s = Sluice::new(deep);
        s.gate(AIR);
        let (mut lowest, mut run) = (f32::MAX, vec![]);
        for _ in 0..90 {
            s.step();
            let all = mean(&s.deep(Sluice::INSIDE));
            lowest = lowest.min(mean(&s.deep(Sluice::GATE)) - all);
            run.push(all);
        }
        // 0.6 A (2 g h)^0.5
        let gone = (run[30] - run[89]) * VOXEL_M * 5.6;
        let want: f32 = run[30..89].iter().map(|h| 0.6 * Sluice::HOLE * (2.0 * G * h * VOXEL_M).sqrt() * DT as f32).sum();
        // It comes out as fast as that head drives it, and falls on from there.
        for sheet in s.sim.water.sheets() {
            let fall = (Sluice::FLOOR as f32 - sheet.path[sheet.path.len() - 1].y) * VOXEL_M;
            let want = (2.0 * G * (run[89] * VOXEL_M + fall)).sqrt();
            assert!((-sheet.vel.y / want - 1.0).abs() < 0.05, "{deep} deep: {} m/s after {fall} m, not {want}", -sheet.vel.y);
        }
        s.gate(STONE);
        let before = mean(&s.deep(Sluice::GATE));
        let (mut highest, mut spilt) = (0.0f32, 0);
        for _ in 0..300 {
            s.step();
            highest = s.deep(Sluice::INSIDE).into_iter().fold(highest, f32::max);
            spilt = spilt.max(s.spilt());
        }
        eprintln!(
            "{deep} deep: {:.0} L in a second, {:.0} by the head, {lowest:.1} cells over the hole against the rest; shut: from {before:.1} up to {highest:.1}, a wave is {wave:.1}, {spilt} units over the walls",
            gone * 1000.0,
            want * 1000.0
        );
        assert!((gone / want - 1.0).abs() < 0.05, "{deep} deep: {gone} m³, not {want}");
        assert!(-lowest < wave, "{deep} deep: a pit of {lowest} cells over the hole");
        // (it breaks at its front, and so stands up a little higher there)
        assert!(highest - before < 1.5 * wave, "{deep} deep: from {before} up to {highest} cells");
        assert_eq!(spilt, 0, "{deep} deep");
    }
}

/// Water closes over a hole once as it rises and comes off it once as it runs
/// off. A save goes on from any of that bit for bit.
#[test]
fn water_closes_over_a_hole_and_comes_off_it_again() {
    let mut s = Sluice::new(48);
    s.gate(AIR);
    let mut again: Option<Sim> = None;
    let mut turns = vec![];
    let at = IVec3::new(6 * BRICK + 4, Sluice::FLOOR + 2, 13 * BRICK + 4);
    let mut stood = [0.0; 3];
    for tick in 0..3000 {
        if tick % 100 == 40 {
            again = Some(save::read_checkpoint(&save::write_checkpoint(&s.sim, &s.p)).unwrap().0);
        }
        // It runs out; a little comes in, that falls over the rim; more
        // comes in than does so.
        let (k, litres) = [(0, 0), (1, 2), (2, 5)][tick / 1000];
        let pump = Command::Pump { at, drain: false, litres };
        for sim in [&mut s.sim].into_iter().chain(&mut again).filter(|_| litres > 0) {
            sim.submit(pump.clone());
        }
        s.step();
        if let Some(again) = &mut again {
            again.step();
            assert_eq!((again.digest(), again.world.content_hash()), (s.sim.digest(), s.sim.world.content_hash()), "tick {tick}");
        }
        let under = !s.sim.water.net.drains.is_empty();
        if turns.last().is_none_or(|t: &(usize, bool)| t.1 != under) {
            turns.push((tick, under));
        }
        stood[k] = mean(&s.deep(Sluice::INSIDE));
    }
    eprintln!("under water or not from ticks {turns:?} on, stands at {stood:?} cells");
    assert_eq!(turns.iter().map(|t| t.1).collect::<Vec<_>>(), [true, false, true]);
    assert!(turns[1].0 < 1000 && turns[2].0 >= 2000);
    // Over the 2.8 m of its rim goes 1.705 L h^1.5, and out of it from below
    // 0.6 A (2 g h)^0.5. By itself the tank ran on down from where the hole
    // came free.
    let free = 0.6 * Sluice::HOLE / 2.8 / VOXEL_M;
    let over = (2.0 * 0.06f32 / (1.705 * 2.8)).powf(2.0 / 3.0) / VOXEL_M;
    let head = (5.0 * 0.06f32 / (0.6 * Sluice::HOLE)).powi(2) / (2.0 * G) / VOXEL_M;
    assert!(stood[0] < free, "{} cells left, {free} when it came free", stood[0]);
    assert!((stood[1] / over - 1.0).abs() < 0.1 && (stood[2] / head - 1.0).abs() < 0.1, "{stood:?}, not {over} and {head}");
}

/// What gets through a hole is looked for where the water beside it is deep,
/// and holds when it is shallow again. A save knows it, too.
#[test]
fn a_save_knows_what_a_hole_lets_through() {
    let mut s = Sluice::new(8);
    s.gate(AIR);
    s.step();
    s.step();
    let (again, _) = save::read_checkpoint(&save::write_checkpoint(&s.sim, &s.p)).unwrap();
    let holes = |sim: &Sim| {
        let net = &sim.water.net;
        net.sorted_edges().into_iter().map(|e| net.more(e).hole).filter(|h| !h.is_nan()).collect::<Vec<_>>()
    };
    let room = Sluice::HOLE / 2.8 / VOXEL_M;
    assert_eq!(holes(&s.sim).len(), 28);
    assert!(holes(&s.sim).iter().all(|h| (h - room).abs() < 0.01), "{:?}, not {room}", holes(&s.sim));
    assert_eq!(holes(&again), holes(&s.sim));
}

/// A steady stream that falls into deep water goes under, and the surface
/// comes to rest round it. (Heaped up where it comes in, it met what came
/// after it early and swallowed that at once, and so threw the whole tank
/// up and down for good: by 9 cells either way for a litre a tick, by 60
/// for 16.)
#[test]
fn a_stream_into_deep_water_does_not_make_it_leap() {
    for (litres, most) in [(1, 0.5), (16, 6.0)] {
        let (nx, nz) = (28, 20);
        let mut w = World::new();
        w.fill_box(IVec3::splat(-2 * BRICK), IVec3::new(nx + 2, 60, nz + 2) * BRICK, STONE);
        w.fill_box(IVec3::ZERO, IVec3::new(nx, 60, nz) * BRICK, AIR);
        w.fill_box(IVec3::ZERO, IVec3::new(nx, 20, nz) * BRICK, WATER);
        let mut sim = Sim::new(w);
        let mut sways = 0.0f32;
        for tick in 0..600 {
            let levels: Vec<f32> = (0..nz)
                .flat_map(|z| (0..nx).map(move |x| IVec3::new(x, 1, z) * BRICK + BRICK / 2))
                .map(|p| sim.water.surface(&sim.world, p.as_vec3()).unwrap())
                .collect();
            let mean = mean(&levels);
            if tick >= 450 {
                sways = levels.iter().fold(sways, |a, y| a.max((y - mean).abs()));
            }
            sim.water.pump(&sim.world, IVec3::new(8, 0, 8) * BRICK + IVec3::new(4, mean as i32 + 24, 4), false, litres);
            sim.step();
        }
        eprintln!("{litres} L a tick: the water stands within {sways:.1} cells of level");
        assert!(sways < most, "{litres} L a tick sway the tank by {sways} cells");
    }
}

/// A pit under a hole that deep water runs out of fills up to it, and the
/// two are one. No more came down than there is room for, and what was on its
/// way to the hole piles up as if that had been shut.
#[test]
fn a_pit_fills_up_to_the_hole_over_it_without_a_splash() {
    let mut s = Sluice::new(128);
    let ((x0, z0), (x1, z1)) = Sluice::GATE;
    let pit = |lo: i32, y: i32, hi: i32, top: i32| EditShape::Box {
        min: IVec3::new((x0 - lo) * BRICK, y * BRICK, (z0 - lo) * BRICK),
        max: IVec3::new((x1 + hi) * BRICK, top * BRICK, (z1 + hi) * BRICK),
    };
    s.sim.submit(Command::Edit { op_id: 7, shape: pit(1, 30, 1, 38), material: STONE });
    s.sim.submit(Command::Edit { op_id: 8, shape: pit(0, 31, 0, 38), material: AIR });
    s.step();
    s.gate(AIR);
    // (with the hole itself 9 dm down to its floor)
    let column = i64::from(BRICK * BRICK * PART);
    let (lo, hi) = (IVec3::new(x0, 31, z0) * BRICK, IVec3::new(x1, 40, z1) * BRICK);
    let room = 24 * 72 * column;
    let (mut under, mut most, mut highest, mut spilt) = (0, 0, 0.0f32, 0);
    for _ in 0..300 {
        s.step();
        if !s.sim.water.net.drains.is_empty() {
            under += 1;
            // What is on its way down it is in there, too.
            most = most.max(s.sim.water.units_in(&s.sim.world, lo, hi) + s.sim.water.airborne());
        } else {
            highest = s.deep(Sluice::INSIDE).into_iter().fold(highest, f32::max);
        }
        spilt = spilt.max(s.spilt());
    }
    let (left, want) = (mean(&s.deep(Sluice::INSIDE)), 128.0 - 24.0 * 72.0 / 560.0);
    // The same hole, shut when as much has run out, a few ticks before or
    // after. (What rushes in grows with every tick.)
    let leaps: Vec<f32> = (under - 3..=under + 3)
        .map(|at| {
            let mut shut = Sluice::new(128);
            shut.gate(AIR);
            (0..at).for_each(|_| shut.step());
            shut.gate(STONE);
            (0..60).fold(0.0, |leap, _| {
                shut.step();
                shut.deep(Sluice::INSIDE).into_iter().fold(leap, f32::max)
            })
        })
        .collect();
    eprintln!("shut about then: {leaps:.1?}");
    let leap = leaps.into_iter().fold(0.0, f32::max);
    let litres = |units: i64| units as f32 / LITRE as f32;
    eprintln!("{under} ticks until the pit was full, at most {:.1} L in it for {:.1}, then up to {highest:.1} cells, {leap:.1} if it is shut, {spilt} units over the walls, {left:.2} left in the tank, want {want:.2}", litres(most), litres(room));
    assert!((1..300).contains(&under) && most <= room);
    // (a wave does not go over a pit as it goes over a floor, but nearly)
    assert!(highest - want < 1.5 * (leap - want), "up to {highest} cells, {leap} if it is shut");
    assert!(spilt == 0 && (left - want).abs() < 0.1);
}

/// A trough `long` and `wide` columns of water, `deep` layers of them, in
/// rock.
fn trough(long: i32, wide: i32, deep: i32) -> World {
    let size = IVec3::new(long + 8, 24, wide + 8) * BRICK;
    let mut w = World::with_chunks(size / CHUNK + 1);
    w.fill_box(IVec3::ZERO, size, STONE);
    let lo = IVec3::new(4, 4, 4) * BRICK;
    w.fill_box(lo, lo + IVec3::new(long, 20, wide) * BRICK, crate::world::AIR);
    w.fill_box(lo, lo + IVec3::new(long, deep, wide) * BRICK, WATER);
    w
}

/// Ground that goes on speeding up tilts the water on it as much as the pull
/// of both together leans over: by the share of gravity that it is. When it
/// stops, the water sways and comes back to where it was, all of it.
#[test]
fn water_on_ground_that_speeds_up_leans_over() {
    let world = trough(40, 12, 8);
    let mut water = Water::from_world(&world);
    let level = |water: &Water, x: i32| {
        let n = water.net.find((x, 10), 5 * BRICK).expect("it is stepped");
        water.net.nodes[n as usize].level
    };
    let (pull, made) = (0.6, (12 * BRICK) as f32);
    let mut leant = 0.0;
    for tick in 0..2400 {
        water.shake(&world, Some(Vec2::new(pull, 0.0)), None, tick);
        water.step(&world, &[], tick);
        // (from the middle of the first column to that of the last)
        leant += if tick >= 1800 { (level(&water, 4) - level(&water, 43)) / 600.0 } else { 0.0 };
    }
    let wanted = pull / G * (39 * BRICK) as f32;
    assert!((leant - wanted).abs() < 0.06 * wanted, "{leant} cells from end to end, not {wanted}");
    assert!(water.balanced());
    for tick in 2400..7200 {
        water.shake(&world, None, None, tick);
        water.step(&world, &[], tick);
    }
    let off = (4..44).filter_map(|x| water.net.find((x, 10), 5 * BRICK)).map(|n| (water.net.nodes[n as usize].level - made).abs()).fold(0.0, f32::max);
    assert!(off < 1.0, "{off} cells off");
    assert_eq!(water.active_count(), 0);
    assert!(water.balanced());
}

/// A quake makes waves in a pool that nothing else has touched, and wakes no
/// more of a large water than there is time for.
#[test]
fn a_quake_sloshes_a_pool_and_not_the_sea() {
    use crate::nature::Event;
    let quake = Command::Nature(Event::Quake { magnitude: 7.5, km: 12.0, along: 0.0, seed: 3, aftershocks: false });
    let mut sim = Sim::new(trough(60, 30, 10));
    sim.submit(quake.clone());
    let (mut high, mut most) = (0f32, 0);
    for _ in 0..900 {
        sim.step();
        let made = (14 * BRICK) as f32;
        high = high.max(sim.water.net.awake(|_, n| Some(n.level - made)).into_iter().fold(0.0, f32::max));
        most = most.max(sim.water.active_count());
    }
    assert!((4.0..60.0).contains(&high), "{high} cells over its level");
    assert_eq!(most, 60 * 30);
    assert!(sim.water.balanced());

    let mut sim = Sim::new(trough(200, 120, 4));
    sim.submit(quake);
    let most = (0..150).map(|_| {
        sim.step();
        sim.water.active_count()
    });
    let most = most.max().unwrap_or(0);
    assert!((SLOSHES..SLOSHES * 8 / 5).contains(&most), "{most} columns");

    // whole pools, the nearest or the smallest first
    let row = |z: i32, n: i32| (0..n).map(move |x| ((x, z), 7));
    let all: Vec<_> = row(0, SLOSHES as i32 - 40).chain(row(9, 30)).chain(row(20, 20)).collect();
    let of = |some: &[(Column, i32)], z: i32| some.iter().filter(|(c, _)| c.1 == z).count();
    let some = to_slosh(all.clone(), None);
    assert_eq!([0, 9, 20].map(|z| of(&some, z)), [0, 30, 20]);
    let some = to_slosh(all, Some((0, 2)));
    assert_eq!([0, 9, 20].map(|z| of(&some, z)), [SLOSHES - 40, 30, 0]);
}

/// A limb of a tree: a thin stem with tufts of leaves that stand off it. It
/// weighs 4 kg, and the water between its leaves 25 times that.
fn limb(at: Vec3, rot: glam::Quat) -> VoxelBody {
    use crate::material::ids::{LEAVES, LOG};
    let dims = IVec3::new(64, 32, 32);
    let mut cells = vec![];
    for i in 0..dims.element_product() {
        let c = IVec3::new(i % 64, i / 64 % 32, i / 64 / 32);
        let tuft = (c / 8).element_sum() % 2 == 0 && (c.x + 3 * c.y + 5 * c.z) % 4 == 0 && c.x > 16;
        if (c.y - 16).abs().max((c.z - 16).abs()) < 2 {
            cells.push((c, LOG));
        } else if tuft {
            cells.push((c, LEAVES));
        }
    }
    VoxelBody::from_local(0, dims, &cells, at, rot)
}

/// Still water only takes from what is thrown into it, and lifts it, however
/// light that is next to the water it has hold of. (What flowed past the
/// leaves of a limb and was turned aside by them threw it back at several
/// times its speed, and so every tick: it left the water at 400 m/s.)
#[test]
fn still_water_throws_nothing_about() {
    let energy = |b: &VoxelBody| {
        let w = b.rot.inverse() * b.angvel;
        0.5 * (b.mass.mass_kg * b.linvel.length_squared() + w.dot(b.mass.inertia * w)) + b.mass.mass_kg * G * b.com_world().y * VOXEL_M
    };
    let throws = [
        (Vec3::new(3.0, -3.0, 1.0), Vec3::new(1.0, 4.0, -6.0)),
        (Vec3::new(-6.0, -1.0, 5.0), Vec3::new(9.0, 12.0, 3.0)),
        (Vec3::new(0.0, -7.0, 0.5), Vec3::ZERO),
    ];
    for deep in [2, 3, 6] {
        for (k, (speed, spin)) in throws.into_iter().enumerate() {
            let mut sim = Sim::new(trough(60, 60, deep));
            let mut b =
                limb(Vec3::new(34.0, (5 + deep) as f32, 34.0) * BRICK as f32, glam::Quat::from_rotation_y(0.7 * k as f32) * glam::Quat::from_rotation_z(0.5));
            (b.linvel, b.angvel) = (speed, spin);
            let lifts = WATER_DENSITY * G * b.solid as f32 * VOXEL_M.powi(3);
            let (mut had, mut high) = (energy(&b), b.com_world().y);
            sim.spawn_body(b);
            for _ in 0..150 {
                sim.step();
                let b = &sim.bodies[0];
                let (has, now) = (energy(b), b.com_world().y);
                let most = lifts * ((now - high) * VOXEL_M).max(0.0) + 1.0;
                assert!(
                    has - had < most,
                    "{deep} dm deep, throw {k}, tick {}: {} J more, {most} at most; {} m/s, {} rad/s",
                    sim.tick,
                    has - had,
                    b.linvel,
                    b.angvel
                );
                (had, high) = (has, now);
            }
            assert_eq!(sim.bodies.len(), 1, "it broke");
        }
    }
}

/// A thin board that keeps water in has all its weight against it, though it
/// is much lighter than that water.
#[test]
fn a_light_board_bears_all_the_head() {
    let mut world = trough(40, 12, 4);
    // a wall across it with a gap of 8 columns, dry behind, and the board
    // leans on it from the wet side
    let at = |x: i32, y: i32, z: i32| IVec3::new(x, y, z) * BRICK;
    world.fill_box(at(24, 4, 4), at(44, 24, 16), crate::world::AIR);
    world.fill_box(at(24, 4, 4), at(26, 12, 6), STONE);
    world.fill_box(at(24, 4, 14), at(26, 12, 16), STONE);
    let size = IVec3::new(2, 7 * BRICK, 12 * BRICK - 2);
    let lo = at(24, 4, 4) - IVec3::X * 2;
    world.fill_box(lo, lo + size + IVec3::Z * 2, crate::world::AIR);
    let mut sim = Sim::new(world);
    let id = sim.spawn_body(VoxelBody::from_local(0, size, &crate::scene::block(size, PLANKS), (lo + IVec3::Z).as_vec3(), glam::Quat::IDENTITY));
    let (mut pushed, mut wanted) = (0.0, 0.0);
    for tick in 0..90 {
        sim.step();
        let level =
            |x: i32| sim.water.net.find((x, 10), 4 * BRICK).map_or(0.0, |n| (sim.water.net.nodes[n as usize].level - (4 * BRICK) as f32).max(0.0) * VOXEL_M);
        if tick >= 30 {
            pushed += sim.water.force_on(id).map_or(0.0, |f| f.force.x) / 60.0;
            wanted += 0.5 * WATER_DENSITY * G * (level(22).powi(2) - level(25).powi(2)) * 0.8 / 60.0;
        }
    }
    let b = &sim.bodies[0];
    eprintln!("{pushed} N on a board of {} kg, {wanted} N of water against it, it is at {}", b.mass.mass_kg, b.pos);
    assert!(b.pos.distance((lo + IVec3::Z).as_vec3()) < 8.0, "it went to {}", b.pos);
    assert!(wanted > 400.0 && (pushed - wanted).abs() < 0.2 * wanted, "{pushed} N, not {wanted}");
}
