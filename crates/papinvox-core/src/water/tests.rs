//! The river's current in the net: it goes on as it was made, and what is
//! put into it changes it only as far as it matters.

use super::*;
use crate::gen::{GenParams, Scene};
use crate::joint::JointKind;
use crate::material::ids::{PLANKS, STONE};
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
        let level = self.net.awake.iter().map(|&n| &self.net.nodes[n as usize]).filter(|n| n.natural()).map(|n| (n.level - n.base).abs()).fold(0.0, f32::max);
        let speed = self.net.live.iter().map(|&e| &self.net.edges[e as usize]).map(|e| (e.u - e.u0).abs()).fold(0.0, f32::max);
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
        net.spans(c)
            .flat_map(|n| net.nodes[n as usize].links.iter().map(move |&e| (n, &net.edges[e as usize])))
            .filter(|(n, e)| e.axis == 0 && e.a == *n)
            .map(|(_, e)| -i64::from(e.q))
            .sum::<i64>()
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
                for (&c, chunk) in a.world.chunks.iter() {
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
