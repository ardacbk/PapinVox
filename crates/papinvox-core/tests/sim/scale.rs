//! Things of the size they have in the game: pumps, floating planks,
//! chains, walls, trees and lakes.

use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::glam::Vec3;

const R: i32 = papinvox_core::RES;

#[test]
fn pump_outlet_handles_every_floor_alignment_and_stops_at_a_thin_lid() {
    use papinvox_core::{
        glam::IVec3,
        material::ids::STONE,
        water::{pump_outlet, Water, PART},
        world::World,
    };
    for y in 16..32 {
        let mut world = World::with_chunks(IVec3::new(1, 2, 1));
        world.fill_box(IVec3::ZERO, IVec3::new(32, y + 1, 32), STONE);
        let floor = IVec3::new(16, y, 16);
        let nozzle = pump_outlet(&world, floor, IVec3::Y).unwrap();
        assert_eq!(nozzle.y, y + 1);
        let mut water = Water::from_world(&world);
        assert!(water.pump(&world, nozzle, false, 8) > 0);
        assert!(water.balanced());
        // a lid two cells over the floor: no more goes in than fits under it
        world.fill_box(IVec3::new(0, y + 3, 0), IVec3::new(32, y + 4, 32), STONE);
        let mut water = Water::from_world(&world);
        let room = 32 * 32 * 2 * i64::from(PART);
        assert_eq!(water.pump(&world, nozzle, false, 1000), room, "floor at {y}");
        // and one that lies on it leaves no place for the nozzle
        world.fill_box(IVec3::new(0, y + 1, 0), IVec3::new(32, y + 3, 32), STONE);
        assert_eq!(pump_outlet(&world, floor, IVec3::Y), None);
    }
}

/// A large thin piece with a block in the middle that could bear it collides
/// as that. When the last of it disappears, it switches to all its occupied
/// 10 cm cells. Later cuts patch that shape.
#[test]
fn large_carves_match_fresh_colliders_and_checkpoint_mass() {
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::{IVec3, Quat};
    use papinvox_core::material::ids::{LOG, STONE};
    use papinvox_core::physics::Physics;
    use papinvox_core::world::{EditShape, World};
    let world = World::with_chunks(IVec3::new(13, 3, 13));
    let mut cells: Vec<_> = (0..384).flat_map(|z| (0..384).map(move |x| (IVec3::new(x, 0, z), LOG))).collect();
    cells.extend((1..8).flat_map(|y| (184..200).flat_map(move |z| (184..200).map(move |x| (IVec3::new(x, y, z), STONE)))));
    let mut b = VoxelBody::from_local(1, IVec3::new(384, 8, 384), &cells, Vec3::Y * 40.0, Quat::IDENTITY);
    let mut ph = Physics::new();
    ph.sync(&world, &[], std::slice::from_ref(&b));
    assert!(ph.cast_ray_body(1, Vec3::new(14.0, 120.0, 14.0), Vec3::NEG_Y, 200.0).is_none());
    for shape in [
        EditShape::Box { min: IVec3::new(184, 41, 184), max: IVec3::new(200, 48, 200) },
        EditShape::Box { min: IVec3::new(0, 40, 0), max: IVec3::new(32, 48, 32) },
    ] {
        let motion = b.motion();
        let removed = b.carve(&shape);
        assert!(!removed.is_empty());
        let mut parts = b.rebuild_after_carve(&removed, motion, &mut 2);
        assert_eq!(parts.len(), 1);
        b = parts.pop().unwrap();
        let fresh = VoxelBody::from_local(b.id, b.dims, &b.solid_cells().collect::<Vec<_>>(), b.pos, b.rot);
        assert_eq!(b.mass, fresh.mass);
        ph.sync(&world, &[], std::slice::from_ref(&b));
        let mut reference = Physics::new();
        reference.sync(&world, &[], &[fresh]);
        for z in (3..384).step_by(8) {
            for x in (3..384).step_by(8) {
                let origin = Vec3::new(x as f32, 120.0, z as f32);
                let ray = |ph: &Physics| ph.cast_ray_body(1, origin, Vec3::NEG_Y, 200.0);
                assert_eq!(ray(&ph), ray(&reference), "collider at {x}, {z}");
            }
        }
    }
}

#[test]
fn a_thin_plank_settles_on_still_water() {
    use papinvox_core::gen::AcceptanceLayout;
    use papinvox_core::glam::IVec3;
    use papinvox_core::material::ids;
    use papinvox_core::sim::{Command, Sim};
    use papinvox_core::world::EditShape;
    let mut sim = Sim::new(generate_world(&GenParams::acceptance()));
    let min = IVec3::new(56, 384, 136);
    let shape = EditShape::Box { min, max: min + IVec3::new(10, 4, 14) };
    sim.submit(Command::Edit { op_id: 1, shape, material: ids::PLANKS });
    sim.step();
    sim.submit(Command::Object { op_id: 2, at: min, lift: true });
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for tick in 0..1800 {
        sim.step();
        if tick >= 1500 {
            let y = sim.bodies[0].com_world().y * papinvox_core::VOXEL_M;
            low = low.min(y);
            high = high.max(y);
        }
    }
    assert!(sim.bodies[0].sleeping, "still active after 30 s");
    assert!(high - low <= 0.01, "late vertical excursion {} m", high - low);
    assert!((sim.water_forces[0].fraction - 0.6).abs() < 0.03, "floating at displaced water equilibrium");
    let (min, max) = AcceptanceLayout::default().dam;
    sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min, max }, material: ids::AIR });
    for _ in 0..600 {
        sim.step();
    }
    assert!(sim.bodies[0].com_world().y * papinvox_core::VOXEL_M < low - 0.02, "the plank follows the receding water");
}

/// A chain of oval rings, each through the next and resting on it, hangs
/// from a hook with a heavy ball on its end and nothing else to carry it:
/// it comes to rest, straight down, and stays as long as it was made.
#[test]
fn a_chain_of_rings_through_each_other_hangs_still_under_a_heavy_ball() {
    use papinvox_core::{
        body::VoxelBody,
        glam::IVec3,
        joint::JointKind,
        material::{ids::STONE, lookup},
        sim::{Command, Sim},
        world::World,
    };
    let mut world = World::with_chunks(IVec3::new(6, 16, 6));
    world.fill_box(IVec3::ZERO, IVec3::new(192, 8, 192), STONE);
    let mut sim = Sim::new(world);
    let iron = lookup("iron").unwrap_or(STONE);
    let (bar, link, n, radius) = (4, IVec3::new(16, 24, 4), 12, 40);
    let pitch = link.y - 2 * bar;
    let hook = IVec3::new(96, 480, 96);
    let join = |sim: &mut Sim, a: Vec3, b: Vec3| sim.submit(Command::Join { kind: JointKind::Ball as u8, a, b, length: 0.0, axis: Vec3::Y, strength: 0.0 });
    let mut links = vec![];
    for i in 0..n {
        let turned = i % 2 == 1;
        let size = if turned { IVec3::new(link.z, link.y, link.x) } else { link };
        let lo = hook - IVec3::new(size.x / 2, link.y + i * pitch, size.z / 2);
        let mut ring = vec![];
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let across = if turned { z } else { x };
                    if !(across >= bar && across < link.x - bar && y >= bar && y < link.y - bar) {
                        ring.push((lo + IVec3::new(x, y, z), iron));
                    }
                }
            }
        }
        links.push(sim.spawn_body(VoxelBody::from_world_cells(0, &ring)));
        let top = (lo + IVec3::new(size.x / 2, link.y - 1, size.z / 2)).as_vec3() + 0.5;
        if i == 0 {
            join(&mut sim, top + Vec3::Y * 4.0, top);
        } else {
            join(&mut sim, top - Vec3::Y * bar as f32, top - Vec3::Y * (bar - 2) as f32);
        }
    }
    let length = n * pitch + 2 * bar;
    let centre = hook - IVec3::Y * (length + radius + 4);
    let mut ball = vec![];
    for i in 0..(2 * radius + 1).pow(3) {
        let d = IVec3::new(i % (2 * radius + 1), (i / (2 * radius + 1)) % (2 * radius + 1), i / (2 * radius + 1).pow(2)) - radius;
        if d.as_vec3().length() <= radius as f32 + 0.3 {
            ball.push((centre + d, STONE));
        }
    }
    let ball = sim.spawn_body(VoxelBody::from_world_cells(0, &ball));
    let crown = (centre + IVec3::Y * radius).as_vec3() + 0.5;
    join(&mut sim, crown + Vec3::Y * 4.0, crown);
    let at = |sim: &Sim, id: u64| sim.bodies.iter().find(|b| b.id == id).map(|b| b.com_world());
    let start = at(&sim, ball).unwrap();
    let (mut fastest, mut blows) = (0f32, 0);
    for tick in 0..600 {
        sim.step();
        blows += sim.blows.len();
        if tick >= 300 {
            for b in &sim.bodies {
                fastest = fastest.max(b.linvel.length());
            }
        }
    }
    let end = at(&sim, ball).unwrap();
    let (sag, aside) = ((start.y - end.y) / (10.0 * R as f32), (end - start).with_y(0.0).length() / (10.0 * R as f32));
    eprintln!(
        "chain of rings: {} joints, {} bodies, ball sank {sag:.3} m and went {aside:.3} m aside, fastest piece {fastest:.3} m/s, {blows} hard contacts",
        sim.joints.len(),
        sim.bodies.len()
    );
    assert_eq!((sim.joints.len(), sim.bodies.len()), (n as usize + 1, n as usize + 1), "nothing broke or let go");
    assert!(fastest < 0.05, "at rest: {fastest} m/s");
    assert!(sag.abs() < 0.05 && aside < 0.05, "hangs where it was made: {sag} m down, {aside} m aside");
    assert_eq!(blows, 0, "rings resting on each other are not blows");
    // pulled aside for a second and let go, it swings on its hook as one length
    let (mut open, mut far, mut reach) = (0f32, 0f32, 0f32);
    for tick in 0..600 {
        if tick < 60 {
            let from = at(&sim, ball).unwrap();
            sim.submit(Command::Pull { body: ball, at: from, target: from + Vec3::X * 160.0, force: 20_000.0 });
        }
        sim.step();
        open = sim.joints.iter().map(|j| j.at[0].distance(j.at[1])).fold(open, f32::max);
        let at = at(&sim, ball).unwrap();
        far = far.max((at.x - start.x) / (10.0 * R as f32));
        reach = reach.max(at.distance(hook.as_vec3()));
    }
    eprintln!("chain of rings, pushed: swung {far:.2} m out, joints opened {open:.3} cells at most, {} joints left", sim.joints.len());
    assert!(far > 0.5, "it swung: {far} m");
    assert!(open < 0.5, "no joint came open: {open} cells");
    assert!(reach < start.distance(hook.as_vec3()) + 2.0, "and it got no longer: {reach} cells");
    assert_eq!(sim.joints.len(), n as usize + 1);
}

/// Every material breaks its own way with cracks one cell wide,
/// and what a blow has cracked does not burst apart: the pieces go on no
/// faster than the hammer, fall, and come to rest.
#[test]
fn walls_struck_crack_each_their_own_way_and_do_not_burst() {
    use papinvox_core::{
        glam::IVec3,
        material::{ids::*, register, MaterialDef},
        sim::{Command, Sim},
        world::World,
    };
    let glass = register(MaterialDef::new("wall_glass", [0.8, 0.9, 0.9]).glass([0.9; 3], 0.0)).unwrap();
    // a wall 2 m wide and 1.6 m high on a stone floor, struck in the middle
    for (name, m, thick, energy) in [("glass", glass, 4, 900.0), ("stone", STONE, 16, 3.0e4), ("brick", BRICK, 16, 3.0e4), ("wood", PLANKS, 8, 6.0e4)] {
        let mut world = World::with_chunks(IVec3::new(8, 6, 4));
        world.fill_box(IVec3::ZERO, IVec3::new(256, 16, 128), STONE);
        world.fill_box(IVec3::new(48, 16, 56), IVec3::new(208, 144, 56 + thick), m);
        let whole = (160 * 128 * thick) as i64;
        let floor = if m == STONE { 256 * 16 * 128 } else { 0 };
        let mut sim = Sim::new(world);
        sim.submit(Command::Strike { at: Vec3::new(128.0, 80.0, 56.0), dir: Vec3::Z, energy });
        let (mut fastest, mut along, mut slowest_tick, mut most) = (0.0f32, 0.0f32, 0.0f32, 0);
        let mut blows = 0;
        // (a curved shard of 14 kg that fell from the pane rocks for two seconds)
        for k in 0..480 {
            let t = std::time::Instant::now();
            sim.step();
            slowest_tick = slowest_tick.max(t.elapsed().as_secs_f32() * 1000.0);
            if k > 240 {
                blows += sim.blows.len();
            }
            most = most.max(sim.bodies.len());
            if k < 12 {
                // apart: neither down nor the way the blow went
                fastest = sim.bodies.iter().map(|b| Vec3::new(b.linvel.x, 0.0, b.linvel.z.min(0.0)).length()).fold(fastest, f32::max);
                along = sim.bodies.iter().map(|b| b.linvel.z).fold(along, f32::max);
            }
        }
        let left = sim.world.material_counts().get(&m).copied().unwrap_or(0) as i64;
        let loose: i64 = sim.bodies.iter().map(|b| b.solid as i64).sum();
        let lost = whole + floor - left - loose;
        let moving = sim.bodies.iter().filter(|b| b.linvel.length() > 0.05).count();
        // cracks one cell wide: little is lost, and the wall is in pieces
        let (pieces, most_lost) = match name {
            "glass" => (5, 0.2),
            "stone" => (3, 0.15),
            "brick" => (20, 0.25),
            _ => (0, 0.15),
        };
        assert!(most >= pieces && lost > 0 && (lost as f32) < most_lost * whole as f32, "{name}: {most} pieces, {lost} of {whole} lost");
        // nothing is thrown, nothing goes on knocking, and it comes to rest
        assert!(fastest < 1.0 && along < 2.5, "{name}: {fastest} m/s apart, {along} m/s the way it was struck");
        assert!(blows == 0 && moving == 0, "{name}: {blows} hard contacts, {moving} moving");
        assert_eq!(sim.counters.bodies_surfaced, 0, "{name}: pieces sank into the ground");
        println!("{name}: {most} pieces, {lost} of {whole} cells lost ({:.1} %), {fastest:.2} m/s apart and {along:.2} along at first, {moving} still moving, {blows} hard contacts after four seconds, slowest tick {slowest_tick:.1} ms", 100.0 * lost as f32 / whole as f32);
    }
}

/// The land past the box comes in round the player with its water at rest:
/// nothing flows in a lake that nobody touched, though the ground fills part
/// of many of the water cells on its bed.
#[test]
fn a_lake_loaded_round_the_player_is_at_rest() {
    use papinvox_core::gen::{vale_landing, Scene};
    use papinvox_core::sim::{Command, Sim};
    let p = GenParams { caves: true, scene: Scene::Vale, bridge: false, ..GenParams::default() };
    let mut sim = Sim::new(generate_world(&p));
    sim.set_terrain(&p);
    sim.submit(Command::Focus { at: vale_landing(&p) });
    let box_water = sim.water.all_units(&sim.world);
    let (mut moved, mut awake) = (0, 0);
    for tick in 0..240 {
        sim.step();
        moved += sim.water.stats.moved_last;
        if tick >= 120 {
            awake = awake.max(sim.water.active_count());
        }
    }
    let now = sim.water.all_units(&sim.world);
    assert!(now > box_water + box_water / 20, "water came in with the land: {box_water} to {now}");
    assert!(sim.water.balanced());
    assert_eq!((moved, awake), (0, 0), "units moved, cells awake two seconds on");
}
