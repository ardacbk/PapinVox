//! Resolution 4 (2.5 cm cells, the demo's default). The resolution is
//! process-wide, so these tests live in their own test binary.

use papinvox_core::flora::specimens;
use papinvox_core::gen::{generate_world, GenParams};
use papinvox_core::glam::Vec3;
use papinvox_core::player::Player;

const R: i32 = 4;

#[test]
fn pump_outlet_handles_every_floor_alignment_and_stops_at_a_thin_lid() {
    use papinvox_core::{
        glam::IVec3,
        material::ids::STONE,
        water::{pump_outlet, Water},
        world::World,
    };
    papinvox_core::set_res(R);
    for y in 8..16 {
        let mut world = World::with_chunks(IVec3::ONE);
        world.fill_box(IVec3::ZERO, IVec3::new(32, y + 1, 32), STONE);
        let floor = IVec3::new(16, y, 16);
        let nozzle = pump_outlet(&world, floor, IVec3::Y).unwrap();
        assert!(nozzle.y > y && nozzle.y <= y + R);
        let mut water = Water::from_world(&world);
        assert!(water.pump(&world, nozzle, false) > 0);
        assert!(water.balanced());
        if y == 14 {
            assert_eq!(nozzle.y, 16);
            world.fill_box(IVec3::new(0, 16, 0), IVec3::new(32, 17, 32), STONE);
            assert_eq!(pump_outlet(&world, floor, IVec3::Y), None);
        }
    }
}

/// When the last majority collider voxel disappears, a large thin piece
/// switches to all its occupied 10 cm cells. Later cuts patch that shape.
#[test]
fn large_carves_match_fresh_colliders_and_checkpoint_mass() {
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::{IVec3, Quat};
    use papinvox_core::material::ids::{LOG, STONE};
    use papinvox_core::physics::Physics;
    use papinvox_core::world::{EditShape, World};
    papinvox_core::set_res(R);
    let world = World::with_chunks(IVec3::new(7, 2, 7));
    let mut cells: Vec<_> = (0..192).flat_map(|z| (0..192).map(move |x| (IVec3::new(x, 0, z), LOG))).collect();
    cells.extend((1..4).flat_map(|y| (88..92).flat_map(move |z| (88..92).map(move |x| (IVec3::new(x, y, z), STONE)))));
    let mut b = VoxelBody::from_local(1, IVec3::new(192, 4, 192), &cells, Vec3::Y * 20.0, Quat::IDENTITY);
    let mut ph = Physics::new();
    ph.sync(&world, &[], std::slice::from_ref(&b));
    assert!(ph.cast_ray_body(1, Vec3::new(7.0, 60.0, 7.0), Vec3::NEG_Y, 100.0).is_none());
    for shape in
        [EditShape::Box { min: IVec3::new(88, 21, 88), max: IVec3::new(92, 24, 92) }, EditShape::Box { min: IVec3::new(0, 20, 0), max: IVec3::new(16, 24, 16) }]
    {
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
        for z in (1..192).step_by(4) {
            for x in (1..192).step_by(4) {
                let origin = Vec3::new(x as f32, 60.0, z as f32);
                let ray = |ph: &Physics| ph.cast_ray_body(1, origin, Vec3::NEG_Y, 100.0);
                assert_eq!(ray(&ph), ray(&reference), "collider at {x}, {z}");
            }
        }
    }
}

#[test]
fn a_thin_plank_settles_on_still_water_at_2_5cm() {
    use papinvox_core::body::cell_m;
    use papinvox_core::gen::AcceptanceLayout;
    use papinvox_core::glam::IVec3;
    use papinvox_core::material::ids;
    use papinvox_core::sim::{Command, Sim};
    use papinvox_core::world::EditShape;
    papinvox_core::set_res(R);
    let mut sim = Sim::new(generate_world(&GenParams::acceptance(R)));
    let min = IVec3::new(28, 192, 68);
    let shape = EditShape::Box { min, max: min + IVec3::new(5, 2, 7) };
    sim.submit(Command::Edit { op_id: 1, shape, material: ids::PLANKS });
    sim.step();
    sim.submit(Command::Object { op_id: 2, at: min, lift: true });
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for tick in 0..1800 {
        sim.step();
        if tick >= 1500 {
            let y = sim.bodies[0].com_world().y * cell_m();
            low = low.min(y);
            high = high.max(y);
        }
    }
    assert!(sim.bodies[0].sleeping, "still active after 30 s");
    assert!(high - low <= 0.01, "late vertical excursion {} m", high - low);
    assert!((sim.water_forces[0].fraction - 0.6).abs() < 0.03, "floating at displaced water equilibrium");
    let (min, max) = AcceptanceLayout::at_res(R).dam;
    sim.submit(Command::Edit { op_id: 3, shape: EditShape::Box { min, max }, material: ids::AIR });
    for _ in 0..600 {
        sim.step();
    }
    assert!(sim.bodies[0].com_world().y * cell_m() < low - 0.02, "the plank follows the receding water");
}

/// A crouching player walks into the hollow plane tree through its doorway
/// and can stand up inside; standing it stops at the doorway.
#[test]
fn hollow_plane_fits_a_crouching_player_at_2_5cm() {
    papinvox_core::set_res(R);
    let p = GenParams::specimens(R, false);
    let world = generate_world(&p);
    let (f, _) = specimens(&p, false);
    let base = f.hollows[0].0;
    let none = |_: Vec3, _: Vec3| false;
    let walk = |crouch: bool| {
        let mut pl = Player::new(base - Vec3::Z * 25.0 * R as f32);
        pl.crouch(&world, &none, crouch);
        for _ in 0..240 {
            pl.step(&world, Vec3::Z * 12.0 * R as f32, false, 1.0 / 60.0);
        }
        pl
    };
    let mut pl = walk(true);
    assert!((pl.pos.z - base.z).abs() < 4.0 * R as f32 && (pl.pos.y - base.y).abs() < 1.0, "inside the hollow: {} (base {base})", pl.pos);
    pl.crouch(&world, &none, false);
    assert!(!pl.crouching, "room to stand up inside");
    let pl = walk(false);
    assert!(base.z - pl.pos.z > 5.0 * R as f32, "standing it stops at the doorway: {} (base {base})", pl.pos);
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
    papinvox_core::set_res(R);
    let mut world = World::with_chunks(IVec3::new(3, 8, 3));
    world.fill_box(IVec3::ZERO, IVec3::new(96, 4, 96), STONE);
    let mut sim = Sim::new(world);
    let iron = lookup("iron").unwrap_or(STONE);
    let (bar, link, n, radius) = (2, IVec3::new(8, 12, 2), 12, 20);
    let pitch = link.y - 2 * bar;
    let hook = IVec3::new(48, 240, 48);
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
            join(&mut sim, top + Vec3::Y * 2.0, top);
        } else {
            join(&mut sim, top - Vec3::Y * bar as f32, top - Vec3::Y * (bar - 1) as f32);
        }
    }
    let length = n * pitch + 2 * bar;
    let centre = hook - IVec3::Y * (length + radius + 2);
    let mut ball = vec![];
    for i in 0..(2 * radius + 1).pow(3) {
        let d = IVec3::new(i % (2 * radius + 1), (i / (2 * radius + 1)) % (2 * radius + 1), i / (2 * radius + 1).pow(2)) - radius;
        if d.as_vec3().length() <= radius as f32 + 0.3 {
            ball.push((centre + d, STONE));
        }
    }
    let ball = sim.spawn_body(VoxelBody::from_world_cells(0, &ball));
    let crown = (centre + IVec3::Y * radius).as_vec3() + 0.5;
    join(&mut sim, crown + Vec3::Y * 2.0, crown);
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
            sim.submit(Command::Pull { body: ball, at: from, target: from + Vec3::X * 80.0, force: 20_000.0 });
        }
        sim.step();
        open = sim.joints.iter().map(|j| j.at[0].distance(j.at[1])).fold(open, f32::max);
        let at = at(&sim, ball).unwrap();
        far = far.max((at.x - start.x) / (10.0 * R as f32));
        reach = reach.max(at.distance(hook.as_vec3()));
    }
    eprintln!("chain of rings, pushed: swung {far:.2} m out, joints opened {open:.3} cells at most, {} joints left", sim.joints.len());
    assert!(far > 0.5, "it swung: {far} m");
    assert!(open < 0.25, "no joint came open: {open} cells");
    assert!(reach < start.distance(hook.as_vec3()) + 1.0, "and it got no longer: {reach} cells");
    assert_eq!(sim.joints.len(), n as usize + 1);
}

/// Every material breaks its own way at 2.5 cm, with cracks one cell wide,
/// and what a blow has cracked does not burst apart: the pieces stay where
/// they were until something moves them.
#[test]
fn walls_struck_at_2_5cm_crack_each_their_own_way_and_do_not_burst() {
    use papinvox_core::{
        glam::IVec3,
        material::{ids::*, register, MaterialDef},
        sim::{Command, Sim},
        world::World,
    };
    papinvox_core::set_res(R);
    let glass = register(MaterialDef::new("res4_test_glass", [0.8, 0.9, 0.9]).glass([0.9; 3], 0.0)).unwrap();
    // a wall 2 m wide and 1.6 m high on a stone floor, struck in the middle
    for (name, m, thick, energy) in [("glass", glass, 2, 900.0), ("stone", STONE, 8, 3.0e4), ("brick", BRICK, 8, 3.0e4), ("wood", PLANKS, 4, 6.0e4)] {
        let mut world = World::with_chunks(IVec3::new(4, 3, 2));
        world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 64), STONE);
        world.fill_box(IVec3::new(24, 8, 28), IVec3::new(104, 72, 28 + thick), m);
        let whole = (80 * 64 * thick) as i64;
        let floor = if m == STONE { 128 * 8 * 64 } else { 0 };
        let mut sim = Sim::new(world);
        sim.submit(Command::Strike { at: Vec3::new(64.0, 40.0, 28.0), dir: Vec3::Z, energy });
        let (mut fastest, mut slowest_tick, mut most) = (0.0f32, 0.0f32, 0);
        let mut blows = 0;
        for k in 0..240 {
            let t = std::time::Instant::now();
            sim.step();
            slowest_tick = slowest_tick.max(t.elapsed().as_secs_f32() * 1000.0);
            if k > 0 {
                blows += sim.blows.len();
            }
            most = most.max(sim.bodies.len());
            if k < 12 {
                // sideways: what is not falling
                fastest = sim.bodies.iter().map(|b| (b.linvel * Vec3::new(1.0, 0.0, 1.0)).length()).fold(fastest, f32::max);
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
        assert!(fastest < 1.5 && blows <= 8 && moving == 0, "{name}: {fastest} m/s sideways, {blows} hard contacts, {moving} moving");
        println!("{name}: {most} pieces, {lost} of {whole} cells lost ({:.1} %), fastest sideways at first {fastest:.2} m/s, {moving} still moving, {blows} hard contacts after, slowest tick {slowest_tick:.1} ms", 100.0 * lost as f32 / whole as f32);
    }
}

/// The land past the box comes in round the player with its water at rest:
/// nothing flows in a lake that nobody touched. At 2.5 cm the bed of a lake
/// is partly ground in many 10 cm cells; counted by the cells the ground
/// left them, those came in a quarter short of water, and as soon as loading
/// woke them the whole lake ran into its own bed (a third of a million
/// units, over six thousand cells awake for as long as the game ran).
#[test]
fn a_lake_loaded_round_the_player_is_at_rest_at_2_5cm() {
    use papinvox_core::gen::{vale_landing, Scene};
    use papinvox_core::sim::{Command, Sim};
    papinvox_core::set_res(R);
    let p = GenParams { caves: true, scene: Scene::Vale, bridge: false, ..GenParams::at_res(R) };
    let mut sim = Sim::new(generate_world(&p));
    sim.set_terrain(&p);
    sim.submit(Command::Focus { at: vale_landing(&p) });
    let box_water = sim.water.total;
    let (mut moved, mut awake) = (0, 0);
    for tick in 0..240 {
        sim.step();
        moved += sim.water.stats.moved_last;
        if tick >= 120 {
            awake = awake.max(sim.water.active_count());
        }
    }
    assert!(sim.water.total > box_water + box_water / 20, "water came in with the land: {} to {}", box_water, sim.water.total);
    assert!(sim.water.balanced());
    assert_eq!((moved, awake), (0, 0), "units moved, cells awake two seconds on");
}

/// A world begun under rule 16 has the short water of that rule in the bed
/// of its lakes, and a save keeps it. Woken, such a lake never came to rest
/// under rule 16: the water pushed sideways at depth came out of the full
/// cell it was pushed from, each gap had a level of its own far under the
/// surface, and the water round it ran in (some seven thousand cells awake
/// after half a minute, 50 ms a step). Under the rule a world is brought to
/// when it is opened the lake fills its bed once and sleeps.
#[test]
fn a_lake_of_rule_16_comes_to_rest_under_the_newest_rule_at_2_5cm() {
    use papinvox_core::gen::{vale_landing, Scene};
    use papinvox_core::sim::{Command, Sim, SUPPORT_REV};
    papinvox_core::set_res(R);
    let p = GenParams { caves: true, scene: Scene::Vale, bridge: false, ..GenParams::at_res(R) };
    let mut sim = Sim::new(generate_world(&p));
    let full = sim.water.total;
    sim.configure_from_replay("# seed 1337 gen-v1 place-support=0 res=4 search=16/12000\n");
    assert!(sim.water.total < full, "rule 16 took in less water: {} of {full}", sim.water.total);
    sim.set_terrain(&p);
    sim.submit(Command::Focus { at: vale_landing(&p) });
    sim.submit(Command::Rules { rev: SUPPORT_REV });
    let mut most = 0;
    for _ in 0..1000 {
        sim.step();
        most = most.max(sim.water.active_count());
    }
    assert_eq!(sim.support_rev, SUPPORT_REV);
    assert!(most > 1000, "the lake was woken: {most} cells");
    assert!(sim.water.balanced());
    assert_eq!((sim.water.active_count(), sim.water.stats.moved_last), (0, 0));
}
