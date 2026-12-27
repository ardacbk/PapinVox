//! Fire and the water that puts it out.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    fire::Fire,
    lights::brick_light,
    material::{glows, ids},
    sim::{Command, Sim},
    world::{brick_of, World, BRICK},
};

fn empty() -> World {
    World::with_chunks(IVec3::splat(6))
}

#[test]
fn any_wet_face_quenches_even_across_a_brick() {
    for d in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
        let mut w = empty();
        let c = IVec3::splat(48) - d.max(IVec3::ZERO);
        w.write_cells(&[(c, ids::PLANKS)]);
        let mut f = Fire::default();
        f.ignite(&mut w, c, 0);
        w.write_cells(&[(c + d, ids::WATER)]);
        f.step(&mut w, 6, &papinvox_core::fire::Weather::default());
        assert_eq!(w.material(c), ids::CHAR, "wet face {d}");
        assert!(!f.is_burning(brick_of(c)));
        w.write_cells(&[(c, ids::LOG)]);
        assert_eq!(f.ignite(&mut w, c, 7).cells_changed, 0, "wet fuel cannot ignite");
    }
}

#[test]
fn water_separated_by_a_wall_neither_quenches_nor_hides_the_flame() {
    let mut w = empty();
    let c = IVec3::splat(32);
    w.write_cells(&[(c, ids::PLANKS), (c + IVec3::X, ids::STONE), (c + 2 * IVec3::X, ids::WATER)]);
    let mut f = Fire::default();
    f.ignite(&mut w, c, 0);
    f.step(&mut w, 6, &papinvox_core::fire::Weather::default());
    assert_eq!(w.material(c), ids::EMBER);
    let b = brick_of(c);
    assert!(brick_light(w.brick(b).unwrap(), b * BRICK, &glows()).unwrap().wick.is_some());
    // Taking the burning cell away cannot leave an invisible ignition source.
    w.write_cells(&[(c, 0)]);
    f.step(&mut w, 12, &papinvox_core::fire::Weather::default());
    assert!(f.is_empty());
}

#[test]
fn a_horizontal_jet_hits_fuel_before_the_water_drains_down_the_column() {
    let mut w = empty();
    let at = IVec3::new(96, 80, 96);
    w.fill_box(at - IVec3::new(0, 40, 16), at + IVec3::new(8, 24, 16), ids::PLANKS);
    let mut s = Sim::new(w);
    let from = Vec3::new(48., 84., 98.);
    s.submit(Command::Ignite { at });
    s.submit(Command::SprayWater { from, dir: Vec3::X });
    let mut steam = 0;
    for _ in 0..10 {
        s.step();
        steam += s.fire.steam.len();
    }
    assert!(steam > 0);
    assert_eq!(s.world.material(at), ids::CHAR);
    assert!(!s.fire.is_burning(brick_of(at)));
    assert!(s.water.balanced());
}

#[test]
fn one_pulse_wets_both_edges_of_its_stream_and_stops_at_the_near_face() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        water::{spray_direction, LITRE},
    };
    let chunks = IVec3::new(10, 6, 6);
    let p = GenParams { chunks, scene: Scene::Stored, ..Default::default() };
    let mut w = World::with_chunks(chunks);
    let aim = IVec3::new(224, 130, 130);
    let from = Vec3::new(56.5, 130.5, 130.5);
    let dir = spray_direction(from, aim.as_vec3() + 0.5).unwrap();
    w.fill_box(IVec3::new(224, 0, 88), IVec3::new(232, 176, 176), ids::PLANKS);
    let behind = aim + IVec3::X * 16;
    w.write_cells(&[(behind, ids::PLANKS)]);
    let mut s = Sim::new(w);
    for y in -4..=4 {
        for z in -4..=4 {
            s.submit(Command::Ignite { at: aim + IVec3::new(0, 8 * y, 8 * z) });
        }
    }
    s.submit(Command::Ignite { at: behind });
    s.submit(Command::SprayWater { from, dir });
    s.step();
    assert_eq!(s.water.airborne(), 4 * LITRE);
    let (mut resumed, _) = read_checkpoint(&write_checkpoint(&s, &p)).unwrap();
    let mut wet = std::collections::BTreeSet::new();
    let mut impulse = Vec3::ZERO;
    for d in s.water.drops() {
        impulse += d.vel * (d.units as f32 / LITRE as f32);
    }
    assert!(impulse.cross(dir).length() < 2.0, "{impulse} N s along {dir}");
    assert!((31.0..=33.0).contains(&impulse.length()));
    // the water comes back off the face and falls: follow it down
    for _ in 0..120 {
        s.step();
        resumed.step();
        assert_eq!(s.water.drops(), resumed.water.drops());
        assert_eq!(s.digest(), resumed.digest());
        for at in &s.fire.steam {
            let d = brick_of(at.floor().as_ivec3()) - brick_of(aim);
            wet.insert((d.y, d.z));
            assert_eq!(d.x, 0);
        }
    }
    eprintln!("wet blocks: {wet:?}, jet momentum: {impulse}");
    assert!(wet.contains(&(0, 0)));
    for (a, b) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
        assert!(wet.iter().any(|(y, z)| y * a + z * b > 0), "dry edge {a}, {b}");
    }
    assert!(s.fire.is_burning(brick_of(behind)));
    assert!(s.fire.is_burning(brick_of(aim + IVec3::Z * 32)));
    assert_eq!(s.water.airborne(), 0);
    assert!(s.water.balanced());
}

#[test]
fn removing_a_wall_in_flight_lets_the_stream_reach_the_next_one() {
    use papinvox_core::water::spray_direction;
    let mut w = empty();
    let gate = (IVec3::new(80, 0, 32), IVec3::new(82, 160, 160));
    w.fill_box(gate.0, gate.1, ids::STONE);
    let at = IVec3::new(160, 96, 96);
    w.fill_box(IVec3::new(160, 0, 32), IVec3::new(168, 160, 160), ids::PLANKS);
    let mut s = Sim::new(w);
    let from = Vec3::new(24.5, 96.5, 96.5);
    s.submit(Command::Ignite { at });
    s.submit(Command::SprayWater { from, dir: spray_direction(from, at.as_vec3() + 0.5).unwrap() });
    s.step();
    s.submit(Command::Edit { op_id: 1, shape: papinvox_core::world::EditShape::Box { min: gate.0, max: gate.1 }, material: ids::AIR });
    while s.tick < 18 || (s.tick < 150 && s.water.airborne() > 0) {
        s.step();
    }
    assert_eq!(s.world.material(at), ids::CHAR);
    assert_eq!(s.water.airborne(), 0);
    assert!(s.water.balanced());
}

#[test]
fn a_deposit_in_a_pool_ripples_once_even_if_the_camera_pauses() {
    use papinvox_core::effects::Effects;
    let mut w = empty();
    w.fill_box(IVec3::ZERO, IVec3::new(192, 48, 192), ids::WATER);
    let mut s = Sim::new(w);
    let mut fx = Effects::new();
    s.submit(Command::SprayWater { from: Vec3::splat(96.5), dir: Vec3::NEG_Y });
    s.step();
    // until the first of it is in the pool (half of it comes up again)
    while s.tick < 30 {
        fx.begin_frame();
        fx.update(&mut s);
        if !fx.impacts.is_empty() {
            break;
        }
        s.step();
    }
    assert!(!fx.impacts.is_empty());
    assert!(fx.impacts.iter().all(|v| (v[0] - 96.).abs() <= 8. && (v[1] - 96.).abs() <= 8.));
    fx.begin_frame();
    fx.update(&mut s);
    assert!(fx.impacts.is_empty());
    assert!(s.water.balanced());
}

#[test]
fn an_aimed_jet_reaches_a_voxel_above_or_below_the_nozzle() {
    use papinvox_core::water::spray_direction;
    let from = Vec3::new(24.5, 124.5, 36.5);
    assert!(spray_direction(from, from).is_none());
    assert!(spray_direction(from, from + Vec3::Y * 320.).is_none());
    for height in [68, 124, 175] {
        let mut w = World::with_chunks(IVec3::new(16, 10, 6));
        let at = IVec3::new(336, height, 82);
        w.write_cells(&[(at, ids::PLANKS)]);
        let dir = spray_direction(from, at.as_vec3() + 0.5).unwrap();
        let mut s = Sim::new(w);
        s.submit(Command::Ignite { at });
        s.submit(Command::SprayWater { from, dir });
        let mut quenched = false;
        for _ in 0..45 {
            s.step();
            quenched |= !s.fire.steam.is_empty();
        }
        assert!(quenched && s.world.material(at) == ids::CHAR, "target {at}");
    }
}

#[test]
fn submerged_loose_embers_char_in_the_body_frame() {
    let mut w = empty();
    w.fill_box(IVec3::ZERO, IVec3::splat(128), ids::WATER);
    let mut s = Sim::new(w);
    let b = VoxelBody::from_world_cells(0, &[(IVec3::splat(64), ids::EMBER)]);
    s.spawn_body(b);
    // (the water finds it at the end of the first tick)
    s.step();
    s.step();
    assert_eq!(s.bodies[0].get(IVec3::ZERO), ids::CHAR);
    assert_eq!(s.fire.steam.len(), 1);
    assert!(s.water.balanced());
}

#[test]
fn lifted_fuel_keeps_its_deadline_through_a_cut_and_resume() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save,
        world::EditShape,
    };
    let mut w = empty();
    w.fill_box(IVec3::ZERO, IVec3::new(192, 48, 192), ids::STONE);
    let lo = IVec3::splat(48);
    w.fill_box(lo, lo + IVec3::new(56, 16, 16), ids::PLANKS);
    let mut s = Sim::new(w);
    for x in 0..7 {
        for y in 0..2 {
            for z in 0..2 {
                s.submit(Command::Ignite { at: lo + 8 * IVec3::new(x, y, z) });
            }
        }
    }
    s.submit(Command::Object { op_id: 1, at: lo, lift: true });
    s.step();
    assert_eq!(s.bodies.len(), 1);
    s.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(72, 48, 40), max: IVec3::new(80, 72, 72) }, material: ids::AIR });
    // (what burned there before it was lifted is forgotten in its turn)
    for _ in 0..papinvox_core::fire::EVERY_TICKS {
        s.step();
    }
    assert_eq!(s.bodies.len(), 2);
    assert_eq!(s.fire.len(), 24);
    let p = GenParams { chunks: IVec3::splat(6), scene: Scene::Stored, ..Default::default() };
    let (mut copy, _) = save::read_checkpoint(&save::write_checkpoint(&s, &p)).unwrap();
    assert_eq!(copy.digest(), s.digest());
    let out = (papinvox_core::material::burn(ids::PLANKS) * papinvox_core::sim::TICK_HZ as f32).ceil() as u64;
    for sim in [&mut s, &mut copy] {
        while sim.tick < out {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::EMBER)));
        // (each of them has its turn once in an update)
        for _ in 0..papinvox_core::fire::EVERY_TICKS {
            sim.step();
            assert!(sim.fire.steam.is_empty());
        }
        assert!(sim.fire.is_empty());
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::CHAR)));
    }
}
