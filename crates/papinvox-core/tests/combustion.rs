//! Fine-grid fire and water contacts. This binary owns its resolution.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    fire::{block_of, Fire},
    lights::brick_light,
    material::{glows, ids},
    sim::{Command, Sim},
    world::{brick_of, World, BRICK},
};

fn empty() -> World {
    papinvox_core::set_res(4);
    World::with_chunks(IVec3::splat(3))
}

#[test]
fn any_wet_face_quenches_even_across_a_brick() {
    for d in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
        let mut w = empty();
        let c = IVec3::splat(24) - d.max(IVec3::ZERO);
        w.write_cells(&[(c, ids::PLANKS)]);
        let mut f = Fire::default();
        f.ignite(&mut w, c, 0);
        w.write_cells(&[(c + d, ids::WATER)]);
        f.step(&mut w, 6);
        assert_eq!(w.material(c), ids::CHAR, "wet face {d}");
        assert!(!f.is_burning(block_of(c)));
        w.write_cells(&[(c, ids::LOG)]);
        assert_eq!(f.ignite(&mut w, c, 7).cells_changed, 0, "wet fuel cannot ignite");
    }
}

#[test]
fn water_separated_by_a_wall_neither_quenches_nor_hides_the_flame() {
    let mut w = empty();
    let c = IVec3::splat(16);
    w.write_cells(&[(c, ids::PLANKS), (c + IVec3::X, ids::STONE), (c + 2 * IVec3::X, ids::WATER)]);
    let mut f = Fire::default();
    f.ignite(&mut w, c, 0);
    f.step(&mut w, 6);
    assert_eq!(w.material(c), ids::EMBER);
    let b = brick_of(c);
    assert!(brick_light(w.brick(b).unwrap(), b * BRICK, &glows()).unwrap().wick.is_some());
    // Taking the burning cell away cannot leave an invisible ignition source.
    w.write_cells(&[(c, 0)]);
    f.step(&mut w, 12);
    assert!(f.is_empty());
}

#[test]
fn a_horizontal_jet_hits_fuel_before_the_water_drains_down_the_column() {
    let mut w = empty();
    let at = IVec3::new(48, 40, 48);
    w.fill_box(at - IVec3::new(0, 20, 8), at + IVec3::new(4, 12, 8), ids::PLANKS);
    let mut s = Sim::new(w);
    let from = Vec3::new(24., 42., 49.);
    s.submit(Command::Ignite { at });
    s.submit(Command::SprayWater { from, dir: Vec3::X });
    let mut steam = 0;
    for _ in 0..10 {
        s.step();
        steam += s.fire.steam.len();
    }
    assert!(steam > 0);
    assert_eq!(s.world.material(at), ids::CHAR);
    assert!(!s.fire.is_burning(block_of(at)));
    assert!(s.water.balanced());
}

#[test]
fn one_pulse_wets_both_edges_of_its_stream_and_stops_at_the_near_face() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        water::{spray_direction, UNIT},
    };
    papinvox_core::set_res(4);
    let chunks = IVec3::new(5, 3, 3);
    let p = GenParams { chunks, res: 4, scene: Scene::Stored, ..Default::default() };
    let mut w = World::with_chunks(chunks);
    let aim = IVec3::new(112, 65, 65);
    let from = Vec3::new(28.5, 65.5, 65.5);
    let dir = spray_direction(from, aim.as_vec3() + 0.5).unwrap();
    w.fill_box(IVec3::new(112, 0, 44), IVec3::new(116, 88, 88), ids::PLANKS);
    let behind = aim + IVec3::X * 8;
    w.write_cells(&[(behind, ids::PLANKS)]);
    let mut s = Sim::new(w);
    for y in -4..=4 {
        for z in -4..=4 {
            s.submit(Command::Ignite { at: aim + IVec3::new(0, 4 * y, 4 * z) });
        }
    }
    s.submit(Command::Ignite { at: behind });
    s.submit(Command::SprayWater { from, dir });
    s.step();
    assert_eq!(s.water.airborne(), 4 * i64::from(UNIT));
    let (mut resumed, _) = read_checkpoint(&write_checkpoint(&s, &p)).unwrap();
    let mut wet = std::collections::BTreeSet::new();
    let mut impulse = Vec3::ZERO;
    for f in &s.water.flights {
        impulse += f.vel * (0.025 * f32::from(f.units) / f32::from(UNIT));
    }
    assert!(impulse.cross(dir).length() < 0.001);
    assert!((31.8..=32.001).contains(&impulse.length()));
    // the water comes back off the face and falls: follow it down
    for _ in 0..120 {
        s.step();
        resumed.step();
        assert_eq!(s.water.flights, resumed.water.flights);
        assert_eq!(s.digest(), resumed.digest());
        for at in &s.fire.steam {
            let d = block_of(at.floor().as_ivec3()) - block_of(aim);
            wet.insert((d.y, d.z));
            assert_eq!(d.x, 0);
        }
    }
    eprintln!("wet blocks: {wet:?}, jet momentum: {impulse}");
    assert!(wet.contains(&(0, 0)));
    for (a, b) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
        assert!(wet.iter().any(|(y, z)| y * a + z * b > 0), "dry edge {a}, {b}");
    }
    assert!(s.fire.is_burning(block_of(behind)));
    assert!(s.fire.is_burning(block_of(aim + IVec3::Z * 16)));
    assert_eq!(s.water.airborne(), 0);
    assert!(s.water.balanced());
}

#[test]
fn a_moving_plate_intercepts_the_drawn_stream_and_cancels_the_distant_landing() {
    use papinvox_core::effects::{Effects, Kind};
    papinvox_core::set_res(4);
    let mut w = World::with_chunks(IVec3::new(5, 3, 3));
    w.fill_box(IVec3::new(112, 0, 0), IVec3::new(116, 96, 96), ids::STONE);
    let mut s = Sim::new(w);
    // the stream as one arc from the nozzle: from rule 16 it goes on from
    // the plate (see `drops.rs`)
    s.support_rev = 15;
    let from = Vec3::new(24.5, 48.5, 48.5);
    s.submit(Command::SprayWater { from, dir: Vec3::X });
    s.step();
    let forecast = s.water.flights[0].land;
    let cells: Vec<_> = (28..68).flat_map(|y| (28..68).map(move |z| (IVec3::new(56, y, z), ids::STONE))).collect();
    let mut plate = VoxelBody::from_world_cells(0, &cells);
    plate.linvel = Vec3::Z;
    s.spawn_body(plate);
    let mut fx = Effects::new();
    let mut last_visible = 0;
    let mut impulse = 0.;
    while s.tick <= forecast + 3 {
        s.step();
        impulse += s.water_forces[0].force.x / 60.;
        fx.begin_frame();
        fx.update(&mut s);
        let jets: Vec<_> = fx.emitters.iter().filter(|e| e.kind == Kind::Parcel).collect();
        let flights = &s.water.flights;
        assert_eq!(jets.len(), flights.len());
        for (e, f) in jets.iter().zip(flights) {
            let t = (s.tick - 1 - f.launch) as f32 / 60.;
            let gravity = Vec3::Y * (papinvox_core::physics::GRAVITY_MS2 / 0.025);
            assert!(e.pos.distance(from + f.vel * t - gravity * (0.5 * t * t)) < 0.001);
            assert!(e.vel.distance(f.vel - gravity * t) < 0.001);
            assert_eq!(e.jitter, 0.);
            assert!(e.pos.x < 56.);
            last_visible = s.tick;
        }
        assert!(fx.impacts.iter().all(|p| p[0] < 96.), "ring beyond plate");
    }
    assert!(last_visible > 1 && last_visible < forecast);
    assert!((15.0..=32.01).contains(&impulse));
    assert_eq!(s.water.airborne(), 0);
    assert!(s.water.balanced());
}

#[test]
fn removing_the_forecast_wall_in_flight_lets_the_stream_reach_the_next_one() {
    use papinvox_core::water::spray_direction;
    let mut w = empty();
    let gate = (IVec3::new(40, 0, 16), IVec3::new(41, 80, 80));
    w.fill_box(gate.0, gate.1, ids::STONE);
    let at = IVec3::new(80, 48, 48);
    w.fill_box(IVec3::new(80, 0, 16), IVec3::new(84, 80, 80), ids::PLANKS);
    let mut s = Sim::new(w);
    let from = Vec3::new(12.5, 48.5, 48.5);
    s.submit(Command::Ignite { at });
    s.submit(Command::SprayWater { from, dir: spray_direction(from, at.as_vec3() + 0.5).unwrap() });
    s.step();
    let forecast = s.water.flights[0].land;
    s.submit(Command::Edit { op_id: 1, shape: papinvox_core::world::EditShape::Box { min: gate.0, max: gate.1 }, material: ids::AIR });
    while s.tick <= forecast {
        s.step();
    }
    assert_eq!(s.water.total, 0, "nothing left for the water to hit");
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
    w.fill_box(IVec3::ZERO, IVec3::new(96, 24, 96), ids::WATER);
    let mut s = Sim::new(w);
    let mut fx = Effects::new();
    s.submit(Command::SprayWater { from: Vec3::splat(48.5), dir: Vec3::NEG_Y });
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
    assert!(fx.impacts.iter().all(|v| (v[0] - 48.).abs() <= 4. && (v[1] - 48.).abs() <= 4.));
    fx.begin_frame();
    fx.update(&mut s);
    assert!(fx.impacts.is_empty());
    assert!(s.water.balanced());
}

#[test]
fn a_recorded_nozzle_retains_its_rule_through_a_checkpoint_and_replay() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        sim::{parse_replay, write_replay},
        water::UNIT,
    };
    let mut old = Sim::new(empty());
    old.support_rev = 12;
    let p = GenParams { chunks: IVec3::splat(3), res: 4, scene: Scene::Stored, ..Default::default() };
    let bytes = write_checkpoint(&old, &p);
    for advance in [false, true] {
        let (mut s, _) = read_checkpoint(&bytes).unwrap();
        if advance {
            s.submit(Command::Rules { rev: 13 });
        }
        s.submit(Command::SprayWater { from: Vec3::splat(48.5), dir: Vec3::Y });
        s.step();
        let mut replay = read_checkpoint(&bytes).unwrap().0;
        for c in parse_replay(&write_replay(&s.log)).unwrap() {
            replay.submit_timed(c);
        }
        replay.step();
        assert_eq!(s.water.flights, replay.water.flights);
        assert_eq!(s.water.flights.len(), if advance { 13 } else { 1 });
        assert_eq!(s.water.airborne(), 4 * i64::from(UNIT));
        assert_eq!(s.digest(), replay.digest());
    }
}

#[test]
fn an_aimed_jet_reaches_a_voxel_above_or_below_the_nozzle() {
    use papinvox_core::water::spray_direction;
    papinvox_core::set_res(4);
    let from = Vec3::new(12.5, 62.5, 18.5);
    assert!(spray_direction(from, from).is_none());
    assert!(spray_direction(from, from + Vec3::Y * 160.).is_none());
    for height in [34, 62, 87] {
        let mut w = World::with_chunks(IVec3::new(8, 5, 3));
        let at = IVec3::new(168, height, 41);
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
    w.fill_box(IVec3::ZERO, IVec3::splat(64), ids::WATER);
    let mut s = Sim::new(w);
    let b = VoxelBody::from_world_cells(0, &[(IVec3::splat(32), ids::EMBER)]);
    s.spawn_body(b);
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
    w.fill_box(IVec3::ZERO, IVec3::new(96, 24, 96), ids::STONE);
    let lo = IVec3::splat(24);
    w.fill_box(lo, lo + IVec3::new(28, 8, 8), ids::PLANKS);
    let mut s = Sim::new(w);
    for x in 0..7 {
        for y in 0..2 {
            for z in 0..2 {
                s.submit(Command::Ignite { at: lo + 4 * IVec3::new(x, y, z) });
            }
        }
    }
    s.submit(Command::Object { op_id: 1, at: lo, lift: true });
    s.step();
    assert_eq!(s.bodies.len(), 1);
    s.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(36, 24, 20), max: IVec3::new(40, 36, 36) }, material: ids::AIR });
    s.step();
    assert_eq!(s.bodies.len(), 2);
    assert_eq!(s.fire.len(), 24);
    let p = GenParams { res: 4, chunks: IVec3::splat(3), scene: Scene::Stored, ..Default::default() };
    let (mut copy, _) = save::read_checkpoint(&save::write_checkpoint(&s, &p)).unwrap();
    assert_eq!(copy.digest(), s.digest());
    let out = (papinvox_core::material::burn(ids::PLANKS) * papinvox_core::sim::TICK_HZ as f32).ceil() as u64;
    for sim in [&mut s, &mut copy] {
        while sim.tick < out {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::EMBER)));
        sim.step();
        assert!(sim.fire.is_empty());
        assert!(sim.bodies.iter().all(|b| b.solid_cells().all(|(_, m)| m == ids::CHAR)));
        assert!(sim.fire.steam.is_empty());
    }
}
