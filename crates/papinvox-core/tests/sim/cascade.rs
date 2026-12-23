//! Falling and flying water: what it pushes, where it lands, and that none
//! of it is lost on the way (see `drops.rs` for the parcels themselves).
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    joint::JointKind,
    material::ids,
    sim::{Command, Sim},
    world::World,
};

fn basin() -> Sim {
    let mut w = World::with_chunks(IVec3::new(6, 8, 6));
    w.fill_box(IVec3::ZERO, IVec3::new(192, 16, 192), ids::STONE);
    Sim::new(w)
}

fn feed(s: &mut Sim, x: i32) {
    if s.tick.is_multiple_of(2) {
        s.submit(Command::Pump { at: IVec3::new(x, 208, 88), drain: false, litres: 2 });
    }
    s.step();
    assert!(s.water.balanced());
}

fn paddle(x: i32) -> (f32, f32) {
    let mut s = basin();
    let mut cells = vec![];
    // A paddle one cell thick on a frictionless axle.
    for z in 64..112 {
        for x in 32..160 {
            cells.push((IVec3::new(x, 96, z), ids::PLANKS));
        }
    }
    s.world.write_cells(&[(IVec3::new(96, 96, 63), ids::STONE)]);
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    s.submit(Command::Join {
        kind: JointKind::Hinge as u8,
        a: Vec3::new(96., 96.5, 63.5),
        b: Vec3::new(96., 96.5, 64.5),
        length: 0.,
        axis: Vec3::Z,
        strength: 0.,
    });
    let mut turn = 0.;
    let mut torque = 0.;
    for _ in 0..60 {
        feed(&mut s, x);
        assert_eq!(s.joints.len(), 1);
        turn += s.bodies[0].angvel.z / 60.;
        torque += s.water_forces[0].torque.z / 60.;
    }
    (turn, torque)
}

#[test]
fn a_thin_blade_intercepts_the_stream_and_the_torque_reverses_across_the_axis() {
    let (left, right) = (paddle(56), paddle(136));
    eprintln!("fall on a one-voxel blade: left {left:?}, right {right:?} (rad, N m s)");
    assert!(left.0 > 0.25 && right.0 < -0.25);
    assert!(left.1 > 0. && right.1 < 0.);
}

#[test]
fn a_closed_loop_cannot_overfill_or_destroy_a_partial_litre() {
    let mut s = basin();
    let from = IVec3::new(24, 24, 24);
    let to = IVec3::new(104, 120, 104);
    // The receiver has one 8 L layer with an open top. A 7.5 L
    // prefill leaves half a litre, less than one command unit.
    s.world.fill_box(IVec3::new(80, 96, 80), IVec3::new(128, 128, 128), ids::STONE);
    s.world.fill_box(IVec3::new(96, 112, 96), IVec3::new(112, 128, 112), ids::AIR);
    s.world.fill_box(IVec3::new(96, 112, 96), IVec3::new(112, 128, 112), ids::WATER);
    s.world.fill_box(IVec3::new(96, 126, 96), IVec3::new(104, 128, 112), ids::AIR);
    s.world.fill_box(IVec3::new(16, 16, 16), IVec3::new(32, 32, 32), ids::WATER);
    let mut s = Sim::new(s.world);
    let before = s.water.held();
    assert_eq!(s.water.transfer(&s.world, from, to, 30), 32);
    assert_eq!(s.water.transfer(&s.world, from, to, 30), 0);
    assert_eq!(s.water.vol(IVec3::new(6, 8, 6)), 0);
    assert_eq!(s.water.vol(IVec3::splat(1)), 480);
    assert_eq!((s.water.held(), s.water.sources, s.water.sinks), (before, 0, 0));
    assert!(s.water.balanced());
}

#[test]
fn checkpoint_in_free_fall_preserves_momentum_and_transfer_commands() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        replay::{parse_replay, write_replay},
        save,
    };
    let mut a = basin();
    for _ in 0..25 {
        feed(&mut a, 88);
    }
    let cmd = Command::Transfer { from: IVec3::new(88, 184, 88), to: IVec3::new(144, 208, 144), litres: 3 };
    a.submit(cmd);
    let p = GenParams { chunks: IVec3::new(6, 8, 6), scene: Scene::Stored, ..Default::default() };
    let bytes = save::write_checkpoint(&a, &p);
    let (mut b, _) = save::read_checkpoint(&bytes).unwrap();
    assert_eq!(a.digest(), b.digest());
    for _ in 0..100 {
        a.step();
        b.step();
        assert_eq!(a.digest(), b.digest(), "tick {}", a.tick);
        assert!(a.water.balanced() && b.water.balanced());
    }
    assert_eq!(parse_replay(&write_replay(&a.log)).unwrap(), a.log);
}

#[test]
fn a_one_voxel_bulkhead_holds_at_every_alignment() {
    use papinvox_core::water::Water;
    for axis in 0..3 {
        for offset in 0..16 {
            let mut w = World::with_chunks(IVec3::splat(4));
            w.fill_box(IVec3::ZERO, IVec3::splat(128), ids::STONE);
            let mut a = IVec3::splat(48);
            let mut b = IVec3::splat(80);
            a[axis] = 16;
            b[axis] = 112;
            w.fill_box(a, b, ids::AIR);
            let wall = 48 + offset;
            let mut lo = a;
            let mut hi = b;
            lo[axis] = wall;
            hi[axis] = wall + 1;
            w.fill_box(lo, hi, ids::STONE);
            let mut fluid = Water::from_world(&w);
            let mut inlet = IVec3::splat(60);
            inlet[axis] = 96;
            let injected = fluid.pump(&w, inlet, false);
            assert!(injected > 0);
            for _ in 0..18 {
                fluid.step(&w, &[]);
                let writes = fluid.render_writes(&w);
                w.write_cells(&writes);
            }
            assert!(fluid.balanced());
            for t in 16..wall {
                let mut p = inlet;
                p[axis] = t;
                assert_ne!(w.material(p), ids::WATER, "water crossed the wall at {wall} on axis {axis} reaching {p}");
            }
        }
    }
}

#[test]
fn a_spray_hit_cannot_land_above_a_sealed_ceiling() {
    use papinvox_core::water::{Flight, Water, UNIT};
    let mut w = World::with_chunks(IVec3::splat(6));
    w.fill_box(IVec3::ZERO, IVec3::splat(192), ids::STONE);
    w.fill_box(IVec3::new(64, 64, 64), IVec3::new(112, 80, 80), ids::AIR);
    w.fill_box(IVec3::new(80, 64, 64), IVec3::new(96, 80, 80), ids::WATER);
    w.fill_box(IVec3::new(64, 96, 64), IVec3::new(112, 160, 80), ids::AIR);
    let mut fluid = Water::from_world(&w);
    let dst = IVec3::new(5, 4, 4);
    let src = dst - IVec3::X;
    fluid.sources += i64::from(UNIT);
    fluid.flights.push(Flight { src, to: dst, units: UNIT, from: (src * 16).as_vec3(), vel: Vec3::X * 8., launch: 0, land: 1 });
    fluid.land(&w, 1);
    fluid.land(&w, 2);
    assert!(fluid.balanced());
    assert_eq!(fluid.vol(dst + IVec3::Y * 2), 0);
    assert_eq!(fluid.vol(src) + fluid.vol(dst + IVec3::X), UNIT);
}

#[test]
fn a_horizontal_jet_transfers_momentum_to_the_face_it_hits() {
    let mut s = basin();
    let mut cells = vec![];
    for y in 60..120 {
        for z in 60..120 {
            cells.push((IVec3::new(110, y, z), ids::STONE));
        }
    }
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let from = Vec3::new(64., 96., 90.);
    s.submit(Command::SprayWater { from, dir: Vec3::X });
    let mut impulse = Vec3::ZERO;
    for _ in 0..9 {
        s.step();
        impulse += s.water_forces[0].force / 60.;
    }
    assert!(impulse.x > 15. && impulse.x <= 32.01, "four litres moving at 8 m/s, {impulse} N s");
    assert!(s.water.balanced());
}

#[test]
fn a_detached_vessel_conserves_water_through_splash_and_landing() {
    let (mut s, gate) = circuit(false);
    let initial = s.water.held();
    s.submit(Command::Edit { op_id: 1, shape: gate, material: ids::AIR });
    let mut splash = 0;
    for _ in 0..240 {
        s.step();
        let air = s.water.airborne();
        splash = splash.max(air);
        let (stored, excess) = s.water.audit(&s.world);
        // what spills over the rim of this small world leaves it, counted
        assert_eq!((stored + air + s.water.sinks, excess), (initial, 0));
        assert!(s.water.balanced());
    }
    assert!(splash > 0);
}

fn circuit(on_piers: bool) -> (Sim, papinvox_core::world::EditShape) {
    use papinvox_core::world::EditShape;
    let mut w = basin().world;
    w.fill_box(IVec3::new(16, 16, 16), IVec3::new(176, 96, 176), ids::STONE);
    w.fill_box(IVec3::new(32, 16, 32), IVec3::new(160, 96, 160), ids::AIR);
    w.fill_box(IVec3::new(32, 16, 32), IVec3::new(160, 48, 160), ids::WATER);
    w.fill_box(IVec3::new(32, 144, 32), IVec3::new(160, 208, 160), ids::STONE);
    w.fill_box(IVec3::new(48, 160, 48), IVec3::new(144, 208, 144), ids::WATER);
    if on_piers {
        for x in [16, 144] {
            for z in [16, 144] {
                w.fill_box(IVec3::new(x, 96, z), IVec3::new(x + 32, 144, z + 32), ids::STONE);
            }
        }
    }
    let gate = EditShape::Box { min: IVec3::new(80, 144, 96), max: IVec3::new(112, 160, 112) };
    (Sim::new(w), gate)
}

#[test]
fn an_open_return_circuit_survives_a_full_stop_and_restart() {
    use papinvox_core::water::UNIT;
    // The upper vessel is open to the air. The feed can deliver more
    // than the small drain can take. No catch-all lid stops an overfill.
    let (mut s, gate) = circuit(true);
    let initial = s.water.held();
    let mut running = [0; 2];
    for t in 0..900 {
        if t % 300 == 0 {
            s.submit(Command::Edit { op_id: t + 1, shape: gate, material: if t == 300 { ids::STONE } else { ids::AIR } });
        }
        s.submit(Command::Transfer { from: IVec3::new(56, 24, 56), to: IVec3::new(56, 200, 56), litres: 12 });
        s.step();
        // A splash can leave this small world over the wall of the basin:
        // that is counted, and it is under half a percent.
        assert!(s.water.balanced() && s.water.sources == 0 && s.water.sinks < initial / 200, "{} units left", s.water.sinks);
        let initial = initial - s.water.sinks;
        if t % 10 == 0 {
            assert!(s.bodies.is_empty(), "unsupported tank at step {t}");
            assert_eq!(s.water.audit(&s.world), (initial - s.water.airborne(), 0), "step {t}");
            // a few drops of the splash clear the wall of the basin, no more
            let mut outside = 0;
            for x in 0..12 {
                for z in 0..12 {
                    assert_eq!(s.water.vol(IVec3::new(x, 13, z)), 0, "overflow at tick {t}");
                    if !(2..10).contains(&x) || !(2..10).contains(&z) {
                        outside += i64::from(s.water.vol(IVec3::new(x, 1, z)));
                    }
                }
            }
            assert!(outside < 2 * i64::from(UNIT), "leak at tick {t}: {outside} units");
        }
        if t % 300 >= 100 {
            // the water under the gate is in the air on its way down
            let flow = s.water.airborne();
            if t < 300 {
                running[0] += i32::from(flow > 0);
            } else if t >= 600 {
                running[1] += i32::from(flow > 0);
            } else {
                assert_eq!(flow, 0, "gate shut at tick {t}");
            }
        }
    }
    eprintln!("two runs: {running:?} of 200 wet ticks each, {} litres conserved", initial / i64::from(UNIT));
    assert_eq!(running, [200, 200]);
}
