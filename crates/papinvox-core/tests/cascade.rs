//! Falling sheets drive a moving surface by exchanging momentum. No scene
//! assets, motor or prescribed angular motion are used. From rule 16 the
//! fall is parcels in the air (see `drops.rs`); the tests of the sheet
//! itself run under rule 15.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    joint::JointKind,
    material::ids,
    sim::{Command, Sim},
    world::World,
};

fn basin() -> Sim {
    papinvox_core::set_res(4);
    let mut w = World::with_chunks(IVec3::new(3, 4, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(96, 8, 96), ids::STONE);
    Sim::new(w)
}
fn feed(s: &mut Sim, x: i32) {
    if s.tick.is_multiple_of(2) {
        s.submit(Command::Pump { at: IVec3::new(x, 104, 44), drain: false, litres: 2 });
    }
    s.step();
    assert!(s.water.balanced());
}

#[test]
fn a_steady_pour_makes_a_connected_accelerating_column() {
    let mut s = basin();
    s.support_rev = 15;
    let mut worst = 0;
    let mut speed = Vec3::ZERO;
    for t in 0..100 {
        feed(&mut s, 44);
        if t < 72 {
            continue;
        }
        let mut empty = 0;
        for y in 24..96 {
            let mut row = false;
            for x in 40..48 {
                for z in 40..48 {
                    row |= s.world.material(IVec3::new(x, y, z)) == ids::WATER;
                }
            }
            empty += i32::from(!row);
        }
        worst = worst.max(empty);
        for (i, y) in [92., 68., 36.].into_iter().enumerate() {
            speed[i] -= s.water.current(Vec3::new(44., y, 44.)).y / 28.;
        }
    }
    eprintln!("steady pour: {worst} empty rows, speeds {speed} m/s");
    assert_eq!(worst, 0);
    assert!(speed.z > speed.x && speed.x > 0.);
    assert_eq!(s.water.held(), 100 * 64);
}

/// Even a half-cell slot must have a wet section in the aperture,
/// and in every layer below it while the tank discharges.
#[test]
fn an_offset_outlet_keeps_its_wet_section() {
    papinvox_core::set_res(4);
    for (x0, width) in [(36, 4), (44, 8), (36, 16)] {
        let mut w = World::with_chunks(IVec3::new(3, 6, 3));
        w.fill_box(IVec3::ZERO, IVec3::new(96, 8, 96), ids::STONE);
        w.fill_box(IVec3::new(8, 96, 8), IVec3::new(88, 184, 88), ids::STONE);
        w.fill_box(IVec3::new(16, 104, 16), IVec3::new(80, 176, 80), ids::WATER);
        let mut s = Sim::new(w);
        s.support_rev = 15;
        let gate: Vec<_> = (32..64).flat_map(|z| (96..104).flat_map(move |y| (x0..x0 + width).map(move |x| (IVec3::new(x, y, z), ids::AIR)))).collect();
        let cs = s.world.write_cells(&gate);
        s.water.on_world_change(&s.world, &cs);
        let mut worst = 0;
        let mut mismatch = 0;
        let mut mass = 0;
        for i in 0..64 {
            s.step();
            assert!(s.water.balanced());
            if i < 30 || i % 2 != 0 {
                continue;
            }
            let row = |y| (32..64).map(|z| (32..56).filter(|&x| s.world.material(IVec3::new(x, y, z)) == ids::WATER).count()).sum::<usize>();
            let profile: Vec<_> = (64..112)
                .rev()
                .step_by(8)
                .map(|y| {
                    let volume = (4..8).map(|z| (4..7).map(|x| s.water.vol(IVec3::new(x, y / 8, z)) as usize).sum::<usize>()).sum::<usize>();
                    let shown = (y - 7..=y).map(row).sum::<usize>();
                    mass += volume;
                    if y == 103 {
                        mismatch = mismatch.max(shown.abs_diff(volume));
                    }
                    (volume, shown)
                })
                .collect();
            let empty = (64..104).filter(|&y| row(y) == 0).count();
            worst = worst.max(empty);
            if i == 50 {
                eprintln!("slot {width}: stored / drawn (top to bottom) {profile:?}");
            }
        }
        eprintln!("slot {width}: {worst} dry rows, {mismatch} missing in the throat");
        assert!(mass > 0);
        assert_eq!(worst, 0);
        assert_eq!(mismatch, 0);
    }
}

fn paddle(x: i32) -> (f32, f32) {
    let mut s = basin();
    let mut cells = vec![];
    // A single 2.5 cm thick paddle on a frictionless axle.
    for z in 32..56 {
        for x in 16..80 {
            cells.push((IVec3::new(x, 48, z), ids::PLANKS));
        }
    }
    s.world.write_cells(&[(IVec3::new(48, 48, 31), ids::STONE)]);
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    s.submit(Command::Join {
        kind: JointKind::Hinge as u8,
        a: Vec3::new(48., 48.5, 31.5),
        b: Vec3::new(48., 48.5, 32.5),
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
    let (left, right) = (paddle(28), paddle(68));
    eprintln!("fall on a one-voxel blade: left {left:?}, right {right:?} (rad, N m s)");
    assert!(left.0 > 0.25 && right.0 < -0.25);
    assert!(left.1 > 0. && right.1 < 0.);
}

#[test]
fn a_closed_loop_cannot_overfill_or_destroy_a_partial_litre() {
    let mut s = basin();
    let from = IVec3::new(12, 12, 12);
    let to = IVec3::new(52, 60, 52);
    // The receiver has one 8 L layer with an open top. A 7.5 L
    // prefill leaves half a litre, less than one command unit.
    s.world.fill_box(IVec3::new(40, 48, 40), IVec3::new(64, 64, 64), ids::STONE);
    s.world.fill_box(IVec3::new(48, 56, 48), IVec3::new(56, 64, 56), ids::AIR);
    s.world.fill_box(IVec3::new(48, 56, 48), IVec3::new(56, 64, 56), ids::WATER);
    s.world.fill_box(IVec3::new(48, 63, 48), IVec3::new(52, 64, 56), ids::AIR);
    s.world.fill_box(IVec3::new(8, 8, 8), IVec3::new(16, 16, 16), ids::WATER);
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
fn older_replays_import_partial_litres_by_the_original_rule_then_upgrade_in_place() {
    let mut w = basin().world;
    w.fill_box(IVec3::splat(8), IVec3::new(12, 11, 12), ids::WATER);
    let mut sim = Sim::new(w);
    assert_eq!(sim.water.held(), 48);
    sim.configure_from_replay("# seed 3 place-support=1 res=4 search=9/12000\n");
    assert_eq!(sim.water.held(), 64);
    sim.step();
    sim.submit(Command::Rules { rev: 10 });
    sim.step();
    assert_eq!(sim.support_rev, 10);
    assert_eq!(sim.water.held(), 64);
}

#[test]
fn checkpoint_in_free_fall_preserves_momentum_and_transfer_commands() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save,
        sim::{parse_replay, write_replay},
    };
    let mut a = basin();
    for _ in 0..25 {
        feed(&mut a, 44);
    }
    let cmd = Command::Transfer { from: IVec3::new(44, 92, 44), to: IVec3::new(72, 104, 72), litres: 3 };
    a.submit(cmd);
    let p = GenParams { res: 4, chunks: IVec3::new(3, 4, 3), scene: Scene::Stored, ..Default::default() };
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
    papinvox_core::set_res(4);
    for axis in 0..3 {
        for offset in 0..8 {
            let mut w = World::with_chunks(IVec3::splat(2));
            w.fill_box(IVec3::ZERO, IVec3::splat(64), ids::STONE);
            let mut a = IVec3::splat(24);
            let mut b = IVec3::splat(40);
            a[axis] = 8;
            b[axis] = 56;
            w.fill_box(a, b, ids::AIR);
            let wall = 24 + offset;
            let mut lo = a;
            let mut hi = b;
            lo[axis] = wall;
            hi[axis] = wall + 1;
            w.fill_box(lo, hi, ids::STONE);
            let mut fluid = Water::from_world(&w);
            let mut inlet = IVec3::splat(30);
            inlet[axis] = 48;
            let injected = fluid.pump(&w, inlet, false);
            assert!(injected > 0);
            for _ in 0..18 {
                let writes = fluid.step(&w);
                w.write_cells(&writes);
            }
            assert!(fluid.balanced());
            for t in 8..wall {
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
    papinvox_core::set_res(4);
    let mut w = World::with_chunks(IVec3::splat(3));
    w.fill_box(IVec3::ZERO, IVec3::splat(96), ids::STONE);
    w.fill_box(IVec3::new(32, 32, 32), IVec3::new(56, 40, 40), ids::AIR);
    w.fill_box(IVec3::new(40, 32, 32), IVec3::new(48, 40, 40), ids::WATER);
    w.fill_box(IVec3::new(32, 48, 32), IVec3::new(56, 80, 40), ids::AIR);
    let mut fluid = Water::from_world(&w);
    let dst = IVec3::new(5, 4, 4);
    let src = dst - IVec3::X;
    fluid.sources += i64::from(UNIT);
    fluid.flights.push(Flight { src, to: dst, units: UNIT, from: (src * 8).as_vec3(), vel: Vec3::X * 8., launch: 0, land: 1 });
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
    for y in 30..60 {
        for z in 30..60 {
            cells.push((IVec3::new(55, y, z), ids::STONE));
        }
    }
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let from = Vec3::new(32., 48., 45.);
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
    w.fill_box(IVec3::new(8, 8, 8), IVec3::new(88, 48, 88), ids::STONE);
    w.fill_box(IVec3::new(16, 8, 16), IVec3::new(80, 48, 80), ids::AIR);
    w.fill_box(IVec3::new(16, 8, 16), IVec3::new(80, 24, 80), ids::WATER);
    w.fill_box(IVec3::new(16, 72, 16), IVec3::new(80, 104, 80), ids::STONE);
    w.fill_box(IVec3::new(24, 80, 24), IVec3::new(72, 104, 72), ids::WATER);
    if on_piers {
        for x in [8, 72] {
            for z in [8, 72] {
                w.fill_box(IVec3::new(x, 48, z), IVec3::new(x + 16, 72, z + 16), ids::STONE);
            }
        }
    }
    let gate = EditShape::Box { min: IVec3::new(40, 72, 48), max: IVec3::new(56, 80, 56) };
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
        s.submit(Command::Transfer { from: IVec3::new(28, 12, 28), to: IVec3::new(28, 100, 28), litres: 12 });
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
