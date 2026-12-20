//! Point controls and passive joints under changing loads.
use papinvox_core::{
    body::VoxelBody,
    glam::{IVec3, Vec3},
    joint::{Drive, JointKind},
    material::ids::{PLANKS, STONE},
    sim::{Command, Sim},
    world::{MaterialId, World},
};

fn block(sim: &mut Sim, p: IVec3, d: IVec3, material: MaterialId) -> u64 {
    let cells: Vec<_> = (0..d.element_product()).map(|i| (p + IVec3::new(i % d.x, i / d.x % d.y, i / d.x / d.y), material)).collect();
    sim.spawn_body(VoxelBody::from_world_cells(0, &cells))
}

fn machine(kind: JointKind, drive: Drive) -> Sim {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(2)));
    block(&mut sim, IVec3::new(24, 30, 24), IVec3::splat(4), PLANKS);
    let (a, b, axis) = match kind {
        JointKind::Spring => (Vec3::new(26., 45., 26.), Vec3::new(26., 33., 26.), Vec3::Y),
        JointKind::Slider => (Vec3::new(26., 32., 23.), Vec3::new(26., 32., 25.), Vec3::Y),
        _ => (Vec3::new(26., 32., 23.), Vec3::new(26., 32., 25.), Vec3::Z),
    };
    sim.submit(Command::Join { kind: kind as u8, a, b, length: if kind == JointKind::Slider { 6. } else { 0. }, axis, strength: 10_000. });
    sim.submit(Command::Drive { joint: 1, drive });
    sim
}

#[test]
fn a_spring_carries_the_weight_and_a_rail_stops_a_free_slide() {
    for kind in [JointKind::Slider, JointKind::Spring] {
        let mut sim = machine(kind, Drive::Elastic { stiffness: 1200., damping: 300. });
        let b = &sim.bodies[0];
        let from = b.com_world();
        let weight = b.mass.mass_kg * 9.81;
        for _ in 0..300 {
            sim.step();
        }
        let to = sim.bodies[0].com_world();
        let travel = (from.y - to.y) * 0.1;
        eprintln!("{kind:?} deflection {travel:.4} m under {weight:.1} N, load {} N", sim.joints[0].load);
        assert!((travel - weight / 1200.).abs() < 0.01 && (to - from).with_y(0.0).length() < 0.02);
        assert!((sim.joints[0].load - weight).abs() < weight * 0.05);
        if kind == JointKind::Slider {
            sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
            for _ in 0..120 {
                sim.step();
            }
            let travel = from.y - sim.bodies[0].com_world().y;
            assert!((travel - 6.).abs() < 0.05, "lower stop {travel}");
            sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 2., limit: 800. } });
            for _ in 0..120 {
                sim.step();
            }
            let travel = sim.bodies[0].com_world().y - from.y;
            assert!((travel - 6.).abs() < 0.05, "upper stop {travel}");
        }
    }
}

#[test]
fn a_motor_respects_torque_reverses_and_brakes() {
    let mut sim = machine(JointKind::Hinge, Drive::Motor { speed: 4., limit: 4. });
    let inertia = sim.bodies[0].mass.inertia.z_axis.z;
    sim.step();
    let start = sim.bodies[0].angvel.z;
    assert!(start > 0. && start <= 4. / inertia / 60. * 1.01, "start at {start:.4} rad/s");
    for speed in [4., -4., 0.] {
        sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed, limit: 4. } });
        for _ in 0..180 {
            sim.step();
        }
        let b = &sim.bodies[0];
        assert!((b.angvel.z - speed).abs() < 0.03 && b.linvel.length() < 0.01, "speed {speed}, velocity {:?}, angular velocity {:?}", b.linvel, b.angvel);
    }
    sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 1., limit: -1. } });
    sim.step();
    assert_eq!(sim.joints[0].drive, Drive::Motor { speed: 0., limit: 4. });
}

#[test]
fn a_lightly_damped_oscillator_reaches_its_static_deflection() {
    for kind in [JointKind::Spring, JointKind::Slider] {
        let mass = machine(kind, Drive::Free).bodies[0].mass.mass_kg;
        let mut sim = machine(kind, Drive::Elastic { stiffness: 64. * mass, damping: 1.92 * mass });
        let rest = sim.bodies[0].com_world().y * 0.1 - 9.81 / 64.;
        let mut first_sleep = None;
        for t in 0..600 {
            sim.step();
            let b = &sim.bodies[0];
            if b.sleeping && first_sleep.is_none() {
                first_sleep = Some(t);
            }
        }
        let err = (sim.bodies[0].com_world().y * 0.1 - rest).abs();
        eprintln!("{kind:?} first sleep {first_sleep:?}, equilibrium error {err} m");
        assert!(err < 0.001, "spring went to sleep out of balance");
    }
}

#[test]
fn a_slow_motor_and_a_coasting_shaft_stay_in_motion() {
    let mut sim = machine(JointKind::Hinge, Drive::Motor { speed: 0.08, limit: 1. });
    let mut samples = vec![];
    for tick in 0..720 {
        if tick == 360 {
            sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
        }
        sim.step();
        if tick % 120 == 119 {
            samples.push(sim.bodies[0].angvel.z);
        }
    }
    eprintln!("shaft, driven and coasting {samples:?}");
    assert!(samples.iter().all(|v| (*v - 0.08).abs() < 0.002));
}

#[path = "constraints/rotation.rs"]
mod rotation;
#[test]
fn switching_rules_wakes_an_old_slow_drive() {
    let mut sim = machine(JointKind::Hinge, Drive::Motor { speed: 0.08, limit: 1. });
    sim.support_rev = 10;
    for _ in 0..240 {
        sim.step();
    }
    assert!(sim.bodies[0].sleeping, "old logs keep their settling rule");
    sim.submit(Command::Rules { rev: 11 });
    for _ in 0..240 {
        sim.step();
    }
    assert!((sim.bodies[0].angvel.z - 0.08).abs() < 0.002, "upgraded drive at {} rad/s", sim.bodies[0].angvel.z);
}

fn shaft(backing: bool, stop: bool, gap: i32) -> (f32, f32) {
    let mut world = World::with_chunks(IVec3::splat(2));
    if backing {
        world.fill_box(IVec3::new(20, 25, 17), IVec3::new(32, 39, 24 - gap), STONE);
    }
    if stop {
        world.fill_box(IVec3::new(30, 34, 24), IVec3::new(33, 37, 29), STONE);
    }
    let mut sim = Sim::new(world);
    let mut cells = vec![];
    for z in 24..31 {
        let r = if (26..=28).contains(&z) { 8 } else { 1 };
        for x in -r..r {
            for y in -1..1 {
                cells.push((IVec3::new(26 + x, 32 + y, z), STONE));
            }
        }
    }
    let id = sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let axis = Vec3::Z;
    let at = Vec3::new(26., 32., 24.);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: at - axis, b: at + axis, axis, length: 0., strength: 0. });
    for _ in 0..180 {
        sim.step();
    }
    let inertia = sim.bodies[0].mass.inertia.z_axis.z;
    sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 2., limit: inertia * 2. } });
    let mut travelled = 0.;
    for _ in 0..240 {
        sim.step();
        let b = &sim.bodies[0];
        assert_eq!(b.id, id);
        travelled += b.angvel.z / 60.;
    }
    (travelled, sim.bodies[0].angvel.z)
}

#[test]
fn a_flush_axle_can_turn_until_its_arm_meets_a_stop() {
    let free = shaft(false, false, 0);
    let gap = shaft(true, false, 1);
    let flush = shaft(true, false, 0);
    let stop = shaft(true, true, 0);
    eprintln!("free {free:?}, gap {gap:?}, flush {flush:?}, stop {stop:?}");
    assert!(free.0 > 6. && gap.0 > 6. && flush.0 > 6.);
    assert!(stop.0 > 0.03 && stop.0 < 0.4 && stop.1.abs() < 0.01);
}

#[test]
fn cutting_the_pivot_restores_floor_contacts_and_sleep() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(12, 10, 12), IVec3::new(40, 12, 40), STONE);
    let mut sim = Sim::new(world);
    block(&mut sim, IVec3::new(24, 30, 24), IVec3::splat(4), PLANKS);
    // The ground needs the contact direction previously carried by
    // the vertical pivot.
    let pivot = Vec3::new(26., 34., 26.);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: pivot + Vec3::Y, b: pivot - Vec3::Y, axis: Vec3::Y, length: 0., strength: 0. });
    sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 0.02, limit: 1. } });
    for _ in 0..240 {
        sim.step();
    }
    assert!((sim.bodies[0].angvel.y - 0.02).abs() < 0.001);
    sim.submit(Command::Unjoin { joint: 1 });
    for _ in 0..600 {
        sim.step();
    }
    let b = &sim.bodies[0];
    assert!(sim.joints.is_empty() && b.sleeping);
    assert!((b.com_world().y - 14.).abs() < 0.1);
}
#[test]
fn a_spindle_turns_between_two_static_faces() {
    for small in [true, false] {
        let mut world = World::with_chunks(IVec3::splat(2));
        for (a, b) in [(16, 24), (34, 42)] {
            world.fill_box(IVec3::new(24, a, 24), IVec3::new(40, b, 40), STONE);
        }
        let mut sim = Sim::new(world);
        // Exercise both a small compound collider and a toothed voxel
        // collider. Their end caps touch both faces from the first step.
        let mut cells = vec![];
        for y in 24..34 {
            for x in -8i32..8 {
                for z in -8i32..8 {
                    let u = (2 * x + 1).abs();
                    let v = (2 * z + 1).abs();
                    let shaft = u.max(v) <= 1;
                    let wheel = if small {
                        u <= 7 && v <= 1 && y == 28
                    } else {
                        let r2 = u * u + v * v;
                        (27..31).contains(&y) && (r2 <= 12 * 12 || u.min(v) <= 3 || (u - v).abs() <= 2 && r2 <= 16 * 16)
                    };
                    if shaft || wheel {
                        cells.push((IVec3::new(32 + x, y, 32 + z), STONE));
                    }
                }
            }
        }
        let id = sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
        let pivot = Vec3::new(32., 34., 32.);
        let inertia = sim.bodies[0].mass.inertia.y_axis.y;
        // The target is b relative to a. Reverse the ends to check
        // both orientations of a world pivot.
        let sign = if small { -1. } else { 1. };
        sim.submit(Command::Join {
            kind: JointKind::Hinge as u8,
            a: pivot + Vec3::Y * sign,
            b: pivot - Vec3::Y * sign,
            axis: Vec3::Y,
            length: 0.,
            strength: 0.,
        });
        sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: -2., limit: 2. * inertia } });
        let mut angle = 0.;
        for _ in 0..240 {
            sim.step();
            let b = &sim.bodies[0];
            assert_eq!(b.id, id);
            angle += b.angvel.y / 60.;
        }
        let b = &sim.bodies[0];
        eprintln!("{} cells between two bearings: {angle} rad, {} rad/s", cells.len(), b.angvel.y);
        assert!(sign * angle < -6. && (sign * b.angvel.y + 2.).abs() < 0.01);
        assert!((sim.joints[0].load - b.mass.mass_kg * 9.81).abs() < 0.05 * b.mass.mass_kg * 9.81);
    }
}

#[test]
fn drives_and_load_history_survive_a_checkpoint_and_replay() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        sim::{parse_replay, write_replay},
    };
    for (kind, drive) in [(JointKind::Spring, Drive::Elastic { stiffness: 1500., damping: 160. }), (JointKind::Hinge, Drive::Motor { speed: -3., limit: 5. })] {
        let mut a = machine(kind, drive);
        let p = GenParams { chunks: IVec3::splat(2), scene: Scene::Stored, ..Default::default() };
        for _ in 0..40 {
            a.step();
        }
        assert_eq!(parse_replay(&write_replay(&a.log)).unwrap(), a.log);
        let (mut b, _) = read_checkpoint(&write_checkpoint(&a, &p)).unwrap();
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.joints, b.joints);
        assert!(b.joints[0].load > 0.);
        for _ in 0..180 {
            a.step();
            b.step();
        }
        assert!(a.bodies[0].com_world().distance(b.bodies[0].com_world()) < 0.01);
        assert!(a.bodies[0].angvel.distance(b.bodies[0].angvel) < 0.01);
    }
}

#[test]
fn a_grip_at_a_corner_converges_without_driving_the_piece_into_a_spin() {
    for dims in [IVec3::splat(3), IVec3::new(17, 2, 2), IVec3::new(1, 7, 5)] {
        let mut sim = Sim::new(World::new());
        let id = block(&mut sim, IVec3::new(30, 50, 30), dims, PLANKS);
        let grip = Vec3::splat(0.05);
        let target = sim.bodies[0].to_world(grip) + Vec3::new(8.0, 7.0, 5.0);
        let (mut error, mut spin, mut speed) = (0.0f32, 0.0f32, 0.0f32);
        for tick in 0..480 {
            let at = sim.bodies[0].to_world(grip);
            sim.submit(Command::Pull { body: id, at, target, force: 5000.0 });
            sim.step();
            let b = &sim.bodies[0];
            if tick >= 420 {
                error = error.max(b.to_world(grip).distance(target) * 0.1);
                spin = spin.max(b.angvel.length());
                speed = speed.max(b.linvel.length());
            }
        }
        eprintln!("corner grip {dims} final second: {error:.6} m, {spin:.4} rad/s, {speed:.4} m/s");
        assert!(error < 0.01 && spin < 0.12 && speed < 0.04, "an unmoving hand must stop feeding energy to the grip");
    }
}

#[test]
fn a_jointed_load_loses_energy_after_repeated_off_centre_tugs() {
    let mut sim = Sim::new(World::new());
    let n = 12;
    let top = IVec3::new(60, 115, 60);
    let link = IVec3::new(1, 5, 1);
    let anchor = top.as_vec3() + Vec3::new(0.5, 0.0, 0.5);
    for i in 0..=n {
        let p = top - IVec3::Y * (i * 6);
        if i == n {
            block(&mut sim, p - IVec3::new(4, 9, 4), IVec3::splat(9), STONE);
        } else {
            block(&mut sim, p - IVec3::Y * 5, link, STONE);
        }
        let point = anchor - Vec3::Y * (6 * i) as f32;
        sim.submit(Command::Join {
            kind: JointKind::Ball as u8,
            a: point + Vec3::Y * 1.5,
            b: point - Vec3::Y * 0.5,
            length: 0.0,
            axis: Vec3::Y,
            strength: 0.0,
        });
    }
    let centre = sim.bodies.last().unwrap().com_world();
    let (mut peak, mut last, mut angular, mut gap) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for t in 0..2100 {
        let b = sim.bodies.last().unwrap();
        if t < 270 && t % 90 < 45 {
            let at = b.to_world(Vec3::new(0.5, 4.5, 5.5));
            let target = centre + Vec3::new(-4.0, 12.0, if t / 90 == 1 { -30.0 } else { 30.0 });
            sim.submit(Command::Pull { body: b.id, at, target, force: b.mass.mass_kg * 18.0 });
        }
        sim.step();
        let off = sim.bodies.last().unwrap().com_world().distance(centre) * 0.1;
        gap = sim.joints.iter().fold(gap, |g, j| g.max(j.at[0].distance(j.at[1]) * 0.1));
        if t < 400 {
            peak = peak.max(off);
        }
        if t >= 1800 {
            last = last.max(off);
            angular = sim.bodies.iter().fold(angular, |w, b| w.max(b.angvel.length()));
        }
        if t % 300 == 299 {
            let energy = sim
                .bodies
                .iter()
                .map(|b| {
                    let w = b.rot.inverse() * b.angvel;
                    let y = (b.com_world().y - centre.y) * 0.1;
                    0.5 * (b.mass.mass_kg * b.linvel.length_squared() + w.dot(b.mass.inertia * w)) + 9.81 * b.mass.mass_kg * y
                })
                .sum::<f32>();
            let b = sim.bodies.iter().max_by(|a, b| a.angvel.length().total_cmp(&b.angvel.length())).unwrap();
            eprintln!("t={} load {off:.3} m, {energy:.0} J, {} spin {:.3} rad/s, local {:.2?}", t + 1, b.id, b.angvel.length(), b.rot.inverse() * b.angvel);
        }
    }
    eprintln!("swing {peak:.3} m, final 5 s: {last:.3} m, {angular:.3} rad/s, joint gap {gap:.5} m");
    assert_eq!(sim.joints.len(), n as usize + 1);
    assert!(peak > 0.8 && gap < 0.02);
    assert!(last < peak * 0.2 && angular < 0.3);

    // Let the same suspension run through its low-velocity regime.
    // A low speed at a turning point need not imply equilibrium.
    let mut residual = 0.0f32;
    let mut first_sleep = None;
    for tick in 2100..5400 {
        sim.step();

        let b = sim.bodies.last().unwrap();
        if b.sleeping && first_sleep.is_none() {
            first_sleep = Some(tick);
        }
        if tick >= 5100 {
            residual = residual.max(b.com_world().distance(centre) * 0.1);
        }
    }
    eprintln!("late deflection {residual:.5} m, first sleep {first_sleep:?}, delta {:?}", (sim.bodies.last().unwrap().com_world() - centre) * 0.1);
    assert!(residual < 0.02);
    for _ in 0..5400 {
        if sim.bodies.iter().all(|b| b.sleeping) {
            break;
        }
        sim.step();
    }
    let b = sim.bodies.last().unwrap();
    eprintln!("rest after {} ticks: v {:.7}, spin {:.7}", sim.tick, b.linvel.length(), b.angvel.length());
    assert!(sim.bodies.iter().all(|b| b.sleeping));
}

#[test]
fn detaching_during_a_rule_change_drops_the_support_drag() {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(2)));
    sim.support_rev = 13;
    block(&mut sim, IVec3::new(30, 30, 30), IVec3::splat(4), STONE);
    let a = Vec3::new(32., 35., 32.);
    sim.submit(Command::Join { kind: JointKind::Ball as u8, a, b: a - 2. * Vec3::Y, length: 0., axis: Vec3::Y, strength: 0. });
    for _ in 0..60 {
        sim.step();
    }
    assert_eq!(sim.joints.len(), 1);
    let v = sim.bodies[0].linvel;
    sim.submit(Command::Unjoin { joint: sim.joints[0].id });
    sim.submit(Command::Rules { rev: 14 });
    for _ in 0..12 {
        sim.step();
    }
    assert!(sim.joints.is_empty());
    let dv = sim.bodies[0].linvel - v;
    assert!((dv.y + 9.81 * 0.2).abs() < 0.001, "free fall after release: {dv}");
}

fn tether() -> (Sim, Vec3) {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(2)));
    block(&mut sim, IVec3::new(30, 12, 30), IVec3::splat(4), STONE);
    let b = sim.bodies[0].com_world();
    let a = b + Vec3::new(-1.2, 30., 0.);
    sim.submit(Command::Join { kind: JointKind::Rope as u8, a, b, length: 0., axis: Vec3::Y, strength: 0. });
    (sim, a)
}

#[test]
fn a_suspended_load_wakes_on_upgrade_and_can_be_released() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
    };
    let (mut sim, hook) = tether();
    sim.support_rev = 13;
    for _ in 0..720 {
        sim.step();
    }
    let from = sim.bodies[0].com_world();
    assert!(sim.bodies[0].sleeping && (from.x - hook.x).abs() > 0.5);
    let p = GenParams { chunks: IVec3::splat(2), scene: Scene::Stored, ..Default::default() };
    let (mut restored, _) = read_checkpoint(&write_checkpoint(&sim, &p)).unwrap();
    assert_eq!(restored.support_rev, 13);
    assert_eq!(sim.digest(), restored.digest());
    for s in [&mut sim, &mut restored] {
        s.submit(Command::Rules { rev: 14 });
        for _ in 0..60 {
            s.step();
        }
        let b = &s.bodies[0];
        assert!(!b.sleeping && b.com_world().distance(from) > 0.5);
        let v = b.linvel;
        s.submit(Command::Unjoin { joint: s.joints[0].id });
        for _ in 0..12 {
            s.step();
        }
        let after = s.bodies[0].linvel;
        assert!(s.joints.is_empty());
        assert!((v.x - after.x).abs() < 0.0001 && (v.y - 9.81 * 0.2 - after.y).abs() < 0.001);
    }
}

#[test]
fn a_rope_still_carries_a_slow_pendulum_through_vertical() {
    let (mut sim, a) = tether();
    let mut closest = f32::MAX;
    let mut farthest = f32::MIN;
    for tick in 0..720 {
        sim.step();
        if tick >= 420 {
            let x = (sim.bodies[0].com_world().x - a.x) * 0.1;
            closest = closest.min(x);
            farthest = farthest.max(x);
        }
    }
    eprintln!("late excursion {closest:.4}..{farthest:.4} m, sleeping {}", sim.bodies[0].sleeping);
    assert!(closest < -0.02 && farthest > 0.02);
    let mut residual = 0.0f32;
    for tick in 720..5400 {
        sim.step();
        if tick >= 5100 {
            residual = residual.max((sim.bodies[0].com_world().x - a.x).abs() * 0.1);
        }
    }
    eprintln!("rope, final 5 s: {residual:.6} m");
    assert!(residual < 0.003);
}
