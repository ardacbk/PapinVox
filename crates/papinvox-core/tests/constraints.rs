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
}
