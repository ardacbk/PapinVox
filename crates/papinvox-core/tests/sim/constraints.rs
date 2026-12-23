//! Point controls and passive joints under changing loads.
use super::dm;
use papinvox_core::{
    body::VoxelBody,
    glam::{IVec3, Vec3},
    joint::{Drive, JointKind},
    material::ids::{PLANKS, STONE},
    sim::{Command, Sim},
    world::{MaterialId, World},
    RES, VOXEL_M,
};

/// A position in decimetres.
pub fn dmf(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z) * S
}

pub const S: f32 = RES as f32;

/// Solid boxes `[lo, hi)`.
pub fn boxes(parts: &[(IVec3, IVec3)], material: MaterialId) -> Vec<(IVec3, MaterialId)> {
    let mut cells: Vec<_> = parts.iter().flat_map(|&(lo, hi)| cells(lo, hi - lo)).map(|c| (c, material)).collect();
    cells.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
    cells.dedup();
    cells
}

fn cells(p: IVec3, d: IVec3) -> impl Iterator<Item = IVec3> {
    (0..d.element_product()).map(move |i| p + IVec3::new(i % d.x, i / d.x % d.y, i / d.x / d.y))
}

pub fn block(sim: &mut Sim, p: IVec3, d: IVec3, material: MaterialId) -> u64 {
    let cells: Vec<_> = cells(p, d).map(|c| (c, material)).collect();
    sim.spawn_body(VoxelBody::from_world_cells(0, &cells))
}

pub fn machine(kind: JointKind, drive: Drive) -> Sim {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(16)));
    block(&mut sim, dm(24, 30, 24), dm(4, 4, 4), PLANKS);
    let (a, b, axis) = match kind {
        JointKind::Spring => (dmf(26., 45., 26.), dmf(26., 33., 26.), Vec3::Y),
        JointKind::Slider => (dmf(26., 32., 23.), dmf(26., 32., 25.), Vec3::Y),
        _ => (dmf(26., 32., 23.), dmf(26., 32., 25.), Vec3::Z),
    };
    sim.submit(Command::Join { kind: kind as u8, a, b, length: if kind == JointKind::Slider { 6. * S } else { 0. }, axis, strength: 10_000. });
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
        let travel = (from.y - to.y) * VOXEL_M;
        eprintln!("{kind:?} deflection {travel:.4} m under {weight:.1} N, load {} N", sim.joints[0].load);
        assert!((travel - weight / 1200.).abs() < 0.01 && (to - from).with_y(0.0).length() < 0.02 * S);
        assert!((sim.joints[0].load - weight).abs() < weight * 0.05);
        if kind == JointKind::Slider {
            sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
            for _ in 0..120 {
                sim.step();
            }
            let travel = from.y - sim.bodies[0].com_world().y;
            assert!((travel - 6. * S).abs() < 0.05 * S, "lower stop {travel}");
            sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 2., limit: 800. } });
            for _ in 0..120 {
                sim.step();
            }
            let travel = sim.bodies[0].com_world().y - from.y;
            assert!((travel - 6. * S).abs() < 0.05 * S, "upper stop {travel}");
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
        let rest = sim.bodies[0].com_world().y * VOXEL_M - 9.81 / 64.;
        let mut first_sleep = None;
        for t in 0..600 {
            sim.step();
            let b = &sim.bodies[0];
            if b.sleeping && first_sleep.is_none() {
                first_sleep = Some(t);
            }
        }
        let err = (sim.bodies[0].com_world().y * VOXEL_M - rest).abs();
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

fn shaft(backing: bool, stop: bool, gap: i32) -> (f32, f32) {
    let mut world = World::with_chunks(IVec3::splat(16));
    if backing {
        world.fill_box(dm(20, 25, 17), dm(32, 39, 24 - gap), STONE);
    }
    if stop {
        world.fill_box(dm(30, 34, 24), dm(33, 37, 29), STONE);
    }
    let mut sim = Sim::new(world);
    // an axle 20 cm thick, and an arm across it
    let cells = boxes(&[(dm(25, 31, 24), dm(27, 33, 31)), (dm(18, 31, 26), dm(34, 33, 29))], STONE);
    let id = sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
    let axis = Vec3::Z;
    let at = dmf(26., 32., 24.);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: at - axis * S, b: at + axis * S, axis, length: 0., strength: 0. });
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

/// The load of a generator holds a shaft back by how fast it goes: alone it
/// slows by the same share each second, against a steady torque it settles
/// where the two are even.
#[test]
fn a_damped_hinge_loads_the_shaft_by_its_speed() {
    let mut sim = machine(JointKind::Hinge, Drive::Motor { speed: 6., limit: 4000. });
    for _ in 0..120 {
        sim.step();
    }
    let (from, inertia) = (sim.bodies[0].angvel.z, sim.bodies[0].mass.inertia.z_axis.z);
    assert!(from > 5.9, "{from}");
    let damping = inertia * 1.5;
    sim.submit(Command::Drive { joint: 1, drive: Drive::Elastic { stiffness: 0., damping } });
    for second in 1..=2 {
        for _ in 0..60 {
            sim.step();
        }
        let (now, due) = (sim.bodies[0].angvel.z, from * (-1.5 * second as f32).exp());
        eprintln!("after {second} s {now:.2} rad/s, by the damping {due:.2}");
        assert!((now - due).abs() < 0.06 * from);
    }
    // nothing to hold it by
    sim.submit(Command::Drive { joint: 1, drive: Drive::Elastic { stiffness: 0., damping: 0. } });
    sim.step();
    assert_eq!(sim.joints[0].drive, Drive::Elastic { stiffness: 0., damping });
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
    let mut world = World::with_chunks(IVec3::splat(16));
    world.fill_box(dm(12, 10, 12), dm(40, 12, 40), STONE);
    let mut sim = Sim::new(world);
    block(&mut sim, dm(24, 30, 24), dm(4, 4, 4), PLANKS);
    // The ground needs the contact direction previously carried by
    // the vertical pivot.
    let pivot = dmf(26., 34., 26.);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: pivot + Vec3::Y * S, b: pivot - Vec3::Y * S, axis: Vec3::Y, length: 0., strength: 0. });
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
    assert!((b.com_world().y - 14. * S).abs() < 0.1 * S);
}

#[test]
fn a_spindle_turns_between_two_static_faces() {
    for small in [true, false] {
        let mut world = World::with_chunks(IVec3::splat(16));
        for (a, b) in [(16, 24), (34, 42)] {
            world.fill_box(dm(24, a, 24), dm(40, b, 40), STONE);
        }
        let mut sim = Sim::new(world);
        // Exercise both a small compound collider and a toothed voxel
        // collider. Their end caps touch both faces from the first step.
        let mut cells = vec![];
        for y in 24 * RES..34 * RES {
            for x in -8 * RES..8 * RES {
                for z in -8 * RES..8 * RES {
                    // (from the axis, in half cells)
                    let (u, v) = ((2 * x + 1).abs(), (2 * z + 1).abs());
                    let shaft = u.max(v) < 2 * RES;
                    let wheel = if small {
                        u < 8 * RES && v < 2 * RES && y.div_euclid(RES) == 28
                    } else {
                        let r2 = u * u + v * v;
                        let within = |dm: i32| r2 <= (2 * dm * RES).pow(2);
                        (27 * RES..31 * RES).contains(&y) && (within(6) || u.min(v) < 4 * RES || (u - v).abs() < 3 * RES && within(8))
                    };
                    if shaft || wheel {
                        cells.push((IVec3::new(32 * RES + x, y, 32 * RES + z), STONE));
                    }
                }
            }
        }
        let id = sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
        let pivot = dmf(32., 34., 32.);
        let inertia = sim.bodies[0].mass.inertia.y_axis.y;
        // The target is b relative to a. Reverse the ends to check
        // both orientations of a world pivot.
        let sign = if small { -1. } else { 1. };
        sim.submit(Command::Join {
            kind: JointKind::Hinge as u8,
            a: pivot + Vec3::Y * sign * S,
            b: pivot - Vec3::Y * sign * S,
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
        replay::{parse_replay, write_replay},
        save::{read_checkpoint, write_checkpoint},
    };
    for (kind, drive) in [(JointKind::Spring, Drive::Elastic { stiffness: 1500., damping: 160. }), (JointKind::Hinge, Drive::Motor { speed: -3., limit: 5. })] {
        let mut a = machine(kind, drive);
        let p = GenParams { chunks: IVec3::splat(16), scene: Scene::Stored, ..Default::default() };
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
        assert!(a.bodies[0].com_world().distance(b.bodies[0].com_world()) < 0.01 * S);
        assert!(a.bodies[0].angvel.distance(b.bodies[0].angvel) < 0.01);
    }
}

#[test]
fn a_grip_at_a_corner_converges_without_driving_the_piece_into_a_spin() {
    for dims in [dm(3, 3, 3), dm(17, 2, 2), dm(1, 7, 5)] {
        let mut sim = Sim::new(World::new());
        let id = block(&mut sim, dm(30, 50, 30), dims, PLANKS);
        let grip = Vec3::splat(0.05 * S);
        let target = sim.bodies[0].to_world(grip) + dmf(8.0, 7.0, 5.0);
        let (mut error, mut spin, mut speed) = (0.0f32, 0.0f32, 0.0f32);
        for tick in 0..480 {
            let at = sim.bodies[0].to_world(grip);
            sim.submit(Command::Pull { body: id, at, target, force: 5000.0 });
            sim.step();
            let b = &sim.bodies[0];
            if tick >= 420 {
                error = error.max(b.to_world(grip).distance(target) * VOXEL_M);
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
    let top = dm(60, 115, 60);
    let link = dm(1, 5, 1);
    let anchor = top.as_vec3() + dmf(0.5, 0.0, 0.5);
    for i in 0..=n {
        let p = top - dm(0, i * 6, 0);
        if i == n {
            block(&mut sim, p - dm(4, 9, 4), dm(9, 9, 9), STONE);
        } else {
            block(&mut sim, p - dm(0, 5, 0), link, STONE);
        }
        let point = anchor - Vec3::Y * (6 * i * RES) as f32;
        sim.submit(Command::Join {
            kind: JointKind::Ball as u8,
            a: point + Vec3::Y * 1.5 * S,
            b: point - Vec3::Y * 0.5 * S,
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
            let at = b.to_world(dmf(0.5, 4.5, 5.5));
            let target = centre + dmf(-4.0, 12.0, if t / 90 == 1 { -30.0 } else { 30.0 });
            sim.submit(Command::Pull { body: b.id, at, target, force: b.mass.mass_kg * 18.0 });
        }
        sim.step();
        let off = sim.bodies.last().unwrap().com_world().distance(centre) * VOXEL_M;
        gap = sim.joints.iter().fold(gap, |g, j| g.max(j.at[0].distance(j.at[1]) * VOXEL_M));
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
                    let y = (b.com_world().y - centre.y) * VOXEL_M;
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
            residual = residual.max(b.com_world().distance(centre) * VOXEL_M);
        }
    }
    eprintln!("late deflection {residual:.5} m, first sleep {first_sleep:?}, delta {:?}", (sim.bodies.last().unwrap().com_world() - centre) * VOXEL_M);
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

fn tether() -> (Sim, Vec3) {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(16)));
    block(&mut sim, dm(30, 12, 30), dm(4, 4, 4), STONE);
    let b = sim.bodies[0].com_world();
    let a = b + dmf(-1.2, 30., 0.);
    sim.submit(Command::Join { kind: JointKind::Rope as u8, a, b, length: 0., axis: Vec3::Y, strength: 0. });
    (sim, a)
}

#[test]
fn a_load_let_go_falls_freely_before_and_after_a_reload() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
    };
    let (mut sim, _) = tether();
    for _ in 0..60 {
        sim.step();
    }
    let p = GenParams { chunks: IVec3::splat(16), scene: Scene::Stored, ..Default::default() };
    let (mut restored, _) = read_checkpoint(&write_checkpoint(&sim, &p)).unwrap();
    assert_eq!(sim.digest(), restored.digest());
    for s in [&mut sim, &mut restored] {
        let v = s.bodies[0].linvel;
        s.submit(Command::Unjoin { joint: s.joints[0].id });
        for _ in 0..12 {
            s.step();
        }
        let after = s.bodies[0].linvel;
        assert!(s.joints.is_empty());
        assert!((v.x - after.x).abs() < 0.0001 && (v.y - 9.81 * 0.2 - after.y).abs() < 0.001, "{v} to {after}");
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
            let x = (sim.bodies[0].com_world().x - a.x) * VOXEL_M;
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
            residual = residual.max((sim.bodies[0].com_world().x - a.x).abs() * VOXEL_M);
        }
    }
    eprintln!("rope, final 5 s: {residual:.6} m");
    assert!(residual < 0.003);
}

/// A brake carries a load within its limit: a heavy arm held out level
/// does not sink.
#[test]
fn a_brake_holds_a_loaded_arm() {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(16)));
    let arm = block(&mut sim, dm(24, 30, 24), dm(16, 2, 2), STONE);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: dmf(25., 31., 23.), b: dmf(25., 31., 25.), length: 0., axis: Vec3::Z, strength: 0. });
    let torque = sim.bodies[0].mass.mass_kg * 9.81 * 0.7;
    sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 0., limit: torque * 2. } });
    for _ in 0..600 {
        sim.step();
    }
    let b = sim.bodies.iter().find(|b| b.id == arm).unwrap();
    let sunk = (b.rot * Vec3::X).y.atan2((b.rot * Vec3::X).x);
    assert!(sunk.abs() < 0.01, "the arm turned {sunk} rad");
}

/// The same blast sends a brick off and only shoves a block of a tonne.
#[test]
fn a_blast_shoves_what_is_heavy_and_throws_what_is_light() {
    let speed = |size: i32| {
        let mut sim = Sim::new(World::with_chunks(IVec3::splat(16)));
        block(&mut sim, dm(24, 30, 24), IVec3::splat(size) * RES, STONE);
        let at = dmf(19., 30.5, 24.5).as_ivec3();
        sim.submit(Command::Explode { op_id: 1, center: at, radius: 6. * S });
        sim.step();
        let b = &sim.bodies[0];
        (b.linvel.with_y(0.).length(), b.mass.mass_kg)
    };
    let ((light, small), (heavy, big)) = (speed(1), speed(7));
    eprintln!("{small:.1} kg at {light:.2} m/s, {big:.0} kg at {heavy:.2} m/s");
    assert!(light > 3. && heavy > 0.01 && heavy < 1., "{light} and {heavy} m/s");
}
