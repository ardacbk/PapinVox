//! Shaft speed, free precession and contacts during a fast turn.
use super::*;

/// Once the drive releases, neither the support nor gravity can do work
/// around this axis. Check peak drift, not only the last frame.
fn speed_drift(mut sim: Sim, axis: Vec3, seconds: usize) -> (f32, f32) {
    for _ in 0..180 {
        sim.step();
    }
    sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
    let speed = |s: &Sim| s.bodies[0].angvel.dot(axis);
    let first = speed(&sim);
    let mut worst = 0f32;
    let mut samples = vec![first];
    for step in 0..seconds * 60 {
        sim.step();
        let w = speed(&sim);
        worst = worst.max((w - first).abs());
        if step % 600 == 599 {
            samples.push(w);
        }
    }
    assert!(sim.bodies[0].angvel.is_finite() && !sim.bodies[0].sleeping);
    eprintln!("coasting on {axis:?}: {samples:?}, peak speed error {worst} rad/s");
    (first, worst)
}

#[test]
fn a_balanced_shaft_cannot_accelerate_while_coasting() {
    let mut good = true;
    for speed in [0.08, 3.2, -3.2, 7.0] {
        let sim = machine(JointKind::Hinge, Drive::Motor { speed, limit: 30. });
        let (first, worst) = speed_drift(sim, Vec3::Z, 90);
        assert!((first - speed).abs() < 0.001);
        good &= worst < speed.abs() * 0.001;
    }
    assert!(good, "an ideal bearing must conserve speed in both directions");
}

#[test]
fn free_spin_without_external_torque() {
    let mut good = true;
    for (d, w) in [
        (IVec3::splat(4), Vec3::Z * 3.2),
        (IVec3::splat(4), Vec3::new(-1., 2., 4.)),
        (IVec3::new(12, 4, 2), Vec3::Z * 3.2),
        (IVec3::new(12, 4, 2), Vec3::new(0.4, 0.5, 3.2)),
        (IVec3::new(12, 4, 2), Vec3::new(3., -2., 11.)),
        (IVec3::new(3, 5, 7), Vec3::new(-8., 12., -1.)),
        (IVec3::new(3, 5, 7), Vec3::new(30., -10., 20.)),
        (IVec3::new(3, 5, 7), Vec3::new(75., 3., 11.)),
        (IVec3::new(3, 5, 7), Vec3::new(115., 65., -32.)),
        (IVec3::new(3, 5, 7), Vec3::new(3., 0.8, -200.)),
    ] {
        let mut s = Sim::new(World::with_chunks(IVec3::splat(2)));
        block(&mut s, IVec3::new(24, 30, 24), d, PLANKS);
        s.rigid.set_gravity(Vec3::ZERO);
        s.bodies[0].angvel = w;
        let momentum = |s: &Sim| {
            let b = &s.bodies[0];
            let omega = b.rot.inverse() * b.angvel;
            let l = b.rot * (b.mass.inertia * omega);
            (l, 0.5 * l.dot(b.angvel))
        };
        let (first, energy) = momentum(&s);
        let (mut spin, mut worst, mut power) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..90 * 60 {
            s.step();
            let (l, e) = momentum(&s);
            spin = spin.max((s.bodies[0].angvel - w).length());
            worst = worst.max(l.distance(first) / first.length());
            power = power.max((e / energy - 1.).abs());
        }
        eprintln!("free spin {d:?} at {w:?}: change {spin}, momentum drift {worst}, energy drift {power}");
        if w.x != 0. && d.x != d.z {
            good &= spin > 0.1;
        }
        good &= power < 0.001 && worst < 0.001;
    }
    assert!(good);
}

/// The shaft runs diagonally through an asymmetric rotor. Its pivot
/// can react to gyroscopic torque only until the bearing is removed.
#[test]
fn releasing_a_tilted_bearing_restores_precession() {
    let mut sim = Sim::new(World::with_chunks(IVec3::splat(2)));
    let id = block(&mut sim, IVec3::new(24, 30, 24), IVec3::new(12, 4, 2), PLANKS);
    let centre = sim.bodies[0].com_world();
    let axis = Vec3::new(2., -1., 3.).normalize();
    let p = centre + axis * (1. / axis.z);
    sim.submit(Command::Join { kind: JointKind::Hinge as u8, a: p + axis, b: p - axis, axis, length: 0., strength: 0. });
    sim.submit(Command::Drive { joint: 1, drive: Drive::Motor { speed: 3.2, limit: 200. } });
    for _ in 0..180 {
        sim.step();
    }
    sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
    let before = sim.bodies[0].angvel;
    let mut worst = 0.0_f32;
    for _ in 0..5400 {
        sim.step();
        worst = worst.max(sim.bodies[0].angvel.distance(before));
    }
    eprintln!("tilted bearing {before}, speed drift {worst}");
    assert!(before.distance(axis * 3.2) < 0.001);
    assert!(worst < 0.003);
    sim.rigid.set_gravity(Vec3::ZERO);
    sim.submit(Command::Unjoin { joint: 1 });
    let mut change = 0.0_f32;
    let mut drift = 0.0_f32;
    let momentum = |b: &VoxelBody| b.rot * (b.mass.inertia * (b.rot.inverse() * b.angvel));
    let l = momentum(&sim.bodies[0]);
    for _ in 0..300 {
        sim.step();
        let b = &sim.bodies[0];
        assert_eq!(b.id, id);
        change = change.max(b.angvel.distance(before));
        drift = drift.max(momentum(b).distance(l) / l.length());
    }
    eprintln!("after cutting the bearing: {change} rad/s, momentum drift {drift}");
    assert!(sim.joints.is_empty() && change > 0.1 && drift < 0.001);
}

fn kinetic(b: &VoxelBody) -> f32 {
    let spin = b.rot.inverse() * b.angvel;
    0.5 * (b.mass.mass_kg * b.linvel.length_squared() + spin.dot(b.mass.inertia * spin))
}

/// A full tick would carry the arm right through a post. Test
/// impacts during the turn, including contacts gone by the end.
#[test]
fn a_fast_turn_has_one_impact_on_the_stop() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(31, 37, 28), IVec3::new(33, 42, 36), STONE);
    let mut s = Sim::new(world);
    let id = block(&mut s, IVec3::new(24, 31, 31), IVec3::new(16, 2, 2), PLANKS);
    let c = s.bodies[0].com_world();
    s.submit(Command::Join { kind: JointKind::Hinge as u8, a: c + Vec3::Z * 2., b: c, axis: Vec3::Z, length: 0., strength: 0. });
    s.bodies[0].angvel = Vec3::Z * 150.;
    let initial = kinetic(&s.bodies[0]);
    s.step();
    let hits = s.rigid.impacts();
    eprintln!("fast turn: {hits:?}, bodies {}, blows {}, tick {}", s.bodies.len(), s.blows.len(), s.tick);
    assert_eq!(s.tick, 1);
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].body, hits[0].other), (id, None));
    assert!(hits[0].speed > 0. && hits[0].point.y > c.y);
    let final_energy = s.bodies.iter().map(kinetic).sum::<f32>();
    eprintln!("spin energy {initial} J before, {final_energy} J after. {} moving cells removed", s.counters.body_cells_dug);
    assert!(final_energy.is_finite() && final_energy < initial);
    assert_eq!(s.blows.len(), 1);
    assert!(s.blows[0].broken > 0 && s.counters.body_cells_dug > 0);
}

#[test]
fn a_moving_stop_and_arm_take_the_same_blow_in_either_order() {
    // Sample both sides of the step boundary and reverse which piece
    // owns the pair. Even the slowest turn clears the post in two ticks.
    for speed in (60..=300).step_by(5) {
        for first in [true, false] {
            let mut s = Sim::new(World::with_chunks(IVec3::splat(2)));
            s.rigid.set_gravity(Vec3::ZERO);
            let arm = |s: &mut Sim| block(s, IVec3::new(24, 31, 31), IVec3::new(16, 2, 2), PLANKS);
            let stop = |s: &mut Sim| block(s, IVec3::new(31, 37, 28), IVec3::new(2, 5, 8), STONE);
            let (a, b) = if first {
                (arm(&mut s), stop(&mut s))
            } else {
                let id = stop(&mut s);
                (arm(&mut s), id)
            };
            for body in &mut s.bodies {
                if body.id == a {
                    body.angvel = Vec3::Z * speed as f32;
                }
                if body.id == b {
                    body.linvel = Vec3::new(1.5, 0., 0.);
                }
            }
            let before = s.bodies.iter().map(kinetic).sum::<f32>();
            for _ in 0..2 {
                s.step();
                if !s.rigid.impacts().is_empty() {
                    break;
                }
            }
            let hits = s.rigid.impacts();
            let after = s.bodies.iter().map(kinetic).sum::<f32>();
            assert_eq!(hits.len(), 1, "speed {speed}, arm first {first}");
            assert!(hits[0].other.is_some());
            assert!(after < before, "energy after {speed} rad/s: {after} > {before}");
            assert_eq!(s.blows.len(), 1, "speed {speed}, arm first {first}");
            assert!(s.blows[0].broken > 0 && s.counters.body_cells_dug > 0);
        }
    }
}

/// Contact speed depends on the arm length as well as the spin rate.
#[test]
fn closing_speed_at_the_end_of_a_long_arm() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(46, 40, 28), IVec3::new(54, 44, 36), STONE);
    let mut s = Sim::new(world);
    s.rigid.set_gravity(Vec3::ZERO);
    block(&mut s, IVec3::new(8, 31, 31), IVec3::new(48, 2, 2), PLANKS);
    let c = s.bodies[0].com_world();
    s.submit(Command::Join { kind: JointKind::Hinge as u8, a: c + Vec3::Z * 2., b: c, axis: Vec3::Z, length: 0., strength: 0. });
    s.bodies[0].angvel = Vec3::Z * 3.;
    for _ in 0..20 {
        s.step();
        if !s.rigid.impacts().is_empty() {
            break;
        }
    }
    let hits = s.rigid.impacts();
    eprintln!("long arm {hits:?}, final spin {:?}", s.bodies[0].angvel);
    assert_eq!(hits.len(), 1);
    assert!(hits[0].speed > 4.);
    assert!(hits[0].point.x >= 46. && hits[0].point.y >= 40.);
}

#[test]
fn closing_speed_includes_both_moving_faces() {
    let mut s = Sim::new(World::with_chunks(IVec3::splat(2)));
    s.rigid.set_gravity(Vec3::ZERO);
    for x in [24, 32] {
        block(&mut s, IVec3::new(x, 30, 30), IVec3::splat(4), STONE);
    }
    s.bodies[0].linvel = Vec3::X * 1.8;
    s.bodies[1].linvel = Vec3::NEG_X * 1.8;
    for _ in 0..12 {
        s.step();
        if !s.rigid.impacts().is_empty() {
            break;
        }
    }
    let hits = s.rigid.impacts();
    eprintln!("head-on {hits:?}, final speed {:?}", s.bodies[0].linvel);
    assert_eq!(hits.len(), 1);
    assert!((hits[0].speed - 3.6).abs() < 0.01);
}

/// Drop a post with an overhanging cap. Its foot slides along the
/// support before the cap hits the floor. A checkpoint can fall on
/// either side of that first contact.
#[test]
fn a_tipping_load_breaks_the_same_ground_after_reload() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        material::ids::DIRT,
        save::{read_checkpoint, write_checkpoint},
    };
    let chunks = IVec3::splat(2);
    let params = GenParams { chunks, scene: Scene::Stored, ..Default::default() };
    let mut world = World::with_chunks(chunks);
    world.fill_box(IVec3::ZERO, IVec3::new(64, 13, 64), DIRT);
    world.fill_box(IVec3::new(30, 13, 32), IVec3::new(32, 20, 34), STONE);
    let mut load = Vec::new();
    for y in 0..15 {
        let width = if y < 12 { 2 } else { 10 };
        for z in 0..width {
            for x in 0..width {
                load.push((IVec3::new(31 + x - width / 2, 23 + y, 33 + z - width / 2), STONE));
            }
        }
    }
    let mut sim = Sim::new(world);
    sim.spawn_body(VoxelBody::from_world_cells(0, &load));
    sim.bodies[0].linvel = Vec3::new(0.22, 0., -0.31);
    let mut checkpoints = Vec::new();
    let mut broken = 0;
    for tick in 0..240 {
        if [6, 17, 21, 29, 44, 61, 72, 88, 105].contains(&tick) {
            checkpoints.push((tick, write_checkpoint(&sim, &params)));
        }
        sim.step();
        broken += sim.blows.iter().map(|b| b.broken).sum::<u32>();
    }
    assert!(broken > 0);
    for (tick, bytes) in checkpoints {
        let (mut next, _) = read_checkpoint(&bytes).unwrap();
        for _ in tick..240 {
            next.step();
        }
        let gap = sim.bodies[0].com_world().distance(next.bodies[0].com_world()) * 0.1;
        eprintln!("reload at {tick}, displacement {gap} m, broken {broken}");
        assert_eq!(sim.world.content_hash(), next.world.content_hash(), "fracture after reloading tick {tick}");
        assert_eq!(sim.digest(), next.digest(), "motion after reloading tick {tick}");
    }
}

#[test]
fn sleeping_contacts_survive_a_reload_and_wake_on_support_loss() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
        world::{EditShape, AIR},
    };
    let chunks = IVec3::splat(2);
    let params = GenParams { chunks, scene: Scene::Stored, ..Default::default() };
    let mut w = World::with_chunks(chunks);
    w.fill_box(IVec3::ZERO, IVec3::new(64, 8, 64), STONE);
    let mut live = Sim::new(w);
    for h in [8, 12] {
        block(&mut live, IVec3::new(28, h, 28), IVec3::splat(4), STONE);
    }
    for _ in 0..300 {
        live.step();
    }
    assert!(live.bodies.iter().all(|b| b.sleeping));
    let checkpoint = write_checkpoint(&live, &params);
    for delay in [0, 60] {
        let (mut s, _) = read_checkpoint(&checkpoint).unwrap();
        for _ in 0..delay {
            s.step();
            for (b, orig) in s.bodies.iter().zip(&live.bodies) {
                assert!(b.sleeping, "re-registering a resting contact woke {}", b.id);
                assert_eq!(b.pos, orig.pos);
                assert_eq!(b.rot, orig.rot);
            }
        }
        let dig = EditShape::Box { min: IVec3::new(24, 1, 24), max: IVec3::new(36, 8, 36) };
        s.submit(Command::Edit { op_id: 8, shape: dig, material: AIR });
        s.step();
        assert!(!s.bodies[0].sleeping && s.bodies[0].linvel.y < 0., "support removed {delay} ticks after loading");
        for _ in 0..10 {
            s.step();
        }
        for (b, orig) in s.bodies.iter().zip(&live.bodies) {
            assert!(b.pos.y < orig.pos.y - 0.5, "{} did not drop", b.id);
        }
    }
}
/// Resting contacts must support the next body without a fresh kick
/// on every step, including stacks that span several terrain bricks.
#[test]
fn a_stack_settles_without_sliding_or_gaining_energy() {
    let settle = |layers: i32, flight: bool| {
        let mut ground = World::with_chunks(IVec3::splat(2));
        ground.fill_box(IVec3::ZERO, IVec3::new(64, 8, 64), STONE);
        let mut s = Sim::new(ground);
        // Let an unrelated body travel more than a voxel in every step.
        // There should be no energy transfer to the stack across space.
        if flight {
            block(&mut s, IVec3::new(6, 24, 6), IVec3::splat(3), STONE);
            s.bodies[0].linvel = Vec3::Y * 160.;
        }
        for layer in 0..layers {
            block(&mut s, IVec3::new(28, 8 + 4 * layer, 28), IVec3::new(8, 4, 8), STONE);
        }
        let start = s.bodies.last().unwrap().com_world();
        let mut max = 0.0_f32;
        let mut peak = 0.0_f32;
        for t in 0..900 {
            s.step();
            let top = s.bodies.last().unwrap();
            max = max.max(top.com_world().distance(start) * 0.1);
            if t > 600 {
                peak = peak.max(top.linvel.length());
            }
        }
        let asleep = s.bodies.iter().skip(usize::from(flight)).filter(|b| b.sleeping).count();
        eprintln!("stack {layers} flight {flight}, max {max} m, peak {peak} m/s, asleep {asleep}");
        assert_eq!(s.bodies.len(), layers as usize + usize::from(flight));
        assert!(max < 0.05 && peak < 0.03);
        assert_eq!(asleep, layers as usize);
        max
    };
    settle(3, false);
    for layers in [6, 10] {
        let alone = settle(layers, false);
        let with_flight = settle(layers, true);
        assert!((alone - with_flight).abs() < 0.001, "motion of a distant body changed the stack by over 1 mm");
    }
}

#[test]
fn a_broad_face_hits_both_sides_of_an_opening() {
    use papinvox_core::material::ids::BRICK;
    let mut w = World::with_chunks(IVec3::splat(2));
    for z in [25, 35] {
        w.fill_box(IVec3::new(30, 0, z), IVec3::new(32, 30, z + 2), BRICK);
        assert_eq!(w.material(IVec3::new(30, 12, z)), BRICK);
    }
    let mut s = Sim::new(w);
    s.rigid.set_gravity(Vec3::ZERO);
    block(&mut s, IVec3::new(20, 10, 24), IVec3::new(4, 4, 14), STONE);
    s.bodies[0].linvel = Vec3::X * 12.;
    for _ in 0..8 {
        s.step();
        if let Some(blow) = s.blows.iter().find(|hit| hit.material == BRICK) {
            eprintln!("opening: {blow:?}");
            assert!(blow.broken > 0 && (blow.at.z <= 27. || blow.at.z >= 35.));
            for z in [25, 35] {
                let lost = (10..14).filter(|&y| (z..z + 2).any(|k| s.world.material(IVec3::new(30, y, k)) != BRICK)).count();
                eprintln!("loaded at {z}: {lost} rows changed");
                assert!(lost > 0);
            }
            return;
        }
    }
    panic!("the supports were hit, even though their midpoint is in air");
}

#[test]
fn a_square_hit_does_not_turn_sideways() {
    use papinvox_core::material::ids::BRICK;
    for axis in 0..3 {
        for sign in [-1, 1] {
            let mut lo = IVec3::splat(12);
            let mut hi = IVec3::splat(56);
            lo[axis] = 32;
            hi[axis] = 33;
            let mut w = World::with_chunks(IVec3::splat(2));
            w.fill_box(lo, hi, BRICK);
            let mut sim = Sim::new(w);
            sim.rigid.set_gravity(Vec3::ZERO);
            let mut origin = IVec3::splat(30);
            origin[axis] = if sign > 0 { 12 } else { 48 };
            block(&mut sim, origin, IVec3::splat(5), STONE);
            let mut dir = Vec3::ZERO;
            dir[axis] = sign as f32;
            sim.bodies[0].linvel = 14. * dir;
            let mut lateral = 0.;
            let mut impact = 0;
            let mut spin = 0.;
            for _ in 0..24 {
                sim.step();
                if impact == 0 && !sim.blows.is_empty() {
                    let b = sim.bodies.iter().max_by_key(|b| b.solid).unwrap();
                    lateral = b.linvel.cross(dir).length();
                    spin = b.angvel.length();
                    impact = sim.tick;
                }
            }
            let b = sim.bodies.iter().filter(|b| b.solid_cells().any(|(_, m)| m == STONE)).max_by_key(|b| b.solid).unwrap();
            let distance = (b.com_world()[axis] - 32.5) * sign as f32;
            eprintln!("square {dir:?} lateral {lateral}, spin {spin}, displacement {distance} tick {impact}");
            assert!(impact > 0);
            // Even the farthest corner should shift by less than one
            // solver contact tolerance (5 mm) in the impact frame.
            let radius = 3f32.sqrt() * 0.25;
            let slip = (lateral + radius * spin) * papinvox_core::sim::DT as f32;
            assert!(slip < 0.005, "lateral motion of a square impact: {slip} m");
            assert!(distance > 3., "the rear of the projectile should clear the far side");
        }
    }
}

/// The tip starts outside the physics brick that contains the stop.
#[test]
fn a_turn_can_reach_a_stop_beyond_the_initial_mirror() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(31, 43, 28), IVec3::new(33, 48, 36), STONE);
    let mut s = Sim::new(world);
    block(&mut s, IVec3::new(16, 31, 31), IVec3::new(32, 2, 2), PLANKS);
    let c = s.bodies[0].com_world();
    s.submit(Command::Join { kind: JointKind::Hinge as u8, a: c + Vec3::Z * 2., b: c, axis: Vec3::Z, length: 0., strength: 0. });
    s.bodies[0].angvel = Vec3::Z * 120.;
    s.step();
    let hits = s.rigid.impacts();
    eprintln!("extended sweep: {hits:?}, blows {}", s.blows.len());
    assert_eq!(hits.len(), 1);
    assert!(hits[0].point.y >= 43. && s.blows.len() == 1);
}

#[test]
fn spring_load_and_gravity_cover_a_full_tick_during_a_fast_turn() {
    let mut s = machine(JointKind::Spring, Drive::Elastic { stiffness: 1200., damping: 300. });
    let weight = s.bodies[0].mass.mass_kg * 9.81;
    let start = s.bodies[0].com_world();
    block(&mut s, IVec3::new(44, 24, 44), IVec3::splat(4), STONE);
    let p = s.bodies[1].com_world();
    s.submit(Command::Join { kind: JointKind::Hinge as u8, a: p + Vec3::Z * 3., b: p + Vec3::Z, axis: Vec3::Z, length: 0., strength: 0. });
    s.bodies[1].angvel = Vec3::Z * 150.;
    for _ in 0..300 {
        s.step();
    }
    let force = s.joints[0].load;
    let travel = (start - s.bodies[0].com_world()).y * 0.1;
    let spin = s.bodies[1].angvel.z;
    eprintln!("loaded spring during {spin} rad/s: {force} N against {weight} N, {travel} m");
    assert!((spin - 150.).abs() < 0.01);
    assert!((force - weight).abs() < 0.05 * weight);
    assert!((travel - weight / 1200.).abs() < 0.01);
}

#[test]
fn a_checkpoint_can_upgrade_a_coasting_shaft() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        save::{read_checkpoint, write_checkpoint},
    };
    let mut sim = machine(JointKind::Hinge, Drive::Motor { speed: 3.2, limit: 30. });
    sim.support_rev = 14;
    for _ in 0..180 {
        sim.step();
    }
    sim.submit(Command::Drive { joint: 1, drive: Drive::Free });
    for _ in 0..120 {
        sim.step();
    }
    let p = GenParams { chunks: IVec3::splat(2), scene: Scene::Stored, ..Default::default() };
    let checkpoint = write_checkpoint(&sim, &p);
    let (mut restored, _) = read_checkpoint(&checkpoint).unwrap();
    assert_eq!(restored.support_rev, 14);
    assert_eq!(sim.digest(), restored.digest());
    for s in [&mut sim, &mut restored] {
        let start = s.bodies[0].angvel.z;
        s.submit(Command::Rules { rev: 15 });
        for _ in 0..3600 {
            s.step();
        }
        assert_eq!(s.support_rev, 15);
        let w = s.bodies[0].angvel.z;
        eprintln!("upgrade on a moving shaft {start} -> {w}");
        assert!((w - start).abs() < 0.001);
        let (loaded, _) = read_checkpoint(&write_checkpoint(s, &p)).unwrap();
        assert_eq!(loaded.support_rev, 15);
        assert_eq!(loaded.digest(), s.digest());
    }
}
