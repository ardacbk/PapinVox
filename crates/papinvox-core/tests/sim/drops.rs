//! Falling water is parcels with a velocity of their own: what they do
//! to a wheel, and what a wheel does to them.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    joint::{Drive, JointKind},
    material::ids,
    sim::{Command, Sim},
    world::World,
    VOXEL_M,
};

/// A stone floor, and a wheel of four blades on an axle along z, 1.2 m
/// across, with its hub 1.2 m over the floor.
fn wheel() -> Sim {
    let mut w = World::with_chunks(IVec3::new(6, 8, 6));
    w.fill_box(IVec3::ZERO, IVec3::new(192, 16, 192), ids::STONE);
    let mut s = Sim::new(w);
    let mut cells = vec![];
    for z in 72..120 {
        for r in -48..48 {
            for t in -2..2 {
                cells.push((IVec3::new(96 + r, 112 + t, z), ids::PLANKS));
                if !(-2..2).contains(&r) {
                    cells.push((IVec3::new(96 + t, 112 + r, z), ids::PLANKS));
                }
            }
        }
    }
    s.world.write_cells(&[(IVec3::new(96, 112, 71), ids::STONE)]);
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    s.submit(Command::Join {
        kind: JointKind::Hinge as u8,
        a: Vec3::new(96., 112., 71.5),
        b: Vec3::new(96., 112., 72.5),
        length: 0.,
        axis: Vec3::Z,
        strength: 0.,
    });
    s
}

/// Pour 4 L a step from 2.6 m up, over the blade that points to +x.
fn pour(s: &mut Sim) {
    if s.tick.is_multiple_of(2) {
        s.submit(Command::Pump { at: IVec3::new(128, 208, 96), drain: false, litres: 4 });
    }
    s.step();
    assert!(s.water.balanced());
}

/// Water in the air: litres, and litres on the way up.
fn airborne(s: &Sim) -> (f32, f32) {
    let (mut all, mut rising) = (0., 0.);
    for f in &s.water.flights {
        let litres = f32::from(f.units) / 64.;
        let t = s.tick.saturating_sub(f.launch) as f32 / 30.;
        all += litres;
        if f.vel.y * VOXEL_M - 9.81 * t > 0.5 {
            rising += litres;
        }
    }
    (all, rising)
}

#[test]
fn falling_water_turns_a_wheel_and_a_wheel_turned_against_it_throws_it_back() {
    // left alone, the water turns the wheel the way it falls
    let mut s = wheel();
    let mut most = (0f32, 0f32);
    for _ in 0..150 {
        pour(&mut s);
        let a = airborne(&s);
        most = (most.0.max(a.0), most.1.max(a.1));
    }
    let with = s.bodies[0].angvel.z;
    eprintln!("left alone: {with:.2} rad/s after 5 s, {:.1} L in the air at most, {:.2} L of it rising", most.0, most.1);
    assert!(with < -0.5, "the blade under the water goes down");
    assert!(most.0 > 2.0, "the fall is water in the air, not cells of the grid");
    // turned against the water, the blades come up into it: they throw
    // it up, and it takes their spin away
    let mut s = wheel();
    let mut dry = wheel();
    let mut thrown = 0f32;
    for t in 0..120 {
        // a motor brings both wheels to 6 rad/s against the fall, then lets go
        if t == 0 || t == 60 {
            let drive = if t == 0 { Drive::Motor { speed: 6., limit: 4000. } } else { Drive::Free };
            s.submit(Command::Drive { joint: 1, drive });
            dry.submit(Command::Drive { joint: 1, drive });
        }
        pour(&mut s);
        dry.step();
        if t == 59 {
            // (each splash knocks a little off, and the motor brings it back)
            let (wet, free) = (s.bodies[0].angvel.z, dry.bodies[0].angvel.z);
            assert!(wet > 4.0 && free > 5.9, "the motor turns both: {wet} {free}");
        }
        if t < 60 {
            thrown = thrown.max(airborne(&s).1);
        }
    }
    let (wet, free) = (s.bodies[0].angvel.z, dry.bodies[0].angvel.z);
    eprintln!("turned against it: {wet:.2} rad/s in the water, {free:.2} rad/s out of it, {thrown:.2} L thrown up at once");
    assert!(thrown > 0.5, "the blades throw the water up");
    assert!(wet < free - 1.0, "and the water slows them");
}

#[test]
fn water_runs_off_an_edge_with_the_speed_it_ran_at() {
    let mut w = World::with_chunks(IVec3::new(8, 8, 6));
    w.fill_box(IVec3::ZERO, IVec3::new(256, 16, 192), ids::STONE);
    // a channel 40 cm wide on a table 1.6 m up, open at its +x end
    w.fill_box(IVec3::new(16, 16, 64), IVec3::new(128, 144, 128), ids::STONE);
    w.fill_box(IVec3::new(16, 144, 64), IVec3::new(128, 176, 80), ids::STONE);
    w.fill_box(IVec3::new(16, 144, 112), IVec3::new(128, 176, 128), ids::STONE);
    w.fill_box(IVec3::new(16, 144, 80), IVec3::new(32, 176, 112), ids::STONE);
    let mut s = Sim::new(w);
    let mut reach = 0f32;
    for t in 0..240 {
        if t % 2 == 0 {
            s.submit(Command::Pump { at: IVec3::new(40, 148, 96), drain: false, litres: 8 });
        }
        s.step();
        assert!(s.water.balanced());
        if t > 150 {
            for f in &s.water.flights {
                let age = s.tick.saturating_sub(f.launch) as f32 / 30.;
                let p = f.from + f.vel * age - Vec3::Y * (0.5 * 9.81 / VOXEL_M * age * age);
                if p.y < 40. {
                    reach = reach.max(p.x - 128.);
                }
            }
        }
    }
    eprintln!("the water lands up to {:.2} m out from the edge", reach * VOXEL_M);
    assert!(reach * VOXEL_M > 0.25, "it leaves the edge in an arc, not straight down");
}

#[test]
fn water_falling_on_a_floor_stays_on_the_side_it_fell_on() {
    let mut w = World::with_chunks(IVec3::new(6, 8, 6));
    // a slab 40 cm thick over a hollow with a rim round it, and on it a
    // kerb that leaves a slot one cube wide in the cells it stands in
    w.fill_box(IVec3::new(0, 80, 0), IVec3::new(192, 112, 192), ids::STONE);
    w.fill_box(IVec3::new(0, 112, 0), IVec3::new(192, 256, 192), ids::STONE);
    w.fill_box(IVec3::new(16, 112, 16), IVec3::new(176, 256, 176), ids::AIR);
    w.fill_box(IVec3::ZERO, IVec3::new(192, 16, 192), ids::STONE);
    w.fill_box(IVec3::new(82, 112, 16), IVec3::new(110, 144, 176), ids::STONE);
    let mut s = Sim::new(w);
    for t in 0..600 {
        if t % 2 == 0 && t < 400 {
            // into the slots, on the kerb and to either side of it
            let x = [80, 110, 88, 72, 120][t as usize / 2 % 5];
            s.submit(Command::Pump { at: IVec3::new(x, 240, 88 + (t / 10 % 3) * 8), drain: false, litres: 4 });
        }
        s.step();
        assert!(s.water.balanced());
    }
    let mut under = 0;
    for x in 0..12 {
        for z in 0..12 {
            for y in 0..5 {
                under += i64::from(s.water.vol(IVec3::new(x, y, z)));
            }
        }
    }
    assert_eq!(under, 0, "water under the slab");
    assert_eq!(s.water.sinks, 0, "and none left the world through it");
}
