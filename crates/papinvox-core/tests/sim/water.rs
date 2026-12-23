//! Water: it finds its level, runs and falls as water does, pushes what is
//! in its way and is slowed by it, and none of it is ever lost.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    joint::{Drive, JointKind},
    material::ids,
    sim::{Command, Sim},
    water::{Water, LITRE},
    world::{EditShape, World},
    VOXEL_M,
};

/// Cells of a box given in decimetres.
fn fill(w: &mut World, lo: [i32; 3], hi: [i32; 3], m: u16) {
    w.fill_box(IVec3::from(lo) * 8, IVec3::from(hi) * 8, m);
}

/// A stone floor 20 cm thick, `chunks` in size.
fn floor(chunks: IVec3) -> World {
    let mut w = World::with_chunks(chunks);
    let size = chunks * 4;
    fill(&mut w, [0, 0, 0], [size.x, 2, size.z], ids::STONE);
    w
}

/// A trough with stone walls: inside from (1, 2, 1) to `size` - 1, open on top.
fn trough(chunks: IVec3) -> World {
    let mut w = World::with_chunks(chunks);
    let s = chunks * 4;
    fill(&mut w, [0, 0, 0], [s.x, s.y - 1, s.z], ids::STONE);
    fill(&mut w, [1, 2, 1], [s.x - 1, s.y - 1, s.z - 1], ids::AIR);
    w
}

fn step(s: &mut Sim) {
    s.step();
    assert!(s.water.balanced(), "tick {}", s.tick);
}

/// Surface over the middle of column (x, z) in decimetres, in cells.
fn level(s: &Sim, x: i32, z: i32) -> f32 {
    let top = s.world.chunk_coords().map(|c| c.y).max().unwrap() * 32 + 31;
    (0..=top)
        .rev()
        .find_map(|y| s.water.surface(&s.world, Vec3::new(x as f32 * 8.0 + 4.0, y as f32 + 0.5, z as f32 * 8.0 + 4.0)).filter(|&l| l >= y as f32 - 8.0))
        .unwrap_or(0.0)
}

fn board(s: &mut Sim, lo: IVec3, hi: IVec3, m: u16) {
    let mut cells = vec![];
    for z in lo.z..hi.z {
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                cells.push((IVec3::new(x, y, z), m));
            }
        }
    }
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
}

/// A wheel of four blades on an axle along z through `hub`, `r` cells in
/// radius and `width` wide.
fn wheel(s: &mut Sim, hub: IVec3, r: i32, width: i32) {
    let mut cells = vec![];
    for z in 0..width {
        for a in -r..r {
            for t in -2..2 {
                cells.push((hub + IVec3::new(a, t, z), ids::PLANKS));
                if !(-2..2).contains(&a) {
                    cells.push((hub + IVec3::new(t, a, z), ids::PLANKS));
                }
            }
        }
    }
    s.world.write_cells(&[(hub - IVec3::Z, ids::STONE)]);
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
    s.submit(Command::Join {
        kind: JointKind::Hinge as u8,
        a: hub.as_vec3() + Vec3::new(0., 0., -0.5),
        b: hub.as_vec3() + Vec3::new(0., 0., 0.5),
        length: 0.,
        axis: Vec3::Z,
        strength: 0.,
    });
}

#[test]
fn water_at_rest_costs_nothing_and_stays() {
    let mut w = trough(IVec3::new(4, 3, 4));
    fill(&mut w, [1, 2, 1], [15, 6, 15], ids::WATER);
    let mut s = Sim::new(w);
    let all = s.water.all_units(&s.world);
    assert_eq!(all, 14 * 14 * 4 * LITRE);
    for _ in 0..60 {
        step(&mut s);
        assert_eq!(s.water.active_count(), 0);
    }
    assert_eq!(s.water.all_units(&s.world), all);
}

#[test]
fn a_dam_break_runs_out_and_comes_to_rest_level() {
    let mut w = trough(IVec3::new(12, 3, 2));
    fill(&mut w, [1, 2, 1], [11, 10, 7], ids::WATER);
    let mut s = Sim::new(w);
    let all = s.water.all_units(&s.world);
    let mut front = 0;
    for t in 1..=3000 {
        step(&mut s);
        if t == 30 {
            front = (11..47).take_while(|&x| level(&s, x, 4) > 16.5).count();
        }
        if s.water.active_count() == 0 {
            eprintln!("at rest after {t} ticks");
            break;
        }
    }
    assert_eq!(s.water.all_units(&s.world), all, "none is lost");
    // the front of 80 cm of water runs at up to 2 √(g h) = 5.6 m/s, less
    // with friction: 1.2 to 2.8 m in half a second
    eprintln!("front after 0.5 s: {front} dm");
    assert!((12..=28).contains(&front), "{front}");
    let levels: Vec<f32> = (1..47).map(|x| level(&s, x, 3)).collect();
    let (lo, hi) = levels.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let want = 16.0 + 64.0 * 10.0 / 46.0;
    eprintln!("levels {lo} to {hi}, expected {want}");
    assert_eq!(s.water.active_count(), 0, "it comes to rest");
    assert!(hi - lo < 1.0 && (lo - want).abs() < 1.0);
}

#[test]
fn water_rises_in_the_far_leg_of_a_pipe() {
    // two shafts joined by a pipe 20 cm high at the foot
    let mut w = World::with_chunks(IVec3::new(6, 5, 2));
    fill(&mut w, [0, 0, 0], [24, 19, 8], ids::STONE);
    fill(&mut w, [2, 2, 2], [6, 19, 6], ids::AIR);
    fill(&mut w, [18, 2, 2], [22, 19, 6], ids::AIR);
    fill(&mut w, [6, 2, 3], [18, 4, 5], ids::AIR);
    fill(&mut w, [2, 2, 2], [6, 16, 6], ids::WATER);
    let mut s = Sim::new(w);
    let all = s.water.all_units(&s.world);
    for _ in 0..1800 {
        step(&mut s);
    }
    let (a, b) = (level(&s, 3, 3), level(&s, 19, 3));
    eprintln!("legs at {a} and {b}, {} awake", s.water.active_count());
    assert_eq!(s.water.all_units(&s.world), all);
    // (a little less: a pipe under pressure takes up some)
    // 224 columns-dm of water in two shafts of 16 and a pipe of 24 x 2
    let want = 16.0 + 8.0 * (224.0 - 48.0) / 32.0;
    assert!((a - b).abs() < 1.0 && (a - want).abs() < 3.5, "{a} {b}, expected {want}");
}

#[test]
fn a_one_cell_wall_holds_at_every_offset() {
    for axis in 0..3 {
        for offset in 0..8 {
            let mut w = World::with_chunks(IVec3::splat(3));
            w.fill_box(IVec3::ZERO, IVec3::splat(96), ids::STONE);
            let (mut a, mut b) = (IVec3::splat(32), IVec3::splat(64));
            (a[axis], b[axis]) = (8, 88);
            w.fill_box(a, b, ids::AIR);
            let wall = 40 + offset;
            (a[axis], b[axis]) = (wall, wall + 1);
            w.fill_box(a, b, ids::STONE);
            let mut inlet = IVec3::splat(44);
            inlet[axis] = 72;
            let mut s = Sim::new(w);
            s.submit(Command::Pump { at: inlet, drain: false, litres: 60 });
            for _ in 0..60 {
                step(&mut s);
            }
            assert!(s.water.sources > 0);
            (a[axis], b[axis]) = (8, wall);
            let wet = (a.x..b.x).flat_map(|x| (a.y..b.y).flat_map(move |y| (a.z..b.z).map(move |z| IVec3::new(x, y, z))));
            assert_eq!(wet.filter(|&p| s.world.material(p) == ids::WATER).count(), 0, "axis {axis}, wall at {wall}");
        }
    }
}

#[test]
fn water_leaves_an_edge_with_the_speed_it_ran_at() {
    let mut w = floor(IVec3::new(8, 8, 6));
    // a channel 40 cm wide on a table 1.6 m up, open at its +x end
    fill(&mut w, [2, 2, 8], [16, 22, 16], ids::STONE);
    fill(&mut w, [4, 18, 10], [16, 22, 14], ids::AIR);
    let mut s = Sim::new(w);
    let (mut near, mut far) = (f32::MAX, 0f32);
    for t in 0..300 {
        s.submit(Command::Pump { at: IVec3::new(40, 148, 96), drain: false, litres: 2 });
        step(&mut s);
        if t > 200 {
            for l in s.water.landings() {
                let out = (l.at.x - 128.0) * VOXEL_M;
                (near, far) = (near.min(out), far.max(out));
            }
        }
    }
    // 120 L/s over 40 cm is critical at 21 cm and 1.4 m/s; it falls 1.6 m
    // in 0.57 s
    eprintln!("it lands {near:.2} to {far:.2} m from the edge");
    assert!(near > 0.4 && far < 1.6, "{near} {far}");
}

#[test]
fn falling_water_turns_a_wheel_the_way_it_falls_and_slows_one_turned_against_it() {
    let scene = || {
        let mut s = Sim::new(floor(IVec3::new(6, 8, 6)));
        wheel(&mut s, IVec3::new(96, 112, 72), 48, 48);
        s
    };
    // 2 L a step from 2.6 m up, over the blade that points to `x`
    let pour = |s: &mut Sim, x: i32| {
        s.submit(Command::Pump { at: IVec3::new(x, 208, 96), drain: false, litres: 2 });
        step(s);
    };
    let turned = |x: i32| {
        let mut s = scene();
        for _ in 0..90 {
            pour(&mut s, x);
        }
        s.bodies[0].angvel.z
    };
    let (left, right) = (turned(64), turned(128));
    eprintln!("poured on the left {left:.2} rad/s, on the right {right:.2} rad/s");
    assert!(left > 0.5 && right < -0.5);
    let (mut wet, mut dry) = (scene(), scene());
    for t in 0..120 {
        if t == 0 || t == 60 {
            let drive = if t == 0 { Drive::Motor { speed: 6., limit: 4000. } } else { Drive::Free };
            wet.submit(Command::Drive { joint: 1, drive });
            dry.submit(Command::Drive { joint: 1, drive });
        }
        pour(&mut wet, 128);
        dry.step();
    }
    let (wet, dry) = (wet.bodies[0].angvel.z, dry.bodies[0].angvel.z);
    eprintln!("let go at 6 rad/s against it: {wet:.2} rad/s, {dry:.2} rad/s without water");
    assert!(wet < dry - 1.0);
}

/// A channel along x with a feed at one end and a drain at the other:
/// `litres` a step, 6 dm wide.
fn stream(litres: u16) -> impl Fn(&mut Sim) {
    move |s| {
        s.submit(Command::Pump { at: IVec3::new(20, 20, 32), drain: false, litres });
        s.submit(Command::Pump { at: IVec3::new(364, 17, 32), drain: true, litres });
        step(s);
    }
}

fn channel() -> Sim {
    let mut w = trough(IVec3::new(12, 5, 2));
    fill(&mut w, [1, 2, 1], [47, 6, 7], ids::WATER);
    Sim::new(w)
}

#[test]
fn a_current_turns_an_undershot_wheel_and_the_wheel_holds_it_up() {
    let run = |with: bool, drive: Drive| {
        let mut s = channel();
        if with {
            wheel(&mut s, IVec3::new(190, 72, 12), 48, 40);
            s.submit(Command::Drive { joint: 1, drive });
        }
        let feed = stream(3);
        let (mut turn, mut drop) = (0.0, 0.0);
        for t in 0..1200 {
            feed(&mut s);
            if t >= 600 {
                turn += if with { s.bodies[0].angvel.z / 600.0 } else { 0.0 };
                drop += (level(&s, 15, 4) - level(&s, 32, 4)) / 600.0;
            }
        }
        (turn, drop)
    };
    let (_, bare) = run(false, Drive::Free);
    let (free, light) = run(true, Drive::Free);
    let (held, heavy) = run(true, Drive::Motor { speed: 0., limit: 4000. });
    eprintln!("free {free:.2} rad/s; drop past the wheel: none {bare:.2}, free {light:.2}, held {heavy:.2} cells");
    assert!(free > 0.15, "the current turns it");
    assert!(held.abs() < 0.05);
    assert!(heavy > bare + 0.5 && heavy > light, "a wheel that is held dams the water up");
}

#[test]
fn a_jet_gives_its_momentum_to_what_it_hits() {
    let mut s = Sim::new(floor(IVec3::new(6, 8, 6)));
    board(&mut s, IVec3::new(110, 60, 60), IVec3::new(111, 120, 120), ids::STONE);
    s.submit(Command::SprayWater { from: Vec3::new(64., 96., 90.), dir: Vec3::X });
    let mut impulse = Vec3::ZERO;
    for _ in 0..12 {
        step(&mut s);
        impulse += s.water_forces[0].force / 60.;
    }
    assert!(impulse.x > 15. && impulse.x < 34., "four litres at 8 m/s: {impulse} N s");
}

#[test]
fn wood_floats_at_its_density_and_stone_sinks() {
    for (m, floats) in [(ids::PLANKS, true), (ids::STONE, false)] {
        let mut w = trough(IVec3::new(4, 4, 4));
        fill(&mut w, [1, 2, 1], [15, 9, 15], ids::WATER);
        let mut s = Sim::new(w);
        board(&mut s, IVec3::new(48, 76, 48), IVec3::new(80, 92, 80), m);
        let all = s.water.all_units(&s.world);
        for _ in 0..600 {
            step(&mut s);
        }
        let b = &s.bodies[0];
        let density = b.mass.mass_kg / (b.solid as f32 * VOXEL_M.powi(3)) / 1000.0;
        let f = s.water_forces[0].fraction;
        eprintln!("density {density:.2}: {f:.2} under water at {}", b.com_world().y);
        if floats {
            assert!((f - density).abs() < 0.1);
        } else {
            assert!(f > 0.95 && b.com_world().y < 30.0);
        }
        assert_eq!(s.water.all_units(&s.world), all);
    }
}

#[test]
fn a_checkpoint_goes_on_bit_for_bit() {
    use papinvox_core::{
        gen::{GenParams, Scene},
        replay::{parse_replay, write_replay},
        save,
    };
    let mut a = Sim::new(floor(IVec3::new(6, 8, 6)));
    wheel(&mut a, IVec3::new(96, 112, 72), 48, 48);
    for _ in 0..50 {
        a.submit(Command::Pump { at: IVec3::new(128, 208, 96), drain: false, litres: 2 });
        step(&mut a);
    }
    assert!(a.water.airborne() > 0);
    a.submit(Command::SprayWater { from: Vec3::new(30., 96., 90.), dir: Vec3::X });
    let p = GenParams { chunks: IVec3::new(6, 8, 6), scene: Scene::Stored, ..Default::default() };
    let bytes = save::write_checkpoint(&a, &p);
    let (mut b, _) = save::read_checkpoint(&bytes).unwrap();
    assert_eq!(a.digest(), b.digest());
    for _ in 0..120 {
        step(&mut a);
        step(&mut b);
        assert_eq!(a.water.state_hash(), b.water.state_hash(), "water at tick {}", a.tick);
        assert_eq!(a.digest(), b.digest(), "tick {}", a.tick);
    }
    assert_eq!(parse_replay(&write_replay(&a.log)).unwrap(), a.log);
}

#[test]
fn a_block_in_the_water_moves_it_and_loses_none() {
    let mut w = trough(IVec3::new(4, 3, 4));
    fill(&mut w, [1, 2, 1], [15, 6, 15], ids::WATER);
    let mut s = Sim::new(w);
    let all = s.water.all_units(&s.world);
    let was = level(&s, 3, 3);
    let shape = EditShape::Box { min: IVec3::new(50, 16, 50), max: IVec3::new(90, 60, 90) };
    s.submit(Command::Edit { op_id: 1, shape, material: ids::STONE });
    for _ in 0..900 {
        step(&mut s);
        assert_eq!(s.water.all_units(&s.world), all, "tick {}", s.tick);
    }
    let (up, want) = (level(&s, 3, 3) - was, 32.0 * 1600.0 / (112.0 * 112.0 - 1600.0));
    eprintln!("up by {up} cells, expected {want}");
    assert!((up - want).abs() < 0.7);
    s.submit(Command::Edit { op_id: 2, shape, material: ids::AIR });
    for _ in 0..900 {
        step(&mut s);
    }
    assert_eq!(s.water.all_units(&s.world), all);
    assert!((level(&s, 3, 3) - was).abs() < 0.7, "{} {was}", level(&s, 3, 3));
}

#[test]
fn a_gate_lets_a_tank_run_out_into_the_basin_below() {
    let mut w = World::with_chunks(IVec3::new(6, 8, 6));
    fill(&mut w, [0, 0, 0], [24, 12, 24], ids::STONE);
    fill(&mut w, [4, 2, 4], [20, 12, 20], ids::AIR);
    fill(&mut w, [4, 2, 4], [20, 6, 20], ids::WATER);
    fill(&mut w, [4, 18, 4], [20, 26, 20], ids::STONE);
    fill(&mut w, [6, 20, 6], [18, 26, 18], ids::WATER);
    for x in [2, 18] {
        for z in [2, 18] {
            fill(&mut w, [x, 12, z], [x + 4, 18, z + 4], ids::STONE);
        }
    }
    let gate = EditShape::Box { min: IVec3::new(80, 144, 80), max: IVec3::new(112, 160, 112) };
    let mut s = Sim::new(w);
    let all = s.water.all_units(&s.world);
    s.submit(Command::Edit { op_id: 1, shape: gate, material: ids::AIR });
    let mut air = 0;
    for _ in 0..900 {
        step(&mut s);
        air = air.max(s.water.airborne());
        assert_eq!(s.water.all_units(&s.world) + s.water.sinks, all, "tick {}", s.tick);
    }
    let left = s.water.units_in(&s.world, IVec3::new(48, 160, 48), IVec3::new(144, 208, 144));
    eprintln!("{} L in the air at most, {} L left in the tank, {} L lost over the side", air / LITRE, left / LITRE, s.water.sinks / LITRE);
    assert!(air > 20 * LITRE && left < 20 * LITRE);
}

#[test]
fn pumping_round_neither_makes_nor_loses_a_unit() {
    let mut w = trough(IVec3::new(4, 4, 4));
    fill(&mut w, [1, 2, 1], [15, 4, 15], ids::WATER);
    let water = &mut Water::from_world(&w);
    let all = water.all_units(&w);
    let (from, to) = (IVec3::new(20, 20, 20), IVec3::new(90, 100, 90));
    assert_eq!(water.transfer(&w, from, to, 30), 30 * LITRE);
    assert!(water.balanced());
    assert_eq!((water.all_units(&w), water.sources, water.sinks), (all, 0, 0));
}
