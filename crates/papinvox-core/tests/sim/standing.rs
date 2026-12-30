//! What stands, stands on something, and what nothing holds up comes down.
use glam::{IVec3, Vec2, Vec3};
use papinvox_core::{
    body::VoxelBody,
    material::{ids, register, MaterialDef},
    sim::{Command, Sim, TICK_HZ},
    world::{MaterialId, World, CHUNK},
    RES, VOXEL_M,
};

const M: i32 = 10 * RES;

fn field(m: i32) -> Sim {
    let n = (m * M + CHUNK - 1) / CHUNK;
    let mut w = World::with_chunks(IVec3::new(n, n, n));
    w.fill_box(IVec3::ZERO, IVec3::new(n * CHUNK, M, n * CHUNK), ids::STONE);
    w.compact_all();
    Sim::new(w)
}

fn go(s: &mut Sim, seconds: f32) {
    for _ in 0..(seconds * TICK_HZ as f32) as u32 {
        s.step();
    }
}

/// Cells of a piece `size` metres large with its low corner at `at`, metres.
fn piece(s: &mut Sim, at: Vec3, size: Vec3, of: impl Fn(Vec3) -> Option<MaterialId>) -> u64 {
    let (lo, n) = ((at * M as f32).round().as_ivec3(), (size * M as f32).round().as_ivec3());
    let cell = |i: i32| IVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y));
    let cells: Vec<_> = (0..n.element_product()).map(cell).filter_map(|p| Some((lo + p, of((p.as_vec3() + 0.5) / M as f32)?))).collect();
    s.spawn_body(VoxelBody::from_world_cells(0, &cells))
}

/// How far each of the pieces of more than 5 kg goes down, metres, when all of
/// them are put down as they lie and are loose: what is held up by nothing but
/// a belief that it lies falls.
fn sinks(s: &Sim) -> Vec<(f32, f32, Vec3, u64)> {
    let mut again = Sim::new(s.world.snapshot());
    let put: Vec<(u64, f32, Vec3, u64)> = s
        .bodies
        .iter()
        .map(|b| {
            let mut one = b.clone();
            (one.linvel, one.angvel) = (Vec3::ZERO, Vec3::ZERO);
            (again.spawn_body(one), b.mass.mass_kg, b.com_world() * VOXEL_M, b.id)
        })
        .collect();
    go(&mut again, 2.0);
    let now = |id: u64| again.bodies.iter().find(|b| b.id == id).map_or(0.0, |b| b.com_world().y * VOXEL_M);
    put.into_iter().filter(|p| p.1 > 5.0).map(|(id, kg, at, was)| (at.y - now(id), kg, at, was)).collect()
}

/// Those of them that hang in the air: they go down by more than 10 cm, and do
/// so as well when each of them alone is loose among the others as they lie. (A
/// heap of hundreds that are all loose at once settles anew, and takes some
/// along that lay firmly.)
fn hang(s: &mut Sim, sinks: Vec<(f32, f32, Vec3, u64)>) -> Vec<(f32, f32, Vec3)> {
    let mut out = vec![];
    for (_, kg, at, id) in sinks.into_iter().filter(|f| f.0 > 0.1) {
        let height = |s: &Sim| s.bodies.iter().find(|b| b.id == id).map_or(0.0, |b| b.com_world().y * VOXEL_M);
        let was = height(s);
        // (a touch, which sets it loose and wakes it)
        s.submit(Command::Push { body: id, at: at / VOXEL_M, dir: Vec3::NEG_Y, speed: 0.01 });
        go(s, 2.0);
        let down = was - height(s);
        eprintln!("{kg:.0} kg at {at} go down by {down:.3} m when they alone are loose");
        if down > 0.1 {
            out.push((down, kg, at));
        }
    }
    out
}

/// Floors of stone on beams on six round columns of brick each, laid on one
/// another with nothing else to hold them.
fn house(s: &mut Sim, storeys: i32) {
    const HALF: Vec2 = Vec2::new(1.9, 1.5);
    let (tall, thick) = (1.6, 0.2);
    for k in 0..storeys {
        let y = 1.0 + k as f32 * (tall + thick);
        for (x, z) in [(-1.5, -1.1), (0.0, -1.1), (1.5, -1.1), (-1.5, 1.1), (0.0, 1.1), (1.5, 1.1)] {
            piece(s, Vec3::new(8.0 + x - 0.2, y, 8.0 + z - 0.2), Vec3::new(0.4, tall, 0.4), |p| {
                let q = Vec2::new(p.x - 0.2, p.z - 0.2).abs();
                let end = p.y.min(tall - p.y);
                if end < 0.1 {
                    return (q.x + q.y < 0.37).then_some(ids::STONE);
                }
                (q.length() < 0.13 + (0.2 - end).max(0.0) * 0.6).then_some(ids::BRICK)
            });
        }
        piece(s, Vec3::new(8.0 - HALF.x, y + tall, 8.0 - HALF.y), Vec3::new(2.0 * HALF.x, thick, 2.0 * HALF.y), |p| {
            if p.y < 0.1 {
                let joist = [-1.1, 0.0, 1.1].into_iter().any(|z: f32| (p.z - HALF.y - z).abs() < 0.1);
                return (joist && (0.1..2.0 * HALF.x - 0.1).contains(&p.x)).then_some(ids::BEAM_X);
            }
            Some(ids::SANDSTONE)
        });
    }
}

/// Wherever the charges are: what is left lies on something afterwards, and
/// nothing of it hangs in the air.
#[test]
fn what_a_blast_leaves_lies_on_something() {
    let columns = [(-1.5, -1.1), (0.0, -1.1), (1.5, -1.1), (-1.5, 1.1), (0.0, 1.1), (1.5, 1.1)];
    let mut bad = vec![];
    for (name, blown, strain) in [
        ("front", vec![(0, 0), (0, 1), (0, 2)], false),
        ("one side", vec![(0, 0), (0, 3)], false),
        ("one", vec![(0, 1)], false),
        ("corner", vec![(0, 0), (0, 1), (0, 3)], false),
        ("middle storey", vec![(1, 0), (1, 1), (1, 2), (1, 3)], false),
        ("all", (0..6).map(|c| (0, c)).collect(), false),
        ("front, loads", vec![(0, 0), (0, 1), (0, 2)], true),
    ] {
        let mut s = field(16);
        s.submit(Command::Strain { on: strain });
        house(&mut s, 3);
        go(&mut s, 6.0);
        let stood = s.bodies.len();
        for (k, &(storey, c)) in blown.iter().enumerate() {
            let (x, z) = columns[c];
            let at = Vec3::new(8.0 + x, 1.0 + storey as f32 * 1.8 + 0.9, 8.0 + z - 0.17) * M as f32;
            s.submit(Command::Explode { op_id: k as u64 + 1, center: at.as_ivec3(), radius: 0.6 * M as f32 });
            go(&mut s, 0.15);
        }
        go(&mut s, 14.0);
        let still = s.bodies.iter().filter(|b| b.sleeping).count();
        let top = s.bodies.iter().map(|b| b.world_aabb().1.y).fold(0.0, f32::max) * VOXEL_M - 1.0;
        eprintln!("{name}: {stood} pieces, then {} ({still} asleep), {top:.2} m high", s.bodies.len());
        let mut far = sinks(&s);
        far.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("put down loose they go down by at most {:.3?} m", far.first().map(|f| f.0));
        bad.extend(hang(&mut s, far).into_iter().map(|(down, kg, at)| format!("{name}: {kg:.0} kg at {at} go down by {down:.2} m")));
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A wall 2 m wide and 2.2 m high on a floor that nothing breaks, struck
/// along its foot from both sides but for `left` metres at one end. Returns
/// how high above the floor it reaches afterwards, land and loose, metres.
fn undercut(m: MaterialId, thick: f32, strain: bool, left: f32) -> f32 {
    let floor = register(MaterialDef { density: 2600.0, hardness: 1.0, ..MaterialDef::new("standing_test_floor", [0.8; 3]) }).expect("there is room");
    let mut w = World::with_chunks(IVec3::splat((8 * M + CHUNK - 1) / CHUNK));
    w.fill_box(IVec3::ZERO, IVec3::new(8 * M, M, 8 * M), floor);
    let cell = |x: f32, y: f32, z: f32| (Vec3::new(4.0 + x, 1.0 + y, 4.0 + z) * M as f32).round().as_ivec3();
    w.fill_box(cell(-1.0, 0.0, 0.0), cell(1.0, 2.2, thick), m);
    w.compact_all();
    let mut s = Sim::new(w);
    s.submit(Command::Strain { on: strain });
    go(&mut s, 1.0);
    let top = |s: &Sim| {
        let land = |y: i32| (0..8 * M / 4).any(|x| (0..8 * M / 2).any(|z| s.world.material(IVec3::new(x * 4, M + y, z * 2)) == m));
        let land = (0..5 * M / 2).rev().find(|&y| land(y)).unwrap_or(0);
        s.bodies.iter().filter(|b| b.mass.mass_kg > 8.0).map(|b| b.world_aabb().1.y - M as f32).fold(land as f32, f32::max) * VOXEL_M
    };
    assert!(top(&s) > 2.1, "it stands by itself");
    let n = ((2.0 - left) / 0.1).round() as i32;
    for side in [0.0, 1.0] {
        for k in 0..n {
            let at = cell(-0.95 + 0.1 * k as f32, 0.3, side * thick).as_vec3() + 0.5;
            s.submit(Command::Strike { at, dir: Vec3::Z * (1.0 - 2.0 * side), energy: 5000.0 });
            go(&mut s, 0.1);
        }
    }
    go(&mut s, 5.0);
    let high = top(&s);
    eprintln!("material {m} {thick} m thick, loads {strain}, {left} m left: {high:.2} m high, {} pieces", s.bodies.len());
    high
}

/// The blows that cut a wall from its foot push it over as well: it does not
/// go on standing upright on its stump.
#[test]
fn a_wall_that_is_cut_from_its_foot_goes_over() {
    let cases = [(ids::PLANKS, 0.1), (ids::BRICK, 0.2), (ids::SANDSTONE, 0.2)];
    let high: Vec<f32> = cases.iter().flat_map(|&(m, thick)| [false, true].map(|strain| undercut(m, thick, strain, 0.0))).collect();
    assert!(high.iter().all(|h| *h < 1.0), "{high:?} m high");
}

/// Under loads a wall does not stand on the last bit of its foot either.
#[test]
fn a_wall_does_not_stand_on_the_last_of_its_foot() {
    let high = [(ids::BRICK, 0.2), (ids::SANDSTONE, 0.2)].map(|(m, thick)| undercut(m, thick, true, 0.2));
    assert!(high.iter().all(|h| *h < 1.0), "{high:?} m high");
}

/// A loose block that is struck goes the way it was struck, no further than it
/// slides, and a post that is struck high up falls over.
#[test]
fn a_blow_pushes_what_it_strikes() {
    let mut s = field(8);
    let block = piece(&mut s, Vec3::new(2.0, 1.0, 4.0), Vec3::splat(0.4), |_| Some(ids::STONE));
    let post = piece(&mut s, Vec3::new(5.0, 1.0, 4.0), Vec3::new(0.3, 1.6, 0.3), |_| Some(ids::PLANKS));
    go(&mut s, 1.0);
    let of = |s: &Sim, id: u64| s.bodies.iter().find(|b| b.id == id).map(|b| (b.com_world() * VOXEL_M, b.rot * Vec3::Y)).expect("it is there");
    let was = of(&s, block).0;
    for at in [Vec3::new(2.2, 1.2, 4.0), Vec3::new(5.15, 2.5, 4.0)] {
        s.submit(Command::Strike { at: at * M as f32, dir: Vec3::Z, energy: 400.0 });
    }
    go(&mut s, 2.0);
    let (went, up) = ((of(&s, block).0 - was).z, of(&s, post).1.y);
    // 89 N s for 166 kg: half a metre a second, which friction takes in 2 cm
    assert!((0.01..0.03).contains(&went), "the block went {went} m");
    assert!(up < 0.3, "the post stands {up}");
}

/// What is fixed to a column under load is a load on it like any other: it
/// weighs next to nothing, and the house stands as it stood without it.
#[test]
fn what_is_fixed_to_a_column_does_not_break_it() {
    let mut s = field(16);
    s.submit(Command::Strain { on: true });
    house(&mut s, 3);
    go(&mut s, 4.0);
    let was: Vec<(u64, usize, Vec3)> = s.bodies.iter().map(|b| (b.id, b.solid, b.com_world())).collect();
    for x in [-1.5, 0.0, 1.5] {
        // a box of 3 kg flat against the shaft
        let face = Vec3::new(8.0 + x, 1.85, 8.0 - 1.1 - 0.13);
        piece(&mut s, face - Vec3::new(0.15, 0.1, 0.0625), Vec3::new(0.3, 0.2, 0.05), |_| Some(ids::PLANKS));
        let [a, b] = [0.02, -0.04].map(|z| (face + Vec3::Z * z) * M as f32);
        s.submit(Command::Join { kind: papinvox_core::joint::JointKind::Weld as u8, a, b, length: 0.0, axis: Vec3::Y, strength: 0.0 });
        go(&mut s, 0.5);
    }
    assert_eq!(s.joints.len(), 3, "each of them is fixed to its column");
    go(&mut s, 8.0);
    assert_eq!(s.bodies.len(), was.len() + 3, "something broke");
    for (id, solid, at) in was {
        let b = s.bodies.iter().find(|b| b.id == id).expect("it is there");
        let went = b.com_world().distance(at) * VOXEL_M;
        assert!(b.solid == solid && went < 0.02, "a piece at {at} went {went} m, and has {} of {solid} cells", b.solid);
    }
}

/// A beam of brick on two feet bears what hangs from its middle on a cord as
/// long as the brick stands it, and breaks under more.
#[test]
fn a_beam_breaks_under_what_hangs_from_it() {
    let hung = |side: f32| {
        let mut s = field(8);
        s.submit(Command::Strain { on: true });
        for x in [2.0, 5.2] {
            piece(&mut s, Vec3::new(x, 1.0, 3.8), Vec3::new(0.4, 1.8, 0.4), |_| Some(ids::STONE));
        }
        let beam = piece(&mut s, Vec3::new(2.1, 2.8, 3.8), Vec3::new(3.4, 0.4, 0.4), |_| Some(ids::BRICK));
        go(&mut s, 1.0);
        let low = Vec3::new(3.8, 2.3, 4.0);
        let load = piece(&mut s, low - Vec3::new(side / 2.0, side, side / 2.0), Vec3::splat(side), |_| Some(ids::STONE));
        let (a, b) = ((low + Vec3::Y * 0.52) * M as f32, (low - Vec3::Y * 0.02) * M as f32);
        s.submit(Command::Join { kind: papinvox_core::joint::JointKind::Rope as u8, a, b, length: a.distance(b), axis: Vec3::Y, strength: 0.0 });
        go(&mut s, 5.0);
        let at = |id: u64| s.bodies.iter().find(|b| b.id == id).map(|b| (b.com_world().y * VOXEL_M, b.solid));
        eprintln!("{side} m: beam {:?}, load {:?}, {} pieces, {} joints", at(beam), at(load), s.bodies.len(), s.joints.len());
        s.bodies.len() == 4
    };
    assert!(hung(0.3), "it bears 70 kg");
    assert!(!hung(1.1), "it does not bear three tonnes");
}

/// A wall and a pane that are struck in the middle, again and again: what has
/// come off lies on something, or on what it leans on, and what is left
/// standing carries it.
#[test]
fn what_a_blow_leaves_lies_on_something() {
    let pane = register(MaterialDef::new("standing_test_pane", [0.8, 0.9, 0.9]).glass([0.9; 3], 0.0)).expect("there is room");
    let mut bad = vec![];
    for (name, m, thick, energy) in [("pane", pane, 0.05, 900.0), ("bricks", ids::BRICK, 0.2, 5000.0), ("stone", ids::SANDSTONE, 0.2, 5000.0)] {
        for strain in [false, true] {
            let mut s = field(8);
            s.submit(Command::Strain { on: strain });
            let cell = |x: f32, y: f32, z: f32| (Vec3::new(4.0 + x, 1.0 + y, 4.0 + z) * M as f32).round().as_ivec3();
            for z in cell(0.0, 0.0, 0.0).z..cell(0.0, 0.0, thick).z {
                let (min, max) = (cell(-1.0, 0.0, 0.0).with_z(z), cell(1.0, 2.2, 0.0).with_z(z + 1));
                s.submit(Command::Edit { op_id: z as u64, shape: papinvox_core::world::EditShape::Box { min, max }, material: m });
            }
            go(&mut s, 0.5);
            for (x, y) in [(0.0, 1.2), (-0.5, 0.6), (0.4, 1.6)] {
                s.submit(Command::Strike { at: cell(x, y, 0.0).as_vec3(), dir: Vec3::Z, energy });
                go(&mut s, 0.7);
            }
            go(&mut s, 8.0);
            let mut far = sinks(&s);
            far.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!("{name}, loads {strain}: {} pieces, put down loose they go down by at most {:.3?} m", s.bodies.len(), far.first().map(|f| f.0));
            bad.extend(hang(&mut s, far).into_iter().map(|(down, kg, at)| format!("{name}, loads {strain}: {kg:.0} kg at {at} go down by {down:.2} m")));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
