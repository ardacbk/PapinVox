//! What nature does to a world: storms, quakes, slides, floods, snow and
//! lightning.
use glam::{IVec3, Vec3};
use papinvox_core::{
    body::VoxelBody,
    gen::GenParams,
    material::{ids, register, MaterialDef, Strength},
    nature::Event,
    save::{read_checkpoint, write_checkpoint},
    sim::{Command, Sim, TICK_HZ},
    world::{EditShape, MaterialId, World, AIR, CHUNK},
    RES, VOXEL_M,
};

const M: i32 = 10 * RES;

/// A flat field of `m` metres with its top at y = 1 m, and `up` metres of
/// air over it.
fn field(m: i32, up: i32, top: MaterialId) -> World {
    let n = |v: i32| (v * M + CHUNK - 1) / CHUNK;
    let mut w = World::with_chunks(IVec3::new(n(m), n(up + 1), n(m)));
    w.fill_box(IVec3::ZERO, IVec3::new(n(m) * CHUNK, M, n(m) * CHUNK), top);
    w
}

fn go(s: &mut Sim, seconds: f32) {
    for _ in 0..(seconds * TICK_HZ as f32) as u32 {
        s.step();
    }
}

/// Between the two halves of a tick the host has the world as the first left
/// it, and may walk about among the bodies and ask for things. It comes to
/// the same as if every tick had been taken whole.
#[test]
fn a_tick_in_halves_is_the_same_tick() {
    let wall = || {
        let mut s = built(&[([-150, 0, -20], [150, 260, 20], ids::BRICK)]);
        for k in 0..12 {
            crate_at(&mut s, IVec3::new(7 * M + k % 4 * (M / 2 + 2), 2 * M + k / 4 * (M / 2 + 3), 10 * M));
        }
        s.submit(Command::Explode { op_id: 1, center: IVec3::new(8 * M, 2 * M, 7 * M), radius: M as f32 });
        s
    };
    let asked = |s: &mut Sim, k: u64| match k {
        20 | 45 => s.submit(Command::Explode { op_id: 100 + k, center: IVec3::new(8 * M, M + M / 2, 10 * M), radius: M as f32 / 2.0 }),
        33 => s.submit(Command::Nature(Event::Wind { toward: Vec3::new(18.0, 0.0, 6.0), ramp: 0.5 })),
        _ => {}
    };
    let (mut whole, mut halves) = (wall(), wall());
    let mut met = 0;
    for k in 0..150 {
        whole.step();
        asked(&mut whole, k);
        halves.begin();
        assert!(halves.begun());
        // where they are seen, not where the solver has them
        met += (0..64).filter(|i| halves.body_in_box(at_box(*i), at_box(*i) + M as f32 * 0.4).is_some()).count();
        asked(&mut halves, k);
        halves.finish();
        assert!(!halves.begun());
        assert_eq!(whole.digest(), halves.digest(), "tick {k}");
    }
    assert!(met > 100, "{met}");
    let said = |s: &Sim| s.log.iter().map(|c| (c.tick, c.seq)).collect::<Vec<_>>();
    assert_eq!(said(&whole), said(&halves));
}

/// Boxes 40 cm wide round where the crates are.
fn at_box(i: i32) -> Vec3 {
    IVec3::new(7 * M + i % 8 * M / 4, M + i / 8 % 4 * M / 2, 10 * M + i / 32 * M / 4).as_vec3()
}

fn cells(w: &World, m: MaterialId) -> u64 {
    w.material_counts().get(&m).copied().unwrap_or(0)
}

/// An empty crate of inch boards half a metre wide with its low corner at
/// `at`: 20 kg.
fn crate_at(s: &mut Sim, at: IVec3) {
    let (n, thick) = (M / 2, M / 40);
    let shell = |p: &IVec3| p.min_element() < thick || p.max_element() >= n - thick;
    let cells: Vec<_> = (0..n.pow(3)).map(|i| IVec3::new(i % n, i / n % n, i / n / n)).filter(shell).map(|p| (at + p, ids::PLANKS)).collect();
    s.spawn_body(VoxelBody::from_world_cells(0, &cells));
}

/// Boxes in centimetres on a field 16 metres wide whose top is at y = 0,
/// under loads.
fn built(boxes: &[([i32; 3], [i32; 3], MaterialId)]) -> Sim {
    let mut w = field(16, 6, ids::DIRT);
    for (a, b, m) in boxes {
        let cell = |v: &[i32; 3]| IVec3::from_array(*v) * M / 100 + IVec3::new(8 * M, M, 8 * M);
        w.fill_box(cell(a), cell(b), *m);
    }
    w.compact_all();
    let mut s = Sim::new(w);
    s.submit(Command::Strain { on: true });
    s
}

/// Step for so many seconds; how many cells were broken out.
fn broken(s: &mut Sim, seconds: f32) -> u64 {
    (0..(seconds * TICK_HZ as f32) as u32)
        .map(|_| {
            s.step();
            s.blows.iter().map(|b| u64::from(b.broken)).sum::<u64>()
        })
        .sum()
}

fn iron(key: &'static str) -> MaterialId {
    register(MaterialDef { density: 7800.0, ..MaterialDef::new(key, [0.2; 3]) }.standing(Strength::IRON)).expect("there is room")
}

/// Four walls of brick, `w` by `d` metres and `h` high, 20 cm thick.
fn walls(w: i32, d: i32, h: i32) -> Vec<([i32; 3], [i32; 3], MaterialId)> {
    let (x, z, h) = (w * 50, d * 50, h * 100);
    vec![
        ([-x, 0, -z], [x, h, -z + 20], ids::BRICK),
        ([-x, 0, z - 20], [x, h, z], ids::BRICK),
        ([-x, 0, -z], [-x + 20, h, z], ids::BRICK),
        ([x - 20, 0, -z], [x, h, z], ids::BRICK),
    ]
}

/// Walls of bare brick with nothing on them crack in a strong quake (0.4 g) and
/// stand on their cracks, and in a great one (0.8 g) they come down. On a
/// shaking table small houses of brick without ties do the same between those
/// two. (A wall of 3 m by 20 cm that nothing holds is thrown over by a push of
/// 0.6 s at a third of g: these have walls at their ends, 6 m apart.) With iron
/// in the corners and round the top the same walls get through both.
#[test]
fn iron_holds_brick_together_in_a_quake() {
    let fe = iron("tie_test_iron");
    let bare = walls(6, 5, 3);
    let mut tied = bare.clone();
    for (x, z) in [(-300, -250), (270, -250), (-300, 220), (270, 220)] {
        tied.push(([x, -40, z], [x + 30, 300, z + 30], fe));
    }
    for y in [80, 180, 290] {
        for z in [-245, 235] {
            tied.push(([-300, y, z], [300, y + 10, z + 10], fe));
        }
        for x in [-295, 285] {
            tied.push(([x, y, -250], [x + 10, y + 10, 250], fe));
        }
    }
    // the cells that broke out, and the share of the brick that came down
    let shaken = |boxes: &[_], magnitude: f32| {
        let mut s = built(boxes);
        assert_eq!(broken(&mut s, 3.0), 0, "it does not stand by itself");
        let was = cells(&s.world, ids::BRICK) as f64;
        s.submit(Command::Nature(Event::Quake { magnitude, km: 8.0, along: 0.3, seed: 11, aftershocks: false }));
        let lost = broken(&mut s, 25.0);
        (lost, 1.0 - cells(&s.world, ids::BRICK) as f64 / was)
    };
    let of = [(&bare, 6.8), (&bare, 8.0), (&tied, 6.8), (&tied, 8.0)];
    let [strong, great, tied_strong, tied_great] = of.map(|(boxes, magnitude)| shaken(boxes, magnitude));
    let all = format!("cells lost, share fallen: bare {strong:?} {great:?}, tied {tied_strong:?} {tied_great:?}");
    assert!(strong.0 > 0 && strong.1 < 0.001, "at 0.4 g bare brick is to crack and stand; {all}");
    assert!(great.1 > 0.5, "at 0.8 g bare brick is to come down; {all}");
    assert!(tied_strong.0 * 2 < strong.0, "at 0.4 g iron is to hold it; {all}");
    assert!(tied_great.1 < 0.001 && tied_great.0 * 100 < great.0, "at 0.8 g iron is to hold it; {all}");
    println!("{all}");
}

/// A house of brick with a floor and a lid of `lid`, in one piece and loose,
/// its lowest corner `up` metres over the field, lying on its side or not.
fn loose_house(lid: MaterialId, up: f32, on_its_side: bool) -> Sim {
    let mut s = built(&[]);
    let mut boxes = walls(5, 4, 3);
    boxes.extend([([-250, -20, -200], [250, 0, 200], ids::BRICK), ([-250, 300, -200], [250, 310, 200], lid)]);
    let mut w = World::with_chunks(IVec3::splat(2));
    for (a, b, m) in boxes {
        let cell = |v: [i32; 3]| IVec3::from_array(v) * M / 100 + IVec3::splat(4 * M);
        w.fill_box(cell(a), cell(b), m);
    }
    let of = |c: IVec3| w.material(c);
    let (lo, hi) = (IVec3::new(0, 3 * M, 0), IVec3::splat(8 * M));
    let all = (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
    let cells: Vec<_> = all.map(|c| (c, of(c))).filter(|c| c.1 != 0).collect();
    let mut b = VoxelBody::from_world_cells(0, &cells);
    if on_its_side {
        b.rot = glam::Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
    }
    let (lo, hi) = b.world_aabb();
    let to = Vec3::new(8.0, 1.0 + up, 8.0) * M as f32;
    b.pos += to - ((lo + hi) * 0.5).with_y(lo.y);
    s.spawn_body(b);
    s
}

/// A house of brick of two storeys: walls 20 cm thick on a foot 40 cm deep in
/// the ground, with doors and windows, and floors and a flat roof of boards on
/// beams that go into the walls.
fn two_storeys() -> Vec<([i32; 3], [i32; 3], MaterialId)> {
    let (x, z) = (300, 250);
    let mut out = vec![([-x - 10, -40, -z - 10], [x + 10, 0, z + 10], ids::BRICK), ([-x + 30, -40, -z + 30], [x - 30, 0, z - 30], ids::DIRT)];
    for low in [0, 280] {
        out.extend(walls(6, 5, 1).into_iter().map(|(a, b, m)| ([a[0], low, a[2]], [b[0], low + 280, b[2]], m)));
        // the floor above: beams from wall to wall, boards on them
        for k in -4..=4 {
            out.push(([k * 60 - 6, low + 256, -z + 5], [k * 60 + 6, low + 274, z - 5], ids::PLANKS));
        }
        out.push(([-x + 10, low + 274, -z + 10], [x - 10, low + 280, z - 10], ids::PLANKS));
        let windows = [[-190, -90], [90, 190]];
        for [a, b] in windows {
            for wall in [[-z, -z + 20], [z - 20, z]] {
                out.push(([a, low + 90, wall[0]], [b, low + 210, wall[1]], AIR));
            }
        }
        for wall in [[-x, -x + 20], [x - 20, x]] {
            out.push(([wall[0], low + 90, -50], [wall[1], low + 210, 50], AIR));
        }
    }
    out.push(([-45, 0, -z], [45, 210, -z + 20], AIR));
    out
}

/// A house of brick with floors is cracked by a quake of 0.4 g and stands, and
/// by one of 0.6 g it comes down while the ground shakes hard.
#[test]
fn a_house_of_two_storeys_cracks_and_then_falls() {
    let shaken = |magnitude: f32| {
        let mut s = built(&two_storeys());
        assert_eq!(broken(&mut s, 3.0), 0, "it does not stand by itself");
        let was = cells(&s.world, ids::BRICK) as f64;
        s.submit(Command::Nature(Event::Quake { magnitude, km: 11.0, along: 0.3, seed: 1, aftershocks: false }));
        let lost = broken(&mut s, 20.0);
        (lost, cells(&s.world, ids::BRICK) as f64 / was)
    };
    let (strong, great) = rayon::join(|| shaken(7.0), || shaken(7.8));
    assert!(strong.0 > 500 && strong.1 > 0.99, "{strong:?} cells went and brick stands at 0.4 g");
    assert!(great.1 < 0.5, "{great:?} cells went and brick stands at 0.6 g");
}

/// The share of all that is loose that its largest piece has, and how many
/// pieces of more than 20 kg there are.
fn whole(s: &Sim) -> (f32, usize) {
    let kg = |b: &VoxelBody| b.mass.mass_kg;
    let all: f32 = s.bodies.iter().map(kg).sum();
    (s.bodies.iter().map(kg).fold(0.0, f32::max) / all, s.bodies.iter().filter(|b| kg(b) > 20.0).count())
}

/// A house that has come off its ground is not one hard lump: set down it
/// stays whole, and when it falls on its side it goes to pieces. Its floors
/// may be of wood or tied with iron: that is no matter to walls that fall flat.
/// The heap comes to rest, and does all of it again the same.
#[test]
fn a_house_that_falls_over_goes_to_pieces() {
    let mut set_down = loose_house(ids::PLANKS, 0.02, false);
    go(&mut set_down, 3.0);
    assert_eq!(whole(&set_down), (1.0, 1), "set down gently it stays whole");
    assert!(set_down.bodies.iter().all(|b| b.sleeping));

    let fall = |up: f32| {
        let mut s = loose_house(ids::PLANKS, up, true);
        let before = s.bodies[0].mass.mass_kg;
        let mut most = 0;
        for _ in 0..15 {
            go(&mut s, 1.0);
            most = most.max(awake(&s));
        }
        (s, most, before)
    };
    for up in [0.5, 0.6] {
        let (mut s, most, before) = fall(up);
        let (share, pieces) = whole(&s);
        eprintln!("the largest of {pieces} pieces has {share:.3} of it, {most} were awake at most, {} at last", awake(&s));
        assert!(share < 0.3 && pieces > 40, "{share} in the largest of {pieces}");
        let kg: f32 = s.bodies.iter().map(|b| b.mass.mass_kg).sum();
        assert!(kg > 0.8 * before && kg <= before * 1.001, "{kg} of {before} kg lie there");
        // (a piece of a wall that stood on until now may be on its way down:
        // that is a fall, and not thrown)
        let fast = s.bodies.iter().map(|b| b.linvel.with_y(b.linvel.y.max(0.0)).length()).fold(0.0, f32::max);
        assert!(fast < 3.0, "nothing is thrown about any more: {fast} m/s");
        if up == 0.5 {
            assert_eq!(fall(up).0.digest(), s.digest());
        }
        // (a slab that was left on its edge takes its time to tip over, and
        // stirs all of it again when it does)
        let rests = (0..25).any(|_| {
            go(&mut s, 1.0);
            awake(&s) * 10 < most
        });
        assert!(rests, "{} of {most} still go", awake(&s));
    }
}

/// A narrow house of two storeys whose foot gives way stands where it stood,
/// with the posts of its doorway or without: only a tree that is cut through
/// is helped over. With nothing under one side of it, it does go down.
#[test]
fn a_tall_house_cut_loose_is_not_pushed_over() {
    let house = |cut: [i32; 4]| {
        let mut boxes = walls(3, 3, 5);
        boxes.push(([-150, 490, -150], [150, 500, 150], ids::PLANKS));
        boxes.extend([-60, 40].map(|x| ([x, 0, -150], [x + 20, 220, -130], ids::LOG)));
        boxes.push(([-40, 0, -150], [40, 220, -130], AIR));
        let mut s = built(&boxes);
        go(&mut s, 1.0);
        assert!(s.bodies.is_empty(), "it stands");
        let cell = |x: i32, z: i32| IVec3::new(x, 0, z) * M / 100 + IVec3::new(8 * M, M, 8 * M);
        let [x0, z0, x1, z1] = cut;
        s.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: cell(x0, z0), max: cell(x1, z1) + IVec3::Y * 2 }, material: AIR });
        s
    };
    // where all of it is, metres, and how far the most crooked large piece leans
    let lies = |s: &Sim| {
        let kg: f32 = s.bodies.iter().map(|b| b.mass.mass_kg).sum();
        let leans = s.bodies.iter().filter(|b| b.mass.mass_kg > 500.0).map(|b| b.tilt().to_degrees()).fold(0.0, f32::max);
        eprintln!("{} pieces of {kg:.0} kg, the largest of {:.0}, lean {leans:.2} degrees", s.bodies.len(), whole(s).0 * kg);
        (s.bodies.iter().map(|b| b.com_world() * b.mass.mass_kg).sum::<Vec3>() / kg * VOXEL_M, kg, leans)
    };
    let mut s = house([-160, -160, 160, 160]);
    go(&mut s, 0.3);
    let (was, kg, _) = lies(&s);
    assert!(kg > 10_000.0 && s.bodies.iter().all(|b| b.fall.is_none()), "{kg} kg are a house and no tree");
    for _ in 0..4 {
        go(&mut s, 1.0);
        lies(&s);
    }
    let (now, left, leans) = lies(&s);
    // (it may crack where it comes down, and stand on its cracks)
    assert!(left > 0.97 * kg && now.distance(was) < 0.05 && leans < 3.0, "{left} of {kg} kg went {:.3} m and lean {leans} degrees", now.distance(was));

    // a pit under all but the wall at its back
    let mut s = house([-160, -160, 160, 160]);
    let pit = EditShape::Box { min: IVec3::new(4 * M, 0, 4 * M), max: IVec3::new(12 * M, M, 8 * M + M / 4) };
    s.submit(Command::Edit { op_id: 2, shape: pit, material: AIR });
    go(&mut s, 0.3);
    let (was, ..) = lies(&s);
    go(&mut s, 5.0);
    let (now, ..) = lies(&s);
    assert!(was.y - now.y > 0.5, "it hangs over the pit, only {:.2} m down", was.y - now.y);
}

fn awake(s: &Sim) -> usize {
    s.bodies.iter().filter(|b| !b.sleeping).count()
}

#[test]
fn a_whirlwind_carries_things_off() {
    let mid = IVec3::new(20 * M, M, 20 * M);
    let mut s = Sim::new(field(40, 20, ids::DIRT));
    for at in [mid + IVec3::new(7 * M / 2, 0, 0), IVec3::new(2 * M, M, 2 * M)] {
        crate_at(&mut s, at);
    }
    go(&mut s, 1.0);
    let was: Vec<Vec3> = s.bodies.iter().map(|b| b.com_world()).collect();
    assert_eq!(was.len(), 2);
    s.submit(Command::Nature(Event::Tornado { at: mid, going: Vec3::ZERO, speed: 75.0, radius: 3.5, seconds: 14.0 }));
    let mut high = 0f32;
    for _ in 0..12 * TICK_HZ {
        s.step();
        high = s.bodies.iter().map(|b| (b.com_world().y - M as f32) * VOXEL_M).fold(high, f32::max);
    }
    assert!(high > 1.5, "it only went {high:.2} m up");
    let far = s.bodies.iter().map(|b| b.com_world().distance(was[1])).fold(f32::MAX, f32::min);
    assert!(far * VOXEL_M < 0.3, "the one out of its way went {:.2} m, in {:.1} m/s", far * VOXEL_M, s.nature.air(was[1], s.tick).wind.length());
}

/// The side of a hill slips and runs out at its foot.
#[test]
fn a_slope_slides_down() {
    let mut w = field(30, 14, ids::STONE);
    // 38 degrees, six metres high
    for k in 0..6 * M / 4 {
        let x = 8 * M + k * 5;
        w.fill_box(IVec3::new(x, M + k * 4, 6 * M), IVec3::new(24 * M, M + k * 4 + 4, 24 * M), ids::DIRT);
    }
    w.compact_all();
    // the land gets what comes to rest: all the earth beyond the old foot
    let earth = |s: &Sim| cells(&s.world, ids::DIRT) + s.bodies.iter().map(|b| b.solid as u64).sum::<u64>();
    let out = |s: &Sim| {
        let lies = |x: i32, y: i32, z: i32| s.world.material(IVec3::new(x, y, z)) == ids::DIRT;
        let rows = (3 * M..8 * M).step_by(4).flat_map(|x| (6 * M..24 * M).step_by(4).map(move |z| (x, z)));
        rows.map(|(x, z)| (M..4 * M).filter(|&y| lies(x, y, z)).count() as f32).sum::<f32>() * 16.0 * VOXEL_M.powi(3)
    };
    let mut s = Sim::new(w);
    let was = earth(&s);
    s.submit(Command::Nature(Event::Slide { at: IVec3::new(12 * M, 4 * M + M / 2, 15 * M), radius: 3.5, depth: 1.2, snow: false }));
    let mut chipped = broken(&mut s, 0.7);
    let all: f32 = s.bodies.iter().map(|b| b.mass.mass_kg).sum();
    assert!(all > 30e3, "only {all} kg came loose in {} pieces", s.bodies.len());
    chipped += broken(&mut s, 3.5);
    // it runs all the way down, not as fast as a stone would fall
    let volume = |b: &VoxelBody| b.solid as f32 * VOXEL_M.powi(3);
    let down: f32 = s.bodies.iter().filter(|b| b.com_world().x < (8 * M) as f32).map(volume).sum();
    assert!(down > 0.7 * all / 1500.0, "{down:.1} of {:.1} m³ came down", all / 1500.0);
    chipped += broken(&mut s, 18.0);
    assert!(out(&s) > 0.7 * all / 1500.0, "{:.1} m³ ran out over the flat of {:.1}", out(&s), all / 1500.0);
    // (crumbs of it go up in dust)
    let lost = was - earth(&s);
    assert!(lost <= s.counters.crumbled_cells + chipped, "{lost} cells got lost, {} crumbled", s.counters.crumbled_cells + chipped);
    assert!(s.bodies.is_empty(), "{} clods are not ground yet", s.bodies.len());
}

/// The snow that was asked for lies there in the end, on what is under the
/// sky only.
#[test]
fn snow_lies_as_deep_as_it_fell() {
    let mut w = field(16, 8, ids::DIRT);
    let (a, b) = (IVec3::new(6 * M, 3 * M, 6 * M), IVec3::new(10 * M, 3 * M + M / 5, 10 * M));
    w.fill_box(a, b, ids::PLANKS);
    let mut s = Sim::new(w);
    s.submit(Command::Nature(Event::Snow { at: IVec3::new(8 * M, M, 8 * M), radius: 7.0, depth: 0.3, seconds: 6.0 }));
    let deep = |s: &Sim, x: i32, z: i32, from: i32| (0..M).take_while(|h| s.world.material(IVec3::new(x, from + h, z)) == ids::SNOW).count() as f32 * VOXEL_M;
    // it grows everywhere at once, and does not come down in slabs
    go(&mut s, 3.0);
    let half: Vec<f32> = (0..64).map(|i| deep(&s, 4 * M + i * 37 % M, 4 * M + i * 11, M)).collect();
    let (least, most) = half.iter().fold((f32::MAX, 0.0f32), |(a, b), &d| (a.min(d), b.max(d)));
    assert!((0.1..0.2).contains(&least) && most - least < 0.06, "half way it is {least} to {most} deep");
    go(&mut s, 5.0);
    let deep = |x: i32, z: i32, from: i32| deep(&s, x, z, from);
    let (open, roof, under) = (deep(4 * M, 4 * M, M), deep(8 * M, 8 * M, b.y), deep(8 * M, 8 * M, M));
    assert!((open - 0.3).abs() < 0.06 && (roof - 0.3).abs() < 0.06 && under == 0.0, "open {open}, roof {roof}, under it {under}");
}

/// A lot of it in a short time falls in few passes, and yet the land is not
/// in tiles meanwhile: there is a step only where a wave of it goes along.
#[test]
fn a_heavy_snowfall_shows_no_tiles() {
    let mut s = Sim::new(field(16, 5, ids::DIRT));
    s.submit(Command::Nature(Event::Snow { at: IVec3::new(8 * M, M, 8 * M), radius: 7.0, depth: 0.8, seconds: 2.0 }));
    let deep = |s: &Sim, x: i32, z: i32| (0..2 * M).take_while(|h| s.world.material(IVec3::new(x, M + h, z)) == ids::SNOW).count() as i32;
    go(&mut s, 1.0);
    let edges = (3 * M..13 * M).filter(|x| x % CHUNK == 0).flat_map(|x| (3 * M..13 * M).step_by(16).map(move |z| (x, z)));
    let steps: Vec<i32> = edges.map(|(x, z)| (deep(&s, x, z) - deep(&s, x - 1, z)).abs()).collect();
    let high = steps.iter().filter(|d| **d > 3).count();
    assert!(high * 5 < steps.len(), "{high} of {} edges of chunks are steps", steps.len());
    go(&mut s, 2.0);
    let (a, b) = (deep(&s, 8 * M, 8 * M), deep(&s, 5 * M + 7, 9 * M));
    assert!((62..=66).contains(&a) && (62..=66).contains(&b), "{a} and {b} cells of 64");
}

/// Snow holds to itself on a slope and no steeper: there is none on a wire,
/// and it ends in a slope at the edge of a deck and among leaves.
#[test]
fn snow_does_not_pile_up_on_a_twig() {
    let mut w = field(16, 8, ids::DIRT);
    let deck = (IVec3::new(4 * M, 3 * M, 4 * M), IVec3::new(6 * M, 3 * M + M / 5, 6 * M));
    w.fill_box(deck.0, deck.1, ids::PLANKS);
    let twig = IVec3::new(9 * M, 3 * M, 7 * M);
    w.fill_box(twig, twig + IVec3::new(2, 2, 2 * M), ids::LOG);
    w.fill_box(twig - IVec3::new(M / 2, 0, 0), twig + IVec3::new(0, M / 2, 2 * M), ids::LEAVES);
    w.fill_box(twig + IVec3::X * 2, twig + IVec3::new(M / 2, M / 2, 2 * M), ids::LEAVES);
    let mut s = Sim::new(w);
    s.submit(Command::Nature(Event::Snow { at: IVec3::new(8 * M, M, 8 * M), radius: 7.0, depth: 0.5, seconds: 6.0 }));
    go(&mut s, 7.0);
    let deep = |x: i32, z: i32, from: i32| (0..M).take_while(|h| s.world.material(IVec3::new(x, from + h, z)) == ids::SNOW).count() as i32;
    let on_twig = (0..2 * M).map(|z| deep(twig.x, twig.z + z, twig.y + 2).max(deep(twig.x + 1, twig.z + z, twig.y + 2))).max().unwrap();
    assert!(on_twig <= 2, "{on_twig} cells of snow on a twig");
    let row: Vec<i32> = (0..M).map(|k| deep(deck.0.x + k, 5 * M, deck.1.y)).collect();
    assert!(row[0] <= 2 && row[M as usize - 1] > 30 && row.windows(2).all(|w| w[1] - w[0] <= 2), "from the edge of the deck in: {row:?}");
}

/// What the wind leaves behind a wall goes over smoothly from one chunk to
/// the next.
#[test]
fn drifts_of_snow_have_no_seams() {
    let mut w = field(16, 8, ids::DIRT);
    w.fill_box(IVec3::new(5 * M, M, 4 * M), IVec3::new(5 * M + 16, 3 * M, 9 * M), ids::STONE);
    let mut s = Sim::new(w);
    s.submit(Command::Nature(Event::Wind { toward: Vec3::new(9.0, 0.0, 5.0), ramp: 0.0 }));
    s.submit(Command::Nature(Event::Snow { at: IVec3::new(8 * M, M, 8 * M), radius: 7.0, depth: 0.5, seconds: 6.0 }));
    go(&mut s, 7.0);
    let deep = |x: i32, z: i32| (0..2 * M).take_while(|h| s.world.material(IVec3::new(x, M + h, z)) == ids::SNOW).count() as i32;
    let (mut seams, mut inside) = ((0, 0), (0, 0));
    for x in 6 * M..11 * M {
        for z in (4 * M..12 * M).step_by(3) {
            let to = if x % CHUNK == 0 { &mut seams } else { &mut inside };
            *to = (to.0 + (deep(x, z) - deep(x - 1, z)).abs(), to.1 + 1);
        }
    }
    let [seams, inside] = [seams, inside].map(|(sum, n)| f64::from(sum) / f64::from(n));
    assert!(seams < 1.3 * inside + 0.05, "a step of {seams:.2} cells between chunks, {inside:.2} within them");
}

/// All of the water of a flood gets there.
#[test]
fn a_flood_brings_its_water() {
    let mut w = field(16, 5, ids::STONE);
    let n = 40 * CHUNK;
    for (a, b) in [
        (IVec3::ZERO, IVec3::new(n, 4 * M, M)),
        (IVec3::ZERO, IVec3::new(M, 4 * M, n)),
        (IVec3::new(0, 0, 15 * M), IVec3::new(n, 4 * M, n)),
        (IVec3::new(15 * M, 0, 0), IVec3::new(n, 4 * M, n)),
    ] {
        w.fill_box(a, b, ids::STONE);
    }
    let mut s = Sim::new(w);
    let before = s.water.total();
    s.submit(Command::Nature(Event::Flood { a: IVec3::new(2 * M, M + 4, 2 * M), b: IVec3::new(2 * M, M + 4, 14 * M), m3_s: 4.0, seconds: 10.0 }));
    go(&mut s, 11.0);
    let litres = (s.water.total() - before) as f64 / papinvox_core::water::LITRE as f64;
    // three seconds to swell and three to ebb: 4 m³/s for 7 s in all
    assert!((litres - 28_000.0).abs() < 600.0, "{litres:.0} l");
}

/// Lightning sets a wooden mast on fire; the same mast with iron from its top
/// into the ground is spared.
#[test]
fn a_rod_leads_lightning_away() {
    let iron = iron("rod_test_iron");
    let strike = |rod: bool| {
        let mut w = field(20, 10, ids::DIRT);
        let at = IVec3::new(10 * M, M, 10 * M);
        w.fill_box(at, at + IVec3::new(M / 5, 6 * M, M / 5), ids::PLANKS);
        if rod {
            w.fill_box(at + IVec3::new(M / 5, -M / 2, 0), at + IVec3::new(M / 5 + 2, 6 * M + M / 2, 2), iron);
        }
        let planks = cells(&w, ids::PLANKS);
        let mut s = Sim::new(w);
        s.submit(Command::Nature(Event::Lightning { at }));
        s.step();
        assert_eq!(s.nature.flashes.len(), 1);
        assert_eq!(s.nature.flashes[0].grounded, rod);
        go(&mut s, 1.0);
        planks - cells(&s.world, ids::PLANKS)
    };
    let (bare, led) = (strike(false), strike(true));
    assert!(bare > 500 && led == 0, "{bare} cells of wood gone without it, {led} with it");
}

/// The wind comes down again behind a wall, and hardly gets into a house.
#[test]
fn a_house_keeps_the_wind_out() {
    let wall = M / 2;
    let yard = || {
        let mut w = field(20, 6, ids::DIRT);
        w.fill_box(IVec3::new(5 * M, M, 5 * M), IVec3::new(5 * M + wall, 4 * M, 15 * M), ids::STONE);
        w
    };
    let s = Sim::new(yard());
    let share = |s: &Sim, x: i32| s.shelter(IVec3::new(x * M, 2 * M, 10 * M).as_vec3(), Vec3::X * 30.0);
    let row = [4, 6, 9, 14].map(|x| share(&s, x));
    assert!(row[0] == 1.0 && row[1] < 0.25 && row[2] > 0.5 && row[3] == 1.0, "before and behind a wall: {row:?}");
    let mut w = yard();
    w.fill_box(IVec3::new(5 * M, 4 * M, 5 * M), IVec3::new(11 * M, 4 * M + wall, 15 * M), ids::STONE);
    let s = Sim::new(w);
    assert!(share(&s, 9) < 0.15 && share(&s, 4) == 1.0, "with a roof over it {}", share(&s, 9));
}

/// A row of wood burns down the wind and hardly against it.
#[test]
fn fire_runs_with_the_wind() {
    let mut w = field(20, 5, ids::DIRT);
    let mid = 10 * M;
    w.fill_box(IVec3::new(2 * M, M, mid), IVec3::new(18 * M, M + M / 5, mid + M / 5), ids::PLANKS);
    let mut s = Sim::new(w);
    s.submit(Command::Nature(Event::Wind { toward: Vec3::X * 15.0, ramp: 0.0 }));
    s.submit(Command::Ignite { at: IVec3::new(mid, M, mid) });
    let (mut lee, mut luff) = (0, 0);
    for _ in 0..25 {
        go(&mut s, 1.0);
        for k in 0..8 * 10 {
            let hot = |x: i32| (0..M / 5).any(|y| matches!(s.world.material(IVec3::new(x, M + y, mid + 2)), ids::EMBER | ids::CHAR));
            lee = lee.max(if hot(mid + k * RES) { k } else { 0 });
            luff = luff.max(if hot(mid - k * RES) { k } else { 0 });
        }
    }
    assert!(lee >= 2 * luff.max(3), "{lee} blocks with the wind, {luff} against it");
}

/// Saved in the middle of it all and opened again, it goes on as if nothing
/// had happened.
#[test]
fn a_storm_goes_on_after_a_save() {
    let at = IVec3::new(12 * M, M, 12 * M);
    let w = field(24, 10, ids::DIRT);
    let n = |v: i32| (v * M + CHUNK - 1) / CHUNK;
    let p = GenParams { chunks: IVec3::new(n(24), n(11), n(24)), scene: papinvox_core::gen::Scene::Stored, ..Default::default() };
    let mut s = Sim::new(w);
    crate_at(&mut s, at);
    for e in [
        Event::Wind { toward: Vec3::new(14.0, 0.0, 5.0), ramp: 3.0 },
        Event::Rain { mm_h: 30.0 },
        Event::Quake { magnitude: 6.5, km: 15.0, along: 1.0, seed: 4, aftershocks: true },
        Event::Tornado { at: at - IVec3::X * 6 * M, going: Vec3::X * 2.0, speed: 45.0, radius: 4.0, seconds: 20.0 },
    ] {
        s.submit(Command::Nature(e));
    }
    go(&mut s, 4.0);
    let file = write_checkpoint(&s, &p);
    let mut t = read_checkpoint(&file).unwrap().0;
    assert_eq!(t.nature.mean_wind(t.tick), s.nature.mean_wind(s.tick));
    assert_eq!(t.nature.rain(), 30.0);
    for _ in 0..3 * TICK_HZ {
        s.step();
        t.step();
        assert_eq!(s.nature.shake(s.tick), t.nature.shake(t.tick));
        assert!(s.nature.vortices(s.tick).eq(t.nature.vortices(t.tick)));
    }
}

/// Nothing at all is reckoned with, and nothing changes, on a calm day.
#[test]
fn a_calm_day_costs_nothing() {
    let mut s = Sim::new(field(8, 4, ids::DIRT));
    let mut plain = Sim::new(field(8, 4, ids::DIRT));
    s.submit(Command::Nature(Event::Wind { toward: Vec3::X * 20.0, ramp: 0.0 }));
    go(&mut s, 1.0);
    s.submit(Command::Nature(Event::Calm));
    go(&mut s, 5.0);
    go(&mut plain, 6.0);
    assert!(s.nature.still());
    // (the ticks that a command took are part of a digest: the land is not)
    assert_eq!(cells(&s.world, ids::DIRT), cells(&plain.world, ids::DIRT));
    assert_eq!(s.bodies.len(), 0);
}
