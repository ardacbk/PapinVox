use super::*;

const S: f32 = RES as f32;
/// Cells to a cubic decimetre.
const DM3: usize = (RES * RES * RES) as usize;

fn dm(x: i32, y: i32, z: i32) -> IVec3 {
    IVec3::new(x, y, z) * RES
}

fn dmf(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z) * S
}

/// The top cell of [`valley`]'s ground, at a place given in decimetres.
fn turf(x: i32, z: i32) -> IVec3 {
    dm(x, 18, z) + IVec3::new(RES / 2, -1, RES / 2)
}

/// How far the ground there has risen or sunk, in cells.
fn rise(e: &Engine, x: i32, z: i32) -> i32 {
    let top = turf(x, z);
    e.surface_y(top.x, top.z).unwrap() - top.y
}

/// Land 12.8 × 9.6 m, level at 1.8 m.
fn valley(pond: bool) -> Engine {
    let mut w = World::with_chunks(dm(4, 2, 3));
    w.fill_box(IVec3::ZERO, dm(128, 17, 96), ids::DIRT);
    w.fill_box(dm(0, 17, 0), dm(128, 18, 96), ids::GRASS);
    if pond {
        w.fill_box(dm(12, 3, 10), dm(118, 18, 88), ids::WATER);
    }
    let mut e = Engine::new(w).unwrap();
    e.input.captured = true;
    e.gpu_info.output_size = (1280, 720);
    e.camera = Camera::look_at(dmf(13.5, 34.0, 42.5), dmf(45.5, 17.5, 42.5), 67.0);
    e
}

fn tap(e: &mut Engine, b: MouseButton) {
    e.mouse(&mut (), b, true);
    e.mouse(&mut (), b, false);
    e.step(&mut ());
}

fn point(e: &mut Engine, at: IVec3) {
    let p = at.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(p + Vec3::new(0.01, 29.0 * S, 0.01), p, 67.0);
}

/// A tree planted in the valley, the axe in hand and the eye 1.8 m from
/// its trunk.
fn tree_and_axe() -> Engine {
    let mut e = valley(false);
    let top = turf(64, 48);
    e.equip_tool(Tool::Grove);
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0 * S, 0.02), aim, 68.0);
    tap(&mut e, MouseButton::Left);
    e.equip_tool(Tool::Axe);
    let face = top.as_vec3() + Vec3::new(0.5, 6.5 * S, 0.5);
    e.camera = Camera::look_at(face - Vec3::X * 18.0 * S, face, 68.0);
    e
}

/// Chop until the tree falls, and let it come to rest.
fn fell(e: &mut Engine) {
    e.mouse(&mut (), MouseButton::Right, true);
    for _ in 0..600 {
        if e.sim.bodies.iter().any(|b| b.solid > 500 * DM3) {
            break;
        }
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    for _ in 0..900 {
        e.step(&mut ());
    }
}

/// The wood of the largest body, from the ground up, one cell in 64.
fn felled_wood(e: &Engine) -> Vec<Vec3> {
    let log = e.sim.bodies.iter().max_by_key(|b| b.solid).expect("a felled tree");
    let mut wood: Vec<Vec3> =
        log.solid_cells().filter(|&(c, m)| timber(m) && c % 4 == IVec3::ZERO).map(|(c, _)| log.to_world(c.as_vec3() + Vec3::splat(0.5))).collect();
    wood.sort_by(|a, b| a.y.total_cmp(&b.y));
    wood
}

#[test]
fn earth_moves_material_and_swaps_back_to_the_previous_tool() {
    let mut e = valley(false);
    let top = turf(63, 48);
    point(&mut e, top);
    e.equip_tool(Tool::Earth);
    let before = e.sim.world.material_counts();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    assert_eq!(e.sim.world.material(top), AIR);
    assert_eq!(e.sim.world.material_counts(), before);
    assert!(rise(&e, 63, 48) < 0);
    assert!((71..75).any(|x| rise(&e, x, 48) > 0));
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.history.len(), 2);
    assert_eq!(e.sim.world.material_counts(), before);
    assert!(rise(&e, 63, 48) >= 0);
    e.equip_tool(Tool::Axe);
    e.key(&mut (), KeyCode::KeyR, true);
    assert_eq!(e.tool(), Tool::Earth);
    e.key(&mut (), KeyCode::KeyR, false);
    e.mouse(&mut (), MouseButton::Middle, true);
    e.mouse(&mut (), MouseButton::Middle, false);
    e.select_material(1);
    assert_eq!(e.tool(), Tool::Build);
}

/// The shovel digs loose ground away (what it takes is gathered) and stops
/// at rock; its other button heaps earth back in a mound.
#[test]
fn the_shovel_digs_soil_but_not_rock_and_heaps_it_back() {
    let mut e = valley(false);
    let top = turf(63, 48);
    point(&mut e, top);
    e.equip_tool(Tool::Shovel);
    let before = e.sim.world.material_counts();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    assert!(rise(&e, 63, 48) < 0, "a scoop dug");
    assert_eq!(rise(&e, 72, 48), 0, "and no bank thrown up beside it");
    let dug = before[&ids::DIRT] + before[&ids::GRASS] - e.sim.world.material_counts()[&ids::DIRT] - e.sim.world.material_counts()[&ids::GRASS];
    let gathered: i64 = e.field.harvest.iter().filter(|h| h.0 == ids::DIRT || h.0 == ids::GRASS).map(|h| h.1).sum();
    assert!(dug > 0 && gathered == dug as i64, "dug {dug}, gathered {gathered}");
    // rock is for Sculpt
    let rock = turf(30, 30);
    e.edit(EditShape::Box { min: rock - IVec3::splat(4 * RES), max: rock + IVec3::new(RES, 1, RES) }, ids::STONE);
    e.step(&mut ());
    point(&mut e, rock);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 2, "no scoop of rock");
    assert!(e.status.contains("Sculpt"), "{}", e.status);
    point(&mut e, turf(90, 48));
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.history.len(), 3);
    assert!(rise(&e, 90, 48) > 0, "a heap");
    assert_eq!(e.sim.world.material(turf(90, 48) + IVec3::Y), ids::DIRT);
}

#[test]
fn axe_fells_a_planted_tree_but_will_not_dig_the_ground() {
    let mut e = valley(false);
    let top = turf(64, 48);
    point(&mut e, top);
    e.equip_tool(Tool::Axe);
    tap(&mut e, MouseButton::Right);
    assert!(e.history.is_empty());
    e.equip_tool(Tool::Grove);
    // Stand clear of the canopy.
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0 * S, 0.02), aim, 68.0);
    tap(&mut e, MouseButton::Left);
    assert!(timber(e.sim.world.material(top + IVec3::Y * 5 * RES)));
    e.equip_tool(Tool::Axe);
    let face = top.as_vec3() + Vec3::new(0.5, 6.5 * S, 0.5);
    e.camera = Camera::look_at(face - Vec3::X * 18.0 * S, face, 68.0);
    for _ in 0..40 {
        e.step(&mut ());
    }
    // Frantic clicking is no faster than the swing.
    for _ in 0..4 {
        tap(&mut e, MouseButton::Right);
    }
    assert_eq!(e.history.len(), 2, "one planted tree and one blow");
    assert!(e.sim.bodies.is_empty(), "a single blow must not fell a tree");
    e.mouse(&mut (), MouseButton::Right, true);
    for _ in 0..600 {
        if e.sim.bodies.iter().any(|b| b.solid > 500 * DM3) {
            break;
        }
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    assert_eq!(e.sim.world.material(top), ids::GRASS);
    assert!(
        e.sim.bodies.iter().any(|b| b.solid > 500 * DM3),
        "a connected crown must fall, not {:?}",
        e.sim.bodies.iter().map(|b| b.solid).collect::<Vec<_>>()
    );
}

/// A frame of a world that gives up `lost` ticks for every one that runs.
fn late_step(e: &mut Engine, lost: u32) {
    e.walk_ahead(1, lost);
    e.tick(&mut ());
    e.walk_ahead(0, 0);
    e.sync_grid();
}

/// The axe goes by the clock of who swings it. In a world four times too
/// slow as many blows fall in a second, and as many fell the tree.
#[test]
fn a_slow_world_does_not_slow_the_axe() {
    let blows = |lost: u32| {
        let mut e = tree_and_axe();
        e.take_effort();
        let (from, mut swings) = (e.clock(), vec![]);
        e.mouse(&mut (), MouseButton::Right, true);
        while !e.axe_rests() {
            late_step(&mut e, lost);
            swings.extend(e.last_blow().map(|b| b.0 - from));
            assert!(e.clock() - from < 3000, "{lost}: it still stands after {} blows", e.take_effort().strokes);
        }
        swings.dedup();
        (swings, e.take_effort().strokes)
    };
    let ((on_time, felled), (late, felled_late)) = (blows(0), blows(3));
    assert_eq!(felled, felled_late, "blows to fell it");
    let took = |swings: &[u64]| (swings[swings.len() - 1] - swings[0]) as f32 / (swings.len() - 1) as f32;
    assert!(on_time.len() > 3 && (took(&on_time) - took(&late)).abs() <= 3.0, "{on_time:?}\n{late:?}");
}

/// The solver has the bodies for several frames when a lot comes down. The
/// axe strikes on the beat all the same, and every blow cuts.
#[test]
fn the_axe_keeps_its_beat_while_the_solver_is_at_work() {
    let fell = |frames: u32| {
        let mut e = tree_and_axe();
        e.take_effort();
        e.mouse(&mut (), MouseButton::Right, true);
        let (mut swings, mut late, mut cut) = (vec![], 1, None);
        let before = e.history.len();
        while !e.axe_rests() {
            assert!(swings.len() < 3000, "it still stands after {} blows", e.take_effort().strokes);
            e.begin_tick(&mut ());
            e.sync_grid();
            late -= 1;
            // the frames that are drawn before the bodies are back
            for _ in 0..frames {
                let over = (late + 1_u32).saturating_sub(2);
                late = late + 1 - over;
                e.walk_ahead(late, over);
                swings.extend(e.last_blow().map(|b| b.0));
            }
            e.finish_tick();
            e.sync_grid();
            if !e.field.cuts.is_empty() {
                cut = cut.or(Some(e.history.len() - before));
            }
        }
        swings.dedup();
        let gaps: Vec<u64> = swings.windows(2).map(|w| w[1] - w[0]).collect();
        (gaps, cut.unwrap())
    };
    let ((quick, felled), (slow, felled_late)) = (fell(1), fell(4));
    assert!(quick.len() > 2 && quick.iter().chain(&slow).all(|&g| g == quick[0]), "{quick:?}\n{slow:?}");
    assert_eq!(felled, felled_late, "blows to cut it through");
}

/// The blow after the one that felled a tree cuts as any other, also while
/// the tree is still coming loose, and does not keep it up there.
#[test]
fn every_blow_cuts_while_a_tree_comes_loose() {
    let mut e = tree_and_axe();
    e.mouse(&mut (), MouseButton::Right, true);
    while e.field.cuts.is_empty() {
        e.step(&mut ());
    }
    e.take_effort();
    let from = e.clock();
    for n in 1..=3 {
        e.mouse(&mut (), MouseButton::Right, false);
        e.mouse(&mut (), MouseButton::Right, true);
        for _ in 0..30 {
            e.step(&mut ());
        }
        assert!(e.last_blow().unwrap().0 >= from + 28 * (n - 1), "swing {n}");
    }
    assert_eq!(e.take_effort().strokes, 3, "{}", e.status);
    assert!(e.sim.bodies.iter().any(|b| b.fall.is_some()), "the tree is on its way down");
}

/// Only a tree that comes down takes a new press. A shoot that stands before
/// the trunk is cut through at once, and the axe goes on to the trunk.
#[test]
fn a_fallen_limb_does_not_stop_the_axe() {
    let mut e = tree_and_axe();
    let shoot = turf(59, 48) + IVec3::Y;
    e.edit(EditShape::Box { min: shoot, max: shoot + IVec3::new(1, 12, 1) * RES }, ids::LOG);
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, true);
    let mut cuts = vec![];
    for _ in 0..900 {
        e.step(&mut ());
        cuts.extend(e.sim.parted.iter().map(|p| p.1));
        if e.axe_rests() {
            break;
        }
    }
    assert_eq!(cuts, [false, true], "the shoot, then the tree");
    let strokes = e.take_effort().strokes;
    for _ in 0..60 {
        e.step(&mut ());
    }
    assert_eq!(e.take_effort().strokes, 0, "after {strokes} blows it waits for a new press");
    assert!(e.sim.bodies.iter().any(|b| b.fall.is_some()), "the tree is on its way down");
}

/// A press that comes while the axe is still on its way back is not lost and
/// puts nothing off: held, or let go a moment before, it swings as soon as
/// it can.
#[test]
fn a_hasty_press_swings_as_soon_as_the_axe_is_back() {
    for (press, held, swings) in [(5, true, true), (27, true, true), (22, false, true), (5, false, false)] {
        let mut e = tree_and_axe();
        tap(&mut e, MouseButton::Right);
        let (first, takes) = e.last_blow().unwrap();
        assert_eq!(takes, 28.0 * DT);
        while e.clock() < first + press {
            e.step(&mut ());
        }
        e.mouse(&mut (), MouseButton::Right, true);
        if !held {
            e.mouse(&mut (), MouseButton::Right, false);
        }
        while e.clock() < first + 32 {
            e.step(&mut ());
        }
        let next = if swings { first + 28 } else { first };
        assert_eq!(e.last_blow().unwrap().0, next, "pressed after {press} ticks, held {held}");
    }
}

#[test]
fn bridge_spans_two_banks_undoes_as_one_and_does_not_replace_a_house() {
    let mut e = valley(true);
    e.equip_tool(Tool::Bridge);
    let a = turf(10, 25);
    let b = turf(119, 47);
    let before = e.sim.world.material_counts();
    for p in [a, b] {
        point(&mut e, p);
        tap(&mut e, MouseButton::Left);
    }
    assert_eq!(e.history.len(), 1, "{}", e.status);
    assert_eq!(e.sim.world.material(dm(64, 20, 36)), AIR, "the hull needs clearance below the arch");
    let mid = turf(64, 36);
    let deck = mid.with_y(e.surface_y(mid.x, mid.z).unwrap());
    assert!(timber(e.sim.world.material(deck)));
    e.undo_last();
    while e.sim.at_work() {
        e.step(&mut ());
    }
    e.step(&mut ());
    assert_eq!(before, e.sim.world.material_counts());
    let obstacle = deck;
    e.edit(EditShape::Box { min: obstacle, max: obstacle + IVec3::ONE }, ids::BRICK);
    e.step(&mut ());
    for p in [a, b] {
        point(&mut e, p);
        tap(&mut e, MouseButton::Left);
    }
    assert_eq!(e.sim.world.material(obstacle), ids::BRICK);
    assert_eq!(e.sim.world.material(deck - IVec3::X * RES), AIR);
    assert_eq!(e.field.bridge, Some(a));
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.field.bridge, None);
}

#[test]
fn skiff_launch_board_steer_brake_and_leave() {
    let mut e = valley(true);
    e.equip_tool(Tool::Skiff);
    tap(&mut e, MouseButton::Left);
    assert!(e.aboard(), "{}", e.status);
    let first = e.vessel().unwrap().com_world();
    let heading = e.vessel().unwrap().bow();
    assert!(heading.x > 0.99);
    e.key(&mut (), KeyCode::KeyW, true);
    for i in 0..85 {
        if i == 49 {
            e.key(&mut (), KeyCode::KeyD, true);
        }
        e.step(&mut ());
    }
    e.key(&mut (), KeyCode::KeyD, false);
    e.key(&mut (), KeyCode::KeyW, false);
    let b = e.vessel().unwrap();
    let speed = b.linvel.length();
    assert!(b.com_world().x > first.x + 5.0 * S);
    assert!(b.bow().z > 0.1);
    assert!(e.camera.pos.distance(b.com_world()) < 60.0 * S);
    e.key(&mut (), KeyCode::Space, true);
    for _ in 0..50 {
        e.step(&mut ());
    }
    e.key(&mut (), KeyCode::Space, false);
    assert!(e.vessel().unwrap().linvel.length() < speed);
    let remaining = e.sim.bodies.len();
    tap(&mut e, MouseButton::Right);
    assert!(!e.aboard());
    let pos = e.sim.bodies[0].com_world();
    e.camera = Camera::look_at(pos + dmf(1.0, 17.0, 12.0), pos, 65.0);
    tap(&mut e, MouseButton::Right);
    assert!(e.aboard(), "{}", e.status);
    assert_eq!(e.sim.bodies.len(), remaining);
    e.equip_tool(Tool::Earth);
    assert!(!e.aboard());
}

#[test]
fn four_launch_orientations_follow_the_tapered_end_and_dry_land_refuses() {
    for i in 0..4 {
        let p = Engine::skiff_plan().rotated_y(i);
        let b = VoxelBody::from_world_cells(0, &p.cells_at(IVec3::ZERO));
        assert_eq!(b.bow(), [Vec3::X, Vec3::NEG_Z, Vec3::NEG_X, Vec3::Z][i as usize]);
    }
    let mut e = valley(false);
    e.equip_tool(Tool::Skiff);
    tap(&mut e, MouseButton::Left);
    assert!(e.sim.bodies.is_empty());
    assert!(!e.aboard());
}

#[test]
fn ropes_reel_loose_pieces_and_release_when_switching() {
    let mut e = valley(false);
    let cells: Vec<_> =
        (0..5 * RES * RES * RES).map(|i| (dm(42, 18, 42) + IVec3::new(i % (5 * RES), i / (5 * RES) % RES, i / (5 * RES * RES)), ids::LOG)).collect();
    e.spawn_body(&cells);
    e.camera = Camera::look_at(dmf(8.5, 25.0, 42.5), dmf(42.5, 18.5, 42.5), 70.0);
    e.equip_tool(Tool::Rope);
    tap(&mut e, MouseButton::Left);
    assert!(e.field.rope.is_some());
    e.input.wheel = 5.0;
    e.frame(&mut (), 1.0 / 60.0);
    for _ in 0..35 {
        e.step(&mut ());
    }
    assert!(e.sim.bodies[0].com_world().x < 33.0 * S);
    e.equip_tool(Tool::Build);
    assert!(e.field.rope.is_none());
}

#[test]
fn waystone_checks_the_return_site_and_grappling_uses_the_walk_controller() {
    let mut e = valley(false);
    e.walk_at(28.0 * S, 21.0 * S);
    e.equip_tool(Tool::Beacon);
    let start = e.camera.pos;
    tap(&mut e, MouseButton::Left);
    e.walk_at(73.0 * S, 21.0 * S);
    let min = start.floor().as_ivec3() - dm(2, 2, 2);
    e.edit(EditShape::Box { min, max: min + dm(4, 4, 4) }, ids::STONE);
    e.step(&mut ());
    tap(&mut e, MouseButton::Right);
    assert!(e.camera.pos.x > 65.0 * S);
    e.undo_last();
    e.step(&mut ());
    tap(&mut e, MouseButton::Right);
    assert!(e.camera.pos.distance(start) < S);
    e.equip_tool(Tool::Hook);
    e.camera = Camera::look_at(start, dmf(92.0, 17.0, 21.0), 68.0);
    tap(&mut e, MouseButton::Left);
    for _ in 0..30 {
        e.step(&mut ());
    }
    assert!(e.player.as_ref().unwrap().pos.x > 52.0 * S);
    tap(&mut e, MouseButton::Right);
    assert!(e.field.hook.is_none());
}

#[test]
fn a_post_and_a_sapling_fit_a_bank_without_replacing_it() {
    for tool in [Tool::Lantern, Tool::Grove] {
        let mut e = valley(false);
        let p = turf(64, 48);
        let lip = p + IVec3::new(-RES, 1, 0);
        e.edit(EditShape::Box { min: lip, max: lip + IVec3::splat(RES) }, ids::DIRT);
        e.step(&mut ());
        let target = p.as_vec3() + Vec3::splat(0.5);
        e.camera = Camera::look_at(target + Vec3::new(0.02, 42.0 * S, 0.02), target, 68.0);
        let before = e.sim.world.material_counts();
        e.equip_tool(tool);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(lip), ids::DIRT);
        assert_ne!(e.sim.world.material(p + IVec3::Y * 2 * RES), AIR, "{tool:?} {}", e.status);
        e.undo_last();
        e.step(&mut ());
        assert_eq!(e.sim.world.material_counts(), before);
    }
}

#[test]
fn planting_snaps_clear_of_a_flower_and_respects_the_eye() {
    let mut e = valley(false);
    let top = turf(64, 48);
    e.equip_tool(Tool::Grove);
    point(&mut e, top);
    tap(&mut e, MouseButton::Left);
    assert!(e.history.is_empty(), "do not plant a crown through the camera");
    let stem = top + IVec3::new(0, 1, -RES);
    e.edit(EditShape::Box { min: stem, max: stem + IVec3::new(2, 4 * RES, 2) }, ids::STEM);
    e.step(&mut ());
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0 * S, 0.02), aim, 67.0);
    let snapped = e.landing().expect("nearest clear space");
    assert_ne!(snapped, top);
    assert!((snapped - top).length_squared() <= 4 * RES * RES);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(stem), ids::STEM);
    assert!(timber(e.sim.world.material(snapped + IVec3::Y * RES)));
}

#[derive(Default)]
struct Expedition(Vec<u8>);

impl Game for Expedition {
    fn save_player(&self) -> bool {
        true
    }
    fn save_data(&self, _: &Engine) -> Vec<u8> {
        self.0.clone()
    }
    fn load_data(&mut self, _: &mut Engine, data: &[u8]) {
        self.0 = data.to_vec();
    }
}

#[test]
fn player_roundtrip_keeps_feet_waystone_clock_and_game_payload() {
    let mut e = valley(false);
    e.walk_at(50.0 * S, 51.0 * S);
    e.equip_tool(Tool::Beacon);
    tap(&mut e, MouseButton::Left);
    let camp = e.camera.pos;
    e.walk_at(18.0 * S, 23.0 * S);
    let mut d = Expedition(b"TR01abc".to_vec());
    e.day = Some(DayNight::at(19.75));
    e.settings.rain = 0.25;
    e.camera.yaw = 0.45;
    e.equip_tool(Tool::Earth);
    e.field.radius_dm = 9;
    e.controls.selected = 5;
    let feet = e.player.as_ref().unwrap().pos;
    let data = e.save(&d);
    e.day = None;
    e.settings.rain = 0.;
    e.camera.yaw = 0.;
    e.equip_tool(Tool::Build);
    e.fly();
    d.0.clear();
    let info = e.load(&mut d, &data).unwrap();
    assert_eq!(d.0, b"TR01abc");
    assert_eq!(info.game_data, d.0);
    assert_eq!(e.player.as_ref().unwrap().pos, feet);
    assert_eq!(e.camera.yaw, 0.45);
    assert_eq!(e.day.as_ref().unwrap().hour, 19.75);
    assert_eq!(e.settings.rain, 0.25);
    assert_eq!(e.controls.selected, 5);
    assert_eq!(e.tool(), Tool::Earth);
    assert_eq!(e.field.radius_dm, 9);
    e.swap_tool();
    assert_eq!(e.tool(), Tool::Beacon);
    tap(&mut e, MouseButton::Right);
    assert!(e.camera.pos.distance(camp) < 0.001);
    let legacy = papinvox_core::save::write_checkpoint_with(&e.sim, &e.origin, b"TR01old");
    e.load(&mut d, &legacy).unwrap();
    assert_eq!(d.0, b"TR01old");
    assert!(e.field.waypoint.is_none());
}

#[test]
fn saved_belt_and_static_daylight_survive_new_world_settings() {
    let mut e = valley(false);
    let mut d = Expedition::default();
    let sun = e.settings.sun_dir;
    e.day = None;
    e.controls.materials.swap(4, 11);
    let chosen = e.controls.materials[4];
    e.field.pins[2] = Some(Tool::Axe);
    let data = e.save(&d);
    e.controls.materials.swap(4, 11);
    e.day = Some(DayNight::at(0.25));
    e.settings.sun_dir = -Vec3::Y;
    e.field.pins.fill(None);
    e.load(&mut d, &data).unwrap();
    assert!(e.day.is_none());
    assert_eq!(e.settings.sun_dir, sun);
    assert_eq!(e.controls.materials[4], chosen);
    assert_eq!(e.field.pins[2], Some(Tool::Axe));
    e.action(&mut d, action::MATERIALS[2], true);
    assert_eq!(e.tool(), Tool::Axe);
}

#[test]
fn reloading_a_boat_restores_its_seat_without_spawning_a_copy() {
    let mut e = valley(true);
    let mut d = Expedition::default();
    e.equip_tool(Tool::Skiff);
    tap(&mut e, MouseButton::Left);
    e.zoom_ride(4.);
    e.camera.yaw += 0.23;
    e.ride_camera();
    let id = e.vessel().unwrap().id;
    let camera = e.camera.clone();
    let saved = e.save(&d);
    e.end_ride();
    e.equip_tool(Tool::Lantern);
    e.load(&mut d, &saved).unwrap();
    assert_eq!(e.tool(), Tool::Skiff);
    assert_eq!(e.vessel().unwrap().id, id);
    assert_eq!(e.sim.bodies.len(), 1);
    assert!(e.camera.pos.distance(camera.pos) < 0.01);
    e.step(&mut d);
    tap(&mut e, MouseButton::Right);
    assert!(!e.aboard());
    assert!(e.player.is_none());
}

#[test]
fn sculpt_follows_a_surface_in_both_directions_without_replacing_the_bank() {
    let mut e = valley(false);
    let top = turf(63, 48);
    e.enable_sculpting();
    point(&mut e, top);
    e.mouse(&mut (), MouseButton::Right, true);
    for _ in 0..9 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    assert_eq!(e.history.len(), 3);
    let up = rise(&e, 63, 48);
    assert!((5 * RES..9 * RES).contains(&up), "{up} cells in three strokes");
    assert_eq!(e.site_material(top), ids::DIRT);
    assert_eq!(e.site_material(top + IVec3::Y * up), ids::GRASS);
    assert_eq!(e.site_material(top + dm(7, 1, 0)), AIR);
    let shoulder = rise(&e, 67, 48);
    assert!((1..up).contains(&shoulder));
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: false })));
    assert!(!e.sounds.iter().any(|s| matches!(s.sound, Sound::Dig | Sound::Place)));
    tap(&mut e, MouseButton::Left);
    assert!(rise(&e, 63, 48) < up);
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: true })));
    assert!(!e.sounds.iter().any(|s| matches!(s.sound, Sound::Dig | Sound::Place)));
    assert!(!e.effects.emitters.iter().any(|p| matches!(p.kind, Kind::Debris | Kind::Mote)));
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(rise(&e, 63, 48), up);
}

#[test]
fn crystal_is_one_undoable_ground_object_even_with_the_button_held() {
    let mut e = valley(false);
    let top = turf(63, 48);
    e.enable_sculpting();
    point(&mut e, top);
    let before = e.sim.world.material_counts();
    e.key(&mut (), KeyCode::Digit4, true);
    assert_eq!(e.tool(), Tool::Glow);
    e.mouse(&mut (), MouseButton::Left, true);
    for _ in 0..20 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Left, false);
    assert_eq!(e.history.len(), 1);
    assert_eq!(e.site_material(top + dm(0, 6, -1)), ids::GLOW);
    assert_eq!(e.site_material(top + dm(3, 6, 3)), AIR);
    point(&mut e, top - IVec3::Z * RES);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material_counts(), before);
}

#[test]
fn a_supply_holds_back_what_the_player_cannot_pay_and_the_harvest_counts_the_rest() {
    let mut e = valley(false);
    let top = turf(63, 48);
    e.enable_sculpting();
    e.equip_tool(Tool::Glow);
    point(&mut e, top);
    e.set_supply(Some(Box::new(|need: &[(MaterialId, u64)]| {
        assert!(need.iter().any(|&(m, n)| m == ids::GLOW && n > 0), "{need:?}");
        Err("Not enough crystal".into())
    })));
    tap(&mut e, MouseButton::Left);
    assert!(e.history.is_empty() && e.status == "Not enough crystal");
    assert!(e.take_harvest().is_empty());
    e.set_supply(Some(Box::new(|_: &[(MaterialId, u64)]| Ok(()))));
    tap(&mut e, MouseButton::Left);
    e.step(&mut ());
    let placed = e.take_harvest();
    assert!(placed.iter().any(|&(m, n)| m == ids::GLOW && n < 0), "{placed:?}");
    assert!(e.take_harvest().is_empty(), "taken once");
    // undo gives it back
    assert!(e.undo_last());
    e.step(&mut ());
    let back: i64 = e.take_harvest().iter().filter(|t| t.0 == ids::GLOW).map(|t| t.1).sum();
    assert_eq!(back, -placed.iter().filter(|t| t.0 == ids::GLOW).map(|t| t.1).sum::<i64>());
    // raising ground asks too
    e.equip_tool(Tool::Sculpt);
    e.set_supply(Some(Box::new(|need: &[(MaterialId, u64)]| if need.iter().all(|t| t.0 == ids::GRASS) { Err("No earth".into()) } else { Ok(()) })));
    point(&mut e, top);
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.status, "No earth");
    assert_eq!(e.site_material(top + IVec3::Y), AIR);
}

#[test]
fn a_tally_remembers_its_last_change_and_adds_up_quick_ones() {
    let mut e = valley(false);
    let t = |value| [Tally { icon: ids::LOG, value, short: false }];
    e.set_tally(&t(10));
    assert_eq!(e.field.moved, [(0, 0)], "new counters show no change");
    let later = |e: &mut Engine, step: u64| {
        while e.clock() < step {
            e.walk_ahead(0, 1);
        }
    };
    later(&mut e, 100);
    e.set_tally(&t(13));
    later(&mut e, 110);
    e.set_tally(&t(15));
    assert_eq!(e.field.moved, [(5, 110)], "two quick gains are one");
    later(&mut e, 110 + 2 * u64::from(TALLY_TICKS));
    e.set_tally(&t(12));
    assert_eq!(e.field.moved[0].0, -3, "a later loss stands alone");
    e.set_tally(&[]);
    assert!(e.tally().is_empty());
}

/// Steps that are already groups stay whole when they are grouped or
/// joined again: one undo takes back every op of them.
#[test]
fn grouping_steps_that_are_groups_keeps_all_their_ops() {
    let mut e = valley(false);
    let cell = |x| IVec3::new(x, 200, 40);
    let at = |e: &Engine, x| e.sim.world.material(cell(x));
    let put = |e: &mut Engine, x| {
        let op = e.edit(EditShape::Cell(cell(x)), ids::STONE);
        e.step(&mut ());
        op
    };
    // two joined pairs, then grouped together
    let mark = e.history.len();
    let (a, b) = (put(&mut e, 10), put(&mut e, 11));
    e.join_edits(a, b);
    let (c, d) = (put(&mut e, 12), put(&mut e, 13));
    e.join_edits(c, d);
    e.group_since(mark);
    assert_eq!(e.history.len(), mark + 1);
    assert!(e.undo_last());
    e.step(&mut ());
    assert!((10..14).all(|x| at(&e, x) == AIR), "one undo takes back all four");
    // a pair joined to the step before it
    let f = put(&mut e, 14);
    let (g, h) = (put(&mut e, 15), put(&mut e, 16));
    e.join_edits(g, h);
    e.join_edits(f, h);
    assert!(e.undo_last());
    e.step(&mut ());
    assert!((14..17).all(|x| at(&e, x) == AIR), "and all three here");
}

#[test]
fn the_same_message_said_again_shows_again() {
    let mut e = valley(false);
    e.input.captured = true;
    e.status = "Not here".into();
    e.frame(&mut (), 0.1);
    assert_eq!(e.message.0, "Not here");
    // shown and faded, it is cleared
    for _ in 0..10 {
        e.frame(&mut (), 0.5);
    }
    assert!(e.status.is_empty() && e.message.0.is_empty());
    // the same refusal a second time is on screen again
    e.status = "Not here".into();
    e.frame(&mut (), 0.1);
    assert_eq!(e.message, ("Not here".to_string(), 0.1));
}

#[test]
fn sculpting_wheel_edits_the_radius_and_still_rotates_plans() {
    let mut e = valley(false);
    e.enable_sculpting();
    e.input.wheel = -1.;
    e.frame(&mut (), 0.);
    assert_eq!(e.sculpt_radius(), 6 * RES);
    e.clipboard = Some(Arc::new(Prefab::new(IVec3::new(8, 3, 4))));
    assert!(e.equip_tool(Tool::Stamp));
    e.input.wheel = 1.;
    e.frame(&mut (), 0.);
    assert_eq!(e.clipboard.as_ref().unwrap().size, IVec3::new(4, 3, 8));
    e.mouse(&mut (), MouseButton::Middle, true);
    assert_eq!(e.tool(), Tool::Sculpt);
}

#[test]
fn old_material_slots_and_tools_cannot_bypass_the_sculpting_pack() {
    let mut e = valley(false);
    let mut d = Expedition::default();
    e.equip_tool(Tool::Paint);
    e.field.pins[2] = Some(Tool::Box);
    e.controls.cube_brush = true;
    let old = e.save(&d);
    e.enable_sculpting();
    e.load(&mut d, &old).unwrap();
    assert_eq!(e.tool(), Tool::Sculpt);
    assert!(!e.controls.cube_brush);
    for i in 0..9 {
        e.select_material(i);
        assert_eq!(e.tool().for_pack(true), e.tool());
    }
    for _ in 0..35 {
        e.next_tool();
        assert_eq!(e.tool().for_pack(true), e.tool());
    }
    e.equip_tool(Tool::Glow);
    let data = e.save(&d);
    e.load(&mut d, &data).unwrap();
    assert_eq!(e.tool(), Tool::Glow);
}

#[test]
fn shift_pulls_the_underface_to_the_floor_from_above() {
    let top = dm(63, 26, 48) + IVec3::new(4, -1, 4);
    let mut world = World::with_chunks(dm(4, 2, 3));
    world.fill_box(IVec3::ZERO, dm(128, 18, 96), ids::DIRT);
    world.fill_box(dm(56, 24, 41), dm(71, 26, 56), ids::DIRT);
    let mut e = Engine::new(world).unwrap();
    e.resume_menu();
    e.enable_sculpting();
    point(&mut e, top);
    e.input.set_key(KeyCode::ShiftLeft, true);
    assert_eq!(e.sculpt_target(false), Some((top.with_y(24 * RES), IVec3::NEG_Y)));
    for _ in 0..3 {
        tap(&mut e, MouseButton::Right);
    }
    for y in 18 * RES..26 * RES {
        assert_eq!(e.site_material(top.with_y(y)), ids::DIRT);
    }
    assert_eq!(e.site_material(top + IVec3::Y), AIR);
}

fn cliff() -> Engine {
    let mut w = World::with_chunks(dm(5, 3, 3));
    w.fill_box(IVec3::ZERO, dm(160, 18, 96), ids::DIRT);
    w.fill_box(dm(0, 18, 0), dm(24, 90, 96), ids::STONE);
    let mut e = Engine::new(w).unwrap();
    e.input.captured = true;
    e.gpu_info.output_size = (1280, 720);
    e.enable_sculpting();
    e
}

// Hold a button while the crosshair glides between the given points.
fn glide(e: &mut Engine, b: MouseButton, eye: Vec3, path: &[(Vec3, usize)]) {
    let mut from = path[0].0;
    e.camera = Camera::look_at(eye, from, 67.);
    e.mouse(&mut (), b, true);
    for &(to, ticks) in path {
        for i in 1..=ticks {
            // (one that rests does so to the last bit)
            let at = if from == to { to } else { from.lerp(to, i as f32 / ticks as f32) };
            e.camera = Camera::look_at(eye, at, 67.);
            e.step(&mut ());
        }
        from = to;
    }
    e.mouse(&mut (), b, false);
    e.step(&mut ());
}

#[test]
fn a_held_beam_bends_down_with_the_crosshair_and_joins_the_ground() {
    let mut e = cliff();
    let eye = dmf(110., 42., 48.5);
    let wall = dmf(24., 55., 48.5);
    let out = dmf(50., 18., 48.5);
    glide(&mut e, MouseButton::Right, eye, &[(wall, 40), (dmf(50., 42., 48.5), 20), (out, 30), (out, 90)]);
    let solid = |x, y| e.site_material(dm(x, y, 48)) == ids::STONE;
    let joined = (34..90).filter(|&x| (18..46).all(|y| (x - 8..=x + 8).any(|x| solid(x, y)))).count();
    assert!(joined > 0, "an unbroken bend from the beam to the ground");
    assert!((24..40).all(|x| (44..66).any(|y| solid(x, y))), "the beam starts at the wall");
    assert!((19..40).any(|y| !solid(28, y)), "open below the beam");
    // Once joined, a resting crosshair adds nothing more.
    let before = e.sim.world.material_counts();
    assert!(e.history.len() > 10);
    while e.undo_last() {
        e.step(&mut ());
    }
    assert_ne!(e.sim.world.material_counts(), before);
    assert_eq!(e.site_material(dm(30, 50, 48)), AIR);
}

#[test]
fn a_joined_beam_rests_until_the_crosshair_moves() {
    let mut e = cliff();
    let eye = dmf(110., 42., 48.5);
    let foot = dmf(50., 18., 48.5);
    let path = [(dmf(24., 50., 48.5), 60), (foot, 50), (foot, 120)];
    glide(&mut e, MouseButton::Right, eye, &path);
    let (a, n) = (e.sim.world.material_counts(), e.history.len());
    let mut e = cliff();
    let mut path = path;
    path[2].1 += 120;
    glide(&mut e, MouseButton::Right, eye, &path);
    assert_eq!((e.sim.world.material_counts(), e.history.len()), (a, n));
}

#[test]
fn a_tunnel_turns_with_the_view() {
    let mut e = cliff();
    let eye = dmf(60., 40., 48.5);
    glide(&mut e, MouseButton::Left, eye, &[(dmf(24., 40., 48.5), 16), (dmf(2., 29., 48.5), 40), (dmf(2., 29., 48.5), 30)]);
    let open = |x: i32, y: i32| e.site_material(dm(x, y, 48)) == AIR;
    assert!(open(22, 39) && open(12, 34), "bored along the look");
    assert!(!open(6, 50) && !open(12, 56));
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: true })));
}

#[test]
fn growth_never_reaches_the_player() {
    let mut e = cliff();
    let eye = dmf(64.5, 36., 48.5);
    let wall = dmf(24., 36., 48.5);
    glide(&mut e, MouseButton::Right, eye, &[(wall, 300)]);
    let near = dm(64, 36, 48);
    for i in 0..9 * 9 * 9 {
        assert_eq!(e.site_material(near + dm(i % 9 - 4, i / 9 % 9 - 4, i / 81 - 4)), AIR);
    }
    assert_eq!(e.site_material(dm(40, 36, 48)), ids::STONE);
}

#[test]
fn missed_world_ticks_do_not_stretch_a_jump_or_repeat_edits() {
    let mut e = valley(false);
    e.enable_sculpting();
    e.walk_from_camera();
    e.step(&mut ());
    let mut reference = e.player.clone().unwrap();
    let tick = e.sim.tick;
    for frame in 0..24 {
        e.input.set_key(KeyCode::Space, frame == 0);
        // one tick given up for good, two that come later
        e.walk_ahead(0, 1);
        e.walk_ahead(2, 0);
        e.walk_ahead(2, 0);
        for _ in 0..3 {
            e.sim.player_step(&mut reference, Vec3::ZERO, frame == 0, DT as f32);
        }
        let pl = e.player.as_ref().unwrap();
        assert_eq!(pl.pos, reference.pos);
        assert_eq!(pl.vel, reference.vel);
        if frame == 1 {
            assert!(!pl.on_ground);
        }
    }
    assert!(reference.on_ground);
    assert_eq!(e.sim.tick, tick);
    assert!(e.history.is_empty());
}

/// A felled tree keeps leaves for minutes and is chopped where it lies, in
/// among them, with the blade across the grain, from above and from its side;
/// the chips it sheds stay on the ground.
#[test]
fn axe_chops_a_felled_log_through_its_leaves_and_chips_stay_up() {
    let mut e = tree_and_axe();
    fell(&mut e);
    let wood = felled_wood(&e);
    let low = wood[wood.len() / 20];
    assert!(e.sim.bodies.iter().any(|b| b.solid_cells().any(|(_, m)| papinvox_core::material::is_foliage(m))), "its leaves are gone");
    let before = e.sim.bodies.iter().map(|b| b.solid).sum::<usize>();
    // from above and from the sides, square to the log as it lies
    let along = (wood[wood.len() - 1] - low).normalize_or(Vec3::X);
    let side = along.cross(Vec3::Y).normalize_or(Vec3::Z);
    let mut reached = 0;
    for eye in [Vec3::Y * 8. + side * 0.3, side * 6. + Vec3::Y, Vec3::Y * 0.5 - side * 5.] {
        e.camera = Camera::look_at(low + eye * S, low, 68.0);
        if e.timber_ahead().is_none() {
            continue;
        }
        reached += 1;
        for _ in 0..6 {
            tap(&mut e, MouseButton::Right);
            for _ in 0..30 {
                e.step(&mut ());
                for b in &e.sim.bodies {
                    assert!(b.com_world().y > 17.0 * S, "a piece sank into the ground: {} at {}", b.solid, b.com_world());
                }
            }
        }
    }
    assert!(reached >= 2, "the blade reached the log from {reached} sides");
    assert!(e.sim.bodies.iter().map(|b| b.solid).sum::<usize>() < before, "the blows cut wood");
}

/// A blow at a felled tree takes a notch round the point it meets. It does
/// not slit the crown or the limbs that lie in the same plane.
#[test]
fn a_blow_at_a_felled_tree_stays_round_the_hit() {
    use papinvox_core::material::is_foliage;
    let mut e = tree_and_axe();
    fell(&mut e);
    let wood = felled_wood(&e);
    let mid = wood[wood.len() / 3];
    let mut blows = 0;
    for eye in [Vec3::new(0.3, 14., 0.2), Vec3::new(0., 2., -12.)] {
        for _ in 0..6 {
            e.camera = Camera::look_at(mid + eye * S, mid, 68.0);
            let Some(hit) = e.timber_ahead().map(|t| t.at) else { break };
            let before = e.sim.bodies.clone();
            tap(&mut e, MouseButton::Right);
            blows += 1;
            let mut leaves = 0;
            for old in &before {
                let new = e.sim.bodies.iter().find(|b| b.id == old.id);
                for (c, m) in old.solid_cells().filter(|&(c, _)| new.is_none_or(|b| b.get(c) == AIR)) {
                    // cells of a piece that broke off live on in a new body, where they were
                    let at = old.to_world(c.as_vec3() + Vec3::splat(0.5));
                    if e.sim.bodies.iter().any(|b| before.iter().all(|o| o.id != b.id) && b.get(b.to_local(at).floor().as_ivec3()) != AIR) {
                        continue;
                    }
                    leaves += usize::from(is_foliage(m));
                    assert!((at - hit).length() <= 12. * S, "blow {blows} took a cell {:.1} cells from the hit: {c}", (at - hit).length());
                }
            }
            assert!(leaves <= 24 * DM3, "a blow took {leaves} leaf cells");
            for _ in 0..30 {
                e.step(&mut ());
            }
        }
    }
    assert!(blows >= 6);
}

/// The axe has no angle to set: the brush keys and the wheel change
/// nothing, and a blow looking steeply down at a standing trunk still cuts
/// it level, across its grain.
#[test]
fn a_blow_cuts_across_the_grain_however_the_axe_is_held() {
    let mut e = tree_and_axe();
    let top = turf(64, 48);
    let status = e.status.clone();
    e.action(&mut (), action::BRUSH_LARGER, true);
    e.action(&mut (), action::BRUSH_LARGER, false);
    assert!(!e.field_wheel(1.0) || e.status == status, "nothing to turn");
    let face = top.as_vec3() + Vec3::new(0.5, 6.5 * S, 0.5);
    e.camera = Camera::look_at(face + dmf(-6.0, 14.0, 0.0), face, 68.0);
    for _ in 0..40 {
        e.step(&mut ());
    }
    let wood = |e: &Engine| -> Vec<IVec3> {
        let (lo, size) = (top - dm(8, 0, 8), dm(16, 30, 16));
        (0..size.element_product())
            .map(|i| lo + IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)))
            .filter(|&p| timber(e.sim.world.material(p)))
            .collect()
    };
    let before = wood(&e);
    tap(&mut e, MouseButton::Right);
    assert!(e.sim.log.iter().any(|c| matches!(c.cmd, Command::Stroke { mode: Stroke::Hew { .. }, .. })), "a blow");
    let after: std::collections::HashSet<IVec3> = wood(&e).into_iter().collect();
    let gone: Vec<IVec3> = before.into_iter().filter(|p| !after.contains(p)).collect();
    assert!(!gone.is_empty(), "the blow cut, looking down steeply");
    let (lo, hi) = gone.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    let size = hi - lo + IVec3::ONE;
    assert!(size.y < size.x.max(size.z), "a level notch, not a groove down the trunk: {size}");
}

/// A sapling planted small is reported, grows through a larger young tree
/// into a grown one, which leaves the undo history, is not counted as
/// harvest and stands on its own trunk.
#[test]
fn a_planted_sapling_grows_into_a_tree() {
    let mut w = World::with_chunks(dm(4, 6, 3));
    w.fill_box(IVec3::ZERO, turf(128, 96), ids::DIRT);
    w.fill_box(turf(0, 0), dm(128, 18, 96), ids::GRASS);
    let mut e = Engine::new(w).unwrap();
    e.input.captured = true;
    e.gpu_info.output_size = (1280, 720);
    let top = turf(64, 48);
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0 * S, 0.02), aim, 68.0);
    e.set_sapling_size(Some(2));
    e.equip_tool(Tool::Grove);
    // a spruce
    tap(&mut e, MouseButton::Right);
    e.step(&mut ());
    let planted = e.take_plantings();
    assert_eq!(planted.len(), 1, "{}", e.status);
    let p = planted[0];
    assert_eq!((p.ground, p.size, p.kind), (top, 2, 1));
    assert!(e.take_plantings().is_empty());
    // what planting it spent
    assert!(e.take_harvest().iter().any(|&(_, n)| n < 0));
    let trunk = |e: &Engine, y: i32| timber(e.sim.world.material(top + IVec3::Y * y * RES));
    assert!(trunk(&e, 1));
    let mut from = Arc::new(young_tree(p.kind, p.size, p.turn));
    let base = p.ground + IVec3::Y;
    let mut at = base - IVec3::new(from.size.x / 2, 0, from.size.z / 2);
    // a size up
    let young = young_tree(p.kind, 8, (p.turn + 1) % 4);
    let next = base - IVec3::new(young.size.x / 2, 0, young.size.z / 2);
    e.grow(p.op_id, at, from.clone(), next, Arc::new(young.clone()));
    e.step(&mut ());
    assert!(e.history.is_empty(), "the planting can no longer be undone");
    assert!(trunk(&e, 8));
    (from, at) = (Arc::new(young), next);
    let solid_before = e.sim.world.content_hash();
    let wood = |e: &Engine| e.sim.world.material_counts().iter().filter(|c| timber(*c.0)).map(|c| *c.1).sum::<u64>();
    let young_wood = wood(&e);
    e.grow_tree(0, at, from, p.kind, 3, base);
    // (it is drawn where nobody waits for it, behind whatever else runs here:
    // the land of all the tests beside this one takes minutes. So long only if
    // it never comes)
    let since = std::time::Instant::now();
    while e.trees_growing() > 0 && since.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        e.step(&mut ());
    }
    assert_eq!(e.trees_growing(), 0, "grown");
    e.step(&mut ());
    assert_ne!(e.sim.world.content_hash(), solid_before);
    assert!(e.take_harvest().iter().all(|&(_, n)| n == 0), "growing is not harvest");
    assert!(trunk(&e, 2) && trunk(&e, 8), "a grown trunk");
    assert!(wood(&e) > 2 * young_wood, "{} > 2 × {young_wood}", wood(&e));
    assert!(e.sim.bodies.is_empty(), "nothing fell");
}

/// Each stroke of a working tool that reaches the land is counted once for
/// the game, and a tired player (`work_pace`) strokes half as often for
/// holding the button or clicking fast.
#[test]
fn strokes_are_counted_and_a_tired_player_works_slower() {
    let strokes = |pace: f32| {
        let mut e = valley(false);
        point(&mut e, turf(63, 48));
        // a path can be laid over and over in the same place
        e.equip_tool(Tool::Trail);
        e.controls.work_pace = pace;
        e.take_effort();
        e.mouse(&mut (), MouseButton::Left, true);
        for _ in 0..240 {
            e.step(&mut ());
        }
        e.mouse(&mut (), MouseButton::Left, false);
        e.step(&mut ());
        let held = e.take_effort().strokes;
        assert_eq!(e.take_effort(), Effort::default(), "taken once");
        for _ in 0..30 {
            tap(&mut e, MouseButton::Left);
        }
        (held, e.take_effort().strokes)
    };
    let (rested, rested_clicks) = strokes(1.0);
    let (tired, tired_clicks) = strokes(2.0);
    assert!(rested >= 18, "a stroke every 12 ticks held: {rested}");
    assert!((rested as f32 / tired as f32 - 2.0).abs() < 0.25, "held: {rested} rested, {tired} tired");
    assert!(tired_clicks <= 30 / 24 + 2 && rested_clicks > tired_clicks, "clicks: {rested_clicks} rested, {tired_clicks} tired");
    // a stroke that reaches nothing is no effort
    let mut e = valley(false);
    e.equip_tool(Tool::Shovel);
    e.camera = Camera::look_at(dmf(64.0, 40.0, 48.0), dmf(64.0, 80.0, 48.1), 67.0);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.take_effort().strokes, 0);
}

/// Several needs stack over the counters, each a row; one gauge or none is
/// what `set_gauge` shows.
#[test]
fn gauges_stack_over_the_counters() {
    let mut e = valley(false);
    let g = |icon, fill| Gauge { icon, fill, color: [1.0; 4], short: false, trend: 0 };
    e.set_gauges(&[g(ids::GLOW, 0.5), g(ids::LEAVES, 1.0), g(ids::BERRY, 0.25)]);
    e.set_tally(&[Tally { icon: ids::LOG, value: 12, short: false }]);
    assert_eq!(e.gauges().len(), 3);
    assert_eq!(e.gauge(), Some(g(ids::GLOW, 0.5)));
    e.ui.begin((1280, 720));
    e.draw_equipment();
    e.set_gauge(None);
    assert!(e.gauges().is_empty() && e.gauge().is_none());
    e.set_gauge(Some(g(ids::BERRY, 1.0)));
    assert_eq!(e.gauges(), [g(ids::BERRY, 1.0)]);
}
