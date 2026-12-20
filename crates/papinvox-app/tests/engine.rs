//! The runtime without a window: built-in controls and game hooks.
//! Runs at 10 cm cells (the whole binary shares one resolution).

use papinvox_app::prelude::*;

/// 8 × 4 × 8 m, a 50 cm stone floor and a 2 m wall on the +X side.
fn floor() -> Engine {
    papinvox_core::set_res(1);
    let mut w = World::with_chunks(IVec3::new(3, 2, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(96, 5, 96), ids::STONE);
    w.fill_box(IVec3::new(70, 5, 0), IVec3::new(72, 25, 96), ids::STONE);
    w.compact_all();
    Engine::new(w).expect("world")
}

#[test]
fn player_starts_on_the_floor_and_walks() {
    let mut e = floor();
    e.walk_at(40.0, 40.0);
    for _ in 0..30 {
        e.step(&mut ());
    }
    let p = e.player.as_ref().expect("walking");
    assert!(p.on_ground);
    assert!((p.pos.y - 5.0).abs() < 0.01, "feet at {}", p.pos.y);
    // face +X and hold W for a second: about 4 m, stopped by the wall at 7 m
    e.camera.yaw = 0.0;
    e.camera.pitch = 0.0;
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let x = e.player.as_ref().unwrap().pos.x;
    assert!(x > 70.0 - 5.0 && x < 70.0, "walked to x = {x}");
    e.key(&mut (), KeyCode::KeyW, false);
    // F flies, F again lands
    e.key(&mut (), KeyCode::KeyF, true);
    assert!(e.player.is_none());
    e.key(&mut (), KeyCode::KeyF, true);
    assert!(e.player.is_some());
}

/// Running and jumping are reported for the game to charge for, and a game
/// can take running away (an exhausted player walks).
#[test]
fn running_and_jumps_are_reported_and_running_can_be_taken_away() {
    let mut e = floor();
    e.walk_at(10.0, 40.0);
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.camera.yaw = 0.0;
    e.camera.pitch = 0.0;
    e.take_effort();
    let run = |e: &mut Engine| {
        let x = e.player.as_ref().unwrap().pos.x;
        e.key(&mut (), KeyCode::KeyW, true);
        e.key(&mut (), KeyCode::ShiftLeft, true);
        for _ in 0..30 {
            e.step(&mut ());
        }
        e.key(&mut (), KeyCode::KeyW, false);
        e.key(&mut (), KeyCode::ShiftLeft, false);
        for _ in 0..20 {
            e.step(&mut ());
        }
        e.player.as_ref().unwrap().pos.x - x
    };
    let fast = run(&mut e);
    let effort = e.take_effort();
    assert!((effort.run_s - 0.5).abs() < 0.02, "{effort:?}");
    assert_eq!(effort.jumps, 0);
    e.controls.run_factor = 1.0;
    let slow = run(&mut e);
    assert!(fast > 1.4 * slow, "ran {fast}, walked {slow} cells");
    assert_eq!(e.take_effort().run_s, 0.0, "walking is not running");
    e.key(&mut (), KeyCode::Space, true);
    for _ in 0..3 {
        e.step(&mut ());
    }
    e.key(&mut (), KeyCode::Space, false);
    for _ in 0..60 {
        e.step(&mut ());
    }
    assert_eq!(e.take_effort().jumps, 1);
}

/// Swimming goes at [`Controls::swim_speed`], held Shift or not, and a
/// game can set it.
#[test]
fn swimming_keeps_its_own_speed() {
    papinvox_core::set_res(1);
    let mut w = World::with_chunks(IVec3::new(3, 2, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(96, 5, 96), ids::STONE);
    w.fill_box(IVec3::new(0, 5, 0), IVec3::new(96, 30, 96), ids::WATER);
    w.compact_all();
    let mut e = Engine::new(w).expect("world");
    let swim = |e: &mut Engine, run: bool| {
        e.walk_at(10.0, 48.0);
        e.camera.yaw = 0.0;
        e.camera.pitch = 0.0;
        e.key(&mut (), KeyCode::KeyW, true);
        e.key(&mut (), KeyCode::ShiftLeft, run);
        for _ in 0..30 {
            e.step(&mut ());
        }
        let x = e.player.as_ref().unwrap().pos.x;
        for _ in 0..60 {
            e.step(&mut ());
        }
        assert!(e.player.as_ref().unwrap().swimming);
        e.key(&mut (), KeyCode::KeyW, false);
        e.key(&mut (), KeyCode::ShiftLeft, false);
        (e.player.as_ref().unwrap().pos.x - x) / Engine::cells_per_metre()
    };
    let plain = swim(&mut e, false);
    assert!((plain - 2.4).abs() < 0.1, "swam {plain} m in a second");
    let running = swim(&mut e, true);
    assert!((running - plain).abs() < 0.05, "Shift: {running} m, plain {plain} m");
    assert_eq!(e.take_effort().run_s, 0.0, "swimming is not running");
    e.controls.swim_speed = 2.0;
    let slower = swim(&mut e, false);
    assert!((slower - 2.0).abs() < 0.1, "swam {slower} m in a second");
}

/// Pick up asks the game first: it can take what is aimed at itself (a
/// berry, a herb); otherwise the engine tries to lift it.
#[test]
fn pick_up_lets_the_game_take_a_cell_first() {
    #[derive(Default)]
    struct Forager {
        take: bool,
        reached: Vec<(IVec3, MaterialId)>,
    }
    impl Game for Forager {
        fn reach(&mut self, _: &mut Engine, at: IVec3, material: MaterialId) -> bool {
            self.reached.push((at, material));
            self.take
        }
    }
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    let mut game = Forager { take: true, ..Default::default() };
    e.key(&mut game, KeyCode::KeyE, true);
    e.key(&mut game, KeyCode::KeyE, false);
    assert_eq!(game.reached, [(IVec3::new(40, 4, 40), ids::STONE)]);
    assert!(e.status.is_empty(), "the engine left it to the game: {}", e.status);
    game.take = false;
    e.key(&mut game, KeyCode::KeyE, true);
    assert_eq!(game.reached.len(), 2);
    assert!(!e.status.is_empty(), "the engine tried to lift the floor");
    // out of reach the game is not asked
    e.camera = Camera::look_at(Vec3::new(40.5, 60.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.key(&mut game, KeyCode::KeyE, true);
    assert_eq!(game.reached.len(), 2);
}

/// A game takes what the player picked: a whole mushroom, berries off a
/// bush (the leaves stay). Neither is an undo step, and the cells count in
/// the harvest like any other.
#[test]
fn a_game_takes_a_mushroom_and_berries_off_a_bush() {
    let mut e = floor();
    e.edit(EditShape::Box { min: IVec3::new(20, 5, 20), max: IVec3::new(21, 7, 21) }, ids::MUSHROOM_STEM);
    e.edit(EditShape::Box { min: IVec3::new(19, 7, 19), max: IVec3::new(22, 8, 22) }, ids::MUSHROOM_CAP);
    e.edit(EditShape::Sphere { center: IVec3::new(50, 9, 50), radius: 3.0 }, ids::LEAVES);
    for p in [IVec3::new(50, 12, 50), IVec3::new(53, 9, 50), IVec3::new(50, 9, 47)] {
        e.edit(EditShape::Cell(p), ids::BERRY);
    }
    e.step(&mut ());
    e.take_harvest();
    let undo_steps = e.history.len();
    let cells = e.take_object(IVec3::new(20, 7, 20)).expect("a mushroom");
    assert_eq!(cells.len(), 2 + 9);
    assert_eq!(e.swap_cells(EditShape::Sphere { center: IVec3::new(50, 9, 50), radius: 4.0 }, ids::BERRY, ids::LEAVES), 3);
    assert_eq!(e.swap_cells(EditShape::Cell(IVec3::new(50, 9, 50)), ids::LEAVES, AIR), 0, "only into something solid");
    e.step(&mut ());
    assert_eq!(e.history.len(), undo_steps, "no undo steps");
    assert_eq!(e.sim.world.material(IVec3::new(20, 6, 20)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(50, 12, 50)), ids::LEAVES);
    assert_eq!(e.sim.world.material(IVec3::new(50, 9, 50)), ids::LEAVES);
    let harvest = e.take_harvest();
    assert!(harvest.contains(&(ids::MUSHROOM_CAP, 9)) && harvest.contains(&(ids::BERRY, 3)) && harvest.contains(&(ids::LEAVES, -3)), "{harvest:?}");
    assert!(e.take_object(IVec3::new(40, 4, 40)).is_err(), "the floor is no object");
}

/// A stone launched flies off at the speed asked, lands, and can be taken
/// out of the world again whole.
#[test]
fn a_launched_stone_flies_and_can_be_taken_back() {
    let mut e = floor();
    let cells = [(IVec3::new(20, 20, 40), ids::STONE)];
    let dir = Vec3::new(1.0, 0.3, 0.0).normalize();
    let id = e.launch(&cells, dir, 6.0);
    for _ in 0..3 {
        e.step(&mut ());
    }
    let b = e.sim.bodies.iter().find(|b| b.id == id).expect("in flight");
    let speed = b.linvel.length(); // m/s
    assert!((5.0..6.5).contains(&speed) && b.linvel.normalize().dot(dir) > 0.9, "{speed} m/s, {:?}", b.linvel);
    for _ in 0..240 {
        e.step(&mut ());
    }
    let b = e.sim.bodies.iter().find(|b| b.id == id).unwrap();
    assert!(b.com_world().x > 30.0 && b.com_world().y < 8.0, "landed at {:?}", b.com_world());
    assert_eq!(e.remove_body(id), Some(vec![(ids::STONE, 1)]));
    assert!(e.remove_body(id).is_none());
    for _ in 0..3 {
        e.step(&mut ());
    }
    assert!(e.sim.bodies.is_empty());
}

#[test]
fn edits_and_bodies_go_through_the_simulation() {
    let mut e = floor();
    let op = e.edit(EditShape::Box { min: IVec3::new(10, 5, 10), max: IVec3::new(12, 8, 12) }, ids::BRICK);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(11, 7, 11)), ids::BRICK);
    assert!(!e.take_uploads().is_empty(), "the GPU mirror follows");
    e.undo(op);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(11, 7, 11)), AIR);
    let cells: Vec<(IVec3, MaterialId)> = (0..3).flat_map(|y| (0..3).map(move |x| (IVec3::new(30 + x, 30 + y, 30), ids::PLANKS))).collect();
    let id = e.spawn_body(&cells);
    for _ in 0..120 {
        e.step(&mut ());
    }
    let b = e.sim.bodies.iter().find(|b| b.id == id).expect("body");
    assert!(b.world_aabb().0.y < 7.0, "fell to the floor: {}", b.world_aabb().0.y);
}

#[test]
fn flight_crosses_the_old_limit_and_shift_accelerates() {
    let mut e = floor();
    let start = Vec3::new(e.size().x as f32 + 199.0, 35.0, 0.0);
    e.camera = Camera::look_at(start, start + Vec3::X, 70.0);
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let cruise = (e.camera.pos.x - start.x) / Engine::cells_per_metre();
    assert!((cruise - 14.0).abs() < 0.01);
    let x = e.camera.pos.x;
    e.key(&mut (), KeyCode::ShiftLeft, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let fast = (e.camera.pos.x - x) / Engine::cells_per_metre();
    assert!((fast - e.controls.fly_fast_speed).abs() < 0.01 && fast > cruise, "{fast} m/s");
}

#[test]
fn walking_crosses_the_landscape_edge_and_returns() {
    papinvox_core::set_res(1);
    let params = GenParams { chunks: IVec3::new(2, 8, 10), trees: false, bridge: false, ..Default::default() };
    let mut e = Engine::generate(params);
    e.walk_at(5.0, 22.0);
    e.camera.yaw = 0.0;
    e.key(&mut (), KeyCode::KeyS, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let pl = e.player.as_ref().unwrap();
    assert!(pl.pos.x < -15.0 && pl.on_ground, "exterior feet at {:?}", pl.pos);
    // the land past the edge is in the world round the walker
    assert!(e.sim.world.is_loaded(pl.pos.floor().as_ivec3()));
    e.key(&mut (), KeyCode::KeyS, false);
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..90 {
        e.step(&mut ());
    }
    assert!(e.player.as_ref().unwrap().pos.x > 8.0);
}

#[test]
fn the_builtin_controls_dig_where_the_crosshair_is() {
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.controls.brush = 0;
    let hit = e.pick(16.0).expect("floor below");
    assert_eq!(hit.cell, IVec3::new(40, 4, 40));
    // not captured: a click only takes the cursor in the window, here nothing happens
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(hit.cell), ids::STONE);
    e.input.captured = true;
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(hit.cell), AIR);
    // Escape lets go of the cursor
    e.key(&mut (), KeyCode::Escape, true);
    assert!(!e.input.captured);
}

/// The Mark a box tool takes two corners (left and right click); Copy puts
/// the box on the clipboard, ] turns it and a click with the Stamp tool
/// places it on the surface under the crosshair; Ctrl+Z takes it back.
#[test]
fn the_builtin_controls_copy_turn_and_paste() {
    use papinvox_app::{BoxOp, Tool};
    let mut e = floor();
    e.edit(EditShape::Box { min: IVec3::new(10, 5, 10), max: IVec3::new(13, 6, 11) }, ids::BRICK);
    e.edit(EditShape::Cell(IVec3::new(10, 6, 10)), ids::LOG);
    e.step(&mut ()); // the crosshair picks from the GPU mirror, updated in a step
    e.history.clear();
    e.input.captured = true;
    let aim = |e: &mut Engine, x: f32, z: f32| e.camera = Camera::look_at(Vec3::new(x, 20.0, z), Vec3::new(x, 0.0, z + 0.1), 70.0);
    assert!(e.equip_tool(Tool::Select));
    aim(&mut e, 10.5, 10.5);
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    aim(&mut e, 12.5, 10.5);
    e.mouse(&mut (), MouseButton::Right, true);
    e.mouse(&mut (), MouseButton::Right, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(12, 4, 10)), ids::STONE, "marking does not dig");
    // the selection runs from the log's top down to the brick row
    e.selection[1] = Some(IVec3::new(12, 5, 10));
    // Ctrl+C no longer copies: Ctrl is crouch
    e.key(&mut (), KeyCode::ControlLeft, true);
    e.key(&mut (), KeyCode::KeyC, true);
    e.key(&mut (), KeyCode::KeyC, false);
    e.key(&mut (), KeyCode::ControlLeft, false);
    assert!(e.clipboard.is_none());
    assert!(e.box_op(BoxOp::Copy));
    let p = e.clipboard.clone().expect("copied");
    assert_eq!(p.size, IVec3::new(3, 2, 1));
    assert!(e.equip_tool(Tool::Stamp));
    e.key(&mut (), KeyCode::BracketRight, true);
    e.key(&mut (), KeyCode::BracketRight, false);
    assert_eq!(e.clipboard.as_ref().unwrap().size, IVec3::new(1, 2, 3));
    aim(&mut e, 40.5, 40.5);
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    e.step(&mut ());
    // turned a quarter: the row runs along z, centred on (40, 40), on the floor
    assert_eq!(e.sim.world.material(IVec3::new(40, 5, 39)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(40, 5, 41)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(40, 6, 41)), ids::LOG);
    e.key(&mut (), KeyCode::ControlLeft, true);
    e.key(&mut (), KeyCode::KeyZ, true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 5, 39)), AIR);
}

/// Holding Ctrl (crouch) does not turn a click into anything else: the
/// tool in hand digs as it does standing.
#[test]
fn a_crouching_player_still_digs() {
    let mut e = floor();
    e.step(&mut ());
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(30.5, 20.0, 30.5), Vec3::new(30.5, 0.0, 30.6), 70.0);
    e.key(&mut (), KeyCode::ControlLeft, true);
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    e.step(&mut ());
    assert_eq!(e.selection, [None, None], "no box corner is marked");
    assert_eq!(e.sim.world.material(IVec3::new(30, 4, 30)), AIR, "the click dug");
}

/// Ctrl+F sets fire to the planks under the crosshair: they glow as embers
/// and, a while later, are gone; F alone still switches to flying.
#[test]
fn ctrl_f_sets_fire_to_planks() {
    let mut e = floor();
    e.edit(EditShape::Box { min: IVec3::new(38, 5, 38), max: IVec3::new(43, 6, 43) }, ids::PLANKS);
    e.step(&mut ());
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.key(&mut (), KeyCode::ControlLeft, true);
    let walking = e.player.is_some();
    e.key(&mut (), KeyCode::KeyF, true);
    assert_eq!(e.player.is_some(), walking, "Ctrl+F does not switch to flying");
    e.key(&mut (), KeyCode::ControlLeft, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 5, 40)), ids::EMBER);
    for _ in 0..60 * 30 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.world.material(IVec3::new(40, 5, 40)), AIR, "burnt away");
    assert!(e.sim.fire.is_empty());
}

#[test]
fn tools_place_flush_and_spray_from_the_player() {
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.controls.cube_brush = true;
    e.controls.brush = 2;
    e.controls.materials = vec![ids::PLANKS, ids::WATER];
    e.use_tool(false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 4, 40)), ids::STONE);
    for y in 5..10 {
        assert_eq!(e.sim.world.material(IVec3::new(40, y, 40)), ids::PLANKS);
    }
    e.key(&mut (), KeyCode::Digit0, true);
    e.step(&mut ());
    assert!(!e.sim.fire.is_empty());

    // Fire a jet at a wall. It must travel through the air and land in
    // front of the wall, including when loaded between launch and impact.
    e.controls.selected = 1;
    e.camera = Camera::look_at(Vec3::new(61.5, 14.0, 40.5), Vec3::new(71.5, 15.0, 40.5), 70.0);
    e.use_tool(false);
    e.step(&mut ());
    assert_eq!(e.sim.water.flights.len(), 1);
    let f = e.sim.water.flights[0];
    assert_eq!(f.from, e.camera.pos);
    assert!(f.to.x < papinvox_core::water::wcell(IVec3::new(70, 0, 0)).x);
    assert_eq!(e.sim.water.airborne(), i64::from(f.units));
    let params = GenParams { chunks: IVec3::new(3, 2, 3), scene: papinvox_core::gen::Scene::Stored, ..Default::default() };
    let bytes = papinvox_core::save::write_checkpoint(&e.sim, &params);
    let (mut loaded, _) = papinvox_core::save::read_checkpoint(&bytes).unwrap();
    // (it comes back off the wall and falls: until all of it is down)
    while e.sim.tick <= f.land || (e.sim.water.airborne() > 0 && e.sim.tick < f.land + 150) {
        e.step(&mut ());
        loaded.step();
    }
    assert_eq!(e.sim.water.airborne(), 0);
    assert_eq!(e.sim.water.total, i64::from(f.units));
    assert!(e.sim.water.balanced());
    assert_eq!(e.sim.water.state_hash(), loaded.water.state_hash());

    // A shot out of the loaded world still has a visible flight and leaves
    // the water balance when it expires, without accumulating at the edge.
    e.camera = Camera::look_at(Vec3::new(1.5, 16.0, 40.5), Vec3::new(-3.0, 17.0, 40.5), 70.0);
    e.use_tool(false);
    e.step(&mut ());
    let outbound = e.sim.water.flights[0];
    assert_eq!(e.sim.water.airborne(), i64::from(outbound.units));
    while e.sim.tick <= outbound.land {
        e.step(&mut ());
    }
    assert_eq!(e.sim.water.airborne(), 0);
    assert_eq!(e.sim.water.sinks, i64::from(outbound.units));
    assert!(e.sim.water.balanced());
}

#[test]
fn pump_aims_at_the_floor_then_at_the_rising_surface_and_survives_a_save() {
    let mut e = floor();
    // A 1.2 m square well. On open ground the first pulse spreads
    // across a single layer, leaving the surface in the floor voxel.
    for a in [32, 46] {
        for (lo, hi) in [(IVec3::new(a, 5, 32), IVec3::new(a + 2, 26, 48)), (IVec3::new(32, 5, a), IVec3::new(48, 26, a + 2))] {
            e.edit(EditShape::Box { min: lo, max: hi }, ids::STONE);
        }
    }
    e.step(&mut ());
    e.camera = Camera::look_at(Vec3::new(40.5, 35.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.equip_water();
    e.input.captured = true;
    let pump = |e: &mut Engine| {
        e.mouse(&mut (), MouseButton::Right, true);
        e.mouse(&mut (), MouseButton::Right, false);
        e.step(&mut ());
        e.sim.pumped[0]
    };
    let (bottom, drain, first) = pump(&mut e);
    assert!(!drain && first > 0);
    assert_eq!(bottom.y, 5);
    let (surface, _, second) = pump(&mut e);
    assert!(surface.y > bottom.y);
    assert_eq!(e.sim.water.total, first + second);
    let params = GenParams { chunks: IVec3::new(3, 2, 3), scene: papinvox_core::gen::Scene::Stored, ..Default::default() };
    let data = papinvox_core::save::write_checkpoint(&e.sim, &params);
    let (loaded, _) = papinvox_core::save::read_checkpoint(&data).unwrap();
    assert_eq!(loaded.water.state_hash(), e.sim.water.state_hash());
    e.key(&mut (), KeyCode::ShiftLeft, true);
    let (_, drain, taken) = pump(&mut e);
    assert!(drain && taken > 0);
    assert_eq!(e.sim.water.total, first + second - taken);
    assert!(e.sim.water.balanced());
}

#[test]
fn blast_hits_the_floating_build_before_the_ground_and_emits_wood() {
    let mut e = floor();
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(40.5, 35.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    let deck: Vec<_> = (34..47).flat_map(|x| (34..47).map(move |z| (IVec3::new(x, 20, z), ids::PLANKS))).collect();
    e.spawn_body(&deck);
    e.controls.blast_m = 0.5;
    e.key(&mut (), KeyCode::Backspace, true);
    e.step(&mut ());
    assert!(e.sim.counters.body_cells_dug > 0);
    assert!(e.sim.crumbs.iter().any(|c| c.material == ids::PLANKS));
    assert_eq!(e.sim.world.material(IVec3::new(40, 4, 40)), ids::STONE);
    e.effects.update(&mut e.sim);
    assert!(e.effects.emitters.iter().any(|v| v.material == ids::PLANKS));
}

/// Backspace sets off a blast where the crosshair is.
#[test]
fn the_blast_key_blasts_a_crater() {
    let mut e = floor();
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.controls.blast_m = 0.5;
    e.key(&mut (), KeyCode::Backspace, true);
    e.key(&mut (), KeyCode::Backspace, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 4, 40)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(40, 0, 40)), ids::STONE, "stone holds beyond half the radius");
    assert_eq!(e.history.len(), 1);
}

#[test]
fn held_edit_repeats_on_the_loaded_clock() {
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 20.0, 40.5), Vec3::new(40.5, 0.0, 40.6), 70.0);
    e.controls.brush = 0;
    e.input.captured = true;
    let hit = e.pick(16.0).unwrap().cell;
    let saved = e.save(&());
    for _ in 0..60 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Left, true);
    e.load(&mut (), &saved).unwrap();
    for _ in 0..8 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.world.material(hit), ids::STONE);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(hit), AIR);
}

/// The tests that draw take turns on the GPU: with several of them
/// rendering at once in this process, the Windows driver crashed the test
/// binary now and then (access violation, about 1 run in 15; never with
/// the drawing tests left out).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_turn() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// Call it holding [`gpu_turn`], and keep the turn while the renderer lives.
fn render_test_world(world: World, size: (u32, u32)) -> Option<papinvox_app::Offscreen> {
    let mut engine = Engine::new(world).unwrap();
    match papinvox_app::Offscreen::new(&mut engine, size, &papinvox_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => Some(off),
        Err(e) if e == "no GPU adapter" => {
            eprintln!("render test skipped: {e}");
            None
        }
        Err(e) => panic!("offscreen renderer: {e}"),
    }
}

fn capture_view(off: &mut papinvox_app::Offscreen, camera: &Camera, sun_dir: Vec3, grass: bool, shadows: bool) -> Vec<u8> {
    let view = off.texture().create_view(&Default::default());
    let s = papinvox_render::FrameSettings {
        grass,
        shadows,
        sun_dir: sun_dir.normalize(),
        clouds: 0.0,
        taa: false,
        bloom: false,
        shafts: false,
        sway: 0.0,
        ..Default::default()
    };
    let (w, h) = off.gfx.size;
    off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, camera, w as f32 / h as f32, &s, 0);
    off.read_rgba()
}

#[test]
fn body_depth_limits_the_land_without_hiding_a_nearer_wall() {
    use papinvox_core::{body::VoxelBody, glam::Quat};
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(8, 8, 36), IVec3::new(56, 56, 38), ids::STONE);
    let mut e = Engine::new(world).unwrap();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (64, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("offscreen renderer: {err}"),
    };
    let cells: Vec<_> = (0..256).map(|i| (IVec3::new(i % 16, i / 16, 0), ids::GLOW)).collect();
    let body = VoxelBody::from_local(1, IVec3::new(16, 16, 1), &cells, Vec3::ZERO, Quat::IDENTITY);
    let upload = e.grid_mut().set_bodies(&[body]).unwrap();
    let g = &mut off.gfx;
    g.renderer.apply_upload(&g.device, &g.queue, e.grid(), &upload);
    let camera = Camera::look_at(Vec3::new(32., 32., 4.), Vec3::new(32., 32., 36.), 55.);
    let mut sample = |z| {
        let g = &mut off.gfx;
        g.renderer.set_body_poses(&g.device, &g.queue, e.grid(), &[(Vec3::new(24., 24., z), Quat::IDENTITY)]);
        let pixels = capture_view(&mut off, &camera, Vec3::new(0., 1., -1.), false, false);
        let i = (35 * 64 + 35) * 4;
        pixels[i..i + 3].to_vec()
    };
    let wall = sample(48.);
    assert_ne!(sample(16.), wall);
    assert_eq!(sample(36.), wall, "the wall wins a tie");
    assert_eq!(sample(40.), wall);
}

#[test]
fn air_separates_distant_silhouettes_from_near_ones() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::ZERO, IVec3::new(32, 64, 2), ids::CHAR);
    world.fill_box(IVec3::new(32, 0, 0), IVec3::new(64, 64, 2), ids::SNOW);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (64, 64)) else { return };
    let mut samples = |distance: f32| {
        let eye = Vec3::new(32.0, 32.0, -distance);
        // Frame the same two faces at both distances.
        let fov = 2.0 * (26.0 / distance).atan().to_degrees();
        let camera = Camera::look_at(eye, eye + Vec3::Z, fov);
        let image = capture_view(&mut off, &camera, Vec3::new(0.1, 0.8, -0.6), false, false);
        let region = |x: usize| {
            let mut sum = Vec3::ZERO;
            for y in 24..40 {
                for dx in 0..8 {
                    let i = 4 * (x + dx + 64 * y);
                    sum += Vec3::new(image[i] as f32, image[i + 1] as f32, image[i + 2] as f32);
                }
            }
            sum / 128.0
        };
        let (a, b) = (region(12), region(44));
        if a.y < b.y {
            (a, b)
        } else {
            (b, a)
        }
    };
    let (dark, light) = samples(55.0);
    let (far_dark, far_light) = samples(10_000.0);
    assert!(far_dark.z > dark.z + 20.0 && far_dark.z > far_dark.x);
    assert!(far_light.y - far_dark.y < 0.75 * (light.y - dark.y));
}

#[test]
fn highlighted_floor_cells_are_the_cells_removed_by_the_equipped_brush() {
    let size = (128, 128);
    let mut initial = floor();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut initial, size, &Default::default()) {
        Ok(off) => off,
        Err(e) if e == "no GPU adapter" => return,
        Err(e) => panic!("offscreen renderer: {e}"),
    };
    let view = off.texture().create_view(&Default::default());
    for cube in [false, true] {
        let mut e = floor();
        e.controls.movement = false;
        e.controls.brush = 4;
        e.controls.cube_brush = cube;
        e.input.captured = true;
        e.camera = Camera::look_at(Vec3::new(40.5, 29.0, 40.0), Vec3::new(40.5, 5.0, 40.5), 55.0);
        e.frame(&mut (), 0.0);
        let mut settings = papinvox_render::FrameSettings {
            selected: e.settings.selected,
            brush_radius: e.settings.brush_radius,
            cube_brush: e.settings.cube_brush,
            crosshair: false,
            shadows: false,
            ao: false,
            grass: false,
            clouds: 0.0,
            shafts: false,
            bloom: false,
            far_filter: false,
            taa: false,
            ..Default::default()
        };
        let mut draw = |settings: &papinvox_render::FrameSettings| {
            off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &e.camera, 1.0, settings, 0);
            off.read_rgba()
        };
        let preview = draw(&settings);
        settings.selected = None;
        let ground = draw(&settings);
        e.mouse(&mut (), MouseButton::Left, true);
        e.step(&mut ());
        let (forward, right, up) = e.camera.basis();
        for z in 34..=46 {
            for x in 34..=46 {
                let q = Vec3::new(x as f32 + 0.5, 5.0, z as f32 + 0.5) - e.camera.pos;
                let half = q.dot(forward) * (e.camera.fov_y * 0.5).tan();
                let px = ((1.0 + q.dot(right) / half) * 64.0) as usize;
                let py = ((1.0 - q.dot(up) / half) * 64.0) as usize;
                let i = 4 * (py * 128 + px);
                let highlighted = preview[i..i + 3] != ground[i..i + 3];
                let removed = e.sim.world.material(IVec3::new(x, 4, z)) == AIR;
                assert_eq!(highlighted, removed, "cube={cube}, floor cell ({x}, {z})");
            }
        }
    }
}

#[test]
fn an_exterior_crown_occludes_the_fine_world_behind_it() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    papinvox_core::set_res(1);
    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::new(-32, 0, 0), dims: IVec3::splat(64), shift: 1 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    off.gfx.renderer.set_lod(&off.gfx.device, &off.gfx.queue, Some(&Lod { levels: vec![Level { spec, world, grid }] }));
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    for lod in [false, true] {
        let settings = papinvox_render::FrameSettings {
            lod,
            debug_mode: 4,
            crosshair: false,
            grass: false,
            bloom: false,
            shadows: false,
            ao: false,
            clouds: 0.0,
            shafts: false,
            taa: false,
            ..Default::default()
        };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, 0);
        let pixels = off.read_rgba();
        for y in 30..66 {
            for x in 30..66 {
                let i = 4 * (x + 96 * y);
                let (r, g) = (pixels[i], pixels[i + 1]);
                assert_eq!(g > r, lod, "pixel ({x},{y}), LOD={lod}: {r} red, {g} green");
            }
        }
    }
}

#[test]
fn the_near_land_is_drawn_past_the_grid_and_swapped_whole() {
    use papinvox_core::lod::{Level, LevelSpec};
    use papinvox_core::raycast::GpuGrid;

    papinvox_core::set_res(1);
    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    // the far land in fine cells, past the grid's low x side
    let spec = LevelSpec { origin: IVec3::new(-64, 0, 0), dims: IVec3::splat(64), shift: 0 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 64, 64), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    let near = Level { spec, world, grid };
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    let settings = papinvox_render::FrameSettings {
        debug_mode: 4,
        crosshair: false,
        grass: false,
        bloom: false,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        taa: false,
        ..Default::default()
    };
    let green = |off: &mut papinvox_app::Offscreen, lod: bool| {
        let settings = papinvox_render::FrameSettings { lod, ..settings.clone() };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, 0);
        let pixels = off.read_rgba();
        let i = 4 * (48 + 96 * 48);
        pixels[i + 1] > pixels[i]
    };
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.stage_near(device, Some(&near));
    // half sent: the grid behind it still shows
    assert!(off.gfx.renderer.upload_near(device, queue, &near, 64));
    assert!(!green(&mut off, true), "near land drawn before it was all sent");
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    while off.gfx.renderer.upload_near(device, queue, &near, 64) {}
    assert!(green(&mut off, true), "the near land hides the grid behind it");
    assert!(!green(&mut off, false), "with the levels off only the grid is drawn");
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.set_near(device, queue, None);
    assert!(!green(&mut off, true), "dropped");
}

#[test]
fn staged_levels_appear_only_once_fully_sent() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    papinvox_core::set_res(1);
    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::new(-32, 0, 0), dims: IVec3::splat(64), shift: 1 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    let lod = Lod { levels: vec![Level { spec, world, grid }] };
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    let settings = papinvox_render::FrameSettings {
        lod: true,
        debug_mode: 4,
        crosshair: false,
        grass: false,
        bloom: false,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        taa: false,
        ..Default::default()
    };
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.set_lod(device, queue, None);
    off.gfx.renderer.stage_lod(device, &lod);
    let mut slices = 0;
    // a few words a frame: the crown must not show half sent
    while off.gfx.renderer.upload_lod(device, queue, &lod, 16) {
        slices += 1;
        if slices % 8 == 1 {
            off.gfx.renderer.render(device, queue, &view, &cam, 1.0, &settings, 0);
            let pixels = off.read_rgba();
            let i = 4 * (48 + 96 * 48);
            assert!(pixels[i] > pixels[i + 1], "levels drawn after {slices} slices");
        }
    }
    assert!(slices > 2, "{slices} slices");
    off.gfx.renderer.render(device, queue, &view, &cam, 1.0, &settings, 0);
    let pixels = off.read_rgba();
    for y in 30..66 {
        for x in 30..66 {
            let i = 4 * (x + 96 * y);
            assert!(pixels[i + 1] > pixels[i], "pixel ({x},{y}) not from the sent levels");
        }
    }
}

#[test]
fn moving_past_a_crown_does_not_change_level_from_frame_noise() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    papinvox_core::set_res(1);
    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::new(4, 2, 2));
    fine.fill_box(IVec3::new(68, 0, 0), IVec3::new(70, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::ZERO, dims: IVec3::splat(64), shift: 1 };
    // Distinct colours expose any switch in the middle of a flat surface.
    let mut world = World::new();
    world.fill_box(IVec3::new(34, 0, 0), IVec3::new(35, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, IVec3::ZERO, spec.dims / 8);
    let view = off.texture().create_view(&Default::default());
    off.gfx.renderer.set_lod(&off.gfx.device, &off.gfx.queue, Some(&Lod { levels: vec![Level { spec, world, grid }] }));
    let settings = papinvox_render::FrameSettings {
        taa: true,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        grass: false,
        bloom: false,
        crosshair: false,
        sway: 0.0,
        ..Default::default()
    };
    for frame in 0..16 {
        let eye = Vec3::new(4.0, 32.0, 31.0 + frame as f32 * 0.12);
        let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
        // Inspect each jittered sample without mixing in the previous one.
        off.gfx.renderer.reset_history();
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, frame);
        let pixels = off.read_rgba();
        for y in 42..54 {
            for x in 42..54 {
                let i = 4 * (96 * y + x);
                assert!(pixels[i] > pixels[i + 1], "coarse crown flashed at ({x},{y}) on frame {frame}");
            }
        }
    }
}

#[test]
fn stationary_taa_preserves_pixel_wide_detail_across_a_render_scale_change() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 2, 2));
    for x in 0..128 {
        let material = if x % 2 == 0 { ids::SAND } else { ids::BARK_PINE };
        world.fill_box(IVec3::new(x, 0, 32), IVec3::new(x + 1, 64, 33), material);
    }
    let size = (160, 96);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let camera = Camera::look_at(Vec3::new(64.0, 32.0, -16.0), Vec3::new(64.0, 32.0, 32.0), 90.0);
    let view = off.texture().create_view(&Default::default());
    let mut settings = papinvox_render::FrameSettings {
        shadows: false,
        ao: false,
        grass: false,
        clouds: 0.0,
        shafts: false,
        bloom: false,
        far_filter: false,
        taa: false,
        ..Default::default()
    };
    // At this distance each column projects to exactly one output pixel.
    let contrast = |off: &papinvox_app::Offscreen| {
        let image = off.read_rgba();
        let mut sum = 0u32;
        for y in 32..64 {
            for x in 32..63 {
                let i = (y * size.0 as usize + x) * 4;
                sum += u32::from(image[i].abs_diff(image[i + 4]));
            }
        }
        sum as f32 / (32.0 * 31.0)
    };
    let draw = |off: &mut papinvox_app::Offscreen, settings: &papinvox_render::FrameSettings, frame| {
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, size.0 as f32 / size.1 as f32, settings, frame);
    };
    draw(&mut off, &settings, 0);
    let reference = contrast(&off);
    settings.taa = true;
    for frame in 0..24 {
        draw(&mut off, &settings, frame);
    }
    let native = contrast(&off);
    off.gfx.renderer.render_scale = 0.75;
    off.gfx.renderer.resize(&off.gfx.device, size);
    draw(&mut off, &settings, 24);
    let scaled = contrast(&off);
    eprintln!("pixel-wide stripe contrast: reference {reference:.1}, native TAA {native:.1}, first scaled frame {scaled:.1}");
    assert!(reference > 30.0 && native > 0.85 * reference);
    assert!(scaled > 0.65 * reference);
}

#[test]
fn sun_shafts_hold_still_without_temporal_accumulation() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 2, 5));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 4, 160), ids::SAND);
    for x in (0..128).step_by(12) {
        world.fill_box(IVec3::new(x, 25, 24), IVec3::new(x + 5, 27, 112), ids::PLANKS);
    }
    let size = (128, 80);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let camera = Camera::look_at(Vec3::new(64.0, 14.0, 12.0), Vec3::new(64.0, 10.0, 120.0), 60.0);
    let view = off.texture().create_view(&Default::default());
    let capture = |off: &mut papinvox_app::Offscreen, frame, shafts| {
        let s = papinvox_render::FrameSettings {
            sun_dir: Vec3::new(0.16, 0.26, 1.0).normalize(),
            shadows: true,
            shafts,
            grass: false,
            clouds: 0.0,
            taa: false,
            bloom: false,
            ..Default::default()
        };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, size.0 as f32 / size.1 as f32, &s, frame);
        off.read_rgba()
    };
    let first = capture(&mut off, 0, true);
    let next = capture(&mut off, 1, true);
    let clear = capture(&mut off, 1, false);
    let changed_pixels = |image: &[u8]| first.chunks_exact(4).zip(image.chunks_exact(4)).filter(|(a, b)| a != b).count();
    let flicker = changed_pixels(&next);
    let visible = changed_pixels(&clear);
    eprintln!("static shaft scene: {flicker} pixels changed between frames, shafts visible on {visible}");
    assert!(visible > 100);
    assert_eq!(flicker, 0);
}

#[test]
fn sealing_a_room_cuts_skylight_but_glowing_stone_lights_the_floor() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::splat(2), IVec3::splat(54), ids::STONE);
    world.fill_box(IVec3::new(4, 4, 4), IVec3::new(52, 55, 52), AIR);
    let mut engine = Engine::new(world).unwrap();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut engine, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(e) if e == "no GPU adapter" => return,
        Err(e) => panic!("{e}"),
    };
    engine.camera = Camera::look_at(Vec3::new(28.5, 19.0, 15.0), Vec3::new(28.5, 4.0, 30.0), 50.0);
    engine.settings =
        papinvox_render::FrameSettings { sun_dir: Vec3::Y, clouds: 0.0, taa: false, shafts: false, bloom: false, grass: false, ..Default::default() };
    let mut floor_light = |engine: &mut Engine| {
        let view = off.texture().create_view(&Default::default());
        // (daylight finds its new way in within a second or so)
        for _ in 0..240 {
            off.gfx.draw(engine, 1.0, 1.0 / 60.0, 0, &view);
        }
        let pixels = off.read_rgba();
        let mut total = 0;
        for y in 35..41 {
            for x in 49..55 {
                let i = (96 * y + x) * 4;
                total += pixels[i..i + 3].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        total / 108
    };
    let open = floor_light(&mut engine);
    engine.edit(EditShape::Box { min: IVec3::new(4, 49, 4), max: IVec3::new(52, 50, 52) }, ids::LEAVES);
    engine.step(&mut ());
    let canopy = floor_light(&mut engine);
    engine.edit(EditShape::Box { min: IVec3::new(2, 52, 2), max: IVec3::splat(54) }, ids::STONE);
    engine.step(&mut ());
    let sealed = floor_light(&mut engine);
    let door = EditShape::Box { min: IVec3::new(2, 4, 17), max: IVec3::new(4, 20, 40) };
    engine.edit(door, AIR);
    engine.step(&mut ());
    let doorway = floor_light(&mut engine);
    engine.edit(door, ids::STONE);
    engine.step(&mut ());
    assert_eq!(floor_light(&mut engine), sealed);
    engine.edit(EditShape::Box { min: IVec3::new(32, 4, 28), max: IVec3::new(35, 9, 32) }, ids::GLOW);
    engine.step(&mut ());
    let lamp = floor_light(&mut engine);
    eprintln!("floor RGB mean with bloom off: open {open}, canopy {canopy}, doorway {doorway}, sealed {sealed}, glowing stone {lamp}");
    // shut in, next to nothing is left to see by
    assert!((1..=14).contains(&sealed) && doorway > sealed + 15 && doorway < open && lamp > sealed + 10);
    // (the display grade sinks the shade towards deep tones: a canopy's
    // floor stays over three times as bright as a sealed room's)
    assert!(canopy > sealed + 25 && canopy > 3 * sealed && canopy < open, "foliage transmits sky fill and casts a direct sun shadow");
}

#[test]
fn wind_keeps_a_single_layer_of_leaves_connected() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(4, 4, 42), IVec3::new(60, 60, 43), ids::LEAVES);
    let (w, h) = (483, 363);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (w, h)) else { return };
    let camera = Camera::look_at(Vec3::new(32.5, 32.5, -34.0), Vec3::new(32.5, 32.5, 42.0), 45.0);
    let mut silhouettes = Vec::new();
    for time in [0.0, 0.8, 2.4] {
        // The depth view draws hit surfaces grey. Any blue sky here is a
        // gap through the interior of the sheet, away from its silhouette.
        let s = papinvox_render::FrameSettings { debug_mode: 3, time, sway: 1.0, taa: false, bloom: false, clouds: 0.0, ..Default::default() };
        let view = off.texture().create_view(&Default::default());
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, w as f32 / h as f32, &s, 0);
        let rgba = off.read_rgba();
        let sky: Vec<_> = rgba.chunks_exact(4).map(|p| p[2].saturating_sub(p[0]) > 15).collect();
        let holes = (51..312).map(|y| sky[y * w as usize + 105..y * w as usize + 378].iter().filter(|&&s| s).count()).sum::<usize>();
        assert_eq!(holes, 0, "sky pixels through touching leaves at {time} seconds");
        silhouettes.push(sky);
    }
    assert!(silhouettes.windows(2).any(|pair| pair[0] != pair[1]), "the outer edge still moves in the wind");
}

#[test]
fn rain_rings_reach_the_renderer_in_the_same_frame() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(8, 1, 8));
    world.fill_box(IVec3::ZERO, IVec3::new(256, 2, 256), ids::STONE);
    world.fill_box(IVec3::new(0, 2, 0), IVec3::new(256, 4, 256), ids::WATER);
    let mut e = Engine::new(world).unwrap();
    e.camera.pos = Vec3::new(128.0, 10.0, 128.0);
    e.input.captured = true;
    let digest = e.sim.digest();
    e.settings.rain = 1.0;
    e.frame(&mut (), 1.0 / 60.0);
    assert!(!e.effects.impacts.is_empty());
    for &[x, z, ..] in &e.effects.impacts {
        assert_eq!(e.sim.world.material(IVec3::new(x.floor() as i32, 3, z.floor() as i32)), ids::WATER);
    }
    assert_eq!(digest, e.sim.digest());
    e.effects.begin_frame();
    e.settings.rain = 0.0;
    e.frame(&mut (), 1.0 / 60.0);
    assert!(e.effects.impacts.is_empty());
}

#[test]
fn wind_sheds_leaves_only_from_a_canopy() {
    use papinvox_core::effects::Kind;
    let mut e = floor();
    e.camera.pos = Vec3::new(43.0, 12.0, 43.0);
    e.input.captured = true;
    let leaves = |e: &mut Engine| {
        let mut count = 0;
        for _ in 0..120 {
            e.effects.begin_frame();
            e.frame(&mut (), 1.0 / 60.0);
            for leaf in e.effects.emitters.iter().filter(|e| e.kind == Kind::Leaf) {
                assert_eq!(leaf.material, ids::LEAVES_PINK);
                assert!((leaf.pos.y - 29.4).abs() < 0.01);
                count += leaf.count;
            }
        }
        count
    };
    assert_eq!(leaves(&mut e), 0);
    e.edit(EditShape::Box { min: IVec3::new(0, 30, 0), max: IVec3::new(95, 32, 95) }, ids::LEAVES_PINK);
    e.step(&mut ());
    assert!(leaves(&mut e) > 0);
    e.settings.sway = 0.0;
    assert_eq!(leaves(&mut e), 0);
}

#[test]
fn suspended_turf_keeps_blades_on_the_ground_below() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(3, 2, 3));
    world.fill_box(IVec3::new(0, 4, 0), IVec3::new(96, 5, 96), ids::GRASS);
    world.fill_box(IVec3::new(0, 22, 0), IVec3::new(96, 46, 96), ids::GRASS);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (256, 144)) else { return };
    let camera = Camera::look_at(Vec3::new(45.0, 11.0, 24.0), Vec3::new(45.0, 5.0, 44.0), 44.0);
    let bare = capture_view(&mut off, &camera, Vec3::Y, false, false);
    let grass = capture_view(&mut off, &camera, Vec3::Y, true, false);
    let changed = bare.chunks_exact(4).zip(grass.chunks_exact(4)).skip(256 * 72).filter(|(a, b)| a != b).count();
    assert!(changed > 100, "only {changed} blade pixels below suspended turf");
}

#[test]
fn distant_grass_obeys_the_shadow_switch() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(3, 2, 6));
    // An isolated strip 13.5 m from the eye, with a wall blocking sunlight
    // from the right. Blade tips stand against the sky beyond the strip.
    world.fill_box(IVec3::new(25, 0, 145), IVec3::new(70, 6, 164), ids::GRASS);
    world.fill_box(IVec3::new(74, 0, 100), IVec3::new(76, 50, 170), ids::STONE);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (512, 256)) else { return };
    let camera = Camera::look_at(Vec3::new(48.0, 6.5, 10.0), Vec3::new(48.0, 6.5, 150.0), 25.0);
    let mut capture = |grass, shadows| capture_view(&mut off, &camera, Vec3::new(1.0, 0.45, -0.2), grass, shadows);
    let ground = capture(false, true);
    let ground_lit = capture(false, false);
    let blades = capture(true, true);
    let blades_lit = capture(true, false);
    let visible = (0..blades.len())
        .step_by(4)
        .filter(|&i| {
            let px = i..i + 3;
            ground[px.clone()] == ground_lit[px.clone()]
                && blades[px.clone()] != ground[px.clone()]
                && blades_lit[px.clone()] != ground_lit[px.clone()]
                && blades[px.clone()] != blades_lit[px]
        })
        .count();
    assert!(visible >= 8, "{visible} distant blade pixels responded to shadows");
}

#[test]
fn a_forked_branch_casts_stable_shadows_on_ground_and_grass() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 3, 5));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 5, 160), ids::GRASS);
    // The branch is beside the camera. Only its projected fork is in view.
    for z in 64..120 {
        let x = 100 + (z - 90) / 4;
        world.fill_box(IVec3::new(x, 35, z), IVec3::new(x + 2, 37, z + 1), ids::LOG);
        if z > 85 {
            let x = 99 - (z - 85) / 2;
            world.fill_box(IVec3::new(x, 35, z), IVec3::new(x + 2, 36, z + 1), ids::LOG);
        }
    }
    let size = (160, 128);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let cam = Camera::look_at(Vec3::new(53.0, 66.0, 91.0), Vec3::new(53.0, 5.0, 94.0), 32.0);
    let view = off.texture().create_view(&Default::default());
    let mut s = papinvox_render::FrameSettings {
        sun_dir: Vec3::new(1.0, 0.65, 0.0).normalize(),
        ao: false,
        clouds: 0.0,
        shafts: false,
        bloom: false,
        sway: 0.0,
        dt: 0.0,
        ..Default::default()
    };
    let draw = |off: &mut papinvox_app::Offscreen, s: &papinvox_render::FrameSettings, f| {
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, size.0 as f32 / size.1 as f32, s, f);
    };
    for grass in [false, true] {
        s.grass = grass;
        s.shadows = false;
        s.taa = false;
        draw(&mut off, &s, 0);
        let lit = off.read_rgba();
        s.shadows = true;
        draw(&mut off, &s, 0);
        let shaded = off.read_rgba();
        let dark: Vec<_> = (0..lit.len()).step_by(4).map(|i| lit[i].saturating_sub(shaded[i]) > 20).collect();
        let mut edges = Vec::new();
        let width = size.0 as usize;
        for y in 2..size.1 as usize - 2 {
            for x in 2..width - 2 {
                let i = y * width + x;
                if dark[i - 1] != dark[i + 1] || dark[i - width] != dark[i + width] {
                    edges.push(i * 4);
                }
            }
        }
        assert!(edges.len() > 100 && dark.iter().filter(|&&v| v).count() > 500, "the fork must remain visible");
        s.taa = true;
        for f in 0..24 {
            draw(&mut off, &s, f);
        }
        let mut last = off.read_rgba();
        let mut change = 0u64;
        for f in 24..40 {
            draw(&mut off, &s, f);
            let next = off.read_rgba();
            change += edges.iter().map(|&i| u64::from(last[i].abs_diff(next[i]))).sum::<u64>();
            last = next;
        }
        let mean = change as f32 / (16 * edges.len()) as f32;
        eprintln!("branch edges, grass {grass}: {} pixels, mean red-channel change {mean:.3}/255", edges.len());
        assert!(mean < 2.0);
    }
}

#[test]
fn a_thin_canopy_still_casts_a_shadow_when_a_cell_is_subpixel() {
    papinvox_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 2, 6));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 192), ids::STONE);
    world.fill_box(IVec3::new(64, 32, 128), IVec3::new(78, 33, 182), ids::PLANKS);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (128, 64)) else { return };
    let camera = Camera::look_at(Vec3::new(48.0, 28.0, 10.0), Vec3::new(48.0, 8.0, 155.0), 40.0);
    let sun = Vec3::new(1.0, 1.0, 0.0);
    let lit = capture_view(&mut off, &camera, sun, false, false);
    let shaded = capture_view(&mut off, &camera, sun, false, true);
    let mut hits = 0;
    for y in 30..35 {
        for x in 59..69 {
            let i = (x + 128 * y) * 4;
            hits += usize::from(lit[i].saturating_sub(shaded[i]) > 15);
        }
    }
    assert!(hits >= 6, "only {hits} receiver pixels under the canopy showed its shadow");
}

#[test]
fn game_hooks_run_in_order() {
    #[derive(Default)]
    struct Count {
        ticks: u32,
        frames: u32,
        keys: Vec<(KeyCode, bool)>,
    }
    impl Game for Count {
        fn tick(&mut self, e: &mut Engine) {
            self.ticks += 1;
            if self.ticks == 3 {
                e.edit(EditShape::Cell(IVec3::new(5, 5, 5)), ids::GLOW);
            }
        }
        fn frame(&mut self, _: &mut Engine, _: f32) {
            self.frames += 1;
        }
        fn key(&mut self, _: &mut Engine, key: KeyCode, pressed: bool) {
            self.keys.push((key, pressed));
        }
    }
    let mut e = floor();
    let mut g = Count::default();
    for _ in 0..3 {
        e.step(&mut g);
    }
    e.frame(&mut g, 1.0 / 60.0);
    e.key(&mut g, KeyCode::KeyQ, true);
    assert_eq!((g.ticks, g.frames), (3, 1));
    assert_eq!(g.keys, vec![(KeyCode::KeyQ, true)]);
    // submitted in tick 3, applied in the same tick
    assert_eq!(e.sim.world.material(IVec3::new(5, 5, 5)), ids::GLOW);
}

#[test]
fn a_world_below_the_origin_is_refused() {
    papinvox_core::set_res(1);
    let mut w = World::new();
    w.ensure_chunk(IVec3::new(-1, 0, 0));
    assert!(Engine::new(w).is_err());
    assert!(Engine::new(World::new()).is_err());
}

#[test]
fn a_built_world_saves_and_loads_whole() {
    let mut e = floor();
    let op = e.edit(EditShape::Sphere { center: IVec3::new(30, 5, 30), radius: 3.0 }, ids::AIR);
    assert!(op > 0);
    e.spawn_body(&[(IVec3::new(50, 20, 50), ids::STONE), (IVec3::new(51, 20, 50), ids::STONE)]);
    for _ in 0..20 {
        e.step(&mut ());
    }
    let saved = e.sim.digest();
    let path = std::env::temp_dir().join(format!("papinvox-app-test-{}.vxs", std::process::id()));
    let bytes = e.save_to(&(), &path).expect("save");
    // change the world, then go back to the save
    e.edit(EditShape::Sphere { center: IVec3::new(60, 5, 60), radius: 4.0 }, ids::AIR);
    for _ in 0..20 {
        e.step(&mut ());
    }
    assert_ne!(e.sim.digest(), saved);
    e.load_from(&mut (), &path).expect("load");
    let _ = std::fs::remove_file(&path);
    assert_eq!(e.sim.digest(), saved);
    assert_eq!(e.sim.world.material(IVec3::new(30, 4, 30)), ids::AIR);
    assert_eq!(e.sim.world.material(IVec3::new(60, 4, 60)), ids::STONE);
    // a built world has no generator: the file holds every chunk
    assert!(bytes > 1000, "{bytes} B");
    // a save of another world is refused and the running one is kept
    let mut other = floor();
    other.origin.chunks = IVec3::new(4, 2, 3);
    assert!(other.load(&mut (), &e.save(&())).is_err());
}

#[test]
fn a_generated_world_saves_only_the_changes() {
    papinvox_core::set_res(1);
    let p = GenParams { chunks: IVec3::new(3, 3, 3), trees: false, bridge: false, ..GenParams::at_res(1) };
    let mut e = Engine::generate(p.clone());
    let untouched = e.save(&()).len();
    let y = e.surface_y(40, 40).expect("ground");
    e.edit(EditShape::Sphere { center: IVec3::new(40, y, 40), radius: 4.0 }, ids::AIR);
    e.step(&mut ());
    let bytes = e.save(&());
    assert!(bytes.len() > untouched);
    let saved = e.sim.digest();
    // a fresh copy of the same world loads it
    let mut f = Engine::generate(p);
    f.load(&mut (), &bytes).expect("load");
    assert_eq!(f.sim.digest(), saved);
    // a built world of another kind does not
    assert!(floor().load(&mut (), &bytes).is_err());
}

#[test]
fn quick_save_keys_and_pause() {
    let mut e = floor();
    // before the first click the cursor is free: paused
    assert!(e.paused());
    e.controls.pause_menu = false;
    assert!(!e.paused());
    let help = e.builtin_help();
    assert!(help.iter().any(|(k, _)| k == "F5 / F9"));
    e.controls.quick_save = None;
    assert!(!e.builtin_help().iter().any(|(k, _)| k == "F5 / F9"));
    // F5 without a quick-save file does nothing
    e.key(&mut (), KeyCode::F5, true);
    assert!(e.status.is_empty());
}

#[test]
fn walking_and_digging_make_sounds() {
    let mut e = floor();
    e.walk_at(40.0, 40.0);
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.sounds.clear();
    e.camera.yaw = 0.0;
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let steps = e.sounds.iter().filter(|s| matches!(s.sound, Sound::Step { hardness } if hardness == 1.0)).count();
    // from x = 4 m up to the wall (about 2.6 m) on stone, a step every 0.7 m
    assert!((3..=4).contains(&steps), "{steps} steps: {:?}", e.sounds);
    e.key(&mut (), KeyCode::KeyW, false);
    e.sounds.clear();
    e.edit(EditShape::Cell(IVec3::new(10, 4, 10)), AIR);
    assert!(matches!(e.sounds.last().map(|s| s.sound), Some(Sound::Dig)));
    // switched off, only what the game plays itself
    e.controls.sounds = false;
    e.sounds.clear();
    e.edit(EditShape::Cell(IVec3::new(11, 4, 10)), AIR);
    e.play(Sound::Tone { hz: 660.0, seconds: 0.1 }, None, 1.0);
    assert_eq!(e.sounds.len(), 1);
}

/// A game with a score that goes into the save.
#[derive(Default)]
struct Scored {
    score: u32,
    loaded: Option<u32>,
}

impl Game for Scored {
    fn save_data(&self) -> Vec<u8> {
        self.score.to_le_bytes().to_vec()
    }
    fn load_data(&mut self, _: &mut Engine, data: &[u8]) {
        self.score = data.try_into().map(u32::from_le_bytes).unwrap_or(0);
        self.loaded = Some(self.score);
    }
}

#[test]
fn the_game_state_goes_into_the_save() {
    let mut e = floor();
    let mut g = Scored { score: 42, loaded: None };
    let bytes = e.save(&g);
    g.score = 7;
    e.load(&mut g, &bytes).expect("load");
    assert_eq!(g.loaded, Some(42));
    // F5 / F9 too
    let path = std::env::temp_dir().join(format!("papinvox-app-score-{}.vxs", std::process::id()));
    e.controls.quick_save = Some(path.clone());
    g.score = 9;
    e.key(&mut g, KeyCode::F5, true);
    g.score = 1;
    e.key(&mut g, KeyCode::F9, true);
    let _ = std::fs::remove_file(&path);
    assert_eq!(g.score, 9, "{}", e.status);
    // a save without game data gives an empty slice
    e.load(&mut g, &e.save(&())).expect("load");
    assert_eq!(g.loaded, Some(0));
}

#[test]
fn a_falling_piece_thuds_once_it_lands() {
    let mut e = floor();
    // a 30 cm stone block 3 m above the floor
    let cells: Vec<_> = (0..27).map(|i| (IVec3::new(40 + i % 3, 35 + i / 3 % 3, 40 + i / 9), ids::STONE)).collect();
    e.spawn_body(&cells);
    let mut first = None;
    for t in 0..180 {
        e.step(&mut ());
        if first.is_none() && e.sounds.iter().any(|s| matches!(s.sound, Sound::Impact { .. })) {
            first = Some(t);
        }
    }
    // about 0.75 s of fall from 3 m
    let t = first.expect("no impact sound");
    assert!((35..=60).contains(&t), "first thud at tick {t}");
    let thuds = e.sounds.iter().filter(|s| matches!(s.sound, Sound::Impact { .. })).count();
    assert!(thuds <= 6, "{thuds} thuds");
}

#[test]
fn a_gamepad_walks_looks_digs_and_pauses() {
    use papinvox_app::pad::PadButton;
    let mut e = floor();
    e.walk_at(40.0, 40.0);
    // Start plays (captures), as a click would
    assert!(e.paused());
    e.pad_button(&mut (), PadButton::Start, true);
    e.pad_button(&mut (), PadButton::Start, false);
    assert!(!e.paused());
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.camera.yaw = 0.0;
    e.camera.pitch = 0.0;
    // half a stick forward walks at about half speed
    let x0 = e.player.as_ref().unwrap().pos.x;
    for _ in 0..30 {
        e.pad_axes(&mut (), Vec2::new(0.0, 0.575), Vec2::ZERO, 0.0, 0.0);
        e.step(&mut ());
    }
    let walked = (e.player.as_ref().unwrap().pos.x - x0) / 10.0;
    assert!(walked > 0.6 && walked < 1.3, "walked {walked} m in 0.5 s");
    // the right stick turns the view
    e.pad_axes(&mut (), Vec2::ZERO, Vec2::new(1.0, 0.0), 0.0, 0.0);
    e.frame(&mut (), 0.1);
    assert!(e.camera.yaw > 0.2, "yaw {}", e.camera.yaw);
    // the right trigger digs once it is past half way, not before
    e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.4);
    assert!(!e.input.button(MouseButton::Left));
    e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.6);
    assert!(e.input.button(MouseButton::Left));
    // and holds until it is let go well below
    e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.4);
    assert!(e.input.button(MouseButton::Left));
    // A held, then the pad is unplugged: nothing stays pressed
    e.pad_button(&mut (), PadButton::A, true);
    assert!(e.input.down(KeyCode::Space));
    e.pad_lost(&mut ());
    assert!(!e.input.down(KeyCode::Space) && !e.input.button(MouseButton::Left));
    assert_eq!(e.input.stick_move, Vec2::ZERO);
    // Start pauses again
    e.pad_button(&mut (), PadButton::Start, true);
    assert!(e.paused());
}

#[test]
fn landing_from_flight_falls_to_the_ground() {
    // a world with a far land and one without (whose top used to hold the
    // walker up like a ceiling); over it, high above its top, and outside it
    papinvox_core::set_res(1);
    for z_chunks in [10, 4] {
        let mut e = Engine::generate(GenParams { chunks: IVec3::new(4, 8, z_chunks), trees: false, bridge: false, ..Default::default() });
        let top = e.size().y as f32;
        let starts: &[(f32, f32)] = if z_chunks == 10 { &[(60.0, top - 20.0), (60.0, top + 250.0), (-100.0, top + 150.0)] } else { &[(60.0, top + 150.0)] };
        for &(x, y) in starts {
            e.player = None;
            let start = Vec3::new(x, y, 60.0);
            e.camera = Camera::look_at(start, start + Vec3::X, 70.0);
            e.key(&mut (), KeyCode::KeyF, true);
            let y0 = e.player.as_ref().expect("walking").pos.y;
            for _ in 0..600 {
                e.step(&mut ());
            }
            let p = e.player.as_ref().unwrap();
            assert!(p.on_ground && p.pos.y < y0 - 50.0 && p.pos.y < top, "from {start:?}: feet {y0} to {:?}", p.pos);
        }
    }
}

#[test]
fn digging_and_building_on_the_far_land() {
    papinvox_core::set_res(1);
    let params = GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    // 10 m past the low x side, 1.5 m above the ground, looking down
    let (x, z) = (-100.0, 60.0);
    let eye = Vec3::new(x, far.ground_y(x, z) + 15.0, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 70.0);
    e.wait_lod();
    assert!(e.near().is_some(), "the far land round the eye in fine cells");
    e.take_near_uploads();
    let h = e.pick(5.0).expect("the far land is picked");
    assert!(h.cell.x < 0, "{h:?}");
    e.controls.brush = 0;
    e.use_tool(true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(h.cell), AIR, "dug in the world itself");
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR, "dug");
    assert!(!e.take_near_uploads().is_empty(), "sent to the screen");
    let deeper = e.pick(5.0).expect("the cell below");
    assert!(deeper.t > h.t, "{deeper:?} after {h:?}");
    e.use_tool(true);
    e.step(&mut ());
    // build on the cell below the two dug
    e.controls.materials = vec![ids::STONE];
    e.controls.selected = 0;
    e.use_tool(false);
    e.step(&mut ());
    assert_eq!(e.near().unwrap().world.material(deeper.cell), ids::STONE, "built");
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR);
    // undone like any edit, and done again
    let last = *e.history.last().unwrap();
    e.undo(last);
    e.step(&mut ());
    assert_ne!(e.sim.world.material(deeper.cell), ids::STONE, "undone");
    e.use_tool(false);
    e.step(&mut ());
    // a new window round the eye keeps them
    let moved = Vec3::new(x - 120.0, eye.y, z);
    e.camera = Camera::look_at(moved, moved - Vec3::Y + Vec3::X * 0.01, 70.0);
    for _ in 0..90 {
        e.step(&mut ());
    }
    e.wait_lod();
    assert_eq!(e.near().unwrap().world.material(deeper.cell), ids::STONE, "kept");
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR, "kept");
    // and a save holds them
    let bytes = e.save(&());
    let mut back = Engine::generate(GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() });
    back.load(&mut (), &bytes).expect("loads");
    assert_eq!(back.sim.world.material(deeper.cell), ids::STONE, "saved");
    assert_eq!(back.sim.world.material(h.cell), AIR, "saved");
}

#[test]
fn glowing_stone_past_the_box_lights_the_ground_there() {
    papinvox_core::set_res(1);
    let params = GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-120.0, 60.0);
    let ground = far.ground_y(x, z);
    let eye = Vec3::new(x, ground + 40.0, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 60.0);
    e.settings = papinvox_render::FrameSettings { sun_dir: -Vec3::Y, clouds: 0.0, taa: false, shafts: false, bloom: false, grass: false, ..Default::default() };
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    e.wait_lod();
    assert!(e.near().is_some());
    let mut ground_light = |e: &mut Engine| {
        let view = off.texture().create_view(&Default::default());
        for f in 0..8 {
            off.gfx.draw(e, 1.0, 1.0 / 60.0, f, &view);
        }
        let pixels = off.read_rgba();
        // a patch beside the middle, off the lamp itself
        let mut total = 0;
        for y in 28..36 {
            for x in 28..36 {
                let i = (96 * y + x) * 4;
                total += pixels[i..i + 3].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        total / 192
    };
    let dark = ground_light(&mut e);
    let at = Vec3::new(x, ground, z).as_ivec3();
    e.edit(EditShape::Box { min: at + IVec3::new(-3, 4, -3), max: at + IVec3::new(3, 10, 3) }, ids::GLOW);
    e.step(&mut ());
    assert_eq!(e.near().unwrap().world.material(at + IVec3::new(0, 6, 0)), ids::GLOW);
    let lit = ground_light(&mut e);
    assert!(off.gfx.renderer.light_count() > 0);
    eprintln!("ground RGB mean at night past the box: {dark} dark, {lit} by glowing stone");
    assert!(lit > dark + 10, "{dark} -> {lit}");
}

/// Digging the far land past the box: the grass there is found again on
/// the next frame (it waited for the camera to move or for 4 s before).
#[test]
fn grass_past_the_box_follows_a_dig_at_once() {
    papinvox_core::set_res(1);
    let params = GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-100.0, 60.0);
    let eye = Vec3::new(x, far.ground_y(x, z) + 15.0, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 70.0);
    e.settings = papinvox_render::FrameSettings { grass: true, ..Default::default() };
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    e.wait_lod();
    let view = off.texture().create_view(&Default::default());
    let mut f = 0;
    // settle: the window and its grass are up
    for _ in 0..30 {
        e.step(&mut ());
        off.gfx.draw(&mut e, 1.0, 1.0 / 60.0, f, &view);
        f += 1;
    }
    let h = e.pick(5.0).expect("the far land is picked");
    assert!(h.cell.x < 0, "{h:?}");
    let scans = |off: &papinvox_app::Offscreen| off.gfx.renderer.effects.stats.grass_scans;
    let before = scans(&off);
    e.controls.brush = 3;
    e.use_tool(true);
    e.step(&mut ());
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR, "dug");
    let mut frames = 0;
    while scans(&off) == before && frames < 300 {
        off.gfx.draw(&mut e, 1.0, 1.0 / 60.0, f, &view);
        f += 1;
        frames += 1;
    }
    eprintln!("grass past the box found again {frames} frames after a dig");
    assert!(frames <= 1, "the grass waited {frames} frames");
    // water flowing alone finds it again now and then, not every few frames
    let at = h.cell + IVec3::new(6, 10, 6);
    e.edit(EditShape::Box { min: at, max: at + IVec3::new(8, 8, 8) }, ids::WATER);
    e.step(&mut ());
    off.gfx.draw(&mut e, 1.0, 1.0 / 60.0, f, &view);
    let before = scans(&off);
    for k in 0..120 {
        e.step(&mut ());
        off.gfx.draw(&mut e, 1.0, 1.0 / 60.0, f + 1 + k, &view);
    }
    let n = scans(&off) - before;
    eprintln!("grass scans in 2 s of flowing water: {n}");
    assert!(n <= 5, "{n} scans");
}

#[test]
fn water_poured_past_the_box_flows_and_is_drawn() {
    papinvox_core::set_res(1);
    let params = GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-120.0, 60.0);
    let ground = far.ground_y(x, z);
    let eye = Vec3::new(x, ground + 30.0, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 60.0);
    e.walk_at(x, z);
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.wait_lod();
    let at = Vec3::new(x + 20.0, ground + 12.0, z).as_ivec3();
    let before = e.sim.water.total;
    e.edit(EditShape::Box { min: at, max: at + IVec3::new(20, 20, 20) }, ids::WATER);
    e.step(&mut ());
    assert!(e.sim.water.total > before, "water went in");
    for _ in 0..240 {
        e.step(&mut ());
    }
    // it fell and spread on the ground
    let wet = |w: &World| {
        let mut n = 0;
        for dz in -80..80 {
            for dx in -80..80 {
                for y in (ground as i32 - 30)..(ground as i32 + 30) {
                    if w.material(IVec3::new(at.x + dx, y, at.z + dz)) == ids::WATER {
                        n += 1;
                    }
                }
            }
        }
        n
    };
    let (sim_wet, drawn_wet) = (wet(&e.sim.world), wet(&e.near().unwrap().world));
    assert!(sim_wet > 0, "the water came down and stays");
    assert_eq!(drawn_wet, sim_wet, "what is drawn is what is there");
}

#[test]
fn the_key_left_of_one_equips_the_next_tool() {
    let mut e = floor();
    e.controls.pause_menu = true;
    for tool in ["Paint", "Line", "Box", "Room", "Ball", "Fill", "Fire"] {
        e.key(&mut (), KeyCode::Backquote, true);
        assert_eq!(e.status, format!("{tool} equipped"));
    }
    e.key(&mut (), KeyCode::Backquote, true);
    assert_eq!(e.status, "Water jet equipped");
    // The stamp waits for a copy. Cycle through the field pack and wrap
    // to the brush, then visit the same tools in reverse with Shift.
    let rest = [
        "Blast",
        "Box select",
        "Earthshift",
        "Grader",
        "Shovel",
        "Path",
        "Wildflowers",
        "Wood axe",
        "Sapling",
        "Lantern",
        "Footbridge",
        "Skiff",
        "Tow rope",
        "Grapple",
        "Waystone",
        "Brush",
    ];
    for tool in rest {
        e.key(&mut (), KeyCode::Backquote, true);
        assert_eq!(e.status, format!("{tool} equipped"));
    }
    e.key(&mut (), KeyCode::ShiftLeft, true);
    for tool in rest.into_iter().rev().skip(1) {
        e.key(&mut (), KeyCode::Backquote, true);
        assert_eq!(e.status, format!("{tool} equipped"));
    }
}

/// Two clicks of a shape tool, looking straight down at (x, z) each time.
fn two_clicks(e: &mut Engine, button: MouseButton, from: (f32, f32), to: (f32, f32)) {
    for (x, z) in [from, to] {
        e.camera = Camera::look_at(Vec3::new(x, 50.0, z), Vec3::new(x, 0.0, z + 0.01), 70.0);
        e.mouse(&mut (), button, true);
        e.mouse(&mut (), button, false);
    }
    e.step(&mut ());
}

fn equip(e: &mut Engine, name: &str) {
    for _ in 0..12 {
        if e.status == format!("{name} equipped") {
            return;
        }
        e.key(&mut (), KeyCode::Backquote, true);
    }
    panic!("no tool {name}");
}

fn shape_scene() -> Engine {
    let mut e = floor();
    e.controls.pause_menu = true;
    e.controls.brush = 0;
    e.controls.materials = vec![ids::BRICK, ids::WATER];
    e.controls.selected = 0;
    e.input.captured = true;
    e
}

#[test]
fn a_slanted_line_is_one_undo_step_and_comes_back_with_redo() {
    let mut e = shape_scene();
    let before = e.sim.world.content_hash();
    equip(&mut e, "Line");
    two_clicks(&mut e, MouseButton::Right, (10.5, 10.5), (30.5, 17.5));
    assert_eq!(e.sim.world.material(IVec3::new(10, 5, 10)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(20, 5, 14)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(30, 5, 17)), ids::BRICK);
    assert_eq!(e.history.len(), 1);
    let built = e.sim.world.content_hash();
    e.key(&mut (), KeyCode::ControlLeft, true);
    for _ in 0..2 {
        e.key(&mut (), KeyCode::KeyZ, true);
        e.step(&mut ());
        assert_eq!(e.sim.world.content_hash(), before);
        e.key(&mut (), KeyCode::KeyY, true);
        e.step(&mut ());
        assert_eq!(e.sim.world.content_hash(), built);
    }
    // an edit made since ends the redo
    e.key(&mut (), KeyCode::KeyZ, true);
    e.edit(EditShape::Cell(IVec3::new(50, 5, 50)), ids::LOG);
    assert!(!e.redo_last());
}

#[test]
fn boxes_rooms_and_balls_are_built_between_two_clicks() {
    let mut e = shape_scene();
    equip(&mut e, "Box");
    two_clicks(&mut e, MouseButton::Right, (10.5, 10.5), (14.5, 13.5));
    for (x, z) in [(10, 10), (14, 13), (12, 12)] {
        assert_eq!(e.sim.world.material(IVec3::new(x, 5, z)), ids::BRICK);
    }
    assert_eq!(e.sim.world.material(IVec3::new(15, 5, 13)), AIR);
    // the same with the left button digs, into the ground
    two_clicks(&mut e, MouseButton::Left, (20.5, 10.5), (24.5, 13.5));
    assert_eq!(e.sim.world.material(IVec3::new(22, 4, 12)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(22, 3, 12)), ids::STONE);
    // the other button gives up
    e.mouse(&mut (), MouseButton::Right, true);
    e.mouse(&mut (), MouseButton::Left, true);
    assert_eq!(e.status, "Shape cancelled");

    equip(&mut e, "Room");
    // the eye (50 up) is over the roof; walls stand on the floor slab
    two_clicks(&mut e, MouseButton::Right, (30.5, 30.5), (45.5, 45.5));
    let at = |e: &Engine, x, y, z| e.sim.world.material(IVec3::new(x, y, z));
    assert_eq!(at(&e, 38, 5, 38), ids::BRICK);
    assert_eq!(at(&e, 30, 12, 38), ids::BRICK);
    assert_eq!(at(&e, 38, 12, 38), AIR, "hollow");
    assert_eq!(e.surface_y(38, 38), Some(30), "2.4 m to stand in");
    assert_eq!(e.history.len(), 3, "a room is one step");
    // on uneven ground the headroom is over the higher end
    e.undo_last();
    e.edit(EditShape::Box { min: IVec3::new(44, 5, 44), max: IVec3::new(47, 13, 47) }, ids::STONE);
    e.step(&mut ());
    two_clicks(&mut e, MouseButton::Right, (30.5, 30.5), (45.5, 45.5));
    assert_eq!(e.surface_y(38, 38), Some(38));
    e.undo_last();

    equip(&mut e, "Ball");
    two_clicks(&mut e, MouseButton::Right, (50.5, 20.5), (53.5, 20.5));
    assert_eq!(at(&e, 50, 8, 20), ids::BRICK);
    assert_eq!(at(&e, 50, 9, 20), AIR);
}

#[test]
fn fill_levels_a_pit_and_refuses_an_open_one() {
    let mut e = shape_scene();
    let pit = EditShape::Box { min: IVec3::new(20, 2, 20), max: IVec3::new(28, 5, 26) };
    e.edit(pit, AIR);
    e.edit(EditShape::Box { min: IVec3::new(19, 4, 22), max: IVec3::new(20, 5, 23) }, ids::LOG);
    e.step(&mut ());
    equip(&mut e, "Fill");
    e.camera = Camera::look_at(Vec3::new(22.5, 20.0, 23.5), Vec3::new(22.5, 0.0, 23.51), 70.0);
    // from the bottom: one layer
    e.mouse(&mut (), MouseButton::Right, true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(27, 2, 25)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(27, 3, 25)), AIR);
    // up the wall: to the rim, in one step
    e.undo_last();
    e.step(&mut ());
    e.camera = Camera::look_at(Vec3::new(26.5, 12.0, 22.5), Vec3::new(20.0, 4.5, 22.5), 70.0);
    e.mouse(&mut (), MouseButton::Right, true);
    e.step(&mut ());
    assert_eq!(e.status, format!("Filled {} cells", 8 * 3 * 6));
    assert_eq!(e.sim.world.material(IVec3::new(27, 4, 25)), ids::BRICK);
    // on the open floor there is nothing to fill
    let n = e.history.len();
    e.camera = Camera::look_at(Vec3::new(50.5, 20.0, 50.5), Vec3::new(50.5, 0.0, 50.51), 70.0);
    e.mouse(&mut (), MouseButton::Right, true);
    assert_eq!(e.history.len(), n);
    assert!(e.status.starts_with("Not closed"), "{}", e.status);
}
