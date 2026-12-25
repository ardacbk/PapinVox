//! The built-in tools and the edits they make.

use papinvox_app::prelude::*;
use papinvox_core::body::VoxelBody;
use papinvox_core::player::Player;

use crate::{block, dm, dmf, floor, S};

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
    e.camera = Camera::look_at(Vec3::new(40.5, 55.0, 40.5), Vec3::new(40.5, 35.0, 40.6), 70.0);
    let mut game = Forager { take: true, ..Default::default() };
    e.key(&mut game, KeyCode::KeyE, true);
    e.key(&mut game, KeyCode::KeyE, false);
    assert_eq!(game.reached, [(IVec3::new(40, 39, 40), ids::STONE)]);
    assert!(e.status.is_empty(), "the engine left it to the game: {}", e.status);
    game.take = false;
    e.key(&mut game, KeyCode::KeyE, true);
    assert_eq!(game.reached.len(), 2);
    assert!(!e.status.is_empty(), "the engine tried to lift the floor");
    // out of reach the game is not asked
    e.camera = Camera::look_at(Vec3::new(40.5, 600.0, 40.5), Vec3::new(40.5, 35.0, 40.6), 70.0);
    e.key(&mut game, KeyCode::KeyE, true);
    assert_eq!(game.reached.len(), 2);
}

/// A game takes what the player picked: a whole mushroom, berries off a
/// bush (the leaves stay). Neither is an undo step, and the cells count in
/// the harvest like any other.
#[test]
fn a_game_takes_a_mushroom_and_berries_off_a_bush() {
    let mut e = floor();
    e.edit(EditShape::Box { min: IVec3::new(20, 40, 20), max: IVec3::new(21, 42, 21) }, ids::MUSHROOM_STEM);
    e.edit(EditShape::Box { min: IVec3::new(19, 42, 19), max: IVec3::new(22, 43, 22) }, ids::MUSHROOM_CAP);
    e.edit(EditShape::Sphere { center: IVec3::new(50, 44, 50), radius: 3.0 }, ids::LEAVES);
    for p in [IVec3::new(50, 47, 50), IVec3::new(53, 44, 50), IVec3::new(50, 44, 47)] {
        e.edit(EditShape::Cell(p), ids::BERRY);
    }
    e.step(&mut ());
    e.take_harvest();
    let undo_steps = e.history.len();
    let cells = e.take_object(IVec3::new(20, 42, 20)).expect("a mushroom");
    assert_eq!(cells.len(), 2 + 9);
    assert_eq!(e.swap_cells(EditShape::Sphere { center: IVec3::new(50, 44, 50), radius: 4.0 }, ids::BERRY, ids::LEAVES), 3);
    assert_eq!(e.swap_cells(EditShape::Cell(IVec3::new(50, 44, 50)), ids::LEAVES, AIR), 0, "only into something solid");
    e.step(&mut ());
    assert_eq!(e.history.len(), undo_steps, "no undo steps");
    assert_eq!(e.sim.world.material(IVec3::new(20, 41, 20)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(50, 47, 50)), ids::LEAVES);
    assert_eq!(e.sim.world.material(IVec3::new(50, 44, 50)), ids::LEAVES);
    let harvest = e.take_harvest();
    assert!(harvest.contains(&(ids::MUSHROOM_CAP, 9)) && harvest.contains(&(ids::BERRY, 3)) && harvest.contains(&(ids::LEAVES, -3)), "{harvest:?}");
    assert!(e.take_object(IVec3::new(40, 39, 40)).is_err(), "the floor is no object");
}

#[test]
fn the_builtin_controls_dig_where_the_crosshair_is() {
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 55.0, 40.5), Vec3::new(40.5, 35.0, 40.6), 70.0);
    e.controls.brush = 0;
    let hit = e.pick(16.0).expect("floor below");
    assert_eq!(hit.cell, IVec3::new(40, 39, 40));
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
    e.edit(EditShape::Box { min: IVec3::new(10, 40, 10), max: IVec3::new(13, 41, 11) }, ids::BRICK);
    e.edit(EditShape::Cell(IVec3::new(10, 41, 10)), ids::LOG);
    e.step(&mut ()); // the crosshair picks from the GPU mirror, updated in a step
    e.history.clear();
    e.input.captured = true;
    let aim = |e: &mut Engine, x: f32, z: f32| e.camera = Camera::look_at(Vec3::new(x, 55.0, z), Vec3::new(x, 35.0, z + 0.1), 70.0);
    assert!(e.equip_tool(Tool::Select));
    aim(&mut e, 10.5, 10.5);
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    aim(&mut e, 12.5, 10.5);
    e.mouse(&mut (), MouseButton::Right, true);
    e.mouse(&mut (), MouseButton::Right, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(12, 39, 10)), ids::STONE, "marking does not dig");
    // the selection runs from the log's top down to the brick row
    e.selection[1] = Some(IVec3::new(12, 40, 10));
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
    assert_eq!(e.sim.world.material(IVec3::new(40, 40, 39)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(40, 40, 41)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(40, 41, 41)), ids::LOG);
    e.key(&mut (), KeyCode::ControlLeft, true);
    e.key(&mut (), KeyCode::KeyZ, true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 40, 39)), AIR);
}

/// Holding Ctrl (crouch) does not turn a click into anything else: the
/// tool in hand digs as it does standing.
#[test]
fn a_crouching_player_still_digs() {
    let mut e = floor();
    e.step(&mut ());
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(30.5, 55.0, 30.5), Vec3::new(30.5, 35.0, 30.6), 70.0);
    e.key(&mut (), KeyCode::ControlLeft, true);
    e.mouse(&mut (), MouseButton::Left, true);
    e.mouse(&mut (), MouseButton::Left, false);
    e.step(&mut ());
    assert_eq!(e.selection, [None, None], "no box corner is marked");
    assert_eq!(e.sim.world.material(IVec3::new(30, 39, 30)), AIR, "the click dug");
}

/// Ctrl+F sets fire to the planks under the crosshair: they glow as embers
/// and, a while later, are gone; F alone still switches to flying.
#[test]
fn ctrl_f_sets_fire_to_planks() {
    let mut e = floor();
    e.edit(EditShape::Box { min: IVec3::new(38, 40, 38), max: IVec3::new(43, 41, 43) }, ids::PLANKS);
    e.step(&mut ());
    e.input.captured = true;
    e.camera = Camera::look_at(Vec3::new(40.5, 55.0, 40.5), Vec3::new(40.5, 35.0, 40.6), 70.0);
    e.key(&mut (), KeyCode::ControlLeft, true);
    let walking = e.player.is_some();
    e.key(&mut (), KeyCode::KeyF, true);
    assert_eq!(e.player.is_some(), walking, "Ctrl+F does not switch to flying");
    e.key(&mut (), KeyCode::ControlLeft, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(40, 40, 40)), ids::EMBER);
    for _ in 0..60 * 30 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.world.material(IVec3::new(40, 40, 40)), AIR, "burnt away");
    assert!(e.sim.fire.is_empty());
}

#[test]
fn tools_place_flush_and_spray_from_the_player() {
    let mut e = floor();
    e.camera = Camera::look_at(dmf(40.5, 20.0, 40.5), dmf(40.5, 0.0, 40.6), 70.0);
    e.controls.cube_brush = true;
    e.controls.brush = 2;
    e.controls.materials = vec![ids::PLANKS, ids::WATER];
    e.use_tool(false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(324, 39, 324)), ids::STONE);
    for y in 40..45 {
        assert_eq!(e.sim.world.material(IVec3::new(324, y, 324)), ids::PLANKS);
    }
    e.key(&mut (), KeyCode::Digit0, true);
    e.step(&mut ());
    assert!(!e.sim.fire.is_empty());

    // Fire a jet at a wall. It must travel through the air and land in
    // front of the wall, including when loaded between launch and impact.
    e.controls.selected = 1;
    e.camera = Camera::look_at(dmf(61.5, 14.0, 40.5), dmf(71.5, 15.0, 40.5), 70.0);
    e.use_tool(false);
    e.step(&mut ());
    let poured = e.sim.water.airborne();
    assert!(poured > 0);
    assert!(e.sim.water.drops().iter().all(|d| d.vel.x > 7.0 && d.pos.distance(e.camera.pos) < dmf(3.0, 0.0, 0.0).x));
    let params = GenParams { chunks: IVec3::new(24, 12, 24), scene: papinvox_core::gen::Scene::Stored, ..Default::default() };
    let bytes = papinvox_core::save::write_checkpoint(&e.sim, &params);
    let (mut loaded, _) = papinvox_core::save::read_checkpoint(&bytes).unwrap();
    // (it comes back off the wall and falls: until all of it is down)
    let wall = dmf(70.0, 0.0, 0.0).x;
    for _ in 0..240 {
        e.step(&mut ());
        loaded.step();
        assert!(e.sim.water.drops().iter().all(|d| d.pos.x < wall));
    }
    assert_eq!(e.sim.water.airborne(), 0);
    assert_eq!(e.sim.water.total(), poured);
    assert!(e.sim.water.balanced());
    assert_eq!(e.sim.water.state_hash(), loaded.water.state_hash());

    // A shot out of the loaded world still has a visible flight and leaves
    // the water balance when it expires, without accumulating at the edge.
    e.camera = Camera::look_at(dmf(1.5, 16.0, 40.5), dmf(-3.0, 17.0, 40.5), 70.0);
    e.use_tool(false);
    e.step(&mut ());
    // (the front of the jet is over the edge at once)
    assert!(e.sim.water.airborne() > poured / 4);
    assert_eq!(e.sim.water.airborne() + e.sim.water.sinks, poured);
    for _ in 0..240 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.water.airborne(), 0);
    assert_eq!(e.sim.water.sinks, poured);
    assert!(e.sim.water.balanced());
}

#[test]
fn pump_aims_at_the_floor_then_at_the_rising_surface_and_survives_a_save() {
    let mut e = floor();
    // A 1.2 m square well. On open ground the first pulse spreads
    // across a single layer, leaving the surface in the floor voxel.
    for a in [32, 46] {
        for (lo, hi) in [(dm(a, 5, 32), dm(a + 2, 26, 48)), (dm(32, 5, a), dm(48, 26, a + 2))] {
            e.edit(EditShape::Box { min: lo, max: hi }, ids::STONE);
        }
    }
    e.step(&mut ());
    e.camera = Camera::look_at(dmf(40.5, 35.0, 40.5), dmf(40.5, 0.0, 40.6), 70.0);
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
    assert_eq!(bottom.y, 5 * papinvox_core::RES);
    // (what a pulse pours stands there for the tick after it)
    e.step(&mut ());
    let (surface, _, second) = pump(&mut e);
    assert!(surface.y > bottom.y);
    assert_eq!(e.sim.water.total(), first + second);
    let params = GenParams { chunks: IVec3::new(24, 12, 24), scene: papinvox_core::gen::Scene::Stored, ..Default::default() };
    let data = papinvox_core::save::write_checkpoint(&e.sim, &params);
    let (loaded, _) = papinvox_core::save::read_checkpoint(&data).unwrap();
    assert_eq!(loaded.water.state_hash(), e.sim.water.state_hash());
    e.key(&mut (), KeyCode::ShiftLeft, true);
    let (_, drain, taken) = pump(&mut e);
    assert!(drain && taken > 0);
    assert_eq!(e.sim.water.total(), first + second - taken);
    assert!(e.sim.water.balanced());
}

#[test]
fn blast_hits_the_floating_build_before_the_ground_and_emits_wood() {
    let mut e = floor();
    e.input.captured = true;
    e.camera = Camera::look_at(dmf(40.5, 35.0, 40.5), dmf(40.5, 0.0, 40.6), 70.0);
    let deck = block(IVec3::new(34, 20, 34), IVec3::new(13, 1, 13), ids::PLANKS);
    e.spawn_body(&deck);
    e.controls.blast_m = 0.5;
    e.key(&mut (), KeyCode::Backspace, true);
    e.step(&mut ());
    assert!(e.sim.counters.body_cells_dug > 0);
    assert!(e.sim.crumbs.iter().any(|c| c.material == ids::PLANKS));
    assert_eq!(e.sim.world.material(dm(40, 4, 40)), ids::STONE);
    e.effects.update(&mut e.sim);
    assert!(e.effects.emitters.iter().any(|v| v.material == ids::PLANKS));
}

/// Backspace sets off a blast where the crosshair is.
#[test]
fn the_blast_key_blasts_a_crater() {
    let mut e = floor();
    e.input.captured = true;
    e.camera = Camera::look_at(dmf(40.5, 20.0, 40.5), dmf(40.5, 0.0, 40.6), 70.0);
    e.controls.blast_m = 0.5;
    e.key(&mut (), KeyCode::Backspace, true);
    e.key(&mut (), KeyCode::Backspace, false);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(dm(40, 4, 40)), AIR);
    assert_eq!(e.sim.world.material(dm(40, 0, 40)), ids::STONE, "stone holds beyond half the radius");
    assert_eq!(e.history.len(), 1);
}

#[test]
fn held_edit_repeats_on_the_loaded_clock() {
    let mut e = floor();
    e.camera = Camera::look_at(Vec3::new(40.5, 55.0, 40.5), Vec3::new(40.5, 35.0, 40.6), 70.0);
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
        e.camera = Camera::look_at(Vec3::new(x, 400.0, z), Vec3::new(x, 35.0, z + 0.01), 70.0);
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
    assert_eq!(e.sim.world.material(IVec3::new(10, 40, 10)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(20, 40, 14)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(30, 40, 17)), ids::BRICK);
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
    e.edit(EditShape::Cell(IVec3::new(50, 40, 50)), ids::LOG);
    assert!(!e.redo_last());
}

#[test]
fn boxes_rooms_and_balls_are_built_between_two_clicks() {
    let mut e = shape_scene();
    equip(&mut e, "Box");
    two_clicks(&mut e, MouseButton::Right, (10.5, 10.5), (14.5, 13.5));
    for (x, z) in [(10, 10), (14, 13), (12, 12)] {
        assert_eq!(e.sim.world.material(IVec3::new(x, 40, z)), ids::BRICK);
    }
    assert_eq!(e.sim.world.material(IVec3::new(15, 40, 13)), AIR);
    // the same with the left button digs, into the ground
    two_clicks(&mut e, MouseButton::Left, (20.5, 10.5), (24.5, 13.5));
    assert_eq!(e.sim.world.material(IVec3::new(22, 39, 12)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(22, 38, 12)), ids::STONE);
    // the other button gives up
    e.mouse(&mut (), MouseButton::Right, true);
    e.mouse(&mut (), MouseButton::Left, true);
    assert_eq!(e.status, "Shape cancelled");

    equip(&mut e, "Room");
    // the eye is over the roof; walls stand on the floor slab
    two_clicks(&mut e, MouseButton::Right, (240.5, 240.5), (365.5, 365.5));
    let at = |e: &Engine, x, y, z| e.sim.world.material(IVec3::new(x, y, z));
    assert_eq!(at(&e, 304, 40, 304), ids::BRICK);
    assert_eq!(at(&e, 240, 96, 304), ids::BRICK);
    assert_eq!(at(&e, 304, 96, 304), AIR, "hollow");
    let roof = e.surface_y(304, 304).unwrap();
    let headroom = (at(&e, 304, 41, 304) == AIR).then(|| (41..roof).take_while(|&y| at(&e, 304, y, 304) == AIR).count());
    assert_eq!(headroom, Some(192), "2.4 m to stand in");
    assert_eq!(e.history.len(), 3, "a room is one step");
    // on uneven ground the headroom is over the higher end
    e.undo_last();
    e.edit(EditShape::Box { min: IVec3::new(352, 40, 352), max: IVec3::new(376, 104, 376) }, ids::STONE);
    e.step(&mut ());
    two_clicks(&mut e, MouseButton::Right, (240.5, 240.5), (365.5, 365.5));
    assert_eq!(e.surface_y(304, 304), Some(roof + 64));
    e.undo_last();

    equip(&mut e, "Ball");
    two_clicks(&mut e, MouseButton::Right, (50.5, 20.5), (53.5, 20.5));
    assert_eq!(at(&e, 50, 43, 20), ids::BRICK);
    assert_eq!(at(&e, 50, 44, 20), AIR);
}

#[test]
fn fill_levels_a_pit_and_refuses_an_open_one() {
    let mut e = shape_scene();
    let pit = EditShape::Box { min: IVec3::new(20, 37, 20), max: IVec3::new(28, 40, 26) };
    e.edit(pit, AIR);
    e.edit(EditShape::Box { min: IVec3::new(19, 39, 22), max: IVec3::new(20, 40, 23) }, ids::LOG);
    e.step(&mut ());
    equip(&mut e, "Fill");
    e.camera = Camera::look_at(Vec3::new(22.5, 55.0, 23.5), Vec3::new(22.5, 35.0, 23.51), 70.0);
    // from the bottom: one layer
    e.mouse(&mut (), MouseButton::Right, true);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(27, 37, 25)), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(27, 38, 25)), AIR);
    // up the wall: to the rim, in one step
    e.undo_last();
    e.step(&mut ());
    e.camera = Camera::look_at(Vec3::new(26.5, 47.0, 22.5), Vec3::new(20.0, 39.5, 22.5), 70.0);
    e.mouse(&mut (), MouseButton::Right, true);
    e.step(&mut ());
    assert_eq!(e.status, format!("Filled {} cells", 8 * 3 * 6));
    assert_eq!(e.sim.world.material(IVec3::new(27, 39, 25)), ids::BRICK);
    // on the open floor there is nothing to fill
    let n = e.history.len();
    e.camera = Camera::look_at(Vec3::new(50.5, 55.0, 50.5), Vec3::new(50.5, 35.0, 50.51), 70.0);
    e.mouse(&mut (), MouseButton::Right, true);
    assert_eq!(e.history.len(), n);
    assert!(e.status.starts_with("Not closed"), "{}", e.status);
}

/// Pick up, carry, throw: E takes the board under the crosshair,
/// it rises in front of the eye and follows a turn of the head, and a
/// click throws it along the view.
#[test]
fn pick_up_carry_and_throw() {
    let mut e = Engine::generate(GenParams { trees: false, ..GenParams::specimens(false) });
    let ground = 10.0; // the specimen ground's top, in decimetres
    let d = dm(4, 2, 4);
    let cells: Vec<(IVec3, u16)> = (0..d.x * d.y * d.z).map(|i| (IVec3::new(i % d.x, (i / d.x) % d.y, i / (d.x * d.y)), ids::PLANKS)).collect();
    let id = e.sim.spawn_body(VoxelBody::from_local(0, d, &cells, Vec3::new(58.0, ground + 0.5, 62.0) * S, Quat::IDENTITY));
    for _ in 0..40 {
        e.sim.step();
    }
    let mut pl = Player::new(Vec3::new(60.0, ground, 44.0) * S);
    e.camera = Camera::look_at(pl.eye(), Vec3::new(60.0, ground + 1.0, 64.0) * S, 70.0);
    pl.on_ground = true;
    e.player = Some(pl);
    e.grab();
    assert_eq!(e.held.map(|h| h.0), Some(id), "{}", e.status);
    let near = |e: &Engine| {
        let b = e.sim.bodies.iter().find(|b| b.id == id).unwrap();
        let (_, dist) = e.held.unwrap();
        b.com_world().distance(e.camera.pos + e.camera.forward() * dist)
    };
    for _ in 0..90 {
        e.step(&mut ());
    }
    assert!(near(&e) < 2.0 * S, "in front of the eye: {:.2} cells off", near(&e));
    // a quarter turn of the head over a second
    for _ in 0..60 {
        e.camera.yaw += std::f32::consts::FRAC_PI_2 / 60.0;
        e.step(&mut ());
    }
    for _ in 0..30 {
        e.step(&mut ());
    }
    assert!(near(&e) < 2.0 * S, "followed the turn: {:.2} cells off", near(&e));
    let fwd = e.camera.forward();
    let solid = e.sim.bodies.iter().find(|b| b.id == id).unwrap().solid;
    // a click throws it; held down, the same click does not dig into it
    e.input.captured = true;
    e.mouse(&mut (), MouseButton::Left, true);
    assert!(e.held.is_none());
    e.step(&mut ());
    let v = e.sim.bodies.iter().find(|b| b.id == id).unwrap().linvel.dot(fwd);
    assert!(v > 5.0, "thrown along the view: {v:.1} m/s");
    for _ in 0..30 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.bodies.iter().find(|b| b.id == id).map(|b| b.solid), Some(solid), "the throw did not dig");
    e.mouse(&mut (), MouseButton::Left, false);
}

/// E lifts a whole flower out of the ground into the hand; Q breaks a
/// whole log and nothing under it, and undo puts it back.
#[test]
fn lift_a_flower_and_break_a_log() {
    use ids::{FLOWER_RED, LOG, STEM};
    let mut e = Engine::generate(GenParams { trees: false, ..GenParams::specimens(false) });
    let g = 10; // the specimen ground's top, in decimetres
    e.edit(EditShape::Box { min: dm(60, g, 60), max: dm(61, g + 3, 61) }, STEM);
    e.edit(EditShape::Box { min: dm(59, g + 3, 59), max: dm(62, g + 4, 62) }, FLOWER_RED);
    e.edit(EditShape::Box { min: dm(66, g, 60), max: dm(74, g + 2, 62) }, LOG);
    for _ in 0..3 {
        e.step(&mut ());
    }
    let below = e.sim.world.material(dm(60, g - 1, 60));
    let pl = Player::new(Vec3::new(60.5, g as f32, 50.0) * S);
    e.camera = Camera::look_at(pl.eye(), Vec3::new(60.5, g as f32 + 1.5, 60.5) * S, 70.0);
    e.grab();
    e.step(&mut ());
    let (id, _) = e.held.unwrap_or_else(|| panic!("in hand: {}", e.status));
    let b = e.sim.bodies.iter().find(|b| b.id == id).unwrap();
    assert_eq!(b.solid, (3 + 9) * papinvox_core::RES.pow(3) as usize, "the whole flower");
    assert_eq!(e.sim.world.material(dm(60, g + 1, 60)), AIR);
    assert_eq!(e.sim.world.material(dm(60, g - 1, 60)), below, "the ground stays");
    e.grab();
    assert!(e.held.is_none());
    // the log
    e.camera = Camera::look_at(Vec3::new(70.5, g as f32 + 8.0, 50.0) * S, Vec3::new(70.5, g as f32 + 1.0, 61.0) * S, 70.0);
    e.input.captured = true;
    e.break_object();
    e.step(&mut ());
    assert!((66..74).all(|x| e.sim.world.material(dm(x, g, 60)) == AIR), "{}", e.status);
    assert_ne!(e.sim.world.material(dm(70, g - 1, 60)), AIR);
    let op = *e.history.last().unwrap();
    e.undo(op);
    e.step(&mut ());
    assert!((66..74).all(|x| e.sim.world.material(dm(x, g, 60)) == LOG));
}
