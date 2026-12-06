//! The runtime without a window: built-in controls and game hooks.
//! Runs at 10 cm cells (the whole binary shares one resolution).

use voxel_app::prelude::*;

/// 8 × 4 × 8 m, a 50 cm stone floor and a 2 m wall on the +X side.
fn floor() -> Engine {
    voxel_core::set_res(1);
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
    voxel_core::set_res(1);
    let mut w = World::new();
    w.ensure_chunk(IVec3::new(-1, 0, 0));
    assert!(Engine::new(w).is_err());
    assert!(Engine::new(World::new()).is_err());
}
