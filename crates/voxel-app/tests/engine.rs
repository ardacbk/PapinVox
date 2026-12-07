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

fn render_test_world(world: World, size: (u32, u32)) -> Option<voxel_app::Offscreen> {
    let mut engine = Engine::new(world).unwrap();
    match voxel_app::Offscreen::new(&mut engine, size, &voxel_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => Some(off),
        Err(e) if e == "no GPU adapter" => {
            eprintln!("render test skipped: {e}");
            None
        }
        Err(e) => panic!("offscreen renderer: {e}"),
    }
}

fn capture_view(off: &mut voxel_app::Offscreen, camera: &Camera, sun_dir: Vec3, grass: bool, shadows: bool) -> Vec<u8> {
    let view = off.texture().create_view(&Default::default());
    let s = voxel_render::FrameSettings {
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
fn distant_grass_obeys_the_shadow_switch() {
    voxel_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(3, 2, 6));
    // An isolated strip 13.5 m from the eye, with a wall blocking sunlight
    // from the right. Blade tips stand against the sky beyond the strip.
    world.fill_box(IVec3::new(25, 0, 145), IVec3::new(70, 6, 164), ids::GRASS);
    world.fill_box(IVec3::new(74, 0, 100), IVec3::new(76, 50, 170), ids::STONE);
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
fn a_thin_canopy_still_casts_a_shadow_when_a_cell_is_subpixel() {
    voxel_core::set_res(1);
    let mut world = World::with_chunks(IVec3::new(4, 2, 6));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 192), ids::STONE);
    world.fill_box(IVec3::new(64, 32, 128), IVec3::new(78, 33, 182), ids::PLANKS);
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
    voxel_core::set_res(1);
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
    voxel_core::set_res(1);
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
    use voxel_app::pad::PadButton;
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
