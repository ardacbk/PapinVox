//! Moving about, game hooks, saves and sounds.

use papinvox_app::prelude::*;

use crate::{block, dm, dmf, floor, S};

#[test]
fn player_starts_on_the_floor_and_walks() {
    let mut e = floor();
    e.walk_at(40.0 * S, 40.0 * S);
    for _ in 0..30 {
        e.step(&mut ());
    }
    let p = e.player.as_ref().expect("walking");
    assert!(p.on_ground);
    assert!((p.pos.y / S - 5.0).abs() < 0.01, "feet at {}", p.pos.y);
    // face +X and hold W for a second: about 4 m, stopped by the wall at 7 m
    e.camera.yaw = 0.0;
    e.camera.pitch = 0.0;
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let x = e.player.as_ref().unwrap().pos.x / S;
    assert!(x > 65.0 && x < 70.0, "walked to x = {x}");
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
    e.walk_at(10.0 * S, 40.0 * S);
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
    let mut w = World::with_chunks(IVec3::new(24, 12, 24));
    w.fill_box(IVec3::ZERO, dm(96, 5, 96), ids::STONE);
    w.fill_box(dm(0, 5, 0), dm(96, 30, 96), ids::WATER);
    w.compact_all();
    let mut e = Engine::new(w).expect("world");
    let swim = |e: &mut Engine, run: bool| {
        e.walk_at(10.0 * S, 48.0 * S);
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

/// A stone launched flies off at the speed asked, lands, and can be taken
/// out of the world again whole.
#[test]
fn a_launched_stone_flies_and_can_be_taken_back() {
    let mut e = floor();
    let cells = block(IVec3::new(20, 20, 40), IVec3::ONE, ids::STONE);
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
    assert!(b.com_world().x > 30.0 * S && b.com_world().y < 8.0 * S, "landed at {:?}", b.com_world());
    assert_eq!(e.remove_body(id), Some(vec![(ids::STONE, 512)]));
    assert!(e.remove_body(id).is_none());
    for _ in 0..3 {
        e.step(&mut ());
    }
    assert!(e.sim.bodies.is_empty());
}

#[test]
fn edits_and_bodies_go_through_the_simulation() {
    let mut e = floor();
    let op = e.edit(EditShape::Box { min: dm(10, 5, 10), max: dm(12, 8, 12) }, ids::BRICK);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(dm(11, 7, 11)), ids::BRICK);
    assert!(!e.take_uploads().is_empty(), "the GPU mirror follows");
    e.undo(op);
    e.step(&mut ());
    assert_eq!(e.sim.world.material(dm(11, 7, 11)), AIR);
    let cells = block(IVec3::new(30, 30, 30), IVec3::new(3, 3, 1), ids::PLANKS);
    let id = e.spawn_body(&cells);
    for _ in 0..120 {
        e.step(&mut ());
    }
    let b = e.sim.bodies.iter().find(|b| b.id == id).expect("body");
    assert!(b.world_aabb().0.y < 7.0 * S, "fell to the floor: {}", b.world_aabb().0.y);
}

#[test]
fn flight_crosses_the_old_limit_and_shift_accelerates() {
    let mut e = floor();
    let start = Vec3::new(e.size().x as f32 + 199.0 * S, 35.0 * S, 0.0);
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
    let params = GenParams { chunks: dm(2, 8, 10), trees: false, bridge: false, ..Default::default() };
    let mut e = Engine::generate(params);
    e.walk_at(5.0 * S, 22.0 * S);
    e.camera.yaw = 0.0;
    e.key(&mut (), KeyCode::KeyS, true);
    for _ in 0..60 {
        e.step(&mut ());
    }
    let pl = e.player.as_ref().unwrap();
    assert!(pl.pos.x < -15.0 * S && pl.on_ground, "exterior feet at {:?}", pl.pos);
    // the land past the edge is in the world round the walker
    assert!(e.sim.world.is_loaded(pl.pos.floor().as_ivec3()));
    e.key(&mut (), KeyCode::KeyS, false);
    e.key(&mut (), KeyCode::KeyW, true);
    for _ in 0..90 {
        e.step(&mut ());
    }
    assert!(e.player.as_ref().unwrap().pos.x > 8.0 * S);
}

#[test]
fn rain_rings_reach_the_renderer_in_the_same_frame() {
    let mut world = World::with_chunks(dm(8, 1, 8));
    world.fill_box(IVec3::ZERO, dm(256, 2, 256), ids::STONE);
    world.fill_box(dm(0, 2, 0), dm(256, 4, 256), ids::WATER);
    let mut e = Engine::new(world).unwrap();
    e.camera.pos = dmf(128.0, 10.0, 128.0);
    e.input.captured = true;
    let digest = e.sim.digest();
    e.settings.rain = 1.0;
    e.frame(&mut (), 1.0 / 60.0);
    assert!(!e.effects.impacts.is_empty());
    for &[x, z, ..] in &e.effects.impacts {
        assert_eq!(e.sim.world.material(IVec3::new(x.floor() as i32, 4 * papinvox_core::RES - 1, z.floor() as i32)), ids::WATER);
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
    e.camera.pos = dmf(43.0, 12.0, 43.0);
    e.input.captured = true;
    let leaves = |e: &mut Engine| {
        let mut count = 0;
        for _ in 0..120 {
            e.effects.begin_frame();
            e.frame(&mut (), 1.0 / 60.0);
            for leaf in e.effects.emitters.iter().filter(|e| e.kind == Kind::Leaf) {
                assert_eq!(leaf.material, ids::LEAVES_PINK);
                assert!((29.0..30.0).contains(&(leaf.pos.y / S)), "just under the canopy: {}", leaf.pos.y / S);
                count += leaf.count;
            }
        }
        count
    };
    assert_eq!(leaves(&mut e), 0);
    e.edit(EditShape::Box { min: dm(0, 30, 0), max: dm(95, 32, 95) }, ids::LEAVES_PINK);
    e.step(&mut ());
    assert!(leaves(&mut e) > 0);
    e.settings.sway = 0.0;
    assert_eq!(leaves(&mut e), 0);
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
                e.edit(EditShape::Cell(dm(5, 5, 5)), ids::GLOW);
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
    assert_eq!(e.sim.world.material(dm(5, 5, 5)), ids::GLOW);
}

#[test]
fn a_world_below_the_origin_is_refused() {
    let mut w = World::new();
    w.ensure_chunk(dm(-1, 0, 0));
    assert!(Engine::new(w).is_err());
    assert!(Engine::new(World::new()).is_err());
}

#[test]
fn a_built_world_saves_and_loads_whole() {
    let mut e = floor();
    let op = e.edit(EditShape::Sphere { center: dm(30, 5, 30), radius: 3.0 * S }, ids::AIR);
    assert!(op > 0);
    e.spawn_body(&block(IVec3::new(50, 20, 50), IVec3::new(2, 1, 1), ids::STONE));
    for _ in 0..20 {
        e.step(&mut ());
    }
    let saved = e.sim.digest();
    let path = std::env::temp_dir().join(format!("papinvox-app-test-{}.vxs", std::process::id()));
    let bytes = e.save_to(&(), &path).expect("save");
    // change the world, then go back to the save
    e.edit(EditShape::Sphere { center: dm(60, 5, 60), radius: 4.0 * S }, ids::AIR);
    for _ in 0..20 {
        e.step(&mut ());
    }
    assert_ne!(e.sim.digest(), saved);
    e.load_from(&mut (), &path).expect("load");
    let _ = std::fs::remove_file(&path);
    assert_eq!(e.sim.digest(), saved);
    assert_eq!(e.sim.world.material(dm(30, 4, 30)), ids::AIR);
    assert_eq!(e.sim.world.material(dm(60, 4, 60)), ids::STONE);
    // a built world has no generator: the file holds every chunk
    assert!(bytes > 1000, "{bytes} B");
    // a save of another world is refused and the running one is kept
    let mut other = floor();
    other.origin.chunks = dm(4, 2, 3);
    assert!(other.load(&mut (), &e.save(&())).is_err());
}

#[test]
fn a_generated_world_saves_only_the_changes() {
    let p = GenParams { chunks: dm(3, 3, 3), trees: false, bridge: false, ..GenParams::default() };
    let mut e = Engine::generate(p.clone());
    let untouched = e.save(&()).len();
    let y = e.surface_y(320, 320).expect("ground");
    e.edit(EditShape::Sphere { center: IVec3::new(320, y, 320), radius: 4.0 * S }, ids::AIR);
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
    e.walk_at(40.0 * S, 40.0 * S);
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
    e.edit(EditShape::Cell(dm(10, 4, 10)), AIR);
    assert!(matches!(e.sounds.last().map(|s| s.sound), Some(Sound::Dig)));
    // switched off, only what the game plays itself
    e.controls.sounds = false;
    e.sounds.clear();
    e.edit(EditShape::Cell(dm(11, 4, 10)), AIR);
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
    fn save_data(&self, _: &Engine) -> Vec<u8> {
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
    let data = e.save(&());
    e.load(&mut g, &data).expect("load");
    assert_eq!(g.loaded, Some(0));
}

#[test]
fn a_falling_piece_thuds_once_it_lands() {
    let mut e = floor();
    // a 30 cm stone block 3 m above the floor
    let cells: Vec<_> = block(IVec3::new(40, 35, 40), IVec3::splat(3), ids::STONE);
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
    e.walk_at(40.0 * S, 40.0 * S);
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
    let walked = (e.player.as_ref().unwrap().pos.x - x0) / Engine::cells_per_metre();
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
    for z_chunks in [10, 4] {
        let mut e = Engine::generate(GenParams { chunks: IVec3::new(4, 8, z_chunks) * papinvox_core::RES, trees: false, bridge: false, ..Default::default() });
        let top = e.size().y as f32;
        let starts: &[(f32, f32)] = if z_chunks == 10 { &[(60.0, -20.0), (60.0, 250.0), (-100.0, 150.0)] } else { &[(60.0, 150.0)] };
        for &(x, over) in starts {
            e.player = None;
            let start = Vec3::new(x * S, top + over * S, 60.0 * S);
            e.camera = Camera::look_at(start, start + Vec3::X, 70.0);
            e.key(&mut (), KeyCode::KeyF, true);
            let y0 = e.player.as_ref().expect("walking").pos.y;
            for _ in 0..600 {
                e.step(&mut ());
            }
            let p = e.player.as_ref().unwrap();
            assert!(p.on_ground && p.pos.y < y0 - 50.0 * S && p.pos.y < top, "from {start:?}: feet {y0} to {:?}", p.pos);
        }
    }
}

#[test]
fn digging_and_building_on_the_far_land() {
    let params = GenParams { chunks: dm(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    // 10 m past the low x side, 1.5 m above the ground, looking down
    let (x, z) = (-100.0 * S, 60.0 * S);
    let eye = Vec3::new(x, far.ground_y(x, z) + 15.0 * S, z);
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
    let moved = Vec3::new(x - 120.0 * S, eye.y, z);
    e.camera = Camera::look_at(moved, moved - Vec3::Y + Vec3::X * 0.01, 70.0);
    for _ in 0..90 {
        e.step(&mut ());
    }
    e.wait_lod();
    assert_eq!(e.near().unwrap().world.material(deeper.cell), ids::STONE, "kept");
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR, "kept");
    // and a save holds them
    let bytes = e.save(&());
    let mut back = Engine::generate(GenParams { chunks: dm(4, 8, 10), trees: false, bridge: false, ..Default::default() });
    back.load(&mut (), &bytes).expect("loads");
    assert_eq!(back.sim.world.material(deeper.cell), ids::STONE, "saved");
    assert_eq!(back.sim.world.material(h.cell), AIR, "saved");
}

#[test]
fn water_poured_past_the_box_flows_and_is_drawn() {
    let params = GenParams { chunks: dm(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-120.0 * S, 60.0 * S);
    let ground = far.ground_y(x, z);
    let eye = Vec3::new(x, ground + 30.0 * S, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 60.0);
    e.walk_at(x, z);
    for _ in 0..30 {
        e.step(&mut ());
    }
    e.wait_lod();
    let at = Vec3::new(x + 20.0 * S, ground + 12.0 * S, z).as_ivec3();
    let before = e.sim.water.total();
    e.edit(EditShape::Box { min: at, max: at + dm(20, 20, 20) }, ids::WATER);
    e.step(&mut ());
    assert!(e.sim.water.total() > before, "water went in");
    for _ in 0..240 {
        e.step(&mut ());
    }
    // it fell and spread on the ground
    let wet = |w: &World| {
        let mut n = 0;
        for dz in (-640..640).step_by(4) {
            for dx in (-640..640).step_by(4) {
                for y in (ground as i32 - 240)..(ground as i32 + 240) {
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
