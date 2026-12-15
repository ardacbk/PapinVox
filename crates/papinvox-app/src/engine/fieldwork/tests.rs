use super::*;

fn valley(pond: bool) -> Engine {
    let mut w = World::with_chunks(IVec3::new(4, 2, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(128, 17, 96), ids::DIRT);
    w.fill_box(IVec3::new(0, 17, 0), IVec3::new(128, 18, 96), ids::GRASS);
    if pond {
        w.fill_box(IVec3::new(12, 3, 10), IVec3::new(118, 18, 88), ids::WATER);
    }
    let mut e = Engine::new(w).unwrap();
    e.input.captured = true;
    e.gpu_info.output_size = (1280, 720);
    e.camera = Camera::look_at(Vec3::new(13.5, 34.0, 42.5), Vec3::new(45.5, 17.5, 42.5), 67.0);
    e
}

fn tap(e: &mut Engine, b: MouseButton) {
    e.mouse(&mut (), b, true);
    e.mouse(&mut (), b, false);
    e.step(&mut ());
}

fn point(e: &mut Engine, at: IVec3) {
    let p = at.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(p + Vec3::new(0.01, 29.0, 0.01), p, 67.0);
}

#[test]
fn earth_moves_material_and_swaps_back_to_the_previous_tool() {
    let mut e = valley(false);
    let top = IVec3::new(63, 17, 48);
    point(&mut e, top);
    e.equip_tool(Tool::Earth);
    let before = e.sim.world.material_counts();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    assert_eq!(e.sim.world.material(top), AIR);
    assert_eq!(e.sim.world.material_counts(), before);
    assert!(e.surface_y(63, 48).unwrap() < 17);
    assert!((71..75).any(|x| e.surface_y(x, 48).unwrap() > 17));
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.history.len(), 2);
    assert_eq!(e.sim.world.material_counts(), before);
    assert!(e.surface_y(63, 48).unwrap() >= 17);
    e.equip_tool(Tool::Axe);
    e.key(&mut (), KeyCode::KeyR, true);
    assert_eq!(e.tool(), Tool::Earth);
    e.key(&mut (), KeyCode::KeyR, false);
    e.mouse(&mut (), MouseButton::Middle, true);
    e.mouse(&mut (), MouseButton::Middle, false);
    e.select_material(1);
    assert_eq!(e.tool(), Tool::Build);
}

#[test]
fn axe_fells_a_planted_tree_but_will_not_dig_the_ground() {
    let mut e = valley(false);
    let top = IVec3::new(64, 17, 48);
    point(&mut e, top);
    e.equip_tool(Tool::Axe);
    tap(&mut e, MouseButton::Right);
    assert!(e.history.is_empty());
    e.equip_tool(Tool::Grove);
    // Stand clear of the canopy.
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0, 0.02), aim, 68.0);
    tap(&mut e, MouseButton::Left);
    assert!(timber(e.sim.world.material(top + IVec3::Y * 5)));
    e.equip_tool(Tool::Axe);
    let face = top.as_vec3() + Vec3::new(0.5, 6.5, 0.5);
    e.camera = Camera::look_at(face - Vec3::X * 18.0, face, 68.0);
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
    for _ in 0..300 {
        if e.sim.bodies.iter().any(|b| b.solid > 500) {
            break;
        }
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    assert_eq!(e.sim.world.material(top), ids::GRASS);
    assert!(e.sim.bodies.iter().any(|b| b.solid > 500), "a connected crown must fall, not {:?}", e.sim.bodies.iter().map(|b| b.solid).collect::<Vec<_>>());
}

#[test]
fn bridge_spans_two_banks_undoes_as_one_and_does_not_replace_a_house() {
    let mut e = valley(true);
    e.equip_tool(Tool::Bridge);
    let a = IVec3::new(10, 17, 25);
    let b = IVec3::new(119, 17, 47);
    let before = e.sim.world.material_counts();
    for p in [a, b] {
        point(&mut e, p);
        tap(&mut e, MouseButton::Left);
    }
    assert_eq!(e.history.len(), 1, "{}", e.status);
    assert_eq!(e.sim.world.material(IVec3::new(64, 20, 36)), AIR, "the hull needs clearance below the arch");
    assert!(timber(e.sim.world.material(IVec3::new(64, 28, 36))));
    e.undo_last();
    e.step(&mut ());
    assert_eq!(before, e.sim.world.material_counts());
    let obstacle = IVec3::new(64, 28, 36);
    e.edit(EditShape::Box { min: obstacle, max: obstacle + IVec3::ONE }, ids::BRICK);
    e.step(&mut ());
    for p in [a, b] {
        point(&mut e, p);
        tap(&mut e, MouseButton::Left);
    }
    assert_eq!(e.sim.world.material(obstacle), ids::BRICK);
    assert_eq!(e.sim.world.material(IVec3::new(63, 28, 36)), AIR);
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
    assert!(b.com_world().x > first.x + 5.0);
    assert!(b.bow().z > 0.1);
    assert!(e.camera.pos.distance(b.com_world()) < 60.0);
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
    e.camera = Camera::look_at(pos + Vec3::new(1.0, 17.0, 12.0), pos, 65.0);
    tap(&mut e, MouseButton::Right);
    assert!(e.aboard(), "{}", e.status);
    assert_eq!(e.sim.bodies.len(), remaining);
    e.equip_tool(Tool::Earth);
    assert!(!e.aboard());
}

#[test]
fn four_launch_orientations_follow_the_tapered_end_and_dry_land_refuses() {
    for i in 0..4 {
        let p = Engine::skiff_plan(1).rotated_y(i);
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
    let cells: Vec<_> = (0..5).map(|x| (IVec3::new(42 + x, 18, 42), ids::LOG)).collect();
    e.spawn_body(&cells);
    e.camera = Camera::look_at(Vec3::new(8.5, 25.0, 42.5), Vec3::new(42.5, 18.5, 42.5), 70.0);
    e.equip_tool(Tool::Rope);
    tap(&mut e, MouseButton::Left);
    assert!(e.field.rope.is_some());
    e.input.wheel = 5.0;
    e.frame(&mut (), 1.0 / 60.0);
    for _ in 0..35 {
        e.step(&mut ());
    }
    assert!(e.sim.bodies[0].com_world().x < 33.0);
    e.equip_tool(Tool::Build);
    assert!(e.field.rope.is_none());
}

#[test]
fn waystone_checks_the_return_site_and_grappling_uses_the_walk_controller() {
    let mut e = valley(false);
    e.walk_at(28.0, 21.0);
    e.equip_tool(Tool::Beacon);
    let start = e.camera.pos;
    tap(&mut e, MouseButton::Left);
    e.walk_at(73.0, 21.0);
    let min = start.floor().as_ivec3() - IVec3::splat(2);
    e.edit(EditShape::Box { min, max: min + IVec3::splat(4) }, ids::STONE);
    e.step(&mut ());
    tap(&mut e, MouseButton::Right);
    assert!(e.camera.pos.x > 65.0);
    e.undo_last();
    e.step(&mut ());
    tap(&mut e, MouseButton::Right);
    assert!(e.camera.pos.distance(start) < 1.0);
    e.equip_tool(Tool::Hook);
    e.camera = Camera::look_at(start, Vec3::new(92.0, 17.0, 21.0), 68.0);
    tap(&mut e, MouseButton::Left);
    for _ in 0..30 {
        e.step(&mut ());
    }
    assert!(e.player.as_ref().unwrap().pos.x > 52.0);
    tap(&mut e, MouseButton::Right);
    assert!(e.field.hook.is_none());
}

#[test]
fn a_post_and_a_sapling_fit_a_bank_without_replacing_it() {
    for tool in [Tool::Lantern, Tool::Grove] {
        let mut e = valley(false);
        let p = IVec3::new(64, 17, 48);
        let lip = p - IVec3::X + IVec3::Y;
        e.edit(EditShape::Box { min: lip, max: lip + IVec3::ONE }, ids::DIRT);
        e.step(&mut ());
        let target = p.as_vec3() + Vec3::splat(0.5);
        e.camera = Camera::look_at(target + Vec3::new(0.02, 42.0, 0.02), target, 68.0);
        let before = e.sim.world.material_counts();
        e.equip_tool(tool);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(lip), ids::DIRT);
        assert_ne!(e.sim.world.material(p + IVec3::Y), AIR, "{tool:?} {}", e.status);
        e.undo_last();
        e.step(&mut ());
        assert_eq!(e.sim.world.material_counts(), before);
    }
}

#[test]
fn planting_snaps_clear_of_a_flower_and_respects_the_eye() {
    let mut e = valley(false);
    let top = IVec3::new(64, 17, 48);
    e.equip_tool(Tool::Grove);
    point(&mut e, top);
    tap(&mut e, MouseButton::Left);
    assert!(e.history.is_empty(), "do not plant a crown through the camera");
    let stem = top + IVec3::Y - IVec3::Z;
    e.edit(EditShape::Box { min: stem, max: stem + IVec3::new(1, 4, 1) }, ids::STEM);
    e.step(&mut ());
    let aim = top.as_vec3() + Vec3::splat(0.5);
    e.camera = Camera::look_at(aim + Vec3::new(0.02, 42.0, 0.02), aim, 67.0);
    let snapped = e.landing().expect("nearest clear space");
    assert_ne!(snapped, top);
    assert!((snapped - top).length_squared() <= 4);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(stem), ids::STEM);
    assert!(timber(e.sim.world.material(snapped + IVec3::Y)));
}

#[derive(Default)]
struct Expedition(Vec<u8>);

impl Game for Expedition {
    fn save_player(&self) -> bool {
        true
    }
    fn save_data(&self) -> Vec<u8> {
        self.0.clone()
    }
    fn load_data(&mut self, _: &mut Engine, data: &[u8]) {
        self.0 = data.to_vec();
    }
}

#[test]
fn player_roundtrip_keeps_feet_waystone_clock_and_game_payload() {
    let mut e = valley(false);
    e.walk_at(50., 51.);
    e.equip_tool(Tool::Beacon);
    tap(&mut e, MouseButton::Left);
    let camp = e.camera.pos;
    e.walk_at(18., 23.);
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
    let top = IVec3::new(63, 17, 48);
    e.enable_sculpting();
    point(&mut e, top);
    e.mouse(&mut (), MouseButton::Right, true);
    for _ in 0..9 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    assert_eq!(e.history.len(), 3);
    assert_eq!(e.surface_y(63, 48), Some(23));
    assert_eq!(e.site_material(top), ids::DIRT);
    assert_eq!(e.site_material(top + IVec3::Y * 6), ids::GRASS);
    assert_eq!(e.site_material(top + IVec3::new(6, 1, 0)), AIR);
    let shoulder = e.surface_y(67, 48).unwrap();
    assert!((18..23).contains(&shoulder));
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: false })));
    assert!(!e.sounds.iter().any(|s| matches!(s.sound, Sound::Dig | Sound::Place)));
    tap(&mut e, MouseButton::Left);
    assert!(e.surface_y(63, 48).unwrap() < 23);
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: true })));
    assert!(!e.sounds.iter().any(|s| matches!(s.sound, Sound::Dig | Sound::Place)));
    assert!(!e.effects.emitters.iter().any(|p| matches!(p.kind, Kind::Debris | Kind::Mote)));
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.surface_y(63, 48), Some(23));
}

#[test]
fn crystal_is_one_undoable_ground_object_even_with_the_button_held() {
    let mut e = valley(false);
    let top = IVec3::new(63, 17, 48);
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
    assert_eq!(e.site_material(top + IVec3::new(0, 6, -1)), ids::GLOW);
    assert_eq!(e.site_material(top + IVec3::new(3, 6, 3)), AIR);
    point(&mut e, top - IVec3::Z);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material_counts(), before);
}

#[test]
fn sculpting_wheel_edits_the_radius_and_still_rotates_plans() {
    let mut e = valley(false);
    e.enable_sculpting();
    e.input.wheel = -1.;
    e.frame(&mut (), 0.);
    assert_eq!(e.sculpt_radius(), 6 * res());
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
    let top = IVec3::new(63, 25, 48);
    let mut world = World::with_chunks(IVec3::new(4, 2, 3));
    world.fill_box(IVec3::ZERO, IVec3::new(128, 18, 96), ids::DIRT);
    world.fill_box(IVec3::new(56, 24, 41), IVec3::new(71, 26, 56), ids::DIRT);
    let mut e = Engine::new(world).unwrap();
    e.resume_menu();
    e.enable_sculpting();
    point(&mut e, top);
    e.input.set_key(KeyCode::ShiftLeft, true);
    assert_eq!(e.sculpt_target(false), Some((top - IVec3::Y, IVec3::NEG_Y)));
    for _ in 0..3 {
        tap(&mut e, MouseButton::Right);
    }
    for y in 18..=25 {
        assert_eq!(e.site_material(top.with_y(y)), ids::DIRT);
    }
    assert_eq!(e.site_material(top + IVec3::Y), AIR);
}

fn cliff() -> Engine {
    let mut w = World::with_chunks(IVec3::new(5, 3, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(160, 18, 96), ids::DIRT);
    w.fill_box(IVec3::new(0, 18, 0), IVec3::new(24, 90, 96), ids::STONE);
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
            e.camera = Camera::look_at(eye, from.lerp(to, i as f32 / ticks as f32), 67.);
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
    let eye = Vec3::new(110., 42., 48.5);
    let wall = Vec3::new(24., 55., 48.5);
    let out = Vec3::new(50., 18., 48.5);
    glide(&mut e, MouseButton::Right, eye, &[(wall, 40), (Vec3::new(50., 42., 48.5), 20), (out, 30), (out, 90)]);
    let solid = |x, y| e.site_material(IVec3::new(x, y, 48)) == ids::STONE;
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
    assert_eq!(e.site_material(IVec3::new(30, 50, 48)), AIR);
}

#[test]
fn a_joined_beam_rests_until_the_crosshair_moves() {
    let mut e = cliff();
    let eye = Vec3::new(110., 42., 48.5);
    let foot = Vec3::new(50., 18., 48.5);
    let path = [(Vec3::new(24., 50., 48.5), 60), (foot, 50), (foot, 120)];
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
    let eye = Vec3::new(60., 40., 48.5);
    glide(&mut e, MouseButton::Left, eye, &[(Vec3::new(24., 40., 48.5), 16), (Vec3::new(2., 29., 48.5), 40), (Vec3::new(2., 29., 48.5), 30)]);
    let open = |x: i32, y: i32| e.site_material(IVec3::new(x, y, 48)) == AIR;
    assert!(open(22, 39) && open(12, 34), "bored along the look");
    assert!(!open(6, 50) && !open(12, 56));
    assert!(e.sounds.iter().any(|s| matches!(s.sound, Sound::Clay { cut: true })));
}

#[test]
fn growth_never_reaches_the_player() {
    let mut e = cliff();
    let eye = Vec3::new(64.5, 36., 48.5);
    let wall = Vec3::new(24., 36., 48.5);
    glide(&mut e, MouseButton::Right, eye, &[(wall, 300)]);
    let near = IVec3::new(64, 36, 48);
    for i in 0..9 * 9 * 9 {
        assert_eq!(e.site_material(near + IVec3::new(i % 9, i / 9 % 9, i / 81) - IVec3::splat(4)), AIR);
    }
    assert_eq!(e.site_material(IVec3::new(40, 36, 48)), ids::STONE);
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
        e.catch_up_player(3.0 * DT);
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

#[test]
fn building_hotkeys_switch_tools_and_climb_the_entire_flight() {
    use papinvox_core::player::Player;
    let mut e = valley(false);
    e.enable_sculpting();
    let toggle = |e: &mut Engine| {
        e.input.set_key(KeyCode::ShiftLeft, true);
        assert!(e.menu_key(&mut (), KeyCode::KeyB, true));
        e.input.set_key(KeyCode::ShiftLeft, false);
    };
    toggle(&mut e);
    assert_eq!(e.tool(), Tool::Modules);
    e.action(&mut (), action::BRUSH_LARGER, true);
    assert!(e.field.kit.detail());
    e.action(&mut (), action::BRUSH_SMALLER, true);
    assert_eq!(e.field.kit.index, 9);
    e.action(&mut (), action::MATERIALS[4], true);
    assert_eq!(e.field.kit.index, 4);
    point(&mut e, IVec3::new(70, 17, 50));
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    // An upstairs floor touches the top tread. Walk from ground to
    // landing without jumping, at walking and running speeds.
    e.action(&mut (), action::MATERIALS[0], true);
    point(&mut e, IVec3::new(70, 17, 70));
    e.field.kit.scroll(24, true);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(70, 43, 70)), ids::PLANKS);
    for speed in [11., 25., 42., 60.] {
        let mut player = Player::new(Vec3::new(70., 18., 31.));
        for _ in 0..240 {
            player.step(&e.sim.world, Vec3::Z * speed, false, 1. / 60.);
            if player.pos.z >= 66. {
                break;
            }
        }
        assert!(player.pos.z >= 66. && player.pos.y >= 43.99, "speed {speed}, feet {:?}", player.pos);
    }
    toggle(&mut e);
    assert_eq!(e.tool(), Tool::Sculpt);
}

#[test]
fn refit_an_intact_wall_on_every_side_and_protect_manual_edits() {
    for normal in [IVec3::NEG_Z, IVec3::Z, IVec3::X, IVec3::NEG_X] {
        let mut e = valley(false);
        e.equip_tool(Tool::Modules);
        let middle = IVec3::new(70, 17, 50);
        let target = middle + normal * 9;
        point(&mut e, target);
        tap(&mut e, MouseButton::Left);
        e.field.kit.select(1);
        point(&mut e, target + IVec3::Y * 2);
        tap(&mut e, MouseButton::Left);
        let centre = target.with_y(31);
        let along = if normal.x != 0 { IVec3::Z } else { IVec3::X };
        let side = centre - along * 7;
        assert_eq!(e.sim.world.material(centre), ids::PLANKS);
        let aim = |e: &mut Engine, p: IVec3| {
            let pos = p.as_vec3() + Vec3::splat(0.5);
            e.camera = Camera::look_at(pos + normal.as_vec3() * 26., pos, 60.);
        };
        // A reload deliberately loses all knowledge of the last brush.
        let data = e.save(&());
        e.load(&mut (), &data).unwrap();
        e.equip_tool(Tool::Modules);
        e.input.captured = true;
        let n = e.history.len();
        aim(&mut e, centre);
        e.input.set_key(KeyCode::ShiftLeft, true);
        e.field.kit.select(3);
        e.kit_preview();
        assert!(e.field.kit.replacing && e.field.kit.reason.is_none());
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(centre), AIR);
        assert_eq!(e.sim.world.material(centre.with_y(24)), ids::PLANKS);
        assert_eq!(e.history.len(), n + 1);
        assert!(e.undo_last());
        e.step(&mut ());
        assert_eq!(e.sim.world.material(centre), ids::PLANKS);
        assert!(e.redo_last());
        e.step(&mut ());
        assert_eq!(e.sim.world.material(centre), AIR);
        aim(&mut e, side);
        e.field.kit.select(2);
        tap(&mut e, MouseButton::Middle);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(centre.with_y(24)), AIR);
        assert_eq!(e.sim.world.material(side), ids::BRICK);
        e.field.kit.select(1);
        // Do not close a doorway on the player.
        e.player = Some(papinvox_core::player::Player::new(centre.with_y(20).as_vec3()));
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(centre), AIR);
        e.player = None;
        aim(&mut e, side);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(centre), ids::BRICK);
        // One changed cell invalidates the panel. It must survive a click.
        e.edit(EditShape::Cell(centre), ids::STONE);
        e.step(&mut ());
        e.field.kit.select(3);
        e.kit_preview();
        assert_eq!(e.field.kit.reason, Some("Wall was edited"));
        let n = e.history.len();
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.history.len(), n);
        assert_eq!(e.sim.world.material(centre), ids::STONE);
    }
}

#[test]
fn match_and_dismantle_intact_parts_after_reload_without_losing_the_corner() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    let top = IVec3::new(70, 17, 50);
    point(&mut e, top);
    tap(&mut e, MouseButton::Left);
    e.field.kit.select(3);
    tap(&mut e, MouseButton::Middle);
    point(&mut e, top + IVec3::new(0, 2, -9));
    tap(&mut e, MouseButton::Left);
    e.field.kit.select(1);
    point(&mut e, top + IVec3::new(-9, 2, 0));
    tap(&mut e, MouseButton::Left);
    let data = e.save(&());
    e.load(&mut (), &data).unwrap();
    e.input.captured = true;
    e.equip_tool(Tool::Modules);
    let corner = IVec3::new(60, 29, 40);
    let wall = IVec3::new(60, 29, 50);
    let window = IVec3::new(70, 23, 40);
    assert_eq!(e.sim.world.material(corner), ids::POST);
    assert_eq!(e.sim.world.material(window), ids::BRICK);
    let aim = |e: &mut Engine| e.camera = Camera::look_at(Vec3::new(70.5, 23.5, 14.), window.as_vec3() + Vec3::splat(0.5), 60.);
    aim(&mut e);
    e.input.set_key(KeyCode::KeyX, true);
    e.kit_preview();
    assert_eq!(e.field.kit.target, Some((3, 1)));
    tap(&mut e, MouseButton::Middle);
    assert_eq!(e.field.kit.index, 3);
    assert_eq!(e.field.kit.stock(), ids::BRICK);
    let mark = e.history.len();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), mark + 1);
    assert_eq!(e.sim.world.material(corner), ids::POST);
    assert_eq!(e.sim.world.material(wall), ids::BRICK);
    assert_eq!(e.sim.world.material(window), AIR);
    assert_eq!(e.sim.world.material(window.with_y(19)), ids::BEAM_X);
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(window), ids::BRICK);
    assert!(e.redo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(window), AIR);
    // Even a single manual change protects the whole panel.
    e.edit(EditShape::Cell(wall), ids::STONE);
    e.step(&mut ());
    e.camera = Camera::look_at(Vec3::new(35., 26.5, 51.), Vec3::new(60., 26.5, 51.), 60.);
    let before = e.history.len();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), before);
    assert_eq!(e.sim.world.material(wall), ids::STONE);
    assert_eq!(e.sim.world.material(corner), ids::POST);
}

#[test]
fn repeated_floors_share_one_template_and_can_be_removed_individually() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    for x in [45, 65, 85] {
        point(&mut e, IVec3::new(x, 17, 46));
        tap(&mut e, MouseButton::Left);
    }
    let tiles: Vec<_> = e
        .sim
        .log
        .iter()
        .filter_map(|cmd| match &cmd.cmd {
            Command::Stamp { prefab, .. } => Some(prefab),
            _ => None,
        })
        .collect();
    assert_eq!(tiles.len(), 3);
    assert!(tiles.iter().all(|p| Arc::ptr_eq(p, tiles[0])));
    point(&mut e, IVec3::new(65, 19, 46));
    e.input.set_key(KeyCode::KeyX, true);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(65, 19, 46)), AIR);
    for x in [45, 85] {
        assert_eq!(e.sim.world.material(IVec3::new(x, 19, 46)), ids::PLANKS);
    }
}

#[test]
fn span_builds_a_rectangle_and_keeps_a_blocked_row_atomic() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    point(&mut e, IVec3::new(85, 17, 65));
    e.key(&mut (), KeyCode::KeyZ, true);
    e.key(&mut (), KeyCode::KeyZ, false);
    point(&mut e, IVec3::new(45, 17, 45));
    e.kit_preview();
    assert_eq!(e.field.kit.dimensions, Some((3, 2)));
    assert!(e.ui.blueprint.is_some());
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 1);
    for z in [45, 65] {
        for x in [45, 65, 85] {
            assert_eq!(e.sim.world.material(IVec3::new(x, 19, z)), ids::PLANKS);
        }
    }
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(45, 19, 45)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(85, 19, 65)), AIR);
    assert!(e.redo_last());
    e.step(&mut ());
    e.field.kit.select(1);
    let barrier = IVec3::new(70, 25, 40);
    e.edit(EditShape::Cell(barrier), ids::STONE);
    e.step(&mut ());
    point(&mut e, IVec3::new(45, 19, 41));
    e.kit_key(KeyCode::KeyZ);
    point(&mut e, IVec3::new(85, 19, 41));
    let mark = e.history.len();
    e.kit_preview();
    assert_eq!(e.field.kit.dimensions, Some((3, 1)));
    assert_eq!(e.field.kit.reason, Some("Space occupied"));
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), mark);
    assert_eq!(e.sim.world.material(IVec3::new(45, 25, 40)), AIR);
    e.edit(EditShape::Cell(barrier), AIR);
    e.step(&mut ());
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), mark + 2);
    for x in [45, 65, 85] {
        assert_eq!(e.sim.world.material(IVec3::new(x, 25, 40)), ids::PLANKS);
    }
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(IVec3::new(85, 25, 40)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(45, 25, 40)), AIR);
}

#[test]
fn second_page_has_a_walkable_arch_and_cancel_is_free() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    e.key(&mut (), KeyCode::KeyV, true);
    e.key(&mut (), KeyCode::KeyV, false);
    e.key(&mut (), KeyCode::Digit3, true);
    e.key(&mut (), KeyCode::Digit3, false);
    assert_eq!(e.field.kit.index, 13);
    point(&mut e, IVec3::new(70, 17, 41));
    e.kit_key(KeyCode::KeyZ);
    assert!(e.field.kit.spanning());
    tap(&mut e, MouseButton::Right);
    assert!(!e.field.kit.spanning());
    assert!(e.history.is_empty());
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(70, 38, 40)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(70, 40, 40)), ids::BEAM_X);
    assert_eq!(e.sim.world.material(IVec3::new(63, 38, 40)), ids::PLANKS);
    e.kit_key(KeyCode::KeyV);
    assert_eq!(e.field.kit.index, 2);
}

#[test]
fn a_lintel_starts_an_upper_floor_without_resetting_the_ground_plane() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    point(&mut e, IVec3::new(70, 17, 50));
    tap(&mut e, MouseButton::Left);
    e.field.kit.select(1);
    point(&mut e, IVec3::new(70, 19, 41));
    tap(&mut e, MouseButton::Left);
    e.field.kit.select(0);
    point(&mut e, IVec3::new(85, 17, 50));
    e.mouse(&mut (), MouseButton::Left, true);
    e.step(&mut ());
    e.camera = Camera::look_at(Vec3::new(70., 33., 14.), Vec3::new(70., 43., 40.), 60.);
    for _ in 0..12 {
        e.step(&mut ());
    }
    assert_eq!(e.sim.world.material(IVec3::new(70, 45, 50)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(85, 19, 50)), ids::PLANKS);
    e.mouse(&mut (), MouseButton::Left, false);
    e.kit_preview();
    assert_eq!(e.field.kit.reason, None);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(70, 45, 50)), ids::PLANKS, "{}", e.status);
    assert_eq!(e.sim.world.material(IVec3::new(70, 45, 30)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(70, 44, 41)), ids::BEAM_X);
    point(&mut e, IVec3::new(85, 44, 50));
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(85, 45, 50)), ids::PLANKS);
}

#[test]
fn house_edges_and_roof_snap_from_standing_height() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    point(&mut e, IVec3::new(70, 17, 50));
    // No simulation tick between these clicks.
    for _ in 0..2 {
        e.mouse(&mut (), MouseButton::Left, true);
        e.mouse(&mut (), MouseButton::Left, false);
    }
    e.step(&mut ());
    assert_eq!(e.history.len(), 1);
    e.field.kit.select(1);
    for (x, z) in [(70, 41), (61, 50)] {
        point(&mut e, IVec3::new(x, 19, z));
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(IVec3::new(x, 29, z)), ids::PLANKS);
    }
    e.field.kit.select(5);
    e.camera = Camera::look_at(Vec3::new(70., 33., 14.), Vec3::new(70., 38., 40.), 60.);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(70, 44, 40)), ids::BEAM_X);
    assert_eq!(e.sim.world.material(IVec3::new(70, 53, 58)), ids::BEAM_X);
    assert_eq!(e.sim.world.material(IVec3::new(70, 44, 20)), AIR);
}

#[test]
fn modular_floor_extends_level_walls_share_a_corner_and_detail_round_trips() {
    let mut e = valley(false);
    e.enable_sculpting();
    e.equip_tool(Tool::Modules);
    let top = IVec3::new(65, 17, 47);
    point(&mut e, top);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(top + IVec3::Y * 2), ids::PLANKS);
    point(&mut e, top + IVec3::X * 20);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(top + IVec3::X * 20 + IVec3::Y * 2), ids::PLANKS);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), 2, "a duplicate stamp must not consume undo");
    e.field.kit.scroll(-2, false);
    point(&mut e, IVec3::new(70, 19, 41));
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(70, 30, 40)), AIR);
    assert_eq!(e.sim.world.material(IVec3::new(70, 42, 40)), ids::BEAM_X);
    e.field.kit.scroll(-1, false);
    tap(&mut e, MouseButton::Right);
    point(&mut e, IVec3::new(61, 19, 49));
    tap(&mut e, MouseButton::Left);
    let post = IVec3::new(60, 31, 40);
    let sill = IVec3::new(60, 28, 49);
    assert_eq!(e.sim.world.material(post), ids::POST);
    assert_eq!(e.sim.world.material(sill), ids::BEAM_Z);
    assert_eq!(e.sim.world.material(sill + IVec3::Y), AIR);
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(post), ids::POST);
    assert_eq!(e.sim.world.material(sill), AIR);
    assert!(e.redo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(sill), ids::BEAM_Z);
    e.field.kit.scroll(4, false);
    assert!(e.field.kit.detail());
    let p = top + IVec3::Y * 2;
    point(&mut e, p);
    tap(&mut e, MouseButton::Middle);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(p), AIR);
    assert_eq!(e.sim.world.material(p + IVec3::X), ids::PLANKS);
    tap(&mut e, MouseButton::Right);
    assert_eq!(e.sim.world.material(p), ids::PLANKS);
    let data = e.save(&());
    e.load(&mut (), &data).unwrap();
    assert_eq!(e.sim.world.material(p), ids::PLANKS);
    assert_eq!(e.sim.world.material(sill), ids::BEAM_Z);
}

#[test]
fn dragging_three_tiles_is_one_reversible_gesture() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    let floor = |x| IVec3::new(x, 19, 47);
    point(&mut e, floor(45));
    e.mouse(&mut (), MouseButton::Left, true);
    for x in [45, 65, 85, 85] {
        point(&mut e, floor(x));
        for _ in 0..5 {
            e.step(&mut ());
        }
        assert_eq!(e.sim.world.material(floor(x)), ids::PLANKS);
    }
    e.mouse(&mut (), MouseButton::Left, false);
    assert_eq!(e.history.len(), 1);
    assert!(e.undo_last());
    e.step(&mut ());
    for x in [45, 65, 85] {
        assert_eq!(e.sim.world.material(floor(x)), AIR);
    }
    assert!(e.redo_last());
    e.step(&mut ());
    for x in [45, 65, 85] {
        assert_eq!(e.sim.world.material(floor(x)), ids::PLANKS);
    }
    // A held rotation never starts a new stroke or keeps spinning.
    e.mouse(&mut (), MouseButton::Right, true);
    for _ in 0..16 {
        e.step(&mut ());
    }
    e.mouse(&mut (), MouseButton::Right, false);
    assert_eq!(e.field.kit.adjustment().0, 90);
}

#[test]
fn free_aim_seats_rotated_beams_against_each_face() {
    let anchor = IVec3::new(70, 40, 48);
    for n in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
        for turn in 0..4 {
            let mut e = valley(false);
            e.edit(EditShape::Cell(anchor), ids::STONE);
            e.step(&mut ());
            e.equip_tool(Tool::Modules);
            e.input.set_key(KeyCode::AltLeft, true);
            e.field.kit.select(9);
            let p = anchor.as_vec3() + Vec3::splat(0.5);
            e.camera = Camera::look_at(p + n.as_vec3() * 21. + Vec3::splat(0.01), p, 60.);
            for _ in 0..turn {
                tap(&mut e, MouseButton::Right);
            }
            tap(&mut e, MouseButton::Left);
            let mat = if turn % 2 == 0 { ids::BEAM_X } else { ids::BEAM_Z };
            assert_eq!(e.sim.world.material(anchor + n), mat, "{n:?}, {turn}");
            assert_eq!(e.sim.world.material(anchor), ids::STONE);
            assert_eq!(e.sim.world.material(anchor - n), AIR);
        }
    }
}

#[test]
fn build_above_streamed_headroom_on_both_sides_of_the_origin() {
    let mut e = Engine::generate(GenParams { scene: Scene::Vale, trees: false, bridge: false, ..GenParams::default() });
    e.input.captured = true;
    e.equip_tool(Tool::Modules);
    // Start on a terrace one cell below the top of a chunk. Only one
    // air chunk above that row is allocated by the terrace edit.
    let terrace = IVec3::new(-20, e.size.y - 2, 40);
    e.edit(EditShape::Box { min: terrace, max: terrace + IVec3::new(40, 1, 20) }, ids::STONE);
    e.step(&mut ());
    point(&mut e, terrace);
    e.start_near(true);
    for x in [-10, 10] {
        let base = IVec3::new(x, terrace.y, 40);
        e.field.kit.select(1);
        point(&mut e, base);
        // A lifted plan reaches the next unallocated row of known air.
        assert!(!e.sim.world.is_loaded(base + IVec3::Y * 76), "test needs an unallocated row at {x}");
        e.field.kit.scroll(52, true);
        e.kit_preview();
        assert_eq!(e.field.kit.reason, None);
        e.field.kit.reset_level();
    }
    for x in [-10, 10] {
        let base = IVec3::new(x, terrace.y, 40);
        point(&mut e, base);
        e.field.kit.select(1);
        tap(&mut e, MouseButton::Left);
        let lintel = base + IVec3::Y * 24;
        assert_eq!(e.sim.world.material(lintel), ids::BEAM_X);
        let top = lintel + IVec3::Y * 24;
        point(&mut e, lintel);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(top), ids::BEAM_X);
        e.field.kit.select(5);
        point(&mut e, top);
        tap(&mut e, MouseButton::Left);
        assert_eq!(e.sim.world.material(top + IVec3::new(0, 11, 18)), ids::BEAM_X);
    }
    let data = e.save(&());
    e.load(&mut (), &data).unwrap();
    for x in [-10, 10] {
        assert_eq!(e.sim.world.material(IVec3::new(x, terrace.y + 59, 58)), ids::BEAM_X);
    }
}

#[test]
fn a_floor_can_cover_and_restore_a_fallen_leaf_but_not_a_tree() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    let p = IVec3::new(70, 18, 50);
    e.edit(EditShape::Cell(p), ids::LEAVES);
    e.step(&mut ());
    point(&mut e, p);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(p), ids::PLANKS);
    assert!(e.undo_last());
    e.step(&mut ());
    assert_eq!(e.sim.world.material(p), ids::LEAVES);
    e.edit(EditShape::Cell(p + IVec3::Y), ids::LEAVES);
    e.step(&mut ());
    point(&mut e, p + IVec3::X * 3);
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(p), ids::LEAVES);
    assert_eq!(e.sim.world.material(p + IVec3::Y), ids::LEAVES);
}

#[test]
fn building_respects_occupants_and_seats_on_uneven_ground() {
    let mut e = valley(false);
    e.equip_tool(Tool::Modules);
    e.edit(EditShape::Cell(IVec3::new(61, 18, 41)), ids::STONE);
    e.step(&mut ());
    point(&mut e, IVec3::new(65, 17, 47));
    e.player = Some(papinvox_core::player::Player::new(Vec3::new(73., 18., 52.)));
    let n = e.history.len();
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.history.len(), n);
    e.player = None;
    tap(&mut e, MouseButton::Left);
    assert_eq!(e.sim.world.material(IVec3::new(61, 18, 41)), ids::STONE);
    assert_eq!(e.sim.world.material(IVec3::new(61, 19, 41)), ids::BEAM_X);
    assert_eq!(e.sim.world.material(IVec3::new(65, 18, 47)), AIR);
}
