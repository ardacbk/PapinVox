//! Repeatable menu and gameplay captures using the interactive renderer.
use super::*;
use papinvox_app::{MenuPage, MouseButton, Offscreen, Tool};

pub(super) fn capture(p: GenParams, dir: &str) {
    std::fs::create_dir_all(dir).expect("field shot directory");
    let film = std::env::args().any(|arg| arg == "--frames");
    if film {
        std::fs::create_dir_all(format!("{dir}/frames")).expect("frame directory");
    }
    let mut app = App::with_params(p);
    let (e, d) = (&mut app.e, &mut app.demo);
    let size = (1280, 720);
    e.gpu_info.output_size = size;
    e.wait_lod();
    let mut gpu = Offscreen::new(e, size, &Config::default()).expect("graphics");
    if e.origin.scene.woodland() {
        e.walk_from_camera();
    }
    let save = |gpu: &Offscreen, name: &str| {
        write_bmp(&format!("{dir}/{name}.bmp"), size.0, size.1, &gpu.read_rgba()).expect("write field shot");
    };
    let record = |gpu: &Offscreen, tag: &str, i: usize| {
        if film {
            save(gpu, &format!("frames/{tag}-{i:03}"));
        }
    };
    e.set_setting("ui.language", "en");
    for (page, name) in [(MenuPage::World, "home-en"), (MenuPage::Tools, "field-en"), (MenuPage::Settings, "settings-en")] {
        e.open_menu(page);
        for _ in 0..8 {
            gpu.draw_frame(e, d, 0., 1. / 60.);
        }
        save(&gpu, name);
    }
    e.set_setting("ui.language", "tr");
    for (page, name) in [
        (MenuPage::World, "home"),
        (MenuPage::Quick, "quick"),
        (MenuPage::Tools, "field"),
        (MenuPage::Workshop, "workshop"),
        (MenuPage::Inventory, "materials"),
        (MenuPage::Box, "selection"),
        (MenuPage::Settings, "settings"),
        (MenuPage::Controls, "controls"),
        (MenuPage::Game, "map"),
        (MenuPage::Saves, "saves"),
        (MenuPage::Exit, "exit"),
    ] {
        e.open_menu(page);
        for _ in 0..if page == MenuPage::World { 12 } else { 2 } {
            gpu.draw_frame(e, d, 0., 1. / 60.);
        }
        save(&gpu, name);
        if page == MenuPage::Box {
            e.clipboard = Some(std::sync::Arc::new(Engine::skiff_plan(e.origin.res)));
            gpu.draw_frame(e, d, 0., 0.);
            save(&gpu, "model");
            e.clipboard = None;
        }
        if page == MenuPage::Game {
            for (id, tag) in [(1, "route"), (23, "plans"), (25, "river-cup"), (10, "generate")] {
                d.menu_button(e, id);
                gpu.draw_frame(e, d, 0., 1. / 60.);
                save(&gpu, tag);
            }
            d.menu_button(e, 14);
            d.menu_button(e, 24);
        }
    }
    e.resume_menu();
    struct Loading;
    impl Game for Loading {
        fn frame(&mut self, e: &mut Engine, _: f32) {
            use papinvox_app::LoadStep::*;
            papinvox_app::draw_loading(&mut e.ui, &[("Terrain", Done), ("Growing the forest", Now), ("Water", Later)], 2.0);
        }
    }
    e.controls.editing = false;
    e.controls.carrying = false;
    gpu.draw_frame(e, &mut Loading, 0., 0.);
    save(&gpu, "loading");
    e.controls.editing = true;
    e.controls.carrying = true;
    for (tool, name) in [(Tool::Sculpt, "play"), (Tool::Earth, "earth"), (Tool::Axe, "axe"), (Tool::Lantern, "lantern"), (Tool::Level, "grader")] {
        e.equip_tool(tool);
        for _ in 0..6 {
            gpu.draw_frame(e, d, 0., 1. / 60.);
        }
        save(&gpu, name);
    }
    e.fly();
    if e.origin.scene.woodland() {
        clearing(e, d, &mut gpu, &save, &record);
        if std::env::args().any(|v| v == "--sculpt") {
            return;
        }
        crossing(e, d, &mut gpu, &save);
    }
    let m = Engine::cells_per_metre();
    let x = e.origin.size().x as f32 * 0.5 - 8.0 * m;
    let centre = Vec3::new(x, e.origin.wl() as f32, papinvox_core::gen::stream_center_z(&e.origin, x));
    e.camera = Camera::look_at(centre + Vec3::new(-2.8, 2.4, 1.0) * m, centre, 64.0);
    e.equip_tool(Tool::Skiff);
    for _ in 0..8 {
        gpu.draw_frame(e, d, 0., 1. / 60.);
    }
    save(&gpu, "launch");
    e.mouse(d, MouseButton::Left, true);
    e.mouse(d, MouseButton::Left, false);
    let mut first = None;
    let mut last = None;
    for i in 0..128 {
        if i == 28 {
            e.key(d, KeyCode::KeyW, true);
        }
        if i == 76 {
            e.key(d, KeyCode::KeyD, true);
        }
        if i == 94 {
            e.key(d, KeyCode::KeyD, false);
        }
        e.step(d);
        if i == 1 {
            first = e.vessel().map(|b| b.com_world());
        }
        if i % 3 == 0 {
            gpu.draw_frame(e, d, 0., 1. / 20.);
            record(&gpu, "boat", i);
        }
        if i == 27 || i == 72 || i == 126 {
            save(
                &gpu,
                if i == 27 {
                    "aboard"
                } else if i == 72 {
                    "rowing"
                } else {
                    "turn"
                },
            );
        }
        if i == 27 && e.aboard() {
            e.open_game_page();
            d.menu_button(e, 25);
            gpu.draw_frame(e, d, 0., 0.);
            save(&gpu, "course");
            e.resume_menu();
            e.key(d, KeyCode::F8, true);
            e.key(d, KeyCode::F8, false);
            println!("River cup: {}", if e.status.is_empty() { "ready" } else { &e.status });
        }
        if i == 45 {
            save(&gpu, "race");
            if e.status.is_empty() {
                e.key(d, KeyCode::F8, true);
                e.key(d, KeyCode::F8, false);
            }
        }
        if i == 72 {
            last = e.vessel().map(|b| b.linvel.length());
        }
    }
    e.key(d, KeyCode::KeyW, false);
    if let (Some(p), Some(b)) = (first, e.vessel()) {
        println!("Skiff travel {:.2} m, cruising speed {:.2} m/s", p.distance(b.com_world()) / m, last.unwrap_or_default());
    } else {
        println!("Launch failed: {}", e.status);
    }
}

fn forest_patch(e: &Engine) -> Option<IVec3> {
    use papinvox_core::gen::column;
    use papinvox_core::material::ids;
    let r = e.origin.res;
    let m = Engine::cells_per_metre();
    let start = e.camera.pos.floor().as_ivec3();
    // Find an unobstructed patch within the starting forest. Use the
    // generated terrain and all the usual hit tests for the actual edits.
    let mut site = None;
    let mut score = 0;
    let mut visible = 0;
    for i in 1..1024 {
        let theta = i as f32 * 2.4;
        let offset = (Vec3::new(theta.cos(), 0., theta.sin()) * m * 0.55 * (i as f32).sqrt()).as_ivec3();
        let p = start + offset;
        if p.x < 12 * r || p.z < 12 * r {
            continue;
        }
        let (y, mat) = column(&e.origin, p.x, p.z);
        if mat != ids::GRASS || y < e.origin.wl() + 3 * r {
            continue;
        }
        let at = IVec3::new(p.x, y - 1, p.z);
        let target = at.as_vec3() + Vec3::new(0.5, 0.99, 0.5);
        if ![Vec3::new(-1.7, 2., 1.6), Vec3::new(-2.7, 2.4, 2.6)].into_iter().all(|v| {
            let eye = target + v * m;
            e.grid().raycast(eye, (target - eye).normalize(), 4096).hit().is_some_and(|h| h.cell == at && h.normal == IVec3::Y && h.material == ids::GRASS)
        }) {
            continue;
        }
        visible += 1;
        let mut points = 0;
        for x in -3..=3 {
            for z in -3..=3 {
                let c = at + IVec3::new(x * 3 * r, 30 * r, z * 3 * r);
                let o = c.as_vec3() + Vec3::splat(0.5);
                if e.grid().raycast(o, Vec3::NEG_Y, 4096).hit().is_some_and(|h| papinvox_core::field::terrain(h.material) && (h.cell.y - y).abs() < 5 * r) {
                    points += if x * x + z * z < 5 { 4 } else { 1 };
                }
            }
        }
        if points > score {
            site = Some(at);
            score = points;
        }
    }
    println!("Ground exposed at {visible} sites, best score {score}");
    site
}

fn clearing(e: &mut Engine, d: &mut Demo, gpu: &mut Offscreen, save: &impl Fn(&Offscreen, &str), record: &impl Fn(&Offscreen, &str, usize)) {
    use papinvox_core::gen::column;
    let r = e.origin.res;
    let m = Engine::cells_per_metre();
    let Some(site) = forest_patch(e) else {
        println!("No clearing near the trail");
        return;
    };
    let p = site.as_vec3() + Vec3::new(0.5, 0.99, 0.5);
    println!("Field site {:?} m", p / m);
    let photo = |e: &mut Engine, d: &mut Demo, gpu: &mut Offscreen, name: &str| {
        for _ in 0..6 {
            gpu.draw_frame(e, d, 0., 0.);
        }
        save(gpu, name);
    };
    let click = |e: &mut Engine, d: &mut Demo, b: MouseButton| {
        e.status.clear();
        e.mouse(d, b, true);
        e.mouse(d, b, false);
        let start = Instant::now();
        e.step(d);
        println!("{:?} {:?}: {:.2} ms, strokes {}, {}", e.tool(), b, start.elapsed().as_secs_f64() * 1000., e.sim.strokes.len(), e.status);
    };
    e.camera = Camera::look_at(p + Vec3::new(-1.7, 2.0, 1.6) * m, p, 60.);
    if std::env::args().any(|v| v == "--sculpt") {
        let original = e.camera.clone();
        e.equip_tool(Tool::Glow);
        click(e, d, MouseButton::Left);
        e.camera = Camera::look_at(p + Vec3::new(-0.94, 0.97, 1.31) * m, p + Vec3::Y * 0.30 * m, 56.);
        photo(e, d, gpu, "crystal");
        if e.status.is_empty() && e.undo_last() {
            e.step(d);
        }
        e.status.clear();
        e.equip_tool(Tool::Sculpt);
        e.camera = original.clone();
        photo(e, d, gpu, "bank");
        for (b, tag, n) in [(MouseButton::Right, "grow", 25), (MouseButton::Left, "bore", 45)] {
            let mut times = Vec::new();
            let c = &mut e.sim.counters;
            c.max_edit_us = 0;
            c.max_rigid_us = 0;
            c.max_support_us = 0;
            c.max_water_us = 0;
            c.max_stream_us = 0;
            let changes = e.sim.counters.cells_changed;
            e.mouse(d, b, true);
            for i in 0..n {
                let start = Instant::now();
                e.step(d);
                times.push(start.elapsed().as_micros());
                gpu.draw_frame(e, d, 0., 1. / 60.);
                record(gpu, tag, i);
            }
            times.sort_unstable();
            println!("{tag} simulation step (us) p50 {} p95 {} max {}", times[n / 2], times[n * 95 / 100], times[n - 1]);
            e.mouse(d, b, false);
            let c = &e.sim.counters;
            println!(
                "{tag} phase maxima (us) edit {} support {} water {} rigid {} stream {}",
                c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us
            );
            println!("{tag} changed {} cells", e.sim.counters.cells_changed - changes);
            photo(e, d, gpu, tag);
            e.camera = Camera::look_at(p + Vec3::new(1.75, 1.03, 1.43) * m, p + Vec3::Y * 0.29 * m, 56.);
            photo(e, d, gpu, &format!("{tag}-side"));
            e.camera = original.clone();
        }
        return;
    }
    e.equip_tool(Tool::Earth);
    photo(e, d, gpu, "before");
    click(e, d, MouseButton::Left);
    for i in 0..33 {
        e.step(d);
        gpu.draw_frame(e, d, 0., 1. / 60.);
        if i % 2 == 0 {
            record(gpu, "earth", i);
        }
        if i == 7 {
            save(gpu, "shaping");
        }
    }
    photo(e, d, gpu, "hollow");
    if e.sim.world.material(site) == AIR {
        let mut roots = 0;
        let mut min_drop = i32::MAX;
        for z in -3 * r..=3 * r {
            for x in -3 * r..=3 * r {
                if x * x + z * z > (3 * r).pow(2) {
                    continue;
                }
                let q = site + IVec3::new(x, 0, z);
                let y = column(&e.origin, q.x, q.z).0 - 1;
                let drop = (0..=10 * r).find(|dy| papinvox_core::field::terrain(e.sim.world.material(q.with_y(y - dy)))).unwrap_or(10 * r);
                min_drop = min_drop.min(drop);
                if drop == 0 {
                    roots += 1;
                }
            }
        }
        println!("Bowl centre: minimum drop {min_drop} cells, {roots} unchanged columns within 30 cm");
        let mark = e.history.len();
        click(e, d, MouseButton::Right);
        for i in 0..30 {
            e.step(d);
            gpu.draw_frame(e, d, 0., 1. / 60.);
            if i % 2 == 0 {
                record(gpu, "raise", i);
            }
        }
        photo(e, d, gpu, "raised");
        if e.history.len() > mark {
            e.undo_last();
            e.step(d);
        }
        e.undo_last();
        e.step(d);
    }
    for (tool, name) in [(Tool::Trail, "path"), (Tool::Garden, "flowers"), (Tool::Lantern, "lamp"), (Tool::Grove, "tree")] {
        e.equip_tool(tool);
        let mark = e.history.len();
        if tool == Tool::Grove {
            e.camera = Camera::look_at(p + Vec3::new(-2.7, 2.4, 2.6) * m, p, 67.);
        }
        click(e, d, MouseButton::Left);
        if tool == Tool::Grove {
            e.camera = Camera::look_at(p + Vec3::new(-2.7, 1.75, 2.6) * m, p + Vec3::Y * m * 1.5, 66.);
        }
        let time = e.day;
        let sun = e.settings.sun_dir;
        if tool == Tool::Lantern {
            e.day = Some(papinvox_app::DayNight::at(20.2));
            e.camera = Camera::look_at(p + Vec3::new(-1.7, 1.35, 1.6) * m, p + Vec3::Y * m, 66.);
        }
        photo(e, d, gpu, name);
        e.day = time;
        e.settings.sun_dir = sun;
        if e.history.len() > mark && tool != Tool::Grove {
            e.undo_last();
            e.step(d);
        }
    }
    e.equip_tool(Tool::Axe);
    let cut = p + Vec3::Y * m * 0.60;
    e.camera = Camera::look_at(p + Vec3::new(-1.4, 1.25, 1.6) * m, cut, 60.);
    photo(e, d, gpu, "timber");
    click(e, d, MouseButton::Right);
    for i in 0..135 {
        e.step(d);
        if i == 14 {
            e.camera = Camera::look_at(p + Vec3::new(-2.7, 1.9, 2.8) * m, p + Vec3::Y * m * 1.15, 67.);
        }
        if i % 3 == 0 {
            gpu.draw_frame(e, d, 0., 1. / 20.);
            record(gpu, "axe", i);
        }
        if i == 6 {
            save(gpu, "swing");
        }
        if i == 48 {
            save(gpu, "falling");
        }
    }
    photo(e, d, gpu, "felled");
    println!("Felled {} cells, {} bodies", e.sim.counters.detached_cells, e.sim.bodies.len());
}

// Exercise both clicks on real banks, including the plants at the waterline.
// Looking down from above each footing keeps this independent of the HUD.
fn crossing(e: &mut Engine, d: &mut Demo, gpu: &mut Offscreen, save: &impl Fn(&Offscreen, &str)) {
    use papinvox_core::gen::{column, stream_center_z};
    let r = e.origin.res;
    let m = Engine::cells_per_metre();
    let mid = e.origin.size().x / 2 - 80 * r;
    let mut tries = 0;
    let shore = |e: &Engine, x: i32, sign: i32| {
        let z = stream_center_z(&e.origin, x as f32) as i32;
        (5..=81).find_map(|i| {
            let z = z + i * sign * r;
            let y = column(&e.origin, x, z).0 - 1;
            if !(r..=17 * r).contains(&(y - e.origin.wl())) {
                return None;
            }
            let q = IVec3::new(x, y, z);
            if !papinvox_core::field::terrain(e.sim.world.material(q)) {
                return None;
            }
            let target = q.as_vec3() + Vec3::new(0.5, 0.99, 0.5);
            let eye = target + Vec3::new(-0.05, 2.5, -sign as f32 * 0.24) * m;
            let h = e.grid().raycast(eye, (target - eye).normalize(), 4096).hit()?;
            (h.cell == q && h.normal == IVec3::Y).then_some((target, eye))
        })
    };
    let mut last = String::new();
    for offset in std::iter::once(0).chain((1..36).flat_map(|i| [i, -i])) {
        let x = mid + offset * 5 * r;
        let Some((a, eye_a)) = shore(e, x, -1) else { continue };
        let Some((b, eye_b)) = shore(e, x, 1) else { continue };
        if (a.y - b.y).abs() * 3. > (a.z - b.z).abs() {
            continue;
        }
        let mark = e.history.len();
        e.equip_tool(Tool::Bridge);
        tries += 1;
        let click = |e: &mut Engine, d: &mut Demo, button| {
            e.mouse(d, button, true);
            e.mouse(d, button, false);
            e.step(d);
        };
        e.camera = Camera::look_at(eye_a, a, 65.);
        click(e, d, MouseButton::Left);
        let centre = a.lerp(b, 0.5);
        // Pick a viewpoint along the river, keeping the line of sight
        // to the arch clear of the trees on the outside of the bend.
        let eye = [-1., 1., -0.7, 0.7, -0.45, 0.45]
            .into_iter()
            .find_map(|s| {
                let cx = centre.x + s * a.distance(b).max(3.6 * m) * 0.77;
                let eye = Vec3::new(cx, centre.y + 0.32 * a.distance(b) + m, stream_center_z(&e.origin, cx));
                let dir = centre - eye;
                (e.grid().raycast(eye, dir.normalize(), 4096).hit().is_none_or(|h| h.t > dir.length() * 0.92)).then_some(eye)
            })
            .unwrap_or(centre + Vec3::new(-0.35, 0.9, 0.0) * a.distance(b));
        if tries == 1 {
            e.camera = Camera::look_at(centre + Vec3::Y * m * 2.9, b, 90.);
            for _ in 0..6 {
                gpu.draw_frame(e, d, 0., 0.);
            }
            save(gpu, "bridge-guide");
        }
        e.camera = Camera::look_at(eye_b, b, 65.);
        e.status.clear();
        click(e, d, MouseButton::Left);
        if e.history.len() <= mark {
            last.clone_from(&e.status);
            println!("Span at {:.1} m, width {:.2} m: {last}", x as f32 / m, a.distance(b) / m);
            click(e, d, MouseButton::Right);
            continue;
        }
        assert_eq!(e.history.len(), mark + 1);
        e.equip_tool(Tool::Beacon);
        println!("Bridge: {:.2} m between {:?} and {:?}, {tries} bank pairs tested", a.distance(b) / m, a / m, b / m);
        e.camera = Camera::look_at(eye, centre + Vec3::Y * 0.68 * m, 68.);
        for _ in 0..10 {
            gpu.draw_frame(e, d, 0., 0.);
        }
        save(gpu, "bridge");
        e.camera = Camera::look_at(b + Vec3::Y * 1.95 * m, centre + Vec3::Y * 0.95 * m, 71.);
        for _ in 0..8 {
            gpu.draw_frame(e, d, 0., 0.);
        }
        save(gpu, "deck");
        e.undo_last();
        e.step(d);
        return;
    }
    println!("No crossing after {tries} bank pairs: {last}");
}

/// Measure the game-side cost of moving a patch of forest in both
/// directions. Include both mirrors, undo and effects, but no GPU time.
pub(super) fn earth_trial(p: GenParams) {
    let mut app = App::with_params(p);
    let (e, d) = (&mut app.e, &mut app.demo);
    e.gpu_info.output_size = (1280, 720);
    e.wait_lod();
    e.walk_from_camera();
    e.resume_menu();
    e.fly();
    e.equip_tool(Tool::Earth);
    let Some(site) = forest_patch(e) else {
        println!("No exposed patch");
        return;
    };
    let m = Engine::cells_per_metre();
    let target = site.as_vec3() + Vec3::new(0.5, 0.99, 0.5);
    e.camera = Camera::look_at(target + Vec3::new(-1.7, 2., 1.6) * m, target, 60.);
    let step = |e: &mut Engine, d: &mut Demo| {
        while !e.sim.step_ready() {
            std::thread::yield_now();
        }
        e.step(d);
        e.take_uploads();
    };
    for _ in 0..32 {
        step(e, d);
    }
    for _ in 0..5 {
        let mark = e.history.len();
        for button in [MouseButton::Left, MouseButton::Right] {
            e.status.clear();
            let c = &mut e.sim.counters;
            c.max_tick_us = 0;
            c.max_edit_us = 0;
            c.max_support_us = 0;
            c.max_water_us = 0;
            c.max_rigid_us = 0;
            let before = c.cells_changed;
            e.mouse(d, button, true);
            e.mouse(d, button, false);
            let start = Instant::now();
            step(e, d);
            let wall = start.elapsed().as_micros();
            let c = &e.sim.counters;
            println!(
                "Earth {button:?}: {} cells in {wall} us (sim {}, edit {}, support {}, water {}, rigid {}), {}",
                c.cells_changed - before,
                c.max_tick_us,
                c.max_edit_us,
                c.max_support_us,
                c.max_water_us,
                c.max_rigid_us,
                e.status
            );
            for _ in 0..32 {
                step(e, d);
            }
        }
        for _ in mark..e.history.len() {
            e.undo_last();
            step(e, d);
        }
        for _ in 0..16 {
            step(e, d);
        }
        assert_eq!(e.sim.world.material(site), papinvox_core::material::ids::GRASS);
    }
}

/// Smooth random heights, -1 to 1, one lump per unit. Never repeats.
fn bumps(x: f32, y: f32, seed: u32) -> f32 {
    let (a, b) = (x.floor(), y.floor());
    let ease = |t: f32| t * t * (3. - 2. * t);
    let (s, t) = (ease(x - a), ease(y - b));
    let at = |i: i32, j: i32| papinvox_core::rng::hash2(seed, a as i32 + i, b as i32 + j) as f32 / u32::MAX as f32 * 2. - 1.;
    let row = |j| at(0, j) * (1. - s) + at(1, j) * s;
    row(0) * (1. - t) + row(1) * t
}

// Fixed views of a cut bank, including a flat section and stair steps.
// Use the same world dimensions in metres at all four resolutions.
pub(super) fn surfaces(dir: &str) {
    use papinvox_core::{material::ids, world::World};
    std::fs::create_dir_all(dir).expect("surface shot directory");
    let r = papinvox_core::res();
    let m = (10 * r) as f32;
    let mut world = World::with_chunks(IVec3::new(4, 2, 2) * r);
    // A well-lit board sample beside the same stone, earth and brick bank.
    world.fill_box(IVec3::new(96, 1, 31) * r, IVec3::new(124, 31, 33) * r, ids::PLANKS);
    world.fill_box(IVec3::new(108, 1, 29) * r, IVec3::new(110, 30, 31) * r, ids::POST);
    world.fill_box(IVec3::new(96, 20, 29) * r, IVec3::new(124, 22, 31) * r, ids::BEAM_X);
    for x in 0..96 * r {
        let u = x as f32 / m;
        let h = ((3.1 + 0.12 * (3. * u).cos()) * m) as i32;
        for y in 0..h {
            let v = y as f32 / m;
            let cut = 0.42 * bumps(u * 0.9, v * 0.9, 1) + 0.18 * bumps(u * 2.7, v * 2.7, 2) + 0.07 * bumps(u * 7.3, v * 7.3, 3);
            let front = ((3.1 + (cut + v * 0.27) * (7.1 - u).clamp(0., 1.)) * m) as i32;
            let mat = if y >= h - r {
                ids::GRASS
            } else if u < 3.2 {
                ids::STONE
            } else if u < 5.2 {
                ids::DIRT
            } else if u < 7.1 {
                ids::SANDSTONE
            } else {
                ids::BRICK
            };
            world.fill_box(IVec3::new(x, y, front), IVec3::new(x + 1, y + 1, front + 3 * r), mat);
        }
    }
    world.fill_box(IVec3::ZERO, IVec3::new(96 * r, r, 64 * r), ids::GRASS);
    let mut e = Engine::new(world).unwrap();
    e.resume_menu();
    e.controls.editing = false;
    e.controls.carrying = false;
    e.settings.sun_dir = Vec3::new(-0.65, 0.84, -0.45).normalize();
    let size = (1280, 720);
    e.gpu_info.output_size = size;
    println!("Compiling surface shaders");
    let mut gpu = Offscreen::new(&mut e, size, &Config { looks: looks_arg(), ..Config::default() }).expect("graphics");
    gpu.gfx.renderer.set_live_times(false);
    println!("Rendering surfaces");
    for (name, x, z) in [("rock", 1.6, 1.6), ("soil", 4.15, 2.6), ("beds", 5.97, 2.51), ("wall", 8.25, 1.7), ("timber", 11.1, 1.72)] {
        e.camera = Camera::look_at(Vec3::new(x - 0.22, 1.86, z) * m, Vec3::new(x, 1.5, 3.5) * m, 60.);
        let mut trace = Vec::new();
        for i in 0..32 {
            gpu.draw_frame(&mut e, &mut (), 0., 1. / 60.);
            let t = gpu.gfx.renderer.pass_times(&gpu.gfx.device);
            trace.extend(t.filter(|_| i >= 16).map(|t| t.trace));
        }
        trace.sort_by(f64::total_cmp);
        println!("{name}: trace pass {:.2} ms", trace.get(trace.len() / 2).copied().unwrap_or(0.));
        write_bmp(&format!("{dir}/{name}.bmp"), size.0, size.1, &gpu.read_rgba()).unwrap();
    }
}

/// The recipe file of `--looks FILE`.
pub(super) fn looks_arg() -> Option<PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == "--looks").and_then(|i| args.get(i + 1)).map(PathBuf::from)
}

/// Every solid material as a rough 3 m block in daylight, four to a picture.
/// `--looks FILE` tries another recipe file without building it in.
pub(super) fn materials(dir: &str) {
    use papinvox_core::world::World;
    std::fs::create_dir_all(dir).expect("material shot directory");
    let r = papinvox_core::res();
    let m = (10 * r) as f32;
    let mats: Vec<_> = papinvox_core::material::catalog().iter().filter(|m| !m.transparent).map(|m| (m.id, m.key)).collect();
    let looks = looks_arg();
    let mut shown = None;
    for (page, group) in mats.chunks(4).enumerate() {
        let mut world = World::with_chunks(IVec3::new(4, 2, 2) * r);
        for x in 0..128 * r {
            let mat = group[((x / (32 * r)) as usize).min(group.len() - 1)].0;
            let u = x as f32 / m;
            for y in 0..36 * r {
                let v = y as f32 / m;
                // steep below, a broken slope above, like a natural bank
                let z = 2.6 + 0.3 * bumps(u * 0.8, v * 0.8, 4) + 0.12 * bumps(u * 2.9, v * 2.9, 5) + (v - 2.2).max(0.) * 1.3;
                world.fill_box(IVec3::new(x, y, (z * m) as i32), IVec3::new(x + 1, y + 1, 64 * r), mat);
            }
        }
        let mut e = Engine::new(world).unwrap();
        e.resume_menu();
        e.controls.editing = false;
        e.controls.carrying = false;
        e.settings.sun_dir = Vec3::new(-0.55, 0.8, -0.6).normalize();
        e.camera = Camera::look_at(Vec3::new(6.4, 2.4, -2.5) * m, Vec3::new(6.4, 1.75, 3.) * m, 42.);
        let size = (1920, 720);
        e.gpu_info.output_size = size;
        let config = Config { looks: looks.clone(), ..Config::default() };
        let gpu = shown.insert(Offscreen::new(&mut e, size, &config).expect("graphics"));
        for _ in 0..16 {
            gpu.draw_frame(&mut e, &mut (), 0., 1. / 60.);
        }
        write_bmp(&format!("{dir}/{page:02}.bmp"), size.0, size.1, &gpu.read_rgba()).unwrap();
        println!("{page:02}: {}", group.iter().map(|g| g.1).collect::<Vec<_>>().join(", "));
    }
}
