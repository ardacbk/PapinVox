//! Repeatable captures of the axe, the lines and the sculpting hand, taken
//! through the same input path as play.
use super::*;
use papinvox_app::{MouseButton, Offscreen, Tool};

struct Set {
    app: App,
    gpu: Offscreen,
    dir: String,
    size: (u32, u32),
}

impl Set {
    fn step(&mut self, ticks: usize) {
        for _ in 0..ticks {
            self.app.e.step(&mut self.app.demo);
        }
    }

    fn save(&mut self, name: &str) {
        // Let the chips in the air land.
        for _ in 0..70 {
            self.gpu.draw_frame(&mut self.app.e, &mut self.app.demo, 0., 1. / 60.);
        }
        write_bmp(&format!("{}/{name}.bmp", self.dir), self.size.0, self.size.1, &self.gpu.read_rgba()).expect("write tool shot");
    }

    fn look(&mut self, from: Vec3, at: Vec3) {
        self.app.e.camera = Camera::look_at(from, at, 65.);
    }

    fn hold(&mut self, b: MouseButton, down: bool) {
        self.app.e.mouse(&mut self.app.demo, b, down);
    }

    /// Hold the axe on a spot and report every change in what hangs loose.
    fn chop(&mut self, b: MouseButton, tag: &str, done: impl Fn(&Engine) -> bool) {
        self.hold(b, true);
        let mut worst = 0.;
        let first = self.app.e.sim.log.len();
        let blows = |e: &Engine| e.sim.log[first..].iter().filter(|c| matches!(&c.cmd, Command::Hew { .. } | Command::Stroke { .. })).count();
        let mut shown = 0;
        for _ in 0..1500 {
            let start = Instant::now();
            self.step(1);
            worst = f64::max(worst, start.elapsed().as_secs_f64() * 1000.);
            let n = blows(&self.app.e);
            if n > shown && n % 2 == 1 && n < 10 && self.app.e.sim.breaks.is_empty() {
                shown = n;
                self.hold(b, false);
                self.step(25);
                self.save(&format!("{tag}-{n}"));
                self.hold(b, true);
            }
            if !self.app.e.sim.breaks.is_empty() {
                println!("{tag}: the trunk gave way on blow {}", blows(&self.app.e));
            }
            if done(&self.app.e) {
                break;
            }
        }
        self.hold(b, false);
        let sim = &self.app.e.sim;
        let wood = sim.bodies.iter().filter(|b| b.solid_cells().any(|c| papinvox_core::field::timber(c.1))).map(|b| b.solid).collect::<Vec<_>>();
        println!("{tag}: {} blows, {} bodies, with wood {wood:?}, slowest tick {worst:.1} ms", blows(&self.app.e), sim.bodies.len());
        println!("edit {} support {} rigid {} us", sim.counters.max_edit_us, sim.counters.max_support_us, sim.counters.max_rigid_us);
    }
}

pub(super) fn capture(dir: &str) {
    std::fs::create_dir_all(dir).expect("tool shot directory");
    let r = papinvox_core::res();
    let m = (10 * r) as f32;
    let size = (1600, 900);
    let only = std::env::args().skip_while(|a| a != "--only").nth(1);
    let wanted = |name: &str| only.as_deref().is_none_or(|o| o == name);
    let fresh = || {
        let mut app = App::with_params(GenParams::specimens(r, false));
        app.e.gpu_info.output_size = size;
        app.e.input.captured = true;
        app.e.wait_lod();
        let gpu = Offscreen::new(&mut app.e, size, &Config::default()).expect("graphics");
        Set { app, gpu, dir: dir.into(), size }
    };
    let spots = papinvox_core::flora::specimens(&GenParams::specimens(r, false), false).1;
    if wanted("axe") {
        for (i, tag) in [(0, "tree"), (15, "plane")] {
            let mut s = fresh();
            let base = spots[i];
            let cut = base + Vec3::Y * m;
            s.look(cut + Vec3::new(-1.3, 0.6, -2.3) * m, cut);
            s.app.e.equip_tool(Tool::Axe);
            s.step(5);
            let big = 1000 * (r * r * r) as u64;
            s.chop(MouseButton::Left, tag, |e| e.sim.bodies.iter().any(|b| b.solid as u64 > big));
            s.save(&format!("{tag}-break"));
            s.step(60);
            s.look(cut + Vec3::new(-3.5, 1.4, -4.6) * m, cut + Vec3::Y * m);
            s.save(&format!("{tag}-falling"));
            s.step(110);
            s.look(cut + Vec3::new(-1.5, 1.2, -1.6) * m, cut - Vec3::Y * 0.2 * m);
            s.save(&format!("{tag}-stump"));
        }
    }
    let open = (spots[0] + spots[1]) * 0.5;
    if wanted("sculpt") {
        // An open meadow with one tall outcrop.
        let chunks = IVec3::new(15, 6, 12) * r / 4;
        let mut world = papinvox_core::world::World::with_chunks(chunks);
        let cells = (chunks * papinvox_core::world::CHUNK).as_vec3();
        let base = Vec3::new(cells.x * 0.4, 2. * m, cells.z * 0.5).round();
        let mut fill = |lo: Vec3, hi: Vec3, id| world.fill_box(lo.as_ivec3(), hi.as_ivec3(), id);
        use papinvox_core::material::ids::{DIRT, GRASS, STONE};
        fill(Vec3::ZERO, Vec3::new(cells.x, base.y - 1., cells.z), DIRT);
        fill(Vec3::new(0., base.y - 1., 0.), Vec3::new(cells.x, base.y, cells.z), GRASS);
        fill(base + Vec3::new(-3.4, -0.3, -2.) * m, base + Vec3::new(-1.2, 3.4, 2.) * m, STONE);
        let mut s = fresh();
        s.app.e = Engine::new(world).expect("meadow");
        s.app.e.gpu_info.output_size = size;
        s.app.e.input.captured = true;
        s.gpu = Offscreen::new(&mut s.app.e, size, &Config::default()).expect("graphics");
        s.app.e.enable_sculpting();
        let side = |s: &mut Set, name: &str| {
            s.look(base + Vec3::new(1.8, 2.1, -6.2) * m, base + Vec3::new(0.2, 1.3, 0.) * m);
            s.save(name);
        };
        let eye = base + Vec3::new(6.5, 2.3, -0.4) * m;
        let at = |x: f32, y: f32| base + Vec3::new(x, y, 0.) * m;
        s.glide(MouseButton::Right, eye, &[(at(-1.2, 2.4), 45), (at(1.2, 0.), 30), (at(1.2, 0.), 10)]);
        s.save("grow-eye");
        side(&mut s, "grow-half");
        s.glide(MouseButton::Right, eye, &[(at(1.2, 0.), 60)]);
        side(&mut s, "grow-done");
        let eye = base + Vec3::new(1.6, 2., -3.4) * m;
        let face = |x: f32, y: f32| base + Vec3::new(x, y, -2.) * m;
        s.glide(MouseButton::Left, eye, &[(face(-2.8, 2.2), 12), (face(-2.1, 1.1), 50), (face(-2.1, 1.1), 15)]);
        s.save("dig-eye");
        s.look(base + Vec3::new(-2.2, 1.8, -5.2) * m, face(-2.4, 1.6));
        s.save("dig-front");
    }
    if wanted("boat") {
        let mut s = fresh();
        let p = Engine::skiff_plan(r);
        let at = (open + Vec3::new(0., 0.1, -2.5) * m).as_ivec3();
        s.app.e.spawn_body(&p.cells_at(at));
        s.step(60);
        let c = s.app.e.sim.bodies[0].com_world();
        s.look(c + Vec3::new(0.2, 1.3, -1.7) * m, c + Vec3::new(0.1, 0.1, -0.5) * m);
        s.app.e.equip_tool(Tool::Axe);
        s.step(5);
        s.chop(MouseButton::Left, "boat", |e| e.sim.bodies.iter().filter(|b| b.solid > (20 * r * r * r) as usize).count() > 1);
        s.step(48);
        s.look(c + Vec3::new(0.9, 1.7, -2.2) * m, c);
        s.save("boat-broken");
    }
    if wanted("line") {
        let mut s = fresh();
        let trunk = spots[15] + Vec3::Y * 4. * m;
        s.app.e.walk_at(trunk.x - 8. * m, trunk.z - 3. * m);
        s.step(30);
        let eye = s.app.e.camera.pos;
        s.look(eye, trunk);
        s.app.e.equip_tool(Tool::Hook);
        s.step(30);
        s.save("hook-idle");
        s.hold(MouseButton::Left, true);
        s.hold(MouseButton::Left, false);
        s.step(6);
        s.save("hook-flight");
        s.step(22);
        s.save("hook-taut");
        s.step(25);
        s.save("hook-near");
        let mut s = fresh();
        let at = (open + Vec3::new(0., 0.2, -2.) * m).as_ivec3();
        let log: Vec<_> = (0..18 * r)
            .flat_map(|x| (0..9 * r * r).map(move |i| at + IVec3::new(x, i / (3 * r), i % (3 * r))))
            .map(|p| (p, papinvox_core::material::ids::LOG))
            .collect();
        s.app.e.spawn_body(&log);
        s.step(40);
        let c = s.app.e.sim.bodies[0].com_world();
        s.look(c + Vec3::new(-2.6, 1.4, -4.6) * m, c + Vec3::Y * 0.1 * m);
        s.app.e.equip_tool(Tool::Rope);
        s.step(30);
        s.hold(MouseButton::Left, true);
        s.hold(MouseButton::Left, false);
        s.step(30);
        s.save("tow-tight");
        for _ in 0..6 {
            s.app.e.input.wheel = -1.;
            s.app.e.frame(&mut s.app.demo, 1. / 60.);
        }
        s.step(30);
        s.save("tow-slack");
    }
}

impl Set {
    /// Glide the crosshair between points with a button held.
    fn glide(&mut self, b: MouseButton, eye: Vec3, path: &[(Vec3, usize)]) {
        let mut from = path[0].0;
        self.look(eye, from);
        self.hold(b, true);
        let mut times = vec![];
        for &(to, ticks) in path {
            for i in 1..=ticks {
                self.look(eye, from.lerp(to, i as f32 / ticks as f32));
                let start = Instant::now();
                self.step(1);
                times.push(start.elapsed().as_secs_f64() * 1000.);
                self.app.e.frame(&mut self.app.demo, 0.);
            }
            from = to;
        }
        self.hold(b, false);
        times.sort_by(f64::total_cmp);
        println!("stroke ticks: median {:.1} ms, worst {:.1} ms", times[times.len() * 7 / 8], times[times.len() - 1]);
        let c = &self.app.e.sim.counters;
        println!("edit {} support {} rigid {} water {} us", c.max_edit_us, c.max_support_us, c.max_rigid_us, c.max_water_us);
    }
}
