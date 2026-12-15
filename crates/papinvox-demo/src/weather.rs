//! Regional snow follows the world clock. The cover is independent of the
//! number of flakes drawn, so a slow frame never delays a thaw.
use super::*;

#[derive(Default)]
pub(super) struct Weather {
    mode: Mode,
    cost: f32,
    remainder: f32,
}

#[derive(Default, Clone, Copy)]
enum Mode {
    #[default]
    Regional,
    Shower {
        start: u64,
        offset: f32,
    },
    Thaw {
        start: u64,
        offset: f32,
        cover: f32,
    },
}

fn ease(t: f32) -> f32 {
    let u = t.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

// Same field as cold_belt in air.wgsl, in metres.
pub(super) fn cold(x: f32, z: f32) -> f32 {
    let s = ((x - 40.) * 0.038 + 0.32 * (z * 0.052).sin() + 0.12 * (z * 0.18).sin()).sin();
    ease((s + 0.19) / 0.51)
}

impl Mode {
    /// Precipitation, accumulated cover and climate offset.
    fn sample(self, tick: u64, regional: bool) -> [f32; 3] {
        let elapsed = |start| tick.saturating_sub(start) as f32 / 60.;
        match self {
            Self::Regional if regional => {
                let t = (tick % (150 * 60)) as f32 / 60.;
                let flakes = ease(t / 5.) * ease((55. - t) / 12.);
                let cover = ease(t / 47.) * ease((120. - t) / 52.);
                [flakes, cover, 0.]
            }
            Self::Regional => [0.; 3],
            Self::Shower { start, offset } => {
                let t = elapsed(start);
                [ease((t + 0.5) / 2.) * ease((23. - t) / 4.), ease(t / 18.) * ease((45. - t) / 16.), offset]
            }
            Self::Thaw { start, offset, cover } => [0., cover * ease(1. - elapsed(start) / 10.), offset],
        }
    }
}

impl Weather {
    pub(super) fn cycle(&mut self, e: &mut Engine) {
        self.mode = match self.mode {
            Mode::Regional => {
                e.status = e.ui_text("Local snow test   F12 to thaw").into();
                Mode::Shower { start: e.sim.tick, offset: e.camera.pos.x / Engine::cells_per_metre() - 80. }
            }
            Mode::Shower { offset, .. } => {
                e.status = e.ui_text("Thaw   F12 for regional weather").into();
                Mode::Thaw { start: e.sim.tick, offset, cover: e.settings.snow[0] }
            }
            Mode::Thaw { .. } => {
                e.status = e.ui_text("Regional weather").into();
                Mode::Regional
            }
        };
    }

    fn restore_region(&mut self, tick: u64) {
        let over = match self.mode {
            Mode::Regional => false,
            Mode::Shower { start, .. } => tick.saturating_sub(start) >= 45 * 60,
            Mode::Thaw { start, .. } => tick.saturating_sub(start) >= 10 * 60,
        };
        if over {
            self.mode = Mode::Regional;
            self.remainder = 0.;
        }
    }

    fn budget(&mut self, dt: f32, amount: f32) -> u32 {
        if dt <= 0. {
            return 0;
        }
        self.cost += (dt - self.cost) * (dt * 3.).min(1.);
        // 1100 flakes/s on a fast display, 180/s under pressure. Bound
        // catch-up too, so a stall cannot produce a burst of particles.
        let rate = 1100. - 920. * ease((self.cost - 0.016) / 0.018);
        self.remainder += amount * rate * dt.min(0.04);
        let n = self.remainder.floor();
        self.remainder -= n;
        n as u32
    }

    pub(super) fn frame(&mut self, e: &mut Engine) {
        self.restore_region(e.sim.tick);
        let m = Engine::cells_per_metre();
        let eye = e.camera.pos / m;
        let [fall, cover, offset] = self.mode.sample(e.sim.tick, e.origin.scene == Scene::Vale);
        let local = fall * cold(eye.x - offset, eye.z);
        e.settings.snow = [cover, local, offset];
        let n = self.budget(e.settings.dt, local);
        if n == 0 {
            return;
        }
        let wind = e.settings.wind.clamp_length_max(2.) * 0.34;
        let drift = Vec3::new(wind.x, 0., wind.y);
        e.effects.emit(Emitter {
            kind: Kind::Snow,
            count: n,
            // Bias the small simulation volume toward the view. Keep
            // enough behind the eye for quick turns.
            pos: (eye + e.camera.forward() * 2.3 + Vec3::Y * 2.8 - drift * 1.5) * m,
            spread: Vec3::new(6., 4.5, 6.) * m,
            vel: (drift - Vec3::Y * 1.42) * m,
            jitter: 0.29 * m,
            up: 0.,
            ring: 0.,
            size: (m * 0.026).round().max(1.) as u32,
            material: 0,
            life: (2.5, 6.5),
        });
    }
}

/// Fixed seed and cameras for visual and performance comparisons of the
/// automatic cycle. No local override or editing of the landscape.
pub(super) fn capture(p: GenParams, dir: &str, native: bool) {
    use papinvox_app::{MenuPage, Offscreen};
    use papinvox_core::gen::{column, stream_center_z};
    std::fs::create_dir_all(dir).expect("capture directory");
    let App { mut e, mut demo } = App::with_params(p);
    let size = if native { (1920, 1080) } else { (1280, 720) };
    println!("weather and construction at {}x{}", size.0, size.1);
    e.gpu_info.output_size = size;
    e.input.captured = true;
    e.wait_lod();
    let mut gpu = Offscreen::new(&mut e, size, &Config::default()).expect("graphics");
    let save = |gpu: &Offscreen, name: &str| write_bmp(&format!("{dir}/{name}.bmp"), size.0, size.1, &gpu.read_rgba()).unwrap();
    e.open_menu(MenuPage::Game);
    for _ in 0..10 {
        gpu.draw_frame(&mut e, &mut demo, 0., 0.);
    }
    save(&gpu, "atlas");
    demo.menu_button(&mut e, 10);
    gpu.draw_frame(&mut e, &mut demo, 0., 0.);
    save(&gpu, "create");
    e.resume_menu();
    e.controls.editing = false;
    e.controls.carrying = false;
    let m = Engine::cells_per_metre();
    let stream = |x: f32| Vec3::new(x * m, demo.params.wl() as f32, stream_center_z(&demo.params, x * m));
    let cold_place = stream(55.);
    let high = stream(30.) + Vec3::new(-13., 27., 29.) * m;
    let vista = Camera::look_at(high, stream(33.), 68.);
    let spot = cold_place + Vec3::Z * 5.1 * m;
    let ground = column(&demo.params, spot.x as i32, spot.z as i32).0.max(demo.params.wl()) as f32;
    let bank = Camera::look_at(spot.with_y(ground + 3.8 * m), stream(48.), 64.);
    let spawn = e.camera.clone();
    for (name, cam, secs) in [
        ("spawn", &spawn, 0),
        ("valley", &vista, 0),
        ("belt", &vista, 48),
        ("winter", &bank, 42),
        ("still", &bank, 64),
        ("thaw", &bank, 95),
        ("spring", &bank, 125),
    ] {
        e.camera = cam.clone();
        e.wait_lod();
        // Seek only the demo clock. No simulation ticks run between stills.
        e.sim.tick = secs * 60;
        let mut samples = Vec::new();
        let mut passes = [0.; 4];
        let mut measured = 0;
        for i in 0..210 {
            let t = Instant::now();
            gpu.draw_frame(&mut e, &mut demo, 0., 1. / 60.);
            gpu.gfx.device.poll(wgpu::Maintain::Wait);
            if i >= 150 {
                samples.push(t.elapsed().as_secs_f64() * 1000.);
                if let Some(p) = gpu.gfx.renderer.pass_times(&gpu.gfx.device) {
                    measured += 1;
                    for (sum, ms) in passes.iter_mut().zip([p.trace, p.particles, p.taa, p.blit]) {
                        *sum += ms;
                    }
                }
            }
        }
        samples.sort_by(f64::total_cmp);
        save(&gpu, name);
        if measured > 0 {
            let [trace, fx, taa, blit] = passes.map(|sum| sum / f64::from(measured));
            println!("  mean GPU ms: trace {trace:.2} particles {fx:.2} TAA {taa:.2} blit {blit:.2}");
        }
        println!("{name} {:?}: p50 {:.2} p95 {:.2} ms", e.settings.snow, samples[29], samples[56]);
    }
    if demo.params.scene != Scene::Vale {
        return;
    }
    // Use the actual landing, including the surrounding flora, for a
    // second pass at the construction preview and the finished timber.
    e.sim.tick = 0;
    e.camera = spawn;
    e.controls.editing = true;
    e.input.captured = true;
    e.equip_tool(papinvox_app::Tool::Modules);
    e.wait_lod();
    let pad = papinvox_core::gen::vale_landing(&demo.params);
    let mut capture = |e: &mut Engine, demo: &mut Demo, name: &str| {
        for _ in 0..if name == "cabin-snow" { 150 } else { 32 } {
            gpu.draw_frame(e, demo, 0., 1. / 60.);
        }
        save(&gpu, name);
    };
    capture(&mut e, &mut demo, "landing");
    super::build_shots::assemble(&mut e, &mut demo, pad, |e, demo, name| {
        if matches!(name, "preview" | "placed" | "window" | "span" | "arch") {
            capture(e, demo, name);
        }
    });
    e.controls.editing = false;
    let centre = pad.as_vec3();
    e.camera = Camera::look_at(centre + Vec3::new(3.8, 2.6, -6.1) * m, centre + Vec3::Y * 1.55 * m, 58.);
    capture(&mut e, &mut demo, "cabin");
    e.view.render_scale = Some(0.5);
    capture(&mut e, &mut demo, "cabin-half");
    e.view.render_scale = Some(0.75);
    capture(&mut e, &mut demo, "cabin-75");
    e.view.render_scale = Some(1.);
    demo.key(&mut e, KeyCode::F12, true);
    e.sim.tick += 15 * 60;
    capture(&mut e, &mut demo, "cabin-snow");
    e.camera = Camera::look_at(centre + Vec3::new(4.4, 6.4, -6.3) * m, centre + Vec3::Y * 1.55 * m, 51.);
    capture(&mut e, &mut demo, "roof-snow");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snowfall_stops_before_the_ground_thaws() {
        let at = |s: u64| Mode::Regional.sample(60 * s, true);
        assert_eq!(at(0), [0.; 3]);
        assert!(at(17)[0] > 0.9 && at(17)[1] < 0.5);
        assert_eq!(at(60), [0., 1., 0.]);
        assert!(at(90)[1] > 0. && at(90)[1] < 1.);
        assert_eq!(at(120), [0.; 3]);
        assert_eq!(at(177), at(27));
        assert_eq!(Mode::Regional.sample(600, false), [0.; 3]);
        assert_eq!(cold(17.4, 28.), 0.);
        assert_eq!(cold(58., 28.), 1.);
        for x in -300..300 {
            assert!((cold(x as f32, 15.) - cold(x as f32 + 0.1, 15.)).abs() < 0.02);
        }
    }

    #[test]
    fn local_test_returns_to_regional_weather() {
        let mut w = Weather { mode: Mode::Shower { start: 120, offset: 15. }, ..Default::default() };
        w.restore_region(46 * 60);
        assert!(matches!(w.mode, Mode::Shower { .. }));
        w.restore_region(47 * 60);
        assert!(matches!(w.mode, Mode::Regional));
        w.mode = Mode::Thaw { start: 10, offset: 2., cover: 0.73 };
        assert_eq!(w.mode.sample(10, false)[1], 0.73);
        w.restore_region(610);
        assert!(matches!(w.mode, Mode::Regional));
    }

    #[test]
    fn slow_frames_shed_flakes_and_pause_emits_none() {
        let mut w = Weather::default();
        let mut count = |fps| (0..fps).map(|_| w.budget(1. / fps as f32, 1.)).sum::<u32>();
        let fast = count(90);
        count(24);
        let slow = count(24);
        assert!(fast > 1050 && slow < 210);
        assert_eq!(w.budget(0., 1.), 0);
    }
}
