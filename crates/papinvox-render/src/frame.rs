//! One frame: its uniforms, and its passes in the order they run.

use super::*;
use crate::effects::EffectsStep;
use crate::renderer::{Groups, Renderer};
use papinvox_core::lod::MAX_LEVELS;

/// A pixel's size in fine cells where the coarse levels take over (1: a cell
/// is a pixel there; less hands over nearer, faster and blockier).
const HAND_OVER_PX: f32 = 0.8;

/// How far the tip of a tree goes in the hardest gusts: in still air, for each
/// m/s of wind and at most (10 cm).
const TREE_STIRS: f32 = 0.6;
const TREE_GIVES: f32 = 0.4;
const TREE_MOST: f32 = 5.0;

/// Points of the daylight kept round the eye, 40 cm apart (trace.wgsl
/// `DAY_N`).
const DAYLIGHT_N: [u32; 3] = [96, 48, 96];
/// How many points on it gets when it starts anew.
const DAYLIGHT_REACH: u32 = 40;
/// Frames the daylight looks again for walls after the land changed: any
/// 16 frames in a row look at every point once (trace.wgsl
/// `spread_daylight`), two such spans to be sure.
const DAYLIGHT_RECHECK_FRAMES: u32 = 32;

/// Daylight under cover round the eye (trace.wgsl `daylight`): it goes one
/// point further each frame.
pub(crate) struct Daylight {
    pub(crate) buf: wgpu::Buffer,
    /// Where the eye was when it was last spread.
    at: Option<Vec3>,
    /// Frames left in which points look again for walls built or dug (only
    /// the land changing moves them).
    recheck: u32,
}

/// What the daylight does in a frame.
#[derive(Clone, Copy, PartialEq)]
enum Spread {
    /// Nothing reads it.
    Not,
    /// From nothing (a start, a jump): as far as it reaches at once.
    Anew,
    /// A step on; `recheck`: some points look for walls again.
    On { recheck: bool },
}

impl Daylight {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let points = DAYLIGHT_N.iter().product::<u32>() as usize;
        Self { buf: storage_buffer(device, "daylight", points * 4), at: None, recheck: DAYLIGHT_RECHECK_FRAMES }
    }

    pub(crate) fn look_again(&mut self) {
        self.recheck = DAYLIGHT_RECHECK_FRAMES;
    }

    fn spread(&mut self, eye: Vec3, lit: bool) -> Spread {
        let recheck = self.recheck > 0;
        self.recheck = self.recheck.saturating_sub(1);
        if !lit {
            return Spread::Not;
        }
        let window = Vec3::from_array(DAYLIGHT_N.map(|n| (n * papinvox_core::RES as u32) as f32));
        if self.at.replace(eye).is_none_or(|at| (eye - at).abs().cmpgt(window).any()) {
            Spread::Anew
        } else {
            Spread::On { recheck }
        }
    }
}

/// Where a frame is seen from.
struct Eye {
    /// Grid-local cells.
    at: Vec3,
    forward: Vec3,
    rows: CamRows,
    /// Resolved over time, each frame through its own `jitter` (pixels).
    taa: bool,
    jitter: (f32, f32),
}

impl Eye {
    /// What grass can be in view.
    fn view(&self) -> grass::View {
        let [at, forward, right, up] = self.rows;
        let (right, up) = (Vec3::from_slice(&right), Vec3::from_slice(&up));
        // (a pixel or so wider, for the jitter)
        let (y, x) = (at[3] * 1.01, at[3] * forward[3] * 1.01);
        let side = |out: Vec3, tan: f32| self.forward * tan - out;
        grass::View { eye: self.at, sides: [side(right, x), side(-right, x), side(up, y), side(-up, y)] }
    }
}

impl Renderer {
    #[allow(clippy::too_many_arguments)]
    pub fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, cam: &Camera, aspect: f32, s: &FrameSettings, frame: u32) {
        self.render_frame(device, queue, target, cam, aspect, s, frame, None, None);
    }

    /// Draw the scene, optional ripple steps and HUD in a single submission.
    /// Ripple inputs are the global window centre, elapsed seconds and impacts.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        cam: &Camera,
        aspect: f32,
        s: &FrameSettings,
        frame: u32,
        ui: Option<&ui::Ui>,
        ripples: Option<(Vec3, f32, &[[f32; 4]])>,
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        if let Some((center, dt, impacts)) = ripples {
            self.encode_ripples(&mut enc, queue, center, dt, impacts);
        }
        // (a debug view shows what was traced, as it is)
        let shaded = s.debug_mode == 0;
        self.flames.carry(s);
        let eye = self.eye(cam, aspect, s.taa && shaded, frame);
        self.surfaces.flush(queue);
        let (key, colour, night) = key_light(s.sun_dir);
        self.lights.flicker(queue, s.time);
        let [object, object_size] = self.show_highlight(device, queue, s.highlight.as_ref());
        let spread = self.daylight.spread(eye.at, s.shadows && shaded);
        self.frames = self.frames.wrapping_add(1);
        let colour = colour * (1.0 - 0.75 * overcast(s));
        let (windows, due) = self.blow(eye.at, s);
        let params = Params {
            object,
            object_size,
            key_light: colour.extend(night).to_array(),
            gale: windows.gale,
            gale_before: windows.gale_before,
            eye_group: windows.eye_group,
            sway_at: windows.sway_at,
            ..self.params(&eye, key, spread, s, frame)
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        if self.lights.finish & papinvox_core::material::Finish::GLASS != 0 && self.screen.glaze(device) {
            self.groups = None;
        }
        let groups = self.groups(device);
        let px = self.screen.size.1 as f32 / (2.0 * eye.rows[0][3]);
        self.cloths.prepare(queue, &mut enc, &groups.cloths[0], (&eye.view(), px), (s.shows_sun() && s.shadows).then_some(key));
        self.trace(&mut enc, queue, &groups, &eye, key, spread, &due, s);
        if shaded {
            self.flames.prepare((device, queue, &mut enc), &self.look, &self.lights.flames, (eye.at, eye.forward), s);
            self.reflect.run(&mut enc, &self.screen, &groups.reflect, self.flames.reflections(), s.shafts, self.timer.as_ref());
            self.fx_clock = s.time;
            let step = EffectsStep { dt: s.dt, time: s.time, frame, air: self.air };
            self.effects.simulate(queue, &mut enc, &groups.effects[0], step, self.timer.as_ref());
            if s.grass {
                self.grass.update(queue, &mut enc, &groups.grass[0], &eye.view());
            }
            self.cloths.cut(&mut enc, &groups.cloths[1]);
            self.draw_effects(&mut enc, &groups, s.grass, s.under_water > 0.0);
        }
        if eye.taa {
            self.taa.run(&mut enc, queue, eye.rows, eye.jitter, self.timer.as_ref());
        } else {
            self.taa.forget();
        }
        self.present(device, queue, &mut enc, target, &groups, eye.taa, s, ui);
        let glazed = shaded && self.lights.finish != 0 && self.finish.is_some();
        let timed = self.timer.as_mut().is_some_and(|t| {
            t.finish(&mut enc, |part| match part {
                Timed::Trace | Timed::Blit => true,
                Timed::Particles => shaded,
                Timed::Glass => glazed,
                Timed::Water => shaded && s.under_water > 0.0,
                Timed::Taa => eye.taa,
            })
        });
        queue.submit(Some(enc.finish()));
        if let Some(t) = self.timer.as_ref().filter(|_| timed) {
            t.map();
        }
    }

    fn eye(&self, cam: &Camera, aspect: f32, taa: bool, frame: u32) -> Eye {
        let (forward, right, up) = cam.basis();
        let at = cam.pos - self.grid_origin_cells.as_vec3();
        // upscaling needs more sample positions per traced pixel
        let cycle = if self.screen.size == self.output_size { 8 } else { 16 };
        Eye {
            at,
            forward,
            rows: [at.extend((cam.fov_y * 0.5).tan()), forward.extend(aspect), right.extend(0.0), up.extend(0.0)].map(|r| r.to_array()),
            taa,
            jitter: if taa { taa_jitter(frame, cycle) } else { (0.0, 0.0) },
        }
    }

    /// The trees in this frame's wind, seen from `eye` (grid-local cells):
    /// see [`sway::Windows::place`].
    fn blow(&mut self, eye: Vec3, s: &FrameSettings) -> (Params, Vec<usize>) {
        let wind = s.wind + s.storm.gale;
        let tremor = s.storm.tremor.clamp(0.0, 1.0);
        let reach = (TREE_STIRS + TREE_GIVES * wind.length() * (1.0 + tremor)).min(TREE_MOST) * s.sway.clamp(0.0, 1.0);
        self.winds.state.blow(s.time, wind, reach * papinvox_core::RES as f32);
        let rows = self.lod.rows();
        self.winds.state.place(eye, |shift| rows.iter().any(|r| r[0][3] == shift as i32))
    }

    /// How hard a gust blows at `at` (grid-local cells) in the last frame's
    /// wind `wind` (m/s), 0 to 1: as the trees and the grass show it.
    pub fn gust_at(&self, at: Vec3, wind: glam::Vec2) -> f32 {
        let m = (at + self.grid_origin_cells.as_vec3()) * papinvox_core::VOXEL_M;
        self.winds.state.gust(glam::Vec2::new(m.x, m.z), wind.normalize_or(glam::Vec2::new(0.87, 0.49)))
    }

    /// The uniforms of a frame, but for the highlighted object, the colour of
    /// the key light and the trees in the wind.
    fn params(&self, eye: &Eye, key: Vec3, spread: Spread, s: &FrameSettings, frame: u32) -> Params {
        let origin = self.grid_origin_cells;
        let sun = s.sun_dir.normalize_or(Vec3::Y);
        let rain = s.liquid_rain();
        let snowfall = s.snow[1].clamp(0.0, 1.0).max(s.storm.snow);
        let cover = s.clouds.clamp(0.0, 1.0).max(overcast(s) * 0.9);
        let gale = s.storm.gale;
        let wind = (s.wind + gale).normalize_or(glam::Vec2::new(0.87, 0.49));
        let sway = s.sway.clamp(0.0, 1.0);
        let tremor = s.storm.tremor.clamp(0.0, 1.0);
        let detail = if eye.taa { (self.screen.size.1 as f32 / self.output_size.1 as f32).clamp(0.5, 1.0) } else { 1.0 };
        let (selected, normal) = match s.selected {
            Some((cell, normal)) => ((cell - origin).extend(if s.cube_brush { 2 } else { 1 }), normal),
            None => (glam::IVec4::ZERO, IVec3::ZERO),
        };
        let lights = &self.lights;
        // the near land first, as level 0, then the coarse levels
        let mut lod = [[0; 4]; 3 * (MAX_LEVELS + 1)];
        let near = self.near.rows().len();
        let levels = near + self.lod.rows().len();
        for (to, from) in lod.chunks_exact_mut(3).zip(self.near.rows().iter().chain(self.lod.rows())) {
            to.copy_from_slice(from);
        }
        let [cam_pos, cam_fwd, mut cam_right, mut cam_up] = eye.rows;
        cam_right[3] = sky_stride(self.screen.size.1) as f32;
        cam_up[3] = snowfall;
        Params {
            cam_pos,
            cam_fwd,
            cam_right,
            cam_up,
            sun_dir: key.extend(s.time).to_array(),
            sky: sun.extend(cover).to_array(),
            lights: lights.dims.extend(if s.glow_lights { lights.count as i32 } else { 0 }).to_array(),
            lights_f: [lights.cell, s.under_water, s.storm.flash.clamp(0.0, 1.0), rain],
            cloud_frame: cloud_place(origin, Vec3::ZERO, s).extend(s.storm.silt.clamp(0.0, 1.0)).to_array(),
            cloud_map: Clouds::corner(cloud_place(origin, eye.at, s), key).extend(0).extend(0).to_array(),
            lights_o: lights.origin.as_vec3().extend(if self.finish.is_some() { f32::from(lights.finish) } else { 0.0 }).to_array(),
            snow: [s.snow[0].clamp(0.0, 1.0), s.snow[2], origin.x as f32 * papinvox_core::VOXEL_M, origin.z as f32 * papinvox_core::VOXEL_M],
            sway: [
                0.5 * sway * (1.0 + 0.5 * rain + gale.length() / 12.0 + 1.6 * tremor).min(2.6),
                sway * (1.0 + gale.length() / 14.0 + 1.2 * tremor).min(2.6),
                wind.x,
                wind.y,
            ],
            // (which points of the daylight are looked at again this frame,
            // and whether any are)
            work: [(self.frames & 31) as i32, i32::from(spread == Spread::On { recheck: true }), 0, 0],
            grid_dims: self.grid_dims.extend(s.max_steps).to_array(),
            misc: [s.debug_mode, s.shadows as i32, s.ao as i32, self.mirror.body_count as i32],
            selected: selected.to_array(),
            sel_normal: normal.extend(s.brush_radius).to_array(),
            resolution: [self.screen.size.0, self.screen.size.1, if eye.taa { frame } else { 0 }, 0],
            ripple: self.ripples.window(),
            current: self.currents.places(self.grid_origin_cells),
            jitter: [eye.jitter.0, eye.jitter.1, f32::from(s.far_filter), f32::from(s.shafts)],
            lod_head: [levels as i32, near as i32, self.surfaces.epoch as i32, 0],
            lod_f: [HAND_OVER_PX, self.flames.carried.x, detail, self.flames.carried.y],
            lod,
            ..Default::default()
        }
    }

    /// The sun map, the light under cover, what each pixel sees and its
    /// shading.
    #[allow(clippy::too_many_arguments)]
    fn trace(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        groups: &Groups,
        eye: &Eye,
        key: Vec3,
        spread: Spread,
        due: &[usize],
        s: &FrameSettings,
    ) {
        let shaded = s.debug_mode == 0;
        let timer = self.timer.as_ref();
        let light = (s.shows_sun() && (s.shadows || s.shafts)).then_some((key, eye.at));
        let map_ran = self.sun.update(enc, queue, &groups.sun, light, timer);
        let trace = self.trace.near_glass(self.lights.finish & papinvox_core::material::Finish::GLASS != 0);
        let bodies = self.mirror.body_count;
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("trace"),
            // (with the water reflections that follow a shaded view)
            timestamp_writes: timer.filter(|_| !map_ran || !shaded).map(|t| t.compute(Timed::Trace, !map_ran, !shaded)),
        });
        if s.clouds > 0.0 || overcast(s) > 0.0 {
            self.clouds.run(&mut cp, &groups.clouds);
        }
        self.winds.run(&mut cp, &groups.winds, due);
        cp.set_bind_group(0, &groups.trace, &[]);
        let run = |cp: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline, (x, y): (u32, u32), z| {
            cp.set_pipeline(pipeline);
            cp.dispatch_workgroups(x, y, z);
        };
        let mark = |cp: &mut wgpu::ComputePass<'_>, query| {
            if let Some(t) = timer {
                t.mark(cp, query);
            }
        };
        if spread != Spread::Not {
            let [x, y, z] = DAYLIGHT_N.map(|n| n / 4);
            if spread == Spread::Anew {
                for _ in 0..DAYLIGHT_REACH {
                    run(&mut cp, trace.day.for_scene(0), (x / 2, y), 2 * z);
                }
            } else {
                run(&mut cp, trace.day.for_scene(0), (x / 2, y), z);
            }
            // 8 x 8 receivers a group, each shared by the pixels around it
            let probes = self.screen.groups(8 * sky_stride(self.screen.size.1));
            run(&mut cp, trace.sky.for_scene(bodies), probes, 1);
            run(&mut cp, trace.cover.for_scene(0), probes, 1);
        }
        mark(&mut cp, PRIMARY);
        if let Some(beams) = self.screen.beam_groups() {
            run(&mut cp, trace.beam.for_scene(bodies), beams, 1);
        }
        let pixels = self.screen.groups(8);
        run(&mut cp, trace.hit.for_scene(bodies), pixels, 1);
        run(&mut cp, trace.moving.for_scene(bodies), pixels, 1);
        mark(&mut cp, SHADING);
        run(&mut cp, trace.shade.for_scene(bodies), pixels, 1);
        mark(&mut cp, SHADED);
    }

    /// Particles, grass and flames, then glass and polished surfaces, and
    /// over all that the water the eye is in (`under_water`).
    fn draw_effects(&mut self, enc: &mut wgpu::CommandEncoder, groups: &Groups, grass: bool, under_water: bool) {
        let timer = self.timer.as_ref();
        let finish = self.finish.as_mut().zip(groups.finish.as_ref()).filter(|_| self.lights.finish != 0);
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.screen.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.screen.zbuf,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: if finish.is_some() || under_water { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.map(|t| t.render(Timed::Particles, false, true)),
                occlusion_query_set: None,
            });
            self.effects.draw(&mut rp, &groups.effects[1]);
            if grass {
                self.grass.draw(&mut rp, &groups.grass[1]);
            }
            self.cloths.draw(&mut rp, &groups.cloths[2]);
            self.flames.draw(&mut rp, &groups.effects[1]);
            self.effects.draw_vapour(&mut rp, &groups.effects[1]);
        }
        if let Some((pass, group)) = finish {
            pass.run(enc, (&self.screen, &self.reflect.copy), [group, self.flames.reflections()], self.mirror.body_count, timer);
        }
        if under_water {
            self.dive.run(enc, (&self.screen, &self.reflect.copy), (&groups.dive, self.flames.reflections()), self.mirror.body_count, timer);
        }
    }

    /// Bloom, then the picture and the HUD into `target`.
    #[allow(clippy::too_many_arguments)]
    fn present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        groups: &Groups,
        taa: bool,
        s: &FrameSettings,
        ui: Option<&ui::Ui>,
    ) {
        let shaded = s.debug_mode == 0;
        let bloom = s.bloom && shaded;
        let exposure = if shaded { exposure(s.sun_dir.normalize_or(Vec3::Y).y) } else { 1.0 };
        let sharpen = if taa { sharpen_for(self.screen.size.1 as f32 / self.output_size.1 as f32) } else { 0.0 };
        self.bloom.set_composite(queue, if bloom { bloom::BLOOM_STRENGTH } else { 0.0 }, exposure, sharpen, s.edge);
        let timer = self.timer.as_ref();
        if bloom {
            // timed together with the blit
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bloom"),
                timestamp_writes: timer.map(|t| t.compute(Timed::Blit, true, false)),
            });
            self.bloom.run(&mut cp, &self.glow, taa.then_some(self.taa.latest));
        }
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.map(|t| t.render(Timed::Blit, !bloom, true)),
            occlusion_query_set: None,
        });
        rp.set_pipeline(&self.blit.pipeline);
        rp.set_bind_group(0, if taa { &self.taa.shown[self.taa.latest] } else { &groups.blit }, &[]);
        rp.set_bind_group(1, &self.glow.out, &[]);
        rp.draw(0..3, 0..1);
        if let Some(ui) = ui {
            self.ui_pass.overlay_pass(device, queue, &mut rp, self.output_size, ui, Some((&mut self.blueprint, &groups.blueprint)));
        }
    }
}

/// Where a point of the grid at `origin` is in the clouds, which drift with
/// the wind (metres): of its place in the world, so that nothing jumps as
/// the grid moves on.
pub(crate) fn cloud_place(origin: IVec3, at: Vec3, s: &FrameSettings) -> Vec3 {
    let drift = s.wind * s.time;
    (origin.as_vec3() + at) * papinvox_core::VOXEL_M + Vec3::new(drift.x, 0.0, drift.y)
}

/// Rain and snow come with an overcast sky, 0 to 1.
fn overcast(s: &FrameSettings) -> f32 {
    s.liquid_rain().max(s.snow[1].clamp(0.0, 1.0) * 0.68).max(s.storm.cover.clamp(0.0, 1.0))
}

/// Leave headroom for sunlit leaves and snow before the display curve
/// compresses them; moonlight keeps its reference exposure. A low sun is not
/// exposed up to midday brightness: late afternoon stays dim and golden, its
/// light shafts standing out against the shade. `height`: of the sun, -1 to 1.
fn exposure(height: f32) -> f32 {
    let up = ((height + 0.05) / 0.17).clamp(0.0, 1.0);
    let lift = height.max(0.4 * up * up * (3.0 - 2.0 * up));
    1.0 / (1.0 + 0.6 * lift)
}

/// Sharpening of an image traced at `scale` of the output size and
/// upscaled (0 at full size, stronger the more it was upscaled).
/// Measured: at this strength the edges of the upscaled image are as strong
/// as those of the full-size one (0.45 at 0.75, 0.6 at 0.67).
fn sharpen_for(scale: f32) -> f32 {
    ((1.0 - scale) * 1.8).clamp(0.0, 1.0)
}
