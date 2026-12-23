//! GPU effects: particles simulated and drawn on the GPU (effects.wgsl,
//! particles.wgsl), fed by the emitters `papinvox_core::effects` produces, and
//! grass blades rebuilt around the camera.
//!
//! Per frame the CPU uploads only the new emitters (64 bytes each) and a
//! small parameter block. Particles sit in a ring buffer: new ones overwrite
//! the oldest, `fx_update` moves the live ones against the world grid and
//! lists the survivors for an indirect draw. Grass is scanned from the grid
//! only when the camera has moved a little or the terrain changed.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use papinvox_core::effects::{Emitter, MAX_NEW_PER_FRAME};

use crate::*;

pub const EFFECTS_WGSL: &str = include_str!("shaders/effects.wgsl");
/// Particle slots (32 bytes each).
pub const PARTICLE_CAP: u32 = 1 << 17;
/// Emitters per frame at most.
pub const MAX_EMITTERS: usize = 4096;
/// Grass blades at most (16 bytes each).
pub const GRASS_CAP: u32 = 3 << 16;
const CUBE_VERTS: u32 = 36;
// Keep the two grass draws and their counters distinct from the per-frame
// volume draw. The live particle lists grow from opposite ends.
const VAPOUR_ARGS: u64 = 64;
const BLADE_VERTS: u32 = 72;
// Two DrawIndirect commands followed by the blade and lighting job counts.
// Starting the far draw past the vertices of a whole blade selects the single-box blade geometry.
const GRASS_DRAW_ARGS: [u32; 10] = [BLADE_VERTS, 0, 0, 0, 18, 0, BLADE_VERTS, 0, 0, 0];
/// Grass radius around the camera, metres.
const GRASS_RADIUS_M: f32 = 18.0;
const GRASS_RESCAN_M: f32 = 1.5;
/// The rows scanned stay put until the eye has climbed or dropped this far
/// (metres): moving them scans every column again (a slope walked up or a
/// hill flown over). Over the eye the scan reaches `GRASS_UP_M` from where
/// they were set, so at least this much less.
const GRASS_RESCAN_Y_M: f32 = 6.0;
const GRASS_UP_M: f32 = 14.0;

/// Cells between two columns of the grass scan (5 cm).
const GRASS_SPACING: i32 = papinvox_core::RES / 2;

/// The scan grid is stable in world space. Its tail allocation has one
/// cache record per column, indexed modulo this width in both directions.
fn grass_columns() -> u32 {
    let diameter = 2. * (GRASS_RADIUS_M + GRASS_RESCAN_M) / papinvox_core::VOXEL_M;
    (diameter as i32 / GRASS_SPACING + 2) as u32
}

#[derive(Default)]
struct GrassChanges {
    bounds: Option<(IVec3, IVec3)>,
    all: bool,
    sun: bool,
    near: bool,
    /// The far land in fine cells the last scan saw (low and high corner,
    /// cells), when `near`: the columns inside it keep what it found there.
    kept_near: Option<(IVec3, IVec3)>,
}

impl GrassChanges {
    fn include(&mut self, bounds: Option<(IVec3, IVec3)>) {
        if let Some((min, max)) = bounds {
            self.bounds = Some(self.bounds.map_or((min, max), |(lo, hi)| (lo.min(min), hi.max(max))));
        } else {
            self.all = true;
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct GpuEmitter {
    pos: [f32; 3],
    first: u32,
    spread: [f32; 3],
    life0: f32,
    vel: [f32; 3],
    life1: f32,
    jitter: f32,
    ring: f32,
    up: f32,
    info: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct FxParams {
    a: [f32; 4],
    b: [u32; 4],
    c: [u32; 4],
    g: [i32; 4],
    h: [f32; 4],
    /// Pusher count, scan margin, column-cache generation, refresh flags.
    k: [u32; 4],
    patch_lo: [i32; 4],
    patch_hi: [i32; 4],
    /// The far land in fine cells the last scan saw (cells; empty: none),
    /// read when the refresh flags say it was replaced.
    kept_lo: [i32; 4],
    kept_hi: [i32; 4],
    /// what bends the grass aside: xyz (grid-local cells), w = radius (cells)
    pushers: [[f32; 4]; MAX_PUSHERS],
}

/// Most things bending the grass at once (the player and its trail, bodies).
pub const MAX_PUSHERS: usize = 16;

/// What changed in the terrain an upload carries, for how soon the grass
/// is found again (see [`Effects::terrain_changed_as`]), least urgent first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum TerrainChange {
    /// Only water moved.
    Water,
    /// Not known (the default).
    #[default]
    Unknown,
    /// Solid ground was dug, built or changed.
    Ground,
}

#[derive(Clone, Debug, Default)]
pub struct FxStats {
    /// Particles started in the last frame.
    pub emitted_last: u32,
    pub emitted_total: u64,
    pub grass_scans: u64,
}

/// A step of the effects: the eye (grid-local cells), seconds since the last
/// and in all, the frame's number and whether there is grass.
#[derive(Clone, Copy)]
pub(crate) struct EffectsStep {
    pub(crate) eye: Vec3,
    pub(crate) dt: f32,
    pub(crate) time: f32,
    pub(crate) frame: u32,
    pub(crate) grass: bool,
}

pub struct Effects {
    emit_pipe: wgpu::ComputePipeline,
    update_pipe: wgpu::ComputePipeline,
    grass_pipe: wgpu::ComputePipeline,
    light_pipe: wgpu::ComputePipeline,
    cube_pipe: wgpu::RenderPipeline,
    vapour_pipe: wgpu::RenderPipeline,
    blade_pipe: wgpu::RenderPipeline,
    slots: Slots,
    pub(crate) draw_slots: Slots,
    particles: wgpu::Buffer,
    emitters: wgpu::Buffer,
    args: wgpu::Buffer,
    alive: wgpu::Buffer,
    params: wgpu::Buffer,
    grass: wgpu::Buffer,
    head: u32,
    pending: Vec<GpuEmitter>,
    pending_n: u32,
    /// Grid-local centre of the last grass scan.
    grass_at: Option<Vec3>,
    grass_sun: Option<Vec3>,
    grass_dirty: bool,
    changes: GrassChanges,
    generation: u32,
    /// The ground was dug or built on: the blades are found again on the
    /// next frame.
    grass_now: bool,
    /// Only water moved: the blades it may cover are found again within
    /// half a second.
    grass_wet: bool,
    frames_since_scan: u32,
    /// set by [`Effects::set_pushers`], grid-local
    pushers: Vec<[f32; 4]>,
    pub stats: FxStats,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

impl Effects {
    pub(crate) fn new(device: &wgpu::Device, trace_wgsl: &str) -> Self {
        let src = format!("{trace_wgsl}\n{EFFECTS_WGSL}");
        let cmod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("effects"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let rmod =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("effects draw"), source: wgpu::ShaderSource::Wgsl(PARTICLES_WGSL.into()) });
        let slots = Slots::new(
            device,
            "effects",
            wgpu::ShaderStages::COMPUTE,
            &[PARAMS, INDEX, POOL, PALETTE, BODIES, PARTICLES, EMITTERS, DRAW_ARGS, ALIVE, EFFECT_PARAMS, GRASS, LEVELS, NEAR_LAND, LOOK_NOISE, LOOK_SAMPLER],
        );
        let layout = slots.pipeline_layout(device, &[]);
        let compute = |entry| compute_pipeline(device, &layout, &cmod, entry);
        let draw_slots = Slots::new(
            device,
            "effects draw",
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            &[PARAMS, PALETTE, PARTICLES, ALIVE, EFFECT_PARAMS, GRASS, DEPTH, LIGHTS, LIGHT_GRID],
        );
        let draw_layout = draw_slots.pipeline_layout(device, &[]);
        let render = |entry: &str| {
            let vapour = entry == "vs_vapour";
            let over = wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            };
            let blend = vapour.then_some(wgpu::BlendState { color: over, alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, ..over } });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState { module: &rmod, entry_point: Some(entry), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &rmod,
                    entry_point: Some(if vapour { "fs_vapour" } else { "fs" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: ZBUF_FORMAT,
                    depth_write_enabled: !vapour,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        use wgpu::BufferUsages as U;
        let readback = if cfg!(test) { U::COPY_SRC } else { U::empty() };
        let particles = buffer(device, "particles", PARTICLE_CAP as u64 * 32, U::STORAGE | U::COPY_DST | readback);
        let emitters = buffer(device, "emitters", (MAX_EMITTERS * std::mem::size_of::<GpuEmitter>()) as u64, U::STORAGE | U::COPY_DST);
        let args = buffer(device, "effects draw args", VAPOUR_ARGS + 16, U::STORAGE | U::INDIRECT | U::COPY_DST | readback);
        // Two words per blade after the particle indices, without an extra storage binding.
        let alive = buffer(device, "live particles and grass lighting jobs", u64::from(PARTICLE_CAP + 2 * GRASS_CAP) * 4, U::STORAGE);
        let params = buffer(device, "effects params", std::mem::size_of::<FxParams>() as u64, U::UNIFORM | U::COPY_DST);
        let columns = grass_columns();
        let grass = buffer(device, "grass and column cache", u64::from(GRASS_CAP + columns * columns) * 16, U::STORAGE | readback);
        Self {
            emit_pipe: compute("fx_emit"),
            update_pipe: compute("fx_update"),
            grass_pipe: compute("fx_grass"),
            light_pipe: compute("fx_light_grass"),
            cube_pipe: render("vs"),
            vapour_pipe: render("vs_vapour"),
            blade_pipe: render("vs_grass"),
            slots,
            draw_slots,
            particles,
            emitters,
            args,
            alive,
            params,
            grass,
            head: 0,
            pending: Vec::new(),
            pending_n: 0,
            grass_at: None,
            grass_sun: None,
            grass_dirty: true,
            changes: GrassChanges::default(),
            generation: 0,
            grass_now: false,
            grass_wet: false,
            frames_since_scan: 0,
            pushers: Vec::new(),
            stats: FxStats::default(),
        }
    }

    /// The groups to move the effects with, and to draw them.
    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> [wgpu::BindGroup; 2] {
        let bound = bound.clone().buffers([
            (PARTICLES, &self.particles),
            (EMITTERS, &self.emitters),
            (DRAW_ARGS, &self.args),
            (ALIVE, &self.alive),
            (EFFECT_PARAMS, &self.params),
            (GRASS, &self.grass),
        ]);
        [&self.slots, &self.draw_slots].map(|slots| slots.group(device, &bound))
    }

    /// Queue new particles for the next frame; `origin` is the grid's low
    /// corner in global cells. Beyond the per-frame budget they are dropped.
    pub fn emit(&mut self, emitters: &[Emitter], origin: Vec3) {
        for e in emitters {
            if self.pending.len() >= MAX_EMITTERS || self.pending_n >= MAX_NEW_PER_FRAME {
                break;
            }
            let count = e.count.min(MAX_NEW_PER_FRAME - self.pending_n);
            if count == 0 {
                continue;
            }
            let p = e.pos - origin;
            self.pending.push(GpuEmitter {
                pos: p.to_array(),
                first: self.pending_n,
                spread: e.spread.to_array(),
                life0: e.life.0,
                vel: e.vel.to_array(),
                life1: e.life.1.max(e.life.0),
                jitter: e.jitter,
                ring: e.ring,
                up: e.up,
                info: (e.kind as u32 & 0xF) | (e.size.clamp(1, 15) << 4) | ((e.material as u32 & 0xFF) << 8),
            });
            self.pending_n += count;
        }
    }

    /// The terrain changed: rebuild the grass soon.
    pub fn terrain_changed(&mut self) {
        self.terrain_changed_as(TerrainChange::Unknown);
    }

    /// The far land in fine cells round the eye was replaced; `old` its
    /// rows before (see `LevelRows`). The land is the same where
    /// the two overlap: only the columns the old one did not reach are
    /// scanned again (all of them took 6 to 9 ms riding at 12 m/s).
    pub(crate) fn near_changed(&mut self, old: Option<&LevelRows>) {
        if !self.changes.near {
            // the land the last scan saw: later ones are never scanned
            self.changes.kept_near = old.map(|r| {
                let lo = IVec3::new(r[0][0], r[0][1], r[0][2]);
                (lo, lo + IVec3::new(r[1][0], r[1][1], r[1][2]) * 8)
            });
        }
        self.grass_dirty = true;
        self.changes.near = true;
    }

    /// The terrain changed in the way `change` says: dug or built ground
    /// rebuilds the grass on the next frame, water alone within half a
    /// second (a flowing stream does not rebuild it every few frames).
    pub fn terrain_changed_as(&mut self, change: TerrainChange) {
        self.terrain_patch(change, None);
    }

    pub(crate) fn terrain_patch(&mut self, change: TerrainChange, bounds: Option<(IVec3, IVec3)>) {
        self.changes.include(bounds);
        match change {
            TerrainChange::Ground => self.grass_now = true,
            TerrainChange::Unknown => self.grass_dirty = true,
            TerrainChange::Water => self.grass_wet = true,
        }
    }

    pub(crate) fn set_grass_sun(&mut self, direction: Vec3) {
        // Recheck cached blade shadows after about two degrees of sun travel.
        if self.grass_sun.is_none_or(|old| old.dot(direction) < 0.9994) {
            self.grass_sun = Some(direction);
            self.grass_dirty = true;
            self.changes.sun = true;
        }
    }

    /// What bends the grass aside this frame: centre (grid-local cells) and
    /// radius (cells), nearest first; past [`MAX_PUSHERS`] they are dropped.
    pub fn set_pushers(&mut self, pushers: &[[f32; 4]]) {
        self.pushers.clear();
        self.pushers.extend(pushers.iter().take(MAX_PUSHERS));
    }

    /// Forget all particles and grass (new world).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.particles, 0, &vec![0u8; PARTICLE_CAP as usize * 32]);
        queue.write_buffer(&self.args, 16, bytemuck::cast_slice(&GRASS_DRAW_ARGS));
        self.pending.clear();
        self.pending_n = 0;
        self.grass_at = None;
        self.grass_dirty = true;
    }

    /// Record this frame's simulation: emit, move, and (when due) rebuild the
    /// grass. `group`: the first of [`Self::groups`].
    pub(crate) fn simulate(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        step: EffectsStep,
        timer: Option<&GpuTimer>,
    ) {
        let EffectsStep { eye: cam, dt, time, frame, grass } = step;
        let cpm = 1.0 / papinvox_core::VOXEL_M;
        let radius = GRASS_RADIUS_M * cpm;
        self.frames_since_scan = self.frames_since_scan.saturating_add(1);
        let moved = self.grass_at.is_none_or(|at| {
            let d = cam - at;
            Vec3::new(d.x, 0.0, d.z).length() > GRASS_RESCAN_M * cpm || d.y.abs() > GRASS_RESCAN_Y_M * cpm
        });
        let scan = grass && (moved || self.grass_now || (self.grass_dirty && self.frames_since_scan >= 6) || (self.grass_wet && self.frames_since_scan >= 30));
        let margin = GRASS_RESCAN_M * cpm;
        let scan_radius = radius + margin;
        let n = grass_columns();
        // Keep the vertical interval fixed between height changes, so
        // cached columns and newly exposed ones scan exactly the same rows.
        let last = self.grass_at.filter(|a| (a.y - cam.y).abs() <= GRASS_RESCAN_Y_M * cpm);
        let y = last.map_or(cam.y, |at| at.y);
        if scan {
            // Only entries touched in the immediately preceding scan can
            // survive. Skip a generation to invalidate the whole cache.
            let skip = self.changes.all || last.is_none();
            self.generation = self.generation.wrapping_add(1 + u32::from(skip)) & 0x3fff_ffff;
            if self.generation < 2 {
                self.generation = 2;
            }
        }
        let flags = u32::from(self.changes.sun) | (u32::from(self.changes.near) << 1);
        let (lo, hi) = self.changes.bounds.unwrap_or_default();
        let low = |v: f32| ((v - scan_radius).floor() as i32).div_euclid(GRASS_SPACING) * GRASS_SPACING;
        let p = FxParams {
            a: [dt, time, papinvox_core::physics::GRAVITY_MS2 * cpm, cpm],
            b: [self.head, self.pending_n, self.pending.len() as u32, PARTICLE_CAP],
            c: [frame.wrapping_mul(2654435761), GRASS_CAP, n, GRASS_SPACING as u32],
            g: [low(cam.x), (y + GRASS_UP_M * cpm) as i32, low(cam.z), (y - 30.0 * cpm) as i32],
            h: [cam.x, cam.y, cam.z, if grass { radius } else { 0.0 }],
            k: [self.pushers.len().min(MAX_PUSHERS) as u32, margin.ceil() as u32, self.generation, flags],
            patch_lo: lo.extend(0).to_array(),
            patch_hi: hi.extend(0).to_array(),
            kept_lo: self.changes.kept_near.map_or([0; 4], |k| k.0.extend(0).to_array()),
            kept_hi: self.changes.kept_near.map_or([0; 4], |k| k.1.extend(0).to_array()),
            pushers: {
                let mut a = [[0.0; 4]; MAX_PUSHERS];
                for (d, s) in a.iter_mut().zip(&self.pushers) {
                    *d = *s;
                }
                a
            },
        };
        // a scan keeps its own centre until the next scan
        let p = if !scan {
            match self.grass_at {
                Some(at) => FxParams { h: [at.x, at.y, at.z, p.h[3]], ..p },
                None => p,
            }
        } else {
            p
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        if !self.pending.is_empty() {
            queue.write_buffer(&self.emitters, 0, bytemuck::cast_slice(&self.pending));
        }
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[CUBE_VERTS, 0, 0, 0]));
        queue.write_buffer(&self.args, VAPOUR_ARGS, bytemuck::cast_slice(&[18u32, 0, 0, 0]));
        if scan {
            queue.write_buffer(&self.args, 16, bytemuck::cast_slice(&GRASS_DRAW_ARGS));
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("effects"),
                timestamp_writes: timer.map(|t| t.compute(Timed::Particles, true, false)),
            });
            cp.set_bind_group(0, group, &[]);
            if self.pending_n > 0 {
                cp.set_pipeline(&self.emit_pipe);
                cp.dispatch_workgroups(self.pending_n.div_ceil(64), 1, 1);
            }
            cp.set_pipeline(&self.update_pipe);
            cp.dispatch_workgroups(PARTICLE_CAP.div_ceil(256), 1, 1);
            if scan {
                cp.set_pipeline(&self.grass_pipe);
                cp.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1);
                cp.set_pipeline(&self.light_pipe);
                cp.dispatch_workgroups(GRASS_CAP.div_ceil(64), 1, 1);
            }
        }
        if scan {
            self.grass_at = Some(cam.with_y(y));
            self.changes = GrassChanges::default();
            self.grass_dirty = false;
            self.grass_now = false;
            self.grass_wet = false;
            self.frames_since_scan = 0;
            self.stats.grass_scans += 1;
        }
        self.head = (self.head + self.pending_n) % PARTICLE_CAP;
        self.stats.emitted_last = self.pending_n;
        self.stats.emitted_total += self.pending_n as u64;
        self.pending.clear();
        self.pending_n = 0;
    }

    /// Blend smoke over the hot core of the flames and all opaque particles.
    pub(crate) fn draw_vapour(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        rp.set_pipeline(&self.vapour_pipe);
        rp.set_bind_group(0, group, &[]);
        rp.draw_indirect(&self.args, VAPOUR_ARGS);
    }

    /// Draw the live particles and (if `grass`) the blades, in a render pass
    /// over the HDR image with the effects depth buffer. `group`: the second
    /// of [`Self::groups`].
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup, grass: bool) {
        rp.set_bind_group(0, group, &[]);
        rp.set_pipeline(&self.cube_pipe);
        rp.draw_indirect(&self.args, 0);
        if grass {
            rp.set_pipeline(&self.blade_pipe);
            rp.draw_indirect(&self.args, 16);
            rp.draw_indirect(&self.args, 32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, FrameSettings, Renderer};
    use papinvox_core::{material::ids, raycast::GpuGrid, world::World, RES};

    /// Sort both indirect lists to compare roots, light, height and
    /// draw distance without depending on GPU invocation order.
    fn blades(fx: &Effects, device: &wgpu::Device, queue: &wgpu::Queue) -> (Vec<[u32; 4]>, u32) {
        let bytes = u64::from(GRASS_CAP) * 16;
        let buffer = super::buffer(device, "blade readback", bytes + 64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&fx.args, 0, &buffer, 0, 56);
        enc.copy_buffer_to_buffer(&fx.grass, 0, &buffer, 64, bytes);
        queue.submit(Some(enc.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let data = buffer.slice(..).get_mapped_range();
        let args: &[u32] = bytemuck::cast_slice(&data[..56]);
        assert_eq!(args[5] + args[9], args[12].min(GRASS_CAP));
        assert!(args[13] <= args[5] + args[9]);
        let all: &[[u32; 4]] = bytemuck::cast_slice(&data[64..]);
        let mut records = all[..args[5] as usize].to_vec();
        records.extend_from_slice(&all[all.len() - args[9] as usize..]);
        records.sort_unstable();
        (records, args[13])
    }

    #[test]
    fn a_drop_is_the_same_cluster_of_cubes_each_time_it_is_drawn() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for water flight readback");
            return;
        };
        let world = World::with_chunks(IVec3::splat(2));
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::splat(8));
        let mut r = Renderer::new(&device, &queue, wgpu::TextureFormat::Rgba8UnormSrgb, &grid, (96, 64));
        let e = Emitter {
            kind: papinvox_core::effects::Kind::Parcel,
            pos: Vec3::splat(31.5),
            vel: Vec3::ZERO,
            count: 4,
            size: 1,
            material: 9,
            spread: Vec3::splat(3.),
            jitter: 0.,
            up: 0.,
            ring: 0.,
            life: (0.0125, 0.0125),
        };
        let data = buffer(&device, "arc readback", 16 + 32 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut first = vec![];
        for count in [4, 4, 0] {
            if count > 0 {
                r.emit(&[e]);
            }
            r.simulate_effects(&device, &queue, 0.);
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&r.effects.args, 0, &data, 0, 16);
            enc.copy_buffer_to_buffer(&r.effects.particles, 0, &data, 16, 32 * 4);
            queue.submit(Some(enc.finish()));
            data.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            let bytes = data.slice(..).get_mapped_range();
            let args: &[u32] = bytemuck::cast_slice(&bytes[..16]);
            assert_eq!((args[0], args[1]), (CUBE_VERTS, count));
            let cubes: Vec<u8> = bytes[16..16 + 32 * count as usize].to_vec();
            for cube in cubes.chunks(32) {
                let xyz: &[f32] = bytemuck::cast_slice(&cube[..12]);
                assert!((Vec3::from_slice(xyz) - e.pos).abs().max_element() <= 3.);
            }
            if count > 0 && !first.is_empty() {
                assert_eq!(cubes, first, "its cubes jump about");
            }
            first = cubes;
            drop(bytes);
            data.unmap();
        }
    }

    #[test]
    fn grass_patch_and_moving_window_match_full_gpu_scans() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for grass scan comparison");
            return;
        };
        let mut world = World::with_chunks(IVec3::new(4, 2, 4));
        world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), ids::GRASS);
        // Two exposed grass roots at the same horizontal coordinate.
        world.fill_box(IVec3::new(30, 21, 57), IVec3::new(70, 22, 100), ids::GRASS);
        let mut grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::new(16, 8, 16));
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&device, &queue, format, &grid, (96, 64));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grass test"),
            size: wgpu::Extent3d { width: 96, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let settings = FrameSettings::default();
        let draw = |r: &mut Renderer, x| {
            let cam = Camera::look_at(Vec3::new(x, 24., 44.), Vec3::new(60., 8., 60.), 65.);
            r.render(&device, &queue, &view, &cam, 1.5, &settings, 0);
            blades(&r.effects, &device, &queue)
        };
        let (dry, jobs) = draw(&mut renderer, 42.);
        assert_eq!(jobs as usize, dry.len());
        // Open ground and the ground beneath the ledge have opposite exposure signs.
        assert!(dry.iter().any(|b| f32::from_bits(b[3]) > 0.));
        assert!(dry.iter().any(|b| f32::from_bits(b[3]) < 0.));
        let columns = (128 / GRASS_SPACING).pow(2) as usize;
        assert!((columns / 20..columns * 3 / 4).contains(&dry.len()), "{} blades on {columns} columns", dry.len());
        let mut dirty = vec![];
        for y in 1..4 {
            for x in 6..9 {
                dirty.push(IVec3::new(x, y, 6));
            }
        }
        for (mat, camera) in [(ids::PLANKS, 42.), (ids::AIR, 42.), (ids::PLANKS, 69.), (ids::AIR, 31.)] {
            world.fill_box(IVec3::new(48, 8, 48), IVec3::new(72, 32, 56), mat);
            let up = grid.update(&world, &dirty);
            renderer.apply_upload_as(&device, &queue, &grid, &up, TerrainChange::Ground);
            let (patch, refreshed) = draw(&mut renderer, camera);
            renderer.effects.terrain_changed_as(TerrainChange::Ground);
            let (full, jobs) = draw(&mut renderer, camera);
            assert_eq!(jobs as usize, full.len());
            if camera == 42. {
                assert!(refreshed < jobs);
            }
            assert_eq!(patch.len(), full.len());
            assert!(patch == full, "stale grass for material {mat}, camera {camera}");
            if mat == ids::PLANKS {
                assert!(patch.iter().all(|b| !(48.0..72.0).contains(&f32::from_bits(b[0])) || !(48.0..56.0).contains(&f32::from_bits(b[2]))));
            } else if camera == 42. {
                assert!(patch == dry);
            }
        }
    }

    /// Ground at one height in every column.
    struct Plain(i32);

    impl papinvox_core::lod::FarTerrain for Plain {
        fn column(&self, shift: u32, _: i32, _: i32, cy: std::ops::Range<i32>) -> Vec<Option<std::sync::Arc<papinvox_core::world::Chunk>>> {
            let top = self.0 >> shift;
            let n = papinvox_core::world::CHUNK;
            cy.map(|y| {
                (y * n < top).then(|| {
                    let mut w = World::with_chunks(IVec3::ONE);
                    w.fill_box(IVec3::ZERO, IVec3::new(n, (top - y * n).min(n), n), ids::GRASS);
                    w.shared_chunk(IVec3::ZERO).unwrap().clone()
                })
            })
            .collect()
        }
        fn top(&self, _: glam::IVec2, _: glam::IVec2) -> i32 {
            self.0
        }
    }

    /// The window of grass reaches over x = 0 and z = 0 onto land of another
    /// height: every blade stands on the ground of its own column, scan
    /// after scan. (The remainder of a negative column index once sent the
    /// land west of zero into the cache slots of columns in the box.)
    #[test]
    fn blades_keep_to_their_own_ground_across_zero() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the grass scan");
            return;
        };
        let (low, high) = (8, 40);
        let size = IVec3::new(1024, 128, 1024);
        let mut world = World::with_chunks(size / papinvox_core::world::CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, low, size.z), ids::GRASS);
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, size / papinvox_core::world::BRICK);
        let half = grass_columns() as i32 * GRASS_SPACING;
        let near = papinvox_core::lod::near_level(size, &Plain(high), glam::IVec2::ZERO, half, 4, None, None).unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&device, &queue, format, &grid, (96, 64));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grass test"),
            size: wgpu::Extent3d { width: 96, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        renderer.set_lod(&device, &queue, Some(&papinvox_core::lod::Lod::default()));
        renderer.set_near(&device, &queue, Some(&near));
        for step in 0..4 {
            let eye = Vec3::new(20. * step as f32 - 10., 60., 12. * step as f32 - 8.);
            let cam = Camera::look_at(eye, Vec3::new(60., 8., 60.), 65.);
            renderer.effects.terrain_patch(TerrainChange::Ground, Some((IVec3::splat(-4), IVec3::splat(4))));
            renderer.render(&device, &queue, &view, &cam, 1.5, &FrameSettings::default(), step);
            let (all, _) = blades(&renderer.effects, &device, &queue);
            let at = |b: &[u32; 4]| [b[0], b[1], b[2]].map(f32::from_bits);
            let home = |p: [f32; 3]| (0.0..size.x as f32).contains(&p[0]) && (0.0..size.z as f32).contains(&p[2]);
            assert!(all.iter().filter(|b| home(at(b))).count() > 1000);
            assert!(all.iter().filter(|b| !home(at(b))).count() > 1000);
            // in tufts, with open turf between them
            let mut squares = std::collections::HashMap::<(i32, i32), u32>::new();
            for b in &all {
                let [x, _, z] = at(b).map(|v| (v / (1.5 * RES as f32)).floor() as i32);
                *squares.entry((x, z)).or_default() += 1;
            }
            let full = squares.values().filter(|&&n| n >= 5).count();
            let within = std::f32::consts::PI * (GRASS_RADIUS_M / 0.15).powi(2);
            assert!(full > 500 && (squares.len() as f32) < 0.6 * within, "{full} full squares, {} of {within} with any", squares.len());
            for b in &all {
                let p = at(b);
                assert_eq!(p[1], if home(p) { low } else { high } as f32, "a blade at {p:?} on scan {step}");
            }
        }
    }

    /// The far land in fine cells replaced by a window moved along the same
    /// land keeps the blades it already had there: the scan after equals a
    /// full one, and only the columns the old window did not reach are
    /// looked at again.
    #[test]
    fn moved_near_land_keeps_its_blades() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the grass scan");
            return;
        };
        let size = IVec3::new(128, 64, 128);
        let mut world = World::with_chunks(size / papinvox_core::world::CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, size / papinvox_core::world::BRICK);
        let half = grass_columns() as i32 * GRASS_SPACING;
        let near = |x| papinvox_core::lod::near_level(size, &Plain(20), glam::IVec2::new(x, 64), half, 4, None, None).unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&device, &queue, format, &grid, (96, 64));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grass test"),
            size: wgpu::Extent3d { width: 96, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        renderer.set_lod(&device, &queue, Some(&papinvox_core::lod::Lod::default()));
        renderer.set_near(&device, &queue, Some(&near(64)));
        let cam = Camera::look_at(Vec3::new(60., 40., 44.), Vec3::new(60., 8., 60.), 65.);
        let settings = FrameSettings::default();
        renderer.render(&device, &queue, &view, &cam, 1.5, &settings, 0);
        let (first, _) = blades(&renderer.effects, &device, &queue);
        let outside = |b: &[u32; 4]| {
            let [x, z] = [b[0], b[2]].map(f32::from_bits);
            x < 0. || z < 0. || x >= size.x as f32 || z >= size.z as f32
        };
        assert!(first.iter().filter(|b| outside(b)).count() > 1000);
        renderer.set_near(&device, &queue, Some(&near(64 + 48)));
        // the scan waits a few frames after the land changes
        for frame in 1..10 {
            renderer.render(&device, &queue, &view, &cam, 1.5, &settings, frame);
        }
        let (moved, refreshed) = blades(&renderer.effects, &device, &queue);
        renderer.effects.terrain_changed();
        for frame in 10..20 {
            renderer.render(&device, &queue, &view, &cam, 1.5, &settings, frame);
        }
        let (full, jobs) = blades(&renderer.effects, &device, &queue);
        assert_eq!(moved.len(), full.len());
        assert!(moved == full, "the grass on the moved near land differs from a full scan");
        assert!(refreshed * 2 < jobs, "{refreshed} of {jobs} blades looked at again");
    }

    /// Water that settled a cell above the grass (a thin gap of air between
    /// them) grows no blades: they would stand up out of the water.
    #[test]
    fn no_blades_under_water_across_a_gap() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the grass scan");
            return;
        };
        let scan = |pool: bool| {
            let mut world = World::with_chunks(IVec3::new(4, 2, 4));
            world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), ids::GRASS);
            if pool {
                // one cell of air under it
                world.fill_box(IVec3::new(40, 9, 40), IVec3::new(90, 12, 90), ids::WATER);
            }
            let grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::new(16, 8, 16));
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let mut renderer = Renderer::new(&device, &queue, format, &grid, (96, 64));
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("grass test"),
                size: wgpu::Extent3d { width: 96, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = target.create_view(&Default::default());
            let cam = Camera::look_at(Vec3::new(42., 24., 44.), Vec3::new(60., 8., 60.), 65.);
            renderer.render(&device, &queue, &view, &cam, 1.5, &FrameSettings::default(), 0);
            let (all, _) = blades(&renderer.effects, &device, &queue);
            let at = all.iter().map(|b| [b[0], b[2]].map(f32::from_bits));
            let (under, beside): (Vec<_>, Vec<_>) = at.partition(|p| p.iter().all(|v| (39.0..91.0).contains(v)));
            (under.into_iter().filter(|p| p.iter().all(|v| (40.0..90.0).contains(v))).count(), beside)
        };
        let (dry, wet) = (scan(false), scan(true));
        assert!(dry.0 > 50, "{} blades where the pool goes", dry.0);
        assert_eq!(wet.0, 0);
        assert!(!wet.1.is_empty() && wet.1 == dry.1, "the meadow round the pool keeps its grass");
    }
}
