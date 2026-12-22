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
const BLADE_VERTS: u32 = 54;
// Two DrawIndirect commands followed by the blade and lighting job counts.
// Starting the far draw at vertex 54 selects the single-box blade geometry.
const GRASS_DRAW_ARGS: [u32; 10] = [BLADE_VERTS, 0, 0, 0, 18, 0, BLADE_VERTS, 0, 0, 0];
/// Grass radius around the camera, metres.
pub(crate) const GRASS_RADIUS_M: f32 = 18.0;
const GRASS_RESCAN_M: f32 = 1.5;
/// The rows scanned stay put until the eye has climbed or dropped this far
/// (metres): moving them scans every column again (a slope walked up or a
/// hill flown over). Over the eye the scan reaches `GRASS_UP_M` from where
/// they were set, so at least this much less.
const GRASS_RESCAN_Y_M: f32 = 6.0;
const GRASS_UP_M: f32 = 14.0;

/// The scan grid is stable in world space. Its tail allocation has one
/// cache record per column, indexed modulo this width in both directions.
fn grass_columns(res: i32) -> u32 {
    let spacing = (res / 2).max(1);
    let diameter = 2. * (GRASS_RADIUS_M + GRASS_RESCAN_M) * (10 * res) as f32;
    (diameter as i32 / spacing + 2) as u32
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

pub struct Effects {
    emit_pipe: wgpu::ComputePipeline,
    update_pipe: wgpu::ComputePipeline,
    grass_pipe: wgpu::ComputePipeline,
    light_pipe: wgpu::ComputePipeline,
    cube_pipe: wgpu::RenderPipeline,
    vapour_pipe: wgpu::RenderPipeline,
    blade_pipe: wgpu::RenderPipeline,
    cbgl: wgpu::BindGroupLayout,
    pub(crate) rbgl: wgpu::BindGroupLayout,
    cbg: Option<wgpu::BindGroup>,
    rbg: Option<wgpu::BindGroup>,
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

fn layout_entry(binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }
}

fn uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

impl Effects {
    pub fn new(device: &wgpu::Device, trace_wgsl: &str, particles_wgsl: &str, hdr: wgpu::TextureFormat, zbuf: wgpu::TextureFormat) -> Self {
        let src = format!("{trace_wgsl}\n{EFFECTS_WGSL}");
        let cmod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("effects"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let rmod =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("effects draw"), source: wgpu::ShaderSource::Wgsl(particles_wgsl.into()) });
        let c = wgpu::ShaderStages::COMPUTE;
        let cbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects bgl"),
            entries: &[
                layout_entry(0, c, uniform()),
                layout_entry(1, c, storage(true)),
                layout_entry(2, c, storage(true)),
                // palette: material flags for the grass scan
                layout_entry(3, c, storage(true)),
                // loose bodies: drops splash off them
                layout_entry(7, c, storage(true)),
                layout_entry(10, c, storage(false)),
                layout_entry(11, c, storage(true)),
                layout_entry(12, c, storage(false)),
                layout_entry(13, c, storage(false)),
                layout_entry(14, c, uniform()),
                layout_entry(15, c, storage(false)),
                // the coarse levels and the far land round the eye: grass past the grid
                layout_entry(29, c, storage(true)),
                layout_entry(30, c, storage(true)),
            ],
        });
        let cpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effects pl"),
            bind_group_layouts: &[&cbgl],
            push_constant_ranges: &[],
        });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&cpl),
                module: &cmod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (emit_pipe, update_pipe, grass_pipe) = (compute("fx_emit"), compute("fx_update"), compute("fx_grass"));
        let (v, vf, f) = (wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::ShaderStages::FRAGMENT);
        let rbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects draw bgl"),
            entries: &[
                layout_entry(0, vf, uniform()),
                layout_entry(
                    1,
                    f,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(2, v, storage(true)),
                layout_entry(3, v, storage(true)),
                layout_entry(4, v, storage(true)),
                layout_entry(5, v, storage(true)),
                layout_entry(6, v, uniform()),
                layout_entry(7, f, storage(true)),
                layout_entry(8, f, storage(true)),
            ],
        });
        let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effects draw pl"),
            bind_group_layouts: &[&rbgl],
            push_constant_ranges: &[],
        });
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
                layout: Some(&rpl),
                vertex: wgpu::VertexState { module: &rmod, entry_point: Some(entry), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &rmod,
                    entry_point: Some(if vapour { "fs_vapour" } else { "fs" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: hdr, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: zbuf,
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
        let (cube_pipe, blade_pipe) = (render("vs"), render("vs_grass"));
        use wgpu::BufferUsages as U;
        let readback = if cfg!(test) { U::COPY_SRC } else { U::empty() };
        let particles = buffer(device, "particles", PARTICLE_CAP as u64 * 32, U::STORAGE | U::COPY_DST | readback);
        let emitters = buffer(device, "emitters", (MAX_EMITTERS * std::mem::size_of::<GpuEmitter>()) as u64, U::STORAGE | U::COPY_DST);
        let vapour_pipe = render("vs_vapour");
        let args = buffer(device, "effects draw args", VAPOUR_ARGS + 16, U::STORAGE | U::INDIRECT | U::COPY_DST | readback);
        // Two words per blade after the particle indices, without an extra storage binding.
        let alive = buffer(device, "live particles and grass lighting jobs", u64::from(PARTICLE_CAP + 2 * GRASS_CAP) * 4, U::STORAGE);
        let params = buffer(device, "effects params", std::mem::size_of::<FxParams>() as u64, U::UNIFORM | U::COPY_DST);
        let columns = grass_columns(papinvox_core::res());
        let grass = buffer(device, "grass and column cache", u64::from(GRASS_CAP + columns * columns) * 16, U::STORAGE | readback);
        Self {
            emit_pipe,
            update_pipe,
            grass_pipe,
            light_pipe: compute("fx_light_grass"),
            cube_pipe,
            vapour_pipe,
            blade_pipe,
            cbgl,
            rbgl,
            cbg: None,
            rbg: None,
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

    /// Bind to the renderer's current buffers and depth image (after any of them was recreated).
    #[allow(clippy::too_many_arguments)]
    pub fn rebind(
        &mut self,
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        index: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        depth: &wgpu::TextureView,
        lights: (&wgpu::Buffer, &wgpu::Buffer),
        lod: (&wgpu::Buffer, &wgpu::Buffer),
        bodies: &wgpu::Buffer,
    ) {
        self.cbg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects bg"),
            layout: &self.cbgl,
            entries: &[
                e(0, params),
                e(1, index),
                e(2, pool),
                e(3, palette),
                e(7, bodies),
                e(10, &self.particles),
                e(11, &self.emitters),
                e(12, &self.args),
                e(13, &self.alive),
                e(14, &self.params),
                e(15, &self.grass),
                e(29, lod.0),
                e(30, lod.1),
            ],
        }));
        self.rbg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects draw bg"),
            layout: &self.rbgl,
            entries: &[
                e(0, params),
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                e(2, &self.particles),
                e(3, &self.alive),
                e(4, palette),
                e(5, &self.grass),
                e(6, &self.params),
                e(7, lights.0),
                e(8, lights.1),
            ],
        }));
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
    /// rows before (see `lod::NearRes::rows`). The land is the same where
    /// the two overlap: only the columns the old one did not reach are
    /// scanned again (all of them took 6 to 9 ms riding at 12 m/s).
    pub(crate) fn near_changed(&mut self, old: Option<[[i32; 4]; 3]>) {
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
    /// grass. `cam` is grid-local; `grass` false hides and skips it.
    #[allow(clippy::too_many_arguments)]
    pub fn simulate(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        cam: Vec3,
        dt: f32,
        time: f32,
        frame: u32,
        grass: bool,
        timestamp: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let (Some(cbg), true) = (&self.cbg, self.rbg.is_some()) else {
            return;
        };
        let res = papinvox_core::res();
        let cpm = 10.0 * res as f32;
        let spacing = (res / 2).max(1);
        let radius = GRASS_RADIUS_M * cpm;
        self.frames_since_scan = self.frames_since_scan.saturating_add(1);
        let moved = self.grass_at.is_none_or(|at| {
            let d = cam - at;
            Vec3::new(d.x, 0.0, d.z).length() > GRASS_RESCAN_M * cpm || d.y.abs() > GRASS_RESCAN_Y_M * cpm
        });
        let scan = grass && (moved || self.grass_now || (self.grass_dirty && self.frames_since_scan >= 6) || (self.grass_wet && self.frames_since_scan >= 30));
        let margin = GRASS_RESCAN_M * cpm;
        let scan_radius = radius + margin;
        let n = grass_columns(res);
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
        let low = |v: f32| ((v - scan_radius).floor() as i32).div_euclid(spacing) * spacing;
        let p = FxParams {
            a: [dt, time, papinvox_core::physics::GRAVITY_MS2 * cpm, cpm],
            b: [self.head, self.pending_n, self.pending.len() as u32, PARTICLE_CAP],
            c: [frame.wrapping_mul(2654435761), GRASS_CAP, n, spacing as u32],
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
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("effects"), timestamp_writes: timestamp });
            cp.set_bind_group(0, cbg, &[]);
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
    pub(crate) fn draw_vapour<'a>(&'a self, rp: &mut wgpu::RenderPass<'a>) {
        let Some(rbg) = &self.rbg else { return };
        rp.set_pipeline(&self.vapour_pipe);
        rp.set_bind_group(0, rbg, &[]);
        rp.draw_indirect(&self.args, VAPOUR_ARGS);
    }

    /// Draw the live particles and (if `grass`) the blades, in a render pass
    /// over the HDR image with the effects depth buffer.
    pub fn draw<'a>(&'a self, rp: &mut wgpu::RenderPass<'a>, grass: bool) {
        let Some(rbg) = &self.rbg else {
            return;
        };
        rp.set_bind_group(0, rbg, &[]);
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
    use papinvox_core::{material::ids, raycast::GpuGrid, world::World};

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
    fn airborne_water_uses_the_supplied_arc_once_even_when_paused() {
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
            vel: Vec3::new(75., -37., 4.),
            count: 4,
            size: 1,
            material: 0,
            spread: Vec3::ZERO,
            jitter: 0.,
            up: 0.,
            ring: 0.,
            life: (0.0125, 0.0125),
        };
        let data = buffer(&device, "arc readback", 16 + 32 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        r.emit(&[e]);
        for count in [4, 0] {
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
            for k in 0..count as usize {
                let start = 16 + k * 32;
                let xyz: &[f32] = bytemuck::cast_slice(&bytes[start..start + 12]);
                let t = k as f32 * e.life.0;
                let g = papinvox_core::physics::GRAVITY_MS2 / papinvox_core::voxel_size_m();
                let expected = e.pos - e.vel * t - Vec3::Y * (0.5 * g * t * t);
                assert!(Vec3::from_slice(xyz).distance(expected) < 0.0001);
            }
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
        world.fill_box(IVec3::new(46, 21, 60), IVec3::new(60, 22, 76), ids::GRASS);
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
        assert!(dry.len() > 1000);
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
        let half = grass_columns(papinvox_core::res()) as i32 * (papinvox_core::res() / 2).max(1);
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
            let home = |p: [f32; 3]| p[0] >= 0. && p[2] >= 0.;
            assert!(all.iter().filter(|b| home(at(b))).count() > 1000);
            assert!(all.iter().filter(|b| !home(at(b))).count() > 1000);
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
        let half = grass_columns(papinvox_core::res()) as i32 * (papinvox_core::res() / 2).max(1);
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
        let mut world = World::with_chunks(IVec3::new(4, 2, 4));
        world.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), ids::GRASS);
        // a pool over the grass from x 50 to 70, one cell of air under it
        world.fill_box(IVec3::new(50, 9, 50), IVec3::new(70, 12, 70), ids::WATER);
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
        let (all, jobs) = blades(&renderer.effects, &device, &queue);
        assert_eq!(jobs as usize, all.len());
        assert!(all.len() > 1000);
        let wet = |b: &&[u32; 4]| (50.0..70.0).contains(&f32::from_bits(b[0])) && (50.0..70.0).contains(&f32::from_bits(b[2]));
        assert_eq!(all.iter().filter(wet).count(), 0);
        // just outside the pool the meadow keeps its grass
        assert!(all.iter().any(|b| (40.0..48.0).contains(&f32::from_bits(b[0])) && (50.0..70.0).contains(&f32::from_bits(b[2]))));
    }
}
