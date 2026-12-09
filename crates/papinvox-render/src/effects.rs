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
use glam::Vec3;
use papinvox_core::effects::{Emitter, MAX_NEW_PER_FRAME};

pub const EFFECTS_WGSL: &str = include_str!("shaders/effects.wgsl");
/// Particle slots (32 bytes each).
pub const PARTICLE_CAP: u32 = 1 << 17;
/// Emitters per frame at most.
pub const MAX_EMITTERS: usize = 4096;
/// Grass blades at most (16 bytes each).
pub const GRASS_CAP: u32 = 3 << 16;
const CUBE_VERTS: u32 = 36;
const BLADE_VERTS: u32 = 54;
// Two DrawIndirect commands followed by the shared blade allocation count.
// Starting the far draw at vertex 54 selects the single-box blade geometry.
const GRASS_DRAW_ARGS: [u32; 9] = [BLADE_VERTS, 0, 0, 0, 18, 0, BLADE_VERTS, 0, 0];
/// Grass radius around the camera, metres.
pub(crate) const GRASS_RADIUS_M: f32 = 18.0;
const GRASS_RESCAN_M: f32 = 1.5;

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
    /// x = pusher count, y = grass scan margin in cells
    k: [u32; 4],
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
    cube_pipe: wgpu::RenderPipeline,
    blade_pipe: wgpu::RenderPipeline,
    cbgl: wgpu::BindGroupLayout,
    rbgl: wgpu::BindGroupLayout,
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
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&rpl),
                vertex: wgpu::VertexState { module: &rmod, entry_point: Some(entry), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &rmod,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: hdr, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: zbuf,
                    depth_write_enabled: true,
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
        let particles = buffer(device, "particles", PARTICLE_CAP as u64 * 32, U::STORAGE | U::COPY_DST);
        let emitters = buffer(device, "emitters", (MAX_EMITTERS * std::mem::size_of::<GpuEmitter>()) as u64, U::STORAGE | U::COPY_DST);
        let args = buffer(device, "effects draw args", 16 + std::mem::size_of_val(&GRASS_DRAW_ARGS) as u64, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let alive = buffer(device, "live particles", PARTICLE_CAP as u64 * 4, U::STORAGE);
        let params = buffer(device, "effects params", std::mem::size_of::<FxParams>() as u64, U::UNIFORM | U::COPY_DST);
        let grass = buffer(device, "grass", GRASS_CAP as u64 * 16, U::STORAGE);
        Self {
            emit_pipe,
            update_pipe,
            grass_pipe,
            cube_pipe,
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
    ) {
        self.cbg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects bg"),
            layout: &self.cbgl,
            entries: &[
                e(0, params),
                e(1, index),
                e(2, pool),
                e(3, palette),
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
        self.grass_dirty = true;
    }

    /// The terrain changed in the way `change` says: dug or built ground
    /// rebuilds the grass on the next frame, water alone within half a
    /// second (a flowing stream does not rebuild it every few frames).
    pub fn terrain_changed_as(&mut self, change: TerrainChange) {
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
        self.frames_since_scan += 1;
        let moved = self.grass_at.is_none_or(|at| {
            let d = cam - at;
            Vec3::new(d.x, 0.0, d.z).length() > GRASS_RESCAN_M * cpm || d.y.abs() > 3.0 * cpm
        });
        let scan = grass
            && (moved
                || self.grass_now
                || (self.grass_dirty && self.frames_since_scan >= 6)
                || (self.grass_wet && self.frames_since_scan >= 30)
                || self.frames_since_scan >= 240);
        let margin = GRASS_RESCAN_M * cpm;
        let scan_radius = radius + margin;
        let n = ((2.0 * scan_radius) as i32 / spacing + 2) as u32;
        let low = |v: f32| ((v - scan_radius).floor() as i32).div_euclid(spacing) * spacing;
        let p = FxParams {
            a: [dt, time, 9.81 * cpm, cpm],
            b: [self.head, self.pending_n, self.pending.len() as u32, PARTICLE_CAP],
            c: [frame.wrapping_mul(2654435761), GRASS_CAP, n, spacing as u32],
            g: [low(cam.x), (cam.y + 8.0 * cpm) as i32, low(cam.z), (cam.y - 30.0 * cpm) as i32],
            h: [cam.x, cam.y, cam.z, if grass { radius } else { 0.0 }],
            k: [self.pushers.len().min(MAX_PUSHERS) as u32, margin.ceil() as u32, 0, 0],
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
            }
        }
        if scan {
            self.grass_at = Some(cam);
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
