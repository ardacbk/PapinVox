//! GPU effects: particles simulated and drawn on the GPU (effects.wgsl,
//! particles.wgsl), fed by the emitters `papinvox_core::effects` produces.
//!
//! Per frame the CPU uploads only the new emitters (64 bytes each) and a
//! small parameter block. Particles sit in a ring buffer: new ones overwrite
//! the oldest, `fx_update` moves the live ones against the world grid and
//! lists the survivors for an indirect draw. Leaves, which take long to come
//! down, have a ring of their own.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use papinvox_core::effects::{Emitter, MAX_NEW_PER_FRAME};
use papinvox_core::nature::Vortex;

use crate::*;

pub const EFFECTS_WGSL: &str = include_str!("shaders/effects.wgsl");
/// Particle slots (32 bytes each).
pub const PARTICLE_CAP: u32 = 1 << 17;
/// Those of leaves, after the others: room for all the simulation has in the
/// air ([`papinvox_core::leaves`]), four cubes each, and as many again that
/// float or lie for a while.
pub const LEAF_CAP: u32 = 1 << 17;
/// So many seconds a leaf may lie longer than it was given (effects.wgsl
/// `leaf_goes`).
const LIES_S: f32 = 12.0;
/// Emitters per frame at most.
pub const MAX_EMITTERS: usize = 4096;
const CUBE_VERTS: u32 = 36;
/// The volume draw's arguments, after the cubes'. The live particle lists
/// grow from opposite ends.
const VAPOUR_ARGS: u64 = 16;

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
    air: Air,
}

/// The moving air, for what it carries.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub(crate) struct Air {
    /// The mean wind, m/s, and 1 if the air moves at all.
    wind: [f32; 4],
    /// Whirlwinds: the foot (cells of the grid) and the radius (m), then how
    /// it goes and its strongest wind (m/s).
    vortices: [[[f32; 4]; 2]; 2],
}

impl Air {
    /// `origin`: the grid's low corner in global cells.
    pub(crate) fn new(wind: Vec3, vortices: impl Iterator<Item = Vortex>, origin: Vec3) -> Self {
        let mut out = Self::default();
        for (to, v) in out.vortices.iter_mut().zip(vortices) {
            *to = [(v.at - origin).extend(v.radius).to_array(), v.going.extend(v.speed).to_array()];
        }
        let moves = wind != Vec3::ZERO || out.vortices[0][1][3] > 0.0;
        out.wind = wind.extend(f32::from(u8::from(moves))).to_array();
        out
    }
}

#[derive(Clone, Debug, Default)]
pub struct FxStats {
    /// Particles started in the last frame.
    pub emitted_last: u32,
    pub emitted_total: u64,
}

/// A step of the effects: seconds since the last and in all, and the frame's
/// number.
#[derive(Clone, Copy)]
pub(crate) struct EffectsStep {
    pub(crate) dt: f32,
    pub(crate) time: f32,
    pub(crate) frame: u32,
    pub(crate) air: Air,
}

pub struct Effects {
    emit_pipe: wgpu::ComputePipeline,
    update_pipe: wgpu::ComputePipeline,
    cube_pipe: wgpu::RenderPipeline,
    vapour_pipe: wgpu::RenderPipeline,
    slots: Slots,
    pub(crate) draw_slots: Slots,
    particles: wgpu::Buffer,
    emitters: wgpu::Buffer,
    args: wgpu::Buffer,
    alive: wgpu::Buffer,
    params: wgpu::Buffer,
    head: u32,
    leaf_head: u32,
    /// Seconds until the last leaf is gone for certain.
    leaves_s: f32,
    /// What starts in the next frame, and how many: leaves apart.
    pending: Vec<GpuEmitter>,
    pending_n: u32,
    leaves: Vec<GpuEmitter>,
    leaves_n: u32,
    pub stats: FxStats,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

/// A pipeline drawing the vertices of `entry` into the HDR image, sorted among
/// the other effects by their depth.
pub(crate) fn effect_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let vapour = entry == "vs_vapour";
    let over =
        wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let blend = vapour.then_some(wgpu::BlendState { color: over, alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, ..over } });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some(entry), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(match entry {
                "vs_vapour" => "fs_vapour",
                "vs_cloth" => "fs_cloth",
                _ => "fs",
            }),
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
        cache,
    })
}

impl Effects {
    /// `module`: the trace with the effects; `draw_module`: particles.wgsl.
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, draw_module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(
            device,
            "effects",
            wgpu::ShaderStages::COMPUTE,
            &[PARAMS, INDEX, POOL, PALETTE, BODIES, PARTICLES, EMITTERS, DRAW_ARGS, ALIVE, EFFECT_PARAMS, LEVELS, NEAR_LAND, WINDS, LOOK_NOISE, LOOK_SAMPLER],
        );
        let layout = slots.pipeline_layout(device, &[]);
        let compute = |entry| compute_pipeline(device, &layout, module, entry, cache);
        let draw_slots = Slots::new(
            device,
            "effects draw",
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            &[PARAMS, PALETTE, PARTICLES, ALIVE, EFFECT_PARAMS, DEPTH, LIGHTS, LIGHT_GRID],
        );
        let draw_layout = draw_slots.pipeline_layout(device, &[]);
        let render = |entry| effect_pipeline(device, &draw_layout, draw_module, entry, cache);
        use wgpu::BufferUsages as U;
        let readback = if cfg!(test) { U::COPY_SRC } else { U::empty() };
        let particles = buffer(device, "particles", u64::from(PARTICLE_CAP + LEAF_CAP) * 32, U::STORAGE | U::COPY_DST | readback);
        let emitters = buffer(device, "emitters", (MAX_EMITTERS * std::mem::size_of::<GpuEmitter>()) as u64, U::STORAGE | U::COPY_DST);
        let args = buffer(device, "effects draw args", VAPOUR_ARGS + 16, U::STORAGE | U::INDIRECT | U::COPY_DST | readback);
        let alive = buffer(device, "live particles", u64::from(PARTICLE_CAP + LEAF_CAP) * 4, U::STORAGE);
        let params = buffer(device, "effects params", std::mem::size_of::<FxParams>() as u64, U::UNIFORM | U::COPY_DST);
        Self {
            emit_pipe: compute("fx_emit"),
            update_pipe: compute("fx_update"),
            cube_pipe: render("vs"),
            vapour_pipe: render("vs_vapour"),
            slots,
            draw_slots,
            particles,
            emitters,
            args,
            alive,
            params,
            head: 0,
            leaf_head: 0,
            leaves_s: 0.0,
            pending: Vec::new(),
            pending_n: 0,
            leaves: Vec::new(),
            leaves_n: 0,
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
        ]);
        [&self.slots, &self.draw_slots].map(|slots| slots.group(device, &bound))
    }

    /// Queue new particles for the next frame; `origin` is the grid's low
    /// corner in global cells. Beyond the per-frame budget they are dropped.
    pub fn emit(&mut self, emitters: &[Emitter], origin: Vec3) {
        for e in emitters {
            let started = self.pending_n + self.leaves_n;
            if self.pending.len() + self.leaves.len() >= MAX_EMITTERS || started >= MAX_NEW_PER_FRAME {
                break;
            }
            let count = e.count.min(MAX_NEW_PER_FRAME - started);
            if count == 0 {
                continue;
            }
            let p = e.pos - origin;
            let leaf = e.kind == papinvox_core::effects::Kind::Leaf;
            let (list, n) = if leaf { (&mut self.leaves, &mut self.leaves_n) } else { (&mut self.pending, &mut self.pending_n) };
            if leaf {
                self.leaves_s = self.leaves_s.max(e.life.0.max(e.life.1) + LIES_S);
            }
            list.push(GpuEmitter {
                pos: p.to_array(),
                first: *n,
                spread: e.spread.to_array(),
                life0: e.life.0,
                vel: e.vel.to_array(),
                life1: e.life.1.max(e.life.0),
                jitter: e.jitter,
                ring: e.ring,
                up: e.up,
                info: (e.kind as u32 & 0xF) | (e.size.clamp(1, 15) << 4) | ((e.material as u32 & 0xFF) << 8),
            });
            *n += count;
        }
    }

    /// Forget all particles (new world).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.particles, 0, &vec![0u8; (PARTICLE_CAP + LEAF_CAP) as usize * 32]);
        self.pending.clear();
        self.leaves.clear();
        (self.pending_n, self.leaves_n) = (0, 0);
    }

    /// Record this frame's simulation: emit and move. `group`: the first of
    /// [`Self::groups`].
    pub(crate) fn simulate(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        step: EffectsStep,
        timer: Option<&GpuTimer>,
    ) {
        let EffectsStep { dt, time, frame, air } = step;
        let cpm = 1.0 / papinvox_core::VOXEL_M;
        // the leaves follow the others
        let others = self.pending_n;
        self.pending.extend(self.leaves.drain(..).map(|e| GpuEmitter { first: others + e.first, ..e }));
        let started = others + self.leaves_n;
        let p = FxParams {
            a: [dt, time, papinvox_core::physics::GRAVITY_MS2 * cpm, cpm],
            b: [self.head, started, self.pending.len() as u32, PARTICLE_CAP],
            c: [frame.wrapping_mul(2654435761), others, self.leaf_head, LEAF_CAP],
            air,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        if !self.pending.is_empty() {
            queue.write_buffer(&self.emitters, 0, bytemuck::cast_slice(&self.pending));
        }
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[CUBE_VERTS, 0, 0, 0]));
        queue.write_buffer(&self.args, VAPOUR_ARGS, bytemuck::cast_slice(&[18u32, 0, 0, 0]));
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("effects"),
                timestamp_writes: timer.map(|t| t.compute(Timed::Particles, true, false)),
            });
            cp.set_bind_group(0, group, &[]);
            if started > 0 {
                cp.set_pipeline(&self.emit_pipe);
                cp.dispatch_workgroups(started.div_ceil(64), 1, 1);
            }
            cp.set_pipeline(&self.update_pipe);
            let slots = if self.leaves_s > 0.0 { PARTICLE_CAP + LEAF_CAP } else { PARTICLE_CAP };
            cp.dispatch_workgroups(slots.div_ceil(256), 1, 1);
        }
        self.leaves_s = (self.leaves_s - dt).max(0.0);
        self.head = (self.head + others) % PARTICLE_CAP;
        self.leaf_head = (self.leaf_head + self.leaves_n) % LEAF_CAP;
        self.stats.emitted_last = started;
        self.stats.emitted_total += u64::from(started);
        self.pending.clear();
        (self.pending_n, self.leaves_n) = (0, 0);
    }

    /// Blend smoke over the hot core of the flames and all opaque particles.
    pub(crate) fn draw_vapour(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        rp.set_pipeline(&self.vapour_pipe);
        rp.set_bind_group(0, group, &[]);
        rp.draw_indirect(&self.args, VAPOUR_ARGS);
    }

    /// Draw the live particles, in a render pass over the HDR image with the
    /// effects depth buffer. `group`: the second of [`Self::groups`].
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        rp.set_bind_group(0, group, &[]);
        rp.set_pipeline(&self.cube_pipe);
        rp.draw_indirect(&self.args, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Renderer;
    use papinvox_core::{effects::Kind, raycast::GpuGrid, world::World};

    /// Leaves on their way through a downpour, of which more falls meanwhile
    /// than there is room for.
    #[test]
    fn rain_does_not_wash_leaves_out_of_the_air() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the leaves in the rain");
            return;
        };
        let world = World::with_chunks(IVec3::splat(2));
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::splat(8));
        let mut r = Renderer::new(&device, &queue, wgpu::TextureFormat::Rgba8UnormSrgb, &grid, (96, 64));
        let size = papinvox_core::effects::LEAF_BOUND;
        r.emit(&[Emitter { size, life: (9., 9.), ..Emitter::new(Kind::Leaf, Vec3::splat(31.5), 4) }]);
        let rain = Emitter { life: (1., 1.), ..Emitter::new(Kind::Rain, Vec3::new(20., 60., 20.), MAX_NEW_PER_FRAME - 4) };
        for _ in 0..=PARTICLE_CAP / rain.count {
            r.emit(&[rain]);
            r.simulate_effects(&device, &queue, 1. / 60.);
        }
        let all = u64::from(PARTICLE_CAP + LEAF_CAP) * 32;
        let data = buffer(&device, "leaf readback", all, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&r.effects.particles, 0, &data, 0, all);
        queue.submit(Some(enc.finish()));
        data.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let bytes = data.slice(..).get_mapped_range();
        // (position and life, then velocity and what it is)
        let slots: &[[u32; 8]] = bytemuck::cast_slice(&bytes);
        let leaves = slots.iter().filter(|p| p[7] & 15 == Kind::Leaf as u32 && f32::from_bits(p[3]) > 8.).count();
        assert_eq!(leaves, 4, "the cubes of the leaf that are still in the air");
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
}
