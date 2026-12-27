//! Water ripples: a height field around the camera, stepped on the GPU at a
//! fixed rate, with impacts from splashes and rain.

use super::*;

pub(crate) const RIPPLE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// Ripple window, texels across (5 cm each: 25.6 m).
pub const RIPPLE_N: i32 = 512;
const _: () = assert!((RIPPLE_N as u32).is_power_of_two());
/// Most ripple impacts applied per step.
pub const MAX_IMPACTS: usize = 64;
/// Ripple steps per second.
pub(crate) const RIPPLE_HZ: f32 = 60.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub(crate) struct RippleParams {
    pub(crate) origin: [i32; 2],
    pub(crate) prev_origin: [i32; 2],
    pub(crate) count: u32,
    pub(crate) c2: f32,
    pub(crate) damp: f32,
    pub(crate) n: i32,
}

/// Keep world coordinates until the next fixed step. At high frame
/// rates a rendered frame can be shorter than a ripple tick.
#[derive(Default)]
pub(crate) struct RippleClock {
    acc: f32,
    pending: Vec<[f32; 4]>,
}

impl RippleClock {
    pub(crate) fn advance(&mut self, dt: f32, hits: &[[f32; 4]]) -> (u32, Vec<[f32; 4]>) {
        self.pending.extend(hits.iter().take(MAX_IMPACTS - self.pending.len()));
        self.acc = (self.acc + dt * RIPPLE_HZ).min(3.0);
        let steps = self.acc.floor() as u32;
        self.acc -= steps as f32;
        (steps, if steps == 0 { Vec::new() } else { std::mem::take(&mut self.pending) })
    }
}

#[test]
fn impacts_survive_short_frames_and_fire_once() {
    let hit = [4.0, 9.0, 2.0, 0.3];
    let mut clock = RippleClock::default();
    let half = 0.5 / RIPPLE_HZ;
    assert_eq!(clock.advance(half, &[hit]), (0, vec![]));
    assert_eq!(clock.advance(half, &[]), (1, vec![hit]));
    assert_eq!(clock.advance(2.0 * half, &[]), (1, vec![]));
    assert_eq!(clock.advance(half, &[hit; MAX_IMPACTS]), (0, vec![]));
    assert_eq!(clock.advance(half * 5.0, &[hit]), (3, vec![hit; MAX_IMPACTS]));
}

/// Visual surface ripples: a wave-equation height field in a window that
/// follows the camera (see ripple.wgsl).
pub(crate) struct Ripples {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bg: [wgpu::BindGroup; 2],
    pub(crate) params: [wgpu::Buffer; 2],
    pub(crate) impacts: wgpu::Buffer,
    pub(crate) a: wgpu::Texture,
    pub(crate) b: wgpu::Texture,
    pub(crate) a_view: wgpu::TextureView,
    pub(crate) origin: [i32; 2],
    pub(crate) clock: RippleClock,
    pub(crate) active: bool,
}

/// Ripple texel edge in cells (5 cm).
pub(crate) fn ripple_texel() -> f32 {
    papinvox_core::RES as f32 * 0.5
}

pub(crate) fn ripple_extent() -> wgpu::Extent3d {
    wgpu::Extent3d { width: RIPPLE_N as u32, height: RIPPLE_N as u32, depth_or_array_layers: 1 }
}

impl Ripples {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: ripple_extent(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: RIPPLE_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let (a, b) = (tex("ripples a"), tex("ripples b"));
        let a_view = a.create_view(&Default::default());
        let b_view = b.create_view(&Default::default());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ripple"), source: wgpu::ShaderSource::Wgsl(RIPPLE_WGSL.into()) });
        // The initial step moves the window and adds the impacts.
        // All catch-up steps share a second immutable parameter block.
        let params = std::array::from_fn(|_| uniform_buffer::<RippleParams>(device, "ripple params"));
        let impacts = storage_buffer(device, "ripple impacts", MAX_IMPACTS * 16);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ripple"),
            layout: None,
            module: &module,
            entry_point: Some("ripple_step"),
            compilation_options: Default::default(),
            cache,
        });
        let bg = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ripple bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params[i].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&a_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&b_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: impacts.as_entire_binding() },
                ],
            })
        });
        // a far-away start origin: the first step clears the whole window
        Self { pipeline, bg, params, impacts, a, b, a_view, origin: [i32::MIN / 4, i32::MIN / 4], clock: RippleClock::default(), active: false }
    }

    /// The window as the trace takes it (`Params::ripple`).
    pub(crate) fn window(&self) -> [f32; 4] {
        [self.origin[0] as f32, self.origin[1] as f32, if self.active { ripple_texel() } else { 0.0 }, RIPPLE_N as f32]
    }

    /// Advance by `dt` seconds around `center` (grid-local cells) and add
    /// `impacts` (grid-local cells: x, z, radius, strength; a positive
    /// strength pushes the surface down).
    pub(crate) fn encode(&mut self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, center: Vec3, dt: f32, impacts: &[[f32; 4]]) {
        let (steps, impacts) = self.clock.advance(dt, impacts);
        if steps == 0 {
            return;
        }
        // The first step below consumes all queued impacts.
        // The zero-initialized field stays flat until its first impact.
        self.active |= !impacts.is_empty();
        if !self.active {
            return;
        }
        let texel = ripple_texel();
        let corner = |v: f32| (v / texel).floor() as i32 - RIPPLE_N / 2;
        let origin = [corner(center.x), corner(center.z)];
        let hits: Vec<[f32; 4]> =
            impacts.iter().take(MAX_IMPACTS).map(|&[x, z, radius, strength]| [x / texel, z / texel, (radius / texel).max(1.0), -strength]).collect();
        if !hits.is_empty() {
            queue.write_buffer(&self.impacts, 0, bytemuck::cast_slice(&hits));
        }
        for k in 0..steps {
            let first = k == 0;
            let slot = usize::from(!first);
            if k < 2 {
                let count = if first { hits.len() as u32 } else { 0 };
                let p = RippleParams { origin, prev_origin: self.origin, count, c2: 0.23, damp: 0.964, n: RIPPLE_N };
                queue.write_buffer(&self.params[slot], 0, bytemuck::bytes_of(&p));
            }
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ripple step"), timestamp_writes: None });
                cp.set_pipeline(&self.pipeline);
                cp.set_bind_group(0, &self.bg[slot], &[]);
                cp.dispatch_workgroups((RIPPLE_N as u32).div_ceil(8), (RIPPLE_N as u32).div_ceil(8), 1);
            }
            enc.copy_texture_to_texture(self.b.as_image_copy(), self.a.as_image_copy(), ripple_extent());
            self.origin = origin;
        }
    }
}
