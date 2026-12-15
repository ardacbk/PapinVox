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
    papinvox_core::res() as f32 * 0.5
}

pub(crate) fn ripple_extent() -> wgpu::Extent3d {
    wgpu::Extent3d { width: RIPPLE_N as u32, height: RIPPLE_N as u32, depth_or_array_layers: 1 }
}

impl Ripples {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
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
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ripple bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RIPPLE_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                storage_entry(3),
            ],
        });
        // The initial step moves the window and adds the impacts.
        // All catch-up steps share a second immutable parameter block.
        let params = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ripple params"),
                size: std::mem::size_of::<RippleParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let impacts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ripple impacts"),
            size: (MAX_IMPACTS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ripple bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params[i].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&a_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&b_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: impacts.as_entire_binding() },
                ],
            })
        });
        let pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ripple pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ripple"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("ripple_step"),
            compilation_options: Default::default(),
            cache: None,
        });
        // a far-away start origin: the first step clears the whole window
        Self { pipeline, bg, params, impacts, a, b, a_view, origin: [i32::MIN / 4, i32::MIN / 4], clock: RippleClock::default(), active: false }
    }
}
