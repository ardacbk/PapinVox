//! Temporal anti-aliasing: the jitter of the traced pixels and the pass that
//! blends each frame into the history (and upscales a reduced render).

use super::*;

/// Share of the new frame in the temporal blend.
pub(crate) const TAA_BLEND: f32 = 0.1;
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub(crate) struct TaaParams {
    pub(crate) cur: CamRows,
    pub(crate) prev: CamRows,
    pub(crate) jitter: [f32; 4],
}

/// Halton(2, 3) jitter in pixels, -0.5..0.5, over a `cycle`-frame cycle.
pub(crate) fn taa_jitter(frame: u32, cycle: u32) -> (f32, f32) {
    let halton = |mut i: u32, b: u32| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= b as f32;
            r += f * (i % b) as f32;
            i /= b;
        }
        r
    };
    let i = frame % cycle + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// Temporal anti-aliasing state: the resolved frame, last frame's result and
/// last frame's camera (see taa.wgsl). History is always at output resolution.
pub(crate) struct Taa {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bg: [wgpu::BindGroup; 2],
    pub(crate) blit_bg: [wgpu::BindGroup; 2],
    pub(crate) params: wgpu::Buffer,
    pub(crate) views: [wgpu::TextureView; 2],
    pub(crate) dst: usize,
    pub(crate) extent: wgpu::Extent3d,
    pub(crate) prev: Option<CamRows>,
}

impl Taa {
    pub(crate) fn new(
        device: &wgpu::Device,
        size: (u32, u32),
        hdr: &wgpu::TextureView,
        scene_depth: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        blit_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let extent = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        let views = ["taa even", "taa odd"].map(|label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("taa"), source: wgpu::ShaderSource::Wgsl(TAA_WGSL.into()) });
        let tex_entry = |binding, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_entry(1, true),
                tex_entry(2, false),
                tex_entry(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa params"),
            size: std::mem::size_of::<TaaParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = Self::bind(device, &bgl, &params, hdr, scene_depth, &views, sampler);
        let blit_bg = views.each_ref().map(|view| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blit taa bg"),
                layout: blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        });
        let pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("taa pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("taa"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, bg, blit_bg, params, views, dst: 0, extent, prev: None }
    }

    pub(crate) fn rebind_inputs(&mut self, device: &wgpu::Device, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, sampler: &wgpu::Sampler) {
        self.bg = Self::bind(device, &self.pipeline.get_bind_group_layout(0), &self.params, hdr, depth, &self.views, sampler);
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        views: &[wgpu::TextureView; 2],
        sampler: &wgpu::Sampler,
    ) -> [wgpu::BindGroup; 2] {
        [0, 1].map(|dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[1 - dst]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&views[dst]) },
                ],
            })
        })
    }
}
