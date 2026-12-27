//! Bloom (see bloom.wgsl): the bright parts of the frame blurred over a chain
//! of half-size copies and added back in the blit, before tone mapping.

use crate::gpu::{compute_pipeline, texture, uniform_buffer};
use crate::HDR_FORMAT;

pub const BLOOM_WGSL: &str = include_str!("shaders/bloom.wgsl");

/// Copies in the chain, the first at half the output size.
const LEVELS: usize = 6;
/// How much of the blurred light is added back.
pub const BLOOM_STRENGTH: f32 = 0.3;

pub(crate) struct Bloom {
    prefilter: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    up: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    /// Group 1 of the blit: the bloom and its strength.
    pub out_bgl: wgpu::BindGroupLayout,
    strength: wgpu::Buffer,
}

/// The copies for an output size, and what each pass over them is bound to.
pub(crate) struct Chain {
    sizes: Vec<(u32, u32)>,
    /// Prefilter reading the traced frame (TAA off) or the resolved one.
    pre_hdr: wgpu::BindGroup,
    pre_taa: [wgpu::BindGroup; 2],
    downs: Vec<wgpu::BindGroup>,
    /// From the smallest level up.
    ups: Vec<wgpu::BindGroup>,
    /// Group 1 of the blit.
    pub(crate) out: wgpu::BindGroup,
}

impl Bloom {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bloom"), source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()) });
        let tex = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let cs = wgpu::ShaderStages::COMPUTE;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom bgl"),
            entries: &[
                tex(0, cs),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                tex(3, cs),
            ],
        });
        let out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom out bgl"),
            entries: &[
                tex(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("bloom pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipe = |entry| compute_pipeline(device, &pl, &module, entry, cache);
        let strength = uniform_buffer::<[f32; 8]>(device, "bloom strength");
        Self { prefilter: pipe("prefilter"), down: pipe("down"), up: pipe("up"), bgl, out_bgl, strength }
    }

    /// The chain for an output of `size`, reading `hdr` (TAA off) or
    /// `resolved` (TAA on).
    pub fn chain(&self, device: &wgpu::Device, size: (u32, u32), hdr: &wgpu::TextureView, resolved: &[wgpu::TextureView; 2], sampler: &wgpu::Sampler) -> Chain {
        let sizes: Vec<_> = (0..LEVELS).map(|i| ((size.0 >> (i + 1)).max(1), (size.1 >> (i + 1)).max(1))).collect();
        let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let make = |label, size| texture(device, label, size, HDR_FORMAT, usage).create_view(&Default::default());
        let downs: Vec<_> = sizes.iter().map(|&s| make("bloom down", s)).collect();
        // ups[i] has the size of level i; the smallest level needs none
        let ups: Vec<_> = sizes[..LEVELS - 1].iter().map(|&s| make("bloom up", s)).collect();
        let bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView, add: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(add) },
                ],
            })
        };
        Chain {
            pre_hdr: bg(hdr, &downs[0], hdr),
            pre_taa: resolved.each_ref().map(|view| bg(view, &downs[0], view)),
            downs: (1..LEVELS).map(|i| bg(&downs[i - 1], &downs[i], &downs[i - 1])).collect(),
            ups: (0..LEVELS - 1)
                .rev()
                .map(|i| {
                    let smaller = if i == LEVELS - 2 { &downs[i + 1] } else { &ups[i + 1] };
                    bg(smaller, &ups[i], &downs[i])
                })
                .collect(),
            out: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom out bg"),
                layout: &self.out_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ups[0]) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.strength.as_entire_binding() },
                ],
            }),
            sizes,
        }
    }

    /// How much bloom the blit adds (0: none, the chain need not run), how
    /// much it sharpens (0: not at all; an upscaled image) and the tint at
    /// the edges of the view (rgb and reach, 0: none).
    pub fn set_composite(&self, queue: &wgpu::Queue, strength: f32, exposure: f32, sharpen: f32, edge: [f32; 4]) {
        // the chain sums one blurred copy per level
        let [r, g, b, a] = edge;
        queue.write_buffer(&self.strength, 0, bytemuck::cast_slice(&[strength / LEVELS as f32, exposure, sharpen, 0.0, r, g, b, a.clamp(0.0, 1.0)]));
    }

    pub fn run(&self, cp: &mut wgpu::ComputePass<'_>, chain: &Chain, taa: Option<usize>) {
        let dispatch = |cp: &mut wgpu::ComputePass<'_>, (w, h): (u32, u32)| cp.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        cp.set_pipeline(&self.prefilter);
        cp.set_bind_group(0, taa.map_or(&chain.pre_hdr, |i| &chain.pre_taa[i]), &[]);
        dispatch(cp, chain.sizes[0]);
        cp.set_pipeline(&self.down);
        for (bg, &size) in chain.downs.iter().zip(&chain.sizes[1..]) {
            cp.set_bind_group(0, bg, &[]);
            dispatch(cp, size);
        }
        cp.set_pipeline(&self.up);
        for (bg, &size) in chain.ups.iter().zip(chain.sizes[..LEVELS - 1].iter().rev()) {
            cp.set_bind_group(0, bg, &[]);
            dispatch(cp, size);
        }
    }
}
