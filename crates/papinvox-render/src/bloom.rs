//! Bloom (see bloom.wgsl): the bright parts of the frame blurred over a chain
//! of half-size copies and added back in the blit, before tone mapping.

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
    sizes: Vec<(u32, u32)>,
    /// Prefilter reading the traced frame (TAA off) or the resolved one.
    pre_hdr: Option<wgpu::BindGroup>,
    pre_taa: Option<[wgpu::BindGroup; 2]>,
    downs: Vec<wgpu::BindGroup>,
    /// From the smallest level up.
    ups: Vec<wgpu::BindGroup>,
    pub out_bg: Option<wgpu::BindGroup>,
}

impl Bloom {
    pub fn new(device: &wgpu::Device) -> Self {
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
        let pipe = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let strength = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom strength"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            prefilter: pipe("prefilter"),
            down: pipe("down"),
            up: pipe("up"),
            bgl,
            out_bgl,
            strength,
            sizes: Vec::new(),
            pre_hdr: None,
            pre_taa: None,
            downs: Vec::new(),
            ups: Vec::new(),
            out_bg: None,
        }
    }

    /// (Re)make the chain for an output of `size`, reading `hdr` (TAA off) or
    /// `resolved` (TAA on).
    pub fn bind(&mut self, device: &wgpu::Device, size: (u32, u32), hdr: &wgpu::TextureView, resolved: &[wgpu::TextureView; 2], sampler: &wgpu::Sampler) {
        self.sizes = (0..LEVELS).map(|i| ((size.0 >> (i + 1)).max(1), (size.1 >> (i + 1)).max(1))).collect();
        let make = |label, (w, h): (u32, u32)| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let downs: Vec<_> = self.sizes.iter().map(|&s| make("bloom down", s)).collect();
        // ups[i] has the size of level i; the smallest level needs none
        let ups: Vec<_> = self.sizes[..LEVELS - 1].iter().map(|&s| make("bloom up", s)).collect();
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
        self.pre_hdr = Some(bg(hdr, &downs[0], hdr));
        self.pre_taa = Some(resolved.each_ref().map(|view| bg(view, &downs[0], view)));
        self.downs = (1..LEVELS).map(|i| bg(&downs[i - 1], &downs[i], &downs[i - 1])).collect();
        self.ups = (0..LEVELS - 1)
            .rev()
            .map(|i| {
                let smaller = if i == LEVELS - 2 { &downs[i + 1] } else { &ups[i + 1] };
                bg(smaller, &ups[i], &downs[i])
            })
            .collect();
        self.out_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom out bg"),
            layout: &self.out_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ups[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: self.strength.as_entire_binding() },
            ],
        }));
    }

    /// How much bloom the blit adds (0: none, the chain need not run), how
    /// much it sharpens (0: not at all; an upscaled image) and the tint at
    /// the edges of the view (rgb and reach, 0: none).
    pub fn set_composite(&self, queue: &wgpu::Queue, strength: f32, exposure: f32, sharpen: f32, edge: [f32; 4]) {
        // the chain sums one blurred copy per level
        let [r, g, b, a] = edge;
        queue.write_buffer(&self.strength, 0, bytemuck::cast_slice(&[strength / LEVELS as f32, exposure, sharpen, 0.0, r, g, b, a.clamp(0.0, 1.0)]));
    }

    pub fn run(&self, cp: &mut wgpu::ComputePass<'_>, taa: Option<usize>) {
        let dispatch = |cp: &mut wgpu::ComputePass<'_>, (w, h): (u32, u32)| cp.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        cp.set_pipeline(&self.prefilter);
        let source = match taa {
            Some(i) => self.pre_taa.as_ref().map(|groups| &groups[i]),
            None => self.pre_hdr.as_ref(),
        };
        cp.set_bind_group(0, source, &[]);
        dispatch(cp, self.sizes[0]);
        cp.set_pipeline(&self.down);
        for (i, bg) in self.downs.iter().enumerate() {
            cp.set_bind_group(0, bg, &[]);
            dispatch(cp, self.sizes[i + 1]);
        }
        cp.set_pipeline(&self.up);
        for (k, bg) in self.ups.iter().enumerate() {
            cp.set_bind_group(0, bg, &[]);
            dispatch(cp, self.sizes[LEVELS - 2 - k]);
        }
    }
}
