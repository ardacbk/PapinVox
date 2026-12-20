//! Glass and polished surfaces (finish.wgsl): a pass after the particles
//! that mirrors, tints and blurs the pixels the trace marked. It exists only
//! when some registered material needs it, and runs only while one is about.
//! The faint mirror images of glass are traced first, one invocation for a
//! square of four pixels (`finish_lend`), then the pixels are finished.

use super::*;
use crate::renderer::{Later, ScenePipelines};

pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/finish.wgsl"))
}

pub(crate) struct FinishPass {
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    /// With full lighting in the mirrors, and with the fast one: the faint
    /// images, then the pixels.
    pipelines: Later<[[ScenePipelines; 2]; 2]>,
    bg: wgpu::BindGroup,
    /// The faint images of both panes of each square of pixels.
    far: wgpu::Buffer,
    extent: wgpu::Extent3d,
}

/// Everything the pass reads, by binding.
pub(crate) struct FinishInputs<'a> {
    pub(crate) buffers: [(u32, &'a wgpu::Buffer); 13],
    pub(crate) textures: [(u32, &'a wgpu::TextureView); 8],
    pub(crate) sampler: &'a wgpu::Sampler,
    pub(crate) size: (u32, u32),
}

impl FinishPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        inputs: &FinishInputs,
        fire: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: c, ty, count: None };
        let uniform = |b| entry(b, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None });
        let tex = |b, filterable, view_dimension| {
            entry(b, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false })
        };
        use wgpu::TextureViewDimension::{D2, D3};
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("finish bgl"),
            entries: &[
                uniform(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                entry(4, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR_FORMAT, view_dimension: D2 }),
                storage_entry(7),
                tex(16, false, D2),
                tex(17, false, D2),
                uniform(18),
                tex(19, true, D3),
                tex(20, true, D2),
                entry(21, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                tex(23, false, D2),
                uniform(24),
                storage_entry(25),
                storage_entry(26),
                storage_entry(27),
                storage_entry(29),
                storage_entry(30),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(34)
                },
                tex(35, false, D2),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(39)
                },
                entry(36, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: D2, multisampled: false }),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("finish pl"),
            bind_group_layouts: &[&bgl, fire],
            push_constant_ranges: &[],
        });
        let pipelines = Self::compile(device, &layout, module, cache);
        let (bg, far, extent) = Self::bind_group(device, &bgl, inputs);
        Self { bgl, layout, pipelines, bg, far, extent }
    }

    /// In the background: seldom does a game start in front of glass.
    fn compile(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Later<[[ScenePipelines; 2]; 2]> {
        let (device, layout, module, cache) = (device.clone(), layout.clone(), module.clone(), cache.cloned());
        Later::new(move || {
            ["finish_lend", "finish"].map(|entry| [false, true].map(|fast| ScenePipelines::new(&device, &layout, &module, entry, fast, true, cache.as_ref())))
        })
    }

    /// The pipelines again from changed recipes.
    pub(crate) fn recompile(&mut self, device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) {
        self.pipelines = Self::compile(device, &self.layout, module, cache);
    }

    fn bind_group(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, inputs: &FinishInputs) -> (wgpu::BindGroup, wgpu::Buffer, wgpu::Extent3d) {
        let squares = u64::from(inputs.size.0.max(1).div_ceil(2)) * u64::from(inputs.size.1.max(1).div_ceil(2));
        let far = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faint mirror images"),
            size: squares * 2 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut entries: Vec<wgpu::BindGroupEntry> =
            inputs.buffers.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
        entries.extend(inputs.textures.iter().map(|&(binding, v)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }));
        entries.push(wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(inputs.sampler) });
        entries.push(wgpu::BindGroupEntry { binding: 39, resource: far.as_entire_binding() });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("finish bg"), layout: bgl, entries: &entries });
        (bg, far, wgpu::Extent3d { width: inputs.size.0.max(1), height: inputs.size.1.max(1), depth_or_array_layers: 1 })
    }

    pub(crate) fn bind(&mut self, device: &wgpu::Device, inputs: &FinishInputs) {
        (self.bg, self.far, self.extent) = Self::bind_group(device, &self.bgl, inputs);
    }

    /// Work on the finished picture `hdr`, through the copy the water
    /// reflections use too.
    pub(crate) fn run(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        (hdr, copy): (&wgpu::Texture, &wgpu::Texture),
        fast: bool,
        bodies: u32,
        fire: &wgpu::BindGroup,
        ts: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        enc.copy_texture_to_texture(hdr.as_image_copy(), copy.as_image_copy(), self.extent);
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("glass and polish"), timestamp_writes: ts });
        let [lend, finish] = self.pipelines.get();
        cp.set_bind_group(0, &self.bg, &[]);
        cp.set_bind_group(1, fire, &[]);
        cp.set_pipeline(lend[usize::from(fast)].for_scene(bodies));
        cp.dispatch_workgroups(self.extent.width.div_ceil(16), self.extent.height.div_ceil(16), 1);
        cp.set_pipeline(finish[usize::from(fast)].for_scene(bodies));
        cp.dispatch_workgroups(self.extent.width.div_ceil(16), self.extent.height.div_ceil(16), 1);
    }
}
