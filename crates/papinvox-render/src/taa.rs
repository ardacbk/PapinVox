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

/// Temporal anti-aliasing: the last two resolved frames and last frame's
/// camera (see taa.wgsl), always at output resolution.
pub(crate) struct Taa {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    size: (u32, u32),
    /// Resolved frames, by turns; the one written last.
    pub(crate) views: [wgpu::TextureView; 2],
    pub(crate) latest: usize,
    /// To write each of them, and to show it.
    groups: [wgpu::BindGroup; 2],
    pub(crate) shown: [wgpu::BindGroup; 2],
    prev: Option<CamRows>,
}

impl Taa {
    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32), screen: &Screen, blit: &Blit, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("taa"), source: wgpu::ShaderSource::Wgsl(TAA_WGSL.into()) });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let view_dimension = wgpu::TextureViewDimension::D2;
        let texture =
            |filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, texture(true)),
                entry(2, texture(false)),
                entry(3, texture(true)),
                entry(4, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(5, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR_FORMAT, view_dimension }),
            ],
        });
        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("taa"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let pipeline = compute_pipeline(device, &pipeline_layout, &module, "resolve", cache);
        let params = uniform_buffer::<TaaParams>(device, "taa params");
        let views = Self::frames(device, size);
        let groups = Self::groups(device, &layout, &params, screen, &views, blit);
        let shown = views.each_ref().map(|v| blit.source(device, v));
        Self { pipeline, params, size, views, latest: 0, groups, shown, prev: None }
    }

    fn frames(device: &wgpu::Device, size: (u32, u32)) -> [wgpu::TextureView; 2] {
        let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        ["taa even", "taa odd"].map(|label| texture(device, label, size, HDR_FORMAT, usage).create_view(&Default::default()))
    }

    fn groups(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        screen: &Screen,
        views: &[wgpu::TextureView; 2],
        blit: &Blit,
    ) -> [wgpu::BindGroup; 2] {
        [0, 1].map(|dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&screen.hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&screen.depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[1 - dst]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&blit.sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&views[dst]) },
                ],
            })
        })
    }

    /// The traced picture is another (`screen`), shown at `size`. What was
    /// resolved stays while that is the same.
    pub(crate) fn resize(&mut self, device: &wgpu::Device, size: (u32, u32), screen: &Screen, blit: &Blit) {
        if self.size != size {
            self.size = size;
            self.views = Self::frames(device, size);
            self.shown = self.views.each_ref().map(|v| blit.source(device, v));
            self.prev = None;
        }
        self.groups = Self::groups(device, &self.pipeline.get_bind_group_layout(0), &self.params, screen, &self.views, blit);
    }

    /// The next frame does not follow from the last.
    pub(crate) fn forget(&mut self) {
        self.prev = None;
    }

    /// Resolve the frame just traced from `camera` with `jitter`.
    pub(crate) fn run(&mut self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, camera: CamRows, jitter: (f32, f32), timer: Option<&GpuTimer>) {
        self.latest = 1 - self.latest;
        let prev = self.prev.replace(camera);
        let valid = f32::from(prev.is_some());
        let params = TaaParams { cur: camera, prev: prev.unwrap_or(camera), jitter: [jitter.0, jitter.1, TAA_BLEND, valid] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let mut cp =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("taa"), timestamp_writes: timer.map(|t| t.compute(Timed::Taa, true, true)) });
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, &self.groups[self.latest], &[]);
        cp.dispatch_workgroups(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
    }
}
