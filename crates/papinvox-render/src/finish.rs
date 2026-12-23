//! Glass and polished surfaces (finish.wgsl): a pass after the particles
//! that mirrors, tints and blurs the pixels the trace marked. It exists only
//! when some registered material needs it, and runs only while one is about.
//! The faint mirror images of glass are traced first, one invocation for a
//! square of four pixels (`finish_lend`), then the pixels are finished.

use super::*;

pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/finish.wgsl"))
}

pub(crate) struct FinishPass {
    slots: Slots,
    layout: wgpu::PipelineLayout,
    /// The faint images, then the pixels.
    pipelines: Later<[ScenePipelines; 2]>,
    /// The faint images of both panes of each square of pixels.
    far: wgpu::Buffer,
}

fn faint_images(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    storage_buffer(device, "faint mirror images", size.0.div_ceil(2) as usize * size.1.div_ceil(2) as usize * 2 * 16)
}

impl FinishPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        size: (u32, u32),
        fire: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let slots = Slots::new(
            device,
            "glass and polish",
            wgpu::ShaderStages::COMPUTE,
            &[
                PARAMS,
                INDEX,
                POOL,
                PALETTE,
                HDR_OUT,
                BODIES,
                DEPTH,
                PICTURE,
                LOOK_PARAMS,
                LOOK_NOISE,
                LOOK_LUT,
                LOOK_SAMPLER,
                SUN_MAP,
                SUN_JOBS,
                LIGHTS,
                LIGHT_GRID,
                HIGHLIGHT,
                LEVELS,
                NEAR_LAND,
                HITS,
                SUN_GLASS,
                EFFECTS_DEPTH,
                FAINT_IMAGES,
            ],
        );
        let layout = slots.pipeline_layout(device, &[fire]);
        Self { slots, pipelines: Self::compile(device, &layout, module, cache), layout, far: faint_images(device, size) }
    }

    /// In the background: seldom does a game start in front of glass.
    fn compile(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Later<[ScenePipelines; 2]> {
        let (device, layout, module, cache) = (device.clone(), layout.clone(), module.clone(), cache.cloned());
        Later::new(move || ["finish_lend", "finish"].map(|entry| ScenePipelines::new(&device, &layout, &module, entry, true, cache.as_ref())))
    }

    /// Wait for the pipelines.
    pub(crate) fn wait(&mut self) {
        self.pipelines.get();
    }

    /// The pipelines again from changed recipes.
    pub(crate) fn recompile(&mut self, device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) {
        self.pipelines = Self::compile(device, &self.layout, module, cache);
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        self.far = faint_images(device, size);
    }

    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, &bound.clone().buffers([(FAINT_IMAGES, &self.far)]))
    }

    /// Work on the finished picture, through the `copy` the water
    /// reflections use too.
    pub(crate) fn run(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        (screen, copy): (&Screen, &wgpu::Texture),
        groups: [&wgpu::BindGroup; 2],
        bodies: u32,
        timer: Option<&GpuTimer>,
    ) {
        enc.copy_texture_to_texture(screen.hdr.as_image_copy(), copy.as_image_copy(), copy.size());
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glass and polish"),
            timestamp_writes: timer.map(|t| t.compute(Timed::Particles, false, true)),
        });
        for (i, group) in groups.into_iter().enumerate() {
            cp.set_bind_group(i as u32, group, &[]);
        }
        let (x, y) = screen.groups(16);
        for pipeline in self.pipelines.get() {
            cp.set_pipeline(pipeline.for_scene(bodies));
            cp.dispatch_workgroups(x, y, 1);
        }
    }
}
