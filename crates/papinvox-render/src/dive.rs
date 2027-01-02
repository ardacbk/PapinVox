//! The water the eye is in (dive.wgsl): a pass over the finished picture, so
//! that all that is drawn is seen through the water and its surface, whatever
//! drew it. It runs only while the eye is under water.

use super::*;

pub(crate) fn source(finish: &str) -> String {
    format!("{finish}\n{}", include_str!("shaders/dive.wgsl"))
}

pub(crate) struct DivePass {
    /// The mirror images in the surface (`dive_images`), then the water.
    slots: [Slots; 2],
    layouts: [wgpu::PipelineLayout; 2],
    pipelines: Later<[ScenePipelines; 2]>,
}

impl DivePass {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, fire: &wgpu::BindGroupLayout, cache: Option<&wgpu::PipelineCache>) -> Self {
        // (both: what lights the water, what ruffles its surface, and what is
        // drawn)
        const IMAGES: &[u32] = &[
            PARAMS,
            INDEX,
            POOL,
            RIPPLES,
            CURRENTS,
            LOOK_NOISE,
            LOOK_SAMPLER,
            SUN_MAP,
            SUN_MAPS,
            CLOTH_SHADE,
            LEVELS,
            NEAR_LAND,
            WINDS,
            HITS,
            EFFECTS_DEPTH,
            DAYLIGHT,
            PICTURE,
            PALETTE,
            LIGHTS,
            LIGHT_GRID,
            CLOUD_SHADE,
            BODIES,
            DEPTH,
            LOOK_PARAMS,
            LOOK_LUT,
            SUN_GLASS,
            HALF_OUT,
        ];
        const WATER: &[u32] = &[
            PARAMS,
            INDEX,
            POOL,
            RIPPLES,
            CURRENTS,
            LOOK_NOISE,
            LOOK_SAMPLER,
            SUN_MAP,
            SUN_MAPS,
            CLOTH_SHADE,
            LEVELS,
            NEAR_LAND,
            WINDS,
            HITS,
            EFFECTS_DEPTH,
            DAYLIGHT,
            PICTURE,
            PALETTE,
            LIGHTS,
            LIGHT_GRID,
            CLOUD_SHADE,
            HALF,
            HDR_OUT,
            Z_OUT,
        ];
        let slots = [("images in the water's surface", IMAGES), ("under water", WATER)]
            .map(|(label, bound)| Slots::new(device, label, wgpu::ShaderStages::COMPUTE, bound));
        let layouts = slots.each_ref().map(|s| s.pipeline_layout(device, &[fire]));
        let pipelines = Self::compile(device, &layouts, module, cache);
        Self { slots, layouts, pipelines }
    }

    /// In the background: seldom does a game start under water.
    fn compile(
        device: &wgpu::Device,
        layouts: &[wgpu::PipelineLayout; 2],
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Later<[ScenePipelines; 2]> {
        let (device, [images, water], module, cache) = (device.clone(), layouts.clone(), module.clone(), cache.cloned());
        Later::new(move || {
            [(&images, "dive_images"), (&water, "dive")].map(|(layout, entry)| ScenePipelines::new(&device, layout, &module, entry, true, cache.as_ref()))
        })
    }

    /// Wait for the pipelines.
    pub(crate) fn wait(&mut self) {
        self.pipelines.get();
    }

    /// The pipelines again from changed recipes.
    pub(crate) fn recompile(&mut self, device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) {
        self.pipelines = Self::compile(device, &self.layouts, module, cache);
    }

    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> [wgpu::BindGroup; 2] {
        self.slots.each_ref().map(|s| s.group(device, bound))
    }

    /// Work on the finished picture, through the `copy` the water
    /// reflections use too.
    pub(crate) fn run(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        (screen, copy): (&Screen, &wgpu::Texture),
        (groups, fire): (&[wgpu::BindGroup; 2], &wgpu::BindGroup),
        bodies: u32,
        timer: Option<&GpuTimer>,
    ) {
        enc.copy_texture_to_texture(screen.hdr.as_image_copy(), copy.as_image_copy(), copy.size());
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("under water"),
            timestamp_writes: timer.map(|t| t.compute(Timed::Water, true, true)),
        });
        cp.set_bind_group(1, fire, &[]);
        for ((pipeline, group), size) in self.pipelines.get().iter().zip(groups).zip([16, 8]) {
            let (x, y) = screen.groups(size);
            cp.set_pipeline(pipeline.for_scene(bodies));
            cp.set_bind_group(0, group, &[]);
            cp.dispatch_workgroups(x, y, 1);
        }
    }
}
