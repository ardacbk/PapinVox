//! What lies over the traced picture: the reflections in the water, the haze
//! and the light shafts (trace.wgsl `reflect_ssr`).

use super::*;

/// Screen-space water reflections: the trace leaves each grazing water
/// pixel's reflection ray in the depth texture, this pass walks it over a
/// copy of the traced image and adds the colour. The same pass lays the haze
/// and light shafts over every pixel.
pub(crate) struct Reflect {
    slots: Slots,
    pipeline: wgpu::ComputePipeline,
    /// The light shafts, worked out before it at half the picture's size.
    shaft_slots: Slots,
    shaft_pipeline: wgpu::ComputePipeline,
    /// What a pass works out for one pixel in four and the next takes up:
    /// the light shafts, or the images in the surface over the eye (dive.rs).
    half: wgpu::TextureView,
    /// The traced picture, read while the pass writes it.
    pub(crate) copy: wgpu::Texture,
    pub(crate) copy_view: wgpu::TextureView,
}

/// What the two passes are bound to.
pub(crate) struct ReflectGroups {
    shafts: wgpu::BindGroup,
    over: wgpu::BindGroup,
}

impl Reflect {
    pub(crate) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        fire: &wgpu::BindGroupLayout,
        size: (u32, u32),
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let slots = Slots::new(
            device,
            "water reflections",
            wgpu::ShaderStages::COMPUTE,
            &[
                PARAMS,
                INDEX,
                POOL,
                HDR_OUT,
                DEPTH,
                PICTURE,
                LOOK_NOISE,
                LOOK_SAMPLER,
                SUN_MAP,
                SUN_MAPS,
                CLOTH_SHADE,
                LIGHTS,
                LIGHT_GRID,
                LEVELS,
                NEAR_LAND,
                WINDS,
                Z,
                SUN_GLASS,
                HALF,
                CLOUD_SHADE,
            ],
        );
        let shaft_slots = Slots::new(
            device,
            "light shafts",
            wgpu::ShaderStages::COMPUTE,
            &[PARAMS, INDEX, POOL, DEPTH, LOOK_NOISE, LOOK_SAMPLER, SUN_MAP, SUN_MAPS, LEVELS, NEAR_LAND, WINDS, SUN_GLASS, HALF_OUT, CLOUD_SHADE],
        );
        let (copy, copy_view, half) = Self::source(device, size);
        Self {
            pipeline: compute_pipeline(device, &slots.pipeline_layout(device, &[fire]), module, "reflect_ssr", cache),
            slots,
            shaft_pipeline: compute_pipeline(device, &shaft_slots.pipeline_layout(device, &[]), module, "shafts", cache),
            shaft_slots,
            half,
            copy,
            copy_view,
        }
    }

    fn source(device: &wgpu::Device, size: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let copy = texture(device, "reflect source", size, HDR_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let view = copy.create_view(&Default::default());
        let half = (size.0.div_ceil(2), size.1.div_ceil(2));
        let half = texture(device, "one pixel in four", half, HDR_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING);
        (copy, view, half.create_view(&Default::default()))
    }

    /// The traced picture has another size.
    pub(crate) fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        (self.copy, self.copy_view, self.half) = Self::source(device, size);
    }

    /// What the other passes read of it.
    pub(crate) fn bind<'a>(&'a self, bound: Bound<'a>) -> Bound<'a> {
        bound.views([(PICTURE, &self.copy_view), (HALF, &self.half), (HALF_OUT, &self.half)])
    }

    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> ReflectGroups {
        ReflectGroups { shafts: self.shaft_slots.group(device, bound), over: self.slots.group(device, bound) }
    }

    /// Lay the reflections, the haze and (`shafts`) the light shafts over the
    /// picture.
    pub(crate) fn run(
        &self,
        enc: &mut wgpu::CommandEncoder,
        screen: &Screen,
        groups: &ReflectGroups,
        fire: &wgpu::BindGroup,
        shafts: bool,
        timer: Option<&GpuTimer>,
    ) {
        enc.copy_texture_to_texture(screen.hdr.as_image_copy(), self.copy.as_image_copy(), self.copy.size());
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water reflections"),
            timestamp_writes: timer.map(|t| t.compute(Timed::Trace, false, true)),
        });
        if shafts {
            cp.set_pipeline(&self.shaft_pipeline);
            cp.set_bind_group(0, &groups.shafts, &[]);
            let (x, y) = screen.groups(16);
            cp.dispatch_workgroups(x, y, 1);
        }
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, &groups.over, &[]);
        cp.set_bind_group(1, fire, &[]);
        let (x, y) = screen.groups(8);
        cp.dispatch_workgroups(x, y, 1);
    }
}
