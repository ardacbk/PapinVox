//! Glass and polished surfaces (finish.wgsl): a pass after the particles
//! that mirrors, tints and blurs the pixels the trace marked. It exists only
//! when some registered material needs it, and runs only while one is about.
//! Mirror rays cost most of it, so none is followed before all that are
//! wanted are in a list: first those for the faint images one pixel of a
//! few lends to the others (`lend_ask`, `lend_make`), then those of the
//! pixels (`finish`) that need rays of their own (`finish_own`).

use super::*;

pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/finish.wgsl"))
}

pub(crate) struct FinishPass {
    slots: Slots,
    layout: wgpu::PipelineLayout,
    /// `lend_ask`, `lend_make`, `finish` and `finish_own`.
    pipelines: Later<[ScenePipelines; 4]>,
    /// What each square of pixels is lent.
    lent: wgpu::Buffer,
    /// How many groups of rays are wanted, how many rays, and which.
    wanted: wgpu::Buffer,
    /// The dispatch over those groups.
    args: wgpu::Buffer,
}

fn lent(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    storage_buffer(device, "lent mirror images", size.0.div_ceil(2) as usize * size.1.div_ceil(2) as usize * 3 * 16)
}

fn wanted(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    let (pixels, squares) = (size.0 * size.1, size.0.div_ceil(2) * size.1.div_ceil(2));
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mirror rays wanted"),
        size: 8 + 4 * u64::from(pixels.max(3 * squares)),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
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
                SUN_MAPS,
                CLOTH_SHADE,
                LIGHTS,
                LIGHT_GRID,
                HIGHLIGHT,
                LEVELS,
                NEAR_LAND,
                WINDS,
                HITS,
                PANES,
                SUN_GLASS,
                EFFECTS_DEPTH,
                LENT,
                WANTED,
                CLOUD_SHADE,
            ],
        );
        let layout = slots.pipeline_layout(device, &[fire]);
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("groups of mirror rays"),
            size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        args.slice(..).get_mapped_range_mut().copy_from_slice(bytemuck::cast_slice(&[0u32, 1, 1]));
        args.unmap();
        let pipelines = Self::compile(device, &layout, module, cache);
        Self { slots, pipelines, layout, lent: lent(device, size), wanted: wanted(device, size), args }
    }

    /// In the background: seldom does a game start in front of glass.
    fn compile(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Later<[ScenePipelines; 4]> {
        let (device, layout, module, cache) = (device.clone(), layout.clone(), module.clone(), cache.cloned());
        Later::new(move || {
            ["lend_ask", "lend_make", "finish", "finish_own"].map(|entry| ScenePipelines::new(&device, &layout, &module, entry, true, cache.as_ref()))
        })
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
        self.lent = lent(device, size);
        self.wanted = wanted(device, size);
    }

    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, &bound.clone().buffers([(LENT, &self.lent), (WANTED, &self.wanted)]))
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
        let pass = |enc: &mut wgpu::CommandEncoder, begins, ends| {
            let mut cp = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glass and polish"),
                    timestamp_writes: timer.filter(|_| begins || ends).map(|t| t.compute(Timed::Glass, begins, ends)),
                })
                .forget_lifetime();
            for (i, group) in groups.into_iter().enumerate() {
                cp.set_bind_group(i as u32, group, &[]);
            }
            cp
        };
        let [ask, make, finish, own] = self.pipelines.get();
        let halves = [(ask, 16, make), (finish, 8, own)];
        for (i, (all, side, listed)) in halves.into_iter().enumerate() {
            enc.clear_buffer(&self.wanted, 0, Some(8));
            {
                let mut cp = pass(enc, i == 0, false);
                let (x, y) = screen.groups(side);
                cp.set_pipeline(all.for_scene(bodies));
                cp.dispatch_workgroups(x, y, 1);
            }
            enc.copy_buffer_to_buffer(&self.wanted, 0, &self.args, 0, 4);
            let mut cp = pass(enc, false, i == 1);
            cp.set_pipeline(listed.for_scene(bodies));
            cp.dispatch_workgroups_indirect(&self.args, 0);
        }
    }
}
