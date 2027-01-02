//! The compiled passes of the trace module.

use super::*;

/// One entry point compiled twice: a scene without loose bodies needs no
/// transformed body grids or BVH traversal, and knowing that frees registers
/// in the terrain trace.
pub(crate) struct ScenePipelines {
    terrain: wgpu::ComputePipeline,
    with_bodies: wgpu::ComputePipeline,
}

impl ScenePipelines {
    /// Entry point `entry`, with rays that go through
    /// glass (`glass`) or not; from and into `cache`, if given.
    pub(crate) fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
        glass: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let compile = |bodies| {
            let constants = std::collections::HashMap::from([("TRACE_BODIES".to_owned(), bodies), ("GLASS_NEAR".to_owned(), f64::from(glass))]);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                cache,
            })
        };
        Self { terrain: compile(0.0), with_bodies: compile(1.0) }
    }

    pub(crate) fn for_scene(&self, bodies: u32) -> &wgpu::ComputePipeline {
        if bodies == 0 {
            &self.terrain
        } else {
            &self.with_bodies
        }
    }
}

/// The passes that trace the picture.
pub(crate) struct TraceSet {
    pub(crate) shade: ScenePipelines,
    /// The camera rays' first pass (`main_hit`): what each pixel sees,
    /// shaded after by `shade`.
    pub(crate) hit: ScenePipelines,
    /// The pixels `hit` left at a swaying leaf or falling water (trace.wgsl
    /// `main_moving`).
    pub(crate) moving: ScenePipelines,
    /// The tiles' beams before `main_hit` (trace.wgsl `main_beam`).
    pub(crate) beam: ScenePipelines,
    pub(crate) sky: ScenePipelines,
    /// The daylight on the sky probes under cover (trace.wgsl `cover_skylight`).
    pub(crate) cover: ScenePipelines,
    /// The daylight under cover (trace.wgsl `spread_daylight`).
    pub(crate) day: ScenePipelines,
}

impl TraceSet {
    fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, glass: bool, cache: Option<&wgpu::PipelineCache>) -> Self {
        let of = |entry| ScenePipelines::new(device, layout, module, entry, glass, cache);
        // side by side: the driver takes a second or so for each
        std::thread::scope(|s| {
            let others =
                ["main_hit", "main_moving", "main_beam", "sample_skylight", "cover_skylight", "spread_daylight"].map(|entry| s.spawn(move || of(entry)));
            let shade = of("main");
            let [hit, moving, beam, sky, cover, day] = others.map(|t| t.join().expect("pipelines"));
            Self { shade, hit, moving, beam, sky, cover, day }
        })
    }
}

/// The trace where no glass is near, and where some is.
pub(crate) struct Trace {
    pub(crate) slots: Slots,
    layout: wgpu::PipelineLayout,
    clear: TraceSet,
    /// Made while the game goes on; None when no material is glass.
    glazed: Option<Later<TraceSet>>,
}

impl Trace {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(
            device,
            "trace",
            wgpu::ShaderStages::COMPUTE,
            &[
                PARAMS,
                INDEX,
                POOL,
                PALETTE,
                HDR_OUT,
                BODIES,
                DEPTH_OUT,
                RIPPLES,
                CURRENTS,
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
                SKY_SAMPLES,
                LEVELS,
                NEAR_LAND,
                WINDS,
                RELIEF_CACHE,
                Z_OUT,
                HITS,
                PANES,
                SUN_GLASS,
                DAYLIGHT,
                SURFACES,
                CLOUD_SHADE,
            ],
        );
        let layout = slots.pipeline_layout(device, &[]);
        let clear = TraceSet::new(device, &layout, module, false, cache);
        Self { slots, layout, clear, glazed: None }
    }

    /// Begin to compile the passes for where glass is near (once `module`
    /// is known to be good: another thread's errors reach nobody).
    pub(crate) fn start_glazed(&mut self, device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) {
        let (device, layout, module, cache) = (device.clone(), self.layout.clone(), module.clone(), cache.cloned());
        self.glazed = has_glass().then(|| Later::new(move || TraceSet::new(&device, &layout, &module, true, cache.as_ref())));
    }

    /// Wait for the passes [`Trace::start_glazed`] began.
    pub(crate) fn wait(&mut self) {
        if let Some(set) = &mut self.glazed {
            set.get();
        }
    }

    pub(crate) fn near_glass(&mut self, glass: bool) -> &TraceSet {
        match &mut self.glazed {
            Some(set) if glass => set.get(),
            _ => &self.clear,
        }
    }
}

/// Something another thread is making.
pub(crate) struct Later<T> {
    making: Option<std::thread::JoinHandle<T>>,
    made: Option<T>,
}

impl<T: Send + 'static> Later<T> {
    pub(crate) fn new(make: impl FnOnce() -> T + Send + 'static) -> Self {
        Self { making: Some(std::thread::spawn(make)), made: None }
    }

    /// It, when it is done: waits if it must.
    pub(crate) fn get(&mut self) -> &T {
        if let Some(t) = self.making.take() {
            self.made = Some(t.join().expect("made in another thread"));
        }
        self.made.as_ref().expect("made above")
    }
}

impl<T> Drop for Later<T> {
    fn drop(&mut self) {
        // the driver must not be left at work while the device goes
        if let Some(t) = self.making.take() {
            let _ = t.join();
        }
    }
}
