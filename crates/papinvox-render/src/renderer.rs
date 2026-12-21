//! The renderer: owns the GPU copy of the world and runs the passes of a frame.

use super::*;
use papinvox_core::lights::join_flames;

#[derive(Default, Clone, Debug)]
pub struct UploadStats {
    pub total_bytes: u64,
    pub last_bytes: u64,
    pub pool_reallocs: u32,
    pub writes: u64,
}

pub struct Renderer {
    timer: Option<GpuTimer>,
    ui_pass: ui::UiPass,
    blueprint: blueprint::BlueprintPass,
    /// The trace where no glass is near, and where some is.
    trace: TraceSet,
    trace_glass: Option<Later<TraceSet>>,
    /// Per pixel, what `main_hit` found (two `vec4<u32>`, trace.wgsl `hits`),
    /// then distances per 8 x 8 tile from `main_beam`.
    hits: wgpu::Buffer,
    sky_samples: wgpu::Buffer,
    /// Daylight under cover round the eye (trace.wgsl `daylight`) and where
    /// the eye was when it was last spread.
    daylight: wgpu::Buffer,
    daylight_at: Option<Vec3>,
    /// Frames left in which points of the daylight look again for walls
    /// built or dug (only the land changing moves them).
    daylight_recheck: u32,
    /// The densities around the bricks in view.
    surfaces: surfaces::Surfaces,
    /// What rays from cells of the land found.
    places: surfaces::Places,
    frames: u32,
    trace_bgl: wgpu::BindGroupLayout,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    /// Index buffer capacity in entries ([world | bodies]).
    index_capacity: usize,
    body_buf: wgpu::Buffer,
    body_capacity: usize,
    body_count: u32,
    body_poses: Vec<(papinvox_core::raycast::BodySlot, (Vec3, glam::Quat))>,
    pool_buf: wgpu::Buffer,
    /// Pool buffer capacity in u32 words.
    pool_capacity_words: usize,
    palette_buf: wgpu::Buffer,
    /// Catalog colours and material flags (rewritten when the recipes change).
    palette: Vec<[f32; 4]>,
    look: LookRes,
    hdr_view: wgpu::TextureView,
    /// Traced distances and ground sunlight per pixel, read by the effects.
    scene_depth_view: wgpu::TextureView,
    scene_z_view: wgpu::TextureView,
    hdr_tex: wgpu::Texture,
    pub(crate) reflect: Reflect,
    /// Glass and polished surfaces, when any material has such a finish.
    finish: Option<finish::FinishPass>,
    /// Where the trace's compiled pipelines are kept between starts, if the
    /// device can (see [`Renderer::with_looks`]).
    pipeline_cache: Option<wgpu::PipelineCache>,
    flames: flames::Flames,
    /// Depth buffer for the effects among themselves.
    zbuf_view: wgpu::TextureView,
    /// Particles and grass (GPU-simulated).
    pub effects: effects::Effects,
    /// Effects time for [`Renderer::simulate_effects`].
    fx_clock: f32,
    ripples: Ripples,
    taa: Taa,
    bloom: bloom::Bloom,
    trace_bg: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    pub internal_size: (u32, u32),
    /// The window's size; TAA resolves to it when the trace runs smaller.
    output_size: (u32, u32),
    pub render_scale: f32,
    grid_origin_cells: IVec3,
    grid_dims: IVec3,
    pub uploads: UploadStats,
    lights: LightRes,
    /// The highlighted object's cell mask (trace.wgsl `highlight`), its
    /// capacity in words and the id of the mask in it.
    highlight_buf: wgpu::Buffer,
    highlight_cap: usize,
    highlight_id: Option<u64>,
    /// The coarse levels, if any (see [`Renderer::set_lod`]).
    lod: lod::LodRes,
    /// Levels being sent over several frames, and how far it has got.
    lod_pending: Option<(lod::LodRes, lod::Cursor)>,
    /// The buffer of the levels last replaced, for the next ones.
    lod_spare: Option<wgpu::Buffer>,
    /// The far land in fine cells around the eye, drawn as level 0; the
    /// next one being sent (and the words sent), and the buffer last
    /// replaced (see [`Renderer::stage_near`]).
    near: lod::NearRes,
    near_pending: Option<(lod::NearRes, usize)>,
    near_spare: Option<wgpu::Buffer>,
    /// A pixel's size in fine cells where the coarse levels take over
    /// (1: a cell is a pixel there; less hands over nearer, faster and
    /// blockier: 0.8 measured 2 ms quicker than 1 in the bench's view).
    pub lod_px: f32,
}

/// Pool records at most this many words apart are uploaded in one write.
const POOL_WRITE_GAP_WORDS: usize = 4096;

// The static path needs no transformed body grids or BVH traversal. Giving
// the compiler this information also frees registers in the terrain trace.
pub(crate) struct ScenePipelines {
    terrain: wgpu::ComputePipeline,
    with_bodies: wgpu::ComputePipeline,
}

impl ScenePipelines {
    /// Entry point `entry`, with the cheaper lighting (`fast`) and rays that
    /// go through glass (`glass`) or not; from and into `cache`, if given.
    pub(crate) fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
        fast: bool,
        glass: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let compile = |bodies| {
            let constants = std::collections::HashMap::from([
                ("TRACE_BODIES".to_owned(), bodies),
                ("MAP_LIGHTING".to_owned(), f64::from(fast)),
                ("GLASS_NEAR".to_owned(), f64::from(glass)),
            ]);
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
struct TraceSet {
    full: ScenePipelines,
    fast: ScenePipelines,
    /// The camera rays' first pass (`main_hit`): what each pixel sees,
    /// shaded after by `full` or `fast`.
    hit: ScenePipelines,
    /// The pixels `hit` left at a swaying leaf (trace.wgsl `main_leaf`).
    leaf: ScenePipelines,
    /// The tiles' beams before `main_hit` (trace.wgsl `main_beam`).
    beam: ScenePipelines,
    sky: ScenePipelines,
    /// The daylight on the sky probes under cover (trace.wgsl `cover_skylight`).
    cover: ScenePipelines,
    /// The daylight under cover (trace.wgsl `spread_daylight`).
    day: ScenePipelines,
}

impl TraceSet {
    fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, glass: bool, cache: Option<&wgpu::PipelineCache>) -> Self {
        let of = |entry, fast| ScenePipelines::new(device, layout, module, entry, fast, glass, cache);
        // side by side: the driver takes a second or so for each
        std::thread::scope(|s| {
            let [full, fast, hit, leaf, beam] = [("main", false), ("main", true), ("main_hit", false), ("main_leaf", false), ("main_beam", false)]
                .map(|(entry, fast)| s.spawn(move || of(entry, fast)));
            let day = s.spawn(move || of("spread_daylight", false));
            let cover = s.spawn(move || of("cover_skylight", false));
            let sky = of("sample_skylight", false);
            let [full, fast, hit, leaf, beam] = [full, fast, hit, leaf, beam].map(|t| t.join().expect("pipelines"));
            Self { full, fast, hit, leaf, beam, sky, cover: cover.join().expect("pipelines"), day: day.join().expect("pipelines") }
        })
    }

    /// The same for rays through glass, made while the game goes on; None
    /// when no material is glass.
    fn later(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Option<Later<Self>> {
        let (device, layout, module, cache) = (device.clone(), layout.clone(), module.clone(), cache.cloned());
        has_glass().then(|| Later::new(move || Self::new(&device, &layout, &module, true, cache.as_ref())))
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

// Keep the angular spacing similar when the trace runs at full or reduced resolution.
/// Pixels between sky probes: from 720 lines up, the same 90 rows of
/// probes over the view whatever the display height.
fn sky_stride(height: u32) -> u32 {
    if height >= 720 {
        (height / 90).max(8)
    } else {
        4
    }
}

fn hit_buffer(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    let tile = beam_tile(size.1).max(1);
    let tiles = if beam_tile(size.1) == 0 { 0 } else { size.0.div_ceil(tile) as usize * size.1.div_ceil(tile) as usize };
    let bytes = size.0 as usize * size.1 as usize * 32 + tiles * BEAM_SLOTS * 4;
    lights::light_buffer(device, "camera hits", bytes)
}

/// Pixels a side of the tiles `main_beam` traces one ray for (trace.wgsl
/// `beam_tile`): about the same angle at any trace resolution, no beams
/// below 600 lines.
fn beam_tile(height: u32) -> u32 {
    match height {
        1400.. => 16,
        600.. => 8,
        _ => 0,
    }
}
/// Distances a tile (trace.wgsl `BEAM_SLOTS`).
const BEAM_SLOTS: usize = 20;

/// Points of the daylight kept round the eye, 40 cm apart (trace.wgsl
/// `DAY_N`).
const DAYLIGHT_N: [u32; 3] = [96, 48, 96];
/// How many points on it gets when it starts anew.
const DAYLIGHT_REACH: u32 = 40;
/// Frames the daylight looks again for walls after the land changed: any
/// 16 frames in a row look at every point once (trace.wgsl
/// `spread_daylight`), two such spans to be sure.
const DAYLIGHT_RECHECK_FRAMES: u32 = 32;

fn probe_count(size: (u32, u32)) -> usize {
    let stride = sky_stride(size.1);
    size.0.div_ceil(stride) as usize * size.1.div_ceil(stride) as usize
}

fn sky_buffer(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    lights::light_buffer(device, "sky visibility", probe_count(size) * 8)
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat, grid: &GpuGrid, size: (u32, u32)) -> Self {
        Self::with_looks(device, queue, surface_format, grid, size, looks::DEFAULT_LOOKS, None).expect("the shipped appearance recipes compile").0
    }

    /// [`Renderer::new`] drawing with the appearance recipes `src` (see
    /// [`Renderer::set_looks`]), with how many recipes and gradients they
    /// hold. The trace is compiled once, for these recipes: making the
    /// renderer and then setting its recipes compiles it twice, the first
    /// time for nothing (tens of seconds on a laptop). Its pipelines come
    /// from and go into `cache` when given (a device with
    /// [`wgpu::Features::PIPELINE_CACHE`]): kept on disk with
    /// [`Renderer::pipeline_cache_data`], the next start takes a fraction of
    /// the time.
    pub fn with_looks(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        grid: &GpuGrid,
        size: (u32, u32),
        src: &str,
        cache: Option<wgpu::PipelineCache>,
    ) -> Result<(Self, (usize, usize)), String> {
        let chosen_looks = looks::compile(src, &material_keys(), papinvox_core::res()).map_err(|e| e.to_string())?;
        let count = chosen_looks.count;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let trace_src = trace_source(&chosen_looks);
        let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trace"),
            source: wgpu::ShaderSource::Wgsl(finish::source(&blueprint::source(&trace_src)).into()),
        });
        let blit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("blit"), source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()) });

        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: SCENE_DEPTH_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: SCENE_Z_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 20,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_entry(25),
                wgpu::BindGroupLayoutEntry {
                    binding: 23,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 35,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                storage_entry(26),
                storage_entry(27),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(28)
                },
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(31)
                },
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(34)
                },
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(38)
                },
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(40)
                },
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    ..storage_entry(41)
                },
                storage_entry(29),
                storage_entry(30),
            ],
        });
        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace pl"),
            bind_group_layouts: &[&trace_bgl],
            push_constant_ranges: &[],
        });
        let trace = TraceSet::new(device, &trace_pl, &trace_mod, false, cache.as_ref());
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mut bloom = bloom::Bloom::new(device);
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit pl"),
            bind_group_layouts: &[&blit_bgl, &bloom.out_bgl],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState { module: &blit_mod, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &blit_mod,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: surface_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mut effects = effects::Effects::new(device, &trace_src, PARTICLES_WGSL, HDR_FORMAT, ZBUF_FORMAT);

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_capacity = grid.groups.len() + grid.body_index.len().max(4096);
        let index_buf = index_buffer(device, index_capacity);
        queue.write_buffer(&index_buf, 0, bytemuck::cast_slice(&grid.groups));
        if !grid.body_index.is_empty() {
            queue.write_buffer(&index_buf, grid.groups.len() as u64 * 4, bytemuck::cast_slice(&grid.body_index));
        }
        let body_capacity = 16;
        let body_buf = body_buffer(device, body_capacity);
        let pool_capacity_words = (grid.pool_words() * 3 / 2).max(1 << 18);
        let pool_buf = pool_buffer(device, pool_capacity_words);
        if !grid.pool.is_empty() {
            queue.write_buffer(&pool_buf, 0, bytemuck::cast_slice(&grid.pool));
        }
        let light_res = LightRes::new(device);
        let look = LookRes::new(device, queue, chosen_looks);
        look.write_params(queue, grid.origin_brick * 8);
        let palette = base_palette();
        let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: bytemuck::cast_slice(&look.palette(&palette)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let render_scale = 1.0;
        let internal_size = ((size.0 as f32 * render_scale) as u32, (size.1 as f32 * render_scale) as u32);
        let (hdr_tex, hdr_view) = make_hdr(device, internal_size.0, internal_size.1);
        let scene_depth_view = make_scene_depth(device, internal_size);
        let scene_z_view = make_scene_z(device, internal_size);
        let zbuf_view = make_zbuf(device, internal_size);
        let ripples = Ripples::new(device);
        let taa = Taa::new(device, size, &hdr_view, &scene_depth_view, &sampler, &blit_bgl);
        bloom.bind(device, size, &hdr_view, &taa.views, &sampler);
        let highlight_buf = lights::light_buffer(device, "highlight", 16 * 4);
        let sky_samples = sky_buffer(device, internal_size);
        let hits = hit_buffer(device, internal_size);
        let daylight = lights::light_buffer(device, "daylight", DAYLIGHT_N.iter().product::<u32>() as usize * 4);
        let surfaces = surfaces::Surfaces::new(device);
        let places = surfaces::Places::new(device);
        let flames = flames::Flames::new(device, &effects.rbgl, &look);
        let mut reflect = Reflect::new(device, &trace_mod, &flames.layout);
        let lod = lod::LodRes::empty(device);
        let near = lod::NearRes::empty(device);
        let (trace_bg, blit_bg) = Self::bind_groups(
            device,
            &trace_bgl,
            &blit_bgl,
            &params_buf,
            &index_buf,
            &pool_buf,
            &palette_buf,
            &body_buf,
            &hdr_view,
            (&scene_depth_view, &scene_z_view),
            &ripples.a_view,
            &sampler,
            &look,
            &light_res,
            &highlight_buf,
            [&sky_samples, &hits, &daylight, &surfaces.buf, &places.buf],
            &reflect,
            &lod.buf,
            &near.buf,
        );
        effects.rebind(
            device,
            &params_buf,
            &index_buf,
            &pool_buf,
            &palette_buf,
            &scene_depth_view,
            (&light_res.list, &light_res.grid),
            (&lod.buf, &near.buf),
            &body_buf,
        );
        reflect.bind(
            device,
            &params_buf,
            &index_buf,
            &pool_buf,
            &palette_buf,
            &hdr_view,
            (&scene_depth_view, &scene_z_view),
            internal_size,
            &look,
            (&lod.buf, &near.buf),
            &light_res,
        );
        let initial = (grid.groups.len() * 4 + grid.pool.len() * 4) as u64;

        let mut renderer = Self {
            timer: GpuTimer::new(device, queue),
            ui_pass: ui::UiPass::new(device, queue, surface_format),
            blueprint: blueprint::BlueprintPass::new(device, surface_format, &trace_mod, &scene_depth_view, &params_buf, &palette_buf, &look),
            trace,
            trace_glass: TraceSet::later(device, &trace_pl, &trace_mod, cache.as_ref()),
            hits,
            sky_samples,
            daylight,
            daylight_at: None,
            daylight_recheck: DAYLIGHT_RECHECK_FRAMES,
            surfaces,
            places,
            frames: 0,
            trace_bgl,
            blit_pipeline,
            blit_bgl,
            sampler,
            params_buf,
            index_buf,
            index_capacity,
            body_buf,
            body_capacity,
            body_count: 0,
            body_poses: Vec::new(),
            pool_buf,
            pool_capacity_words,
            palette_buf,
            palette,
            look,
            hdr_tex,
            hdr_view,
            reflect,
            finish: None,
            pipeline_cache: cache,
            flames,
            scene_depth_view,
            scene_z_view,
            zbuf_view,
            effects,
            fx_clock: 0.0,
            ripples,
            taa,
            bloom,
            trace_bg,
            blit_bg,
            internal_size,
            output_size: size,
            render_scale,
            grid_origin_cells: grid.origin_brick * 8,
            grid_dims: grid.dims,
            uploads: UploadStats { total_bytes: initial, last_bytes: initial, pool_reallocs: 0, writes: 0 },
            lights: light_res,
            highlight_buf,
            highlight_cap: 16,
            highlight_id: None,
            lod,
            lod_px: 0.8,
            lod_pending: None,
            lod_spare: None,
            near,
            near_pending: None,
            near_spare: None,
        };
        if any_finish() {
            renderer.finish =
                Some(finish::FinishPass::new(device, &trace_mod, &renderer.finish_inputs(), &renderer.flames.layout, renderer.pipeline_cache.as_ref()));
        }
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("shader: {e}"));
        }
        Ok((renderer, count))
    }

    /// What the pipeline cache holds now, to be given back to
    /// [`Renderer::with_looks`] on the next start; None without a cache.
    /// Pipelines compiled in the background (glass) are in it once made.
    pub fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.pipeline_cache.as_ref().and_then(wgpu::PipelineCache::get_data)
    }

    fn finish_inputs(&self) -> finish::FinishInputs<'_> {
        finish::FinishInputs {
            buffers: [
                (0, &self.params_buf),
                (1, &self.index_buf),
                (2, &self.pool_buf),
                (3, &self.palette_buf),
                (7, &self.body_buf),
                (18, &self.look.params),
                (24, &self.reflect.jobs_buf),
                (25, &self.lights.list),
                (26, &self.lights.grid),
                (27, &self.highlight_buf),
                (29, &self.lod.buf),
                (30, &self.near.buf),
                (34, &self.hits),
            ],
            textures: [
                (4, &self.hdr_view),
                (16, &self.scene_depth_view),
                (17, &self.reflect.copy.as_ref().expect("bound before").1),
                (19, &self.look.noise_view),
                (20, &self.look.lut_view),
                (23, &self.reflect.map_view),
                (35, &self.reflect.glass_view),
                (36, &self.zbuf_view),
            ],
            sampler: &self.look.sampler,
            size: self.internal_size,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_groups(
        device: &wgpu::Device,
        trace_bgl: &wgpu::BindGroupLayout,
        blit_bgl: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        index: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        bodies: &wgpu::Buffer,
        hdr: &wgpu::TextureView,
        (scene_depth, scene_z): (&wgpu::TextureView, &wgpu::TextureView),
        ripples: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        look: &LookRes,
        lights: &LightRes,
        highlight: &wgpu::Buffer,
        [sky_samples, hits, daylight, surfaces, places]: [&wgpu::Buffer; 5],
        reflect: &Reflect,
        lod: &wgpu::Buffer,
        near: &wgpu::Buffer,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trace bg"),
            layout: trace_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: index.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 7, resource: bodies.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(scene_depth) },
                wgpu::BindGroupEntry { binding: 32, resource: wgpu::BindingResource::TextureView(scene_z) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(ripples) },
                wgpu::BindGroupEntry { binding: 18, resource: look.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&look.lut_view) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(&look.sampler) },
                wgpu::BindGroupEntry { binding: 25, resource: lights.list.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: lights.grid.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 27, resource: highlight.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 28, resource: sky_samples.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 34, resource: hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 38, resource: daylight.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 40, resource: surfaces.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 41, resource: places.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&reflect.map_view) },
                wgpu::BindGroupEntry { binding: 35, resource: wgpu::BindingResource::TextureView(&reflect.glass_view) },
                wgpu::BindGroupEntry { binding: 24, resource: reflect.jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: lod.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 30, resource: near.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 31, resource: look.relief_cache.as_entire_binding() },
            ],
        });
        let blit = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bg"),
            layout: blit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        (trace, blit)
    }

    /// Compile recipe text and, if it is correct, draw with it from the next
    /// frame. On a mistake nothing changes and the error (line:col: what) is
    /// returned. Returns (recipes, gradients) on success.
    pub fn set_looks(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, src: &str) -> Result<(usize, usize), String> {
        let l = looks::compile(src, &material_keys(), papinvox_core::res()).map_err(|e| e.to_string())?;
        let src = finish::source(&blueprint::source(&trace_source(&l)));
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("trace"), source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace pl"),
            bind_group_layouts: &[&self.trace_bgl],
            push_constant_ranges: &[],
        });
        let trace = TraceSet::new(device, &pl, &module, false, self.pipeline_cache.as_ref());
        let guide = self.blueprint.recompile(device, &module);
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("shader: {e}"));
        }
        self.trace = trace;
        self.trace_glass = TraceSet::later(device, &pl, &module, self.pipeline_cache.as_ref());
        self.blueprint.pipeline = guide;
        if let Some(pass) = &mut self.finish {
            pass.recompile(device, &module, self.pipeline_cache.as_ref());
        }
        let count = l.count;
        self.look.current = l;
        self.look.generation += 1;
        self.look.write_params(queue, self.grid_origin_cells);
        self.look.write_lut(queue);
        queue.write_buffer(&self.palette_buf, 0, bytemuck::cast_slice(&self.look.palette(&self.palette)));
        Ok(count)
    }

    /// Recipes on or off (off: the plain catalog colours).
    pub fn set_looks_enabled(&mut self, queue: &wgpu::Queue, on: bool) {
        self.look.enabled = on;
        self.look.write_params(queue, self.grid_origin_cells);
    }

    pub fn looks_enabled(&self) -> bool {
        self.look.enabled
    }

    /// Some recipe changes with time (the image moves while nothing else does).
    pub fn looks_animated(&self) -> bool {
        self.look.enabled && self.look.current.animated
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        let (t, b) = Self::bind_groups(
            device,
            &self.trace_bgl,
            &self.blit_bgl,
            &self.params_buf,
            &self.index_buf,
            &self.pool_buf,
            &self.palette_buf,
            &self.body_buf,
            &self.hdr_view,
            (&self.scene_depth_view, &self.scene_z_view),
            &self.ripples.a_view,
            &self.sampler,
            &self.look,
            &self.lights,
            &self.highlight_buf,
            [&self.sky_samples, &self.hits, &self.daylight, &self.surfaces.buf, &self.places.buf],
            &self.reflect,
            &self.lod.buf,
            &self.near.buf,
        );
        self.trace_bg = t;
        self.blit_bg = b;
        self.effects.rebind(
            device,
            &self.params_buf,
            &self.index_buf,
            &self.pool_buf,
            &self.palette_buf,
            &self.scene_depth_view,
            (&self.lights.list, &self.lights.grid),
            (&self.lod.buf, &self.near.buf),
            &self.body_buf,
        );
        self.reflect.bind(
            device,
            &self.params_buf,
            &self.index_buf,
            &self.pool_buf,
            &self.palette_buf,
            &self.hdr_view,
            (&self.scene_depth_view, &self.scene_z_view),
            self.internal_size,
            &self.look,
            (&self.lod.buf, &self.near.buf),
            &self.lights,
        );
        if let Some(mut pass) = self.finish.take() {
            pass.bind(device, &self.finish_inputs());
            self.finish = Some(pass);
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        let internal = (((size.0 as f32) * self.render_scale).max(1.0) as u32, ((size.1 as f32) * self.render_scale).max(1.0) as u32);
        let output_changed = size != self.output_size;
        if !output_changed && internal == self.internal_size {
            return;
        }
        self.output_size = size;
        self.internal_size = internal;
        (self.hdr_tex, self.hdr_view) = make_hdr(device, self.internal_size.0, self.internal_size.1);
        self.scene_depth_view = make_scene_depth(device, self.internal_size);
        self.scene_z_view = make_scene_z(device, self.internal_size);
        self.blueprint.resize(device, &self.scene_depth_view, &self.params_buf, &self.palette_buf, &self.look);
        self.sky_samples = sky_buffer(device, self.internal_size);
        self.hits = hit_buffer(device, self.internal_size);
        self.zbuf_view = make_zbuf(device, self.internal_size);
        self.rebind(device);
        if output_changed {
            self.taa = Taa::new(device, self.output_size, &self.hdr_view, &self.scene_depth_view, &self.sampler, &self.blit_bgl);
        } else {
            self.taa.rebind_inputs(device, &self.hdr_view, &self.scene_depth_view, &self.sampler);
        }
        self.bloom.bind(device, self.output_size, &self.hdr_view, &self.taa.views, &self.sampler);
    }

    /// Upload only what changed. Grows the pool if needed.
    pub fn apply_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload) {
        self.apply_upload_as(device, queue, grid, up, TerrainChange::Unknown);
    }

    /// [`Self::apply_upload`] of terrain changed the way `change` says (the
    /// grass is found again sooner after digging than after flowing water).
    pub fn apply_upload_as(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload, change: TerrainChange) {
        let mut bytes = 0u64;
        if !up.index_entries.is_empty() || (!up.bodies_changed && !up.pool_ranges.is_empty()) {
            self.effects.terrain_patch(change, up.terrain_bounds);
            self.reflect.terrain_changed(up.terrain_bounds);
            self.surfaces.changed(queue, up);
        }
        if !up.index_entries.is_empty() || !up.pool_ranges.is_empty() {
            // (bodies too: they stand in the grid)
            self.look_again();
        }
        if grid.pool_words() > self.pool_capacity_words {
            self.pool_capacity_words = grid.pool_words() * 3 / 2;
            self.pool_buf = pool_buffer(device, self.pool_capacity_words);
            queue.write_buffer(&self.pool_buf, 0, bytemuck::cast_slice(&grid.pool));
            bytes += grid.pool.len() as u64 * 4;
            self.uploads.pool_reallocs += 1;
            self.rebind(device);
        } else {
            // records close together (a new body's bricks) go up in one write:
            // the pool here is an exact copy of the GPU's, so the words
            // between them can be written again as they are
            let mut ranges = up.pool_ranges.clone();
            ranges.sort_unstable();
            let mut i = 0;
            while i < ranges.len() {
                let (off, mut end) = (ranges[i].0 as usize, (ranges[i].0 + ranges[i].1) as usize);
                i += 1;
                while i < ranges.len() && (ranges[i].0 as usize) <= end + POOL_WRITE_GAP_WORDS {
                    end = end.max((ranges[i].0 + ranges[i].1) as usize);
                    i += 1;
                }
                queue.write_buffer(&self.pool_buf, (off * 4) as u64, bytemuck::cast_slice(&grid.pool[off..end]));
                bytes += ((end - off) * 4) as u64;
            }
        }
        // Body entries follow the terrain groups in the index buffer.
        if up.bodies_changed {
            let need = grid.groups.len() + grid.body_index.len();
            let grew = need > self.index_capacity;
            if grew {
                self.index_capacity = need * 3 / 2;
                self.index_buf = index_buffer(device, self.index_capacity);
                queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(&grid.groups));
                bytes += grid.groups.len() as u64 * 4;
                self.rebind(device);
            }
            let full = 0..grid.body_index.len();
            let range = up.body_index_range.as_ref().filter(|_| !grew).unwrap_or(&full);
            // Several simulation ticks can precede a draw. Use the latest
            // words and clip an earlier request if later bodies shrank.
            if let Some(data) = grid.body_index.get(range.start..range.end.min(full.end)).filter(|s| !s.is_empty()) {
                queue.write_buffer(&self.index_buf, (grid.groups.len() + range.start) as u64 * 4, bytemuck::cast_slice(data));
                bytes += data.len() as u64 * 4;
                self.uploads.writes += 1;
            }
        }
        // Index entries are written after the pool data they point at, in the
        // same queue, so the GPU never sees an entry pointing at stale content.
        // Coalesce contiguous index entries into single writes.
        let mut entries = up.index_entries.clone();
        entries.sort_unstable_by_key(|e| e.0);
        entries.dedup_by_key(|e| e.0);
        let mut i = 0;
        while i < entries.len() {
            let mut j = i + 1;
            while j < entries.len() && entries[j].0 == entries[j - 1].0 + 1 {
                j += 1;
            }
            let run: Vec<u32> = entries[i..j].iter().map(|e| e.1).collect();
            queue.write_buffer(&self.index_buf, entries[i].0 as u64 * 4, bytemuck::cast_slice(&run));
            bytes += run.len() as u64 * 4;
            self.uploads.writes += 1;
            i = j;
        }
        self.uploads.last_bytes = bytes;
        self.uploads.total_bytes += bytes;
    }

    /// Draw distant pixels from the coarse levels `lod` (None: none). Call
    /// again when the levels were built anew.
    pub fn set_lod(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lod: Option<&papinvox_core::lod::Lod>) {
        self.lod_pending = None;
        self.lod = match lod {
            Some(l) => lod::LodRes::build(device, queue, l),
            None => lod::LodRes::empty(device),
        };
        self.rebind(device);
        self.reset_history();
    }

    /// Replace the coarse levels with `lod` over the next frames: the ones
    /// on screen stay until [`Self::upload_lod`] has sent all of it. (Sending
    /// 200 MB at once held a frame up 87-148 ms.)
    pub fn stage_lod(&mut self, device: &wgpu::Device, lod: &papinvox_core::lod::Lod) {
        let spare = self.lod_pending.take().map(|(r, _)| r.buf).or_else(|| self.lod_spare.take());
        self.lod_pending = Some((lod::LodRes::layout(device, lod, spare), lod::Cursor::default()));
    }

    /// Send up to `budget` bytes of the staged levels (see
    /// [`Self::stage_lod`]); once all is sent they are drawn. True while
    /// some is left.
    pub fn upload_lod(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lod: &papinvox_core::lod::Lod, budget: usize) -> bool {
        let Some((res, cursor)) = &mut self.lod_pending else { return false };
        if !res.upload(queue, lod, cursor, budget) {
            return true;
        }
        let old = std::mem::replace(&mut self.lod, self.lod_pending.take().unwrap().0);
        self.lod_spare = Some(old.buf);
        self.rebind(device);
        self.land_changed();
        false
    }

    /// Whether staged coarse levels or near land are still being sent (see
    /// [`Self::upload_lod`], [`Self::upload_near`]).
    pub fn uploads_pending(&self) -> bool {
        self.lod_pending.is_some() || self.near_pending.is_some()
    }

    /// Replace the far land in fine cells around the eye with `near` (from
    /// `papinvox_core::lod::near_level`) over the next frames, the one on
    /// screen staying until [`Self::upload_near`] has sent all of it.
    /// None: draw none from the next frame.
    pub fn stage_near(&mut self, device: &wgpu::Device, near: Option<&papinvox_core::lod::Level>) {
        let spare = self.near_pending.take().map(|(r, _)| r.buf).or_else(|| self.near_spare.take());
        match near {
            Some(level) => self.near_pending = Some((lod::NearRes::layout(device, level, spare), 0)),
            None => {
                let old = std::mem::replace(&mut self.near, lod::NearRes::empty(device));
                self.near_spare = Some(old.buf);
                self.rebind(device);
                self.land_changed();
            }
        }
    }

    /// Draw `near` (see [`Self::stage_near`]) from the next frame on,
    /// sent all at once.
    pub fn set_near(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: Option<&papinvox_core::lod::Level>) {
        self.stage_near(device, near);
        if let Some(level) = near {
            self.upload_near(device, queue, level, usize::MAX);
        }
    }

    /// Send up to `budget` bytes of the staged near land (see
    /// [`Self::stage_near`]); once all is sent it is drawn. True while some
    /// is left.
    pub fn upload_near(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: &papinvox_core::lod::Level, budget: usize) -> bool {
        let Some((res, at)) = &mut self.near_pending else { return false };
        if !res.upload(queue, near, at, budget) {
            return true;
        }
        let old = std::mem::replace(&mut self.near, self.near_pending.take().unwrap().0);
        self.near_spare = Some(old.buf);
        self.rebind(device);
        self.effects.near_changed(old.rows);
        self.land_changed();
        false
    }

    /// Send the changes `up` of the near land (from editing it), to the
    /// staged one while there is one.
    pub fn apply_near_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: &papinvox_core::lod::Level, up: &Upload) {
        self.apply_near_upload_as(device, queue, near, up, TerrainChange::Unknown);
    }

    /// [`Self::apply_near_upload`] of terrain changed the way `change` says:
    /// the grass growing on the near land follows it.
    pub fn apply_near_upload_as(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: &papinvox_core::lod::Level, up: &Upload, change: TerrainChange) {
        if !up.index_entries.is_empty() || !up.pool_ranges.is_empty() {
            let delta = near.grid.origin_brick * papinvox_core::world::BRICK - self.grid_origin_cells;
            self.effects.terrain_patch(change, up.terrain_bounds.map(|(lo, hi)| (lo + delta, hi + delta)));
            self.reflect.land_changed();
            self.look_again();
            self.surfaces.changed(queue, up);
        }
        let fits = match &self.near_pending {
            Some((res, _)) => res.apply(queue, near, up),
            None => self.near.rows.is_none() || self.near.apply(queue, near, up),
        };
        if !fits {
            self.set_near(device, queue, Some(near));
        }
    }

    /// Send the changes of coarse level `k` (from `Lod::update`), to the
    /// staged levels while there are some.
    pub fn apply_lod_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lod: &papinvox_core::lod::Lod, k: usize, up: &Upload) {
        self.surfaces.changed(queue, up);
        let fits = match &mut self.lod_pending {
            Some((res, _)) => res.apply(queue, lod, k, up),
            None => self.lod.apply(queue, lod, k, up),
        };
        if !fits {
            self.set_lod(device, queue, Some(lod));
        }
    }

    /// Coarse levels drawn.
    pub fn lod_levels(&self) -> usize {
        self.lod.levels()
    }

    /// Upload this frame's body poses (same order as `grid.body_slots`).
    /// `poses` are (origin, rotation) in global cell units.
    pub fn set_body_poses(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) {
        let n = grid.body_slots.len().min(poses.len());
        let scene = grid.body_slots.iter().copied().zip(poses.iter().copied());
        let changed = self.body_poses.iter().copied().ne(scene.clone());
        if changed {
            let data = with_bvh(&gpu_bodies(grid, &poses[..n]));
            if data.len() > self.body_capacity {
                self.body_capacity = data.len().next_power_of_two();
                self.body_buf = body_buffer(device, self.body_capacity);
                self.rebind(device);
            }
            if !data.is_empty() {
                queue.write_buffer(&self.body_buf, 0, bytemuck::cast_slice(&data));
            }
            self.body_poses.clear();
            self.body_poses.extend(scene);
            self.body_count = n as u32;
        }
        if changed || self.lights.built.is_none_or(|(revision, _)| revision != grid.lights_revision) {
            self.update_lights(device, queue, grid, &poses[..n]);
        }
    }

    /// Light from the glowing cells of the near land past the box too (call
    /// each frame with the engine's near window; laid out again only when
    /// it moved or its lights changed).
    pub fn set_near_lights(&mut self, near: Option<&papinvox_core::lod::Level>) {
        let key = near.map(|l| (l.grid.origin_brick, l.grid.lights_revision));
        if key == self.lights.near_key {
            return;
        }
        let lr = &mut self.lights;
        lr.near_key = key;
        lr.near.clear();
        lr.near_flames.clear();
        lr.near_finish = 0;
        lr.near_box = None;
        if let Some(l) = near {
            let shift = l.grid.origin_brick * papinvox_core::world::BRICK - self.grid_origin_cells;
            let size = self.grid_dims * papinvox_core::world::BRICK;
            let mut finish = 0;
            let outside = l.grid.light_sources().filter_map(|(b, light)| {
                let at = b * papinvox_core::world::BRICK + shift;
                if at.cmpge(IVec3::ZERO).all() && at.cmplt(size).all() {
                    return None;
                }
                finish |= light.finish;
                Some(light)
            });
            flames::gather(outside, shift.as_vec3(), glam::Quat::IDENTITY, &mut lr.near_flames, &mut lr.near);
            lr.near_finish = finish;
            lr.near_box = Some((shift, shift + l.grid.dims * papinvox_core::world::BRICK));
        }
        lr.built = None;
    }

    /// Lay out lights when terrain light sources or luminous bodies change.
    fn update_lights(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) {
        let bodies_glow = (0..poses.len()).any(|i| grid.body_lights(i).iter().any(|l| l.cells > 0 || l.wick.is_some()));
        let bodies_finish = (0..poses.len()).flat_map(|i| grid.body_lights(i)).fold(0, |f, l| f | l.finish);
        let land_finish = grid.lights.values().fold(self.lights.near_finish, |f, l| f | l.finish);
        self.lights.finish = land_finish | bodies_finish;
        let key = (grid.lights_revision, bodies_glow);
        if self.lights.built == Some(key) && !bodies_glow {
            return;
        }
        let o = self.grid_origin_cells.as_vec3();
        let mut sources = Vec::new();
        let burning = &mut self.lights.flames;
        burning.clear();
        flames::gather(grid.light_sources().map(|(_, l)| l), Vec3::ZERO, glam::Quat::IDENTITY, burning, &mut sources);
        burning.extend_from_slice(&self.lights.near_flames);
        for (i, (pos, rot)) in poses.iter().enumerate() {
            flames::gather(grid.body_lights(i), *pos - o, *rot, burning, &mut sources);
        }
        sources.extend_from_slice(&self.lights.near);
        let envelopes = burning.iter().map(|b| b.envelope).collect();
        sources.extend(join_flames(envelopes).iter().map(lights::Source::flame));
        // the same order every time, whatever the map's order
        sources.sort_by(|a, b| a.centre.x.total_cmp(&b.centre.x).then(a.centre.y.total_cmp(&b.centre.y)).then(a.centre.z.total_cmp(&b.centre.z)));
        let cpm = 10.0 * papinvox_core::res() as f32;
        // over the box and the near land round the eye, the two together
        // unless they are far apart (then the land round the eye alone: the
        // box is then too far for its lights to be seen at work)
        let (mut lo, mut hi) = (IVec3::ZERO, grid.size_cells());
        if let Some((a, b)) = self.lights.near_box {
            let (ua, ub) = (lo.min(a), hi.max(b));
            let cells = ((ub - ua).as_vec3() / (lights::LIGHT_CELL_M * cpm)).ceil();
            (lo, hi) = if cells.x * cells.y * cells.z <= (1 << 20) as f32 { (ua, ub) } else { (a, b) };
        }
        let lay = lights::layout(&sources, lo, hi - lo, cpm);
        let lr = &mut self.lights;
        let mut grown = false;
        if lay.lights.len() > lr.list_cap {
            lr.list_cap = lay.lights.len().next_power_of_two();
            lr.list = light_buffer(device, "lights", lr.list_cap * std::mem::size_of::<lights::GpuLight>());
            grown = true;
        }
        if lay.grid.len() > lr.grid_cap {
            lr.grid_cap = lay.grid.len().next_power_of_two();
            lr.grid = light_buffer(device, "light grid", lr.grid_cap * 4);
            grown = true;
        }
        if !lay.lights.is_empty() {
            queue.write_buffer(&lr.list, 0, bytemuck::cast_slice(&lay.lights));
            queue.write_buffer(&lr.grid, 0, bytemuck::cast_slice(&lay.grid));
        }
        lr.count = lay.lights.len() as u32;
        lr.lively = if lay.lights.iter().any(|l| l.col[3] < 0.0) { lay.lights } else { vec![] };
        lr.dims = lay.dims;
        lr.cell = lay.cell;
        lr.origin = lay.origin;
        lr.built = Some(key);
        if grown {
            self.rebind(device);
        }
    }

    /// Number of lights from glowing cells in the last layout.
    pub fn light_count(&self) -> u32 {
        self.lights.count
    }

    /// Solid fuel boxes and upload groups before view culling. The
    /// visible group budget is [`crate::MAX_FLAMES`].
    pub fn fuel_load(&self) -> (usize, usize) {
        let groups = &self.lights.flames;
        (groups.iter().map(flames::Batch::boxes).sum(), groups.len())
    }

    /// New particles for the next frame (global cell units, see
    /// `papinvox_core::effects`).
    pub fn emit(&mut self, emitters: &[papinvox_core::effects::Emitter]) {
        self.effects.emit(emitters, self.grid_origin_cells.as_vec3());
    }

    /// What bends the grass aside: centres in global cells and radii (cells).
    pub fn set_grass_pushers(&mut self, pushers: &[glam::Vec4]) {
        let o = self.grid_origin_cells.as_vec3();
        let local: Vec<[f32; 4]> = pushers.iter().map(|p| [p.x - o.x, p.y - o.y, p.z - o.z, p.w]).collect();
        self.effects.set_pushers(&local);
    }

    /// Advance the effects by `dt` seconds without drawing a frame (offline
    /// tools stepping the simulation between stills). Grass is left alone.
    pub fn simulate_effects(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.fx_clock += dt;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("effects only") });
        self.effects.simulate(queue, &mut enc, Vec3::ZERO, dt, self.fx_clock, 0, false, None);
        queue.submit(Some(enc.finish()));
    }

    /// Forget the temporal history (camera cut, new still).
    pub fn reset_history(&mut self) {
        self.taa.prev = None;
        self.reflect.forget();
        self.surfaces.forget();
        self.look_again();
    }

    /// The land changed: the daylight under cover and the kept places look
    /// at it again over the next frames.
    fn look_again(&mut self) {
        self.daylight_recheck = DAYLIGHT_RECHECK_FRAMES;
        self.places.stale();
    }

    /// The land past the grid changed: the sun map and the daylight under
    /// cover look at it again.
    fn land_changed(&mut self) {
        self.reflect.land_changed();
        self.surfaces.forget();
        self.look_again();
    }

    /// Advance the surface ripples by `dt` seconds around `center` (global
    /// cells, usually the camera) and add `impacts` (global cells: x, z,
    /// radius, strength; a positive strength pushes the surface down).
    pub fn update_ripples(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, center: Vec3, dt: f32, impacts: &[[f32; 4]]) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ripples") });
        if self.encode_ripples(&mut enc, queue, center, dt, impacts) {
            queue.submit(Some(enc.finish()));
        }
    }

    fn encode_ripples(&mut self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, center: Vec3, dt: f32, impacts: &[[f32; 4]]) -> bool {
        let rp = &mut self.ripples;
        let (steps, impacts) = rp.clock.advance(dt, impacts);
        if steps == 0 {
            return false;
        }
        // The first step below consumes all queued impacts.
        // The zero-initialized field stays flat until its first impact.
        rp.active |= !impacts.is_empty();
        if !rp.active {
            return false;
        }
        let texel = ripple_texel();
        let o = self.grid_origin_cells.as_vec3();
        let c = (center - o) / texel;
        let origin = [c.x.floor() as i32 - RIPPLE_N / 2, c.z.floor() as i32 - RIPPLE_N / 2];
        let imp: Vec<[f32; 4]> =
            impacts.iter().take(MAX_IMPACTS).map(|i| [(i[0] - o.x) / texel, (i[1] - o.z) / texel, (i[2] / texel).max(1.0), -i[3]]).collect();
        if !imp.is_empty() {
            queue.write_buffer(&rp.impacts, 0, bytemuck::cast_slice(&imp));
        }
        for k in 0..steps {
            let slot = usize::from(k > 0);
            let p = RippleParams { origin, prev_origin: rp.origin, count: if k == 0 { imp.len() as u32 } else { 0 }, c2: 0.23, damp: 0.964, n: RIPPLE_N };
            if k < 2 {
                queue.write_buffer(&rp.params[slot], 0, bytemuck::bytes_of(&p));
            }
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ripple step"), timestamp_writes: None });
                cp.set_pipeline(&rp.pipeline);
                cp.set_bind_group(0, &rp.bg[slot], &[]);
                cp.dispatch_workgroups((RIPPLE_N as u32).div_ceil(8), (RIPPLE_N as u32).div_ceil(8), 1);
            }
            enc.copy_texture_to_texture(rp.b.as_image_copy(), rp.a.as_image_copy(), ripple_extent());
            rp.origin = origin;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, cam: &Camera, aspect: f32, s: &FrameSettings, frame: u32) {
        self.render_frame(device, queue, target, cam, aspect, s, frame, None, None);
    }

    /// Draw the scene, optional ripple steps and HUD in a single submission.
    /// Ripple inputs are the global window centre, elapsed seconds and impacts.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        cam: &Camera,
        aspect: f32,
        s: &FrameSettings,
        frame: u32,
        ui: Option<&ui::Ui>,
        ripples: Option<(Vec3, f32, &[[f32; 4]])>,
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        if let Some((center, dt, impacts)) = ripples {
            self.encode_ripples(&mut enc, queue, center, dt, impacts);
        }
        let (f, r, u) = cam.basis();
        let o = cam.pos - self.grid_origin_cells.as_vec3();
        let taa_on = s.taa && s.debug_mode == 0;
        let probe_stride = sky_stride(self.internal_size.1) * if s.fast_lighting { 2 } else { 1 };
        let detail_scale = if taa_on { (self.internal_size.1 as f32 / self.output_size.1.max(1) as f32).clamp(0.5, 1.0) } else { 1.0 };
        // upscaling needs more sample positions per traced pixel
        let cycle = if self.internal_size == self.output_size { 8 } else { 16 };
        let (jx, jy) = if taa_on { taa_jitter(frame, cycle) } else { (0.0, 0.0) };
        let rows: CamRows = [[o.x, o.y, o.z, (cam.fov_y * 0.5).tan()], [f.x, f.y, f.z, aspect], [r.x, r.y, r.z, 0.0], [u.x, u.y, u.z, 0.0]];
        let (sel, sel_n) = match s.selected {
            Some((c, n)) => {
                let l = c - self.grid_origin_cells;
                ([l.x, l.y, l.z, if s.cube_brush { 2 } else { 1 }], [n.x, n.y, n.z, s.brush_radius])
            }
            None => ([0; 4], [0, 0, 0, s.brush_radius]),
        };
        let (key_dir, key_col, night) = key_light(s.sun_dir);
        self.places.follow_sun(key_dir);
        let rain = s.liquid_rain();
        // rain comes with an overcast sky
        let overcast = rain.max(s.snow[1].clamp(0., 1.) * 0.68);
        let key_col = key_col * (1.0 - 0.75 * overcast);
        let cover = s.clouds.clamp(0.0, 1.0).max(overcast * 0.9);
        let sun = s.sun_dir.normalize_or(Vec3::Y);
        if !self.lights.lively.is_empty() {
            let now: Vec<lights::GpuLight> = self.lights.lively.iter().map(|l| if l.col[3] < 0.0 { lights::flicker(l, s.time) } else { *l }).collect();
            queue.write_buffer(&self.lights.list, 0, bytemuck::cast_slice(&now));
        }
        let drift = s.wind * s.time;
        // the highlighted object: its mask uploaded when it changes
        let (object, object_size) = match &s.highlight {
            Some(Highlight::Cells { min, dims, bits, id }) => {
                if self.highlight_id != Some(*id) {
                    if bits.len() > self.highlight_cap {
                        self.highlight_cap = bits.len().next_power_of_two();
                        self.highlight_buf = lights::light_buffer(device, "highlight", self.highlight_cap * 4);
                        self.rebind(device);
                    }
                    queue.write_buffer(&self.highlight_buf, 0, bytemuck::cast_slice(bits));
                    self.highlight_id = Some(*id);
                }
                let l = *min - self.grid_origin_cells;
                ([l.x, l.y, l.z, 1], [dims.x, dims.y, dims.z, 0])
            }
            Some(Highlight::Body(i)) => ([*i as i32, 0, 0, 2], [0; 4]),
            None => ([0; 4], [0; 4]),
        };
        self.frames = self.frames.wrapping_add(1);
        // Daylight goes one point further each time: from nothing (a start,
        // a jump) at once, as it changes a step a frame.
        let window = DAYLIGHT_N.map(|n| n as f32 * 0.25 * 4.0 * papinvox_core::res() as f32);
        let day_jump = s.shadows && s.debug_mode == 0 && self.daylight_at.replace(o).is_none_or(|at| (o - at).abs().cmpgt(Vec3::from_array(window)).any());
        // (which points of the daylight are looked at again this frame, and
        // whether any are: 32 while the land has changed of late, but not
        // while the light spreads many times, the same points each time)
        let recheck = if self.daylight_recheck > 0 && !day_jump { 32 } else { 0 };
        self.daylight_recheck = self.daylight_recheck.saturating_sub(1);
        let object_size = [object_size[0], object_size[1], object_size[2], (self.frames & 31) as i32 | recheck];
        let wind_dir = s.wind.normalize_or(glam::Vec2::new(0.87, 0.49));
        let lr = &self.lights;
        let mut p = Params {
            key_light: [key_col.x, key_col.y, key_col.z, night],
            sky: [sun.x, sun.y, sun.z, cover],
            lights: [lr.dims.x, lr.dims.y, lr.dims.z, if s.glow_lights { lr.count as i32 } else { 0 }],
            lights_f: [lr.cell, drift.x, drift.y, rain],
            snow: [
                s.snow[0].clamp(0., 1.),
                s.snow[2],
                self.grid_origin_cells.x as f32 * papinvox_core::voxel_size_m(),
                self.grid_origin_cells.z as f32 * papinvox_core::voxel_size_m(),
            ],
            sway: [0.5 * s.sway.clamp(0.0, 1.0) * (1.0 + 0.5 * rain), s.sway.clamp(0.0, 1.0), wind_dir.x, wind_dir.y],
            object,
            object_size,
            cam_pos: [o.x, o.y, o.z, (cam.fov_y * 0.5).tan()],
            cam_fwd: [f.x, f.y, f.z, aspect],
            cam_right: [r.x, r.y, r.z, probe_stride as f32],
            cam_up: [u.x, u.y, u.z, s.snow[1].clamp(0., 1.)],
            sun_dir: [key_dir.x, key_dir.y, key_dir.z, s.time],
            grid_dims: [self.grid_dims.x, self.grid_dims.y, self.grid_dims.z, s.max_steps],
            misc: [s.debug_mode, s.shadows as i32, s.ao as i32, self.body_count as i32],
            selected: sel,
            sel_normal: sel_n,
            resolution: [self.internal_size.0, self.internal_size.1, if taa_on { frame } else { 0 }, papinvox_core::res() as u32],
            ripple: [self.ripples.origin[0] as f32, self.ripples.origin[1] as f32, if self.ripples.active { ripple_texel() } else { 0.0 }, RIPPLE_N as f32],
            jitter: [jx, jy, s.far_filter as i32 as f32, s.shafts as i32 as f32],
            hotbar: match &s.hotbar {
                Some((ids, sel)) => {
                    let mut h = [0u32; 4];
                    for (i, &id) in ids.iter().take(12).enumerate() {
                        h[i / 4] |= (id as u32 & 0xFF) << ((i % 4) * 8);
                    }
                    // slot count in bits 8..15 of w, selected slot in bits 0..7
                    h[3] = (*sel as u32 & 0xFF) | ((ids.len().min(12) as u32) << 8);
                    h
                }
                None => [0, 0, 0, 0xFF],
            },
            lod_head: match (s.lod, self.near.rows) {
                (false, _) => [0, 0, self.surfaces.epoch as i32, self.places.epoch as i32],
                (true, None) => [self.lod.levels() as i32, 0, self.surfaces.epoch as i32, self.places.epoch as i32],
                (true, Some(_)) => [self.lod.levels() as i32 + 1, 1, self.surfaces.epoch as i32, self.places.epoch as i32],
            },
            lights_o: [lr.origin.x as f32, lr.origin.y as f32, lr.origin.z as f32, if self.finish.is_some() { f32::from(lr.finish) } else { 0.0 }],
            lod_f: [self.lod_px, if s.grass { crate::effects::GRASS_RADIUS_M } else { 0.0 }, detail_scale, u8::from(s.fast_lighting) as f32],
            lod: {
                // the near land first, as level 0, then the coarse levels
                let mut rows = [[0; 4]; 3 * (papinvox_core::lod::MAX_LEVELS + 1)];
                let near = self.near.rows.as_ref().map_or(&[][..], |r| &r[..]);
                rows[..near.len()].copy_from_slice(near);
                rows[near.len()..near.len() + self.lod.rows.len()].copy_from_slice(&self.lod.rows);
                rows
            },
        };
        if !s.crosshair {
            p.hotbar[3] |= 1 << 31;
        }
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&p));
        let fx_on = s.debug_mode == 0;
        let start = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
            query_set: &t.set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: None,
        });
        let map_ran = self.reflect.update_map(&mut enc, queue, (fx_on && (s.shadows || s.shafts)).then_some((key_dir, o, s.max_steps)), start);
        {
            // timed with the water reflections that follow it (in the shaded view)
            let ts = self.timer.as_ref().filter(|_| !map_ran).map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: if fx_on { None } else { Some(1) },
            });
            let trace = match &mut self.trace_glass {
                Some(set) if self.lights.finish & 1 != 0 => set.get(),
                _ => &self.trace,
            };
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("trace"), timestamp_writes: ts });
            cp.set_bind_group(0, &self.trace_bg, &[]);
            if s.shadows && fx_on {
                let jump = day_jump;
                cp.set_pipeline(trace.day.for_scene(0));
                let [x, y, z] = DAYLIGHT_N.map(|n| n / 4);
                for _ in 0..if jump { DAYLIGHT_REACH } else { 1 } {
                    cp.dispatch_workgroups(x / 2, y, if jump { 2 * z } else { z });
                }
                cp.set_pipeline(trace.sky.for_scene(self.body_count));
                // 8 x 8 receivers a group, each shared by the pixels around it
                let tile = 8 * probe_stride;
                cp.dispatch_workgroups(self.internal_size.0.div_ceil(tile), self.internal_size.1.div_ceil(tile), 1);
                cp.set_pipeline(trace.cover.for_scene(0));
                cp.dispatch_workgroups(self.internal_size.0.div_ceil(tile), self.internal_size.1.div_ceil(tile), 1);
            }
            // what each pixel sees, then its shading (trace.wgsl main_hit, main)
            let profile = self.timer.as_ref().filter(|t| t.detailed);
            if let Some(t) = profile {
                cp.write_timestamp(&t.set, 8);
            }
            let tile = beam_tile(self.internal_size.1);
            if tile > 0 {
                let tiles = (self.internal_size.0.div_ceil(tile), self.internal_size.1.div_ceil(tile));
                cp.set_pipeline(trace.beam.for_scene(0));
                cp.dispatch_workgroups(tiles.0.div_ceil(8), tiles.1.div_ceil(8), 1);
            }
            for pass in [&trace.hit, &trace.leaf] {
                cp.set_pipeline(pass.for_scene(self.body_count));
                cp.dispatch_workgroups(self.internal_size.0.div_ceil(8), self.internal_size.1.div_ceil(8), 1);
            }
            if let Some(t) = profile {
                cp.write_timestamp(&t.set, 9);
            }
            let shading = if s.fast_lighting { &trace.fast } else { &trace.full };
            cp.set_pipeline(shading.for_scene(self.body_count));
            cp.dispatch_workgroups(self.internal_size.0.div_ceil(8), self.internal_size.1.div_ceil(8), 1);
            if let Some(t) = profile {
                cp.write_timestamp(&t.set, 10);
            }
        }
        if fx_on {
            let ts = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(1),
            });
            self.flames.prepare((device, queue, &mut enc), &self.look, &self.lights.flames, (o, f), s);
            self.reflect.run(&mut enc, &self.hdr_tex, self.flames.reflections(), ts);
        }
        if fx_on {
            // the effects pass is timed from the start of their simulation to the end of their drawing
            let ts = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: None,
            });
            self.fx_clock = s.time;
            self.effects.set_grass_sun(key_dir);
            self.effects.simulate(queue, &mut enc, o, s.dt, s.time, frame, s.grass, ts);

            // glass and polished surfaces are timed with the particles
            let finish = self.finish.as_mut().filter(|_| self.lights.finish != 0);
            let timer = self.timer.as_ref();
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.zbuf_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: if finish.is_some() { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.filter(|_| finish.is_none()).map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(3),
                }),
                occlusion_query_set: None,
            });
            self.effects.draw(&mut rp, s.grass);
            self.flames.draw(&mut rp);
            self.effects.draw_vapour(&mut rp);
            drop(rp);
            if let (Some(pass), Some((copy, _))) = (finish, &self.reflect.copy) {
                let ts = timer.map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(3),
                });
                pass.run(&mut enc, (&self.hdr_tex, copy), s.fast_lighting, self.body_count, self.flames.reflections(), ts);
            }
        }
        if taa_on {
            self.taa.dst = 1 - self.taa.dst;
            let valid = self.taa.prev.is_some();
            let tp = TaaParams { cur: rows, prev: self.taa.prev.unwrap_or(rows), jitter: [jx, jy, TAA_BLEND, if valid { 1.0 } else { 0.0 }] };
            queue.write_buffer(&self.taa.params, 0, bytemuck::bytes_of(&tp));
            {
                let mut cp =
                    enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("taa"), timestamp_writes: self.timer.as_ref().map(|t| t.compute(2)) });
                cp.set_pipeline(&self.taa.pipeline);
                cp.set_bind_group(0, &self.taa.bg[self.taa.dst], &[]);
                cp.dispatch_workgroups(self.taa.extent.width.div_ceil(8), self.taa.extent.height.div_ceil(8), 1);
            }
            self.taa.prev = Some(rows);
        } else {
            self.taa.prev = None;
        }
        let bloom_on = s.bloom && s.debug_mode == 0;
        // Leave headroom for sunlit leaves and snow before the display
        // curve compresses them. Moonlight and debug colours retain their
        // reference exposure. A low sun is not exposed up to midday
        // brightness: late afternoon stays dim and golden, its light
        // shafts standing out against the shade.
        let up = ((sun.y + 0.05) / 0.17).clamp(0.0, 1.0);
        let lift = sun.y.max(0.4 * up * up * (3.0 - 2.0 * up));
        let exposure = if s.debug_mode == 0 { 1.0 / (1.0 + 0.85 * lift) } else { 1.0 };
        // an upscaled image: sharpened back a little (VOX_SHARPEN overrides)
        let upscaled = taa_on && self.internal_size != self.output_size;
        let sharpen = if upscaled { sharpen_for(self.render_scale) } else { 0.0 };
        self.bloom.set_composite(queue, if bloom_on { bloom::BLOOM_STRENGTH } else { 0.0 }, exposure, sharpen, s.edge);
        if bloom_on {
            // timed together with the blit (it opens that slot)
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bloom"),
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(6),
                    end_of_pass_write_index: None,
                }),
            });
            self.bloom.run(&mut cp, taa_on.then_some(self.taa.dst));
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: if bloom_on { None } else { Some(6) },
                    end_of_pass_write_index: Some(7),
                }),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.blit_pipeline);
            rp.set_bind_group(0, if taa_on { &self.taa.blit_bg[self.taa.dst] } else { &self.blit_bg }, &[]);
            rp.set_bind_group(1, self.bloom.out_bg.as_ref(), &[]);
            rp.draw(0..3, 0..1);
            if let Some(ui) = ui {
                self.ui_pass.overlay_pass(device, queue, &mut rp, self.output_size, ui, Some(&self.blueprint));
            }
        }
        let particles_ran = fx_on;
        if let Some(t) = &self.timer {
            // every query must be written before it is resolved (Vulkan waits
            // for it otherwise): empty passes stand in for the skipped ones
            for (pass, ran) in [(1, particles_ran), (2, taa_on)] {
                if !ran {
                    enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("timer filler"), timestamp_writes: Some(t.compute(pass)) });
                }
            }
        }
        let mut map_after = false;
        if let Some(t) = &mut self.timer {
            t.ran = [true, particles_ran, taa_on, true];
            enc.resolve_query_set(&t.set, 0..(t.read.size() / 8) as u32, &t.resolve, 0);
            // live: only into a read buffer that is not mapped or waiting
            if !t.live || t.map_state.load(std::sync::atomic::Ordering::Acquire) == MAP_IDLE {
                enc.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, t.read.size());
                map_after = t.live;
                t.mapped_ran = t.ran;
            }
        }
        queue.submit(Some(enc.finish()));
        if let (true, Some(t)) = (map_after, &self.timer) {
            let state = t.map_state.clone();
            state.store(MAP_PENDING, std::sync::atomic::Ordering::Release);
            t.read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { MAP_READY } else { MAP_IDLE }, std::sync::atomic::Ordering::Release);
            });
        }
    }

    /// Read GPU times without waiting for the GPU (a window's frames): each
    /// frame's times are mapped in the background and
    /// [`Self::live_pass_times`] gives the latest ones read, a few frames old.
    /// [`Self::pass_times`] then gives the same.
    pub fn set_live_times(&mut self, on: bool) {
        if let Some(t) = &mut self.timer {
            t.live = on;
        }
    }

    /// The latest GPU times read in live mode (None before the first, or
    /// without timestamp support). Call once a frame: it collects a mapped
    /// result.
    pub fn live_pass_times(&mut self, device: &wgpu::Device) -> Option<PassTimes> {
        let t = self.timer.as_mut()?;
        if !t.live {
            return None;
        }
        device.poll(wgpu::Maintain::Poll);
        if t.map_state.load(std::sync::atomic::Ordering::Acquire) == MAP_READY {
            let slice = t.read.slice(..);
            let times = t.times_of(bytemuck::cast_slice(&slice.get_mapped_range()), t.mapped_ran);
            t.read.unmap();
            t.last = Some(times);
            t.map_state.store(MAP_IDLE, std::sync::atomic::Ordering::Release);
        }
        t.last
    }

    /// Draw on-screen text and panels over the frame just rendered into
    /// `target` (call after [`Renderer::render`]).
    pub fn draw_ui(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, ui: &ui::Ui) {
        self.ui_pass.draw_overlay(device, queue, target, self.output_size, ui, Some(&self.blueprint));
    }

    /// GPU time per pass of the last rendered frame. Blocks until the GPU has
    /// finished it (meant for benchmarks); None without timestamp support.
    pub fn pass_times(&self, device: &wgpu::Device) -> Option<PassTimes> {
        let t = self.timer.as_ref()?;
        if t.live {
            return t.last;
        }
        let slice = t.read.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let times = t.times_of(bytemuck::cast_slice(&slice.get_mapped_range()), t.ran);
        t.read.unmap();
        Some(times)
    }
}

/// Sharpening of an image traced at `scale` of the output size and
/// upscaled (0 at full size, stronger the more it was upscaled).
/// Measured with the demo's `upscale` benchmark: at this strength the
/// edges of the upscaled image are as strong as those of the full-size one
/// (0.45 at 0.75, 0.6 at 0.67).
fn sharpen_for(scale: f32) -> f32 {
    static FORCED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    if let Some(k) = *FORCED.get_or_init(|| std::env::var("VOX_SHARPEN").ok().and_then(|v| v.parse().ok())) {
        return k;
    }
    ((1.0 - scale) * 1.8).clamp(0.0, 1.0)
}
