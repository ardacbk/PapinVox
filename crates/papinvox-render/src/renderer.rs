//! The renderer: the GPU's copy of the world and what its passes need
//! ([`crate::frame`] runs them).

use super::*;
use crate::frame::Daylight;
use papinvox_core::lod::{Level, Lod};
use papinvox_core::world::BRICK;
use std::sync::Arc;

pub struct Renderer {
    pub(crate) timer: Option<GpuTimer>,
    pub(crate) ui_pass: ui::UiPass,
    pub(crate) blueprint: blueprint::BlueprintPass,
    pub(crate) trace: Trace,
    pub(crate) daylight: Daylight,
    /// The densities around the bricks in view.
    pub(crate) surfaces: surfaces::Surfaces,
    pub(crate) frames: u32,
    pub(crate) params_buf: wgpu::Buffer,
    pub(crate) mirror: Mirror,
    palette_buf: wgpu::Buffer,
    /// Catalog colours and material flags (rewritten when the recipes change).
    palette: Vec<[f32; 4]>,
    pub(crate) look: LookRes,
    pub(crate) screen: Screen,
    pub(crate) sun: Sun,
    pub(crate) clouds: Clouds,
    /// The trees in the wind.
    pub(crate) winds: Winds,
    pub(crate) reflect: Reflect,
    /// Glass and polished surfaces, when any material has such a finish.
    pub(crate) finish: Option<finish::FinishPass>,
    pub(crate) dive: dive::DivePass,
    /// Where the trace's compiled pipelines are kept between starts, if the
    /// device can (see [`Renderer::with_looks`]).
    pipeline_cache: Option<wgpu::PipelineCache>,
    pub(crate) flames: flames::Flames,
    /// Particles (GPU-simulated).
    pub effects: effects::Effects,
    pub grass: grass::Grass,
    pub(crate) cloths: cloth::Cloths,
    /// Effects time for [`Renderer::simulate_effects`].
    pub(crate) fx_clock: f32,
    pub(crate) ripples: Ripples,
    pub(crate) currents: Currents,
    pub(crate) taa: Taa,
    pub(crate) bloom: bloom::Bloom,
    pub(crate) glow: bloom::Chain,
    pub(crate) blit: Blit,
    /// The window's size; TAA resolves to it when the trace runs smaller.
    pub(crate) output_size: (u32, u32),
    /// Traced pixels to the window's along each axis, taken up by the next
    /// [`Self::resize`].
    pub render_scale: f32,
    pub(crate) grid_origin_cells: IVec3,
    /// See [`Renderer::set_air`].
    pub(crate) air: effects::Air,
    pub(crate) grid_dims: IVec3,
    pub(crate) lights: LightRes,
    highlight: Mask,
    /// The coarse levels, if any (see [`Renderer::set_lod`]).
    pub(crate) lod: Land,
    /// The far land in fine cells around the eye, drawn as level 0 (see
    /// [`Renderer::stage_near`]).
    pub(crate) near: Land,
    /// What the passes are bound to; None once a buffer or texture was
    /// replaced ([`Self::groups`] binds them again).
    pub(crate) groups: Option<Arc<Groups>>,
}

/// The bind groups of the passes of a frame.
pub(crate) struct Groups {
    pub(crate) trace: wgpu::BindGroup,
    pub(crate) sun: wgpu::BindGroup,
    pub(crate) clouds: wgpu::BindGroup,
    pub(crate) winds: wgpu::BindGroup,
    pub(crate) reflect: ReflectGroups,
    pub(crate) effects: [wgpu::BindGroup; 2],
    pub(crate) grass: [wgpu::BindGroup; 2],
    pub(crate) cloths: [wgpu::BindGroup; 3],
    pub(crate) finish: Option<wgpu::BindGroup>,
    pub(crate) dive: [wgpu::BindGroup; 2],
    pub(crate) blueprint: wgpu::BindGroup,
    pub(crate) blit: wgpu::BindGroup,
}

/// The highlighted object's cells (trace.wgsl `highlight`), and the id of
/// the ones sent.
struct Mask {
    buf: wgpu::Buffer,
    id: Option<u64>,
}

/// The module of the passes that trace, with the recipes `looks`.
fn trace_module(device: &wgpu::Device, looks: &looks::Looks) -> wgpu::ShaderModule {
    let source = dive::source(&finish::source(&blueprint::source(&trace_source(looks))));
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("trace"), source: wgpu::ShaderSource::Wgsl(source.into()) })
}

/// The first validation error since the last `push_error_scope`.
fn shader_error(device: &wgpu::Device) -> Result<(), String> {
    pollster::block_on(device.pop_error_scope()).map_or(Ok(()), |e| Err(format!("shader: {e}")))
}

fn scaled(size: (u32, u32), scale: f32) -> (u32, u32) {
    let of = |v: u32| ((v as f32 * scale) as u32).max(1);
    (of(size.0), of(size.1))
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat, grid: &GpuGrid, size: (u32, u32)) -> Self {
        Self::with_looks(device, queue, surface_format, grid, size, looks::DEFAULT_LOOKS, None).expect("the shipped appearance recipes compile").0
    }

    /// [`Renderer::new`] drawing with the appearance recipes `src` (see
    /// [`Renderer::set_looks`]), with how many recipes and gradients they
    /// hold. The trace is compiled once, for these recipes: making the
    /// renderer and then setting its recipes compiles it twice, the first
    /// time for nothing (tens of seconds on a laptop). All its pipelines come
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
        let (mut renderer, count) = Self::without_world(device, queue, surface_format, size, src, cache)?;
        renderer.take_world(device, queue, grid);
        Ok((renderer, count))
    }

    /// [`Renderer::with_looks`] with nothing to draw yet, for
    /// [`Renderer::take_world`] to follow: compiling can go on while the
    /// world is being made. (The materials have to be registered by then.)
    pub fn without_world(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        size: (u32, u32),
        src: &str,
        cache: Option<wgpu::PipelineCache>,
    ) -> Result<(Self, (usize, usize)), String> {
        let recipes = looks::compile(src, &material_keys()).map_err(|e| e.to_string())?;
        let count = recipes.count;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = trace_module(device, &recipes);
        let kept = cache.as_ref();
        let wgsl =
            |label, src: &str| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
        // (what is compiled for the first time takes the driver seconds)
        let (trace, (effects, grass, cloths), blueprint, sun, clouds, winds) = std::thread::scope(|s| {
            let moved = s.spawn(|| {
                let module = wgsl("effects, grass and cloth", &grass::source(&trace_source(&recipes)));
                let draw = wgsl("effects draw", PARTICLES_WGSL);
                std::thread::scope(|s| {
                    let cloths = s.spawn(|| cloth::Cloths::new(device, &module, &draw, kept));
                    let (effects, grass) = (effects::Effects::new(device, &module, &draw, kept), grass::Grass::new(device, &module, &draw, kept));
                    (effects, grass, cloths.join().expect("pipelines"))
                })
            });
            let blueprint = s.spawn(|| blueprint::BlueprintPass::new(device, surface_format, &module, kept));
            let sun = s.spawn(|| Sun::new(device, &module, kept));
            let clouds = s.spawn(|| Clouds::new(device, &module, kept));
            let winds = s.spawn(|| Winds::new(device, &module, kept));
            let trace = Trace::new(device, &module, kept);
            let made = "pipelines";
            (trace, moved.join().expect(made), blueprint.join().expect(made), sun.join().expect(made), clouds.join().expect(made), winds.join().expect(made))
        });
        let look = LookRes::new(device, queue, recipes);
        let flames = flames::Flames::new(device, &effects.draw_slots.layout, &look, kept);
        let size = scaled(size, 1.0);
        let reflect = Reflect::new(device, &module, &flames.layout, size, kept);
        let dive = dive::DivePass::new(device, &module, &flames.layout, cache.as_ref());
        shader_error(device)?;

        let palette = base_palette();
        let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: bytemuck::cast_slice(&look.palette(&palette)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let screen = Screen::new(device, size);
        let bloom = bloom::Bloom::new(device, cache.as_ref());
        let blit = Blit::new(device, surface_format, &bloom.out_bgl, cache.as_ref());
        let taa = Taa::new(device, size, &screen, &blit, cache.as_ref());
        let glow = bloom.chain(device, size, &screen.hdr_view, &taa.views, &blit.sampler);
        let grid = GpuGrid::new(glam::IVec3::ZERO, glam::IVec3::ONE);
        let ripples = Ripples::new(device, cache.as_ref());
        let mut renderer = Self {
            timer: GpuTimer::new(device, queue),
            ui_pass: ui::UiPass::new(device, queue, surface_format),
            blueprint,
            trace,
            daylight: Daylight::new(device),
            surfaces: surfaces::Surfaces::new(device),
            frames: 0,
            params_buf: uniform_buffer::<Params>(device, "params"),
            mirror: Mirror::new(device, queue, &grid),
            palette_buf,
            palette,
            look,
            finish: None,
            dive,
            sun,
            clouds,
            winds,
            reflect,
            pipeline_cache: cache,
            flames,
            effects,
            grass,
            cloths,
            fx_clock: 0.0,
            ripples,
            currents: Currents::new(device),
            taa,
            bloom,
            glow,
            blit,
            output_size: size,
            render_scale: 1.0,
            grid_origin_cells: grid.origin_brick * BRICK,
            air: Default::default(),
            grid_dims: grid.dims,
            lights: LightRes::new(device),
            highlight: Mask { buf: storage_buffer(device, "highlight", 0), id: None },
            lod: Land::none(device, false),
            near: Land::none(device, true),
            groups: None,
            screen,
        };
        let cache = renderer.pipeline_cache.as_ref();
        renderer.trace.start_glazed(device, &module, cache);
        renderer.finish = any_finish().then(|| finish::FinishPass::new(device, &module, size, &renderer.flames.layout, cache));
        Ok((renderer, count))
    }

    /// Draw this world from now on; for one that has drawn nothing yet.
    pub fn take_world(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid) {
        self.mirror = Mirror::new(device, queue, grid);
        (self.grid_origin_cells, self.grid_dims) = (grid.origin_brick * BRICK, grid.dims);
        self.look.write_params(queue, self.grid_origin_cells);
        self.winds.state.forget();
        self.groups = None;
    }

    /// What the pipeline cache holds now, to be given back to
    /// [`Renderer::with_looks`] on the next start; None without a cache.
    /// Pipelines compiled in the background (glass) are in it once made:
    /// see [`Renderer::wait_for_pipelines`].
    pub fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.pipeline_cache.as_ref().and_then(wgpu::PipelineCache::get_data)
    }

    /// Wait for the pipelines still being compiled in the background.
    pub fn wait_for_pipelines(&mut self) {
        self.trace.wait();
        if let Some(finish) = &mut self.finish {
            finish.wait();
        }
        self.dive.wait();
    }

    /// The bind groups, made again if anything in them was replaced.
    pub(crate) fn groups(&mut self, device: &wgpu::Device) -> Arc<Groups> {
        if let Some(groups) = &self.groups {
            return groups.clone();
        }
        let (look, screen) = (&self.look, &self.screen);
        let bound = Bound::default()
            .buffers([
                (PARAMS, &self.params_buf),
                (INDEX, &self.mirror.index),
                (POOL, &self.mirror.pool),
                (PALETTE, &self.palette_buf),
                (BODIES, &self.mirror.bodies),
                (LOOK_PARAMS, &look.params),
                (LIGHTS, &self.lights.list),
                (LIGHT_GRID, &self.lights.grid),
                (HIGHLIGHT, &self.highlight.buf),
                (SKY_SAMPLES, &screen.sky_samples),
                (LEVELS, self.lod.buffer()),
                (NEAR_LAND, self.near.buffer()),
                (RELIEF_CACHE, &look.relief_cache),
                (HITS, &screen.hits),
                (PANES, &screen.panes),
                (DAYLIGHT, &self.daylight.buf),
                (SURFACES, &self.surfaces.buf),
                (CLOTH_SHADE, &self.cloths.shades),
                (WINDS, &self.winds.buf),
            ])
            .views([
                (HDR_OUT, &screen.hdr_view),
                (DEPTH_OUT, &screen.depth),
                (DEPTH, &screen.depth),
                (Z_OUT, &screen.z),
                (Z, &screen.z),
                (EFFECTS_DEPTH, &screen.zbuf),
                (RIPPLES, &self.ripples.a_view),
                (CURRENTS, &self.currents.view),
                (LOOK_NOISE, &look.noise_view),
                (LOOK_LUT, &look.lut_view),
            ])
            .sampler(LOOK_SAMPLER, &look.sampler);
        let bound = self.reflect.bind(self.clouds.bind(self.sun.bind(bound)));
        let groups = Arc::new(Groups {
            trace: self.trace.slots.group(device, &bound),
            sun: self.sun.group(device, &bound),
            clouds: self.clouds.group(device, &bound),
            winds: self.winds.group(device, &bound),
            reflect: self.reflect.groups(device, &bound),
            effects: self.effects.groups(device, &bound),
            grass: self.grass.groups(device, &bound),
            cloths: self.cloths.groups(device, &bound),
            finish: self.finish.as_ref().map(|f| f.group(device, &bound)),
            dive: self.dive.groups(device, &bound),
            blueprint: self.blueprint.group(device, &bound),
            blit: self.blit.source(device, &screen.hdr_view),
        });
        self.groups = Some(groups.clone());
        groups
    }

    /// Compile recipe text and, if it is correct, draw with it from the next
    /// frame. On a mistake nothing changes and the error (line:col: what) is
    /// returned. Returns (recipes, gradients) on success.
    pub fn set_looks(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, src: &str) -> Result<(usize, usize), String> {
        let recipes = looks::compile(src, &material_keys()).map_err(|e| e.to_string())?;
        let cache = self.pipeline_cache.as_ref();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = trace_module(device, &recipes);
        let trace = Trace::new(device, &module, cache);
        let ghost = self.blueprint.recompile(device, &module, cache);
        shader_error(device)?;
        self.trace = trace;
        self.trace.start_glazed(device, &module, cache);
        self.blueprint.pipeline = ghost;
        if let Some(pass) = &mut self.finish {
            pass.recompile(device, &module, cache);
        }
        self.dive.recompile(device, &module, cache);
        let count = recipes.count;
        self.look.current = recipes;
        self.look.generation += 1;
        self.look.write_params(queue, self.grid_origin_cells);
        self.look.write_lut(queue);
        queue.write_buffer(&self.palette_buf, 0, bytemuck::cast_slice(&self.look.palette(&self.palette)));
        self.groups = None;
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

    /// Size of the traced picture.
    pub fn internal_size(&self) -> (u32, u32) {
        self.screen.size
    }

    /// What was sent of the world.
    pub fn uploads(&self) -> &UploadStats {
        &self.mirror.stats
    }

    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = scaled(size, 1.0);
        let traced = scaled(size, self.render_scale);
        if size == self.output_size && traced == self.screen.size {
            return;
        }
        self.output_size = size;
        self.screen = Screen::new(device, traced);
        self.reflect.resize(device, traced);
        if let Some(pass) = &mut self.finish {
            pass.resize(device, traced);
        }
        self.taa.resize(device, size, &self.screen, &self.blit);
        self.glow = self.bloom.chain(device, size, &self.screen.hdr_view, &self.taa.views, &self.blit.sampler);
        self.groups = None;
    }

    /// Upload only what changed. Grows the pool if needed.
    pub fn apply_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload) {
        self.apply_upload_as(device, queue, grid, up, TerrainChange::Unknown);
    }

    /// [`Self::apply_upload`] of terrain changed the way `change` says (the
    /// grass is found again sooner after digging than after flowing water).
    pub fn apply_upload_as(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload, change: TerrainChange) {
        if !up.index_entries.is_empty() || (!up.bodies_changed && !up.pool_ranges.is_empty()) {
            self.grass.changed(&up.touched, IVec3::ZERO, change);
            self.sun.changed(&up.touched, IVec3::ZERO, 1);
            self.winds.state.changed(up, 0);
            self.surfaces.changed(up);
        }
        if !up.index_entries.is_empty() || !up.pool_ranges.is_empty() {
            // (bodies too: they stand in the grid)
            self.look_again();
        }
        if self.mirror.apply(device, queue, grid, up) {
            self.groups = None;
        }
    }

    /// Draw distant pixels from the coarse levels `lod` (None: none), sent
    /// all at once. Call again when the levels were built anew.
    pub fn set_lod(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lod: Option<&Lod>) {
        match lod {
            Some(lod) => {
                self.lod.stage(device, &lod.levels);
                self.lod.upload(queue, &lod.levels, usize::MAX);
            }
            None => _ = self.lod.clear(device),
        }
        self.winds.state.forget();
        self.groups = None;
        self.reset_history();
    }

    /// Replace the coarse levels with `lod` over the next frames: the ones
    /// on screen stay until [`Self::upload_lod`] has sent all of it.
    pub fn stage_lod(&mut self, device: &wgpu::Device, lod: &Lod) {
        self.lod.stage(device, &lod.levels);
    }

    /// Send up to `budget` bytes of the staged levels (see
    /// [`Self::stage_lod`]); once all is sent they are drawn. True while
    /// some is left.
    pub fn upload_lod(&mut self, queue: &wgpu::Queue, lod: &Lod, budget: usize) -> bool {
        if self.lod.upload(queue, &lod.levels, budget).is_some() {
            self.land_changed();
        }
        self.lod.sending()
    }

    /// Whether staged coarse levels or near land are still being sent (see
    /// [`Self::upload_lod`], [`Self::upload_near`]).
    pub fn uploads_pending(&self) -> bool {
        self.lod.sending() || self.near.sending()
    }

    /// Replace the far land in fine cells around the eye with `near` (from
    /// `papinvox_core::lod::near_level`) over the next frames, the one on
    /// screen staying until [`Self::upload_near`] has sent all of it.
    /// None: draw none from the next frame.
    pub fn stage_near(&mut self, device: &wgpu::Device, near: Option<&Level>) {
        match near {
            Some(level) => self.near.stage(device, std::slice::from_ref(level)),
            None => {
                let old = self.near.clear(device);
                self.near_replaced(&old);
            }
        }
    }

    /// Draw `near` (see [`Self::stage_near`]) from the next frame on,
    /// sent all at once.
    pub fn set_near(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: Option<&Level>) {
        self.stage_near(device, near);
        if let Some(level) = near {
            self.upload_near(queue, level, usize::MAX);
        }
    }

    /// Send up to `budget` bytes of the staged near land (see
    /// [`Self::stage_near`]); once all is sent it is drawn. True while some
    /// is left.
    pub fn upload_near(&mut self, queue: &wgpu::Queue, near: &Level, budget: usize) -> bool {
        if let Some(old) = self.near.upload(queue, std::slice::from_ref(near), budget) {
            self.near_replaced(&old);
        }
        self.near.sending()
    }

    fn near_replaced(&mut self, old: &[LevelRows]) {
        self.grass.near_changed(self.grid_dims * BRICK, old.first(), self.near.rows().first());
        self.land_changed();
    }

    /// Send the changes `up` of the near land (from editing it), to the
    /// staged one while there is one: terrain changed the way `change` says,
    /// and the grass on it follows.
    pub fn apply_near_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, near: &Level, up: &Upload, change: TerrainChange) {
        if !up.index_entries.is_empty() || !up.pool_ranges.is_empty() {
            let delta = near.grid.origin_brick * BRICK - self.grid_origin_cells;
            self.grass.changed(&up.touched, delta, change);
            self.sun.changed(&up.touched, delta, 1);
            self.winds.state.changed(up, 0);
            self.look_again();
            self.surfaces.changed(up);
        }
        if !self.near.apply(queue, std::slice::from_ref(near), 0, up) {
            self.set_near(device, queue, Some(near));
        }
    }

    /// Send the changes of coarse level `k` (from `Lod::update`), to the
    /// staged levels while there are some.
    pub fn apply_lod_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lod: &Lod, k: usize, up: &Upload) {
        self.surfaces.changed(up);
        if let Some(level) = lod.levels.get(k) {
            self.sun.changed(&up.touched, level.spec.origin, 1 << level.spec.shift);
            self.winds.state.changed(up, level.spec.shift);
        }
        if !self.lod.apply(queue, &lod.levels, k, up) {
            self.set_lod(device, queue, Some(lod));
        }
    }

    /// Upload this frame's body poses (same order as `grid.body_slots`).
    /// `poses` are (origin, rotation) in global cell units.
    pub fn set_body_poses(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) {
        let poses = &poses[..grid.body_slots.len().min(poses.len())];
        let (moved, replaced) = self.mirror.place_bodies(device, queue, grid, poses);
        let relit = self.lights.lay_out(device, queue, grid, poses, moved);
        if replaced || relit {
            self.groups = None;
        }
    }

    /// Light from the glowing cells of the near land past the box too (call
    /// each frame with the engine's near window; laid out again only when
    /// it moved or its lights changed).
    pub fn set_near_lights(&mut self, near: Option<&Level>) {
        self.lights.follow_near(near, self.grid_origin_cells, self.grid_dims * BRICK);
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
        self.grass.set_pushers(pushers.iter().map(|p| [p.x - o.x, p.y - o.y, p.z - o.z, p.w]));
    }

    /// The cloths to draw, as they are `alpha` of the way from the tick before
    /// to the last one; `eye` in global cells, and the time `dt` that a frame
    /// takes.
    pub fn set_cloths<'a>(&mut self, cloths: impl Iterator<Item = &'a papinvox_core::cloth::Cloth>, eye: Vec3, alpha: f32, dt: f32) {
        self.cloths.set(cloths, eye, self.grid_origin_cells, alpha, dt / papinvox_core::sim::DT as f32);
    }

    /// The air that carries dust, leaves and sparks: the mean wind (m/s) and
    /// the whirlwinds there are.
    pub fn set_air(&mut self, wind: Vec3, vortices: impl Iterator<Item = papinvox_core::nature::Vortex>) {
        self.air = effects::Air::new(wind, vortices, self.grid_origin_cells.as_vec3());
    }

    /// Tell the flames how much of the wind gets where they are: `share` of
    /// it (0 to 1) at a place, global cells. Call it each frame while there
    /// is a wind that lays them over; a few places are looked at again each
    /// time.
    pub fn shelter_flames(&mut self, share: impl Fn(Vec3) -> f32) {
        let o = self.grid_origin_cells.as_vec3();
        self.flames.shelter(|p| share(p + o));
    }

    /// Advance the effects by `dt` seconds without drawing a frame (offline
    /// tools stepping the simulation between stills). Grass is left alone.
    pub fn simulate_effects(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.fx_clock += dt;
        let groups = self.groups(device);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("effects only") });
        let step = effects::EffectsStep { dt, time: self.fx_clock, frame: 0, air: self.air };
        self.effects.simulate(queue, &mut enc, &groups.effects[0], step, None);
        queue.submit(Some(enc.finish()));
    }

    /// Forget the temporal history (camera cut, new still).
    pub fn reset_history(&mut self) {
        self.taa.forget();
        self.sun.forget();
        self.surfaces.forget();
        self.look_again();
    }

    /// The land changed: the daylight under cover looks at it again over the
    /// next frames.
    fn look_again(&mut self) {
        self.daylight.look_again();
    }

    /// The land past the grid was replaced: the sun map and the daylight
    /// under cover look at it again.
    fn land_changed(&mut self) {
        self.groups = None;
        self.sun.land_changed();
        self.winds.state.forget();
        self.surfaces.forget();
        self.look_again();
    }

    /// The highlighted object as the trace takes it (`Params::object`,
    /// `Params::object_size`), its cells sent when they are others.
    pub(crate) fn show_highlight(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, shown: Option<&Highlight>) -> [[i32; 4]; 2] {
        match shown {
            None => [[0; 4]; 2],
            Some(Highlight::Body(i)) => [[*i as i32, 0, 0, 2], [0; 4]],
            Some(Highlight::Cells { min, dims, bits, id }) => {
                if self.highlight.id.replace(*id) != Some(*id) {
                    if bits.len() as u64 * 4 > self.highlight.buf.size() {
                        self.highlight.buf = storage_buffer(device, "highlight", bits.len().next_power_of_two() * 4);
                        self.groups = None;
                    }
                    queue.write_buffer(&self.highlight.buf, 0, bytemuck::cast_slice(bits));
                }
                [(*min - self.grid_origin_cells).extend(1).to_array(), dims.extend(0).to_array()]
            }
        }
    }

    /// Advance the surface ripples by `dt` seconds around `center` (global
    /// cells, usually the camera) and add `impacts` (global cells: x, z,
    /// radius, strength; a positive strength pushes the surface down).
    pub(crate) fn encode_ripples(&mut self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, center: Vec3, dt: f32, impacts: &[[f32; 4]]) {
        let o = self.grid_origin_cells.as_vec3();
        let local: Vec<_> = impacts.iter().map(|&[x, z, radius, strength]| [x - o.x, z - o.z, radius, strength]).collect();
        self.ripples.encode(enc, queue, center - o, dt, &local);
    }

    /// Show what the surface of the water does round the eye.
    pub fn set_currents(&mut self, queue: &wgpu::Queue, chart: &papinvox_core::water::Chart) {
        self.currents.write(queue, chart);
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
        self.timer.as_mut()?.live_times(device)
    }

    /// Draw on-screen text and panels over the frame just rendered into
    /// `target` (call after [`Renderer::render`]).
    pub fn draw_ui(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, ui: &ui::Ui) {
        let groups = self.groups(device);
        self.ui_pass.draw_overlay(device, queue, target, self.output_size, ui, Some((&mut self.blueprint, &groups.blueprint)));
    }

    /// GPU time per pass of the last rendered frame. Blocks until the GPU has
    /// finished it (meant for benchmarks); None without timestamp support.
    pub fn pass_times(&self, device: &wgpu::Device) -> Option<PassTimes> {
        self.timer.as_ref()?.times(device)
    }
}
