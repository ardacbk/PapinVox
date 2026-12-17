//! Reflections and the sun map: the second trace that colours mirror-like
//! water, and the shadow map of the sun for the light shafts.

use super::*;

/// Screen-space water reflections (trace.wgsl `reflect_ssr`): the trace
/// leaves each grazing water pixel's reflection ray in the depth texture,
/// this pass walks it over a copy of the traced image and adds the colour.
///
/// The same pass lays the haze and light shafts over every pixel: `sun_depth`
/// first traces the sun-space depth map they read (trace.wgsl).
pub(crate) struct Reflect {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bgl: wgpu::BindGroupLayout,
    pub(crate) bg: Option<wgpu::BindGroup>,
    pub(crate) copy: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) extent: wgpu::Extent3d,
    pub(crate) map_pipeline: wgpu::ComputePipeline,
    pub(crate) map_bgl: wgpu::BindGroupLayout,
    pub(crate) map_bg: Option<wgpu::BindGroup>,
    pub(crate) map_view: wgpu::TextureView,
    /// Glass on the way to the sun (trace.wgsl `sun_glass`), a texel without
    /// any glass registered.
    pub(crate) glass_view: wgpu::TextureView,
    /// Which texels of the sun map to trace this frame (trace.wgsl SunJobs).
    pub(crate) jobs_buf: wgpu::Buffer,
    /// Window corner and sun direction the map was last traced for.
    pub(crate) map_last: Option<([i32; 2], Vec3)>,
    /// Next band of rows to refresh.
    pub(crate) map_band: i32,
    bands_left: i32,
    /// The sweep under way follows the land past the grid, not an edit: the
    /// texels it has not reached yet still serve.
    sweep_soft: bool,
    dirty_cells: Option<(IVec3, IVec3)>,
    last_steps: Option<i32>,
    last_light: Option<Vec3>,
    ground_valid: bool,
}

/// Texels across the sun-space depth map (trace.wgsl SUN_MAP_N).
pub(crate) const SUN_MAP_N: u32 = 1024;
/// Metres the sun map spans (trace.wgsl SUN_MAP_M).
pub(crate) const SUN_MAP_M: f32 = 72.0;
/// Rows of the sun map traced again each frame: all of it every 8 frames.
pub(crate) const SUN_MAP_BAND: i32 = SUN_MAP_N as i32 / 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SunJobs {
    pub(crate) window: [i32; 4],
    pub(crate) rects: [[i32; 4]; 4],
    pub(crate) direction: [f32; 4],
}

fn sun_axes(s: Vec3) -> (Vec3, Vec3) {
    let helper = if s.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let u = s.cross(helper).normalize();
    (u, s.cross(u))
}

impl SunJobs {
    /// Recast only rays that could cross an edited cell. Large regions use
    /// the existing band budget; a nearby pickaxe stroke fits in one frame.
    fn refresh_cells(&mut self, (lo, hi): (IVec3, IVec3)) -> bool {
        let n = SUN_MAP_N as i32;
        if self.rects[0][2..] == [n, n] {
            return true;
        }
        let (u, v) = sun_axes(Vec3::from_slice(&self.direction));
        let centre = (lo.as_vec3() + hi.as_vec3()) * 0.5;
        let half = (hi - lo).as_vec3() * 0.5;
        let texel = SUN_MAP_M * 10.0 * papinvox_core::res() as f32 / n as f32;
        let range = |axis: Vec3, origin| {
            let c = axis.dot(centre);
            let r = axis.abs().dot(half);
            let min = (((c - r) / texel).floor() as i32 - 1).max(origin);
            let max = (((c + r) / texel).ceil() as i32 + 1).min(origin + n);
            (min, (max - min).max(0))
        };
        let (x, w) = range(u, self.window[0]);
        let (y, h) = range(v, self.window[1]);
        if w == 0 || h == 0 {
            return true;
        }
        let count = self.window[2] as usize;
        if count == self.rects.len() || w * h > n * SUN_MAP_BAND {
            return false;
        }
        self.rects[count] = [x, y, w, h];
        self.window[2] += 1;
        self.window[3] += w * h;
        true
    }
}

/// The texels of the wrap-around sun map to trace for a camera at `cam`
/// (grid-local cells), given what was traced before: everything when the
/// sun turned or the camera jumped, else the strips that came into view and
/// optionally one stale band. Returns the jobs and the new window corner.
pub(crate) fn sun_map_jobs(sun: Vec3, cam: Vec3, last: Option<([i32; 2], Vec3)>, band: Option<i32>) -> (SunJobs, [i32; 2]) {
    let current = sun.normalize();
    // Retained texels are depths in one sun-space basis. Keep that basis
    // for both the lookup and newly exposed strips until a full retrace.
    let reused = last.filter(|(_, anchor)| anchor.dot(current) > 0.99985);
    let s = reused.map_or(current, |(_, anchor)| anchor);
    let (u, v) = sun_axes(s);
    let texel = SUN_MAP_M * 10.0 * papinvox_core::res() as f32 / SUN_MAP_N as f32;
    let n = SUN_MAP_N as i32;
    let o = [(cam.dot(u) / texel).floor() as i32 - n / 2, (cam.dot(v) / texel).floor() as i32 - n / 2];
    let mut rects = Vec::new();
    match reused {
        Some((lo, _)) if (o[0] - lo[0]).abs() < n && (o[1] - lo[1]).abs() < n => {
            let (dx, dy) = (o[0] - lo[0], o[1] - lo[1]);
            if dx > 0 {
                rects.push([lo[0] + n, o[1], dx, n]);
            } else if dx < 0 {
                rects.push([o[0], o[1], -dx, n]);
            }
            if dy > 0 {
                rects.push([o[0], lo[1] + n, n, dy]);
            } else if dy < 0 {
                rects.push([o[0], o[1], n, -dy]);
            }
            if let Some(band) = band {
                // Refresh physical texture rows. Moving the window between
                // frames must not cause a stale row to miss the sweep.
                let start = (band - o[1]).rem_euclid(n);
                let first = SUN_MAP_BAND.min(n - start);
                rects.push([o[0], o[1] + start, n, first]);
                if first < SUN_MAP_BAND {
                    rects.push([o[0], o[1], n, SUN_MAP_BAND - first]);
                }
            }
        }
        _ => rects.push([o[0], o[1], n, n]),
    }
    let mut jobs = SunJobs { window: [o[0], o[1], rects.len() as i32, 0], direction: s.extend(0.0).to_array(), ..Default::default() };
    for (i, r) in rects.iter().enumerate() {
        jobs.rects[i] = *r;
        jobs.window[3] += r[2] * r[3];
    }
    (jobs, o)
}

impl Reflect {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule) -> Self {
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reflect bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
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
                storage_entry(1),
                storage_entry(2),
                storage_entry(25),
                storage_entry(26),
                tex(16),
                tex(17),
                tex(33),
                tex(23),
                tex(35),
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
                    binding: 21,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reflect pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("reflect"),
            layout: Some(&pl),
            module,
            entry_point: Some("reflect_ssr"),
            compilation_options: Default::default(),
            cache: None,
        });
        let map_out = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rg32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let map_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sun map bgl"),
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
                storage_entry(29),
                storage_entry(30),
                map_out(22),
                map_out(37),
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let map_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sun map pl"),
            bind_group_layouts: &[&map_bgl],
            push_constant_ranges: &[],
        });
        let map_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun map"),
            layout: Some(&map_pl),
            module,
            entry_point: Some("sun_depth"),
            compilation_options: Default::default(),
            cache: None,
        });
        let map = |label, n| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rg32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let map_view = map("sun map", SUN_MAP_N);
        let glass_view = map("sun through glass", if any_finish() { SUN_MAP_N } else { 1 });
        let jobs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun map jobs"),
            size: std::mem::size_of::<SunJobs>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            bgl,
            bg: None,
            copy: None,
            extent: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            map_pipeline,
            map_bgl,
            map_bg: None,
            map_view,
            glass_view,
            jobs_buf,
            map_last: None,
            map_band: 0,
            bands_left: 0,
            sweep_soft: false,
            dirty_cells: None,
            last_steps: None,
            last_light: None,
            ground_valid: false,
        }
    }

    /// (Again after a resize or a reallocation of the grid buffers.)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        index: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        hdr: &wgpu::TextureView,
        (depth, z): (&wgpu::TextureView, &wgpu::TextureView),
        size: (u32, u32),
        look: &LookRes,
        (lod, near): (&wgpu::Buffer, &wgpu::Buffer),
        lights: &LightRes,
    ) {
        self.map_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sun map bg"),
            layout: &self.map_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: index.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: lod.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 30, resource: near.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.map_view) },
                wgpu::BindGroupEntry { binding: 37, resource: wgpu::BindingResource::TextureView(&self.glass_view) },
                wgpu::BindGroupEntry { binding: 24, resource: self.jobs_buf.as_entire_binding() },
            ],
        }));
        let extent = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        if self.extent != extent {
            self.copy = None;
            self.extent = extent;
        }
        // Body, pool and highlight buffers can grow during a cut. Their new
        // bindings still read the same screen-sized reflection source.
        let (_, copy_view) = self.copy.get_or_insert_with(|| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("reflect source"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        });
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reflect bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: index.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 25, resource: lights.list.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: lights.grid.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 33, resource: wgpu::BindingResource::TextureView(z) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(copy_view) },
                wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&self.map_view) },
                wgpu::BindGroupEntry { binding: 35, resource: wgpu::BindingResource::TextureView(&self.glass_view) },
                wgpu::BindGroupEntry { binding: 24, resource: self.jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(&look.sampler) },
            ],
        }));
    }

    pub(crate) fn terrain_changed(&mut self, bounds: Option<(IVec3, IVec3)>) {
        if let Some((lo, hi)) = bounds {
            self.dirty_cells = Some(self.dirty_cells.map_or((lo, hi), |(a, z)| (a.min(lo), z.max(hi))));
        } else {
            self.sweep();
        }
    }

    /// Trace every band again after an edit, the ground on exact rays until then.
    fn sweep(&mut self) {
        self.bands_left = SUN_MAP_N as i32 / SUN_MAP_BAND;
        self.sweep_soft = false;
    }

    /// The land past the grid was replaced or extended round the eye: trace
    /// every band again, the old texels serving meanwhile.
    pub(crate) fn land_changed(&mut self) {
        self.sweep_soft |= self.bands_left == 0;
        self.bands_left = SUN_MAP_N as i32 / SUN_MAP_BAND;
    }

    /// Update the world-space depth map before terrain or shafts sample it.
    pub(crate) fn update_map(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        light: Option<(Vec3, Vec3, i32)>,
        ts: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> bool {
        match (light, self.map_bg.clone()) {
            (Some((sun, cam, steps)), Some(mbg)) => {
                let steady = self.last_light.is_none_or(|last| last == sun);
                self.last_light = Some(sun);
                if steady && self.map_last.is_some_and(|(_, anchor)| anchor != sun.normalize()) {
                    self.map_last = None;
                }
                if self.last_steps != Some(steps) {
                    self.sweep();
                }
                self.last_steps = Some(steps);
                let band = (self.bands_left > 0).then_some(self.map_band);
                let (mut jobs, corner) = sun_map_jobs(sun, cam, self.map_last, band);
                if self.dirty_cells.take().is_some_and(|bounds| !jobs.refresh_cells(bounds)) {
                    self.sweep();
                }
                if jobs.rects[0][2..] == [SUN_MAP_N as i32, SUN_MAP_N as i32] {
                    self.bands_left = 0;
                } else if band.is_some() {
                    self.bands_left -= 1;
                    self.map_band = (self.map_band + SUN_MAP_BAND) % SUN_MAP_N as i32;
                }
                self.map_last = Some((corner, Vec3::from_slice(&jobs.direction)));
                // Ground uses exact rays until edits have reached every row.
                let valid = (self.bands_left == 0 || self.sweep_soft) && steady;
                jobs.direction[3] = if valid { 1.0 } else { 0.0 };
                if jobs.window[3] > 0 || valid != self.ground_valid {
                    queue.write_buffer(&self.jobs_buf, 0, bytemuck::bytes_of(&jobs));
                }
                self.ground_valid = valid;
                if jobs.window[3] > 0 {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sun map"), timestamp_writes: ts });
                    cp.set_pipeline(&self.map_pipeline);
                    cp.set_bind_group(0, &mbg, &[]);
                    cp.dispatch_workgroups((jobs.window[3] as u32).div_ceil(64), 1, 1);
                    return true;
                }
            }
            _ => {
                self.map_last = None;
                self.last_light = None;
            }
        }
        false
    }

    pub(crate) fn run(&self, enc: &mut wgpu::CommandEncoder, hdr: &wgpu::Texture, ts: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        let (Some((copy, _)), Some(bg)) = (&self.copy, &self.bg) else { return };
        enc.copy_texture_to_texture(hdr.as_image_copy(), copy.as_image_copy(), self.extent);
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("water reflections"), timestamp_writes: ts });
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, bg, &[]);
        cp.dispatch_workgroups(self.extent.width.div_ceil(8), self.extent.height.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_edits_cover_their_projected_texels_within_the_refresh_budget() {
        let n = SUN_MAP_N as i32;
        let sun = Vec3::new(-0.8, 0.6, 0.0);
        let centre = Vec3::new(600.0, 72.0, 400.0);
        let (full, corner) = sun_map_jobs(sun, centre, None, None);
        let (mut idle, _) = sun_map_jobs(sun, centre, Some((corner, Vec3::from_slice(&full.direction))), None);
        assert!(idle.refresh_cells((IVec3::splat(1_000_000), IVec3::splat(1_000_008))));
        assert_eq!(idle.window[3], 0);
        let lo = centre.as_ivec3();
        let hi = lo + IVec3::splat(8);
        assert!(idle.refresh_cells((lo, hi)));
        let [x, y, w, h] = idle.rects[0];
        assert_eq!(idle.window[3], w * h);
        assert!((1..n * SUN_MAP_BAND).contains(&(w * h)));
        let (u, v) = sun_axes(sun);
        let texel = SUN_MAP_M * 10.0 * papinvox_core::res() as f32 / n as f32;
        for dx in [lo.x, hi.x] {
            for dy in [lo.y, hi.y] {
                for dz in [lo.z, hi.z] {
                    let p = IVec3::new(dx, dy, dz).as_vec3();
                    assert!((x..x + w).contains(&((p.dot(u) / texel).floor() as i32)));
                    assert!((y..y + h).contains(&((p.dot(v) / texel).floor() as i32)));
                }
            }
        }
        assert!(!idle.refresh_cells((IVec3::splat(-100_000), IVec3::splat(100_000))));
    }

    #[test]
    fn cached_sun_depths_keep_their_basis_until_the_whole_map_is_replaced() {
        // A slight turn even crosses the threshold for the basis helper axis.
        let anchor = Vec3::new(0.0, 0.437, 0.8995).normalize();
        let sun = Vec3::new(0.0, 0.432, 0.902).normalize();
        let cam = Vec3::new(700.0, 800.0, 1500.0);
        let (initial, corner) = sun_map_jobs(anchor, cam, None, None);
        let cached = Vec3::from_slice(&initial.direction);
        let (small, window) = sun_map_jobs(sun, cam, Some((corner, cached)), None);
        assert_eq!((small.direction, window, small.window[3]), (initial.direction, corner, 0));
        let (turned, _) = sun_map_jobs(Vec3::Y, cam, Some((corner, cached)), None);
        assert_eq!(turned.window[3], (SUN_MAP_N * SUN_MAP_N) as i32);
        assert_eq!(turned.direction, [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn clean_sun_map_reuses_texels_and_a_dirty_sweep_covers_every_row() {
        let n = SUN_MAP_N as i32;
        let sun = Vec3::Y;
        let (initial, corner) = sun_map_jobs(sun, Vec3::ZERO, None, None);
        assert_eq!(initial.window[3], n * n);
        let (idle, _) = sun_map_jobs(sun, Vec3::ZERO, Some((corner, sun)), None);
        assert_eq!(idle.window[3], 0);
        let texel = SUN_MAP_M * 10.0 * papinvox_core::res() as f32 / n as f32;
        let mut last = corner;
        let mut rows = vec![0; SUN_MAP_N as usize];
        for band in (0..n).step_by(SUN_MAP_BAND as usize) {
            // Shift the camera diagonally across the wrap while the map refreshes.
            let cam = Vec3::new(1.0, 0.0, -1.0) * texel * (band as f32 + 1.5);
            let (clean, _) = sun_map_jobs(sun, cam, Some((last, sun)), None);
            let (dirty, corner) = sun_map_jobs(sun, cam, Some((last, sun)), Some(band));
            assert!(clean.window[3] > 0);
            assert_eq!(dirty.window[3] - clean.window[3], n * SUN_MAP_BAND);
            for &[_, y, width, height] in &dirty.rects[clean.window[2] as usize..dirty.window[2] as usize] {
                assert_eq!(width, n);
                for k in y..y + height {
                    rows[k.rem_euclid(n) as usize] += 1;
                }
            }
            last = corner;
        }
        assert!(rows.iter().all(|&visits| visits == 1));
    }
}
