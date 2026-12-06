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
    pub(crate) copy: Option<wgpu::Texture>,
    pub(crate) extent: wgpu::Extent3d,
    pub(crate) map_pipeline: wgpu::ComputePipeline,
    pub(crate) map_bgl: wgpu::BindGroupLayout,
    pub(crate) map_bg: Option<wgpu::BindGroup>,
    pub(crate) map_view: wgpu::TextureView,
    /// Which texels of the sun map to trace this frame (trace.wgsl SunJobs).
    pub(crate) jobs_buf: wgpu::Buffer,
    /// Window corner and sun direction the map was last traced for.
    pub(crate) map_last: Option<([i32; 2], Vec3)>,
    /// Next band of rows to refresh.
    pub(crate) map_band: i32,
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
}

/// The texels of the wrap-around sun map to trace for a camera at `cam`
/// (grid-local cells), given what was traced before: everything when the
/// sun turned or the camera jumped, else the strips that came into view and
/// one band of rows. Returns the jobs and the new window corner.
pub(crate) fn sun_map_jobs(sun: Vec3, cam: Vec3, last: Option<([i32; 2], Vec3)>, band: i32) -> (SunJobs, [i32; 2]) {
    let s = sun.normalize();
    let helper = if s.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let u = s.cross(helper).normalize();
    let v = s.cross(u);
    let texel = SUN_MAP_M * 10.0 * voxel_core::res() as f32 / SUN_MAP_N as f32;
    let n = SUN_MAP_N as i32;
    let o = [(cam.dot(u) / texel).floor() as i32 - n / 2, (cam.dot(v) / texel).floor() as i32 - n / 2];
    let mut rects = Vec::new();
    match last {
        // (a sun that moved less than about a degree, as in a running day,
        // is caught up by the band of rows refreshed every frame)
        Some((lo, ls)) if ls.dot(s) > 0.99985 && (o[0] - lo[0]).abs() < n && (o[1] - lo[1]).abs() < n => {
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
            rects.push([o[0], o[1] + band, n, SUN_MAP_BAND]);
        }
        _ => rects.push([o[0], o[1], n, n]),
    }
    let mut jobs = SunJobs { window: [o[0], o[1], rects.len() as i32, 0], ..Default::default() };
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
                tex(16),
                tex(17),
                tex(23),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 22,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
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
        let map_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("sun map"),
                size: wgpu::Extent3d { width: SUN_MAP_N, height: SUN_MAP_N, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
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
            jobs_buf,
            map_last: None,
            map_band: 0,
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
        depth: &wgpu::TextureView,
        size: (u32, u32),
        look: &LookRes,
    ) {
        self.map_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sun map bg"),
            layout: &self.map_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: index.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.map_view) },
                wgpu::BindGroupEntry { binding: 24, resource: self.jobs_buf.as_entire_binding() },
            ],
        }));
        self.map_last = None;
        self.extent = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        let copy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("reflect source"),
            size: self.extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let copy_view = copy.create_view(&wgpu::TextureViewDescriptor::default());
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reflect bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: index.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&copy_view) },
                wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&self.map_view) },
                wgpu::BindGroupEntry { binding: 24, resource: self.jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(&look.sampler) },
            ],
        }));
        self.copy = Some(copy);
    }

    /// Bring the sun map up to date (with shafts on: `shafts` = sun direction
    /// and camera, grid-local), copy the traced image, then add the
    /// reflections and the haze into it.
    pub(crate) fn run(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        hdr: &wgpu::Texture,
        shafts: Option<(Vec3, Vec3)>,
        ts: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let (Some(copy), Some(bg)) = (&self.copy, &self.bg) else { return };
        match (shafts, &self.map_bg) {
            (Some((sun, cam)), Some(mbg)) => {
                let (jobs, corner) = sun_map_jobs(sun, cam, self.map_last, self.map_band);
                if self.map_last.is_some() {
                    self.map_band = (self.map_band + SUN_MAP_BAND) % SUN_MAP_N as i32;
                }
                // the direction the map was built for stays until it is replaced
                let keep = self.map_last.filter(|l| l.1.dot(sun.normalize()) > 0.99985).map_or(sun.normalize(), |l| l.1);
                self.map_last = Some((corner, keep));
                queue.write_buffer(&self.jobs_buf, 0, bytemuck::bytes_of(&jobs));
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sun map"), timestamp_writes: None });
                cp.set_pipeline(&self.map_pipeline);
                cp.set_bind_group(0, mbg, &[]);
                cp.dispatch_workgroups((jobs.window[3] as u32).div_ceil(64), 1, 1);
            }
            _ => self.map_last = None,
        }
        enc.copy_texture_to_texture(hdr.as_image_copy(), copy.as_image_copy(), self.extent);
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("water reflections"), timestamp_writes: ts });
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, bg, &[]);
        cp.dispatch_workgroups(self.extent.width.div_ceil(8), self.extent.height.div_ceil(8), 1);
    }
}
