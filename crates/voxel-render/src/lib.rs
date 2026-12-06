//! voxel-render — wgpu compute renderer that traces rays directly through the
//! sparse brick grid (no meshes). The CPU owns the world; this crate only
//! mirrors `voxel_core::raycast::GpuGrid` into GPU buffers.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use voxel_core::material::catalog;
use voxel_core::raycast::{GpuGrid, Upload};
use wgpu::util::DeviceExt;

mod bloom;
pub mod effects;
pub mod looks;
pub mod probe;
pub mod ui;

pub const TRACE_WGSL: &str = include_str!("trace.wgsl");
pub const BLIT_WGSL: &str = include_str!("blit.wgsl");
pub const PARTICLES_WGSL: &str = include_str!("particles.wgsl");
pub const RIPPLE_WGSL: &str = include_str!("ripple.wgsl");
pub const TAA_WGSL: &str = include_str!("taa.wgsl");
/// Share of the new frame in the temporal blend.
const TAA_BLEND: f32 = 0.1;
const RIPPLE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// Ripple window, texels across (5 cm each: 25.6 m).
pub const RIPPLE_N: i32 = 512;
/// Most ripple impacts applied per step.
pub const MAX_IMPACTS: usize = 64;
/// Ripple steps per second.
const RIPPLE_HZ: f32 = 60.0;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SCENE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ZBUF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub struct Params {
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub sun_dir: [f32; 4],
    pub grid_dims: [i32; 4],
    pub misc: [i32; 4],
    pub selected: [i32; 4],
    pub sel_normal: [i32; 4],
    pub resolution: [u32; 4],
    /// Hotbar: 9 material ids packed as bytes in x..z, w = selected slot (0xFF = hidden).
    pub hotbar: [u32; 4],
    pub ripple: [f32; 4],
    pub jitter: [f32; 4],
}

/// Camera rows for the TAA pass: pos (w = tan(fov/2)), fwd (w = aspect), right, up.
type CamRows = [[f32; 4]; 4];

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct TaaParams {
    cur: CamRows,
    prev: CamRows,
    jitter: [f32; 4],
}

/// Halton(2, 3) jitter in pixels, -0.5..0.5, over a `cycle`-frame cycle.
fn taa_jitter(frame: u32, cycle: u32) -> (f32, f32) {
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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct RippleParams {
    origin: [i32; 2],
    prev_origin: [i32; 2],
    count: u32,
    c2: f32,
    damp: f32,
    n: i32,
}

/// Visual surface ripples: a wave-equation height field in a window that
/// follows the camera (see ripple.wgsl).
struct Ripples {
    pipeline: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    impacts: wgpu::Buffer,
    a: wgpu::Texture,
    b: wgpu::Texture,
    a_view: wgpu::TextureView,
    origin: [i32; 2],
    acc: f32,
}

#[derive(Clone, Debug)]
pub struct Camera {
    /// Global cell units.
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    /// Camera at `pos` looking at `target` (both in global cell units).
    pub fn look_at(pos: Vec3, target: Vec3, fov_deg: f32) -> Self {
        let d = (target - pos).normalize();
        Self { pos, yaw: d.z.atan2(d.x), pitch: d.y.asin(), fov_y: fov_deg.to_radians() }
    }
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.cos() * self.pitch.cos(), self.pitch.sin(), self.yaw.sin() * self.pitch.cos()).normalize()
    }
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward();
        let r = f.cross(Vec3::Y).normalize();
        let u = r.cross(f).normalize();
        (f, r, u)
    }
}

#[derive(Clone, Debug)]
pub struct FrameSettings {
    pub debug_mode: i32,
    pub shadows: bool,
    pub ao: bool,
    pub max_steps: i32,
    pub sun_dir: Vec3,
    pub time: f32,
    pub selected: Option<(IVec3, IVec3)>, // global cell, normal
    pub brush_radius: i32,
    /// Material ids shown in the hotbar and the selected slot.
    pub hotbar: Option<(Vec<u16>, usize)>,
    /// Temporal anti-aliasing (jittered rays blended over frames).
    pub taa: bool,
    /// Pre-filtered shading where a voxel is smaller than a pixel.
    pub far_filter: bool,
    /// Seconds since the last frame, for the effects.
    pub dt: f32,
    /// Grass blades around the camera.
    pub grass: bool,
    /// Sunlit haze with light shafts through the trees.
    pub shafts: bool,
    /// Bright parts glow into what is around them.
    pub bloom: bool,
}

impl Default for FrameSettings {
    fn default() -> Self {
        Self {
            debug_mode: 0,
            shadows: true,
            ao: true,
            max_steps: 1024 * voxel_core::res(),
            sun_dir: Vec3::new(0.45, 0.8, 0.3).normalize(),
            time: 0.0,
            selected: None,
            brush_radius: 0,
            hotbar: None,
            taa: true,
            far_filter: true,
            dt: 1.0 / 60.0,
            grass: true,
            shafts: true,
            bloom: true,
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct UploadStats {
    pub total_bytes: u64,
    pub last_bytes: u64,
    pub pool_reallocs: u32,
    pub writes: u64,
}

/// One moving body as the shader sees it (std430, 80 B).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBody {
    /// Columns of the rotation = rows of the world→local rotation.
    pub r: [[f32; 4]; 3],
    /// Local origin, grid-local cells.
    pub pos: [f32; 4],
    /// Brick dims xyz, w = index base; or with `FLAT_BIT` in w, cell dims
    /// and the pool word of the flat array.
    pub dims: [i32; 4],
}

/// Shader records for the grid's body slots at the given poses (global cells).
pub fn gpu_bodies(grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) -> Vec<GpuBody> {
    let origin = (grid.origin_brick * 8).as_vec3();
    grid.body_slots
        .iter()
        .zip(poses)
        .map(|(slot, &(pos, rot))| {
            let m = glam::Mat3::from_quat(rot);
            let p = pos - origin;
            // w of the rotation rows: the appearance anchor (world cells)
            let a = slot.pattern.as_vec3();
            GpuBody {
                r: [m.x_axis.extend(a.x).to_array(), m.y_axis.extend(a.y).to_array(), m.z_axis.extend(a.z).to_array()],
                pos: [p.x, p.y, p.z, 0.0],
                dims: [slot.dims.x, slot.dims.y, slot.dims.z, slot.index_base as i32],
            }
        })
        .collect()
}

/// World-space box of a body record (grid-local cells), padded a little.
fn body_box(b: &GpuBody) -> (Vec3, Vec3) {
    let flat = b.dims[3] as u32 & voxel_core::raycast::FLAT_BIT != 0;
    let h = glam::IVec3::new(b.dims[0], b.dims[1], b.dims[2]).as_vec3() * if flat { 0.5 } else { 4.0 };
    let r = [Vec3::from_slice(&b.r[0][..3]), Vec3::from_slice(&b.r[1][..3]), Vec3::from_slice(&b.r[2][..3])];
    let c = Vec3::from_slice(&b.pos[..3]) + r[0] * h.x + r[1] * h.y + r[2] * h.z;
    let e = r[0].abs() * h.x + r[1].abs() * h.y + r[2].abs() * h.z + Vec3::splat(0.01);
    (c - e, c + e)
}

/// The body records followed by a bounding volume hierarchy over them (07),
/// walked without a stack: nodes in depth-first order, node `k` is record
/// `n + k`, `2n - 1` nodes, root first. `r[0]` = box min, w = body index for
/// a leaf or -1; `r[1]` = box max, w = the node after this one's subtree
/// (where the walk goes when the box is missed). Indices are small integers
/// stored as floats (exact below 2^24).
pub fn with_bvh(bodies: &[GpuBody]) -> Vec<GpuBody> {
    let mut out = bodies.to_vec();
    if bodies.is_empty() {
        return out;
    }
    let boxes: Vec<(Vec3, Vec3)> = bodies.iter().map(body_box).collect();
    let mut nodes: Vec<GpuBody> = Vec::with_capacity(2 * bodies.len() - 1);
    let mut items: Vec<usize> = (0..bodies.len()).collect();
    bvh_node(&boxes, &mut items, &mut nodes);
    out.extend(nodes);
    out
}

/// Append the subtree over `items` (one or more) in depth-first order.
fn bvh_node(boxes: &[(Vec3, Vec3)], items: &mut [usize], nodes: &mut Vec<GpuBody>) {
    let me = nodes.len();
    let (lo, hi) = items.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |a, &i| (a.0.min(boxes[i].0), a.1.max(boxes[i].1)));
    nodes.push(GpuBody { r: [lo.extend(-1.0).to_array(), hi.extend(0.0).to_array(), [0.0; 4]], pos: [0.0; 4], dims: [0; 4] });
    if items.len() == 1 {
        nodes[me].r[0][3] = items[0] as f32;
    } else {
        // split at the median along the widest spread of box centres
        let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &i in items.iter() {
            let c = boxes[i].0 + boxes[i].1;
            clo = clo.min(c);
            chi = chi.max(c);
        }
        let ext = chi - clo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        items.sort_by(|&a, &b| (boxes[a].0 + boxes[a].1)[axis].total_cmp(&(boxes[b].0 + boxes[b].1)[axis]).then(a.cmp(&b)));
        let mid = items.len() / 2;
        let (l, r) = items.split_at_mut(mid);
        bvh_node(boxes, l, nodes);
        bvh_node(boxes, r, nodes);
    }
    nodes[me].r[1][3] = nodes.len() as f32;
}

/// GPU time per pass of the last frame, in ms (0 for a pass that did not run).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    pub trace: f64,
    pub particles: f64,
    pub taa: f64,
    pub blit: f64,
}

impl PassTimes {
    pub fn total(&self) -> f64 {
        self.trace + self.particles + self.taa + self.blit
    }
}

/// Timestamp queries around the frame's passes (when the device has
/// `TIMESTAMP_QUERY`): two per pass, resolved into a buffer read back on demand.
struct GpuTimer {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f32,
    ran: [bool; TIMER_PASSES],
}

const TIMER_PASSES: usize = 4; // trace, particles, taa, blit

impl GpuTimer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let n = (TIMER_PASSES * 2) as u32;
        let size = n as u64 * 8;
        Some(Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("pass times"), ty: wgpu::QueryType::Timestamp, count: n }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass times resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass times read"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            period_ns: queue.get_timestamp_period(),
            ran: [false; TIMER_PASSES],
        })
    }

    fn compute(&self, pass: usize) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(pass as u32 * 2),
            end_of_pass_write_index: Some(pass as u32 * 2 + 1),
        }
    }
}

pub struct Renderer {
    timer: Option<GpuTimer>,
    ui_pass: ui::UiPass,
    trace_pipeline: wgpu::ComputePipeline,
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
    pool_buf: wgpu::Buffer,
    /// Pool buffer capacity in u32 words.
    pool_capacity_words: usize,
    palette_buf: wgpu::Buffer,
    /// Catalog colours and material flags (rewritten when the recipes change).
    palette: Vec<[f32; 4]>,
    look: LookRes,
    hdr_view: wgpu::TextureView,
    /// Traced distances per pixel (Rg32Float: first opaque, first solid), read by the effects.
    scene_depth_view: wgpu::TextureView,
    hdr_tex: wgpu::Texture,
    reflect: Reflect,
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
}

/// Inputs of the appearance recipes on the GPU.
struct LookRes {
    params: wgpu::Buffer,
    noise_view: wgpu::TextureView,
    lut: wgpu::Texture,
    lut_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// Recipes on (off = catalog colours, for comparisons).
    enabled: bool,
    /// The compiled recipes in use.
    current: looks::Looks,
}

/// Material flags in the palette's w (see trace.wgsl, effects.wgsl).
const MAT_FLAG_LOOK: u32 = 1;
const MAT_FLAG_FOLIAGE: u32 = 2;

fn base_palette() -> Vec<[f32; 4]> {
    let mut pal: Vec<[f32; 4]> = vec![[1.0, 0.0, 1.0, 0.0]; 256];
    for m in catalog() {
        // catalog colours are authored in sRGB; shading happens in linear space
        let lin = |c: f32| c.powf(2.2);
        let flags = if m.foliage { MAT_FLAG_FOLIAGE } else { 0 };
        pal[m.id as usize] = [lin(m.color[0]), lin(m.color[1]), lin(m.color[2]), flags as f32];
    }
    pal
}

/// Material keys and ids for the recipe compiler.
pub fn material_keys() -> Vec<(&'static str, u16)> {
    catalog().iter().map(|m| (m.key, m.id)).collect()
}

/// The trace shader with a set of compiled recipes.
pub fn trace_source(l: &looks::Looks) -> String {
    format!("{TRACE_WGSL}\n{}", l.wgsl)
}

impl LookRes {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, current: looks::Looks) -> Self {
        let n = looks::NOISE_SIZE as u32;
        let levels = looks::noise_volume();
        let noise = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("look noise"),
            size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip, data) in levels.iter().enumerate() {
            let e = (n >> mip).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &noise, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(e), rows_per_image: Some(e) },
                wgpu::Extent3d { width: e, height: e, depth_or_array_layers: e },
            );
        }
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("look gradients"),
            size: wgpu::Extent3d { width: looks::LUT_WIDTH as u32, height: looks::LUT_ROWS as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("look params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("look"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let r = Self {
            params,
            noise_view: noise.create_view(&Default::default()),
            lut_view: lut.create_view(&Default::default()),
            lut,
            sampler,
            enabled: true,
            current,
        };
        r.write_lut(queue);
        r
    }

    fn write_lut(&self, queue: &wgpu::Queue) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.lut, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&self.current.lut),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(looks::LUT_WIDTH as u32 * 4), rows_per_image: None },
            wgpu::Extent3d { width: looks::LUT_WIDTH as u32, height: looks::LUT_ROWS as u32, depth_or_array_layers: 1 },
        );
    }

    fn write_params(&self, queue: &wgpu::Queue, origin: IVec3) {
        let v: [i32; 8] = [origin.x, origin.y, origin.z, 0, self.enabled as i32, 0, 0, 0];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&v));
    }

    /// The palette with the recipe flag of the current recipes.
    fn palette(&self, base: &[[f32; 4]]) -> Vec<[f32; 4]> {
        base.iter()
            .enumerate()
            .map(|(i, p)| {
                let look = self.current.has_look.get(i).copied().unwrap_or(false);
                [p[0], p[1], p[2], ((p[3] as u32 & !MAT_FLAG_LOOK) | if look { MAT_FLAG_LOOK } else { 0 }) as f32]
            })
            .collect()
    }
}

fn make_hdr(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr"),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Screen-space water reflections (trace.wgsl `reflect_ssr`): the trace
/// leaves each grazing water pixel's reflection ray in the depth texture,
/// this pass walks it over a copy of the traced image and adds the colour.
///
/// The same pass lays the haze and light shafts over every pixel: `sun_depth`
/// first traces the sun-space depth map they read (trace.wgsl).
struct Reflect {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    bg: Option<wgpu::BindGroup>,
    copy: Option<wgpu::Texture>,
    extent: wgpu::Extent3d,
    map_pipeline: wgpu::ComputePipeline,
    map_bgl: wgpu::BindGroupLayout,
    map_bg: Option<wgpu::BindGroup>,
    map_view: wgpu::TextureView,
    /// Which texels of the sun map to trace this frame (trace.wgsl SunJobs).
    jobs_buf: wgpu::Buffer,
    /// Window corner and sun direction the map was last traced for.
    map_last: Option<([i32; 2], Vec3)>,
    /// Next band of rows to refresh.
    map_band: i32,
}

/// Pool records at most this many words apart are uploaded in one write.
const POOL_WRITE_GAP_WORDS: usize = 4096;

/// Texels across the sun-space depth map (trace.wgsl SUN_MAP_N).
const SUN_MAP_N: u32 = 1024;
/// Metres the sun map spans (trace.wgsl SUN_MAP_M).
const SUN_MAP_M: f32 = 72.0;
/// Rows of the sun map traced again each frame: all of it every 8 frames.
const SUN_MAP_BAND: i32 = SUN_MAP_N as i32 / 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SunJobs {
    window: [i32; 4],
    rects: [[i32; 4]; 4],
}

/// The texels of the wrap-around sun map to trace for a camera at `cam`
/// (grid-local cells), given what was traced before: everything when the
/// sun turned or the camera jumped, else the strips that came into view and
/// one band of rows. Returns the jobs and the new window corner.
fn sun_map_jobs(sun: Vec3, cam: Vec3, last: Option<([i32; 2], Vec3)>, band: i32) -> (SunJobs, [i32; 2]) {
    let s = sun.normalize();
    let helper = if s.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let u = s.cross(helper).normalize();
    let v = s.cross(u);
    let texel = SUN_MAP_M * 10.0 * voxel_core::res() as f32 / SUN_MAP_N as f32;
    let n = SUN_MAP_N as i32;
    let o = [(cam.dot(u) / texel).floor() as i32 - n / 2, (cam.dot(v) / texel).floor() as i32 - n / 2];
    let mut rects = Vec::new();
    match last {
        Some((lo, ls)) if ls == s && (o[0] - lo[0]).abs() < n && (o[1] - lo[1]).abs() < n => {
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
    fn new(device: &wgpu::Device, module: &wgpu::ShaderModule) -> Self {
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
    fn bind(
        &mut self,
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        index: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: (u32, u32),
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
            ],
        }));
        self.copy = Some(copy);
    }

    /// Bring the sun map up to date (with shafts on: `shafts` = sun direction
    /// and camera, grid-local), copy the traced image, then add the
    /// reflections and the haze into it.
    fn run(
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
                self.map_last = Some((corner, sun.normalize()));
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

fn make_target(device: &wgpu::Device, (w, h): (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("frame target"),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_scene_depth(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    make_target(device, size, SCENE_DEPTH_FORMAT, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING)
}

fn make_zbuf(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    make_target(device, size, ZBUF_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT)
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn index_buffer(device: &wgpu::Device, entries: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("brick index"),
        size: (entries.max(16) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn body_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bodies"),
        size: (n.max(1) * std::mem::size_of::<GpuBody>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pool_buffer(device: &wgpu::Device, words: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("brick pool"),
        size: (words.max(64) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat, grid: &GpuGrid, size: (u32, u32)) -> Self {
        let default_looks = looks::compile(looks::DEFAULT_LOOKS, &material_keys(), voxel_core::res()).expect("the shipped appearance recipes compile");
        let trace_src = trace_source(&default_looks);
        let trace_mod =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("trace"), source: wgpu::ShaderSource::Wgsl(trace_src.as_str().into()) });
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
            ],
        });
        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace pl"),
            bind_group_layouts: &[&trace_bgl],
            push_constant_ranges: &[],
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trace"),
            layout: Some(&trace_pl),
            module: &trace_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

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
        let look = LookRes::new(device, queue, default_looks);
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
        let zbuf_view = make_zbuf(device, internal_size);
        let ripples = Ripples::new(device);
        let taa = Taa::new(device, size, &hdr_view, &scene_depth_view, &sampler, &blit_bgl);
        bloom.bind(device, size, &hdr_view, &taa.resolved_view, &sampler);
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
            &scene_depth_view,
            &ripples.a_view,
            &sampler,
            &look,
        );
        effects.rebind(device, &params_buf, &index_buf, &pool_buf, &palette_buf, &scene_depth_view);
        let mut reflect = Reflect::new(device, &trace_mod);
        reflect.bind(device, &params_buf, &index_buf, &pool_buf, &palette_buf, &hdr_view, &scene_depth_view, internal_size);
        let initial = (grid.groups.len() * 4 + grid.pool.len() * 4) as u64;
        Self {
            timer: GpuTimer::new(device, queue),
            ui_pass: ui::UiPass::new(device, queue, surface_format),
            trace_pipeline,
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
            pool_buf,
            pool_capacity_words,
            palette_buf,
            palette,
            look,
            hdr_tex,
            hdr_view,
            reflect,
            scene_depth_view,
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
        scene_depth: &wgpu::TextureView,
        ripples: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        look: &LookRes,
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
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(ripples) },
                wgpu::BindGroupEntry { binding: 18, resource: look.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&look.lut_view) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(&look.sampler) },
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
        let l = looks::compile(src, &material_keys(), voxel_core::res()).map_err(|e| e.to_string())?;
        let src = trace_source(&l);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("trace"), source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace pl"),
            bind_group_layouts: &[&self.trace_bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trace"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("shader: {e}"));
        }
        self.trace_pipeline = pipeline;
        let count = l.count;
        self.look.current = l;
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
            &self.scene_depth_view,
            &self.ripples.a_view,
            &self.sampler,
            &self.look,
        );
        self.trace_bg = t;
        self.blit_bg = b;
        self.effects.rebind(device, &self.params_buf, &self.index_buf, &self.pool_buf, &self.palette_buf, &self.scene_depth_view);
        self.reflect.bind(
            device,
            &self.params_buf,
            &self.index_buf,
            &self.pool_buf,
            &self.palette_buf,
            &self.hdr_view,
            &self.scene_depth_view,
            self.internal_size,
        );
        self.taa = Taa::new(device, self.output_size, &self.hdr_view, &self.scene_depth_view, &self.sampler, &self.blit_bgl);
        self.bloom.bind(device, self.output_size, &self.hdr_view, &self.taa.resolved_view, &self.sampler);
    }

    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        self.output_size = (size.0.max(1), size.1.max(1));
        self.internal_size = (((size.0 as f32) * self.render_scale).max(1.0) as u32, ((size.1 as f32) * self.render_scale).max(1.0) as u32);
        (self.hdr_tex, self.hdr_view) = make_hdr(device, self.internal_size.0, self.internal_size.1);
        self.scene_depth_view = make_scene_depth(device, self.internal_size);
        self.zbuf_view = make_zbuf(device, self.internal_size);
        self.rebind(device);
    }

    /// Upload only what changed (P03-T03). Grows the pool if needed.
    pub fn apply_upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload) {
        let mut bytes = 0u64;
        if !up.index_entries.is_empty() || !up.pool_ranges.is_empty() {
            self.effects.terrain_changed();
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
        // Body volumes: rewrite the body region after the world index (grow if needed).
        if up.bodies_changed {
            let need = grid.groups.len() + grid.body_index.len();
            if need > self.index_capacity {
                self.index_capacity = need * 3 / 2;
                self.index_buf = index_buffer(device, self.index_capacity);
                queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(&grid.groups));
                bytes += grid.groups.len() as u64 * 4;
                self.rebind(device);
            }
            if !grid.body_index.is_empty() {
                queue.write_buffer(&self.index_buf, grid.groups.len() as u64 * 4, bytemuck::cast_slice(&grid.body_index));
                bytes += grid.body_index.len() as u64 * 4;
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

    /// Upload this frame's body poses (same order as `grid.body_slots`).
    /// `poses` are (origin, rotation) in global cell units.
    pub fn set_body_poses(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) {
        let n = grid.body_slots.len().min(poses.len());
        let data = with_bvh(&gpu_bodies(grid, &poses[..n]));
        if data.len() > self.body_capacity {
            self.body_capacity = data.len().next_power_of_two();
            self.body_buf = body_buffer(device, self.body_capacity);
            self.rebind(device);
        }
        if !data.is_empty() {
            queue.write_buffer(&self.body_buf, 0, bytemuck::cast_slice(&data));
        }
        self.body_count = n as u32;
    }

    /// New particles for the next frame (global cell units, see
    /// `voxel_core::effects`).
    pub fn emit(&mut self, emitters: &[voxel_core::effects::Emitter]) {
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
        self.reflect.map_last = None;
    }

    /// Advance the surface ripples by `dt` seconds around `center` (global
    /// cells, usually the camera) and add `impacts` (global cells: x, z,
    /// radius, strength; a positive strength pushes the surface down).
    pub fn update_ripples(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, center: Vec3, dt: f32, impacts: &[[f32; 4]]) {
        let rp = &mut self.ripples;
        rp.acc = (rp.acc + dt * RIPPLE_HZ).min(3.0);
        let steps = rp.acc.floor() as u32;
        if steps == 0 {
            return;
        }
        rp.acc -= steps as f32;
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
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ripples") });
            let p = RippleParams { origin, prev_origin: rp.origin, count: if k == 0 { imp.len() as u32 } else { 0 }, c2: 0.2, damp: 0.993, n: RIPPLE_N };
            queue.write_buffer(&rp.params, 0, bytemuck::bytes_of(&p));
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ripple step"), timestamp_writes: None });
                cp.set_pipeline(&rp.pipeline);
                cp.set_bind_group(0, &rp.bg, &[]);
                cp.dispatch_workgroups((RIPPLE_N as u32).div_ceil(8), (RIPPLE_N as u32).div_ceil(8), 1);
            }
            enc.copy_texture_to_texture(rp.b.as_image_copy(), rp.a.as_image_copy(), ripple_extent());
            queue.submit(Some(enc.finish()));
            rp.origin = origin;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, cam: &Camera, aspect: f32, s: &FrameSettings, frame: u32) {
        let (f, r, u) = cam.basis();
        let o = cam.pos - self.grid_origin_cells.as_vec3();
        let taa_on = s.taa && s.debug_mode == 0;
        // upscaling needs more sample positions per traced pixel
        let cycle = if self.internal_size == self.output_size { 8 } else { 16 };
        let (jx, jy) = if taa_on { taa_jitter(frame, cycle) } else { (0.0, 0.0) };
        let rows: CamRows = [[o.x, o.y, o.z, (cam.fov_y * 0.5).tan()], [f.x, f.y, f.z, aspect], [r.x, r.y, r.z, 0.0], [u.x, u.y, u.z, 0.0]];
        let (sel, sel_n) = match s.selected {
            Some((c, n)) => {
                let l = c - self.grid_origin_cells;
                ([l.x, l.y, l.z, 1], [n.x, n.y, n.z, s.brush_radius])
            }
            None => ([0; 4], [0, 0, 0, s.brush_radius]),
        };
        let p = Params {
            cam_pos: [o.x, o.y, o.z, (cam.fov_y * 0.5).tan()],
            cam_fwd: [f.x, f.y, f.z, aspect],
            cam_right: [r.x, r.y, r.z, 0.0],
            cam_up: [u.x, u.y, u.z, 0.0],
            sun_dir: [s.sun_dir.x, s.sun_dir.y, s.sun_dir.z, s.time],
            grid_dims: [self.grid_dims.x, self.grid_dims.y, self.grid_dims.z, s.max_steps],
            misc: [s.debug_mode, s.shadows as i32, s.ao as i32, self.body_count as i32],
            selected: sel,
            sel_normal: sel_n,
            resolution: [self.internal_size.0, self.internal_size.1, frame, voxel_core::res() as u32],
            ripple: [self.ripples.origin[0] as f32, self.ripples.origin[1] as f32, ripple_texel(), RIPPLE_N as f32],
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
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&p));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        let fx_on = s.debug_mode == 0;
        {
            // timed with the water reflections that follow it (in the shaded view)
            let ts = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: if fx_on { None } else { Some(1) },
            });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("trace"), timestamp_writes: ts });
            cp.set_pipeline(&self.trace_pipeline);
            cp.set_bind_group(0, &self.trace_bg, &[]);
            cp.dispatch_workgroups(self.internal_size.0.div_ceil(8), self.internal_size.1.div_ceil(8), 1);
        }
        if fx_on {
            let ts = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(1),
            });
            self.reflect.run(&mut enc, queue, &self.hdr_tex, s.shafts.then_some((s.sun_dir, o)), ts);
        }
        if fx_on {
            // the effects pass is timed from the start of their simulation to the end of their drawing
            let ts = self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: None,
            });
            self.fx_clock = s.time;
            self.effects.simulate(queue, &mut enc, o, s.dt, s.time, frame, s.grass, ts);
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.zbuf_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(3),
                }),
                occlusion_query_set: None,
            });
            self.effects.draw(&mut rp, s.grass);
        }
        if taa_on {
            let valid = self.taa.prev.is_some();
            let tp = TaaParams { cur: rows, prev: self.taa.prev.unwrap_or(rows), jitter: [jx, jy, TAA_BLEND, if valid { 1.0 } else { 0.0 }] };
            queue.write_buffer(&self.taa.params, 0, bytemuck::bytes_of(&tp));
            {
                let mut cp =
                    enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("taa"), timestamp_writes: self.timer.as_ref().map(|t| t.compute(2)) });
                cp.set_pipeline(&self.taa.pipeline);
                cp.set_bind_group(0, &self.taa.bg, &[]);
                cp.dispatch_workgroups(self.taa.extent.width.div_ceil(8), self.taa.extent.height.div_ceil(8), 1);
            }
            enc.copy_texture_to_texture(self.taa.resolved.as_image_copy(), self.taa.history.as_image_copy(), self.taa.extent);
            self.taa.prev = Some(rows);
        } else {
            self.taa.prev = None;
        }
        let bloom_on = s.bloom && s.debug_mode == 0;
        self.bloom.set_strength(queue, if bloom_on { bloom::BLOOM_STRENGTH } else { 0.0 });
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
            self.bloom.run(&mut cp, taa_on);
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
            rp.set_bind_group(0, if taa_on { &self.taa.blit_bg } else { &self.blit_bg }, &[]);
            rp.set_bind_group(1, self.bloom.out_bg.as_ref(), &[]);
            rp.draw(0..3, 0..1);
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
        if let Some(t) = &mut self.timer {
            t.ran = [true, particles_ran, taa_on, true];
            enc.resolve_query_set(&t.set, 0..(TIMER_PASSES * 2) as u32, &t.resolve, 0);
            enc.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, (TIMER_PASSES * 16) as u64);
        }
        queue.submit(Some(enc.finish()));
    }

    /// Draw on-screen text and panels over the frame just rendered into
    /// `target` (call after [`Renderer::render`]).
    pub fn draw_ui(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, ui: &ui::Ui) {
        self.ui_pass.draw(device, queue, target, self.output_size, ui);
    }

    /// GPU time per pass of the last rendered frame. Blocks until the GPU has
    /// finished it (meant for benchmarks); None without timestamp support.
    pub fn pass_times(&self, device: &wgpu::Device) -> Option<PassTimes> {
        let t = self.timer.as_ref()?;
        let slice = t.read.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        t.read.unmap();
        let ms = |i: usize| if t.ran[i] { ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f64 * t.period_ns as f64 / 1e6 } else { 0.0 };
        Some(PassTimes { trace: ms(0), particles: ms(1), taa: ms(2), blit: ms(3) })
    }
}

/// Temporal anti-aliasing state: the resolved frame, last frame's result and
/// last frame's camera (see taa.wgsl). Rebuilt on resize (history dropped).
struct Taa {
    pipeline: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    resolved: wgpu::Texture,
    resolved_view: wgpu::TextureView,
    history: wgpu::Texture,
    extent: wgpu::Extent3d,
    prev: Option<CamRows>,
}

impl Taa {
    fn new(
        device: &wgpu::Device,
        size: (u32, u32),
        hdr: &wgpu::TextureView,
        scene_depth: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        blit_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let extent = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        let tex = |label, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage,
                view_formats: &[],
            })
        };
        use wgpu::TextureUsages as U;
        let resolved = tex("taa resolved", U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_SRC);
        let history = tex("taa history", U::TEXTURE_BINDING | U::COPY_DST);
        let resolved_view = resolved.create_view(&Default::default());
        let history_view = history.create_view(&Default::default());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("taa"), source: wgpu::ShaderSource::Wgsl(TAA_WGSL.into()) });
        let tex_entry = |binding, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_entry(1, true),
                tex_entry(2, false),
                tex_entry(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa params"),
            size: std::mem::size_of::<TaaParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("taa bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(scene_depth) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&history_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&resolved_view) },
            ],
        });
        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit taa bg"),
            layout: blit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolved_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        let pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("taa pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("taa"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, bg, blit_bg, params, resolved, resolved_view, history, extent, prev: None }
    }
}

/// Ripple texel edge in cells (5 cm).
fn ripple_texel() -> f32 {
    voxel_core::res() as f32 * 0.5
}

fn ripple_extent() -> wgpu::Extent3d {
    wgpu::Extent3d { width: RIPPLE_N as u32, height: RIPPLE_N as u32, depth_or_array_layers: 1 }
}

impl Ripples {
    fn new(device: &wgpu::Device) -> Self {
        let tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: ripple_extent(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: RIPPLE_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let (a, b) = (tex("ripples a"), tex("ripples b"));
        let a_view = a.create_view(&Default::default());
        let b_view = b.create_view(&Default::default());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ripple"), source: wgpu::ShaderSource::Wgsl(RIPPLE_WGSL.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ripple bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RIPPLE_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                storage_entry(3),
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ripple params"),
            size: std::mem::size_of::<RippleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let impacts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ripple impacts"),
            size: (MAX_IMPACTS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ripple bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&a_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&b_view) },
                wgpu::BindGroupEntry { binding: 3, resource: impacts.as_entire_binding() },
            ],
        });
        let pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ripple pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ripple"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("ripple_step"),
            compilation_options: Default::default(),
            cache: None,
        });
        // a far-away start origin: the first step clears the whole window
        Self { pipeline, bg, params, impacts, a, b, a_view, origin: [i32::MIN / 4, i32::MIN / 4], acc: 0.0 }
    }
}

#[cfg(test)]
mod tests {
    /// The WGSL must parse and validate (no GPU needed).
    #[test]
    fn shaders_validate() {
        let looks = super::looks::compile(super::looks::DEFAULT_LOOKS, &super::material_keys(), 4).unwrap();
        let trace = super::trace_source(&looks);
        for (name, src) in [
            ("trace", trace.as_str()),
            ("blit", super::BLIT_WGSL),
            ("particles", super::PARTICLES_WGSL),
            ("ripple", super::RIPPLE_WGSL),
            ("taa", super::TAA_WGSL),
            ("bloom", super::bloom::BLOOM_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
