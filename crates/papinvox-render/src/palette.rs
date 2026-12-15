//! Materials on the GPU: the palette of catalog colours and flags, and the
//! appearance recipes compiled into the trace shader.

use super::*;

/// Inputs of the appearance recipes on the GPU.
pub(crate) struct LookRes {
    pub(crate) params: wgpu::Buffer,
    pub(crate) noise_view: wgpu::TextureView,
    pub(crate) lut: wgpu::Texture,
    pub(crate) lut_view: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
    /// Recipes on (off = catalog colours, for comparisons).
    pub(crate) enabled: bool,
    /// The compiled recipes in use.
    pub(crate) current: looks::Looks,
    /// Depths of recipe reliefs the trace has worked out (trace.wgsl
    /// `relief_cache`).
    pub(crate) relief_cache: wgpu::Buffer,
    /// Counts the recipe sets, so that cached depths of old ones never show.
    pub(crate) generation: u32,
}

/// Entries of the relief cache (4 B each): about two for every pixel of a
/// 1280x720 picture, so few of the cells in view share one. A power of two.
const RELIEF_CACHE: u64 = 1 << 21;

/// Material flags in the palette's w (see trace.wgsl, effects.wgsl).
pub(crate) const MAT_FLAG_LOOK: u32 = 1;
pub(crate) const MAT_FLAG_FOLIAGE: u32 = 2;
pub(crate) const MAT_FLAG_EMIT: u32 = 4;
const MAT_FLAG_JOINERY: u32 = 8;
const MAT_FLAG_TIMBER: u32 = 16;

/// 256 entries of colour (linear) and flags, then 256 of the light each
/// material gives off (trace.wgsl `palette[256 + id]`).
pub(crate) fn base_palette() -> Vec<[f32; 4]> {
    let mut pal: Vec<[f32; 4]> = vec![[1.0, 0.0, 1.0, 0.0]; 256];
    pal.resize(512, [0.0; 4]);
    for m in catalog() {
        // catalog colours are authored in sRGB; shading happens in linear space
        let lin = |c: f32| c.powf(2.2);
        let flags = if m.foliage { MAT_FLAG_FOLIAGE } else { 0 } | if m.emits() { MAT_FLAG_EMIT } else { 0 };
        use papinvox_core::material::ids::{BEAM_X, BEAM_Z, BRICK, PLANKS, POST};
        let flags = flags
            | match m.id {
                PLANKS | POST | BEAM_X | BEAM_Z => MAT_FLAG_JOINERY | MAT_FLAG_TIMBER,
                BRICK => MAT_FLAG_JOINERY,
                _ => 0,
            };
        pal[m.id as usize] = [lin(m.color[0]), lin(m.color[1]), lin(m.color[2]), flags as f32];
        pal[256 + m.id as usize] = [m.light[0], m.light[1], m.light[2], 0.0];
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
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, current: looks::Looks) -> Self {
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
            relief_cache: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relief cache"),
                size: RELIEF_CACHE * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            generation: 0,
        };
        r.write_lut(queue);
        r
    }

    pub(crate) fn write_lut(&self, queue: &wgpu::Queue) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.lut, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&self.current.lut),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(looks::LUT_WIDTH as u32 * 4), rows_per_image: None },
            wgpu::Extent3d { width: looks::LUT_WIDTH as u32, height: looks::LUT_ROWS as u32, depth_or_array_layers: 1 },
        );
    }

    pub(crate) fn write_params(&self, queue: &wgpu::Queue, origin: IVec3) {
        let v: [i32; 8] = [origin.x, origin.y, origin.z, 0, self.enabled as i32, (self.generation & 0x1FFF) as i32, 0, 0];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&v));
    }

    /// The palette with the recipe flag of the current recipes.
    pub(crate) fn palette(&self, base: &[[f32; 4]]) -> Vec<[f32; 4]> {
        base.iter()
            .enumerate()
            .map(|(i, p)| {
                let look = self.current.has_look.get(i).copied().unwrap_or(false);
                [p[0], p[1], p[2], ((p[3] as u32 & !MAT_FLAG_LOOK) | if look { MAT_FLAG_LOOK } else { 0 }) as f32]
            })
            .collect()
    }
}
