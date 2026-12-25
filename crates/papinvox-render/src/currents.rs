//! What the surface of the water does round the eye (`papinvox_core::water::
//! Chart`) as a texture, so a river is seen to run and falls to foam (see
//! `running` in trace.wgsl).

use super::*;
use papinvox_core::water::{Chart, ACROSS, FASTEST, SCALES};

/// What of a scale the texture holds.
#[derive(Clone, Copy, Default)]
struct Shown {
    version: u64,
    /// Where its squares lie, as in `Scale::place`.
    place: Option<(i32, [i32; 2])>,
}

/// Every scale of the chart, one over the other.
pub(crate) struct Currents {
    texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    shown: [Shown; SCALES.len()],
}

impl Currents {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("currents"),
            size: wgpu::Extent3d { width: ACROSS as u32, height: (ACROSS * SCALES.len() as i32) as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Snorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view, shown: Default::default() }
    }

    /// Show `chart`, as far as it changed.
    pub(crate) fn write(&mut self, queue: &wgpu::Queue, chart: &Chart) {
        for (k, scale) in chart.scales().iter().enumerate() {
            if scale.version() == self.shown[k].version {
                continue;
            }
            self.shown[k] = Shown { version: scale.version(), place: scale.place() };
            let across = ACROSS as u32;
            let mut to = self.texture.as_image_copy();
            to.origin.y = k as u32 * across;
            let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(across * 4), rows_per_image: None };
            queue.write_texture(to, bytemuck::cast_slice(scale.texels()), layout, wgpu::Extent3d { width: across, height: across, depth_or_array_layers: 1 });
        }
    }

    /// Where the scales lie, as the trace takes it (`Params::current`), for
    /// a grid that starts at `origin` (cells).
    pub(crate) fn places(&self, origin: IVec3) -> [[f32; 4]; SCALES.len()] {
        let cell = papinvox_core::RES;
        self.shown.map(|s| {
            s.place.map_or([0.0; 4], |(stride, [x, z])| {
                [(x * cell - origin.x) as f32, (z * cell - origin.z) as f32, (stride * cell) as f32, FASTEST / papinvox_core::VOXEL_M]
            })
        })
    }
}
