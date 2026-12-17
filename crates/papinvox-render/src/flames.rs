//! Drawing flames (flames.wgsl): one box a flame, marched through voxel by
//! voxel, over the traced image among the particles. What burns where comes
//! from the same scan that finds the lights (`papinvox_core::lights`).

use super::*;
use papinvox_core::lights::Flame;

/// Most flames drawn at once, the nearest.
pub const MAX_FLAMES: usize = 192;
/// Flames are drawn this far from the eye, metres (their light goes on).
const FLAME_RANGE_M: f32 = 160.0;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GpuFlame {
    a: [f32; 4],
    b: [f32; 4],
}

impl GpuFlame {
    fn of(f: &Flame) -> Self {
        Self { a: ((f.lo + f.hi) * 0.5).extend(f.height).to_array(), b: ((f.hi - f.lo) * 0.5).extend(f.beat).to_array() }
    }
}

/// The flames to draw for an eye at `eye` looking along `forward`: those in
/// range and not behind it, farthest first (they blend over each other).
fn in_view(flames: &[Flame], eye: Vec3, forward: Vec3, cells_per_metre: f32) -> Vec<GpuFlame> {
    let mut near: Vec<(f32, &Flame)> = flames
        .iter()
        .filter_map(|f| {
            let v = (f.lo + f.hi) * 0.5 - eye;
            let size = (f.hi - f.lo).max_element() + 2.0 * f.height;
            let d = v.length();
            (d < FLAME_RANGE_M * cells_per_metre && v.dot(forward) > -size).then_some((d, f))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(MAX_FLAMES);
    near.iter().rev().map(|(_, f)| GpuFlame::of(f)).collect()
}

pub(crate) struct Flames {
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    buf: wgpu::Buffer,
    count: u32,
}

impl Flames {
    pub(crate) fn new(device: &wgpu::Device, effects: &wgpu::BindGroupLayout, look: &LookRes) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flames"), source: wgpu::ShaderSource::Wgsl(FLAMES_WGSL.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flames bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ..storage_entry(0) },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flames pl"),
            bind_group_layouts: &[effects, &bgl],
            push_constant_ranges: &[],
        });
        let over =
            wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flames"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_flame"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_flame"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    // (alpha: how far the temporal blend may hold on to
                    // the last frames here; fire changes too fast for it)
                    blend: Some(wgpu::BlendState { color: over, alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, ..over } }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ZBUF_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Greater,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let buf = light_buffer(device, "flames", MAX_FLAMES * std::mem::size_of::<GpuFlame>());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flames bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&look.sampler) },
            ],
        });
        Self { pipeline, bg, buf, count: 0 }
    }

    /// Choose this frame's flames (grid-local cells, as `eye`).
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, flames: &[Flame], eye: Vec3, forward: Vec3) {
        let list = in_view(flames, eye, forward, 10.0 * papinvox_core::res() as f32);
        self.count = list.len() as u32;
        if !list.is_empty() {
            queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&list));
        }
    }

    /// Draw them; the particles' bind group is set already.
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>) {
        if self.count > 0 {
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(1, &self.bg, &[]);
            rp.draw(0..36, 0..self.count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_flames_in_front_are_drawn_farthest_first() {
        let flame = |x: f32| Flame { lo: Vec3::new(x, 0.0, 0.0), hi: Vec3::new(x + 2.0, 2.0, 2.0), height: 10.0, radiance: Vec3::ONE, cells: 8, beat: 0.0 };
        let all: Vec<Flame> = (-50..400).map(|i| flame(i as f32 * 40.0)).collect();
        let list = in_view(&all, Vec3::ZERO, Vec3::X, 40.0);
        assert_eq!(list.len(), MAX_FLAMES - 32, "160 m at one a metre, and the one behind that still reaches over");
        assert!(list.windows(2).all(|w| w[0].a[0] >= w[1].a[0]));
        assert!(list.iter().all(|f| f.a[0] > -40.0));
        assert!(in_view(&all, Vec3::ZERO, Vec3::X, 80.0).len() == MAX_FLAMES);
    }
}
