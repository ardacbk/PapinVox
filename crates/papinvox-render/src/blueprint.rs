//! A single depth-tested construction ghost. The shader intersects the
//! actual pieces, so a window stays open and overlapping faces don't
//! become opaque. The pass only runs while aiming a building part.
use super::*;
use glam::Vec2;
use papinvox_core::world::MaterialId;

const BOXES: usize = 64;
/// Use the same compiled recipes, noise, palette and world coordinates as
/// a placed block. The preview and simulation never share a render pass.
pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/blueprint.wgsl"))
}

/// A placement preview in camera-relative cells. Construct one each
/// frame from the same half-open boxes used to make the final stamp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Blueprint {
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    rect: [f32; 4],
    params: [u32; 4],
    boxes: [[[f32; 4]; 2]; BOXES],
}

impl Blueprint {
    /// Maximum boxes in a single module or a multi-part placement.
    pub const MAX_BOXES: usize = BOXES;

    /// Mark the selected part with amber hatching for removal.
    pub fn removal(mut self) -> Self {
        self.params[3] = 1;
        self
    }

    /// At most sixty-four boxes, with lower and upper corners in world cells.
    /// A blocked plan uses a red outline. An empty or offscreen plan needs
    /// no draw call.
    pub fn project(camera: &Camera, size: (u32, u32), blocked: bool, boxes: impl IntoIterator<Item = (IVec3, IVec3, MaterialId)>) -> Option<Self> {
        let (forward, right, up) = camera.basis();
        let screen = Vec2::new(size.0 as f32, size.1 as f32);
        let focus = screen.y * 0.5 / (0.5 * camera.fov_y).tan();
        let mut data =
            Self { forward: forward.extend(focus).to_array(), right: right.extend(screen.x).to_array(), up: up.extend(screen.y).to_array(), ..Self::zeroed() };
        let mut min = screen;
        let mut max = Vec2::ZERO;
        let mut count = 0;
        for (lo, hi, id) in boxes {
            if count == BOXES || lo.cmpge(hi).any() {
                return None;
            }
            let a = lo.as_vec3() - camera.pos;
            let b = hi.as_vec3() - camera.pos;
            data.boxes[count] = [a.extend(id as f32).to_array(), b.extend(0.).to_array()];
            count += 1;
            for i in 0..8 {
                let d = a + (b - a) * IVec3::new(i & 1, i >> 1 & 1, i >> 2).as_vec3();
                let depth = d.dot(forward);
                if depth < 0.1 {
                    // A corner behind the eye can project anywhere.
                    (min, max) = (Vec2::ZERO, screen);
                    break;
                }
                let screen_pos = screen * 0.5 + Vec2::new(d.dot(right), -d.dot(up)) * (focus / depth);
                min = min.min(screen_pos);
                max = max.max(screen_pos);
            }
        }
        let (min, max) = (min.max(Vec2::ZERO), max.min(screen));
        if count == 0 || min.cmpge(max).any() {
            return None;
        }
        data.rect = [min.x, min.y, max.x, max.y];
        let floor = data.boxes[..count].iter().map(|b| b[0][1]).fold(f32::INFINITY, f32::min);
        for b in &mut data.boxes[..count] {
            b[1][3] = b[0][1] - floor;
        }
        data.params = [count as u32, u32::from(blocked), papinvox_core::res() as u32, 0];
        Some(data)
    }
}

pub(crate) struct BlueprintPass {
    pub(crate) pipeline: wgpu::RenderPipeline,
    format: wgpu::TextureFormat,
    data: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl BlueprintPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        module: &wgpu::ShaderModule,
        depth: &wgpu::TextureView,
        params: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        look: &LookRes,
    ) -> Self {
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blueprint boxes"),
            size: std::mem::size_of::<Blueprint>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let buffer = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let texture = |binding, view_dimension, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blueprint"),
            entries: &[
                buffer(0),
                wgpu::BindGroupLayoutEntry { visibility: fragment, ..storage_entry(3) },
                wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ..buffer(10) },
                texture(16, wgpu::TextureViewDimension::D2, false),
                buffer(18),
                texture(19, wgpu::TextureViewDimension::D3, true),
                texture(20, wgpu::TextureViewDimension::D2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let group = Self::bind(device, &layout, &data, depth, params, palette, look);
        let pipeline = Self::compile(device, format, &layout, module);
        Self { pipeline, format, data, group }
    }

    fn compile(device: &wgpu::Device, format: wgpu::TextureFormat, layout: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule) -> wgpu::RenderPipeline {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blueprint"),
            bind_group_layouts: &[layout],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blueprint"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module, entry_point: Some("vs_plan"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_plan"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        })
    }

    pub(crate) fn recompile(&self, device: &wgpu::Device, module: &wgpu::ShaderModule) -> wgpu::RenderPipeline {
        Self::compile(device, self.format, &self.pipeline.get_bind_group_layout(0), module)
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        data: &wgpu::Buffer,
        depth: &wgpu::TextureView,
        params: &wgpu::Buffer,
        palette: &wgpu::Buffer,
        look: &LookRes,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blueprint"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: data.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 18, resource: look.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&look.lut_view) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::Sampler(&look.sampler) },
            ],
        })
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::TextureView, params: &wgpu::Buffer, palette: &wgpu::Buffer, look: &LookRes) {
        self.group = Self::bind(device, &self.pipeline.get_bind_group_layout(0), &self.data, depth, params, palette, look);
    }

    pub(crate) fn prepare(&self, queue: &wgpu::Queue, blueprint: &Blueprint) {
        queue.write_buffer(&self.data, 0, bytemuck::bytes_of(blueprint));
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_is_clipped_and_uses_the_actual_camera() {
        let camera = Camera::look_at(Vec3::ZERO, Vec3::Z, 90.);
        let box_at = |x| (IVec3::new(x, -2, 10), IVec3::new(x + 4, 2, 12), 3);
        let p = Blueprint::project(&camera, (800, 400), true, [box_at(-2)]).unwrap();
        assert_eq!(p.params[0..2], [1, 1]);
        assert!((p.rect[0] - 360.).abs() < 0.01 && (p.rect[3] - 240.).abs() < 0.01);
        assert!(Blueprint::project(&camera, (800, 400), false, [box_at(200)]).is_none());
        assert!(Blueprint::project(&camera, (800, 400), false, [box_at(0); BOXES + 1]).is_none());
    }
}
