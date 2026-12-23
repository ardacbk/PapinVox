//! The construction preview: the very voxels that will be placed, drawn
//! over the scene in its perspective and behind what is nearer. One pass
//! over the part of the screen they cover walks each ray through the
//! models; it only runs while something is shown.
use super::*;
use glam::Vec2;
use papinvox_core::prefab::Prefab;
use papinvox_core::world::{MaterialId, AIR, BRICK};
use std::sync::Arc;

/// Use the same compiled recipes, noise, palette and world coordinates as
/// a placed block.
pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/blueprint.wgsl"))
}

/// What a part of a [`Blueprint`] stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Tint {
    /// It will be placed.
    Placed = 0,
    /// It is there and will be cut out for what is placed.
    Cut = 1,
    /// It is there and will be taken away.
    Removed = 2,
}

#[derive(Clone, Debug)]
struct Part {
    lo: IVec3,
    size: IVec3,
    /// Index of its model, or the material of a plain box.
    of: Result<usize, MaterialId>,
    tint: Tint,
}

/// A placement preview, made anew each frame it is shown
/// ([`ui::Ui::blueprint`]). Its models go to the GPU when they change, so
/// keep the [`Arc`]s of those shown again.
#[derive(Clone, Debug)]
pub struct Blueprint {
    camera: Camera,
    size: (u32, u32),
    blocked: bool,
    parts: Vec<Part>,
    models: Vec<Arc<Prefab>>,
}

impl Blueprint {
    /// An empty preview seen by `camera` on a screen of `size` pixels. A
    /// `blocked` one is red, and shows through what is in its way.
    pub fn new(camera: &Camera, size: (u32, u32), blocked: bool) -> Self {
        Self { camera: camera.clone(), size, blocked, parts: vec![], models: vec![] }
    }

    /// Show `model` with its lowest corner at the cell `at`.
    pub fn model(&mut self, model: &Arc<Prefab>, at: IVec3, tint: Tint) {
        let known = self.models.iter().position(|m| Arc::ptr_eq(m, model));
        let i = known.unwrap_or_else(|| {
            self.models.push(model.clone());
            self.models.len() - 1
        });
        self.parts.push(Part { lo: at, size: model.size, of: Ok(i), tint });
    }

    /// Show a box full of `material`, `hi` past its last cell.
    pub fn block(&mut self, lo: IVec3, hi: IVec3, material: MaterialId, tint: Tint) {
        self.parts.push(Part { lo, size: hi - lo, of: Err(material), tint });
    }

    /// The pixels it covers; None when it is empty or out of sight.
    fn covers(&self) -> Option<(Vec2, Vec2)> {
        let (forward, right, up) = self.camera.basis();
        let screen = Vec2::new(self.size.0 as f32, self.size.1 as f32);
        let (mut min, mut max) = (screen, Vec2::ZERO);
        for p in self.parts.iter().filter(|p| p.size.cmpgt(IVec3::ZERO).all()) {
            let a = p.lo.as_vec3() - self.camera.pos;
            for i in 0..8 {
                let d = a + (p.size * IVec3::new(i & 1, i >> 1 & 1, i >> 2)).as_vec3();
                let depth = d.dot(forward);
                if depth < 0.1 {
                    // a corner behind the eye can project anywhere
                    return Some((Vec2::ZERO, screen));
                }
                let at = screen * 0.5 + Vec2::new(d.dot(right), -d.dot(up)) * (self.focus() / depth);
                (min, max) = (min.min(at), max.max(at));
            }
        }
        let (min, max) = (min.max(Vec2::ZERO), max.min(screen));
        min.cmplt(max).all().then_some((min, max))
    }

    fn focus(&self) -> f32 {
        self.size.1 as f32 * 0.5 / (0.5 * self.camera.fov_y).tan()
    }

    fn view(&self, (min, max): (Vec2, Vec2)) -> View {
        let (forward, right, up) = self.camera.basis();
        View {
            forward: forward.extend(self.focus()).to_array(),
            right: right.extend(self.size.0 as f32).to_array(),
            up: up.extend(self.size.1 as f32).to_array(),
            rect: [min.x, min.y, max.x, max.y],
            params: [self.parts.len() as u32, u32::from(self.blocked), 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    rect: [f32; 4],
    params: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPart {
    /// Camera-relative cells.
    lo: [f32; 3],
    /// Where its brick table starts, or [`BOX`] and its material.
    of: u32,
    size: [i32; 3],
    tint: u32,
}

const BOX: u32 = 1 << 31;

/// The models one after the other: for each brick 0 (empty), [`BOX`] and
/// the material it is full of, or where its cells are, two to a word.
fn pack(models: &[Arc<Prefab>]) -> (Vec<u32>, Vec<u32>) {
    let (mut words, mut starts) = (vec![0], vec![]);
    for m in models {
        let n = (m.size + BRICK - 1) / BRICK;
        let table = words.len();
        starts.push(table as u32);
        words.resize(table + (n.x * n.y * n.z) as usize, 0);
        for i in 0..n.x * n.y * n.z {
            let o = IVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y)) * BRICK;
            let mut cells = [AIR; (BRICK * BRICK * BRICK) as usize];
            for (row, out) in cells.chunks_exact_mut(BRICK as usize).enumerate() {
                let p = o + IVec3::new(0, row as i32 % BRICK, row as i32 / BRICK);
                if p.y < m.size.y && p.z < m.size.z {
                    let start = (p.x + m.size.x * (p.y + m.size.y * p.z)) as usize;
                    let len = BRICK.min(m.size.x - p.x) as usize;
                    out[..len].copy_from_slice(&m.cells[start..start + len]);
                }
            }
            words[table + i as usize] = if cells.iter().all(|&c| c == cells[0]) {
                if cells[0] == AIR {
                    0
                } else {
                    BOX | u32::from(cells[0])
                }
            } else {
                let at = words.len() as u32;
                words.extend(cells.chunks_exact(2).map(|c| u32::from(c[0]) | u32::from(c[1]) << 16));
                at
            };
        }
    }
    (words, starts)
}

/// What is on the GPU: the models of the last preview and its parts.
struct Shown {
    models: Vec<Arc<Prefab>>,
    starts: Vec<u32>,
    parts: wgpu::Buffer,
    words: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub(crate) struct BlueprintPass {
    slots: Slots,
    layout: wgpu::BindGroupLayout,
    pub(crate) pipeline: wgpu::RenderPipeline,
    format: wgpu::TextureFormat,
    view: wgpu::Buffer,
    shown: Option<Shown>,
}

impl BlueprintPass {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat, module: &wgpu::ShaderModule) -> Self {
        let slots =
            Slots::new(device, "blueprint", wgpu::ShaderStages::VERTEX_FRAGMENT, &[PARAMS, PALETTE, DEPTH, LOOK_PARAMS, LOOK_NOISE, LOOK_LUT, LOOK_SAMPLER]);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let stored = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blueprint models"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, stored), entry(2, stored)],
        });
        let pipeline = Self::compile(device, format, &slots, &layout, module);
        Self { slots, layout, pipeline, format, view: uniform_buffer::<View>(device, "blueprint view"), shown: None }
    }

    fn compile(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        slots: &Slots,
        models: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blueprint"),
            layout: Some(&slots.pipeline_layout(device, &[models])),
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
        Self::compile(device, self.format, &self.slots, &self.layout, module)
    }

    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, bound)
    }

    /// Send what `b` shows. False when none of it is on the screen.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, b: &Blueprint) -> bool {
        let Some(rect) = b.covers() else { return false };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&b.view(rect)));
        let same = |s: &Shown| s.models.len() == b.models.len() && s.models.iter().zip(&b.models).all(|(a, b)| Arc::ptr_eq(a, b));
        let part = size_of::<GpuPart>();
        let old = self.shown.take();
        let keep = old.as_ref().is_some_and(&same);
        let shown = match old {
            Some(s) if keep && s.parts.size() as usize >= b.parts.len() * part => s,
            old => {
                let (words, starts, sent) = match old {
                    Some(s) if keep => (s.words, s.starts, None),
                    _ => {
                        let (packed, starts) = pack(&b.models);
                        (storage_buffer(device, "blueprint models", packed.len() * 4), starts, Some(packed))
                    }
                };
                if let Some(packed) = sent {
                    queue.write_buffer(&words, 0, bytemuck::cast_slice(&packed));
                }
                let parts = storage_buffer(device, "blueprint parts", b.parts.len().next_power_of_two() * part);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("blueprint models"),
                    layout: &self.layout,
                    entries: &[&self.view, &parts, &words]
                        .into_iter()
                        .enumerate()
                        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                        .collect::<Vec<_>>(),
                });
                Shown { models: b.models.clone(), starts, parts, words, group }
            }
        };
        let parts: Vec<GpuPart> = b
            .parts
            .iter()
            .map(|p| GpuPart {
                lo: (p.lo.as_vec3() - b.camera.pos).to_array(),
                of: p.of.map_or_else(|m| BOX | u32::from(m), |i| shown.starts[i]),
                size: p.size.to_array(),
                tint: p.tint as u32,
            })
            .collect();
        queue.write_buffer(&shown.parts, 0, bytemuck::cast_slice(&parts));
        self.shown = Some(shown);
        true
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        let Some(shown) = &self.shown else { return };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_bind_group(1, &shown.group, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preview_covers_what_the_camera_sees_of_it() {
        let camera = Camera::look_at(Vec3::ZERO, Vec3::Z, 90.);
        let at = |x| {
            let mut b = Blueprint::new(&camera, (800, 400), true);
            b.block(IVec3::new(x, -2, 10), IVec3::new(x + 4, 2, 12), 3, Tint::Placed);
            b.covers()
        };
        let (min, max) = at(-2).unwrap();
        assert!((min.x - 360.).abs() < 0.01 && (max.y - 240.).abs() < 0.01);
        assert!(at(200).is_none(), "out of sight");
        assert!(Blueprint::new(&camera, (800, 400), false).covers().is_none(), "empty");
    }

    #[test]
    fn models_are_packed_by_the_brick() {
        let mut p = Prefab::new(IVec3::new(20, 8, 8));
        p.fill_box(IVec3::ZERO, IVec3::splat(8), 5);
        p.set(IVec3::new(17, 3, 2), 7);
        let model = Arc::new(p);
        let (words, starts) = pack(&[model.clone(), model.clone()]);
        assert_eq!(starts[0], 1);
        let table = &words[1..4];
        assert_eq!(table[..2], [BOX | 5, 0]);
        let cell = 1 + 8 * (3 + 8 * 2);
        assert_eq!(words[table[2] as usize + cell / 2] >> (16 * (cell % 2)) & 0xFFFF, 7);
        assert_eq!(words.len(), 1 + 2 * (3 + 256));
        // a model shown twice is sent once
        let mut b = Blueprint::new(&Camera::look_at(Vec3::ZERO, Vec3::Z, 90.), (8, 8), false);
        b.model(&model, IVec3::ZERO, Tint::Placed);
        b.model(&model, IVec3::X * 20, Tint::Removed);
        assert_eq!((b.parts.len(), b.models.len()), (2, 1));
    }
}
