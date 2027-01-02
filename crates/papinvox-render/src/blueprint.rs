//! The construction preview: the very voxels that will be placed, drawn
//! over the scene in its perspective and behind what is nearer. One pass
//! over the part of the screen they cover walks each ray through the
//! models; it only runs while something is shown.
use super::*;
use glam::Vec2;
use papinvox_core::cast::Cast;
use papinvox_core::prefab::Prefab;
use papinvox_core::world::{MaterialId, AIR, BRICK};
use std::borrow::Cow;
use std::sync::Arc;

/// Use the same compiled recipes, noise, palette and world coordinates as
/// a placed block.
pub(crate) fn source(trace: &str) -> String {
    format!("{trace}\n{}", include_str!("shaders/blueprint.wgsl"))
}

/// What is nearer to the eye than this many cells is not looked at.
const NEAR: f32 = 0.1;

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

/// Cells to show, on the grid of their own lowest corner.
#[derive(Clone, Debug)]
enum Model {
    Box(Arc<Prefab>),
    /// What a cast fills, and what it only clears.
    Fills(Arc<Cast>),
    Cuts(Arc<Cast>),
    /// The same of a cast that was made ready before.
    Ready(Arc<Ghost>, bool),
}

impl Model {
    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Model::Box(a), Model::Box(b)) => Arc::ptr_eq(a, b),
            (Model::Fills(a), Model::Fills(b)) | (Model::Cuts(a), Model::Cuts(b)) => Arc::ptr_eq(a, b),
            (Model::Ready(a, cuts), Model::Ready(b, other)) => Arc::ptr_eq(a, b) && cuts == other,
            _ => false,
        }
    }

    /// It as it goes to the GPU.
    fn words(&self) -> Cow<'_, [u32]> {
        Cow::Owned(match self {
            Model::Box(p) => Packed::prefab(p).words,
            Model::Fills(c) => Packed::cast(c, false).words,
            Model::Cuts(c) => Packed::cast(c, true).words,
            Model::Ready(g, cuts) => return Cow::Borrowed(if *cuts { &g.cuts.words } else { &g.fills.words }),
        })
    }
}

/// A cast made ready to be shown ([`Blueprint::ghost`]). That goes over all
/// of its cells, which takes tens of milliseconds for a house: make it on
/// another thread, and a frame that shows it for the first time has nothing
/// to do but to send it.
#[derive(Debug)]
pub struct Ghost {
    lo: IVec3,
    size: IVec3,
    /// What it fills, and what it only clears.
    fills: Packed,
    cuts: Packed,
}

impl Ghost {
    pub fn of(cast: &Cast) -> Self {
        let (lo, hi) = cast.bounds();
        Self { lo, size: hi - lo, fills: Packed::cast(cast, false), cuts: Packed::cast(cast, true) }
    }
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
    models: Vec<Model>,
}

impl Blueprint {
    /// An empty preview seen by `camera` on a screen of `size` pixels. A
    /// `blocked` one is red, and shows through what is in its way.
    pub fn new(camera: &Camera, size: (u32, u32), blocked: bool) -> Self {
        Self { camera: camera.clone(), size, blocked, parts: vec![], models: vec![] }
    }

    /// Show `model` with its lowest corner at the cell `at`.
    pub fn model(&mut self, model: &Arc<Prefab>, at: IVec3, tint: Tint) {
        self.show(Model::Box(model.clone()), at, model.size, tint);
    }

    /// Show a cast that was made ready before, in its place: what it fills,
    /// and what it only clears.
    pub fn ghost(&mut self, ghost: &Arc<Ghost>, fills: Tint, cuts: Tint) {
        self.show(Model::Ready(ghost.clone(), false), ghost.lo, ghost.size, fills);
        self.show(Model::Ready(ghost.clone(), true), ghost.lo, ghost.size, cuts);
    }

    /// Show what `cast` fills, in its place. (For a large one that changes
    /// while it is shown see [`Ghost`].)
    pub fn cast(&mut self, cast: &Arc<Cast>, tint: Tint) {
        let (lo, hi) = cast.bounds();
        self.show(Model::Fills(cast.clone()), lo, hi - lo, tint);
    }

    /// Show the cells `cast` only clears.
    pub fn cuts(&mut self, cast: &Arc<Cast>, tint: Tint) {
        let (lo, hi) = cast.bounds();
        self.show(Model::Cuts(cast.clone()), lo, hi - lo, tint);
    }

    fn show(&mut self, model: Model, lo: IVec3, size: IVec3, tint: Tint) {
        if size.cmple(IVec3::ZERO).any() {
            return;
        }
        let known = self.models.iter().position(|m| m.is(&model));
        let i = known.unwrap_or_else(|| {
            self.models.push(model);
            self.models.len() - 1
        });
        self.parts.push(Part { lo, size, of: Ok(i), tint });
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
            // its corners in view space: right, down and depth
            let corners: [Vec3; 8] = std::array::from_fn(|i| {
                let d = a + (p.size * IVec3::new(i as i32 & 1, i as i32 >> 1 & 1, i as i32 >> 2)).as_vec3();
                Vec3::new(d.dot(right), -d.dot(up), d.dot(forward))
            });
            let mut take = |d: Vec3| {
                let at = screen * 0.5 + d.truncate() * (self.focus() / d.z);
                (min, max) = (min.min(at), max.max(at));
            };
            for (i, &c) in corners.iter().enumerate() {
                if c.z >= NEAR {
                    take(c);
                }
                // an edge that goes behind the eye is cut off before it
                for other in [i | 1, i | 2, i | 4].into_iter().filter(|&o| o != i).map(|o| corners[o]) {
                    if (c.z < NEAR) != (other.z < NEAR) {
                        take(c.lerp(other, (NEAR - c.z) / (other.z - c.z)).with_z(NEAR));
                    }
                }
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
    /// Where its model starts, or [`BOX`] and its material.
    of: u32,
    size: [i32; 3],
    tint: u32,
}

const BOX: u32 = 1 << 31;

/// Bricks along an edge of a region, and in it.
const REGION: i32 = 8;
const IN_REGION: usize = (REGION * REGION * REGION) as usize;

/// A model. It begins with a table of its regions: 0 (empty) or where the
/// table of its bricks is. There, for each brick, 0 (empty), [`BOX`] and the
/// material it is full of, or where its cells are, two to a word. All places
/// are counted from its own beginning, so that it can be sent to anywhere.
#[derive(Debug)]
struct Packed {
    words: Vec<u32>,
    /// How many regions it has each way.
    regions: IVec3,
}

impl Packed {
    fn new(size: IVec3) -> Self {
        let regions = (size + BRICK * REGION - 1) / (BRICK * REGION);
        Self { words: vec![0; (regions.x * regions.y * regions.z) as usize], regions }
    }

    fn prefab(p: &Prefab) -> Self {
        let mut out = Self::new(p.size);
        let n = (p.size + BRICK - 1) / BRICK;
        for i in 0..n.x * n.y * n.z {
            let b = IVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y));
            let brick = out.brick(&box_brick(p, b * BRICK));
            out.put(b, brick);
        }
        out
    }

    /// What a cast fills, or with `cuts` what it only clears.
    fn cast(c: &Cast, cuts: bool) -> Self {
        let (lo, hi) = c.bounds();
        let mut out = Self::new(hi - lo);
        let word = |f: &papinvox_core::cast::Form| {
            let mut stock = f.stock();
            if cuts {
                // (what is taken away shows no material)
                stock.cells = std::array::from_fn(|i| (f.cut[i / 64] >> (i % 64) & 1) as MaterialId);
            }
            out.brick(&stock.cells)
        };
        let forms: Vec<u32> = c.forms().iter().map(word).collect();
        for &(b, form) in c.parts() {
            out.put(b - lo / BRICK, forms[form as usize]);
        }
        out
    }

    /// The word for a brick of these cells.
    fn brick(&mut self, cells: &[MaterialId; BRICK_CELLS]) -> u32 {
        if cells.iter().all(|&c| c == cells[0]) {
            return if cells[0] == AIR { 0 } else { BOX | u32::from(cells[0]) };
        }
        let at = self.words.len() as u32;
        self.words.extend(cells.chunks_exact(2).map(|c| u32::from(c[0]) | u32::from(c[1]) << 16));
        at
    }

    fn put(&mut self, b: IVec3, brick: u32) {
        if brick == 0 {
            return;
        }
        let (r, l, n) = (b / REGION, b % REGION, self.regions);
        let region = (r.x + n.x * (r.y + n.y * r.z)) as usize;
        if self.words[region] == 0 {
            self.words[region] = self.words.len() as u32;
            self.words.resize(self.words.len() + IN_REGION, 0);
        }
        let slot = self.words[region] as usize + (l.x + REGION * (l.y + REGION * l.z)) as usize;
        self.words[slot] = brick;
    }
}

const BRICK_CELLS: usize = (BRICK * BRICK * BRICK) as usize;

/// The cells of a prefab in the brick whose lowest is `o`.
fn box_brick(m: &Prefab, o: IVec3) -> [MaterialId; BRICK_CELLS] {
    let mut cells = [AIR; BRICK_CELLS];
    for (row, out) in cells.chunks_exact_mut(BRICK as usize).enumerate() {
        let p = o + IVec3::new(0, row as i32 % BRICK, row as i32 / BRICK);
        if p.y < m.size.y && p.z < m.size.z {
            let start = (p.x + m.size.x * (p.y + m.size.y * p.z)) as usize;
            let len = BRICK.min(m.size.x - p.x) as usize;
            out[..len].copy_from_slice(&m.cells[start..start + len]);
        }
    }
    cells
}

/// What is on the GPU: the models of the last preview and its parts.
struct Shown {
    models: Vec<Model>,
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
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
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
        let pipeline = Self::compile(device, format, &slots, &layout, module, cache);
        Self { slots, layout, pipeline, format, view: uniform_buffer::<View>(device, "blueprint view"), shown: None }
    }

    fn compile(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        slots: &Slots,
        models: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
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
            cache,
        })
    }

    pub(crate) fn recompile(&self, device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline {
        Self::compile(device, self.format, &self.slots, &self.layout, module, cache)
    }

    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, bound)
    }

    /// Send what `b` shows. False when none of it is on the screen.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, b: &Blueprint) -> bool {
        let Some(rect) = b.covers() else { return false };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&b.view(rect)));
        let same = |s: &Shown| s.models.len() == b.models.len() && s.models.iter().zip(&b.models).all(|(a, b)| a.is(b));
        let part = size_of::<GpuPart>();
        let old = self.shown.take();
        let keep = old.as_ref().is_some_and(&same);
        let shown = match old {
            Some(s) if keep && s.parts.size() as usize >= b.parts.len() * part => s,
            old => {
                let (words, starts) = match old {
                    Some(s) if keep => (s.words, s.starts),
                    old => {
                        let packed: Vec<Cow<[u32]>> = b.models.iter().map(Model::words).collect();
                        let (mut len, mut starts) = (0, vec![]);
                        for p in &packed {
                            starts.push(len as u32);
                            len += p.len();
                        }
                        // (one that follows the pointer changes with it)
                        let room = |b: &wgpu::Buffer| b.size() as usize >= len * 4;
                        let words = old.map(|s| s.words).filter(room);
                        let words = words.unwrap_or_else(|| storage_buffer(device, "blueprint models", len.next_power_of_two() * 4));
                        for (p, &start) in packed.iter().zip(&starts) {
                            queue.write_buffer(&words, u64::from(start) * 4, bytemuck::cast_slice(p));
                        }
                        (words, starts)
                    }
                };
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
        // boxes that go on behind the eye: beside it, and round it
        let beside = |x| {
            let mut b = Blueprint::new(&camera, (800, 400), true);
            b.block(IVec3::new(x, -2, -20), IVec3::new(x + 4, 2, 20), 3, Tint::Placed);
            b.covers()
        };
        let (min, max) = beside(3).unwrap();
        let (left, right) = (min.x > 400., max.x < 400.);
        assert!(left != right, "one side of the screen: {min} {max}");
        assert_eq!(beside(-2).unwrap(), (Vec2::ZERO, Vec2::new(800., 400.)));
        assert!(Blueprint::new(&camera, (800, 400), false).covers().is_none(), "empty");
    }

    /// The material at the cell `c` of a model, as the shader finds it.
    fn at(packed: &Packed, size: IVec3, c: IVec3) -> u32 {
        let n = (size + 63) / 64;
        let (r, b, l) = (c / 64, c / 8 % 8, c % 8);
        let region = packed.words[(r.x + n.x * (r.y + n.y * r.z)) as usize];
        if region == 0 {
            return 0;
        }
        let word = packed.words[region as usize + (b.x + 8 * (b.y + 8 * b.z)) as usize];
        if word == 0 || word & BOX != 0 {
            return word & 0xFFFF;
        }
        let cell = (l.x + 8 * (l.y + 8 * l.z)) as usize;
        packed.words[word as usize + cell / 2] >> (16 * (cell % 2)) & 0xFFFF
    }

    #[test]
    fn models_are_packed_by_the_brick() {
        let mut p = Prefab::new(IVec3::new(20, 8, 8));
        p.fill_box(IVec3::ZERO, IVec3::splat(8), 5);
        p.set(IVec3::new(17, 3, 2), 7);
        let model = Arc::new(p);
        let packed = Packed::prefab(&model);
        assert_eq!(packed.words.len(), 1 + IN_REGION + BRICK_CELLS / 2, "a full brick and an empty one take no cells");
        for c in [IVec3::ZERO, IVec3::splat(7), IVec3::new(8, 0, 0), IVec3::new(17, 3, 2), IVec3::new(18, 3, 2)] {
            assert_eq!(at(&packed, model.size, c), u32::from(model.get(c)), "{c}");
        }
        // a model shown twice is sent once
        let mut b = Blueprint::new(&Camera::look_at(Vec3::ZERO, Vec3::Z, 90.), (8, 8), false);
        b.model(&model, IVec3::ZERO, Tint::Placed);
        b.model(&model, IVec3::X * 20, Tint::Removed);
        assert_eq!((b.parts.len(), b.models.len()), (2, 1));
    }

    #[test]
    fn a_large_cast_takes_only_its_own_bricks() {
        // two posts at far corners, and earth dug out between them
        let post = |x: i32| (0..40).map(move |y| IVec3::new(x, y - 3, x));
        let bricks: Vec<IVec3> = post(-70).chain(post(90)).chain([IVec3::new(5, -3, 5)]).collect();
        let cast = Arc::new(Cast::draw(&bricks, |b, out| {
            for (i, m) in out.cells.iter_mut().enumerate() {
                *m = if b.x == 5 || i % 8 > 3 { AIR } else { 9 };
            }
            if b.x == 5 {
                out.clear(IVec3::new(3, 4, 5));
            }
        }));
        let (lo, hi) = cast.bounds();
        let ghost = Arc::new(Ghost::of(&cast));
        let words = ghost.fills.words.len() + ghost.cuts.words.len();
        assert!(words < 60_000, "{words} words");
        for p in [IVec3::new(-560, 0, -560), IVec3::new(-556, 0, -560), IVec3::new(723, 200, 727), IVec3::new(43, -20, 45), IVec3::ZERO] {
            assert_eq!(at(&ghost.fills, hi - lo, p - lo), u32::from(cast.get(p)), "{p}");
        }
        assert_eq!(at(&ghost.cuts, hi - lo, IVec3::new(43, -20, 45) - lo), 1);
        assert_eq!(at(&ghost.cuts, hi - lo, IVec3::new(42, -20, 45) - lo), 0);
        let mut b = Blueprint::new(&Camera::look_at(Vec3::ZERO, Vec3::Z, 90.), (8, 8), false);
        b.cast(&cast, Tint::Placed);
        b.cuts(&cast, Tint::Removed);
        b.cast(&Arc::default(), Tint::Placed);
        assert_eq!((b.parts.len(), b.models.len()), (2, 2), "nothing is not shown");
        // made ready before it is the same, and nothing is left to be done
        let mut ready = Blueprint::new(&Camera::look_at(Vec3::ZERO, Vec3::Z, 90.), (8, 8), false);
        ready.ghost(&ghost, Tint::Placed, Tint::Removed);
        ready.ghost(&Arc::new(Ghost::of(&Cast::default())), Tint::Placed, Tint::Cut);
        assert_eq!((ready.parts.len(), ready.models.len()), (2, 2), "nothing is not shown");
        for ((a, b), (p, q)) in ready.models.iter().zip(&b.models).zip(ready.parts.iter().zip(&b.parts)) {
            assert!(a.words() == b.words() && matches!(a.words(), Cow::Borrowed(_)));
            assert_eq!((p.lo, p.size, p.tint), (q.lo, q.size, q.tint));
        }
    }
}
