//! Cloth (cloth.wgsl, particles.wgsl `vs_cloth`): every cell that the simulation
//! has of it is drawn as a cube that stands upright, like those of the land;
//! far off, where they would be less than a pixel, larger ones.
//!
//! The graphics card makes the cubes of every patch in view anew each frame,
//! and maps of what the cloths keep the sun from: the land's own maps of that
//! are traced a few tiles a frame, too slowly for what sways.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3, Vec4};
use papinvox_core::cloth::Cloth;
use papinvox_core::VOXEL_M;

use crate::*;

pub(crate) const CLOTH_WGSL: &str = include_str!("shaders/cloth.wgsl");
/// Cloths are drawn as far as this from the eye, and throw a shadow as far as
/// that, metres.
const REACH_M: f32 = 140.0;
const SHADE_M: f32 = 45.0;
/// Cloths and knots that are sent, patches, and cubes that are drawn at most.
const MOST: usize = 64;
const KNOTS: usize = 1 << 16;
const PATCHES: usize = 1 << 17;
const CUBES: u32 = 1 << 18;
/// Cubes across what goes with a knot where the eye is near.
const SIDE: u32 = papinvox_core::cloth::CELLS as u32;
/// Knots that a cloth goes on for past its edges.
const PAST: usize = 2;
/// A cube is no smaller than this on the screen, pixels.
const CUBE_PX: f32 = 2.2;
/// Workgroups along x (cloth.wgsl `CLOTH_ROW`).
const ROW: u32 = 1024;
/// Maps of shadows, and the most texels across one and the least a texel is,
/// cells.
const SHADES: usize = 16;
const SHADE_N: usize = 128;
const SHADE_TEXEL: f32 = 2.0;
/// What a cloth keeps of the sun.
const KEEPS: f32 = 0.86;
const CUBE_VERTS: u32 = 18;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Hung {
    wide: u32,
    high: u32,
    weave: u32,
    spare: u32,
    colours: [[f32; 4]; 2],
    mesh: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Patch {
    cloth: u32,
    at: u32,
    /// Cubes across it; or which map its shadow goes into.
    side: u32,
    first: u32,
    knot: u32,
    row: u32,
    cells: [u32; 2],
}

/// What goes with one knot of a cloth.
struct Piece {
    patch: Patch,
    cells: u64,
    middle: Vec3,
}

/// Those of `side` by `side` cubes that there are of such cells: where half of
/// it is there.
fn coarse(cells: u64, side: u32) -> u64 {
    let n = SIDE / side;
    if n == 1 {
        return cells;
    }
    let one = (0..n).fold(0u64, |m, y| m | ((1 << n) - 1) << (y * SIDE));
    let has = |k: u32| (cells >> ((k % side) * n + (k / side) * n * SIDE) & one).count_ones() * 2 >= n * n;
    (0..side * side).filter(|&k| has(k)).fold(0, |m, k| m | 1 << k)
}

fn halves(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

#[repr(C)]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct ShadeFrame {
    lo: [f32; 4],
    hi: [f32; 4],
    size: [u32; 4],
}

/// sun.wgsl `ClothShade`, but for the maps themselves.
#[repr(C)]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct ShadeHead {
    axes: [[f32; 4]; 3],
    frames: [ShadeFrame; SHADES],
}

pub struct Cloths {
    shade: wgpu::ComputePipeline,
    cut: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    slots: [Slots; 3],
    knots: wgpu::Buffer,
    list: wgpu::Buffer,
    patches: wgpu::Buffer,
    cubes: wgpu::Buffer,
    pub(crate) shades: wgpu::Buffer,
    /// Those that are about, nearest first, all there is of each of them, and
    /// the knots.
    hung: Vec<Hung>,
    pieces: Vec<std::ops::Range<usize>>,
    all: Vec<Piece>,
    at: Vec<Vec4>,
    /// Patches that throw a shadow, patches in view, and cubes of those.
    shown: (u32, u32, u32),
}

/// A colour of a cloth as light has it.
fn linear(c: u32) -> [f32; 4] {
    let of = |shift: u32| {
        let v = ((c >> shift) & 255) as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    [of(16), of(8), of(0), 1.0]
}

impl Cloths {
    /// `module`: the trace with [`grass::source`]; `draw_module`:
    /// particles.wgsl.
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, draw_module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let slots = [
            Slots::new(device, "cloth shadows", compute, &[CLOTH_KNOTS, CLOTHS, CLOTH_PATCHES, CLOTH_SHADE_OUT]),
            Slots::new(
                device,
                "cloth",
                compute,
                &[
                    PARAMS,
                    INDEX,
                    POOL,
                    PALETTE,
                    BODIES,
                    LEVELS,
                    NEAR_LAND,
                    WINDS,
                    LOOK_NOISE,
                    LOOK_SAMPLER,
                    SUN_MAP,
                    SUN_MAPS,
                    DAYLIGHT,
                    CLOTH_SHADE,
                    CLOTH_KNOTS,
                    CLOTHS,
                    CLOTH_PATCHES,
                    CLOTH_CUBES,
                ],
            ),
            Slots::new(device, "cloth draw", wgpu::ShaderStages::VERTEX_FRAGMENT, &[PARAMS, CLOTH_CUBES, DEPTH, LIGHTS, LIGHT_GRID]),
        ];
        let layouts = slots.each_ref().map(|s| s.pipeline_layout(device, &[]));
        use wgpu::BufferUsages as U;
        let buffer = |label, size: usize, usage| {
            let read = if cfg!(test) { U::COPY_SRC } else { U::empty() };
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size as u64, usage: usage | U::STORAGE | read, mapped_at_creation: false })
        };
        Self {
            shade: compute_pipeline(device, &layouts[0], module, "cloth_shadow", cache),
            cut: compute_pipeline(device, &layouts[1], module, "cloth_cubes_of", cache),
            draw: effects::effect_pipeline(device, &layouts[2], draw_module, "vs_cloth", cache),
            slots,
            knots: buffer("knots of the cloths", KNOTS * size_of::<Vec4>(), U::COPY_DST),
            list: buffer("cloths", MOST * size_of::<Hung>(), U::COPY_DST),
            patches: buffer("patches of the cloths", PATCHES * size_of::<Patch>(), U::COPY_DST),
            cubes: buffer("cubes of the cloths", CUBES as usize * 32, U::empty()),
            shades: buffer("shadows of the cloths", size_of::<ShadeHead>() + SHADES * SHADE_N * SHADE_N * 4, U::COPY_DST),
            hung: vec![],
            pieces: vec![],
            all: vec![],
            at: vec![],
            shown: (0, 0, 0),
        }
    }

    /// The groups to find the shadows with, the cubes, and to draw them.
    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> [wgpu::BindGroup; 3] {
        let bound = bound.clone().buffers([
            (CLOTH_KNOTS, &self.knots),
            (CLOTHS, &self.list),
            (CLOTH_PATCHES, &self.patches),
            (CLOTH_CUBES, &self.cubes),
            (CLOTH_SHADE_OUT, &self.shades),
        ]);
        self.slots.each_ref().map(|slots| slots.group(device, &bound))
    }

    /// The cloths as they are `alpha` of the way from the tick before to the
    /// last one. `eye`: global cells; `origin`: where the grid begins; `beat`:
    /// ticks that go by in a frame.
    pub(crate) fn set<'a>(&mut self, cloths: impl Iterator<Item = &'a Cloth>, eye: Vec3, origin: IVec3, alpha: f32, beat: f32) {
        self.hung.clear();
        self.pieces.clear();
        self.all.clear();
        self.at.clear();
        let far = |c: &Cloth| {
            let (lo, hi) = c.span();
            eye.distance(eye.clamp(lo, hi))
        };
        let mut near: Vec<(f32, &Cloth)> = cloths.map(|c| (far(c), c)).filter(|c| c.0 < REACH_M / VOXEL_M).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.id.cmp(&b.1.id)));
        let origin = origin.as_vec3();
        for (_, c) in near.into_iter().take(MOST) {
            let (w, h) = c.size();
            let (row, first) = (w + 2 * PAST, self.at.len());
            let torn = (0..w * h).filter(|&k| c.cells(k) != 0 && c.torn(k)).count();
            if first + row * (h + 2 * PAST) + 25 * torn > KNOTS {
                break;
            }
            let (from, to) = (c.before(), c.knots());
            let at = |k: usize| from[k].lerp(to[k], alpha) - origin;
            let goes = |k: usize| from[k].distance(to[k]) * beat;
            // past its edges it goes on as it ends there
            self.at.resize(first + row * (h + 2 * PAST), Vec4::ZERO);
            let all = &mut self.at[first..];
            let place = |i: usize, j: usize| i + row * j;
            for j in 0..h {
                for i in 0..w {
                    all[place(i + PAST, j + PAST)] = at(i + w * j).extend(goes(i + w * j));
                }
                for n in 1..=PAST {
                    for (edge, back) in [(PAST - n, 1), (PAST + w - 1 + n, -1)] {
                        let next = |k: isize| all[place(edge, j + PAST).wrapping_add_signed(k * back)];
                        all[place(edge, j + PAST)] = (next(1) * 2.0 - next(2)).truncate().extend(next(1).w);
                    }
                }
            }
            for i in 0..row {
                for n in 1..=PAST {
                    for (edge, back) in [(PAST - n, row as isize), (PAST + h - 1 + n, -(row as isize))] {
                        let next = |k: isize| all[place(i, edge).wrapping_add_signed(k * back)];
                        all[place(i, edge)] = (next(1) * 2.0 - next(2)).truncate().extend(next(1).w);
                    }
                }
            }
            let (cloth, begins) = (self.hung.len() as u32, self.all.len());
            let (whole, piece) = c.woven();
            for k in (0..w * h).filter(|&k| c.cells(k) != 0) {
                let (i, j) = (k % w, k / w);
                let (mut knot, mut by) = (first + place(i + PAST, j + PAST), row);
                // where it is cut each knot has those round it by itself
                if c.torn(k) {
                    (knot, by) = (self.at.len() + 12, 5);
                    self.at.extend(c.round(k, at).map(|p| p.extend(goes(k))));
                }
                let patch = Patch {
                    cloth,
                    at: (i + piece.0) as u32 | ((j + piece.1) as u32) << 16,
                    side: 0,
                    first: 0,
                    knot: knot as u32,
                    row: by as u32,
                    cells: halves(c.cells(k)),
                };
                self.all.push(Piece { patch, cells: c.cells(k), middle: at(k) });
            }
            self.pieces.push(begins..self.all.len());
            let mesh = c.mesh();
            self.hung.push(Hung {
                wide: whole.0 as u32,
                high: whole.1 as u32,
                weave: c.weave as u32,
                spare: 0,
                colours: c.colours.map(linear),
                mesh: [mesh.0, mesh.1, 0.0, 0.0],
            });
        }
    }

    /// The patches in view, and how many cubes there are of them all: `px`
    /// pixels are as wide as what is as far off.
    fn in_view(&self, view: &grass::View, px: f32, first: u32) -> (Vec<Patch>, u32) {
        let mut seen: Vec<(Patch, f32, u64)> = vec![];
        for (h, all) in self.hung.iter().zip(&self.pieces) {
            let round = h.mesh[0].hypot(h.mesh[1]) * 0.6 + 2.0;
            for p in &self.all[all.clone()] {
                let d = p.middle - view.eye;
                if view.sides.iter().all(|n| d.dot(*n) + round * n.length() >= 0.0) {
                    seen.push((p.patch, (d.length() - round).max(1.0), p.cells));
                }
            }
        }
        seen.truncate(PATCHES - first as usize);
        // (should there be more than there is room for, they are made larger)
        let mut least = CUBE_PX;
        loop {
            let mut cubes = 0;
            for (p, far, cells) in &mut seen {
                let whole = px / *far * SIDE as f32 / least;
                p.side = (whole.max(1.0).min(SIDE as f32) as u32 + 1).next_power_of_two() / 2;
                let there = coarse(*cells, p.side);
                (p.first, p.cells) = (cubes, halves(there));
                cubes += there.count_ones();
            }
            if cubes <= CUBES || least > 1e3 {
                seen.retain(|p| p.0.first + SIDE * SIDE <= CUBES);
                return (seen.into_iter().map(|p| p.0).collect(), cubes.min(CUBES));
            }
            least *= 1.25;
        }
    }

    /// Send what this frame needs, and find the shadows (light from `key`;
    /// None: nothing has any). Before the land is shaded.
    pub(crate) fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        (view, px): (&grass::View, f32),
        key: Option<Vec3>,
    ) {
        let mut head = ShadeHead::default();
        let mut patches: Vec<Patch> = vec![];
        let s = key.unwrap_or(Vec3::Y);
        let u = s.any_orthonormal_vector();
        let v = s.cross(u);
        let mut frames = 0;
        for (h, all) in self.hung.iter().zip(&self.pieces).take(if key.is_some() { SHADES } else { 0 }) {
            let knots = &self.all[all.clone()];
            let on = |k: &Piece| Vec3::new(k.middle.dot(u), k.middle.dot(v), k.middle.dot(s));
            let (lo, hi) = knots.iter().map(on).fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
            // (its cells go half a mesh further than the knots)
            let edge = 0.5 * h.mesh[0].hypot(h.mesh[1]);
            let (lo, hi) = (lo - edge, hi + edge);
            let near = knots.iter().any(|k| k.middle.distance(view.eye) < SHADE_M / VOXEL_M);
            if !near {
                continue;
            }
            // (a texel round it is empty, for what is between two)
            let wide = hi - lo;
            let texel = (wide.x.max(wide.y) / (SHADE_N - 4) as f32).max(SHADE_TEXEL);
            let size = [wide.x, wide.y].map(|w| (w / texel).ceil() as u32 + 3);
            let corner = lo - texel * 1.5;
            head.frames[frames] = ShadeFrame {
                lo: [corner.x, corner.y, texel, lo.z - 1.0],
                hi: [hi.x, hi.y, hi.z, KEEPS],
                size: [(frames * SHADE_N * SHADE_N) as u32, size[0], size[1], 0],
            };
            patches.extend(knots.iter().map(|p| Patch { side: frames as u32, ..p.patch }));
            frames += 1;
        }
        patches.truncate(PATCHES / 2);
        let casts = patches.len() as u32;
        let (shown, cubes) = self.in_view(view, px, casts);
        self.shown = (casts, shown.len() as u32, cubes);
        patches.extend(shown);
        head.axes = [u.extend(frames as f32), v.extend(casts as f32), s.extend(patches.len() as f32)].map(|a| a.to_array());
        queue.write_buffer(&self.shades, 0, bytemuck::bytes_of(&head));
        if patches.is_empty() {
            return;
        }
        queue.write_buffer(&self.knots, 0, bytemuck::cast_slice(&self.at));
        queue.write_buffer(&self.list, 0, bytemuck::cast_slice(&self.hung));
        queue.write_buffer(&self.patches, 0, bytemuck::cast_slice(&patches));
        if casts > 0 {
            enc.clear_buffer(&self.shades, size_of::<ShadeHead>() as u64, Some((frames * SHADE_N * SHADE_N * 4) as u64));
            Self::dispatch(enc, "cloth shadows", &self.shade, group, casts);
        }
    }

    fn dispatch(enc: &mut wgpu::CommandEncoder, label: &str, pipeline: &wgpu::ComputePipeline, group: &wgpu::BindGroup, n: u32) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        cp.set_bind_group(0, group, &[]);
        cp.set_pipeline(pipeline);
        cp.dispatch_workgroups(n.min(ROW), n.div_ceil(ROW), 1);
    }

    /// Make the cubes, and light them. After the sun's maps are made.
    pub(crate) fn cut(&self, enc: &mut wgpu::CommandEncoder, group: &wgpu::BindGroup) {
        if self.shown.1 > 0 {
            Self::dispatch(enc, "cloth", &self.cut, group, self.shown.1);
        }
    }

    /// Draw them, in a render pass over the HDR image with the effects depth
    /// buffer.
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        if self.shown.2 > 0 {
            rp.set_bind_group(0, group, &[]);
            rp.set_pipeline(&self.draw);
            rp.draw(0..CUBE_VERTS, 0..self.shown.2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::cloth::{Hanging, Weave};
    use papinvox_core::material::ids;
    use papinvox_core::raycast::GpuGrid;
    use papinvox_core::sim::{Command, Sim};
    use papinvox_core::world::{World, BRICK};
    use papinvox_core::RES;

    const SIZE: (u32, u32) = (1280, 720);

    fn read(device: &wgpu::Device, queue: &wgpu::Queue, of: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let to = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: bytes, usage, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(of, 0, &to, 0, bytes);
        queue.submit(Some(enc.finish()));
        to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let out = to.slice(..).get_mapped_range().to_vec();
        out
    }

    /// What is left of the cells of a knot is the same from far off, as well as
    /// cubes so large can show it.
    #[test]
    fn far_off_there_is_as_much_of_it() {
        let cells = 0x00FF_FFFF_FF0F_0F0F;
        assert_eq!(coarse(cells, 8), cells);
        for side in [4, 2, 1] {
            let there = coarse(cells, side).count_ones() * (SIDE / side).pow(2);
            assert!(there.abs_diff(cells.count_ones()) <= 20, "{there} of {} cells, {side} to a side", cells.count_ones());
        }
        assert_eq!([coarse(0, 1), coarse(!0, 1), coarse(0x0F0F_0F0F, 2), coarse(0xF, 2)], [0, 1, 1, 0]);
    }

    /// A banner on a beam: every cube of it is where the simulation has the
    /// cloth, they close it, far off they are fewer, and it throws a shadow.
    #[test]
    fn a_cloth_is_drawn_as_cubes_where_it_hangs() {
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the cloth");
            return;
        };
        let chunks = IVec3::splat(8);
        let mut world = World::with_chunks(chunks);
        let dm = |x: i32, y: i32, z: i32| IVec3::new(x, y, z) * RES;
        world.fill_box(IVec3::ZERO, dm(32, 2, 32), ids::GRASS);
        world.fill_box(dm(6, 25, 16), dm(26, 26, 17), ids::PLANKS);
        for x in [6, 25] {
            world.fill_box(dm(x, 2, 16), dm(x + 1, 25, 17), ids::PLANKS);
        }
        let mut sim = Sim::new(world);
        let hanging = Hanging {
            hung: papinvox_core::cloth::Hung::Pegs,
            corner: dm(8, 25, 16).as_vec3() + 4.0,
            along: Vec3::X * (15 * RES) as f32,
            down: Vec3::NEG_Y * (16 * RES) as f32,
            full: 1.0,
            weight: 0.2,
            weave: Weave::Bordered,
            colours: [0xB03028, 0xF4E2B8],
        };
        sim.submit(Command::Hang { op_id: 1, hanging });
        (0..90).for_each(|_| _ = sim.step());
        let cloth = sim.cloths.iter().next().expect("it hangs");
        let grid = GpuGrid::from_world(&sim.world, IVec3::ZERO, chunks * 32 / BRICK);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut r = Renderer::new(&device, &queue, format, &grid, SIZE);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cloth test"),
            size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let at = cloth.knots().iter().sum::<Vec3>() / cloth.knots().len() as f32;
        let mut counts = vec![];
        for (k, metres) in [(0u32, 2.2f32), (1, 9.0)] {
            let eye = at + Vec3::new(-0.25, 0.1, -1.0).normalize() * metres / VOXEL_M;
            let cam = Camera::look_at(eye, at, 65.0);
            for f in 0..24 {
                r.set_cloths(sim.cloths.iter(), eye, 1.0, 1.0 / 60.0);
                r.render(&device, &queue, &view, &cam, 1.0 + f as f32 / 60.0, &FrameSettings::default(), 24 * k + f);
            }
            let n = r.cloths.shown.2;
            let bytes = read(&device, &queue, &r.cloths.cubes, u64::from(n) * 32);
            let (lo, hi) = cloth.span();
            let mut lit = 0;
            for cube in bytes.chunks(32) {
                let p = Vec3::from_slice(bytemuck::cast_slice(&cube[..12]));
                let size: f32 = bytemuck::pod_read_unaligned(&cube[24..28]);
                assert!(size > 0.5 && p.cmpge(lo - 4.0).all() && p.cmple(hi + 4.0).all(), "a cube at {p}, the cloth is {lo} to {hi}");
                lit += usize::from(cube[28] > 20 || cube[29] > 20);
            }
            assert!(lit > n as usize / 2, "{lit} of {n} cubes get any light");
            counts.push(n);
        }
        let (w, h) = cloth.size();
        assert_eq!(counts[0], ((w - 1) * (h - 1)) as u32 * SIDE * SIDE, "near by all of it is as fine as the land");
        assert!(counts[1] * 3 < counts[0], "{counts:?}");
        let shades = read(&device, &queue, &r.cloths.shades, r.cloths.shades.size());
        let (head, maps) = shades.split_at(size_of::<ShadeHead>());
        let head: ShadeHead = bytemuck::pod_read_unaligned(head);
        let [_, wide, high, _] = head.frames[0].size;
        let depths: &[u32] = &maps.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let dark = depths[..(wide * high) as usize].iter().filter(|d| **d > 0).count();
        // as much of them as the light has the cloth, without a hole
        let (sun, k) = (Vec3::from_slice(&head.axes[2][..3]), cloth.knots());
        let meshes = (0..w * (h - 1)).filter(|i| i % w + 1 < w);
        let area: f32 = meshes.map(|i| ((k[i + w + 1] - k[i]).cross(k[i + w] - k[i + 1]) * 0.5).dot(sun).abs()).sum();
        let seen = dark as f32 * head.frames[0].lo[2].powi(2) / area;
        assert!(head.axes[0][3] == 1.0 && (0.95..1.25).contains(&seen), "its shadow is {seen} of what it is, {dark} texels");

        // in deep folds, too, that face every way, each cube meets the next
        sim.submit(Command::TakeDown { cloth: cloth.id });
        let folds = Hanging { hung: papinvox_core::cloth::Hung::Rings, full: 1.9, ..hanging };
        sim.submit(Command::Hang { op_id: 2, hanging: folds });
        (0..200).for_each(|_| _ = sim.step());
        let cloth = sim.cloths.iter().next().expect("it hangs");
        let eye = at + Vec3::new(-0.25, 0.1, -1.0).normalize() * 2.2 / VOXEL_M;
        r.set_cloths(sim.cloths.iter(), eye, 1.0, 1.0 / 60.0);
        r.render(&device, &queue, &view, &Camera::look_at(eye, at, 65.0), 2.0, &FrameSettings::default(), 99);
        let (casts, shown, n) = r.cloths.shown;
        let cubes = read(&device, &queue, &r.cloths.cubes, u64::from(n) * 32);
        let patches = read(&device, &queue, &r.cloths.patches, u64::from(casts + shown) * size_of::<Patch>() as u64);
        let mut there = std::collections::HashMap::new();
        for p in patches.chunks(size_of::<Patch>()).skip(casts as usize).map(bytemuck::pod_read_unaligned::<Patch>) {
            assert_eq!(p.side, SIDE);
            let cells = u64::from(p.cells[0]) | u64::from(p.cells[1]) << 32;
            for (n, b) in (0..64).filter(|b| cells >> b & 1 == 1).enumerate() {
                let cube = &cubes[(p.first as usize + n) * 32..][..32];
                let c = ((p.at & 0xFFFF) * SIDE + b % SIDE, (p.at >> 16) * SIDE + b / SIDE);
                there.insert(c, (Vec3::from_slice(bytemuck::cast_slice(&cube[..12])), bytemuck::pod_read_unaligned::<f32>(&cube[24..28])));
            }
        }
        let gap = |a: (u32, u32), b: (u32, u32)| {
            let ((p, a), (q, b)) = (there.get(&a)?, there.get(&b)?);
            Some(((*p - *q).abs() - 0.5 * (a + b)).max_element())
        };
        let gaps: Vec<f32> = there.keys().flat_map(|&(x, y)| [gap((x, y), (x + 1, y)), gap((x, y), (x, y + 1))]).flatten().collect();
        let open = gaps.iter().filter(|g| **g > 0.02).count();
        eprintln!("{open} of {} cubes apart, {:?} at most", gaps.len(), gaps.iter().copied().fold(f32::MIN, f32::max));
        assert!(gaps.len() > 10_000 && open == 0, "{open} of {} cubes do not meet the next, {} knots", gaps.len(), cloth.knots().len());
    }
}
