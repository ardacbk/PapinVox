//! Grass blades round the eye (grass.wgsl).
//!
//! The land is looked at in square tiles. The graphics card keeps the blades
//! of every tile in a window round the eye; a tile is scanned again only when
//! it comes into the window or something in it changed, a few a frame, so a
//! frame costs about the same whether the eye stands, runs or digs. Each frame
//! the kept blades of the tiles in view are gone over for the ones to draw.

use bytemuck::{Pod, Zeroable};
use glam::{IVec2, IVec3, Vec2, Vec3, Vec3Swizzles};
use papinvox_core::raycast::Touched;
use papinvox_core::VOXEL_M;

use crate::*;

const GRASS_WGSL: &str = include_str!("shaders/grass.wgsl");
/// Columns across a tile (grass.wgsl `GRASS_SIDE`), and cells between two:
/// 5 cm.
const SIDE: i32 = 16;
const SPACING: i32 = papinvox_core::RES / 2;
/// Cells across a tile.
const TILE: i32 = SIDE * SPACING;
/// Blades kept of a tile, 8 bytes each (`TILE_BLADES`).
const TILE_BLADES: u64 = 256;
/// Tiles across the window: past the grass by half a metre and more wherever
/// in its middle tile the eye is.
const TILES: i32 = 48;
/// Grass is drawn as far as this from the eye, metres.
const RADIUS_M: f32 = 18.0;
/// How far a column's blade may stand from the column, with the cells round
/// it that say whether it grows and how it leans (cells): half of the shader's
/// `TUFT` and its `SLOPE_OVER`.
const LEAN: i32 = papinvox_core::RES * 34 / 20 + 6;
/// A scan goes from this far over the eye down over `SPAN_M` (`GRASS_SPAN`).
/// The heights stay until the eye is `STEP_Y_M` higher or lower. (A steep
/// climb brought ground into view above a window that reached 6 m over it.)
const UP_M: f32 = 14.0;
const SPAN_M: f32 = 44.0;
const STEP_Y_M: f32 = 6.0;
/// Tiles scanned in a frame, but for those dug or built in: enough for an eye
/// at 12 m/s in any direction.
const SCANS: usize = 32;
/// Blades drawn at most, 32 bytes each.
const SHOWN_CAP: u64 = 1 << 17;
const BLADE_VERTS: u32 = 72;
/// Two DrawIndirect commands (whole blades, and far ones: the box after a
/// whole blade's vertices) and the count of both.
const DRAWS: [u32; 9] = [BLADE_VERTS, 0, 0, 0, 18, 0, BLADE_VERTS, 0, 0];

/// Most things bending the grass at once (the player and its trail, bodies).
pub const MAX_PUSHERS: usize = 16;

/// What changed in the terrain an upload carries, for how soon the grass
/// there is found again, least urgent first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum TerrainChange {
    /// Only water moved: within half a second (a flowing stream does not
    /// have its banks scanned every few frames).
    Water,
    /// Not known (the default): within a few frames.
    #[default]
    Unknown,
    /// Solid ground was dug, built or changed: on the next frame.
    Ground,
}

impl TerrainChange {
    /// Frames until the grass is found again.
    fn wait(self) -> u32 {
        match self {
            TerrainChange::Water => 30,
            TerrainChange::Unknown => 6,
            TerrainChange::Ground => 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct GrassParams {
    radius: f32,
    /// Where the tiles in view begin among the jobs.
    shown: u32,
    pusher_count: u32,
    unused: u32,
    pushers: [[f32; 4]; MAX_PUSHERS],
}

/// grass.wgsl `grass_jobs`.
type Job = [i32; 4];

/// What is kept in a place for a tile.
#[derive(Clone, Copy, Debug)]
struct Held {
    tile: IVec2,
    /// Its blades were found (perhaps from land that changed since).
    known: bool,
    /// The frame from which it is scanned again.
    due: u32,
    /// Not to wait for others.
    urgent: bool,
}

/// Not to be scanned.
const NEVER: u32 = u32::MAX;

impl Held {
    fn ask(&mut self, due: u32, urgent: bool) {
        self.due = self.due.min(due);
        self.urgent |= urgent;
    }
}

/// The tiles round the eye, each at its place modulo the window.
struct Window {
    held: Vec<Held>,
    /// Low corner (tiles), and the lowest cell looked at; None: nothing yet.
    at: Option<(IVec2, i32)>,
    frame: u32,
}

/// The low corner and the size (cells) of a level of the land.
fn level_box(rows: &LevelRows) -> (IVec3, IVec3) {
    let lo = IVec3::new(rows[0][0], rows[0][1], rows[0][2]);
    (lo, lo + IVec3::new(rows[1][0], rows[1][1], rows[1][2]) * papinvox_core::world::BRICK)
}

impl Window {
    fn new() -> Self {
        let none = Held { tile: IVec2::MAX, known: false, due: NEVER, urgent: false };
        Self { held: vec![none; (TILES * TILES) as usize], at: None, frame: 0 }
    }

    fn place(tile: IVec2) -> usize {
        let p = tile.rem_euclid(IVec2::splat(TILES));
        (p.x + p.y * TILES) as usize
    }

    /// Everything has to be looked at again, `wait` frames from now.
    fn all_changed(&mut self, wait: u32) {
        for h in &mut self.held {
            h.ask(self.frame + wait, false);
        }
    }

    /// The land in `[lo, hi)` (cells) changed.
    fn changed(&mut self, lo: IVec3, hi: IVec3, change: TerrainChange) {
        let Some((corner, _)) = self.at else { return };
        let first = (lo.xz() - LEAN).div_euclid(IVec2::splat(TILE)).max(corner);
        let last = (hi.xz() - 1 + LEAN).div_euclid(IVec2::splat(TILE)).min(corner + TILES - 1);
        for z in first.y..=last.y {
            for x in first.x..=last.x {
                self.held[Self::place(IVec2::new(x, z))].ask(self.frame + change.wait(), change == TerrainChange::Ground);
            }
        }
    }

    /// The land past the box of `size` cells was replaced: `old` and `new`
    /// are its levels (if any). Where both reach, it is the same land.
    fn near_changed(&mut self, size: IVec3, old: Option<&LevelRows>, new: Option<&LevelRows>) {
        let Some((_, bottom)) = self.at else { return };
        let top = bottom + cells(SPAN_M) + 2;
        let same = old.zip(new).map(|(a, b)| (level_box(a), level_box(b))).filter(|(a, b)| {
            let rows = |b: &(IVec3, IVec3)| (b.0.y.max(bottom), b.1.y.min(top));
            rows(a) == rows(b)
        });
        for h in &mut self.held {
            let lo = h.tile.saturating_mul(IVec2::splat(TILE)).saturating_sub(IVec2::splat(LEAN));
            let hi = lo.saturating_add(IVec2::splat(TILE + 2 * LEAN));
            let inside = |a: IVec3, b: IVec3| lo.cmpge(a.xz()).all() && hi.cmple(b.xz()).all();
            let kept = inside(IVec3::ZERO, size) || same.is_some_and(|(a, b)| inside(a.0, a.1) && inside(b.0, b.1));
            if !kept {
                h.ask(self.frame + TerrainChange::Unknown.wait(), false);
            }
        }
    }

    /// The next frame, seen from `eye` (cells): the tiles to scan now.
    fn step(&mut self, eye: Vec3) -> Vec<Job> {
        self.frame += 1;
        let corner = (eye.xz() / TILE as f32).round().as_ivec2() - TILES / 2;
        let bottom = (eye.y + (UP_M - SPAN_M) / VOXEL_M).floor() as i32;
        let bottom = match self.at {
            Some((_, y)) if (y - bottom).abs() <= cells(STEP_Y_M) => y,
            Some(_) => {
                self.all_changed(0);
                bottom
            }
            None => bottom,
        };
        self.at = Some((corner, bottom));
        let mut due = vec![];
        let mut known = false;
        for z in corner.y..corner.y + TILES {
            for x in corner.x..corner.x + TILES {
                let tile = IVec2::new(x, z);
                let i = Self::place(tile);
                let h = &mut self.held[i];
                if h.tile != tile {
                    *h = Held { tile, known: false, due: self.frame, urgent: false };
                }
                known |= h.known;
                if h.due <= self.frame {
                    let middle = (tile.as_vec2() + 0.5) * TILE as f32;
                    due.push((!h.urgent, h.known, middle.distance_squared(eye.xz()) as u32, i));
                }
            }
        }
        // (with nothing to show yet, all of them)
        let urgent = due.iter().filter(|d| !d.0).count();
        if known && due.len() > urgent.max(SCANS) {
            due.sort_unstable();
            due.truncate(urgent.max(SCANS));
        }
        let scan = |(.., i): (bool, bool, u32, usize)| {
            let h = &mut self.held[i];
            (h.known, h.due, h.urgent) = (true, NEVER, false);
            [h.tile.x, h.tile.y, i as i32, bottom]
        };
        due.into_iter().map(scan).collect()
    }

    /// The tiles whose blades may be seen.
    fn shown(&self, view: &View) -> impl Iterator<Item = Job> + '_ {
        let bottom = self.at.map_or(0, |at| at.1) as f32;
        let half = Vec3::new(0.5 * TILE as f32 + LEAN as f32, 0.5 * SPAN_M / VOXEL_M, 0.5 * TILE as f32 + LEAN as f32);
        let view = *view;
        let radius = RADIUS_M / VOXEL_M + half.x * std::f32::consts::SQRT_2;
        self.held.iter().enumerate().filter(|(_, h)| h.known).filter_map(move |(i, h)| {
            let middle = (h.tile.as_vec2() + 0.5) * TILE as f32;
            let d = Vec3::new(middle.x, bottom + half.y, middle.y) - view.eye;
            let near = Vec2::new(d.x, d.z).length_squared() <= radius * radius;
            (near && view.sides.iter().all(|n| d.dot(*n) + half.dot(n.abs()) >= 0.0)).then_some([0, 0, i as i32, 0])
        })
    }
}

fn cells(metres: f32) -> i32 {
    (metres / VOXEL_M).round() as i32
}

/// What the eye (cells) sees: inwards along the normals of its four sides.
#[derive(Clone, Copy)]
pub(crate) struct View {
    pub(crate) eye: Vec3,
    pub(crate) sides: [Vec3; 4],
}

pub struct Grass {
    scan: wgpu::ComputePipeline,
    show: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    slots: Slots,
    draw_slots: Slots,
    blades: wgpu::Buffer,
    tiles: wgpu::Buffer,
    jobs: wgpu::Buffer,
    shown: wgpu::Buffer,
    args: wgpu::Buffer,
    params: wgpu::Buffer,
    window: Window,
    /// Grid-local cells.
    pushers: Vec<[f32; 4]>,
    /// Tiles scanned since the start.
    pub scanned: u64,
}

impl Grass {
    /// `module`: the trace with the effects and [`source`]; `draw_module`:
    /// particles.wgsl.
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, draw_module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(
            device,
            "grass",
            wgpu::ShaderStages::COMPUTE,
            &[
                PARAMS,
                INDEX,
                POOL,
                PALETTE,
                LEVELS,
                NEAR_LAND,
                WINDS,
                LOOK_NOISE,
                LOOK_SAMPLER,
                SUN_MAP,
                SUN_MAPS,
                CLOTH_SHADE,
                GRASS,
                DRAW_ARGS,
                GRASS_PARAMS,
                GRASS_TILES,
                GRASS_JOBS,
                GRASS_SHOWN,
            ],
        );
        let draw_slots = Slots::new(device, "grass draw", wgpu::ShaderStages::VERTEX_FRAGMENT, &[PARAMS, GRASS_SHOWN, DEPTH, LIGHTS, LIGHT_GRID]);
        let layout = slots.pipeline_layout(device, &[]);
        let draw_layout = draw_slots.pipeline_layout(device, &[]);
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            let read = if cfg!(test) { U::COPY_SRC } else { U::empty() };
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | U::STORAGE | read, mapped_at_creation: false })
        };
        let tiles = (TILES * TILES) as u64;
        Self {
            scan: compute_pipeline(device, &layout, module, "grass_scan", cache),
            show: compute_pipeline(device, &layout, module, "grass_show", cache),
            draw: effects::effect_pipeline(device, &draw_layout, draw_module, "vs_grass", cache),
            slots,
            draw_slots,
            blades: buffer("grass blades", tiles * TILE_BLADES * 8, U::empty()),
            tiles: buffer("grass tiles", tiles * 16, U::empty()),
            jobs: buffer("grass tiles to scan and to show", 2 * tiles * 16, U::COPY_DST),
            shown: buffer("grass blades in view", SHOWN_CAP * 32, U::empty()),
            args: buffer("grass draw args", size_of_val(&DRAWS) as u64, U::INDIRECT | U::COPY_DST),
            params: uniform_buffer::<GrassParams>(device, "grass params"),
            window: Window::new(),
            pushers: vec![],
            scanned: 0,
        }
    }

    /// The groups to find the blades with, and to draw them.
    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> [wgpu::BindGroup; 2] {
        let bound = bound.clone().buffers([
            (GRASS, &self.blades),
            (DRAW_ARGS, &self.args),
            (GRASS_PARAMS, &self.params),
            (GRASS_TILES, &self.tiles),
            (GRASS_JOBS, &self.jobs),
            (GRASS_SHOWN, &self.shown),
        ]);
        [&self.slots, &self.draw_slots].map(|slots| slots.group(device, &bound))
    }

    /// The terrain in the boxes `touched`, moved by `offset` (grid-local
    /// cells), changed in the way `change` says; without any: all of it.
    pub(crate) fn changed(&mut self, touched: &[Touched], offset: IVec3, change: TerrainChange) {
        if touched.is_empty() {
            self.window.all_changed(change.wait());
        }
        for t in touched {
            // (dug ground and the stream beside it may come in one upload)
            let change = if t.shape { change } else { change.min(TerrainChange::Unknown) };
            self.window.changed(t.lo + offset, t.hi + offset, change);
        }
    }

    /// The far land in fine cells round the box of `size` cells was replaced.
    pub(crate) fn near_changed(&mut self, size: IVec3, old: Option<&LevelRows>, new: Option<&LevelRows>) {
        self.window.near_changed(size, old, new);
    }

    /// Forget all blades (new world).
    pub fn clear(&mut self) {
        self.window = Window::new();
    }

    /// What bends the grass aside from now on: centre (grid-local cells) and
    /// radius (cells), nearest first; past [`MAX_PUSHERS`] they are dropped.
    pub(crate) fn set_pushers(&mut self, pushers: impl Iterator<Item = [f32; 4]>) {
        self.pushers.clear();
        self.pushers.extend(pushers.take(MAX_PUSHERS));
    }

    /// Scan what is due and list the blades in view.
    pub(crate) fn update(&mut self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, group: &wgpu::BindGroup, view: &View) {
        let scans = self.window.step(view.eye);
        let shown: Vec<Job> = self.window.shown(view).collect();
        self.scanned += scans.len() as u64;
        let first = (TILES * TILES) as u32;
        let mut p = GrassParams { radius: RADIUS_M / VOXEL_M, shown: first, pusher_count: self.pushers.len() as u32, ..Default::default() };
        p.pushers[..self.pushers.len()].copy_from_slice(&self.pushers);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&DRAWS));
        queue.write_buffer(&self.jobs, 0, bytemuck::cast_slice(&scans));
        queue.write_buffer(&self.jobs, u64::from(first) * 16, bytemuck::cast_slice(&shown));
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grass"), timestamp_writes: None });
        cp.set_bind_group(0, group, &[]);
        for (pipeline, n) in [(&self.scan, scans.len()), (&self.show, shown.len())] {
            if n > 0 {
                cp.set_pipeline(pipeline);
                cp.dispatch_workgroups(n as u32, 1, 1);
            }
        }
    }

    /// Draw them, in a render pass over the HDR image with the effects depth
    /// buffer. `group`: the second of [`Self::groups`].
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        rp.set_bind_group(0, group, &[]);
        rp.set_pipeline(&self.draw);
        rp.draw_indirect(&self.args, 0);
        rp.draw_indirect(&self.args, 16);
    }
}

/// The compute shaders of what is drawn over the trace, after it.
pub(crate) fn source(trace_wgsl: &str) -> String {
    format!("{trace_wgsl}\n{}\n{GRASS_WGSL}\n{}", effects::EFFECTS_WGSL, cloth::CLOTH_WGSL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::lod::{near_level, FarTerrain, Level, Lod};
    use papinvox_core::material::ids;
    use papinvox_core::raycast::GpuGrid;
    use papinvox_core::world::{Chunk, World, BRICK, CHUNK};
    use std::sync::Arc;

    /// A renderer of a small world, and a picture to draw into.
    struct Meadow {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Renderer,
        grid: GpuGrid,
        view: wgpu::TextureView,
        frame: u32,
    }

    /// A blade: its root (cells), and its shape.
    type Blade = ([i32; 3], u32);

    /// The bit of the shape that says it does not see the sky.
    const SHELTERED: u32 = 1 << 23;

    impl Meadow {
        /// None without a graphics card.
        fn new(world: &World, size: IVec3) -> Option<Self> {
            let Ok((device, queue, _)) = crate::probe::headless_device() else {
                eprintln!("no GPU adapter for the grass scan");
                return None;
            };
            let grid = GpuGrid::from_world(world, IVec3::ZERO, size / BRICK);
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let renderer = Renderer::new(&device, &queue, format, &grid, (96, 64));
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("grass test"),
                size: wgpu::Extent3d { width: 96, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = target.create_view(&Default::default());
            Some(Self { device, queue, renderer, grid, view, frame: 0 })
        }

        fn set_near(&mut self, near: &Level) {
            self.renderer.set_near(&self.device, &self.queue, Some(near));
        }

        /// A frame from `eye`; the tiles scanned for it.
        fn draw(&mut self, eye: Vec3) -> u64 {
            let before = self.renderer.grass.scanned;
            let cam = Camera::look_at(eye, Vec3::new(60.0, 8.0, 60.0), 65.0);
            self.renderer.render(&self.device, &self.queue, &self.view, &cam, 1.5, &FrameSettings::default(), self.frame);
            self.frame += 1;
            self.renderer.grass.scanned - before
        }

        /// Frames from `eye` until nothing is left to scan; the tiles scanned.
        fn settle(&mut self, eye: Vec3) -> u64 {
            let (mut tiles, mut quiet) = (0, 0);
            while quiet <= TerrainChange::Water.wait() {
                let n = self.draw(eye);
                tiles += n;
                quiet = if n == 0 { quiet + 1 } else { 0 };
                assert!(self.frame < 2000, "never done");
            }
            tiles
        }

        /// The blades kept, in order.
        fn blades(&self) -> Vec<Blade> {
            let grass = &self.renderer.grass;
            let (tiles, blades) = (grass.tiles.size(), grass.blades.size());
            let read = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("blade readback"),
                size: tiles + blades,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&grass.tiles, 0, &read, 0, tiles);
            enc.copy_buffer_to_buffer(&grass.blades, 0, &read, tiles, blades);
            self.queue.submit(Some(enc.finish()));
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            let data = read.slice(..).get_mapped_range();
            let tiles_of: &[[i32; 4]] = bytemuck::cast_slice(&data[..tiles as usize]);
            let of: &[[u32; 2]] = bytemuck::cast_slice(&data[tiles as usize..]);
            let mut out = vec![];
            for (i, held) in grass.window.held.iter().enumerate().filter(|(_, h)| h.known) {
                let [x, y, z, n] = tiles_of[i];
                assert_eq!(IVec2::new(x, z), held.tile * TILE, "a tile in another's place");
                out.extend(of[i * TILE_BLADES as usize..][..n as usize].iter().map(|&[at, shape]| {
                    let bits = |shift: u32, n: u32| ((at >> shift) & ((1 << n) - 1)) as i32;
                    ([x + bits(0, 10) - 64, y + bits(20, 12), z + bits(10, 10) - 64], shape)
                }));
            }
            out.sort_unstable();
            out
        }

        /// The blades found anew all at once, as from a new world.
        fn found_anew(&mut self, eye: Vec3) -> Vec<Blade> {
            self.renderer.grass.clear();
            assert_eq!(self.draw(eye), (TILES * TILES) as u64);
            self.blades()
        }
    }

    /// Turf at one height in every column.
    struct Plain(i32);

    impl FarTerrain for Plain {
        fn column(&self, shift: u32, _: i32, _: i32, cy: std::ops::Range<i32>) -> Vec<Option<Arc<Chunk>>> {
            let top = self.0 >> shift;
            let ground = |y: i32| {
                let mut w = World::with_chunks(IVec3::ONE);
                w.fill_box(IVec3::ZERO, IVec3::new(CHUNK, (top - y * CHUNK).min(CHUNK), CHUNK), ids::GRASS);
                w.shared_chunk(IVec3::ZERO).unwrap().clone()
            };
            cy.map(|y| (y * CHUNK < top).then(|| ground(y))).collect()
        }
        fn top(&self, _: IVec2, _: IVec2) -> i32 {
            self.0
        }
    }

    /// A box of the land built in, dug out and passed by: the tiles looked at
    /// again and those kept are together what a scan of everything finds.
    #[test]
    fn a_changed_patch_and_a_moving_window_match_a_scan_of_everything() {
        let size = IVec3::new(256, 64, 256);
        let mut world = World::with_chunks(size / CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
        // two surfaces over each other
        world.fill_box(IVec3::new(60, 21, 114), IVec3::new(140, 22, 200), ids::GRASS);
        let Some(mut m) = Meadow::new(&world, size) else { return };
        let eye = |x: f32| Vec3::new(x, 40.0, 88.0);
        m.settle(eye(84.0));
        let dry = m.blades();
        let columns = (size.x / SPACING).pow(2) as usize;
        assert!((columns / 20..columns * 3 / 4).contains(&dry.len()), "{} blades on {columns} columns", dry.len());
        let under = |b: &&Blade| (60..140).contains(&b.0[0]) && (114..200).contains(&b.0[2]) && b.0[1] == 8;
        assert!(dry.iter().filter(under).count() > 20 && dry.iter().filter(under).all(|b| b.1 & SHELTERED != 0), "the ledge shelters");
        assert!(dry.iter().any(|b| b.0[1] == 22 && b.1 & SHELTERED == 0), "and carries blades of its own");
        let (lo, hi) = (IVec3::new(96, 8, 96), IVec3::new(144, 40, 112));
        let bricks: Vec<_> =
            (lo.y / 8..hi.y / 8).flat_map(|y| (lo.z / 8..hi.z / 8).flat_map(move |z| (lo.x / 8..hi.x / 8).map(move |x| IVec3::new(x, y, z)))).collect();
        for (mat, x) in [(ids::PLANKS, 84.0), (ids::AIR, 84.0), (ids::PLANKS, 538.0), (ids::AIR, -62.0)] {
            world.fill_box(lo, hi, mat);
            let up = m.grid.update(&world, &bricks);
            m.renderer.apply_upload_as(&m.device, &m.queue, &m.grid, &up, TerrainChange::Ground);
            let scanned = m.settle(eye(x));
            assert!(scanned > 0 && scanned < (TILES * TILES) as u64 / 2, "{scanned} tiles scanned for a small box and a few metres");
            let kept = m.blades();
            assert!(kept == m.found_anew(eye(x)), "stale grass after {mat} at {x}");
            let inside = |b: &Blade| (lo.x..hi.x).contains(&b.0[0]) && (lo.z..hi.z).contains(&b.0[2]);
            assert_eq!(kept.iter().any(inside), mat == ids::AIR, "blades where the box is");
            if x == 84.0 && mat == ids::AIR {
                assert!(kept == dry, "the meadow is as it was");
            }
        }
    }

    /// The window reaches over x = 0 and z = 0 onto land of another height:
    /// every blade stands on the ground of its own column, step after step.
    #[test]
    fn blades_keep_to_their_own_ground_across_zero() {
        let (low, high) = (8, 40);
        let size = IVec3::new(1024, 128, 1024);
        let mut world = World::with_chunks(size / CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, low, size.z), ids::GRASS);
        let Some(mut m) = Meadow::new(&world, size) else { return };
        let near = near_level(size, &Plain(high), IVec2::ZERO, TILES * TILE, None, None).unwrap();
        m.renderer.set_lod(&m.device, &m.queue, Some(&Lod::default()));
        m.set_near(&near);
        for step in 0..4 {
            m.settle(Vec3::new(120.0 * step as f32 - 100.0, 60.0, 72.0 * step as f32 - 80.0));
            let all = m.blades();
            let home = |b: &&Blade| (0..size.x).contains(&b.0[0]) && (0..size.z).contains(&b.0[2]);
            assert!(all.iter().filter(home).count() > 1000);
            assert!(all.iter().filter(|b| !home(b)).count() > 1000);
            // (a blade over the border may lean out from a foot beyond it)
            for b in all.iter().filter(|b| b.0[0].abs() > LEAN && b.0[2].abs() > LEAN) {
                assert_eq!(b.0[1], if home(&b) { low } else { high }, "a blade at {:?} on step {step}", b.0);
            }
            // in tufts, with open turf between them
            let mut squares = std::collections::HashMap::<IVec2, u32>::new();
            let side = 3 * papinvox_core::RES / 2;
            for b in &all {
                *squares.entry(IVec2::new(b.0[0], b.0[2]).div_euclid(IVec2::splat(side))).or_default() += 1;
            }
            let full = squares.values().filter(|&&n| n >= 5).count();
            let within = (TILES * TILE / side).pow(2) as usize;
            assert!(full > 500 && squares.len() * 10 < within * 6, "{full} full squares, {} of {within} with any", squares.len());
        }
    }

    /// The land past the box replaced by a window moved along the same land
    /// keeps the blades it had there: only the tiles the old one did not
    /// reach are looked at again.
    #[test]
    fn moved_near_land_keeps_its_blades() {
        let size = IVec3::new(128, 64, 128);
        let mut world = World::with_chunks(size / CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
        let Some(mut m) = Meadow::new(&world, size) else { return };
        // (past the window of grass on every side, as the land is kept in play)
        let near = |x| near_level(size, &Plain(20), IVec2::new(x, 64), TILES * TILE / 2 + 64, None, None).unwrap();
        m.renderer.set_lod(&m.device, &m.queue, Some(&Lod::default()));
        m.set_near(&near(64));
        let eye = Vec3::new(60.0, 80.0, 44.0);
        m.settle(eye);
        let outside = |b: &&Blade| b.0[0] < 0 || b.0[2] < 0 || b.0[0] >= size.x || b.0[2] >= size.z;
        let first = m.blades();
        assert!(first.iter().filter(outside).count() > 1000);
        m.set_near(&near(64 + 200));
        let scanned = m.settle(eye);
        let moved = m.blades();
        assert!(moved != first, "the window reaches other land");
        assert!(moved == m.found_anew(eye), "the grass on the moved land differs from a scan of everything");
        assert!(scanned > 0 && scanned * 2 < (TILES * TILES) as u64, "{scanned} tiles looked at again");
    }

    /// A blade knows how the ground rises under it, to lean along it and not
    /// into it.
    #[test]
    fn blades_know_the_slope_they_stand_on() {
        let size = IVec3::new(256, 128, 256);
        let mut world = World::with_chunks(size / CHUNK);
        for x in 0..size.x {
            // level, then up by a cell every two
            world.fill_box(IVec3::new(x, 0, 0), IVec3::new(x + 1, 8 + (x - 128).max(0) / 2, size.z), ids::GRASS);
        }
        let Some(mut m) = Meadow::new(&world, size) else { return };
        m.settle(Vec3::new(128.0, 100.0, 128.0));
        let all = m.blades();
        let of = |x: std::ops::Range<i32>| all.iter().filter(move |b| x.contains(&b.0[0]) && (40..216).contains(&b.0[2])).map(|b| b.1 >> 24);
        assert!(of(40..100).count() > 100 && of(40..100).all(|s| s == 8 | 8 << 4), "level ground");
        assert!(of(160..216).count() > 100 && of(160..216).all(|s| s == 11 | 8 << 4), "a hillside");
    }

    /// Water that settled a cell above the grass, a thin gap of air between
    /// them, grows no blades: they would stand up out of it.
    #[test]
    fn no_blades_under_water_across_a_gap() {
        let size = IVec3::new(256, 64, 256);
        let scan = |pool: bool| {
            let mut world = World::with_chunks(size / CHUNK);
            world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
            if pool {
                world.fill_box(IVec3::new(80, 9, 80), IVec3::new(180, 12, 180), ids::WATER);
            }
            let mut m = Meadow::new(&world, size)?;
            m.settle(Vec3::new(84.0, 48.0, 88.0));
            // a blade grows on its foot's cell, up to `LEAN` from its root
            let of = |b: &Blade| {
                let deep = |v: i32, by: i32| (80 + by..180 - by).contains(&v);
                (deep(b.0[0], LEAN) && deep(b.0[2], LEAN), deep(b.0[0], -LEAN) && deep(b.0[2], -LEAN))
            };
            let all = m.blades();
            let under = all.iter().filter(|b| of(b).0).count();
            Some((under, all.into_iter().filter(|b| !of(b).1).collect::<Vec<_>>()))
        };
        let Some((dry, wet)) = scan(false).zip(scan(true)) else { return };
        assert!(dry.0 > 50, "{} blades where the pool goes", dry.0);
        assert_eq!(wet.0, 0);
        assert!(!wet.1.is_empty() && wet.1 == dry.1, "the meadow round the pool keeps its grass");
    }
}
