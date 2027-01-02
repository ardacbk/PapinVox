//! Trees in the wind (shaders/sway.wgsl): windows round the eye that say how
//! far everything in them is shown off its place. What the wind does is worked
//! out for every frame, how much the trees give way to it only when the land
//! there changed or the eye went on.

use super::*;
use glam::Vec2;

/// Groups of 4³ bricks across a window (`SWAY_N`), and the windows: one for
/// the fine cells and one for each of the first coarse levels
/// (`SWAY_LEVELS`).
const N: i32 = 96;
pub(crate) const WINDOWS: usize = 4;
/// Words of a window: a byte a group, and three words a column.
const WORDS: usize = (N * N * N / 4 + 3 * N * N) as usize;
/// A window keeps its place while the eye stays within a block of this many
/// of its groups.
const BLOCK: i32 = 4;
/// Cells across a group.
const GROUP_CELLS: i32 = 32;
/// Frames from one window that is measured because the land in it changed to
/// the next.
const REST: u32 = 4;

/// How far the gusts get while the wind goes a metre: they are slower than it
/// up where it blows freely.
const GUST_PACE: f32 = 0.8;

pub(crate) struct Winds {
    slots: Slots,
    /// Measure along x, y and z, then what the wind does.
    ways: [wgpu::ComputePipeline; 3],
    wind: wgpu::ComputePipeline,
    pub(crate) buf: wgpu::Buffer,
    pub(crate) state: Windows,
}

/// Where the windows are and what is known in them, and how the wind goes on.
#[derive(Default)]
pub(crate) struct Windows {
    /// Where the windows lie, as they were measured (groups, grid-local).
    at: [Option<IVec3>; WINDOWS],
    /// The block the eye was in then.
    eye: IVec3,
    /// Windows with land in them that changed since, the one whose turn is
    /// next, and the frames until then.
    due: [bool; WINDOWS],
    turn: usize,
    rest: u32,
    /// How far the gusts have gone (m), how far the tip of a tree goes
    /// (cells), and the time: of this frame and of the last.
    now: [f32; 4],
    before: [f32; 4],
}

impl Winds {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(device, "trees in the wind", wgpu::ShaderStages::COMPUTE, &[PARAMS, INDEX, POOL, PALETTE, LEVELS, NEAR_LAND, WINDS_OUT]);
        let layout = slots.pipeline_layout(device, &[]);
        let of = |entry| compute_pipeline(device, &layout, module, entry, cache);
        Self {
            ways: ["sway_across", "sway_up", "sway_along"].map(of),
            wind: of("sway_wind"),
            slots,
            buf: storage_buffer(device, "trees in the wind", WINDOWS * WORDS * 4),
            state: Windows::default(),
        }
    }

    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, &bound.clone().buffers([(WINDS_OUT, &self.buf)]))
    }

    /// Measure the windows `due`, and the wind in all of them.
    pub(crate) fn run(&self, cp: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup, due: &[usize]) {
        if self.state.now[2] <= 0.0 {
            return;
        }
        let rows = N as u32 / 8;
        cp.set_bind_group(0, group, &[]);
        for &s in due {
            for (pipeline, x) in self.ways.iter().zip([rows, rows / 4, rows / 4]) {
                cp.set_pipeline(pipeline);
                cp.dispatch_workgroups(x, rows, s as u32 + 1);
            }
        }
        cp.set_pipeline(&self.wind);
        cp.dispatch_workgroups(rows, rows, WINDOWS as u32);
    }
}

impl Windows {
    /// The land in cells `2^shift` fine ones across changed by `up`. (Only
    /// what holds still counts: it takes 0.4 ms to measure a window again, and
    /// a tower that goes up changes the land in every frame.)
    pub(crate) fn changed(&mut self, up: &Upload, shift: u32) {
        if let Some(changed) = self.due.get_mut(shift as usize) {
            *changed |= up.touched.iter().any(|t| t.still);
        }
    }

    /// All of the land is another.
    pub(crate) fn forget(&mut self) {
        self.at = [None; WINDOWS];
    }

    /// Go on to the time `time` (s) in a wind of `wind` m/s that takes the tip
    /// of a tree `reach` cells off its place.
    pub(crate) fn blow(&mut self, time: f32, wind: Vec2, reach: f32) {
        let [x, y, _, last] = self.now;
        let gone = Vec2::new(x, y) + wind * (GUST_PACE * (time - last));
        self.before = self.now;
        self.now = [gone.x, gone.y, reach, time];
        if self.before[2] <= 0.0 {
            self.before = self.now;
        }
    }

    /// How hard a gust blows at `m` (metres in the world) in a wind along
    /// `way` (a unit vector), 0 to 1: `wind_gust` of shaders/params.wgsl.
    pub(crate) fn gust(&self, m: Vec2, way: Vec2) -> f32 {
        let q = m - Vec2::new(self.now[0], self.now[1]);
        let (along, side) = (q.dot(way), q.x * way.y - q.y * way.x);
        let bend = 2.1 * (side * 0.083).sin() + 1.1 * (side * 0.197 + along * 0.041).sin();
        let wide = 0.5 + 0.5 * (along * 0.207 + bend).sin();
        let close = 0.5 + 0.5 * (along * 0.61 + 1.6 * (side * 0.29 + 1.0).sin() + 0.7 * bend).sin();
        wide * wide * (0.62 + 0.38 * close) * 0.85 + 0.15 * close
    }

    /// What the shaders know of it (`Params::gale`, `Params::gale_before`,
    /// `Params::eye_group`, `Params::sway_at`), and the windows to measure:
    /// for an eye at `eye` (grid-local cells), `there` the sizes of the
    /// coarse levels' cells that are drawn.
    pub(crate) fn place(&mut self, eye: Vec3, there: impl Fn(u32) -> bool) -> (Params, Vec<usize>) {
        let mut due = vec![];
        if self.now[2] > 0.0 {
            let block = (eye / (GROUP_CELLS * BLOCK) as f32).floor().as_ivec3();
            for (s, at) in self.at.iter_mut().enumerate() {
                let corner = (block >> s as i32) * BLOCK + (BLOCK - N) / 2;
                let wanted = (s == 0 || there(s as u32)).then_some(corner);
                // (the eye has its place in the first of them)
                if *at != wanted || s == 0 && self.eye != block {
                    *at = wanted;
                    self.due[s] = false;
                    due.extend(wanted.map(|_| s));
                }
            }
            self.eye = block;
            // While the land changes all the time each has its turn.
            self.rest = self.rest.saturating_sub(1);
            let next = (0..WINDOWS).map(|i| (self.turn + i) % WINDOWS).find(|&s| self.due[s] && self.at[s].is_some());
            if let Some(s) = next.filter(|_| due.is_empty() && self.rest == 0) {
                due.push(s);
                self.due[s] = false;
                (self.turn, self.rest) = (s + 1, REST);
            }
        }
        // from the coarsest on: each takes what lies past it from the next
        due.reverse();
        let params = Params {
            gale: self.now,
            gale_before: self.before,
            eye_group: self.eye.extend(0).to_array(),
            sway_at: self.at.map(|at| at.map_or([0; 4], |at| at.extend(1).to_array())),
            ..Default::default()
        };
        (params, due)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gust is 0 to 1 strong, neither end a rare one, and goes with the wind
    /// at [`GUST_PACE`] of its speed.
    #[test]
    fn gusts_go_with_the_wind() {
        let (wind, mut on) = (Vec2::new(5.0, -3.0), Windows::default());
        let way = wind.normalize();
        on.blow(10.0, wind, 20.0);
        let field =
            |on: &Windows, off: Vec2| -> Vec<f32> { (0..4000).map(|i| on.gust(Vec2::new((i % 80) as f32 * 1.3, (i / 80) as f32 * 1.7) + off, way)).collect() };
        let all = field(&on, Vec2::ZERO);
        assert!(all.iter().all(|g| (0.0..=1.0).contains(g)));
        let share = |f: &dyn Fn(f32) -> bool| all.iter().filter(|g| f(**g)).count() as f32 / all.len() as f32;
        assert!(share(&|g| g < 0.2) > 0.1 && share(&|g| g > 0.6) > 0.1, "{} calm, {} hard", share(&|g| g < 0.2), share(&|g| g > 0.6));
        on.blow(12.5, wind, 20.0);
        let later = field(&on, wind * GUST_PACE * 2.5);
        assert!(all.iter().zip(&later).all(|(a, b)| (a - b).abs() < 1e-2), "the gusts changed on their way");
    }

    /// Each window has the eye well inside it. What it holds is measured once,
    /// again when the eye went on, and the coarse ones first. Where the land
    /// changed they are measured one after the other, the first at once.
    #[test]
    fn windows_follow_the_eye_and_the_land() {
        let mut on = Windows::default();
        let there = |shift: u32| shift < 3;
        on.blow(1.0, Vec2::X, 0.0);
        assert!(on.place(Vec3::ZERO, there).1.is_empty(), "nothing moves, nothing is measured");
        on.blow(2.0, Vec2::X, 20.0);
        for eye in [Vec3::new(5000.0, 900.0, -7000.0), Vec3::new(-31.0, 40.0, 4097.0)] {
            let (p, due) = on.place(eye, there);
            assert_eq!(due, [2, 1, 0]);
            assert_eq!(p.sway_at[3], [0; 4], "no such level is drawn");
            for s in 0..3 {
                let [x, y, z, used] = p.sway_at[s];
                let at = (eye / (GROUP_CELLS << s) as f32).floor().as_ivec3() - IVec3::new(x, y, z);
                assert!(used == 1 && at.min_element() >= N / 2 - BLOCK && at.max_element() < N / 2 + BLOCK, "window {s}: the eye is in {at}");
            }
            assert!(on.place(eye, there).1.is_empty(), "nothing changed");
        }
        on.forget();
        assert_eq!(on.place(Vec3::new(-31.0, 40.0, 4097.0), there).1, [2, 1, 0]);
        on.due = [true; WINDOWS];
        let turns: Vec<_> = (0..3 * REST).map(|_| on.place(Vec3::new(-31.0, 40.0, 4097.0), there).1).collect();
        assert_eq!(turns.concat(), [0, 1, 2]);
        assert!(turns.iter().step_by(REST as usize).all(|t| t.len() == 1), "{turns:?}");
    }

    /// A block of leaves on snow in a storm, 2.7 m high, seen from near by: it
    /// moves, and there is never a hole in it, neither between two groups that
    /// went different ways nor where the beam of a tile skipped too much.
    #[test]
    fn a_crown_in_a_storm_has_no_holes() {
        use papinvox_core::material::ids;
        use papinvox_core::raycast::GpuGrid;
        use papinvox_core::world::{World, BRICK, CHUNK};
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the trees in the wind");
            return;
        };
        let size = IVec3::new(512, 256, 512);
        let mut world = World::with_chunks(size / CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 16, size.z), ids::SNOW);
        world.fill_box(IVec3::new(160, 16, 240), IVec3::new(352, 230, 300), ids::LEAVES);
        world.fill_box(IVec3::new(250, 16, 264), IVec3::new(262, 226, 276), ids::LOG);
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, size / BRICK);
        let (w, h) = (1280u32, 720u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&device, &queue, format, &grid, (w, h));
        let extent = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crown test"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let cam = Camera::look_at(Vec3::new(256.0, 120.0, 480.0), Vec3::new(256.0, 120.0, 300.0), 62.0);
        let mut frame = 0;
        // which pixels show leaves (a strong green: the snow is grey, the sky blue)
        let mut leaves = |time: f32, sway: f32| -> Vec<bool> {
            let s = FrameSettings {
                debug_mode: 4,
                time,
                sway,
                wind: Vec2::new(11.0, 5.0),
                clouds: 0.0,
                taa: false,
                grass: false,
                shafts: false,
                bloom: false,
                ..Default::default()
            };
            renderer.render(&device, &queue, &view, &cam, w as f32 / h as f32, &s, frame);
            frame += 1;
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("crown readback"),
                size: (w * h * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None };
            enc.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &read, layout }, extent);
            queue.submit(Some(enc.finish()));
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            let data = read.slice(..).get_mapped_range();
            data.chunks_exact(4).map(|p| p[1] > p[2] && (p[1] - p[0].min(p[2]).min(p[1])) as u32 * 4 > p[1] as u32).collect()
        };
        let still = leaves(1.0, 0.0);
        let later = leaves(4.0, 0.0);
        let other = still.iter().zip(&later).filter(|(a, b)| a != b).count();
        assert_eq!(other, 0, "pixels of what does not sway that changed");
        let count = |a: &[bool]| a.iter().filter(|l| **l).count();
        assert!((200_000..700_000).contains(&count(&still)), "{} pixels of leaves", count(&still));
        // (3.3 pixels a cell; no part of it goes 20 cells far)
        let (x, y) = (w as usize / 2 - 240..w as usize / 2 + 240, h as usize / 2 - 260..h as usize / 2 + 300);
        let (mut last, mut moved) = (still, 0);
        for k in 0..14 {
            let now = leaves(5.0 + 0.37 * k as f32, 1.0);
            let holes = y.clone().flat_map(|y| x.clone().map(move |x| (x, y))).filter(|&(x, y)| !now[x + y * w as usize]).count();
            assert_eq!(holes, 0, "holes in it at frame {k}");
            moved += usize::from(now.iter().zip(&last).filter(|(a, b)| a != b).count() > 300);
            last = now;
        }
        assert!(moved >= 12, "it moved in {moved} of 14 frames");
    }
}
