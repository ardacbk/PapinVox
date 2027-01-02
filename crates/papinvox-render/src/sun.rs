//! The sun's light on the land: maps of the land as the sun sees it
//! (sun.wgsl). Each map is of one moment. While the day goes on the next one
//! is traced behind the ones in use, a few tiles a frame, and the light goes
//! over from one whole map to the next bit by bit: nothing jumps, and a
//! frame costs the same whatever the sun does.

use super::*;
use glam::IVec2;
use papinvox_core::raycast::Touched;

/// Texels across a cascade (sun.wgsl `SUN_N`).
const MAP_N: i32 = 1024;
/// Cascades of a map, each twice as wide as the one before (sun.wgsl
/// `SUN_CASCADES`), and metres across the first (`SUN_SPAN_M`): texels of
/// 7 cm to 36 m from the eye, the last reaches 2.3 km.
const CASCADES: usize = 7;
const SPAN_M: f32 = 72.0;
/// Maps are traced by tiles of so many texels a side (`SUN_TILE`), a
/// workgroup each; windows move by whole tiles.
const TILE: i32 = 8;
const TILES: i32 = MAP_N / TILE;
/// Workgroups of a dispatch along x (`SUN_TILE_ROW`).
const TILE_ROW: u32 = 1024;
/// The two maps the light goes over between, and the next.
const MAPS: usize = 3;
/// Frames the light takes to go over from a map to the next, and the next to
/// be traced meanwhile. At 60 frames a second a day of 24 minutes turns
/// 0.53 degrees in that time, the width of the sun.
const FRAMES: u32 = 128;
/// The same when the light turned by more than `HASTE_DEG` at once (the
/// clock was set, the moon took over).
const HASTE_FRAMES: u32 = 8;
const HASTE_DEG: f32 = 2.0;
/// Tiles traced in a frame, whatever goes on: first those of the maps in use
/// where the land changed, then the next map's. While there is much of the
/// first the light only takes longer to go over. (What comes into view is
/// traced on top, and the light set to another hour does not wait.)
const TILES_A_FRAME: usize = 1024;
/// Of them, those the next map gets at the least.
const NEXT_TILES: usize = 256;

pub(crate) const SUN_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
pub(crate) const SUN_GLASS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuMap {
    s: [f32; 4],
    u: [f32; 4],
    v: [f32; 4],
    anchor: [f32; 4],
    corners: [[i32; 4]; CASCADES],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSuns {
    maps: [GpuMap; MAPS],
    shown: [i32; 4],
    blend: [f32; 4],
}

/// A tile to trace: its place in its lattice (tiles), its cascade and map.
type Job = [i32; 4];

/// Which tiles of a cascade have to be traced (one bit each).
#[derive(Clone)]
struct Tiles([u64; (TILES * TILES / 64) as usize]);

/// The land as the sun saw it at one moment.
struct Map {
    sun: Vec3,
    u: Vec3,
    v: Vec3,
    /// The point its lattice is measured from: whole grid-local cells.
    anchor: Vec3,
    /// Low corners of the cascades' windows, tiles.
    corners: [IVec2; CASCADES],
    stale: Vec<Tiles>,
    left: usize,
}

/// Cells across a texel of cascade `c`.
fn texel(c: usize) -> f32 {
    SPAN_M / papinvox_core::VOXEL_M / MAP_N as f32 * (1 << c) as f32
}

impl Map {
    /// Nothing of it traced yet.
    fn new(sun: Vec3, eye: Vec3) -> Self {
        let helper = if sun.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
        let u = sun.cross(helper).normalize();
        let whole = Tiles([u64::MAX; (TILES * TILES / 64) as usize]);
        let mut map = Self {
            sun,
            u,
            v: sun.cross(u),
            anchor: eye.round(),
            corners: [IVec2::ZERO; CASCADES],
            stale: vec![whole; CASCADES],
            left: CASCADES * (TILES * TILES) as usize,
        };
        map.corners = std::array::from_fn(|c| map.corner(c, eye));
        map
    }

    fn corner(&self, c: usize, eye: Vec3) -> IVec2 {
        let d = eye - self.anchor;
        let at = glam::Vec2::new(d.dot(self.u), d.dot(self.v)) / (texel(c) * TILE as f32);
        at.round().as_ivec2() - TILES / 2
    }

    /// Where tile `t` of a cascade is stored.
    fn slot(t: IVec2) -> (usize, u64) {
        let t = t & (TILES - 1);
        let i = (t.x + t.y * TILES) as usize;
        (i / 64, 1 << (i % 64))
    }

    fn mark(&mut self, c: usize, t: IVec2) {
        let (word, bit) = Self::slot(t);
        let word = &mut self.stale[c].0[word];
        self.left += usize::from(*word & bit == 0);
        *word |= bit;
    }

    fn clear(&mut self, c: usize, t: IVec2) {
        let (word, bit) = Self::slot(t);
        let word = &mut self.stale[c].0[word];
        self.left -= usize::from(*word & bit != 0);
        *word &= !bit;
    }

    /// The windows go with the eye. What comes into view is not in the map
    /// at all: `seen` hears of it tile by tile, to be traced at once.
    fn follow(&mut self, eye: Vec3, mut seen: impl FnMut(&mut Self, usize, IVec2)) {
        for c in 0..CASCADES {
            let (old, new) = (self.corners[c], self.corner(c, eye));
            if old == new {
                continue;
            }
            self.corners[c] = new;
            let had = |t: IVec2| t.cmpge(old).all() && t.cmplt(old + TILES).all();
            for y in new.y..new.y + TILES {
                // (a row that stays has new tiles at one end)
                let stays = (old.y..old.y + TILES).contains(&y) && (new.x - old.x).abs() < TILES;
                let xs = match new.x - old.x {
                    0 if stays => 0..0,
                    d if stays && d > 0 => old.x + TILES..new.x + TILES,
                    _ if stays => new.x..old.x,
                    _ => new.x..new.x + TILES,
                };
                for t in xs.map(|x| IVec2::new(x, y)).filter(|&t| !had(t)) {
                    seen(self, c, t);
                }
            }
        }
    }

    /// The land in `[lo, hi)` (grid-local cells) changed: so did what the
    /// rays through it find, in the cascades from `first` on.
    fn changed(&mut self, lo: Vec3, hi: Vec3, first: usize) {
        let (centre, half) = ((lo + hi) * 0.5 - self.anchor, (hi - lo) * 0.5);
        let across = |axis: Vec3| (axis.dot(centre), axis.abs().dot(half));
        let ((x, rx), (y, ry)) = (across(self.u), across(self.v));
        for c in first..CASCADES {
            let size = texel(c) * TILE as f32;
            let a = IVec2::new(((x - rx) / size).floor() as i32, ((y - ry) / size).floor() as i32).max(self.corners[c]);
            let b = IVec2::new(((x + rx) / size).floor() as i32, ((y + ry) / size).floor() as i32).min(self.corners[c] + TILES - 1);
            for ty in a.y..=b.y {
                for tx in a.x..=b.x {
                    self.mark(c, IVec2::new(tx, ty));
                }
            }
        }
    }

    /// Up to `n` of the tiles to trace, the nearest cascades first, as jobs
    /// for map `m`.
    fn take(&mut self, n: usize, m: usize, jobs: &mut Vec<Job>) {
        let mut n = n.min(self.left);
        self.left -= n;
        for (c, tiles) in self.stale.iter_mut().enumerate() {
            for (w, word) in tiles.0.iter_mut().enumerate() {
                while *word != 0 && n > 0 {
                    let i = w as i32 * 64 + word.trailing_zeros() as i32;
                    *word &= *word - 1;
                    n -= 1;
                    // (the tile of the window that is stored there)
                    let at = IVec2::new(i % TILES, i / TILES);
                    let t = self.corners[c] + ((at - self.corners[c]) & (TILES - 1));
                    jobs.push([t.x, t.y, c as i32, m as i32]);
                }
            }
            if n == 0 {
                return;
            }
        }
    }

    fn gpu(&self) -> GpuMap {
        GpuMap {
            s: self.sun.extend(0.0).to_array(),
            u: self.u.extend(0.0).to_array(),
            v: self.v.extend(0.0).to_array(),
            anchor: self.anchor.extend(0.0).to_array(),
            corners: self.corners.map(|c| [c.x * TILE, c.y * TILE, 0, 0]),
        }
    }
}

/// The light on its way from one map to another.
struct Passage {
    /// Frames until it has arrived.
    left: u32,
    /// How far it has come, 0 to 1.
    blend: f32,
    /// The map traced meanwhile, if there is to be another after this one.
    next: Option<usize>,
}

/// The maps, by what they serve for now.
struct Sky {
    maps: [Option<Map>; MAPS],
    /// The light goes from this one to that one (the same: it has arrived).
    from: usize,
    to: usize,
    passage: Option<Passage>,
    /// The land changed all over since the newest map was begun.
    outdated: bool,
}

impl Sky {
    fn new(sun: Vec3, eye: Vec3) -> Self {
        Self { maps: [Some(Map::new(sun, eye)), None, None], from: 0, to: 0, passage: None, outdated: false }
    }

    fn newest(&self) -> &Map {
        let i = self.passage.as_ref().and_then(|p| p.next).unwrap_or(self.to);
        self.maps[i].as_ref().expect("a map in use")
    }

    /// The next frame, with the light from `sun` and the eye at `eye`: what
    /// to trace before it is drawn.
    fn step(&mut self, sun: Vec3, eye: Vec3) -> Vec<Job> {
        if self.passage.as_ref().is_some_and(|p| p.left == 0) {
            let next = self.passage.take().and_then(|p| p.next);
            self.from = self.to;
            self.to = next.unwrap_or(self.to);
        }
        let turned = self.newest().sun.dot(sun).clamp(-1.0, 1.0).acos().to_degrees();
        let new = self.newest().sun != sun || self.outdated;
        if self.passage.is_none() && (new || self.from != self.to) {
            let free = (0..MAPS).find(|&i| i != self.from && i != self.to).expect("three maps");
            if new {
                self.maps[free] = Some(Map::new(sun, eye));
                self.outdated = false;
            }
            self.passage = Some(Passage { left: FRAMES, blend: 0.0, next: new.then_some(free) });
        }
        let mut jobs = vec![];
        let mut room = TILES_A_FRAME - NEXT_TILES;
        let shown = [self.to, self.from];
        let shown = &shown[..if self.from == self.to { 1 } else { 2 }];
        for (n, &i) in shown.iter().enumerate() {
            let map = self.maps[i].as_mut().expect("a map in use");
            map.follow(eye, |map, c, t| {
                map.clear(c, t);
                jobs.push([t.x, t.y, c as i32, i as i32]);
            });
            let fresh = map.left == CASCADES * (TILES * TILES) as usize;
            let some = if fresh { map.left } else { map.left.min(room / (shown.len() - n)) };
            map.take(some, i, &mut jobs);
            room = room.saturating_sub(some);
        }
        if let Some(p) = &mut self.passage {
            let haste = turned > HASTE_DEG;
            if haste {
                p.left = p.left.min(HASTE_FRAMES);
            }
            if let Some(i) = p.next {
                let map = self.maps[i].as_mut().expect("the next map");
                map.follow(eye, Map::mark);
                if !haste {
                    p.left = p.left.max(map.left.div_ceil(room + NEXT_TILES) as u32);
                }
                map.take(map.left.div_ceil(p.left as usize), i, &mut jobs);
            }
            p.blend += (1.0 - p.blend) / p.left as f32;
            p.left -= 1;
        }
        jobs
    }

    fn gpu(&self, jobs: usize) -> GpuSuns {
        let blend = self.passage.as_ref().map_or(0.0, |p| p.blend);
        GpuSuns {
            maps: std::array::from_fn(|i| self.maps[i].as_ref().map(Map::gpu).unwrap_or_default()),
            shown: [self.from as i32, self.to as i32, jobs as i32, 0],
            blend: [blend, 0.0, 0.0, 0.0],
        }
    }
}

pub(crate) struct Sun {
    slots: Slots,
    pipeline: wgpu::ComputePipeline,
    map_views: [wgpu::TextureView; 2],
    /// Glass on the way to the sun, a texel each without any registered.
    glass_views: [wgpu::TextureView; 2],
    params: wgpu::Buffer,
    tiles: wgpu::Buffer,
    sky: Option<Sky>,
}

/// A texture of `layers` square layers: its views for reading and writing.
fn layered(device: &wgpu::Device, label: &str, size: u32, layers: usize, format: wgpu::TextureFormat) -> [wgpu::TextureView; 2] {
    use wgpu::TextureUsages as U;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers as u32 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: U::STORAGE_BINDING | U::TEXTURE_BINDING,
        view_formats: &[],
    });
    [U::TEXTURE_BINDING, U::STORAGE_BINDING].map(|usage| {
        texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), usage: Some(usage), ..Default::default() })
    })
}

impl Sun {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(
            device,
            "sun map",
            wgpu::ShaderStages::COMPUTE,
            &[PARAMS, INDEX, POOL, PALETTE, BODIES, SUN_MAP_OUT, SUN_MAPS, SUN_TILES, LEVELS, NEAR_LAND, WINDS, SUN_GLASS_OUT, LOOK_NOISE, LOOK_SAMPLER],
        );
        let map_views = layered(device, "sun maps", MAP_N as u32, MAPS * CASCADES, SUN_MAP_FORMAT);
        let glass_views = layered(device, "glass before the sun", if any_finish() { MAP_N as u32 } else { 1 }, MAPS, SUN_GLASS_FORMAT);
        Self {
            pipeline: compute_pipeline(device, &slots.pipeline_layout(device, &[]), module, "sun_depth", cache),
            slots,
            map_views,
            glass_views,
            params: uniform_buffer::<GpuSuns>(device, "sun maps"),
            tiles: storage_buffer(device, "sun map tiles", MAPS * CASCADES * (TILES * TILES) as usize * size_of::<Job>()),
            sky: None,
        }
    }

    /// What the passes read of it.
    pub(crate) fn bind<'a>(&'a self, bound: Bound<'a>) -> Bound<'a> {
        bound.views([(SUN_MAP, &self.map_views[0]), (SUN_GLASS, &self.glass_views[0])]).buffers([(SUN_MAPS, &self.params)])
    }

    /// The group to trace it with.
    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        let bound = bound.clone().views([(SUN_MAP_OUT, &self.map_views[1]), (SUN_GLASS_OUT, &self.glass_views[1])]).buffers([(SUN_TILES, &self.tiles)]);
        self.slots.group(device, &bound)
    }

    /// Trace everything again next frame.
    pub(crate) fn forget(&mut self) {
        self.sky = None;
    }

    /// The land changed in these boxes, moved by `offset` and then `scale`
    /// times as large in grid-local cells: a coarse level of it, unless
    /// `scale` is 1. Where water runs is nothing to the sun.
    pub(crate) fn changed(&mut self, touched: &[Touched], offset: IVec3, scale: i32) {
        let maps = self.sky.iter_mut().flat_map(|sky| sky.maps.iter_mut().flatten());
        for map in maps {
            for t in touched.iter().filter(|t| t.shape) {
                let [lo, hi] = [t.lo, t.hi].map(|p| ((p + offset) * scale).as_vec3());
                map.changed(lo, hi, usize::from(scale > 1));
            }
        }
    }

    /// The land round the eye was replaced or extended: what it shades now
    /// comes in with the next map.
    pub(crate) fn land_changed(&mut self) {
        if let Some(sky) = &mut self.sky {
            sky.outdated = true;
        }
    }

    /// Bring the maps up to this frame, for the light from there and the eye
    /// (None: nothing reads them). Returns whether a pass ran.
    pub(crate) fn update(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        group: &wgpu::BindGroup,
        light: Option<(Vec3, Vec3)>,
        timer: Option<&GpuTimer>,
    ) -> bool {
        let Some((sun, eye)) = light else {
            self.sky = None;
            return false;
        };
        let sun = sun.normalize();
        let sky = self.sky.get_or_insert_with(|| Sky::new(sun, eye));
        let jobs = sky.step(sun, eye);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&sky.gpu(jobs.len())));
        if jobs.is_empty() {
            return false;
        }
        queue.write_buffer(&self.tiles, 0, bytemuck::cast_slice(&jobs));
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sun maps"),
            timestamp_writes: timer.map(|t| t.compute(Timed::Trace, true, false)),
        });
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, group, &[]);
        let n = jobs.len() as u32;
        cp.dispatch_workgroups(n.min(TILE_ROW), n.div_ceil(TILE_ROW), 1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The light at frame `f` of a day of 24 minutes.
    fn sun(f: u32) -> Vec3 {
        let turned = std::f32::consts::TAU * f as f32 / (24.0 * 60.0 * 60.0);
        Vec3::new((0.6 + turned).cos(), (0.6 + turned).sin(), 0.3).normalize()
    }

    /// Where the light comes from in the picture: between the two maps shown.
    fn shown(sky: &Sky) -> Vec3 {
        let of = |i: usize| sky.maps[i].as_ref().expect("a map in use").sun;
        of(sky.from).lerp(of(sky.to), sky.passage.as_ref().map_or(0.0, |p| p.blend))
    }

    #[test]
    fn the_light_goes_with_the_sun_evenly() {
        let eye = Vec3::new(400.0, 90.0, -700.0);
        let mut sky = Sky::new(sun(0), eye);
        sky.step(sun(0), eye);
        let pace = (sun(1) - sun(0)).length();
        let mut last = shown(&sky);
        for f in 1..6 * FRAMES {
            let jobs = sky.step(sun(f), eye);
            assert!(jobs.len() <= TILES_A_FRAME, "{} tiles in frame {f}", jobs.len());
            let now = shown(&sky);
            if f > 3 * FRAMES {
                let step = (now - last).length() / pace;
                assert!((0.8..1.25).contains(&step), "frame {f}: {step:.2} of the sun's own pace");
                assert!(now.angle_between(sun(f)).to_degrees() < 2.0);
            }
            last = now;
        }
    }

    #[test]
    fn under_a_still_sun_nothing_is_traced() {
        let eye = Vec3::new(3.0, 90.0, 5.0);
        let mut sky = Sky::new(sun(0), eye);
        assert_eq!(sky.step(sun(0), eye).len(), CASCADES * (TILES * TILES) as usize);
        for _ in 0..FRAMES {
            assert!(sky.step(sun(0), eye).is_empty());
        }
    }

    #[test]
    fn what_comes_into_view_is_traced_at_once_and_only_that() {
        let mut eye = Vec3::new(3.0, 90.0, 5.0);
        let mut sky = Sky::new(sun(0), eye);
        sky.step(sun(0), eye);
        for step in [Vec3::new(30.0, 0.0, 0.0), Vec3::new(-7.0, 12.0, 55.0), Vec3::new(9000.0, 0.0, 0.0)] {
            let had = sky.maps[0].as_ref().unwrap().corners;
            eye += step;
            let jobs = sky.step(sun(0), eye);
            let corners = sky.maps[0].as_ref().unwrap().corners;
            let within = |low: IVec2, t: IVec2| t.cmpge(low).all() && t.cmplt(low + TILES).all();
            let new: usize = (0..CASCADES).map(|c| (0..TILES * TILES).filter(|i| !within(had[c], corners[c] + IVec2::new(i % TILES, i / TILES))).count()).sum();
            assert_eq!(jobs.len(), new);
            assert!(jobs.iter().all(|j| within(corners[j[2] as usize], IVec2::new(j[0], j[1])) && !within(had[j[2] as usize], IVec2::new(j[0], j[1]))));
        }
    }

    /// Land that changes all the time takes its share of a frame and no more,
    /// and the light still gets on.
    #[test]
    fn changing_land_reaches_the_maps_within_the_frames_budget() {
        let eye = Vec3::ZERO;
        let mut sky = Sky::new(sun(0), eye);
        sky.step(sun(0), eye);
        let mut arrived = 0;
        for f in 1..10 * FRAMES {
            for map in sky.maps.iter_mut().flatten() {
                map.changed(Vec3::new(-200.0, -20.0, -200.0), Vec3::new(200.0, 20.0, 200.0), 0);
            }
            let to = sky.to;
            let jobs = sky.step(sun(f), eye);
            assert!(jobs.len() <= TILES_A_FRAME, "{} tiles in frame {f}", jobs.len());
            assert!(jobs.iter().any(|j| j[3] as usize == sky.to), "a map in use gets some in every frame");
            arrived += u32::from(sky.to != to);
        }
        assert!(arrived >= 3, "{arrived} maps in ten times what one takes");
        // once it is left alone, all of it is traced
        let last = sun(10 * FRAMES);
        for _ in 0..3 * FRAMES {
            sky.step(last, eye);
        }
        assert!([sky.to, sky.from].iter().all(|&i| sky.maps[i].as_ref().unwrap().left == 0));
    }

    #[test]
    fn a_change_marks_the_tiles_its_shadow_starts_from() {
        let mut map = Map::new(sun(0), Vec3::ZERO);
        let whole = map.left;
        map.take(whole, 0, &mut vec![]);
        assert_eq!(map.left, 0);
        let (lo, hi) = (Vec3::new(40.0, 10.0, -30.0), Vec3::new(48.0, 18.0, -22.0));
        map.changed(lo, hi, 0);
        let mut jobs = vec![];
        map.take(whole, 0, &mut jobs);
        for c in 0..CASCADES {
            for i in 0..8 {
                let corner = Vec3::new([lo.x, hi.x][i & 1], [lo.y, hi.y][i >> 1 & 1], [lo.z, hi.z][i >> 2]) - map.anchor;
                let t = (glam::Vec2::new(corner.dot(map.u), corner.dot(map.v)) / (texel(c) * TILE as f32)).floor().as_ivec2();
                assert!(jobs.contains(&[t.x, t.y, c as i32, 0]), "cascade {c}: no tile {t}");
            }
        }
        // (a box of 10 cm is nowhere more than a few tiles)
        assert!(jobs.len() < 60, "{} tiles", jobs.len());
    }
}
