//! Reflections and the sun map: the second trace that colours mirror-like
//! water, and the shadow map of the sun for the light shafts.

use super::*;

/// Screen-space water reflections (trace.wgsl `reflect_ssr`): the trace
/// leaves each grazing water pixel's reflection ray in the depth texture,
/// this pass walks it over a copy of the traced image and adds the colour.
///
/// The same pass lays the haze and light shafts over every pixel: `sun_depth`
/// first traces the sun-space depth map they read (trace.wgsl).
pub(crate) struct Reflect {
    slots: Slots,
    pipeline: wgpu::ComputePipeline,
    /// The traced picture, read while the pass writes it.
    pub(crate) copy: wgpu::Texture,
    pub(crate) copy_view: wgpu::TextureView,
    map_slots: Slots,
    map_pipeline: wgpu::ComputePipeline,
    front: SunMap,
    /// The map for where the sun has gone meanwhile, traced a band a frame
    /// while the front one serves, then copied over it.
    back: SunMap,
    fill: Option<Fill>,
    /// Window corner and sun direction the map was last traced for.
    pub(crate) map_last: Option<([i32; 2], Vec3)>,
    /// Next band of rows to refresh.
    map_band: i32,
    bands_left: i32,
    /// The sweep under way follows the land past the grid, not an edit: the
    /// texels it has not reached yet still serve.
    sweep_soft: bool,
    dirty_cells: Option<(IVec3, IVec3)>,
    last_steps: Option<i32>,
    last_light: Option<Vec3>,
    ground_valid: bool,
}

/// A sun map on the GPU.
struct SunMap {
    map: wgpu::Texture,
    map_view: wgpu::TextureView,
    /// Glass on the way to the sun (trace.wgsl `sun_glass`), a texel without
    /// any glass registered.
    glass: wgpu::Texture,
    glass_view: wgpu::TextureView,
    /// Which texels to trace this frame (trace.wgsl SunJobs).
    jobs: wgpu::Buffer,
}

impl SunMap {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        use wgpu::TextureUsages as U;
        let make = |n| texture(device, label, (n, n), SUN_MAP_FORMAT, U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_SRC | U::COPY_DST);
        let (map, glass) = (make(SUN_MAP_N), make(if any_finish() { SUN_MAP_N } else { 1 }));
        Self {
            map_view: map.create_view(&Default::default()),
            map,
            glass_view: glass.create_view(&Default::default()),
            glass,
            jobs: uniform_buffer::<SunJobs>(device, label),
        }
    }

    /// What the pass that traces it is bound to.
    fn traced<'a>(&'a self, bound: Bound<'a>) -> Bound<'a> {
        bound.views([(SUN_MAP_OUT, &self.map_view), (SUN_GLASS_OUT, &self.glass_view)]).buffers([(SUN_JOBS, &self.jobs)])
    }
}

/// The groups to trace the two maps with, and to lay the reflections and the
/// haze over the picture.
pub(crate) struct ReflectGroups {
    maps: [wgpu::BindGroup; 2],
    picture: wgpu::BindGroup,
}

/// The back map under way: its corner, its sun and how many bands are done.
#[derive(Clone, Copy, Debug)]
struct Fill {
    corner: [i32; 2],
    direction: Vec3,
    bands: i32,
    /// The land past the grid changed after some of its bands: swept again
    /// once it is in front, as the front map would have been.
    land_changed: bool,
}

impl Fill {
    /// The jobs of its next band, and of the cells between the bounds
    /// `dirty` in the bands already done.
    fn next_band(&mut self, dirty: Option<(IVec3, IVec3)>) -> SunJobs {
        let n = SUN_MAP_N as i32;
        let band = |bands: i32| {
            let [x, y] = self.corner;
            let mut jobs = SunJobs { window: [x, y, 1, n * SUN_MAP_BAND], direction: self.direction.extend(0.0).to_array(), ..Default::default() };
            jobs.rects[0] = [x, y + bands * SUN_MAP_BAND, n, SUN_MAP_BAND];
            jobs
        };
        let mut jobs = band(self.bands);
        if dirty.is_some_and(|bounds| !jobs.refresh_cells(bounds)) {
            // too much of it is stale: from the beginning
            jobs = band(0);
            self.bands = 0;
            self.land_changed = false;
        }
        self.bands += 1;
        jobs
    }
}

pub(crate) const SUN_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// Texels across the sun-space depth map (trace.wgsl SUN_MAP_N).
pub(crate) const SUN_MAP_N: u32 = 1024;
/// Metres the sun map spans (trace.wgsl SUN_MAP_M).
pub(crate) const SUN_MAP_M: f32 = 72.0;
/// How far the sun turns (degrees) before a back map is begun for where it
/// is now: a day of 24 minutes turns it this far in 0.4 s, and a shadow
/// 20 m long moves 3.5 cm.
const SUN_MAP_TURN_DEG: f32 = 0.1;
/// How far behind the sun the map may lag while the ground takes its
/// shadows from it (exact rays past that): room for a back map of 8 frames
/// at 20 frames a second in a day of 10 minutes.
const SUN_MAP_LAG_DEG: f32 = 0.5;
/// Rows of the sun map traced again each frame: all of it every 8 frames.
pub(crate) const SUN_MAP_BAND: i32 = SUN_MAP_N as i32 / 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SunJobs {
    pub(crate) window: [i32; 4],
    pub(crate) rects: [[i32; 4]; 4],
    pub(crate) direction: [f32; 4],
}

fn sun_axes(s: Vec3) -> (Vec3, Vec3) {
    let helper = if s.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let u = s.cross(helper).normalize();
    (u, s.cross(u))
}

impl SunJobs {
    /// Recast only rays that could cross an edited cell. Large regions use
    /// the existing band budget; a nearby pickaxe stroke fits in one frame.
    fn refresh_cells(&mut self, (lo, hi): (IVec3, IVec3)) -> bool {
        let n = SUN_MAP_N as i32;
        if self.rects[0][2..] == [n, n] {
            return true;
        }
        let (u, v) = sun_axes(Vec3::from_slice(&self.direction));
        let centre = (lo.as_vec3() + hi.as_vec3()) * 0.5;
        let half = (hi - lo).as_vec3() * 0.5;
        let texel = SUN_MAP_M * 10.0 * papinvox_core::RES as f32 / n as f32;
        let range = |axis: Vec3, origin| {
            let c = axis.dot(centre);
            let r = axis.abs().dot(half);
            let min = (((c - r) / texel).floor() as i32 - 1).max(origin);
            let max = (((c + r) / texel).ceil() as i32 + 1).min(origin + n);
            (min, (max - min).max(0))
        };
        let (x, w) = range(u, self.window[0]);
        let (y, h) = range(v, self.window[1]);
        if w == 0 || h == 0 {
            return true;
        }
        let count = self.window[2] as usize;
        if count == self.rects.len() || w * h > n * SUN_MAP_BAND {
            return false;
        }
        self.rects[count] = [x, y, w, h];
        self.window[2] += 1;
        self.window[3] += w * h;
        true
    }
}

/// The texels of the wrap-around sun map to trace for a camera at `cam`
/// (grid-local cells), given what was traced before: everything when the
/// sun turned or the camera jumped, else the strips that came into view and
/// optionally one stale band. Returns the jobs and the new window corner.
pub(crate) fn sun_map_jobs(sun: Vec3, cam: Vec3, last: Option<([i32; 2], Vec3)>, band: Option<i32>) -> (SunJobs, [i32; 2]) {
    let current = sun.normalize();
    // Retained texels are depths in one sun-space basis. Keep that basis
    // for both the lookup and newly exposed strips until a full retrace.
    let reused = last.filter(|(_, anchor)| anchor.dot(current) > 0.99985);
    let s = reused.map_or(current, |(_, anchor)| anchor);
    let (u, v) = sun_axes(s);
    let texel = SUN_MAP_M * 10.0 * papinvox_core::RES as f32 / SUN_MAP_N as f32;
    let n = SUN_MAP_N as i32;
    let o = [(cam.dot(u) / texel).floor() as i32 - n / 2, (cam.dot(v) / texel).floor() as i32 - n / 2];
    let mut rects = Vec::new();
    match reused {
        Some((lo, _)) if (o[0] - lo[0]).abs() < n && (o[1] - lo[1]).abs() < n => {
            let (dx, dy) = (o[0] - lo[0], o[1] - lo[1]);
            if dx > 0 {
                rects.push([lo[0] + n, o[1], dx, n]);
            } else if dx < 0 {
                rects.push([o[0], o[1], -dx, n]);
            }
            if dy > 0 {
                rects.push([o[0], lo[1] + n, n, dy]);
            } else if dy < 0 {
                rects.push([o[0], o[1], n, -dy]);
            }
            if let Some(band) = band {
                // Refresh physical texture rows. Moving the window between
                // frames must not cause a stale row to miss the sweep.
                let start = (band - o[1]).rem_euclid(n);
                let first = SUN_MAP_BAND.min(n - start);
                rects.push([o[0], o[1] + start, n, first]);
                if first < SUN_MAP_BAND {
                    rects.push([o[0], o[1], n, SUN_MAP_BAND - first]);
                }
            }
        }
        _ => rects.push([o[0], o[1], n, n]),
    }
    let mut jobs = SunJobs { window: [o[0], o[1], rects.len() as i32, 0], direction: s.extend(0.0).to_array(), ..Default::default() };
    for (i, r) in rects.iter().enumerate() {
        jobs.rects[i] = *r;
        jobs.window[3] += r[2] * r[3];
    }
    (jobs, o)
}

impl Reflect {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, fire: &wgpu::BindGroupLayout, size: (u32, u32)) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let slots = Slots::new(
            device,
            "water reflections",
            compute,
            &[PARAMS, INDEX, POOL, HDR_OUT, DEPTH, PICTURE, LOOK_NOISE, LOOK_SAMPLER, SUN_MAP, SUN_JOBS, LIGHTS, LIGHT_GRID, LEVELS, NEAR_LAND, Z, SUN_GLASS],
        );
        let map_slots = Slots::new(
            device,
            "sun map",
            compute,
            &[PARAMS, INDEX, POOL, PALETTE, BODIES, SUN_MAP_OUT, SUN_JOBS, LEVELS, NEAR_LAND, SUN_GLASS_OUT, LOOK_NOISE, LOOK_SAMPLER],
        );
        let (copy, copy_view) = Self::source(device, size);
        Self {
            pipeline: compute_pipeline(device, &slots.pipeline_layout(device, &[fire]), module, "reflect_ssr"),
            slots,
            copy,
            copy_view,
            map_pipeline: compute_pipeline(device, &map_slots.pipeline_layout(device, &[]), module, "sun_depth"),
            map_slots,
            front: SunMap::new(device, "sun map"),
            back: SunMap::new(device, "next sun map"),
            fill: None,
            map_last: None,
            map_band: 0,
            bands_left: 0,
            sweep_soft: false,
            dirty_cells: None,
            last_steps: None,
            last_light: None,
            ground_valid: false,
        }
    }

    fn source(device: &wgpu::Device, size: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView) {
        let copy = texture(device, "reflect source", size, HDR_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let view = copy.create_view(&Default::default());
        (copy, view)
    }

    /// The traced picture has another size.
    pub(crate) fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        (self.copy, self.copy_view) = Self::source(device, size);
    }

    /// What the other passes read of it.
    pub(crate) fn bind<'a>(&'a self, bound: Bound<'a>) -> Bound<'a> {
        bound.views([(PICTURE, &self.copy_view), (SUN_MAP, &self.front.map_view), (SUN_GLASS, &self.front.glass_view)]).buffers([(SUN_JOBS, &self.front.jobs)])
    }

    pub(crate) fn groups(&self, device: &wgpu::Device, bound: &Bound) -> ReflectGroups {
        ReflectGroups {
            maps: [&self.front, &self.back].map(|m| self.map_slots.group(device, &m.traced(bound.clone()))),
            picture: self.slots.group(device, bound),
        }
    }

    pub(crate) fn terrain_changed(&mut self, bounds: Option<(IVec3, IVec3)>) {
        if let Some((lo, hi)) = bounds {
            self.dirty_cells = Some(self.dirty_cells.map_or((lo, hi), |(a, z)| (a.min(lo), z.max(hi))));
        } else {
            self.sweep();
        }
    }

    /// Trace every band again after an edit, the ground on exact rays until then.
    fn sweep(&mut self) {
        self.bands_left = SUN_MAP_N as i32 / SUN_MAP_BAND;
        self.sweep_soft = false;
        self.restart_fill();
    }

    /// Trace the whole map again next frame, the back one dropped.
    pub(crate) fn forget(&mut self) {
        self.map_last = None;
        self.fill = None;
    }

    /// Rows of the back map already traced may be stale: begin it again.
    fn restart_fill(&mut self) {
        if let Some(fill) = &mut self.fill {
            fill.bands = 0;
            fill.land_changed = false;
        }
    }

    /// The land past the grid was replaced or extended round the eye: trace
    /// every band again, the old texels serving meanwhile.
    pub(crate) fn land_changed(&mut self) {
        self.sweep_soft |= self.bands_left == 0;
        self.bands_left = SUN_MAP_N as i32 / SUN_MAP_BAND;
        // (often while walking: begun again each time it might never end)
        if let Some(fill) = &mut self.fill {
            fill.land_changed |= fill.bands > 0;
        }
    }

    /// Update the world-space depth map before terrain or shafts sample it,
    /// for the `light` from there, the eye and the steps a ray may take
    /// (None: nothing reads it this frame). Returns whether a pass ran.
    pub(crate) fn update_map(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        groups: &ReflectGroups,
        light: Option<(Vec3, Vec3, i32)>,
        timer: Option<&GpuTimer>,
    ) -> bool {
        let Some((sun, cam, steps)) = light else {
            self.map_last = None;
            self.last_light = None;
            self.fill = None;
            return false;
        };
        let n = SUN_MAP_N as i32;
        let current = sun.normalize();
        let steady = self.last_light.replace(sun).is_none_or(|last| last == sun);
        if self.last_steps.replace(steps) != Some(steps) {
            self.sweep();
        }
        let swapped = self.swap();
        let band = (self.bands_left > 0).then_some(self.map_band);
        let (mut jobs, corner) = sun_map_jobs(sun, cam, self.map_last, band);
        let dirty = self.dirty_cells.take();
        if dirty.is_some_and(|bounds| !jobs.refresh_cells(bounds)) {
            self.sweep();
        }
        let whole = jobs.rects[0][2..] == [n, n];
        if whole {
            self.bands_left = 0;
            self.fill = None;
        } else if band.is_some() {
            self.bands_left -= 1;
            self.map_band = (self.map_band + SUN_MAP_BAND) % n;
        }
        let anchor = Vec3::from_slice(&jobs.direction[..3]);
        self.map_last = Some((corner, anchor));
        // The sun has gone on with the day, or stopped short of the map's:
        // the map for where it is now is traced behind this one a band a
        // frame (all at once: 5 ms more in one frame at 1080p), and the
        // ground keeps its shadows from the map (exact rays from every
        // pixel: 4.6 ms more each frame).
        let turned = anchor.dot(current) < SUN_MAP_TURN_DEG.to_radians().cos() || (steady && anchor != current);
        if self.fill.is_none() && turned {
            let (next, corner) = sun_map_jobs(sun, cam, None, None);
            self.fill = Some(Fill { corner, direction: Vec3::from_slice(&next.direction[..3]), bands: 0, land_changed: false });
        }
        let behind = self.fill.as_mut().map(|fill| fill.next_band(dirty));
        if let Some(next) = &behind {
            queue.write_buffer(&self.back.jobs, 0, bytemuck::bytes_of(next));
        }
        // Ground uses exact rays until edits have reached every row.
        let near_sun = anchor.dot(current) >= SUN_MAP_LAG_DEG.to_radians().cos();
        let valid = (self.bands_left == 0 || self.sweep_soft) && near_sun;
        jobs.direction[3] = f32::from(valid);
        if jobs.window[3] > 0 || valid != self.ground_valid || swapped {
            queue.write_buffer(&self.front.jobs, 0, bytemuck::bytes_of(&jobs));
        }
        self.ground_valid = valid;
        if swapped && !whole {
            for (from, to) in [(&self.back.map, &self.front.map), (&self.back.glass, &self.front.glass)] {
                enc.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), from.size());
            }
        }
        let texels = [jobs.window[3], behind.map_or(0, |next| next.window[3])];
        if texels == [0, 0] {
            return false;
        }
        let mut cp = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sun map"), timestamp_writes: timer.map(|t| t.compute(Timed::Trace, true, false)) });
        cp.set_pipeline(&self.map_pipeline);
        for (group, texels) in groups.maps.iter().zip(texels).filter(|(_, texels)| *texels > 0) {
            cp.set_bind_group(0, group, &[]);
            cp.dispatch_workgroups((texels as u32).div_ceil(64), 1, 1);
        }
        true
    }

    /// A finished back map replaces the front one, rows and all.
    fn swap(&mut self) -> bool {
        let Some(fill) = self.fill.take_if(|fill| fill.bands * SUN_MAP_BAND >= SUN_MAP_N as i32) else { return false };
        self.map_last = Some((fill.corner, fill.direction));
        self.bands_left = if fill.land_changed { SUN_MAP_N as i32 / SUN_MAP_BAND } else { 0 };
        self.sweep_soft = fill.land_changed;
        true
    }

    /// Lay the reflections, the haze and the light shafts over the picture.
    pub(crate) fn run(&self, enc: &mut wgpu::CommandEncoder, screen: &Screen, groups: &ReflectGroups, fire: &wgpu::BindGroup, timer: Option<&GpuTimer>) {
        enc.copy_texture_to_texture(screen.hdr.as_image_copy(), self.copy.as_image_copy(), self.copy.size());
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water reflections"),
            timestamp_writes: timer.map(|t| t.compute(Timed::Trace, false, true)),
        });
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, &groups.picture, &[]);
        cp.set_bind_group(1, fire, &[]);
        let (x, y) = screen.groups(8);
        cp.dispatch_workgroups(x, y, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_map(r: &Reflect, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 2]> {
        let n = SUN_MAP_N;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun map readback"),
            size: u64::from(n * n * 8),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            r.front.map.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 8), rows_per_image: None } },
            r.front.map.size(),
        );
        queue.submit(Some(enc.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let data = buffer.slice(..).get_mapped_range();
        bytemuck::cast_slice(&data).to_vec()
    }

    /// The sun goes on a little: the ground keeps its shadows from the map
    /// all the while, no frame traces the whole map, and the map traced a
    /// band a frame behind it is the one a full trace makes.
    #[test]
    fn a_turning_sun_gets_its_map_a_band_a_frame() {
        turning_sun(None);
    }

    /// A pillar raised while the next map is under way, after most of its
    /// bands: the map in front once it is done still matches a full trace
    /// of the land with the pillar.
    #[test]
    fn an_edit_reaches_the_map_traced_behind() {
        turning_sun(Some(7));
    }

    fn turning_sun(edit_at: Option<i32>) {
        use crate::{Camera, FrameSettings, Renderer};
        use papinvox_core::{material::ids, raycast::GpuGrid, world::World};
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the sun map");
            return;
        };
        let size = IVec3::new(64, 64, 64);
        let mut world = World::with_chunks(size / papinvox_core::world::CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
        for x in [12, 30, 48] {
            world.fill_box(IVec3::new(x, 8, 20), IVec3::new(x + 4, 40, 24), ids::STONE);
        }
        let mut grid = GpuGrid::from_world(&world, IVec3::ZERO, size / papinvox_core::world::BRICK);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun map test"),
            size: wgpu::Extent3d { width: 64, height: 48, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let cam = Camera::look_at(Vec3::new(32., 30., 60.), Vec3::new(32., 8., 30.), 65.);
        let first = Vec3::new(0.5, 0.7, 0.3).normalize();
        let turned = glam::Quat::from_rotation_y(0.3f32.to_radians()) * first;
        let mut settings = FrameSettings { sun_dir: first, ..FrameSettings::default() };
        let mut renderer = Renderer::new(&device, &queue, format, &grid, (64, 48));
        for frame in 0..3 {
            renderer.render(&device, &queue, &view, &cam, 64. / 48., &settings, frame);
        }
        let (corner, before) = renderer.reflect.map_last.unwrap();
        settings.sun_dir = turned;
        let mut frames = 0;
        while renderer.reflect.map_last.unwrap().1 == before {
            frames += 1;
            assert!(frames <= 1 + SUN_MAP_N as i32 / SUN_MAP_BAND, "the back map never came in front");
            if edit_at == Some(frames) {
                let (lo, hi) = (IVec3::new(40, 8, 36), IVec3::new(46, 44, 42));
                world.fill_box(lo, hi, ids::STONE);
                let b = papinvox_core::world::BRICK;
                let mut bricks = Vec::new();
                for x in lo.x / b..=(hi.x - 1) / b {
                    for y in lo.y / b..=(hi.y - 1) / b {
                        for z in lo.z / b..=(hi.z - 1) / b {
                            bricks.push(IVec3::new(x, y, z));
                        }
                    }
                }
                let up = grid.update(&world, &bricks);
                assert!(up.terrain_bounds.is_some());
                renderer.apply_upload(&device, &queue, &grid, &up);
            }
            renderer.render(&device, &queue, &view, &cam, 64. / 48., &settings, 2 + frames as u32);
            assert!(renderer.reflect.ground_valid, "frame {frames}: the ground left the map");
            assert_eq!(renderer.reflect.map_last.unwrap().0, corner);
        }
        // (a frame to begin it, a band a frame, in front the frame after)
        assert_eq!(frames, 1 + SUN_MAP_N as i32 / SUN_MAP_BAND);
        let mut fresh = Renderer::new(&device, &queue, format, &grid, (64, 48));
        fresh.render(&device, &queue, &view, &cam, 64. / 48., &settings, 0);
        assert_eq!(renderer.reflect.map_last, fresh.reflect.map_last);
        let (banded, whole) = (read_map(&renderer.reflect, &device, &queue), read_map(&fresh.reflect, &device, &queue));
        let lit = whole.iter().filter(|t| t[0] > -f32::INFINITY).count();
        assert!(lit > 1000, "{lit} texels hit anything");
        let differ = banded.iter().zip(&whole).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "{differ} texels differ from a full trace");
    }

    /// A sun ray that crosses the coarse land before it reaches the world's
    /// own cells finds the same things there as one that starts among them.
    #[test]
    fn sun_rays_through_the_far_land_still_hit_the_world() {
        use crate::{Camera, FrameSettings, Renderer};
        use papinvox_core::lod::{Level, LevelSpec, Lod};
        use papinvox_core::{material::ids, raycast::GpuGrid, world::World};
        let Ok((device, queue, _)) = crate::probe::headless_device() else {
            eprintln!("no GPU adapter for the sun map");
            return;
        };
        let size = IVec3::splat(256);
        let mut world = World::with_chunks(size / papinvox_core::world::CHUNK);
        world.fill_box(IVec3::ZERO, IVec3::new(size.x, 8, size.z), ids::GRASS);
        world.fill_box(IVec3::new(96, 8, 96), IVec3::new(128, 160, 128), ids::STONE);
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, size / papinvox_core::world::BRICK);
        // two levels, with something in a corner that shades nothing
        let levels = [3, 4]
            .map(|shift| {
                let spec = LevelSpec { shift, origin: IVec3::new(-64, 0, -64), dims: IVec3::new(192, 128, 192) };
                let mut world = World::new();
                world.fill_box(spec.origin, spec.origin + IVec3::splat(3), ids::STONE);
                let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
                Level { spec, world, grid }
            })
            .into();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun map test"),
            size: wgpu::Extent3d { width: 64, height: 48, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let cam = Camera::look_at(Vec3::new(128., 120., 240.), Vec3::new(128., 8., 120.), 65.);
        let settings = FrameSettings { sun_dir: Vec3::new(0.5, 0.7, 0.3).normalize(), ..FrameSettings::default() };
        let map = |lod: Option<&Lod>| {
            let mut renderer = Renderer::new(&device, &queue, format, &grid, (64, 48));
            renderer.set_lod(&device, &queue, lod);
            renderer.render(&device, &queue, &view, &cam, 64. / 48., &settings, 0);
            (renderer.reflect.map_last, read_map(&renderer.reflect, &device, &queue))
        };
        let (near, far) = (map(None), map(Some(&Lod { levels })));
        assert_eq!(near.0, far.0, "the two maps look from the same place");
        // (a ray that hits nothing leaves -1e30)
        let hits = near.1.iter().filter(|t| t[0] > -1e29).count();
        let lost = near.1.iter().zip(&far.1).filter(|(a, b)| a[0] > -1e29 && (a[0] - b[0]).abs() > 0.05).count();
        assert!(hits > 1000, "{hits} texels hit anything");
        assert_eq!(lost, 0, "of {hits} texels on the world, {lost} differ behind the far land");
    }

    #[test]
    fn terrain_edits_cover_their_projected_texels_within_the_refresh_budget() {
        let n = SUN_MAP_N as i32;
        let sun = Vec3::new(-0.8, 0.6, 0.0);
        let centre = Vec3::new(600.0, 72.0, 400.0);
        let (full, corner) = sun_map_jobs(sun, centre, None, None);
        let (mut idle, _) = sun_map_jobs(sun, centre, Some((corner, Vec3::from_slice(&full.direction))), None);
        assert!(idle.refresh_cells((IVec3::splat(1_000_000), IVec3::splat(1_000_008))));
        assert_eq!(idle.window[3], 0);
        let lo = centre.as_ivec3();
        let hi = lo + IVec3::splat(8);
        assert!(idle.refresh_cells((lo, hi)));
        let [x, y, w, h] = idle.rects[0];
        assert_eq!(idle.window[3], w * h);
        assert!((1..n * SUN_MAP_BAND).contains(&(w * h)));
        let (u, v) = sun_axes(sun);
        let texel = SUN_MAP_M * 10.0 * papinvox_core::RES as f32 / n as f32;
        for dx in [lo.x, hi.x] {
            for dy in [lo.y, hi.y] {
                for dz in [lo.z, hi.z] {
                    let p = IVec3::new(dx, dy, dz).as_vec3();
                    assert!((x..x + w).contains(&((p.dot(u) / texel).floor() as i32)));
                    assert!((y..y + h).contains(&((p.dot(v) / texel).floor() as i32)));
                }
            }
        }
        assert!(!idle.refresh_cells((IVec3::splat(-100_000), IVec3::splat(100_000))));
    }

    #[test]
    fn cached_sun_depths_keep_their_basis_until_the_whole_map_is_replaced() {
        // A slight turn even crosses the threshold for the basis helper axis.
        let anchor = Vec3::new(0.0, 0.437, 0.8995).normalize();
        let sun = Vec3::new(0.0, 0.432, 0.902).normalize();
        let cam = Vec3::new(700.0, 800.0, 1500.0);
        let (initial, corner) = sun_map_jobs(anchor, cam, None, None);
        let cached = Vec3::from_slice(&initial.direction);
        let (small, window) = sun_map_jobs(sun, cam, Some((corner, cached)), None);
        assert_eq!((small.direction, window, small.window[3]), (initial.direction, corner, 0));
        let (turned, _) = sun_map_jobs(Vec3::Y, cam, Some((corner, cached)), None);
        assert_eq!(turned.window[3], (SUN_MAP_N * SUN_MAP_N) as i32);
        assert_eq!(turned.direction, [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn clean_sun_map_reuses_texels_and_a_dirty_sweep_covers_every_row() {
        let n = SUN_MAP_N as i32;
        let sun = Vec3::Y;
        let (initial, corner) = sun_map_jobs(sun, Vec3::ZERO, None, None);
        assert_eq!(initial.window[3], n * n);
        let (idle, _) = sun_map_jobs(sun, Vec3::ZERO, Some((corner, sun)), None);
        assert_eq!(idle.window[3], 0);
        let texel = SUN_MAP_M * 10.0 * papinvox_core::RES as f32 / n as f32;
        let mut last = corner;
        let mut rows = vec![0; SUN_MAP_N as usize];
        for band in (0..n).step_by(SUN_MAP_BAND as usize) {
            // Shift the camera diagonally across the wrap while the map refreshes.
            let cam = Vec3::new(1.0, 0.0, -1.0) * texel * (band as f32 + 1.5);
            let (clean, _) = sun_map_jobs(sun, cam, Some((last, sun)), None);
            let (dirty, corner) = sun_map_jobs(sun, cam, Some((last, sun)), Some(band));
            assert!(clean.window[3] > 0);
            assert_eq!(dirty.window[3] - clean.window[3], n * SUN_MAP_BAND);
            for &[_, y, width, height] in &dirty.rects[clean.window[2] as usize..dirty.window[2] as usize] {
                assert_eq!(width, n);
                for k in y..y + height {
                    rows[k.rem_euclid(n) as usize] += 1;
                }
            }
            last = corner;
        }
        assert!(rows.iter().all(|&visits| visits == 1));
    }
}
