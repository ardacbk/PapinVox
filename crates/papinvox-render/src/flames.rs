//! A sparse voxel gas grid shared by all the burning surfaces. Each page
//! holds 16³ cells and a one-cell halo for transport across page boundaries.
//! Fuel comes from the unmerged material bricks. Heat, lift and spent gas
//! survive between frames, including when a page changes its atlas slot.
//! Each world voxel contains 2×2×2 independently traced fire cubes.

mod batch;
use super::*;
use batch::Block;
pub(crate) use batch::{gather, Batch};
use glam::Vec2;
use papinvox_core::fasthash::{FastMap, FastSet};
use papinvox_core::lights::Flame;

pub(crate) const GAS_WGSL: &str = include_str!("shaders/gas.wgsl");
/// Number of visible groups of up to 32 solid fuel boxes.
pub const MAX_FLAMES: usize = 8192;
const FLAME_RANGE_M: f32 = 160.0;
const TILES: usize = 512;
// The traversal in fire_grid.wgsl visits two cubes per world cell.
const FIRE_CUBE: f32 = 0.5;
const EDGE: u32 = 18;
const ATLAS: u32 = 8 * EDGE;
// One u32 per (page, group) pair. A padded group spans at most
// 3 × 4 × 3 pages, including exhaust above the brick, and in a wind that
// takes this aside 4 × 4 × 4.
const SEEDS: usize = MAX_FLAMES * 64;
/// How fast gas goes along, to the wind there is.
const CARRIED: f32 = 0.093;
/// The steepest exhaust, cells to the side for each cell up.
const FLATTEST: f32 = 1.5;
/// In so many frames all that shelters flames is looked at again.
const LOOKED_AT: usize = 16;
const _: () = assert!(TILES == 512 && MAX_FLAMES <= 1 << 23);

// The reflection page index follows the per-page masks. Its first two
// entries hold the bounding box and page span. A zero slot marks an empty key.
const SLOTS: usize = TILES * 4;
const INDEX_LEN: usize = 2 + SLOTS;
// origin.xyz and w (transport pitch) are in world voxels.
// The pitch is always an integral number of fire cubes.
// The 27 neighbours in the previous frame are indexed x first.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Page {
    origin: [f32; 4],
    previous: [u32; 27],
    /// The share of the wind at its corners, four bits each, x first.
    open: u32,
}

#[derive(Default)]
struct Layout {
    pitch: f32,
    map: FastMap<IVec3, u32>,
    pages: Vec<Page>,
    seeds: Vec<u32>,
}

fn in_view(flames: &[Batch], eye: Vec3, forward: Vec3, cpm: f32, reflection_range: f32) -> Vec<&Batch> {
    let mut visible: Vec<_> = flames
        .iter()
        .filter_map(|batch| {
            let f = &batch.envelope;
            let v = (f.lo + f.hi) * 0.5 - eye;
            let size = (f.hi - f.lo).max_element() + 2.0 * f.height;
            let d2 = v.length_squared();
            (d2 < (FLAME_RANGE_M * cpm).powi(2) && (v.dot(forward) > -size || d2 < (reflection_range * cpm).powi(2))).then_some((d2, batch))
        })
        .collect();
    visible.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    visible.truncate(MAX_FLAMES);
    visible.into_iter().rev().map(|(_, f)| f).collect()
}

/// How far the exhaust goes to the side for each cell up in a wind that
/// takes gas along this fast (m/s), in cells of `cell` metres (gas.wgsl).
fn lean(wind: Vec2, cell: f32) -> Vec2 {
    (wind / (2.2 * ((cell * 8.0).max(0.08) / 0.42).sqrt())).clamp_length_max(FLATTEST)
}

/// How fast the wind takes the gas of flames along, m/s.
fn carries(s: &FrameSettings) -> Vec2 {
    (s.wind.clamp_length_max(12.0) + s.storm.gale) * CARRIED
}

fn box_keys(lo: Vec3, hi: Vec3, span: f32) -> impl Iterator<Item = IVec3> {
    let a = (lo / span).floor().as_ivec3();
    let b = (hi / span).floor().as_ivec3();
    (a.z..=b.z).flat_map(move |z| (a.y..=b.y).flat_map(move |y| (a.x..=b.x).map(move |x| IVec3::new(x, y, z))))
}

impl Layout {
    fn mirror_index(&self) -> Vec<[i32; 4]> {
        let mut output = vec![[0; 4]; INDEX_LEN];
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        for (&key, &id) in &self.map {
            lo = lo.min(key);
            hi = hi.max(key + 1);
            let mut slot = mirror_hash(key);
            while output[2 + slot][3] != 0 {
                slot = (slot + 1) & (SLOTS - 1);
            }
            output[2 + slot] = key.extend(id as i32 + 1).to_array();
        }
        output[0] = lo.extend((16. * self.pitch) as i32).to_array();
        output[1] = hi.extend(0).to_array();
        output
    }
    fn new(flames: &[&Flame], eye: Vec3, old: &Layout, cpm: f32, wind: Vec2) -> Self {
        if flames.is_empty() {
            return Self::default();
        }
        let height = flames.iter().map(|f| f.height).fold(0.0_f32, f32::max);
        // Budget the gas lattice, never the size or number of the flames.
        // Aim for eight samples over the mixing length. Quantising to
        // solid voxels can double the width of the gas kernel and join
        // independent fires. Snap to the actual fire grid instead.
        let samples = (height / (8. * FIRE_CUBE)).round().max(1.);
        let mut pitch = (samples * FIRE_CUBE).min(0.2 * cpm);
        // A rotated 8³ brick spans less than 28 half-voxels. With
        // two halo cells per side the padded span stays below two
        // page widths. Exhaust adds at most one more vertically.
        let width = flames.iter().map(|f| (f.hi - f.lo).max_element()).fold(0_f32, f32::max);
        pitch = pitch.max(((width / (28. * FIRE_CUBE)).floor() + 1.) * FIRE_CUBE);
        let mut tiles = FastSet::default();
        loop {
            tiles.clear();
            let span = 16. * pitch;
            // Leave room for small movements near a page boundary.
            let budget = if old.pitch > pitch { TILES * 3 / 4 } else { TILES };
            'build: for f in flames {
                let side = f.height * 0.92 + pitch;
                let pad = Vec3::new(side, pitch, side);
                // (piece by piece along the plume, or one that leans would
                // have a whole block of air to itself)
                let over = lean(wind, pitch / cpm);
                let plume = Vec3::new(over.x, 1.0, over.y) * (f.height * 2.65 / (1.0 + over.length_squared()).sqrt());
                let parts = if over.length() < 0.2 { 1 } else { 4 };
                for (a, b) in (0..parts).map(|k| (plume * k as f32 / parts as f32, plume * (k + 1) as f32 / parts as f32)) {
                    for key in box_keys(f.lo - pad - Vec3::Y * pitch + a.min(b), f.hi + pad + a.max(b), span) {
                        tiles.insert(key);
                        if tiles.len() > budget {
                            break 'build;
                        }
                    }
                }
            }
            if tiles.len() <= budget {
                break;
            }
            pitch += (pitch / (8. * FIRE_CUBE)).floor().max(1.) * FIRE_CUBE;
        }
        let span = pitch * 16.;
        let mut sorted: Vec<_> = tiles.into_iter().map(|k| (((k.as_vec3() + 0.5) * span).distance_squared(eye), k)).collect();
        sorted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.to_array().cmp(&b.1.to_array())));
        let mut layout = Self { pitch, ..Default::default() };
        for (_, key) in sorted {
            let pos = key.as_vec3() * span;
            let mut page = Page { origin: pos.extend(pitch).to_array(), previous: [u32::MAX; 27], open: u32::MAX };
            if old.pitch > 0. {
                let old_key = if old.pitch == pitch { key } else { ((pos + 0.5 * span) / (16. * old.pitch)).floor().as_ivec3() };
                for (i, slot) in page.previous.iter_mut().enumerate() {
                    let i = i as i32;
                    let at = old_key + IVec3::new(i % 3, i / 3 % 3, i / 9) - IVec3::ONE;
                    if let Some(&id) = old.map.get(&at) {
                        *slot = id;
                    }
                }
            }
            layout.map.insert(key, layout.pages.len() as u32);
            layout.pages.push(page);
        }
        for (i, f) in flames.iter().enumerate() {
            // The same input feeds a boundary page and the halo of
            // its neighbour. Each group is uploaded only once.
            let pad = Vec3::splat(pitch * 2.);
            let over = lean(wind, pitch / cpm);
            let plume = Vec3::new(over.x, 1.0, over.y) * (f.height.min(span) / (1.0 + over.length_squared()).sqrt());
            for key in box_keys(f.lo - pad + plume.min(Vec3::ZERO), f.hi + pad + plume.max(Vec3::ZERO), span) {
                if let Some(&tile) = layout.map.get(&key) {
                    layout.seeds.push(((i as u32) << 9) | tile);
                }
            }
        }
        layout
    }
}

fn mirror_hash(key: IVec3) -> usize {
    let k = key.as_uvec3();
    let h = k.x.wrapping_mul(73856093) ^ k.y.wrapping_mul(19349663) ^ k.z.wrapping_mul(83492791);
    h as usize & (SLOTS - 1)
}

fn read_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    look: &LookRes,
    pages: &wgpu::Buffer,
    bounds: &wgpu::Buffer,
    texture: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fire voxels"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: pages.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: bounds.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(texture) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&look.sampler) },
        ],
    })
}

struct Gas {
    bounds: wgpu::Buffer,
    pages: wgpu::Buffer,
    seeds: wgpu::Buffer,
    blocks: wgpu::Buffer,
    params: wgpu::Buffer,
    emit: wgpu::BindGroup,
    flow: [wgpu::BindGroup; 2],
    read: [wgpu::BindGroup; 2],
    current: usize,
    layout: Layout,
}

pub(crate) struct Flames {
    pipeline: wgpu::RenderPipeline,
    inject: wgpu::ComputePipeline,
    transport: wgpu::ComputePipeline,
    gas: Option<Gas>,
    pub(crate) layout: wgpu::BindGroupLayout,
    cold: wgpu::BindGroup,
    /// How far the wind has carried the eddies, metres (x and z).
    pub(crate) carried: Vec2,
    air: Shelter,
}

/// How much of the wind gets to the corners of the pages.
#[derive(Default)]
struct Shelter {
    /// The side of a page these are the corners of, cells.
    span: f32,
    share: FastMap<IVec3, f32>,
    turn: usize,
}

impl Shelter {
    const CORNERS: [IVec3; 8] = {
        let mut all = [IVec3::ZERO; 8];
        let mut i = 0;
        while i < 8 {
            all[i] = IVec3::new(i as i32 & 1, i as i32 >> 1 & 1, i as i32 >> 2);
            i += 1;
        }
        all
    };

    /// Look at the corners of these pages: at new ones, and at some again.
    fn look(&mut self, pages: impl Iterator<Item = IVec3>, span: f32, share: impl Fn(Vec3) -> f32) {
        if self.span != span {
            *self = Self { span, turn: self.turn, ..Default::default() };
        }
        self.turn += 1;
        let corners: FastSet<IVec3> = pages.flat_map(|p| Self::CORNERS.map(|d| p + d)).collect();
        self.share.retain(|c, _| corners.contains(c));
        for c in corners {
            let due = (c.x + 3 * c.y + 5 * c.z).rem_euclid(LOOKED_AT as i32) as usize == self.turn % LOOKED_AT;
            let known = self.share.get(&c).copied();
            if known.is_none() || due {
                let now = share(c.as_vec3() * span).clamp(0.0, 1.0);
                self.share.insert(c, known.map_or(now, |was| was + (now - was) * 0.5));
            }
        }
    }

    /// The word for a page (`Page::open`); in the open if nobody looked.
    fn word(&self, page: IVec3, span: f32) -> u32 {
        let share = |d: IVec3| self.share.get(&(page + d)).filter(|_| self.span == span).copied().unwrap_or(1.0);
        Self::CORNERS.iter().enumerate().fold(0, |word, (i, &d)| word | ((share(d) * 15.0).round() as u32) << (4 * i))
    }
}

impl Flames {
    pub(crate) fn new(device: &wgpu::Device, effects: &wgpu::BindGroupLayout, look: &LookRes, cache: Option<&wgpu::PipelineCache>) -> Self {
        let cs =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("voxel combustion"), source: wgpu::ShaderSource::Wgsl(GAS_WGSL.into()) });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &cs,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        let module =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fire voxels"), source: wgpu::ShaderSource::Wgsl(FLAMES_WGSL.into()) });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let volume = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fire faces"),
            entries: &[
                storage(0),
                storage(1),
                volume(2),
                volume(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fire pl"),
            bind_group_layouts: &[effects, &bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fire voxels"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_flame"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_flame"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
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
            cache,
        });
        let zero = storage_buffer(device, "unlit fire index", (TILES + 1) * 16);
        let cold = read_group(device, &bgl, look, &zero, &zero, &look.noise_view);
        Self {
            pipeline,
            inject: compute("inject"),
            transport: compute("transport"),
            gas: None,
            layout: bgl,
            cold,
            carried: Vec2::ZERO,
            air: Shelter::default(),
        }
    }

    /// The eddies in the flames go on with the wind of this frame, though
    /// never so fast that they could not be told apart.
    pub(crate) fn carry(&mut self, s: &FrameSettings) {
        self.carried += carries(s).clamp_length_max(1.5) * s.dt.clamp(0.0, 1.0 / 15.0);
    }

    /// How much of the wind (0 to 1) gets to a place of the grid (cells).
    pub(crate) fn shelter(&mut self, share: impl Fn(Vec3) -> f32) {
        if let Some(gas) = &self.gas {
            self.air.look(gas.layout.map.keys().copied(), 16.0 * gas.layout.pitch, share);
        }
    }

    pub(crate) fn reflections(&self) -> &wgpu::BindGroup {
        match &self.gas {
            Some(gas) if !gas.layout.pages.is_empty() => &gas.read[gas.current],
            _ => &self.cold,
        }
    }
    // Allocate the atlas on first ignition. The clear and dispatch cover
    // only active pages, regardless of the size of the world.
    fn allocate(&self, device: &wgpu::Device, look: &LookRes) -> Gas {
        let volume = || {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("voxel heat and exhaust"),
                    size: wgpu::Extent3d { width: ATLAS, height: ATLAS, depth_or_array_layers: ATLAS },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let atlas = [volume(), volume()];
        let pages = storage_buffer(device, "fire pages", TILES * std::mem::size_of::<Page>());
        let seeds = storage_buffer(device, "fuel page references", SEEDS * std::mem::size_of::<u32>());
        let blocks = storage_buffer(device, "dry fuel boxes", MAX_FLAMES * std::mem::size_of::<Block>());
        let fuel = storage_buffer(device, "voxel fuel", TILES * EDGE.pow(3) as usize * 4);
        let bounds = storage_buffer(device, "hot voxel bounds and page index", (TILES + INDEX_LEN) * 16);
        let params = storage_buffer(device, "gas time and wind", 64);
        let emit = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fuel"),
            layout: &self.inject.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: blocks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pages.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: seeds.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fuel.as_entire_binding() },
            ],
        });
        let flow = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("convection"),
                layout: &self.transport.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: fuel.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: pages.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&atlas[1 - i]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&atlas[i]) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&look.noise_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&look.sampler) },
                    wgpu::BindGroupEntry { binding: 8, resource: bounds.as_entire_binding() },
                ],
            })
        });
        let read = std::array::from_fn(|i| read_group(device, &self.layout, look, &pages, &bounds, &atlas[i]));
        Gas { pages, seeds, blocks, params, emit, flow, read, current: 0, layout: Layout::default(), bounds }
    }

    pub(crate) fn prepare(
        &mut self,
        (device, queue, enc): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
        look: &LookRes,
        flames: &[Batch],
        (eye, forward): (Vec3, Vec3),
        s: &FrameSettings,
    ) {
        let cpm = 10. * papinvox_core::RES as f32;
        // A near mirror can see fires behind the eye. Use the same
        // 24 m reach as the reflected rays in the finish pass.
        let all = in_view(flames, eye, forward, cpm, 24.);
        if all.is_empty() {
            if let Some(gas) = self.gas.as_mut() {
                gas.layout = Layout::default();
            }
            return;
        }
        if self.gas.is_none() {
            self.gas = Some(self.allocate(device, look));
        }
        let gas = self.gas.as_mut().unwrap();
        let envelopes: Vec<_> = all.iter().map(|b| &b.envelope).collect();
        let blocks: Vec<_> = all.iter().map(|b| b.block).collect();
        let wind = carries(s);
        let mut layout = Layout::new(&envelopes, eye, &gas.layout, cpm, wind);
        let span = 16.0 * layout.pitch;
        for (&key, &id) in &layout.map {
            layout.pages[id as usize].open = self.air.word(key, span);
        }
        queue.write_buffer(&gas.blocks, 0, bytemuck::cast_slice(&blocks));
        let count = layout.pages.len() as u32;
        let first = gas.layout.pages.is_empty();
        queue.write_buffer(&gas.pages, 0, bytemuck::cast_slice(&layout.pages));
        queue.write_buffer(&gas.bounds, TILES as u64 * 16, bytemuck::cast_slice(&layout.mirror_index()));
        queue.write_buffer(&gas.seeds, 0, bytemuck::cast_slice(&layout.seeds));
        let dt = if first { 1. / 60. } else { s.dt.clamp(0., 1. / 15.) };
        let old_pitch = if first { layout.pitch } else { gas.layout.pitch };
        let n = layout.seeds.len() as u32;
        queue.write_buffer(&gas.params, 0, bytemuck::cast_slice(&[s.time, dt, cpm, old_pitch, wind.x, wind.y, n as f32, 0.]));
        enc.clear_buffer(&gas.bounds, 0, Some(u64::from(count) * 16));
        gas.current = 1 - gas.current;
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("voxel combustion"), timestamp_writes: None });
        pass.set_pipeline(&self.inject);
        pass.set_bind_group(0, &gas.emit, &[]);
        // Two axes keep a full seeds buffer within dispatch limits.
        pass.dispatch_workgroups(n.min(256), n.div_ceil(256), 1);
        pass.set_pipeline(&self.transport);
        pass.set_bind_group(0, &gas.flow[gas.current], &[]);
        pass.dispatch_workgroups(3, 3, 3 * count);
        gas.layout = layout;
    }

    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        if let Some(gas) = self.gas.as_ref().filter(|g| !g.layout.pages.is_empty()) {
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, group, &[]);
            rp.set_bind_group(1, &gas.read[gas.current], &[]);
            rp.draw(0..36, 0..gas.layout.pages.len() as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flame(x: f32) -> Flame {
        Flame { lo: Vec3::new(x, 0., 0.), hi: Vec3::new(x + 2., 2., 2.), height: 10., radiance: Vec3::ONE, cells: 8, beat: 0. }
    }

    #[test]
    fn the_nearest_flames_in_front_are_drawn_farthest_first() {
        let all: Vec<_> = (-50..400).map(|i| Batch { envelope: flame(i as f32 * 40.), block: Block::zeroed() }).collect();
        let list = in_view(&all, Vec3::ZERO, Vec3::X, 40., 0.);
        assert_eq!(list.len(), 160, "160 m at one a metre");
        assert!(list.windows(2).all(|w| w[0].envelope.lo.x >= w[1].envelope.lo.x));
        assert!(list.iter().all(|f| f.envelope.lo.x > -40.));
        assert_eq!(in_view(&all, Vec3::ZERO, Vec3::X, 80., 0.).len(), 320);
        let reflected = in_view(&all, Vec3::ZERO, Vec3::X, 40., 24.);
        assert_eq!(reflected.len(), 184);
        assert!(reflected.iter().any(|f| f.envelope.lo.x < 0.));
    }

    #[test]
    fn a_small_fire_keeps_its_transport_scale_in_a_coarse_world() {
        // Same 40 cm wide bed and 42 cm exhaust.
        for cells_per_metre in [10., 20., 40., 80.] {
            let source = Flame { lo: Vec3::ZERO, hi: Vec3::new(0.4, 0.1, 0.4) * cells_per_metre, height: 0.42 * cells_per_metre, ..flame(0.) };
            let grid = Layout::new(&[&source], Vec3::ZERO, &Layout::default(), cells_per_metre, Vec2::ZERO);
            let pitch = grid.pages[0].origin[3];
            assert_eq!(pitch / cells_per_metre, 0.05);
            assert_eq!(grid.mirror_index()[0][3] as f32, 16. * pitch);
            assert!(!grid.seeds.is_empty());
            assert!((source.height / pitch - 8.4).abs() < 0.001);
        }
    }

    /// A gale lays the flames of a bed over, so there has to be gas on that
    /// side, and it leaves those behind a wall alone.
    #[test]
    fn a_gale_lays_flames_over_where_it_gets_to_them() {
        let bed = Flame { lo: Vec3::ZERO, hi: Vec3::new(32., 8., 32.), height: 60., ..flame(0.) };
        let pages = |wind: Vec2| Layout::new(&[&bed], Vec3::ZERO, &Layout::default(), 80., wind).map.keys().copied().collect::<Vec<_>>();
        let (calm, gale) = (pages(Vec2::ZERO), pages(Vec2::X * 33. * CARRIED));
        let ends = |keys: &[IVec3]| keys.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), k| (lo.min(*k), hi.max(*k)));
        let ((a, b), (c, d)) = (ends(&calm), ends(&gale));
        assert!(d.x > b.x && d.y <= b.y && c.x == a.x && (c.z, d.z) == (a.z, b.z), "{a} to {b}, in a gale {c} to {d}");
        assert!(lean(Vec2::X * 33. * CARRIED, 0.05).x > 1. && lean(Vec2::X * 3. * CARRIED, 0.05).x < 0.2);

        let mut air = Shelter::default();
        assert_eq!(air.word(IVec3::ZERO, 80.), u32::MAX, "in the open as long as nobody looked");
        let behind = |p: Vec3| f32::from(u8::from(p.x > 40.));
        air.look([IVec3::ZERO, IVec3::X].into_iter(), 80., behind);
        assert_eq!([air.word(IVec3::ZERO, 80.), air.word(IVec3::X, 80.)], [0xF0F0_F0F0, u32::MAX]);
        // the wall is gone: all of it is noticed soon
        for _ in 0..8 * LOOKED_AT {
            air.look([IVec3::ZERO, IVec3::X].into_iter(), 80., |_| 1.);
        }
        assert_eq!(air.word(IVec3::ZERO, 80.), u32::MAX);
    }

    #[test]
    fn mirrors_find_negative_keys_and_hash_collisions() {
        let mut layout = Layout { pitch: 3., ..Default::default() };
        for i in 0..TILES as i32 {
            // Deliberately put these in one hash bucket.
            layout.map.insert(IVec3::new(-7, i * SLOTS as i32, 19), i as u32);
        }
        let entries = layout.mirror_index();
        for (&key, &id) in &layout.map {
            let mut slot = mirror_hash(key);
            while entries[2 + slot][..3] != key.to_array() {
                assert_ne!(entries[2 + slot][3], 0);
                slot = (slot + 1) & (SLOTS - 1);
            }
            assert_eq!(entries[2 + slot][3], id as i32 + 1);
        }
        assert_eq!(entries[0], [-7, 0, 19, 48]);
        assert_eq!(entries[1], [-6, (TILES as i32 - 1) * SLOTS as i32 + 1, 20, 0]);
    }

    #[test]
    fn a_full_atlas_can_feed_every_source_at_a_corner() {
        let mut source = flame(-6.);
        source.lo = Vec3::splat(-6.);
        source.hi = Vec3::splat(6.);
        let layout = Layout::new(&vec![&source; MAX_FLAMES], Vec3::ZERO, &Layout::default(), 10., Vec2::ZERO);
        assert_eq!(layout.seeds.len(), MAX_FLAMES * 8);
        assert!(layout.seeds.len() <= SEEDS);
        assert!(layout.pages.len() <= TILES);
        for s in &layout.seeds {
            assert!((s & 511) < layout.pages.len() as u32);
            assert!((s >> 9) < MAX_FLAMES as u32);
        }

        // With exhaust the last source can also cross two horizontal
        // boundaries at once. This gives 2 × 3 × 2 references.
        let pitch = 2.;
        let tall = Flame { lo: Vec3::new(-1., 1., -1.) * pitch, hi: Vec3::new(1., 3., 1.) * pitch, height: pitch * 16., ..source };
        let full = Layout::new(&vec![&tall; MAX_FLAMES], Vec3::ZERO, &layout, 10., Vec2::ZERO);
        assert_eq!(full.seeds.len(), MAX_FLAMES * 12);
        // A wider input occupies the full 3 × 4 × 3 range.
        let wide = Flame { lo: Vec3::splat(-3.) * pitch, hi: Vec3::splat(17.) * pitch, ..tall };
        // and in a gale that takes it aside along both axes 4 × 4 × 4
        let gale = Flame { lo: Vec3::splat(1.6) * pitch, hi: Vec3::splat(21.6) * pitch, ..wide };
        let blown = Layout::new(&vec![&gale; MAX_FLAMES], Vec3::ZERO, &full, 10., Vec2::splat(6.));
        let wide = Layout::new(&vec![&wide; MAX_FLAMES], Vec3::ZERO, &full, 10., Vec2::ZERO);
        assert_eq!(wide.seeds.len(), MAX_FLAMES * 36);
        assert_eq!(blown.seeds.len(), SEEDS);
        assert!(blown.pages.len() <= TILES);
        assert_eq!(*wide.seeds.last().unwrap() >> 9, (MAX_FLAMES - 1) as u32);
        assert!(full.pages.len() <= TILES);

        // A scattered set still fits, including very tall sources.
        let inputs: Vec<_> = (0..MAX_FLAMES)
            .map(|i| {
                let at = IVec3::new(i as i32 % 16 - 8, i as i32 / 16 % 16 - 8, i as i32 / 256 - 16).as_vec3() * 480.;
                Flame { lo: at, hi: at + 14., height: 640., ..source }
            })
            .collect();
        let layout = Layout::new(&inputs.iter().collect::<Vec<_>>(), Vec3::ZERO, &layout, 10., Vec2::ZERO);
        assert!(layout.seeds.len() >= MAX_FLAMES && layout.seeds.len() <= SEEDS);
        assert!(layout.pages.len() <= TILES);
    }

    #[test]
    fn adjacent_sources_share_gas_and_history_even_across_a_page_boundary() {
        let (a, b) = (flame(-3.), flame(1.));
        let all = [&a, &b];
        let before = Layout::new(&all, Vec3::splat(-12.), &Layout::default(), 10., Vec2::ZERO);
        let after = Layout::new(&all, Vec3::splat(12.), &before, 10., Vec2::ZERO);
        assert!(after.map.len() <= TILES);
        let left = IVec3::NEG_X;
        assert!(after.seeds.iter().filter(|s| (**s & 511) == after.map[&left]).count() >= 2);
        let old = &after.pages[after.map[&left] as usize].previous;
        assert_eq!(old[13], before.map[&left]);
        assert_eq!(old[14], before.map[&IVec3::ZERO]);
    }
}
