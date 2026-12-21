//! The ray traversal check on real hardware: trace rays on the GPU and read the hits back.

use crate::Params;
use glam::{IVec3, Vec3};
use papinvox_core::raycast::{GpuGrid, Hit, RayResult};
use wgpu::util::DeviceExt;

fn ro_storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

/// Trace `rays` (global cell units) through `grid` on the GPU.
pub fn probe_rays(device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, rays: &[(Vec3, Vec3)], max_steps: i32) -> Vec<RayResult> {
    let data = run_probe(device, queue, grid, None, "probe", rays, max_steps);
    let origin = grid.origin_brick * 8;
    (0..rays.len())
        .map(|i| {
            let a = data[2 * i];
            let b = data[2 * i + 1];
            match a[3] {
                -1 => RayResult::Miss,
                -2 => RayResult::StepLimit,
                m => RayResult::Hit(Hit {
                    cell: IVec3::new(a[0], a[1], a[2]) + origin,
                    normal: IVec3::new(b[0], b[1], b[2]),
                    t: f32::from_bits(b[3] as u32),
                    material: m as u16,
                }),
            }
        })
        .collect()
}

/// GPU body hit: (body index, local cell, local normal, t, material).
pub type BodyProbe = Option<(usize, IVec3, IVec3, f32, u16)>;

/// Trace `rays` against the grid's body volumes at `poses` (nearest body hit).
pub fn probe_bodies(device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)], rays: &[(Vec3, Vec3)]) -> Vec<BodyProbe> {
    let bodies = crate::gpu_bodies(grid, poses);
    let data = run_probe(device, queue, grid, Some(&bodies), "probe_bodies", rays, 10_000);
    (0..rays.len())
        .map(|i| {
            let (a, b) = (data[2 * i], data[2 * i + 1]);
            (a[3] >= 0).then(|| {
                ((a[3] / 65536) as usize, IVec3::new(a[0], a[1], a[2]), IVec3::new(b[0], b[1], b[2]), f32::from_bits(b[3] as u32), (a[3] % 65536) as u16)
            })
        })
        .collect()
}

/// GPU water segment per ray: (entry t, exit t, hit t, material | -1 miss | -2 limit).
pub fn probe_water(device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, rays: &[(Vec3, Vec3)]) -> Vec<(f32, f32, f32, i32)> {
    let data = run_probe(device, queue, grid, None, "probe_water", rays, 10_000);
    (0..rays.len()).map(|i| (f32::from_bits(data[i][0] as u32), f32::from_bits(data[i][1] as u32), f32::from_bits(data[i][2] as u32), data[i][3])).collect()
}

fn run_probe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    grid: &GpuGrid,
    bodies: Option<&[crate::GpuBody]>,
    entry: &str,
    rays: &[(Vec3, Vec3)],
    max_steps: i32,
) -> Vec<[i32; 4]> {
    let shift = (grid.origin_brick * 8).as_vec3();
    let mut ray_data: Vec<[f32; 4]> = Vec::with_capacity(rays.len() * 2);
    for &(o, d) in rays {
        let l = o - shift;
        ray_data.push([l.x, l.y, l.z, 0.0]);
        ray_data.push([d.x, d.y, d.z, 0.0]);
    }
    let n_bodies = bodies.map_or(0, |b| b.len() as i32);
    let params = Params { grid_dims: [grid.dims.x, grid.dims.y, grid.dims.z, max_steps], misc: [0, 0, 0, n_bodies], ..Default::default() };
    let looks = crate::looks::compile(crate::looks::DEFAULT_LOOKS, &crate::material_keys(), papinvox_core::res()).expect("shipped recipes");
    let src = crate::trace_source(&looks);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("probe"), source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("probe bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            ro_storage(1),
            ro_storage(2),
            ro_storage(3),
            ro_storage(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            ro_storage(7),
            ro_storage(29),
            ro_storage(30),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let init = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
    let st = wgpu::BufferUsages::STORAGE;
    let pbuf = init("params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
    let mut index = grid.groups.clone();
    index.extend_from_slice(&grid.body_index);
    let ibuf = init("index", bytemuck::cast_slice(&index), st);
    let body_data: Vec<crate::GpuBody> = match bodies {
        Some(b) if !b.is_empty() => crate::with_bvh(b),
        _ => vec![crate::GpuBody::default()],
    };
    let bbuf = init("bodies", bytemuck::cast_slice(&body_data), st);
    let pool: &[u32] = if grid.pool.is_empty() { &[0; 64] } else { &grid.pool };
    let poolbuf = init("pool", bytemuck::cast_slice(pool), st);
    // no levels past the grid: the walk through them ends with it
    let levels = init("levels", &[0; 64], st);
    let near = init("near land", &[0; 64], st);
    let rbuf = init("rays", bytemuck::cast_slice(&ray_data), st);
    // the catalog palette: the trace reads material flags (foliage) from it
    let palbuf = init("palette", bytemuck::cast_slice(&crate::base_palette()), st);
    let out_size = (rays.len() * 2 * 16) as u64;
    let obuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: out_size,
        usage: st | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: ibuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: poolbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: palbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: rbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: obuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: bbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 29, resource: levels.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 30, resource: near.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&pipe);
        cp.set_bind_group(0, &bg, &[]);
        cp.dispatch_workgroups((rays.len() as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&obuf, 0, &rb, 0, out_size);
    queue.submit(Some(enc.finish()));
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data: Vec<[i32; 4]> = bytemuck::cast_slice(&rb.slice(..).get_mapped_range()).to_vec();
    data
}

/// Headless device for tests/tools; `None` (with reason) when no adapter exists.
pub fn headless_device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .ok_or_else(|| "no GPU adapter available".to_string())?;
    let info = adapter.get_info();
    let (d, q) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;
    Ok((d, q, info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::gen::{generate_world, GenParams};
    use papinvox_core::raycast::raycast_reference;
    use papinvox_core::rng::Rng;

    /// On the real GPU: 10,000 seeded rays vs the independent CPU reference.
    /// Skips (with the reason printed) when no adapter is available, e.g. on CI.
    #[test]
    fn gpu_matches_cpu_reference() {
        let (device, queue, info) = match headless_device() {
            Ok(x) => x,
            Err(e) => {
                eprintln!("GPU ray test skipped: {e}");
                return;
            }
        };
        let p = GenParams { chunks: IVec3::new(3, 8, 3), ..Default::default() };
        let w = generate_world(&p);
        let dims = p.chunks * 4;
        let grid = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let mut rng = Rng::new(99);
        let rays: Vec<(Vec3, Vec3)> = (0..10_000)
            .map(|_| {
                let o = Vec3::new(rng.f32() * 140.0 - 22.0, rng.f32() * 300.0, rng.f32() * 140.0 - 22.0);
                let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.6, rng.f32() - 0.5).normalize();
                (o, d)
            })
            .collect();
        let gpu = probe_rays(&device, &queue, &grid, &rays, 10_000);
        let (mut exact, mut hits, mut max_dt) = (0, 0, 0f32);
        let mut bad = vec![];
        for (i, &(o, d)) in rays.iter().enumerate() {
            let r = raycast_reference(&w, IVec3::ZERO, dims * 8, o, d, 10_000);
            match (r, gpu[i]) {
                (RayResult::Hit(a), RayResult::Hit(b)) if a.cell == b.cell && a.normal == b.normal && a.material == b.material => {
                    exact += 1;
                    hits += 1;
                    max_dt = max_dt.max((a.t - b.t).abs());
                }
                (RayResult::Miss, RayResult::Miss) => exact += 1,
                (a, b) => bad.push((i, a, b)),
            }
        }
        eprintln!("GPU ray test ({}, {:?}): {exact}/10000 exact, {hits} hits, max |Δt| = {max_dt:.5} cells, mismatches {}", info.name, info.backend, bad.len());
        for b in bad.iter().take(5) {
            eprintln!("  mismatch: {b:?}");
        }
        assert!(bad.is_empty(), "{} rays differ", bad.len());
        assert!(max_dt <= 0.01, "distance error {max_dt} cells > 0.001 m");
    }

    /// Boundary cases on the GPU: axis-parallel, negative, exact diagonal (corner ties),
    /// start inside solid, start outside the box.
    #[test]
    fn gpu_edge_cases_match_reference() {
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("GPU edge-case test skipped: no GPU");
            return;
        };
        let p = GenParams { chunks: IVec3::new(3, 8, 3), ..Default::default() };
        let w = generate_world(&p);
        let dims = p.chunks * 4;
        let grid = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let mut rays = vec![];
        for o in [Vec3::new(10.5, 200.5, 10.5), Vec3::new(48.0, 180.0, 48.0), Vec3::new(-20.0, 150.0, 30.25), Vec3::new(50.5, 20.5, 50.5)] {
            for d in [
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(0.0, -1.0, 1.0),
                Vec3::new(2.0, -1.0, 0.0),
            ] {
                rays.push((o, d.normalize()));
            }
        }
        let gpu = probe_rays(&device, &queue, &grid, &rays, 10_000);
        let mut bad = 0;
        for (i, &(o, d)) in rays.iter().enumerate() {
            let r = raycast_reference(&w, IVec3::ZERO, dims * 8, o, d, 10_000);
            let same = match (r, gpu[i]) {
                (RayResult::Hit(a), RayResult::Hit(b)) => a.cell == b.cell && a.normal == b.normal && (a.t - b.t).abs() <= 0.01,
                (a, b) => a == b,
            };
            if !same {
                bad += 1;
                eprintln!("  edge case differs: o={o} d={d}: cpu {r:?} gpu {:?}", gpu[i]);
            }
        }
        eprintln!("GPU edge cases: {}/{} match", rays.len() - bad, rays.len());
        assert_eq!(bad, 0);
    }

    /// Packed brick decode on the GPU: bricks with 1..300 distinct materials
    /// (bit widths 0, 1, 2, 4, 8 and raw 16) and sparse occupancy so rays travel
    /// deep inside them; every hit must match the CPU reference exactly.
    #[test]
    fn gpu_packed_widths_match_reference() {
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("packed brick GPU test skipped: no GPU");
            return;
        };
        let mut w = papinvox_core::world::World::new();
        let ks = [1u32, 2, 3, 4, 5, 16, 17, 200, 300];
        let mut rng = Rng::new(17);
        let dims_c = IVec3::new(2, 2, 2);
        let size = dims_c * 32;
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let b = IVec3::new(x, y, z) / 8;
                    let k = ks[((b.x + b.y * 7 + b.z * 13) as usize) % ks.len()];
                    // every 5th brick is solid (FULL record, no mask), the rest sparse
                    let full = (b.x + 2 * b.y + 3 * b.z) % 5 == 0;
                    if full || rng.next_u32() % 100 < 4 {
                        // offset ids so raw-mode bricks use ids above 255
                        let m = 1 + (rng.next_u32() % k) + if k > 256 { 400 } else { 0 };
                        w.set_raw(IVec3::new(x, y, z), m as u16);
                    }
                }
            }
        }
        w.compact_all();
        let dims = dims_c * 4;
        let grid = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let mut rays = vec![];
        for _ in 0..4000 {
            let o = Vec3::new(rng.f32(), rng.f32(), rng.f32()) * size.as_vec3();
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
            rays.push((o, d));
        }
        let gpu = probe_rays(&device, &queue, &grid, &rays, 10_000);
        let mut bad = 0;
        let mut mats = std::collections::HashSet::new();
        for (i, &(o, d)) in rays.iter().enumerate() {
            let r = raycast_reference(&w, IVec3::ZERO, dims * 8, o, d, 10_000);
            match (r, gpu[i]) {
                (RayResult::Hit(a), RayResult::Hit(b)) if a.cell == b.cell && a.normal == b.normal && a.material == b.material => {
                    mats.insert(a.material);
                }
                (RayResult::Miss, RayResult::Miss) => {}
                (a, b) => {
                    bad += 1;
                    if bad < 5 {
                        eprintln!("  packed brick differs: cpu {a:?} gpu {b:?}");
                    }
                }
            }
        }
        eprintln!("packed brick GPU: {} rays, {} distinct materials hit, mismatches {bad}", rays.len(), mats.len());
        assert_eq!(bad, 0);
        assert!(mats.iter().any(|&m| m > 255), "raw 16-bit bricks were not exercised");
        let full_records = grid
            .brick_entries()
            .filter(|&e| e != 0 && e & papinvox_core::raycast::UNIFORM_BIT == 0)
            .filter(|&e| grid.pool[e as usize - 1] & papinvox_core::packed::FULL_BIT != 0)
            .count();
        assert!(full_records > 0, "FULL records were not exercised");
    }

    /// The drawn body surface on the GPU (rotated local DDA, shared pool and
    /// index) matches the CPU body raycast used for picking and the collider check.
    #[test]
    fn gpu_bodies_match_cpu() {
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("body GPU test skipped: no GPU");
            return;
        };
        // a few bodies apart, then a crowd whose boxes overlap (the hierarchy
        // must still give the nearest hit), then one body alone
        for count in [5u64, 48, 1] {
            for format in [papinvox_core::raycast::BodyFormat::Bricks, papinvox_core::raycast::BodyFormat::Flat, papinvox_core::raycast::BodyFormat::Auto] {
                bodies_match_cpu(&device, &queue, count, format);
            }
        }
    }

    fn bodies_match_cpu(device: &wgpu::Device, queue: &wgpu::Queue, count: u64, format: papinvox_core::raycast::BodyFormat) {
        use papinvox_core::body::VoxelBody;
        use papinvox_core::material::ids;
        let mut rng = Rng::new(21 + count);
        let mut bodies = vec![];
        for k in 0..count {
            let d = IVec3::new(5 + (k as i32 * 3) % 13, 4 + (k as i32 * 5) % 11, 6 + (k as i32 * 7) % 9);
            let mut cells = vec![];
            for z in 0..d.z {
                for y in 0..d.y {
                    for x in 0..d.x {
                        if !rng.next_u32().is_multiple_of(3) {
                            cells.push((IVec3::new(x, y, z), [ids::BRICK, ids::PLANKS, ids::STONE, ids::LOG, ids::GLOW][(rng.next_u32() % 5) as usize]));
                        }
                    }
                }
            }
            let pos = if count <= 5 {
                Vec3::new(20.0 + k as f32 * 25.0, 40.0 + (k % 2) as f32 * 8.0, 30.0)
            } else {
                Vec3::new(10.0 + (k % 8) as f32 * 11.0, 20.0 + (k / 8) as f32 * 9.0, 25.0 + (k % 3) as f32 * 6.0)
            };
            let rot = glam::Quat::from_euler(glam::EulerRot::XYZ, rng.f32() * 6.0, rng.f32() * 6.0, rng.f32() * 6.0);
            bodies.push(VoxelBody::from_local(k + 1, d, &cells, pos, rot));
        }
        let mut grid = GpuGrid::new(IVec3::ZERO, IVec3::new(4, 4, 4));
        grid.body_format = format;
        grid.set_bodies(&bodies).expect("bodies uploaded");
        let flat = grid.body_slots.iter().filter(|s| s.is_flat()).count();
        let poses: Vec<(Vec3, glam::Quat)> = bodies.iter().map(|b| (b.pos, b.rot)).collect();
        let mut rays = vec![];
        for _ in 0..6000 {
            let b = &bodies[(rng.next_u32() as u64 % count) as usize];
            let target = b.to_world(b.dims.as_vec3() * Vec3::new(rng.f32(), rng.f32(), rng.f32()));
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
            rays.push((target - d * 60.0, d));
        }
        let gpu = probe_bodies(device, queue, &grid, &poses, &rays);
        let (mut same, mut hits, mut bad, mut max_dt) = (0, 0, 0, 0f32);
        for (i, &(o, d)) in rays.iter().enumerate() {
            let cpu = bodies.iter().enumerate().filter_map(|(k, b)| b.raycast(o, d, 1e9).map(|h| (k, h))).min_by(|a, b| a.1.t.total_cmp(&b.1.t));
            match (cpu, gpu[i]) {
                (None, None) => same += 1,
                (Some((k, h)), Some((gk, gc, gn, gt, gm))) if k == gk && h.local_cell == gc && h.local_normal == gn && h.material == gm => {
                    same += 1;
                    hits += 1;
                    max_dt = max_dt.max((h.t - gt).abs());
                }
                (a, b) => {
                    bad += 1;
                    if bad <= 3 {
                        eprintln!("  body differs: cpu {a:?} gpu {b:?}");
                    }
                }
            }
        }
        eprintln!(
            "body GPU, {count} bodies ({format:?}, {flat} flat): {same}/{} exact ({hits} hits), max |Δt| {max_dt:.5} cells, mismatches {bad}",
            rays.len()
        );
        assert!(hits > 2000, "{hits}");
        // rotation is applied as quaternion on the CPU and as a matrix on the GPU:
        // rays grazing a cell edge may round differently (allow 0.2 %)
        assert!(bad * 500 <= rays.len(), "{bad} rays differ");
        assert!(max_dt <= 0.01);
    }

    /// Surface ordering for three cameras (above the water, under it,
    /// behind an opaque wall). A fan of pixel rays per camera must give the same
    /// water entry/exit and opaque hit on the GPU as the CPU reference, and a few
    /// known pixels must have the expected order.
    #[test]
    fn gpu_water_surface_order() {
        use papinvox_core::material::ids::{STONE, WATER};
        use papinvox_core::raycast::water_segment_reference;
        use papinvox_core::world::{EditShape, World, AIR};
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("water ray GPU test skipped: no GPU");
            return;
        };
        let mut w = World::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        // stone basin, open at the top, water up to y = 30
        w.apply_edit(1, EditShape::Box { min: IVec3::new(4, 0, 4), max: IVec3::new(60, 34, 60) }, STONE);
        w.apply_edit(2, EditShape::Box { min: IVec3::new(8, 8, 8), max: IVec3::new(56, 34, 56) }, AIR);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(8, 8, 8), max: IVec3::new(56, 30, 56) }, WATER);
        let dims = IVec3::splat(8);
        let grid = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let cams = [
            ("above water", Vec3::new(24.5, 45.5, 24.5), Vec3::NEG_Y),
            ("under water", Vec3::new(24.5, 20.5, 24.5), Vec3::Y),
            ("behind the wall", Vec3::new(62.5, 20.5, 32.5), Vec3::NEG_X),
        ];
        let mut rays = vec![];
        for &(_, o, fwd) in &cams {
            let right = if fwd.x != 0.0 { Vec3::Z } else { Vec3::X };
            let up = fwd.cross(right);
            for j in 0..24 {
                for i in 0..24 {
                    let (u, v) = ((i as f32 + 0.5) / 24.0 * 2.0 - 1.0, (j as f32 + 0.5) / 24.0 * 2.0 - 1.0);
                    rays.push((o, (fwd + right * u * 0.9 + up * v * 0.9).normalize()));
                }
            }
            rays.push((o, fwd)); // centre pixel, checked by value below
        }
        let gpu = probe_water(&device, &queue, &grid, &rays);
        let mut bad = 0;
        for (i, &(o, d)) in rays.iter().enumerate() {
            let (e, x, r) = water_segment_reference(&w, IVec3::ZERO, dims * 8, o, d, 10_000);
            let (ge, gx, gt, gm) = gpu[i];
            let close = |a: f32, b: f32| (a < 0.0 && b < 0.0) || (a - b).abs() <= 0.01;
            let hit_ok = match r {
                RayResult::Hit(h) => gm == h.material as i32 && close(h.t, gt),
                RayResult::Miss => gm == -1,
                RayResult::StepLimit => gm == -2,
            };
            if !(close(e, ge) && close(x, gx) && hit_ok) {
                bad += 1;
                if bad < 5 {
                    eprintln!("  water order differs: o={o} d={d}: cpu ({e}, {x}, {r:?}) gpu ({ge}, {gx}, {gt}, {gm})");
                }
            }
        }
        let n = 24 * 24 + 1;
        let centre = |k: usize| gpu[k * n + n - 1];
        // above: water at 15, no exit before the floor, floor at 37.5
        let (e, x, t, m) = centre(0);
        assert!((e - 15.5).abs() < 1e-3 && x < 0.0 && (t - 37.5).abs() < 1e-3 && m == STONE as i32, "{:?}", centre(0));
        // under water: inside from t = 0, leaves through the surface at 9.5, then sky
        let (e, x, _, m) = centre(1);
        assert!(e == 0.0 && (x - 9.5).abs() < 1e-3 && m == -1, "{:?}", centre(1));
        // behind the wall: the wall hides the water completely
        let (e, x, t, m) = centre(2);
        assert!(e < 0.0 && x < 0.0 && (t - 2.5).abs() < 1e-3 && m == STONE as i32, "{:?}", centre(2));
        eprintln!("water ray GPU: {} rays, mismatches {bad}", rays.len());
        assert_eq!(bad, 0);
    }

    /// All-water groups (32³) and bricks are crossed in one step on the GPU:
    /// water entry/exit and the first opaque hit must still match the CPU
    /// reference, from inside the water, from above the world and grazing,
    /// across an air bubble, a stone pillar and the world edge.
    #[test]
    fn gpu_water_full_groups() {
        use papinvox_core::material::ids::{STONE, WATER};
        use papinvox_core::raycast::water_segment_reference;
        use papinvox_core::world::{EditShape, World, AIR};
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("uniform water group GPU test skipped: no GPU");
            return;
        };
        let mut w = World::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: IVec3::new(64, 4, 64) }, STONE);
        w.apply_edit(2, EditShape::Box { min: IVec3::new(0, 4, 0), max: IVec3::new(64, 64, 64) }, WATER);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(14, 40, 14) }, STONE);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(16, 16, 40), max: IVec3::new(24, 24, 48) }, AIR);
        let dims = IVec3::splat(8);
        let grid = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let uniform_water = grid.groups.iter().filter(|&&g| g == papinvox_core::raycast::UNIFORM_BIT | WATER as u32).count();
        assert!(uniform_water > 0, "the scene must contain all-water groups");
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let origins = [Vec3::new(40.5, 50.5, 40.5), Vec3::new(20.3, 20.2, 44.1), Vec3::new(30.5, 70.0, 30.5), Vec3::new(-5.0, 33.0, 31.7)];
        let mut rays = vec![];
        for &o in &origins {
            for _ in 0..500 {
                let d = Vec3::new(rnd(), rnd(), rnd());
                if d.length() > 0.1 {
                    rays.push((o, d.normalize()));
                }
            }
            for d in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
                rays.push((o, d));
            }
        }
        let gpu = probe_water(&device, &queue, &grid, &rays);
        let mut bad = 0;
        for (i, &(o, d)) in rays.iter().enumerate() {
            let (e, x, r) = water_segment_reference(&w, IVec3::ZERO, dims * 8, o, d, 10_000);
            let (ge, gx, gt, gm) = gpu[i];
            let close = |a: f32, b: f32| (a < 0.0 && b < 0.0) || (a - b).abs() <= 0.01;
            let hit_ok = match r {
                RayResult::Hit(h) => gm == h.material as i32 && close(h.t, gt),
                RayResult::Miss => gm == -1,
                RayResult::StepLimit => gm == -2,
            };
            if !(close(e, ge) && close(x, gx) && hit_ok) {
                bad += 1;
                if bad < 5 {
                    eprintln!("  uniform water group differs: o={o} d={d}: cpu ({e}, {x}, {r:?}) gpu ({ge}, {gx}, {gt}, {gm})");
                }
            }
        }
        eprintln!("uniform water group GPU: {} rays, {uniform_water} uniform water groups, mismatches {bad}", rays.len());
        assert_eq!(bad, 0);
    }
}
