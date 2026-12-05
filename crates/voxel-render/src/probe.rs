//! P03-T01 on real hardware: trace rays on the GPU and read the hits back.

use crate::{Params, TRACE_WGSL};
use glam::{IVec3, Vec3};
use voxel_core::raycast::{GpuGrid, Hit, RayResult};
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
    let shift = (grid.origin_brick * 8).as_vec3();
    let mut ray_data: Vec<[f32; 4]> = Vec::with_capacity(rays.len() * 2);
    for &(o, d) in rays {
        let l = o - shift;
        ray_data.push([l.x, l.y, l.z, 0.0]);
        ray_data.push([d.x, d.y, d.z, 0.0]);
    }
    let params = Params { grid_dims: [grid.dims.x, grid.dims.y, grid.dims.z, max_steps], ..Default::default() };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("probe"), source: wgpu::ShaderSource::Wgsl(TRACE_WGSL.into()) });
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
            ro_storage(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let init = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
    let st = wgpu::BufferUsages::STORAGE;
    let pbuf = init("params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
    let ibuf = init("index", bytemuck::cast_slice(&grid.index), st);
    let pool: &[u32] = if grid.pool.is_empty() { &[0; 64] } else { &grid.pool };
    let poolbuf = init("pool", bytemuck::cast_slice(pool), st);
    let rbuf = init("rays", bytemuck::cast_slice(&ray_data), st);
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
            wgpu::BindGroupEntry { binding: 5, resource: rbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: obuf.as_entire_binding() },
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
    use voxel_core::gen::{generate_world, GenParams};
    use voxel_core::raycast::raycast_reference;
    use voxel_core::rng::Rng;

    /// P03-T01 on the real GPU: 10,000 seeded rays vs the independent CPU reference.
    /// Skips (with the reason printed) when no adapter is available, e.g. on CI.
    #[test]
    fn gpu_matches_cpu_reference() {
        let (device, queue, info) = match headless_device() {
            Ok(x) => x,
            Err(e) => {
                eprintln!("P03-T01 GPU testi atlandı: {e}");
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
        eprintln!(
            "P03-T01 GPU ({}, {:?}): {exact}/10000 birebir, {hits} isabet, max |Δt| = {max_dt:.5} hücre, uyuşmayan {}",
            info.name,
            info.backend,
            bad.len()
        );
        for b in bad.iter().take(5) {
            eprintln!("  uyuşmayan: {b:?}");
        }
        assert!(bad.is_empty(), "{} rays differ", bad.len());
        assert!(max_dt <= 0.01, "distance error {max_dt} cells > 0.001 m");
    }

    /// P03-T02 on the GPU: axis-parallel, negative, exact diagonal (corner ties),
    /// start inside solid, start outside the box.
    #[test]
    fn gpu_edge_cases_match_reference() {
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("P03-T02 GPU testi atlandı: GPU yok");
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
                eprintln!("  sınır vakası farklı: o={o} d={d}: cpu {r:?} gpu {:?}", gpu[i]);
            }
        }
        eprintln!("P03-T02 GPU: {}/{} sınır vakası eşleşti", rays.len() - bad, rays.len());
        assert_eq!(bad, 0);
    }

    /// Packed brick decode on the GPU: bricks with 1..300 distinct materials
    /// (bit widths 0, 1, 2, 4, 8 and raw 16) and sparse occupancy so rays travel
    /// deep inside them; every hit must match the CPU reference exactly.
    #[test]
    fn gpu_packed_widths_match_reference() {
        let Ok((device, queue, _)) = headless_device() else {
            eprintln!("paketli brick GPU testi atlandı: GPU yok");
            return;
        };
        let mut w = voxel_core::world::World::new();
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
                        eprintln!("  paketli brick farkı: cpu {a:?} gpu {b:?}");
                    }
                }
            }
        }
        eprintln!("paketli brick GPU: {} ışın, {} farklı malzeme isabet, uyuşmayan {bad}", rays.len(), mats.len());
        assert_eq!(bad, 0);
        assert!(mats.iter().any(|&m| m > 255), "raw 16-bit bricks were not exercised");
        let full_records = grid
            .index
            .iter()
            .filter(|&&e| e != 0 && e & voxel_core::raycast::UNIFORM_BIT == 0)
            .filter(|&&e| grid.pool[e as usize - 1] & voxel_core::packed::FULL_BIT != 0)
            .count();
        assert!(full_records > 0, "FULL records were not exercised");
    }
}
