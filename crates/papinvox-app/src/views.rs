//! Where a generated scene is first seen from.

use glam::{IVec3, Vec3};
use papinvox_core::gen::{GenParams, Scene};
use papinvox_core::world::World;
use papinvox_core::RES;
use papinvox_render::Camera;

/// The first view of the scene `params` made `world`.
pub fn first_view(params: &GenParams, world: &World) -> Camera {
    let size = (params.chunks * 32).as_vec3();
    match params.scene {
        Scene::Acceptance => acceptance_camera(),
        Scene::Forest => forest_camera(),
        Scene::Vale | Scene::Alpine => {
            let pad = papinvox_core::gen::vale_landing(params).as_vec3();
            let r = RES as f32;
            let eye = pad + Vec3::new(-22., 16.5, -22.) * r;
            Camera::look_at(eye, pad + Vec3::new(9., 0., 12.) * r, 65.)
        }
        Scene::Wildwood => {
            let r = RES as f32;
            // Look downstream from a dry bank with enough headroom.
            use papinvox_core::gen::{column, stream_center_z};
            let x = 130.0 * r;
            let mid = stream_center_z(params, x) as i32;
            let bank = (5..=86).step_by(3).find_map(|d| {
                let z = mid + d * RES;
                let (h, mat) = column(params, x as i32, z);
                if mat != papinvox_core::material::ids::GRASS || !(params.wl() + 6 * RES..=params.wl() + 13 * RES).contains(&h) {
                    return None;
                }
                let clear = (0..=18 * RES).all(|dy| !papinvox_core::material::blocks_player(world.material(IVec3::new(x as i32, h + dy, z))));
                clear.then_some(Vec3::new(x, h as f32 + 16.5 * r, z as f32))
            });
            let eye = bank.unwrap_or_else(|| Vec3::new(174.0 * r, params.wl() as f32 + 25.0 * r, stream_center_z(params, 174.0 * r) - 49.0 * r));
            let aim = eye.x + 54.0 * r;
            Camera::look_at(eye, Vec3::new(aim, params.wl() as f32 + 3.0 * r, stream_center_z(params, aim)), 61.0)
        }
        Scene::Landscape | Scene::Highlands | Scene::Gorge | Scene::Stored | Scene::Custom { .. } => bridge_camera(params),
        Scene::Specimens { .. } => {
            Camera::look_at(Vec3::new(size.x * 0.5, 4.0 * 10.0 * RES as f32, -2.0), Vec3::new(size.x * 0.5, 2.5 * 10.0 * RES as f32, size.z * 0.5), 60.0)
        }
    }
}

/// Standing on the stream bank, looking along the water at the footbridge.
fn bridge_camera(p: &GenParams) -> Camera {
    let r = RES as f32;
    let mid = (p.chunks * 32).as_vec3() * 0.5;
    let bz = papinvox_core::gen::stream_center_z(p, mid.x);
    let cx = mid.x - 150.0 * r;
    let cz = papinvox_core::gen::stream_center_z(p, cx) - 30.0 * r;
    let (h, _) = papinvox_core::gen::column(p, cx as i32, cz as i32);
    let pos = Vec3::new(cx, h.max(p.wl()) as f32 + 28.0 * r, cz);
    Camera::look_at(pos, Vec3::new(mid.x, p.wl() as f32 + 8.0 * r, bz), 70.0)
}

/// View of the acceptance scene: reservoir on the left, channel with the
/// walkway in the middle, basin on the right.
fn acceptance_camera() -> Camera {
    let r = RES as f32;
    Camera::look_at(Vec3::new(70.0, 118.0, 58.0) * r, Vec3::new(72.0, 28.0, 32.0) * r, 70.0)
}

/// The forest model's reference view: given in 5 cm model cells (engine
/// axes), 49° vertical field of view.
fn forest_camera() -> Camera {
    let k = RES as f32 / 2.0;
    Camera::look_at(Vec3::new(173.0, 86.0, 147.0) * k, Vec3::new(123.0, 24.0, 55.0) * k, 49.0)
}
