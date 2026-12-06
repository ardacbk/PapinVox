//! Resolution 4 (2.5 cm cells, the demo's default). The resolution is
//! process-wide, so these tests live in their own test binary.

use voxel_core::flora::specimens;
use voxel_core::gen::{generate_world, GenParams};
use voxel_core::glam::Vec3;
use voxel_core::player::Player;

const R: i32 = 4;

/// A crouching player walks into the hollow plane tree through its doorway
/// and can stand up inside; standing it stops at the doorway.
#[test]
fn hollow_plane_fits_a_crouching_player_at_2_5cm() {
    voxel_core::set_res(R);
    let p = GenParams::specimens(R, false);
    let world = generate_world(&p);
    let (f, _) = specimens(&p, false);
    let base = f.hollows[0].0;
    let none = |_: Vec3, _: Vec3| false;
    let walk = |crouch: bool| {
        let mut pl = Player::new(base - Vec3::Z * 25.0 * R as f32);
        pl.crouch(&world, &none, crouch);
        for _ in 0..240 {
            pl.step(&world, Vec3::Z * 12.0 * R as f32, false, 1.0 / 60.0);
        }
        pl
    };
    let mut pl = walk(true);
    assert!((pl.pos.z - base.z).abs() < 4.0 * R as f32 && (pl.pos.y - base.y).abs() < 1.0, "inside the hollow: {} (base {base})", pl.pos);
    pl.crouch(&world, &none, false);
    assert!(!pl.crouching, "room to stand up inside");
    let pl = walk(false);
    assert!(base.z - pl.pos.z > 5.0 * R as f32, "standing it stops at the doorway: {} (base {base})", pl.pos);
}
