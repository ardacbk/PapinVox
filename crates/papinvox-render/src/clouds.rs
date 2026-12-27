//! The shadow of the clouds on the land (clouds.wgsl): a map of it round the
//! eye, worked out for every frame. Each lit pixel, leaf and step of a light
//! shaft asks for it, and it is the same soft patch for thousands of them.

use super::*;
use glam::{IVec2, Vec2};

/// Metres up to the cloud layer and across a cloud voxel (clouds.wgsl
/// `CLOUD_LO`, `CLOUD_CELL`).
const FOOT_M: f32 = 560.0;
const CELL_M: f32 = 20.0;
/// Texels across the map (`CLOUD_SHADE`), a voxel each: nearly 8 km to each
/// side.
const SHADE: i32 = 768;
pub(crate) const CLOUD_SHADE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(crate) struct Clouds {
    slots: Slots,
    pipeline: wgpu::ComputePipeline,
    shade: wgpu::TextureView,
}

impl Clouds {
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
        let slots = Slots::new(device, "clouds", wgpu::ShaderStages::COMPUTE, &[PARAMS, LOOK_NOISE, LOOK_SAMPLER, CLOUD_SHADE_OUT]);
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
        let size = (SHADE as u32, SHADE as u32 + 1);
        Self {
            pipeline: compute_pipeline(device, &slots.pipeline_layout(device, &[]), module, "shade_clouds", cache),
            slots,
            shade: texture(device, "cloud shadow", size, CLOUD_SHADE_FORMAT, usage).create_view(&Default::default()),
        }
    }

    /// What the passes read of it.
    pub(crate) fn bind<'a>(&'a self, bound: Bound<'a>) -> Bound<'a> {
        bound.views([(CLOUD_SHADE, &self.shade)])
    }

    /// The group to work it out with.
    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        self.slots.group(device, &bound.clone().views([(CLOUD_SHADE_OUT, &self.shade)]))
    }

    /// Low corner of the map (`Params::cloud_map`) for an eye at `eye`
    /// (metres, in the clouds' drifting frame) and the light from `key`.
    pub(crate) fn corner(eye: Vec3, key: Vec3) -> IVec2 {
        // (the shader has no shadow with the light lower than that)
        let foot = Vec2::new(eye.x, eye.z) + Vec2::new(key.x, key.z) * ((FOOT_M - eye.y).max(0.0) / key.y.max(0.03));
        (foot / CELL_M).floor().as_ivec2() - SHADE / 2
    }

    /// Work it out (the uniforms of the frame are written).
    pub(crate) fn run(&self, cp: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup) {
        cp.set_pipeline(&self.pipeline);
        cp.set_bind_group(0, group, &[]);
        cp.dispatch_workgroups(SHADE as u32 / 8, SHADE as u32 / 8 + 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_lies_round_where_the_light_of_the_eye_comes_through() {
        let key = Vec3::new(0.6, 0.4, -0.3).normalize();
        for eye in [Vec3::new(3.0, 80.0, -4.0), Vec3::new(-7031.0, 300.0, 90_000.0)] {
            let foot = eye + key * ((FOOT_M - eye.y) / key.y);
            let at = (Vec2::new(foot.x, foot.z) / CELL_M).floor().as_ivec2() - Clouds::corner(eye, key);
            assert!((at - SHADE / 2).abs().max_element() <= 1, "{at}");
        }
    }

    /// The grid the world is drawn from moves along with the eye. A place in
    /// the world stays under the same part of the clouds through that: they
    /// go by the wind and the clock alone.
    #[test]
    fn the_clouds_stay_where_they_are_when_the_grid_moves() {
        let s = FrameSettings { wind: Vec2::new(4.0, -2.5), time: 730.0, ..Default::default() };
        let (at, key) = (IVec3::new(5000, 900, -3000), Vec3::new(0.6, 0.4, -0.3).normalize());
        let seen = |origin: IVec3| frame::cloud_place(origin, (at - origin).as_vec3(), &s);
        let first = seen(IVec3::ZERO);
        for origin in [IVec3::new(512, 0, -256), IVec3::new(-4096, 128, 9_984), IVec3::new(8_192, -640, -8_192)] {
            assert!((seen(origin) - first).length() < 1e-2, "{} from {first}", seen(origin));
            let moved = (Clouds::corner(seen(origin), key) - Clouds::corner(first, key)).abs().max_element();
            assert!(moved <= 1, "the map went {moved} texels");
        }
        let later = FrameSettings { time: s.time + 10.0, ..s };
        let drift = frame::cloud_place(IVec3::ZERO, at.as_vec3(), &later) - first;
        assert!((drift - Vec3::new(40.0, 0.0, -25.0)).length() < 1e-2, "{drift}");
    }
}
