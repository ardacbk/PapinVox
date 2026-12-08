use super::*;
use voxel_core::far::FarLand;

/// Collision chunks around a walker who has crossed the landscape boundary.
/// Only this small neighbourhood is regenerated. Edits, water and bodies in
/// the simulation keep their original coordinates and checkpoint contents.
#[derive(Default)]
pub(super) struct WalkingWorld {
    world: World,
    cached: Option<(IVec3, IVec3, u64, GenParams)>,
}

impl WalkingWorld {
    pub(super) fn around<'a>(&'a mut self, world: &'a World, origin: &GenParams, feet: Vec3) -> &'a World {
        let chunk = Vec3::splat(CHUNK as f32);
        let metre = Engine::cells_per_metre();
        let lo = ((feet - metre) / chunk).floor().as_ivec3();
        let hi = ((feet + Vec3::new(1.0, 2.5, 1.0) * metre) / chunk).floor().as_ivec3();
        if lo.cmpge(IVec3::ZERO).all() && hi.cmplt(origin.chunks).all() {
            return world;
        }
        let Some(far) = FarLand::new(origin) else { return world };
        if self.cached.as_ref().is_some_and(|(a, b, r, p)| *a == lo && *b == hi && *r == world.revision && voxel_core::save::same_scene(p, origin)) {
            return &self.world;
        }
        let reuse = self.cached.as_ref().is_some_and(|(_, _, _, p)| voxel_core::save::same_scene(p, origin));
        let mut local = World::new();
        local.mark_all_dirty(); // collision chunks never need per-brick uploads
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if (0..origin.chunks.x).contains(&x) && (0..origin.chunks.z).contains(&z) {
                    for y in lo.y..=hi.y {
                        let c = IVec3::new(x, y, z);
                        if let Some(ch) = world.chunk(c) {
                            local.insert_chunk(c, ch.clone());
                        } else if y >= origin.chunks.y {
                            local.ensure_chunk(c);
                        }
                    }
                } else if reuse && (lo.y..=hi.y).all(|y| self.world.chunk(IVec3::new(x, y, z)).is_some()) {
                    for y in lo.y..=hi.y {
                        let c = IVec3::new(x, y, z);
                        local.insert_chunk(c, self.world.unload_chunk(c).unwrap());
                    }
                } else {
                    for (y, ch) in (lo.y..=hi.y).zip(far.column(0, x, z, lo.y..hi.y + 1)) {
                        local.insert_chunk(IVec3::new(x, y, z), ch.unwrap_or_default());
                    }
                }
            }
        }
        self.cached = Some((lo, hi, world.revision, origin.clone()));
        self.world = local;
        &self.world
    }
}
