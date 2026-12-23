use super::*;
use papinvox_core::far::FarLand;
use papinvox_core::lod::FarTerrain;

/// The chunks a walker collides with. Most of the time that is the
/// simulation's world itself: the land past the box is loaded round the
/// player. Where it is not (yet) loaded, a small copy is made of the chunks
/// round the feet with the missing ones filled in: the far land as it is
/// generated past the box, open sky over the box and under it rock.
#[derive(Default)]
pub(super) struct WalkingWorld {
    world: World,
    /// Box, the world's revision, which of its chunks the world had, and
    /// the scene.
    cached: Option<(IVec3, IVec3, u64, Vec<bool>, GenParams)>,
}

impl WalkingWorld {
    pub(super) fn around<'a>(&'a mut self, world: &'a World, origin: &GenParams, feet: Vec3) -> &'a World {
        let chunk = Vec3::splat(CHUNK as f32);
        let metre = Engine::cells_per_metre();
        let lo = ((feet - metre) / chunk).floor().as_ivec3();
        let hi = ((feet + Vec3::new(1.0, 2.5, 1.0) * metre) / chunk).floor().as_ivec3();
        let mut present = Vec::with_capacity(((hi - lo + IVec3::ONE).element_product()) as usize);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    present.push(world.chunk(IVec3::new(x, y, z)).is_some());
                }
            }
        }
        if present.iter().all(|&p| p) {
            return world;
        }
        let home = |x: i32, z: i32| (0..origin.chunks.x).contains(&x) && (0..origin.chunks.z).contains(&z);
        if self
            .cached
            .as_ref()
            .is_some_and(|(a, b, r, p, s)| *a == lo && *b == hi && *r == world.revision && *p == present && papinvox_core::save::same_scene(s, origin))
        {
            return &self.world;
        }
        let far = FarLand::new(origin);
        let same = self.cached.as_ref().is_some_and(|(_, _, _, _, s)| papinvox_core::save::same_scene(s, origin));
        let old = std::mem::take(&mut self.world);
        let mut local = World::new();
        local.mark_all_dirty(); // collision chunks never need per-brick uploads
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                let mut made: Option<Vec<Option<std::sync::Arc<papinvox_core::world::Chunk>>>> = None;
                for y in lo.y..=hi.y {
                    let c = IVec3::new(x, y, z);
                    if let Some(ch) = world.shared_chunk(c) {
                        local.insert_shared_chunk(c, ch.clone());
                    } else if home(x, z) {
                        // over the box: sky; under it: rock (the walker
                        // stands on it, as on any unloaded cell)
                        if y >= origin.chunks.y {
                            local.ensure_chunk(c);
                        }
                    } else if let Some(far) = &far {
                        // what was made here before is the same land
                        let ch = match old.shared_chunk(c).filter(|_| same) {
                            Some(ch) => Some(ch.clone()),
                            None => made.get_or_insert_with(|| far.column(0, x, z, lo.y..hi.y + 1))[(y - lo.y) as usize].take(),
                        };
                        local.insert_shared_chunk(c, ch.unwrap_or_default());
                    }
                    // past the sides of a world without far land: a wall
                }
            }
        }
        self.cached = Some((lo, hi, world.revision, present, origin.clone()));
        self.world = local;
        &self.world
    }
}
