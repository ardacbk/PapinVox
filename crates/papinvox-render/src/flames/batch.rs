//! Send the pose of a brick once, with a list of the dry fuel boxes it
//! actually contains. Each box fits in six three-bit cell coordinates.
//! The gas shader unpacks them independently, including on a moving body.
use super::*;
use glam::Quat;
use papinvox_core::{lights::BrickLight, world::BRICK};

const BOXES: usize = 32;
const _: () = assert!(BRICK == 8);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct Block {
    // Position of the brick in grid coordinates and the exhaust height.
    origin: [f32; 4],
    rotation: [f32; 4],
    // A zero ends the list. Both endpoints are inclusive.
    boxes: [u32; BOXES],
}

#[derive(Clone, Copy)]
pub(crate) struct Batch {
    /// Only used for lighting, visibility and allocating gas pages.
    pub envelope: Flame,
    pub(super) block: Block,
}

impl Batch {
    pub(crate) fn boxes(&self) -> usize {
        self.block.boxes.partition_point(|&word| word != 0)
    }
}

fn encode(p: Vec3) -> u32 {
    let p = p.as_uvec3();
    debug_assert!(p.max_element() < 8);
    p.x | p.y << 3 | p.z << 6
}

/// Groups never span bricks or materials. Keep steady emitters out of
/// the flame pass, even when a lamp and a wick occupy the same brick.
pub(crate) fn gather<'a>(inputs: impl IntoIterator<Item = &'a BrickLight>, pos: Vec3, rot: Quat, burning: &mut Vec<Batch>, steady: &mut Vec<lights::Source>) {
    let cpm = (10 * papinvox_core::RES) as f32;
    let mut inputs = inputs.into_iter().peekable();
    while let Some(mut light) = inputs.next().copied() {
        let Some(mut bounds) = light.wick else {
            if let Some(mut src) = lights::Source::of(&light, Vec3::ZERO) {
                src.centre = pos + rot * src.centre;
                steady.push(src);
            }
            continue;
        };
        let side = BRICK as f32;
        let origin = (bounds.lo / side).floor() * side;
        let pack = |lo, hi| 1 + (encode(lo - origin) | encode(hi - origin - Vec3::ONE) << 9);
        let mut boxes = [0u32; BOXES];
        boxes[0] = pack(bounds.lo, bounds.hi);
        for dst in &mut boxes[1..] {
            let Some(next) = inputs.peek() else { break };
            let Some(w) = next.wick else { break };
            if w.height != bounds.height || next.radiance != light.radiance || w.lo.cmplt(origin).any() || w.hi.cmpgt(origin + side).any() {
                break;
            }
            // Do not replace distant point lights with one in the gap.
            let gap = bounds.lo.max(w.lo) - bounds.hi.min(w.hi);
            if gap.max_element() > bounds.height * cpm {
                break;
            }
            bounds.lo = bounds.lo.min(w.lo);
            bounds.hi = bounds.hi.max(w.hi);
            light.cells += next.cells;
            *dst = pack(w.lo, w.hi);
            inputs.next();
        }
        light.wick = Some(bounds);
        let envelope = light.flame_on(pos, rot).unwrap();
        let block = Block { origin: (pos + rot * origin).extend(envelope.height).to_array(), rotation: rot.to_array(), boxes };
        burning.push(Batch { envelope, block });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::lights::Wick;

    fn chip(lo: Vec3, size: Vec3) -> BrickLight {
        BrickLight {
            centre: lo + size * 0.5,
            half: size * 0.5,
            radiance: Vec3::ONE,
            cells: size.element_product() as u32,
            wick: Some(Wick { lo, hi: lo + size, height: 0.42 }),
            finish: 0,
        }
    }

    fn decode(word: u32) -> Vec3 {
        Vec3::new((word & 7) as f32, ((word >> 3) & 7) as f32, ((word >> 6) & 7) as f32)
    }

    #[test]
    fn a_dense_crown_keeps_every_patch_in_the_visible_budget() {
        let mut patches = vec![];
        let mut batches = vec![];
        for b in 0..1600 {
            let corner = Vec3::new((b % 20) as f32, (b / 20 % 20) as f32, (b / 400) as f32) * 8.;
            for i in 0..16 {
                let p = Vec3::new((i % 4 * 2) as f32, 0., (i / 4 * 2) as f32);
                patches.push(chip(corner + p, Vec3::new(1., 2., 1.)));
            }
        }
        assert!(patches.len() > 3 * MAX_FLAMES);
        gather(&patches, Vec3::ZERO, Quat::IDENTITY, &mut batches, &mut vec![]);
        assert_eq!(batches.len(), 1600);
        let visible = in_view(&batches, Vec3::ZERO, Vec3::Z, 10., 24.);
        let count = visible.iter().map(|b| b.block.boxes.iter().filter(|&&w| w != 0).count()).sum::<usize>();
        assert_eq!(count, patches.len());
        // (2 MB of it are for a gale, in which each may reach 64 pages)
        assert!(SEEDS * 4 + MAX_FLAMES * std::mem::size_of::<Block>() <= 7 << 19);
    }

    #[test]
    fn full_lists_continue_into_new_groups_without_losing_a_corner() {
        let mut entries = vec![];
        for i in 0..64 {
            entries.push(chip(Vec3::new((i % 8) as f32, 0., (i / 8) as f32), Vec3::Y + Vec3::ONE));
        }
        entries.push(chip(Vec3::splat(7.), Vec3::ONE));
        entries.push(chip(Vec3::splat(8.), Vec3::splat(8.)));
        let rot = Quat::from_rotation_z(1.2);
        let pos = Vec3::new(1., 6., 12.);
        let mut batches = vec![];
        gather(&entries, pos, rot, &mut batches, &mut vec![]);
        assert_eq!(batches.len(), 4);
        let mut n = 0;
        for batch in batches {
            let block = batch.block;
            let origin = Vec3::from_slice(&block.origin);
            for word in block.boxes.into_iter().take_while(|&w| w != 0) {
                let lo = decode(word - 1);
                let hi = decode((word - 1) >> 9) + 1.;
                let w = entries[n].wick.unwrap();
                assert!((origin + rot * lo - (pos + rot * w.lo)).length() < 1e-4);
                assert!((origin + rot * hi - (pos + rot * w.hi)).length() < 1e-4);
                n += 1;
            }
        }
        assert_eq!(n, entries.len());
    }
}
