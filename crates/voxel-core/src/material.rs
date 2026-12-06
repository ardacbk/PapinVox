//! Material catalog. The id is the stable key; the array order is not used
//! as an id anywhere (P02: "Kimlik ile dizi sırasının birbirine karışması engellenir").

use crate::world::MaterialId;

#[derive(Clone, Debug)]
pub struct Material {
    pub id: MaterialId,
    /// Stable ASCII key (appearance recipes refer to materials by it).
    pub key: &'static str,
    pub name: &'static str,
    /// Linear-ish sRGB albedo.
    pub color: [f32; 3],
    /// kg/m³ (used by P06 mass).
    pub density: f32,
    pub friction: f32,
    /// Ray passes through (tinted) instead of stopping.
    pub transparent: bool,
    /// Foliage: tree tops and flowers. Grass grows in its shade (the grass
    /// scan looks through it).
    pub foliage: bool,
}

pub mod ids {
    use crate::world::MaterialId;
    pub const AIR: MaterialId = 0;
    pub const STONE: MaterialId = 1;
    pub const DIRT: MaterialId = 2;
    pub const GRASS: MaterialId = 3;
    pub const SAND: MaterialId = 4;
    pub const LOG: MaterialId = 5;
    pub const LEAVES: MaterialId = 6;
    pub const PLANKS: MaterialId = 7;
    pub const GRAVEL: MaterialId = 8;
    pub const WATER: MaterialId = 9;
    pub const BRICK: MaterialId = 10;
    pub const GLOW: MaterialId = 11;
    // catalog v2: the materials of the forest scene
    pub const LEAVES_PINK: MaterialId = 12;
    pub const LEAVES_COPPER: MaterialId = 13;
    pub const FLOWER_YELLOW: MaterialId = 14;
    pub const FLOWER_PURPLE: MaterialId = 15;
    pub const FLOWER_CYAN: MaterialId = 16;
    pub const FLOWER_PINK: MaterialId = 17;
    pub const FLOWER_CENTRE: MaterialId = 18;
    pub const PATH: MaterialId = 19;
}

/// The catalog only grows: ids are never reused or changed, new ones are
/// added at the end and the version goes up. A save made with an older
/// catalog therefore still opens (see `save::header`).
pub const CATALOG_VERSION: u32 = 2;

pub fn catalog() -> Vec<Material> {
    use ids::*;
    let m = |id, key, name, color: [f32; 3], density, friction, transparent| Material { id, key, name, color, density, friction, transparent, foliage: false };
    let leaf = |id, key, name, color: [f32; 3]| Material { foliage: true, ..m(id, key, name, color, 300.0, 0.5, false) };
    let flower = |id, key, name, color: [f32; 3]| Material { foliage: true, ..m(id, key, name, color, 200.0, 0.4, false) };
    let srgb = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    vec![
        m(AIR, "air", "hava", [0.0, 0.0, 0.0], 1.2, 0.0, true),
        m(STONE, "stone", "taş", [0.42, 0.42, 0.44], 2600.0, 0.8, false),
        m(DIRT, "dirt", "toprak", [0.40, 0.27, 0.16], 1500.0, 0.7, false),
        m(GRASS, "grass", "çimen", [0.30, 0.46, 0.17], 1400.0, 0.7, false),
        m(SAND, "sand", "kum", [0.80, 0.72, 0.50], 1600.0, 0.6, false),
        m(LOG, "log", "kütük", [0.36, 0.24, 0.13], 700.0, 0.6, false),
        leaf(LEAVES, "leaves", "yaprak", [0.17, 0.36, 0.12]),
        m(PLANKS, "planks", "tahta", [0.62, 0.46, 0.27], 600.0, 0.6, false),
        m(GRAVEL, "gravel", "çakıl", [0.50, 0.48, 0.45], 1800.0, 0.8, false),
        m(WATER, "water", "su", [0.10, 0.30, 0.40], 1000.0, 0.0, true),
        m(BRICK, "brick", "tuğla", [0.60, 0.25, 0.20], 1900.0, 0.8, false),
        m(GLOW, "glow", "ışık taşı", [1.00, 0.85, 0.50], 2000.0, 0.8, false),
        leaf(LEAVES_PINK, "leaves_pink", "pembe yaprak", srgb(226, 142, 162)),
        leaf(LEAVES_COPPER, "leaves_copper", "bakır yaprak", srgb(187, 93, 61)),
        flower(FLOWER_YELLOW, "flower_yellow", "sarı çiçek", srgb(254, 211, 102)),
        flower(FLOWER_PURPLE, "flower_purple", "mor çiçek", srgb(175, 129, 224)),
        flower(FLOWER_CYAN, "flower_cyan", "camgöbeği çiçek", srgb(124, 207, 211)),
        flower(FLOWER_PINK, "flower_pink", "pembe çiçek", srgb(246, 151, 200)),
        flower(FLOWER_CENTRE, "flower_centre", "çiçek göbeği", srgb(108, 73, 57)),
        m(PATH, "path", "patika", srgb(195, 145, 90), 1600.0, 0.7, false),
    ]
}

/// Does this material stop a ray / count as solid for picking & collision?
#[inline]
pub fn blocks_ray(m: MaterialId) -> bool {
    m != ids::AIR && m != ids::WATER
}

/// Materials the player can place, in hotbar order.
pub const PLACEABLE: [MaterialId; 9] = [ids::STONE, ids::DIRT, ids::GRASS, ids::SAND, ids::PLANKS, ids::LOG, ids::BRICK, ids::GLOW, ids::WATER];

#[cfg(test)]
mod tests {
    use super::*;

    /// Ids and keys are unique and ids never move (the catalog only grows).
    #[test]
    fn catalog_ids_and_keys_are_stable() {
        let c = catalog();
        for (i, m) in c.iter().enumerate() {
            assert_eq!(m.id as usize, i, "{} out of place", m.key);
            assert!(m.key.is_ascii() && !m.key.contains(' '), "{}", m.key);
            assert_eq!(c.iter().filter(|o| o.key == m.key).count(), 1, "{}", m.key);
        }
        assert_eq!(c[ids::GLOW as usize].key, "glow");
        assert_eq!(c[ids::PATH as usize].key, "path");
    }
}
