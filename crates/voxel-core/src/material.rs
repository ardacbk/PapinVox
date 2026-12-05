//! Material catalog. The id is the stable key; the array order is not used
//! as an id anywhere (P02: "Kimlik ile dizi sırasının birbirine karışması engellenir").

use crate::world::MaterialId;

#[derive(Clone, Debug)]
pub struct Material {
    pub id: MaterialId,
    pub name: &'static str,
    /// Linear-ish sRGB albedo.
    pub color: [f32; 3],
    /// kg/m³ (used by P06 mass).
    pub density: f32,
    pub friction: f32,
    /// Ray passes through (tinted) instead of stopping.
    pub transparent: bool,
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
}

pub const CATALOG_VERSION: u32 = 1;

pub fn catalog() -> Vec<Material> {
    use ids::*;
    let m = |id, name, color: [f32; 3], density, friction, transparent| Material { id, name, color, density, friction, transparent };
    vec![
        m(AIR, "hava", [0.0, 0.0, 0.0], 1.2, 0.0, true),
        m(STONE, "taş", [0.42, 0.42, 0.44], 2600.0, 0.8, false),
        m(DIRT, "toprak", [0.40, 0.27, 0.16], 1500.0, 0.7, false),
        m(GRASS, "çimen", [0.30, 0.46, 0.17], 1400.0, 0.7, false),
        m(SAND, "kum", [0.80, 0.72, 0.50], 1600.0, 0.6, false),
        m(LOG, "kütük", [0.36, 0.24, 0.13], 700.0, 0.6, false),
        m(LEAVES, "yaprak", [0.17, 0.36, 0.12], 300.0, 0.5, false),
        m(PLANKS, "tahta", [0.62, 0.46, 0.27], 600.0, 0.6, false),
        m(GRAVEL, "çakıl", [0.50, 0.48, 0.45], 1800.0, 0.8, false),
        m(WATER, "su", [0.10, 0.30, 0.40], 1000.0, 0.0, true),
        m(BRICK, "tuğla", [0.60, 0.25, 0.20], 1900.0, 0.8, false),
        m(GLOW, "ışık taşı", [1.00, 0.85, 0.50], 2000.0, 0.8, false),
    ]
}

/// Does this material stop a ray / count as solid for picking & collision?
#[inline]
pub fn blocks_ray(m: MaterialId) -> bool {
    m != ids::AIR && m != ids::WATER
}

/// Materials the player can place, in hotbar order.
pub const PLACEABLE: [MaterialId; 9] = [
    ids::STONE,
    ids::DIRT,
    ids::GRASS,
    ids::SAND,
    ids::PLANKS,
    ids::LOG,
    ids::BRICK,
    ids::GLOW,
    ids::WATER,
];
