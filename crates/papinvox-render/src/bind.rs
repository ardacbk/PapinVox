//! What the shaders are bound to. The trace module and everything added to
//! it (effects, glass, the construction ghost), and the shaders that draw
//! particles and flames, know each buffer and texture of a frame by one
//! number. A pass names the numbers it uses ([`Slots`]); its layout and its
//! bind group follow from them.

use super::*;
use wgpu::{BindingResource, BindingType, ShaderStages};

/// How the shaders declare binding `number`. What a compute pass writes,
/// the stages that draw only read.
fn kind(number: u32, compute: bool) -> BindingType {
    use wgpu::TextureViewDimension::{D2Array, D2, D3};
    let storage = |read_only| BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
    let texture =
        |filterable, view_dimension| BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false };
    let layers = |format, view_dimension| BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension };
    let out = |format| layers(format, D2);
    match number {
        PARAMS | EFFECT_PARAMS | GRASS_PARAMS | LOOK_PARAMS | SUN_MAPS => {
            BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }
        }
        HDR_OUT | HALF_OUT => out(HDR_FORMAT),
        CLOUD_SHADE_OUT => out(CLOUD_SHADE_FORMAT),
        DEPTH_OUT => out(SCENE_DEPTH_FORMAT),
        Z_OUT => out(SCENE_Z_FORMAT),
        SUN_MAP_OUT => layers(SUN_MAP_FORMAT, D2Array),
        SUN_GLASS_OUT => layers(SUN_GLASS_FORMAT, D2Array),
        SUN_MAP | SUN_GLASS => texture(false, D2Array),
        RIPPLES | CURRENTS | DEPTH | PICTURE | Z | HALF => texture(false, D2),
        LOOK_NOISE => texture(true, D3),
        LOOK_LUT | CLOUD_SHADE => texture(true, D2),
        LOOK_SAMPLER => BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        EFFECTS_DEPTH => BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: D2, multisampled: false },
        PROBED | PARTICLES | DRAW_ARGS | ALIVE | GRASS | GRASS_TILES | GRASS_SHOWN | SKY_SAMPLES | RELIEF_CACHE | HITS | DAYLIGHT | LENT | SURFACES | PANES
        | WANTED | CLOTH_CUBES | CLOTH_SHADE_OUT | WINDS_OUT => storage(!compute),
        _ => storage(true),
    }
}

pub(crate) const PARAMS: u32 = 0;
pub(crate) const INDEX: u32 = 1;
pub(crate) const POOL: u32 = 2;
pub(crate) const PALETTE: u32 = 3;
pub(crate) const HDR_OUT: u32 = 4;
pub(crate) const RAYS: u32 = 5;
pub(crate) const PROBED: u32 = 6;
pub(crate) const BODIES: u32 = 7;
pub(crate) const DEPTH_OUT: u32 = 8;
pub(crate) const RIPPLES: u32 = 9;
pub(crate) const PARTICLES: u32 = 10;
pub(crate) const EMITTERS: u32 = 11;
pub(crate) const DRAW_ARGS: u32 = 12;
pub(crate) const ALIVE: u32 = 13;
pub(crate) const EFFECT_PARAMS: u32 = 14;
pub(crate) const GRASS: u32 = 15;
pub(crate) const DEPTH: u32 = 16;
pub(crate) const PICTURE: u32 = 17;
pub(crate) const LOOK_PARAMS: u32 = 18;
pub(crate) const LOOK_NOISE: u32 = 19;
pub(crate) const LOOK_LUT: u32 = 20;
pub(crate) const LOOK_SAMPLER: u32 = 21;
pub(crate) const SUN_MAP_OUT: u32 = 22;
pub(crate) const SUN_MAP: u32 = 23;
pub(crate) const SUN_MAPS: u32 = 24;
pub(crate) const LIGHTS: u32 = 25;
pub(crate) const LIGHT_GRID: u32 = 26;
pub(crate) const HIGHLIGHT: u32 = 27;
pub(crate) const SKY_SAMPLES: u32 = 28;
pub(crate) const LEVELS: u32 = 29;
pub(crate) const NEAR_LAND: u32 = 30;
pub(crate) const RELIEF_CACHE: u32 = 31;
pub(crate) const Z_OUT: u32 = 32;
pub(crate) const Z: u32 = 33;
pub(crate) const HITS: u32 = 34;
pub(crate) const SUN_GLASS: u32 = 35;
pub(crate) const EFFECTS_DEPTH: u32 = 36;
pub(crate) const SUN_GLASS_OUT: u32 = 37;
pub(crate) const DAYLIGHT: u32 = 38;
pub(crate) const LENT: u32 = 39;
pub(crate) const SURFACES: u32 = 40;
pub(crate) const SUN_TILES: u32 = 41;
pub(crate) const CLOTH_SHADE: u32 = 42;
pub(crate) const CURRENTS: u32 = 43;
pub(crate) const PANES: u32 = 44;
pub(crate) const HALF_OUT: u32 = 45;
pub(crate) const HALF: u32 = 46;
pub(crate) const GRASS_PARAMS: u32 = 47;
pub(crate) const GRASS_TILES: u32 = 48;
pub(crate) const GRASS_JOBS: u32 = 49;
pub(crate) const GRASS_SHOWN: u32 = 50;
pub(crate) const CLOUD_SHADE: u32 = 51;
pub(crate) const CLOUD_SHADE_OUT: u32 = 52;
pub(crate) const WANTED: u32 = 53;
pub(crate) const CLOTH_SHADE_OUT: u32 = 54;
pub(crate) const CLOTH_KNOTS: u32 = 55;
pub(crate) const CLOTHS: u32 = 56;
pub(crate) const CLOTH_PATCHES: u32 = 57;
pub(crate) const CLOTH_CUBES: u32 = 58;
pub(crate) const WINDS: u32 = 59;
pub(crate) const WINDS_OUT: u32 = 60;

/// The numbers one pass uses, and their layout.
pub(crate) struct Slots {
    label: &'static str,
    numbers: &'static [u32],
    pub(crate) layout: wgpu::BindGroupLayout,
}

impl Slots {
    pub(crate) fn new(device: &wgpu::Device, label: &'static str, stages: ShaderStages, numbers: &'static [u32]) -> Self {
        let entries: Vec<_> = numbers
            .iter()
            .map(|&binding| wgpu::BindGroupLayoutEntry { binding, visibility: stages, ty: kind(binding, stages == ShaderStages::COMPUTE), count: None })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
        Self { label, numbers, layout }
    }

    /// The pass's pipelines have this group, then `more`.
    pub(crate) fn pipeline_layout(&self, device: &wgpu::Device, more: &[&wgpu::BindGroupLayout]) -> wgpu::PipelineLayout {
        let groups: Vec<_> = std::iter::once(&self.layout).chain(more.iter().copied()).collect();
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(self.label), bind_group_layouts: &groups, push_constant_ranges: &[] })
    }

    /// The pass's group out of all that is `bound`.
    pub(crate) fn group(&self, device: &wgpu::Device, bound: &Bound) -> wgpu::BindGroup {
        let entries: Vec<_> = self
            .numbers
            .iter()
            .map(|&binding| wgpu::BindGroupEntry {
                binding,
                resource: bound.0.iter().rev().find(|b| b.0 == binding).unwrap_or_else(|| panic!("{}: nothing bound at {binding}", self.label)).1.clone(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.label), layout: &self.layout, entries: &entries })
    }
}

/// What there is to bind, by number; of two with the same number the later.
#[derive(Clone, Default)]
pub(crate) struct Bound<'a>(Vec<(u32, BindingResource<'a>)>);

impl<'a> Bound<'a> {
    pub(crate) fn buffers(mut self, buffers: impl IntoIterator<Item = (u32, &'a wgpu::Buffer)>) -> Self {
        self.0.extend(buffers.into_iter().map(|(n, b)| (n, b.as_entire_binding())));
        self
    }

    pub(crate) fn views(mut self, views: impl IntoIterator<Item = (u32, &'a wgpu::TextureView)>) -> Self {
        self.0.extend(views.into_iter().map(|(n, v)| (n, BindingResource::TextureView(v))));
        self
    }

    pub(crate) fn sampler(mut self, number: u32, sampler: &'a wgpu::Sampler) -> Self {
        self.0.push((number, BindingResource::Sampler(sampler)));
        self
    }
}
