//! What is kept per pixel of the traced picture, and the pass that puts the
//! finished one on the screen.

use super::*;

/// Buffers and textures the size of the traced picture.
pub(crate) struct Screen {
    pub(crate) size: (u32, u32),
    pub(crate) hdr: wgpu::Texture,
    pub(crate) hdr_view: wgpu::TextureView,
    /// Traced distances and ground sunlight per pixel, read by the effects.
    pub(crate) depth: wgpu::TextureView,
    /// The distance alone, for the passes that read many neighbours of a
    /// pixel: a quarter of the bytes per tap.
    pub(crate) z: wgpu::TextureView,
    /// Depth buffer for the effects among themselves.
    pub(crate) zbuf: wgpu::TextureView,
    pub(crate) sky_samples: wgpu::Buffer,
    /// Per pixel, what `main_hit` found (two `vec4<u32>`, trace.wgsl `hits`),
    /// then what each tile's rays pass at once, from `main_beam`.
    pub(crate) hits: wgpu::Buffer,
    /// Per pixel, the glass on the way (trace.wgsl `panes`): room for it only
    /// from where glass was near first ([`Screen::glaze`]).
    pub(crate) panes: wgpu::Buffer,
}

/// Panes kept a pixel, two words each (trace.wgsl `PANES`).
const PANES_KEPT: usize = 4;

/// Runs a tile (trace.wgsl `BEAM_RUNS`), of 16 bytes each.
const BEAM_RUNS: u32 = 10;

/// Pixels between sky probes: from 720 lines up, the same 90 rows of
/// probes over the view whatever the display height.
pub(crate) fn sky_stride(height: u32) -> u32 {
    if height >= 720 {
        (height / 90).max(8)
    } else {
        4
    }
}

/// Pixels a side of the tiles `main_beam` traces one ray for (trace.wgsl
/// `beam_tile`): about the same angle at any trace resolution, no beams
/// below 600 lines.
fn beam_tile(height: u32) -> Option<u32> {
    match height {
        1400.. => Some(16),
        600.. => Some(8),
        _ => None,
    }
}

impl Screen {
    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        use wgpu::TextureUsages as U;
        let traced = U::STORAGE_BINDING | U::TEXTURE_BINDING;
        let make = |label, format, usage| texture(device, label, size, format, usage);
        let view = |t: wgpu::Texture| t.create_view(&Default::default());
        let hdr = make("hdr", HDR_FORMAT, traced | U::COPY_SRC | U::RENDER_ATTACHMENT);
        let count = |step: u32| size.0.div_ceil(step) as usize * size.1.div_ceil(step) as usize;
        let beams = beam_tile(size.1).map_or(0, count) * BEAM_RUNS as usize;
        Self {
            size,
            hdr_view: hdr.create_view(&Default::default()),
            hdr,
            depth: view(make("scene depth", SCENE_DEPTH_FORMAT, traced)),
            z: view(make("scene distance", SCENE_Z_FORMAT, traced)),
            zbuf: view(make("effects depth", ZBUF_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING)),
            sky_samples: storage_buffer(device, "sky visibility", count(sky_stride(size.1)) * 8),
            hits: storage_buffer(device, "camera hits", count(1) * 32 + beams * 16),
            panes: storage_buffer(device, "panes", 0),
        }
    }

    /// Make room for the glass on every pixel's way. False when there is.
    pub(crate) fn glaze(&mut self, device: &wgpu::Device) -> bool {
        let bytes = self.size.0 as usize * self.size.1 as usize * PANES_KEPT * 8;
        let small = self.panes.size() < bytes as u64;
        if small {
            self.panes = storage_buffer(device, "panes", bytes);
        }
        small
    }

    /// Groups of `side` x `side` pixels that cover the picture.
    pub(crate) fn groups(&self, side: u32) -> (u32, u32) {
        (self.size.0.div_ceil(side), self.size.1.div_ceil(side))
    }

    /// Groups of 8 x 8 beams that cover it, if it is traced with beams.
    pub(crate) fn beam_groups(&self) -> Option<(u32, u32)> {
        beam_tile(self.size.1).map(|tile| self.groups(8 * tile))
    }
}

/// The finished picture on the screen (blit.wgsl): bloom, exposure and tone
/// mapping.
pub(crate) struct Blit {
    pub(crate) pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pub(crate) sampler: wgpu::Sampler,
}

impl Blit {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat, bloom: &wgpu::BindGroupLayout, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("blit"), source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()) });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit"),
            bind_group_layouts: &[&layout, bloom],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, layout, sampler }
    }

    /// The group to show `picture` with.
    pub(crate) fn source(&self, device: &wgpu::Device, picture: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(picture) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}
