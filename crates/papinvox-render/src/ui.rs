//! On-screen text and panels: an immediate-mode draw list ([`Ui`]) filled by
//! the game each frame and drawn over the finished image by
//! [`crate::Renderer::draw_ui`].
//!
//! Text uses an 8 × 8 pixel font (ASCII, Latin-1 and the Turkish letters), scaled by whole pixels so
//! it stays crisp. Positions and sizes are in output pixels, the origin at the
//! top left. Colours are sRGB with straight alpha.
//!
//! ```
//! use papinvox_render::ui::Ui;
//! let mut ui = Ui::default();
//! ui.begin((1280, 720));
//! let (w, h) = ui.text_size("Paused");
//! ui.rect(10.0, 10.0, w + 8.0, h + 8.0, [0.0, 0.0, 0.0, 0.5]);
//! ui.text(14.0, 14.0, [1.0, 1.0, 1.0, 1.0], "Paused");
//! assert!(!ui.is_empty());
//! ```

use bytemuck::{Pod, Zeroable};

/// Glyph side in font pixels.
const GLYPH: u32 = 8;
/// Atlas layout: 16 glyphs per row; 128 ASCII + 96 Latin-1 glyphs, then
/// [`EXTRA`].
const ATLAS_COLS: u32 = 16;
const FACE_SIZE: u32 = 224 + EXTRA.len() as u32;
const ATLAS_GLYPHS: u32 = FACE_SIZE * 3;
mod letters;
/// Letters beyond Latin-1, drawn in the same style (rows top to bottom, bit 0
/// is the leftmost pixel): the Turkish ones, and the sign for a diameter.
const EXTRA: [(char, [u8; 8]); 7] = [
    ('ğ', [0x12, 0x0C, 0x6E, 0x33, 0x33, 0x3E, 0x30, 0x1F]),
    ('Ğ', [0x24, 0x18, 0x3C, 0x06, 0x73, 0x66, 0x7C, 0x00]),
    ('ş', [0x00, 0x00, 0x3E, 0x03, 0x1E, 0x30, 0x1F, 0x0C]),
    ('Ş', [0x1E, 0x33, 0x0E, 0x38, 0x33, 0x1E, 0x0C, 0x06]),
    ('ı', [0x00, 0x00, 0x0E, 0x0C, 0x0C, 0x0C, 0x1E, 0x00]),
    ('İ', [0x0C, 0x1E, 0x0C, 0x0C, 0x0C, 0x0C, 0x1E, 0x00]),
    ('⌀', [0x40, 0x3C, 0x76, 0x7E, 0x6E, 0x66, 0x3C, 0x02]),
];
/// Instance marker for a solid rectangle.
const SOLID: u32 = u32::MAX;

/// One rectangle: a solid fill or one glyph.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
struct Quad {
    rect: [f32; 4],
    color: [f32; 4],
    glyph: u32,
    _pad: [u32; 3],
}

/// The draw list of one frame.
#[derive(Clone, Debug)]
pub struct Ui {
    /// Output size in pixels (set by [`Ui::begin`]).
    pub size: (u32, u32),
    /// Font pixels per screen pixel for [`Ui::text`]: chosen from the output
    /// height by [`Ui::begin`] (1 up to 360 lines, 2 up to 720, ...); may be
    /// changed after it.
    pub scale: u32,
    /// Optional depth-tested building guide, drawn behind the HUD.
    pub blueprint: Option<crate::Blueprint>,
    quads: Vec<Quad>,
}

impl Default for Ui {
    fn default() -> Self {
        Self { size: (1, 1), scale: 1, blueprint: None, quads: Vec::new() }
    }
}

/// sRGB (0..1) to linear, for blending in the sRGB target.
fn linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn to_linear(c: [f32; 4]) -> [f32; 4] {
    [linear(c[0]), linear(c[1]), linear(c[2]), c[3]]
}

/// Atlas index of a character; characters without a glyph show as '?'.
fn glyph_index(c: char) -> u32 {
    match c as u32 {
        n @ 0x20..=0x7E => n,
        n @ 0xA0..=0xFF => 128 + n - 0xA0,
        _ => EXTRA.iter().position(|e| e.0 == c).map_or('?' as u32, |i| 224 + i as u32),
    }
}

impl Ui {
    /// Start a frame: clear the list and fit the text scale to `size`.
    pub fn begin(&mut self, size: (u32, u32)) {
        self.quads.clear();
        self.blueprint = None;
        self.size = (size.0.max(1), size.1.max(1));
        self.scale = self.size.1.div_ceil(360).clamp(1, 6);
    }

    /// Nothing to draw.
    pub fn is_empty(&self) -> bool {
        self.quads.is_empty() && self.blueprint.is_none()
    }

    /// A filled rectangle.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        if w > 0.0 && h > 0.0 && color[3] > 0.0 {
            self.quads.push(Quad { rect: [x, y, w, h], color: to_linear(color), glyph: SOLID, _pad: [0; 3] });
        }
    }

    /// Height of one line of text at the current scale (glyph plus spacing).
    pub fn line_height(&self) -> f32 {
        ((GLYPH + 3) * self.scale) as f32
    }

    /// Width and height of `s` at the current scale (several lines if it
    /// holds newlines).
    pub fn text_size(&self, s: &str) -> (f32, f32) {
        self.text_size_scaled(s, self.scale)
    }

    /// Width and height of `s` at `scale`.
    pub fn text_size_scaled(&self, s: &str, scale: u32) -> (f32, f32) {
        let lines = s.split('\n');
        let mut w = 0usize;
        let mut n = 0;
        for l in lines {
            w = w.max(l.chars().count());
            n += 1;
        }
        let px = (GLYPH * scale) as f32;
        (w as f32 * px, n as f32 * px + (n - 1).max(0) as f32 * (3 * scale) as f32)
    }

    /// Text at the current scale with a one-pixel shadow (readable on any
    /// background); returns its width.
    pub fn text(&mut self, x: f32, y: f32, color: [f32; 4], s: &str) -> f32 {
        self.text_scaled(x, y, self.scale, color, s)
    }

    /// Text at `scale` (font pixels per screen pixel) with a shadow.
    pub fn text_scaled(&mut self, x: f32, y: f32, scale: u32, color: [f32; 4], s: &str) -> f32 {
        let d = scale.max(1) as f32;
        self.glyphs(x + d, y + d, scale, [0.0, 0.0, 0.0, color[3] * 0.8], s);
        self.glyphs(x, y, scale, color, s)
    }

    /// Text without a shadow; returns its width.
    pub fn glyphs(&mut self, x: f32, y: f32, scale: u32, color: [f32; 4], s: &str) -> f32 {
        let scale = scale.max(1);
        let px = (GLYPH * scale) as f32;
        let lin = to_linear(color);
        let (mut cx, mut cy, mut widest) = (x, y, 0.0f32);
        for c in s.chars() {
            if c == '\n' {
                widest = widest.max(cx - x);
                cx = x;
                cy += ((GLYPH + 3) * scale) as f32;
                continue;
            }
            if c != ' ' {
                self.quads.push(Quad { rect: [cx, cy, px, px], color: lin, glyph: glyph_index(c), _pad: [0; 3] });
            }
            cx += px;
        }
        widest.max(cx - x)
    }

    /// Text centred on `cx` at the current scale; returns its width.
    pub fn text_centered(&mut self, cx: f32, y: f32, color: [f32; 4], s: &str) -> f32 {
        let (w, _) = self.text_size(s);
        self.text(cx - w * 0.5, y, color, s)
    }

    /// A panel of lines on a translucent background at (x, y); returns its
    /// size. Use a negative `x` or `y` to measure from the right or bottom
    /// edge.
    pub fn panel(&mut self, x: f32, y: f32, lines: &[String], color: [f32; 4]) -> (f32, f32) {
        let pad = (4 * self.scale) as f32;
        let lh = self.line_height();
        let w = lines.iter().map(|l| self.text_size(l).0).fold(0.0, f32::max) + 2.0 * pad;
        let h = lines.len() as f32 * lh + 2.0 * pad - (3 * self.scale) as f32;
        let x = if x < 0.0 { self.size.0 as f32 + x - w } else { x };
        let y = if y < 0.0 { self.size.1 as f32 + y - h } else { y };
        self.rect(x, y, w, h, [0.0, 0.0, 0.0, 0.55]);
        for (i, l) in lines.iter().enumerate() {
            self.text(x + pad, y + pad + i as f32 * lh, color, l);
        }
        (w, h)
    }
}

/// GPU side: the font atlas, the pipeline and a growing instance buffer.
/// The renderer has one; one of its own draws a screen before there is a
/// renderer (a loading screen while the world is made).
pub struct UiPass {
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    screen: wgpu::Buffer,
    instances: wgpu::Buffer,
    capacity: usize,
}

const UI_WGSL: &str = r#"
struct Screen { size: vec2<f32>, _pad: vec2<f32> };
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var font: texture_2d<f32>;

struct Inst {
    @location(0) rect: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) glyph: u32,
};
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) glyph: u32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, inst: Inst) -> VOut {
    var corners = array<vec2<f32>, 6>(vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0));
    let c = corners[vi];
    let p = inst.rect.xy + c * inst.rect.zw;
    var o: VOut;
    o.pos = vec4(p.x / screen.size.x * 2.0 - 1.0, 1.0 - p.y / screen.size.y * 2.0, 0.0, 1.0);
    o.uv = c;
    o.color = inst.color;
    o.glyph = inst.glyph;
    return o;
}

@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> {
    if v.glyph == 0xFFFFFFFFu {
        return v.color;
    }
    let cell = clamp(vec2<i32>(floor(v.uv * 8.0)), vec2(0), vec2(7));
    let t = vec2<i32>(i32(v.glyph % 16u) * 8, i32(v.glyph / 16u) * 8) + cell;
    if textureLoad(font, t, 0).r < 0.5 {
        discard;
    }
    return v.color;
}
"#;

impl UiPass {
    /// A pass drawing into targets of `format`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        // the atlas: one byte per pixel, glyph rows from the font tables
        let (aw, ah) = (ATLAS_COLS * GLYPH, ATLAS_GLYPHS.div_ceil(ATLAS_COLS) * GLYPH);
        let mut px = vec![0u8; (aw * ah) as usize];
        let rows = |g: u32| -> [u8; 8] {
            if g < 128 {
                font8x8::legacy::BASIC_LEGACY[g as usize]
            } else if g < 224 {
                font8x8::legacy::LATIN_LEGACY[(g - 128) as usize]
            } else if g < FACE_SIZE {
                EXTRA[(g - 224) as usize].1
            } else {
                letters::rows(g)
            }
        };
        for g in 0..ATLAS_GLYPHS {
            let (gx, gy) = ((g % ATLAS_COLS) * GLYPH, (g / ATLAS_COLS) * GLYPH);
            for (r, bits) in rows(g).iter().enumerate() {
                for b in 0..8 {
                    if bits & (1 << b) != 0 {
                        px[((gy + r as u32) * aw + gx + b) as usize] = 255;
                    }
                }
            }
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui font"),
            size: wgpu::Extent3d { width: aw, height: ah, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &px,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(aw), rows_per_image: Some(ah) },
            wgpu::Extent3d { width: aw, height: ah, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&Default::default());
        let screen = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui screen"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: screen.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ui"), source: wgpu::ShaderSource::Wgsl(UI_WGSL.into()) });
        let layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ui pl"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Quad>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Uint32],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let capacity = 1024;
        let instances = Self::instance_buffer(device, capacity);
        Self { pipeline, bg, screen, instances, capacity }
    }

    fn instance_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui quads"),
            size: (n * std::mem::size_of::<Quad>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Draw the list over `target` (its contents are kept).
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, size: (u32, u32), ui: &Ui) {
        self.draw_overlay(device, queue, target, size, ui, None);
    }

    pub(crate) fn draw_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        size: (u32, u32),
        ui: &Ui,
        guide: Option<(&mut crate::blueprint::BlueprintPass, &wgpu::BindGroup)>,
    ) {
        if ui.quads.is_empty() && (guide.is_none() || ui.blueprint.is_none()) {
            return;
        }
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui") });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.overlay_pass(device, queue, &mut rp, size, ui, guide);
        }
        queue.submit(Some(enc.finish()));
    }

    pub(crate) fn overlay_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rp: &mut wgpu::RenderPass<'_>,
        size: (u32, u32),
        ui: &Ui,
        guide: Option<(&mut crate::blueprint::BlueprintPass, &wgpu::BindGroup)>,
    ) {
        let plan = guide.zip(ui.blueprint.as_ref()).and_then(|((ghost, group), plan)| ghost.prepare(device, queue, plan).then_some((ghost, group)));
        if ui.quads.is_empty() && plan.is_none() {
            return;
        }
        if ui.quads.len() > self.capacity {
            self.capacity = ui.quads.len().next_power_of_two();
            self.instances = Self::instance_buffer(device, self.capacity);
        }
        queue.write_buffer(&self.screen, 0, bytemuck::cast_slice(&[size.0 as f32, size.1 as f32, 0.0, 0.0]));
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&ui.quads));
        if let Some((ghost, group)) = plan {
            ghost.draw(rp, group);
        }
        if !ui.quads.is_empty() {
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &self.bg, &[]);
            rp.set_vertex_buffer(0, self.instances.slice(..));
            rp.draw(0..6, 0..ui.quads.len() as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_glyphs() {
        let mut ui = Ui::default();
        ui.begin((1920, 1080));
        assert_eq!(ui.scale, 3);
        let (w, h) = ui.text_size("ab\ncde");
        assert_eq!((w, h), (3.0 * 24.0, 2.0 * 24.0 + 9.0));
        let w = ui.text(0.0, 0.0, [1.0; 4], "a b");
        assert_eq!(w, 72.0);
        // two glyphs, each with a shadow; the space draws nothing
        assert_eq!(ui.quads.len(), 4);
        assert_eq!(glyph_index('ö'), 128 + 0xF6 - 0xA0);
        assert_eq!(glyph_index('ş'), 224 + 2);
        assert_eq!(glyph_index('İ'), 224 + 5);
        assert_eq!(glyph_index('ж'), '?' as u32);
        // the font tables have the glyphs the atlas expects
        assert!(font8x8::legacy::BASIC_LEGACY['A' as usize].iter().any(|&r| r != 0));
        assert!(font8x8::legacy::LATIN_LEGACY[0xF6 - 0xA0].iter().any(|&r| r != 0));
    }

    #[test]
    fn letters_there_are() {
        let missing: String = (' '..='~').chain("çğıöşüÇĞİÖŞÜâîûÂÎÛ²³°×·⌀".chars()).filter(|&c| !Ui::draws(c)).collect();
        assert!(missing.is_empty() && !Ui::draws('ж'), "{missing}");
    }

    #[test]
    fn panel_from_the_bottom_right() {
        let mut ui = Ui::default();
        ui.begin((800, 600));
        let (w, h) = ui.panel(-10.0, -10.0, &["hello".to_string()], [1.0; 4]);
        let bg = ui.quads[0];
        assert_eq!(bg.rect, [800.0 - 10.0 - w, 600.0 - 10.0 - h, w, h]);
    }

    #[test]
    fn shader_parses() {
        naga::front::wgsl::parse_str(UI_WGSL).expect("ui.wgsl");
    }
}
