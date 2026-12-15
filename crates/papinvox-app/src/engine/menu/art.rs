//! Shared pixel illustrations, lettering and landscape layers.
use super::*;

pub(super) fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0., 1.);
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

pub(super) fn fit(s: &str, width: i32, bold: bool) -> String {
    if Ui::label_width(s, bold) <= width {
        return s.into();
    }
    let mut out = String::new();
    let mut remaining = width - Ui::label_width("...", bold);
    for ch in s.chars() {
        remaining -= Ui::label_width(&ch.to_string(), bold) + 1;
        if remaining < 0 {
            break;
        }
        out.push(ch);
    }
    out + "..."
}

fn pigment(code: u8) -> Color {
    rgb(match code {
        b'k' => 0x06181d,
        b'n' => 0x173438,
        b'i' => 0x365253,
        b's' => 0x627e81,
        b'S' => 0x95b3ac,
        b'W' => 0xfff7d8,
        b'w' => 0xd1e5df,
        b'F' => 0xffffff,
        b'u' => 0x432832,
        b'r' => 0x773a32,
        b'o' => 0xc2502e,
        b'O' => 0xff9135,
        b'y' => 0xf7be45,
        b'Y' => 0xffe590,
        b'c' => 0x9a5937,
        b'C' => 0xd8884c,
        b'T' => 0xf3b778,
        b'g' => 0x2e6c4c,
        b'G' => 0x59a755,
        b'l' => 0xa4d444,
        b'L' => 0xe0f768,
        b'b' => 0x24508b,
        b'B' => 0x4389cc,
        b'a' => 0x32bbba,
        b'A' => 0x73e6da,
        b'R' => 0xf0524a,
        b'p' => 0x9c4270,
        b'P' => 0xff81a0,
        b'v' => 0x70458d,
        b'V' => 0xc69fff,
        _ => 0xff00ff,
    })
}

impl Canvas<'_> {
    pub(super) fn fit_frame(ui: &mut Ui, lang: Language) -> Canvas<'_> {
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        let fit = (w / 572.).min(h / 326.);
        let unit = if fit >= 1. && fit.fract() < 0.4 { fit.floor() } else { fit.max(0.1) };
        Canvas { x: ((w - 544. * unit) * 0.5).round(), y: ((h - 300. * unit) * 0.5).round(), ui, unit, lang }
    }

    pub fn bold(&mut self, x: i32, y: i32, scale: u32, s: &str, color: Color) {
        let [x, y, _, _] = self.bounds([x, y, 0, 0]);
        self.ui.label(x, y, self.unit * scale as f32, color, self.lang.text(s), true);
    }

    pub fn centre(&mut self, cx: i32, y: i32, s: &str, color: Color) {
        self.text(cx - Ui::label_width(self.lang.text(s), false) / 2, y, 1, s, color);
    }

    pub fn right(&mut self, x: i32, y: i32, s: &str, color: Color) {
        self.text(x - Ui::label_width(self.lang.text(s), false), y, 1, s, color);
    }

    pub fn sprite(&mut self, x: i32, y: i32, r: i32, rows: &[&str]) {
        for (i, row) in rows.iter().enumerate() {
            let mut pixels = row.as_bytes();
            let mut dx = 0;
            while let Some(&pixel) = pixels.first() {
                let run = pixels.iter().take_while(|p| **p == pixel).count();
                if pixel != b'.' && pixel != b' ' {
                    self.rect([x + dx, y + i as i32 * r, run as i32 * r, r], pigment(pixel));
                }
                dx += run as i32 * r;
                pixels = &pixels[run..];
            }
        }
    }

    pub(super) fn glint(&mut self, x: i32, y: i32, r: i32, color: Color) {
        self.rect([x - r, y, 2 * r + 1, 1], color);
        self.rect([x, y - r, 1, 2 * r + 1], color);
        self.rect([x, y, 1, 1], LIGHT);
    }

    pub(super) fn chevron(&mut self, x: i32, y: i32, back: bool, color: Color) {
        for i in 0..4 {
            let offset = if back { 3 - i } else { i };
            self.rect([x + offset, y + i, 2, 1], color);
            self.rect([x + offset, y + 6 - i, 2, 1], color);
        }
    }

    pub(super) fn tree(&mut self, x: i32, floor: i32, height: i32, color: Color) {
        let step = (height / 16).max(1);
        self.rect([x - step / 2, floor - height, step, height], color);
        for i in 0..13 {
            let band = [1, 1, 2, 2, 3, 2, 3, 4, 2, 3, 4, 5, 3][i];
            let base = floor - height + step * (i as i32 + 2);
            self.rect([x - band * step, base, (band * 2 + 1) * step, step], color);
        }
    }

    pub(super) fn fox(&mut self, x: i32, y: i32, r: i32, phase: f32) {
        let tail = (phase * 1.6).sin() > 0.8;
        self.sprite(
            x,
            y,
            r,
            &[
                "....kk.....kk..............",
                "....kok...kok..............",
                "....kOOk.kOOk..............",
                "....kuroooouk....kkkk......",
                "...kOOOOOOOOOk.kkOOOOkk....",
                "...kOyOOOOOyOkkOOOOOOOOk...",
                "..kOOWOOOOOWOOCOOOOOOOOk...",
                "..kWOWWOOOWWOWWOOOOooOOk...",
                "...kWWWWkWWWWWoooooorrrok..",
                "....kWWkkkWWWTooorrrrrrrk..",
                "....kTWWWWWTorrrrooooorrk..",
                "....krrrooorkkOOOOOOOOook..",
                "...kWWkWWWkWWWWTTTTOoook...",
                "...kkkkkkkkkkkkkkkkkkkk....",
            ],
        );
        self.sprite(x + 4 * r, y + 7 * r, r, &["kk.....kk"]);
        self.sprite(
            x + 19 * r,
            y + if tail { r } else { 2 * r },
            r,
            &[".....kk", "....kWk", "...kWWk", "..kWWWk", "..kTOOk", ".kOOOOk", "kOOOOok", "OOOook.", "ooook..", "ookk..."],
        );
    }

    pub(super) fn brand(&mut self, x: i32, y: i32, seconds: f32, brand: Option<&str>) {
        let Some(title) = brand else { return self.wordmark(x, y, 3, seconds) };
        let title = fit(title, 190 / 3, true);
        self.bold(x + 2, y + 4, 3, &title, INK);
        self.bold(x, y, 3, &title, GOLD);
        self.rect([x, y + 31, 184, 2], MINT);
        self.glint(x + 182, y + 31, 2, LIGHT);
    }

    /// The wordmark is cut from eight different stepped blocks. Draw all
    /// outlines first so the carved faces share a single dark silhouette.
    pub(super) fn wordmark(&mut self, x: i32, y: i32, r: i32, phase: f32) {
        let p = ["#######.", "########", "##...###", "##...###", "########", "#######.", "##......", "##......", "##......", "##......"];
        let a = [".######.", "########", "##....##", "##....##", "##....##", "########", "########", "##....##", "##....##", "##....##"];
        let i = ["####", "####", ".##.", ".##.", ".##.", ".##.", ".##.", ".##.", "####", "####"];
        let n = ["##....##", "###...##", "####..##", "####..##", "##.##.##", "##.##.##", "##..####", "##..####", "##...###", "##....##"];
        let v = ["###....###", "###....###", ".##....##.", ".##....##.", ".###..###.", "..##..##..", "..######..", "..######..", "...####...", "....##...."];
        let o = [".#######.", "#########", "###...###", "##.....##", "##.....##", "##.....##", "##.....##", "###...###", "#########", ".#######."];
        let xx = ["###...###", "###...###", ".###.###.", "..#####..", "...###...", "...###...", "..#####..", ".###.###.", "###...###", "###...###"];
        for layer in 0..3 {
            let mut dx = 0;
            for (glyph, rows) in [&p, &a, &p, &i, &n, &v, &o, &xx].iter().enumerate() {
                let warm = glyph >= 5;
                for (line, row) in rows.iter().enumerate() {
                    let mut cursor = 0;
                    for run in row.split('.') {
                        let width = run.len() as i32;
                        if width > 0 {
                            let px = x + (dx + cursor) * r;
                            let py = y + line as i32 * r;
                            match layer {
                                0 => self.rect([px - r, py - r, (width + 2) * r, r * 5], rgb(0x071419)),
                                1 => self.rect([px, py + 2 * r, width * r, r], if warm { rgb(0x983e29) } else { rgb(0x41605d) }),
                                _ => {
                                    let (top, base, bottom) =
                                        if warm { (rgb(0xffe68b), rgb(0xffaf3e), rgb(0xe46a2b)) } else { (rgb(0xfffee8), rgb(0xffefbe), rgb(0xbdb98f)) };
                                    let c = match line {
                                        0 => top,
                                        9 => bottom,
                                        _ => mix(base, bottom, line as f32 * 0.03),
                                    };
                                    self.rect([px, py, width * r, r], c);
                                }
                            }
                        }
                        cursor += width + 1;
                    }
                }
                dx += rows[0].len() as i32 + 1;
            }
        }
        self.fox(x + 47 * r, y - 14 * (r - 1) - r, r - 1, phase);
        self.sprite(x + 3 * r, y - r * 6, r, &["......ggg", "gggg.glLG", "gLlGgGGg.", ".gGGg....", "...gg...."]);
        self.glint(x + 39 * r, y - 5 * r, 2, GOLD);
        self.glint(x + 68 * r, y + 9 * r, 2, rgb(0xffea95));
    }
}

pub(super) fn loading(ui: &mut Ui, steps: &[(&str, LoadStep)], seconds: f32, lang: Language, brand: Option<&str>) {
    let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
    let unit = (w / 400.).min(h / 310.).max(0.1);
    let mut c = Canvas { x: (w * 0.5).floor(), y: (h * 0.5).floor(), ui, unit, lang };
    let half = (w * 0.5 / unit).ceil() as i32 + 2;
    let tall = (h * 0.5 / unit).ceil() as i32 + 2;
    let lake = 36;
    for i in -tall..lake {
        let t = (i + 150) as f32 / 184.;
        let sky = if t < 0.5 { mix(rgb(0x1d3c59), rgb(0xce8382), t * 2.) } else { mix(rgb(0xce8382), rgb(0xffd38c), (t - 0.5) * 2.) };
        c.rect([-half, i, 2 * half, 1], sky);
    }
    let sun = half * 43 / 100;
    for y in -26..=26 {
        let radius = ((26 * 26 - y * y) as f32).sqrt().round() as i32;
        if y < 9 || y % 5 != 1 {
            c.rect([sun - radius, y - 9, radius * 2 + 1, 1], rgb(0xffedaf));
        }
    }
    for j in 0..65 {
        let x = (j * 401 + 17) % (2 * half) - half;
        let y = -tall + (j * 67 + 9) % 88;
        if j % 13 == 0 {
            c.glint(x, y, 1, GOLD);
        } else {
            c.rect([x, y, 1, 1], fade(PAPER, 0.53 + 0.33 * (j as f32 + seconds * 1.4).sin()));
        }
    }
    for i in 0..15 {
        let x = (i * 79 + (seconds * (1. + (i % 3) as f32 * 0.4)) as i32) % (2 * half + 100) - half - 70;
        let y = (i * 71) % 110 - 124;
        let col = fade(rgb(0xffce99), 0.21);
        c.rect([x, y, 12 + i * 2, 2], col);
        c.rect([x + 6, y - 2, 7 + i * 2, 2], col);
        c.rect([x + 16, y + 2, 21, 1], col);
    }
    for (layer, col) in [rgb(0x985875), rgb(0x584360), rgb(0x2b4051), rgb(0x183742)].into_iter().enumerate() {
        for x in (-half..half).step_by(2) {
            let f = x as f32 + layer as f32 * 43.;
            let k = (f * 0.034).sin() * 0.26 + (f * 0.065).sin() * 0.17 + (f * 0.19).sin() * 0.05;
            let horizon = (0.66 + k) * ((x - sun).abs() as f32 / 170.).min(1.2);
            let depth = 5 + (horizon * (97. - layer as f32 * 23.)) as i32;
            c.rect([x, lake - depth, 2, depth], col);
            if layer >= 2 && (x + half) % 6 == 0 {
                let size = 5 + ((x + half) * 5723 % 19 + depth) / 2;
                c.tree(x, lake - depth + 5, size, col);
            }
        }
    }
    for i in lake..=tall {
        let t = (i - lake) as f32 / 86.;
        c.rect([-half, i, 2 * half, 1], mix(rgb(0x9f7371), rgb(0x09222c), t.sqrt()));
        if i % 3 == 0 {
            let dx = (seconds * 2. + i as f32 * 1.6).sin() * 13.;
            c.rect([sun - 12 + dx as i32, i, 16 + (i * 17) % 25, 1], fade(GOLD, 0.5 - t * 0.8));
        }
    }
    for i in 0..130 {
        let x = (i * 503 + 17) % (2 * half) - half;
        let y = lake + 1 + (i * 41) % 86;
        let dx = (2.6 * (seconds * 1.3 + i as f32 * 0.32).sin()) as i32;
        c.rect([x + dx, y, i % 19 + 4, 1], fade(rgb(0xffdda1), 0.13));
    }
    for side in [-1, 1] {
        for j in (0..half / 2).step_by(3) {
            let height = (half / 2 - j) * 2 / 3 + (j * 117 % 45);
            let x = side * (half - j);
            let floor = lake + height / 4;
            c.rect([x - 2, lake, 5, floor - lake], NIGHT);
            if j % 9 == 0 {
                c.tree(x, floor, height.max(12), NIGHT);
            }
        }
    }
    for j in 0..5 {
        let x = (seconds * 6.) as i32 % (2 * half) - half / 2 + j * 11;
        let y = -4 - (j * 9 % 21);
        let flap = ((seconds * 6.0) as i32 + j) % 3;
        c.rect([x - 1, y, 3, 1], INK);
        for side in [-1, 1] {
            c.rect([x + side * 2, y - 1 + flap, 2, 1], INK);
        }
    }
    c.brand(-106, -74, seconds, brand);
    let current = steps.iter().find(|s| s.1 == LoadStep::Now).map_or("Entering the world", |s| s.0);
    let done = steps.iter().filter(|s| s.1 == LoadStep::Done).count() as f32;
    let progress = ((done + 0.35) / steps.len().max(1) as f32).min(1.);
    c.rect([-96, 102, 192, 3], LINE);
    c.rect([-96, 102, (192. * progress).ceil() as i32, 3], GOLD);
    c.glint(-96 + (192. * progress).ceil() as i32, 103, 3, GOLD);
    c.centre(0, 115, &fit(current, 250, false), PAPER);
}
