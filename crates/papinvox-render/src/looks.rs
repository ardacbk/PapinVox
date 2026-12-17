//! Appearance recipes ("looks"): how a material is coloured, apart from what
//! it is. A recipe is a small typed expression per material, evaluated in
//! the trace shader at the centre of the hit cell, so every cell keeps one
//! colour while patterns run continuously across cells, bricks and chunks.
//! The recipes are compiled to a WGSL function (`look_eval`) that is added to
//! the trace shader; editing the file rebuilds the pipeline while the program
//! runs, and an error keeps the last working one.
//!
//! ```text
//! # gradients: stops of position and sRGB colour, kept in a lookup texture
//! gradient moss = 0 #2b5a2e, 0.6 #3f8a45, 1 #79b95a
//!
//! look leaves_pink, leaves_copper {        # material keys (catalog)
//!     let n = noise(cell, 10cm)            # 0..1, 3D noise, blobs ~10 cm
//!     albedo = base * (0.8 + 0.4 * n)      # base = the catalog colour
//! }
//! look flower_cyan {
//!     albedo = hsv(fract(cell.x / 16 + time * 0.2), 0.6, 0.9)
//!     emission = albedo * (0.3 + 0.3 * sin(time * 3))
//! }
//! ```
//!
//! `relief = depth` sinks the surface cell by that depth (up to 4 cells): the
//! renderer then shows whole cells standing out of the face, with their sides,
//! shade and shadows. Only the picture changes, not the world. It may use the
//! lines above it.
//!
//! Values are `f32` or `vec3`; a number may carry a unit (`m`, `cm`, `mm`
//! become cells at the current voxel size). Inputs: `cell` (cell centre,
//! world cells, fixed to the material when a part breaks off), `normal`,
//! `surface` (hit point in the material frame), `face` (local face normal),
//! `base`, `time` (s), `res` (cells per 10 cm). Functions: `noise(p, size)` (blobs about
//! `size` across, with finer detail; the volume repeats every 4 × size, at
//! an angle to the grid so the repeat does not line up with it),
//! `chips(p, size)` (a random value per angular fragment, never repeating),
//! `seams(p, size)` (0 on the border between fragments, rising inwards),
//! `checker(p, size)`, `flecks(p, size)` (filtered grains), `hash(p)`, `gradient(name, s)`, `hsv(h, s, v)`,
//! `vec3(…)`/`rgb(…)`, `mix`, `clamp`, `smoothstep`, `step`, `min`, `max`,
//! `pow`, `dot`, `length`, `sin`, `cos`, `abs`, `fract`, `floor`, `sqrt`,
//! `exp`, and `.x .y .z`.

use std::collections::HashMap;
use std::fmt;

/// The recipes shipped with the engine (also the file the demo watches).
pub const DEFAULT_LOOKS: &str = include_str!("../assets/looks.txt");
/// Rows of the gradient lookup texture (one per gradient).
pub const LUT_ROWS: usize = 64;
/// Texels per gradient row.
pub const LUT_WIDTH: usize = 256;
/// Edge of the periodic noise volume (texels).
pub const NOISE_SIZE: usize = 64;

/// A compiled recipe file.
#[derive(Clone, Debug)]
pub struct Looks {
    /// `look_eval` and its helpers' constants, appended to the trace shader.
    pub wgsl: String,
    /// sRGB-encoded RGBA8 rows of the lookup texture, `LUT_ROWS × LUT_WIDTH`.
    pub lut: Vec<[u8; 4]>,
    /// Material ids that have a recipe.
    pub has_look: Vec<bool>,
    /// Some recipe reads `time` (the image changes while nothing moves).
    pub animated: bool,
    /// Recipes and gradients, for messages.
    pub count: (usize, usize),
}

/// A recipe error with its place in the file (1-based).
#[derive(Clone, Debug, PartialEq)]
pub struct LookError {
    pub line: usize,
    pub col: usize,
    pub msg: String,
}

impl fmt::Display for LookError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.msg)
    }
}

type R<T> = Result<T, LookError>;

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    /// value already in cells when it had a length unit
    Num(f64),
    Color([f32; 3]),
    Sym(char),
    Newline,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    tok: Tok,
    line: usize,
    col: usize,
}

fn srgb_to_linear(c: u8) -> f32 {
    (c as f32 / 255.0).powf(2.2)
}

fn lex(src: &str, res: i32) -> R<Vec<Token>> {
    let mut out = vec![];
    for (li, line) in src.lines().enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        let err = |col: usize, msg: String| LookError { line: li + 1, col: col + 1, msg };
        while i < chars.len() {
            let c = chars[i];
            let col = i;
            let push = |out: &mut Vec<Token>, tok| out.push(Token { tok, line: li + 1, col: col + 1 });
            if c == '#' && chars.get(i + 1).is_some_and(|h| h.is_ascii_hexdigit()) && chars[i + 1..].iter().take_while(|h| h.is_ascii_hexdigit()).count() == 6 {
                let hex: String = chars[i + 1..i + 7].iter().collect();
                let v = u32::from_str_radix(&hex, 16).unwrap();
                push(&mut out, Tok::Color([srgb_to_linear((v >> 16) as u8), srgb_to_linear((v >> 8) as u8), srgb_to_linear(v as u8)]));
                i += 7;
            } else if c == '#' || (c == '/' && chars.get(i + 1) == Some(&'/')) {
                break;
            } else if c.is_whitespace() {
                i += 1;
            } else if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let mut v: f64 = text.parse().map_err(|_| err(start, format!("bad number '{text}'")))?;
                let ustart = i;
                while i < chars.len() && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let unit: String = chars[ustart..i].iter().collect();
                let cells_per_m = 10.0 * res as f64;
                v *= match unit.as_str() {
                    "" => 1.0,
                    "m" => cells_per_m,
                    "cm" => cells_per_m / 100.0,
                    "mm" => cells_per_m / 1000.0,
                    _ => return Err(err(ustart, format!("unknown unit '{unit}' (m, cm or mm)"))),
                };
                push(&mut out, Tok::Num(v));
            } else if c.is_ascii_alphabetic() || c == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                push(&mut out, Tok::Ident(chars[start..i].iter().collect()));
            } else if "+-*/(),=.{};".contains(c) {
                push(&mut out, Tok::Sym(c));
                i += 1;
            } else {
                return Err(err(i, format!("unexpected character '{c}'")));
            }
        }
        out.push(Token { tok: Tok::Newline, line: li + 1, col: chars.len() + 1 });
    }
    let line = src.lines().count().max(1);
    out.push(Token { tok: Tok::Eof, line, col: 1 });
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ty {
    F,
    V,
}

impl Ty {
    fn name(self) -> &'static str {
        match self {
            Ty::F => "a number",
            Ty::V => "a vec3",
        }
    }
}

/// A typed WGSL expression.
#[derive(Clone, Debug)]
struct Val {
    code: String,
    ty: Ty,
}

fn splat(v: &Val) -> String {
    match v.ty {
        Ty::F => format!("vec3<f32>({})", v.code),
        Ty::V => v.code.clone(),
    }
}

/// Bring two values to one type (a number spreads over a vec3).
fn unify(a: &Val, b: &Val) -> (String, String, Ty) {
    if a.ty == b.ty {
        (a.code.clone(), b.code.clone(), a.ty)
    } else {
        (splat(a), splat(b), Ty::V)
    }
}

fn num(v: f64) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') {
        s
    } else {
        format!("{s}.0")
    }
}

struct Parser {
    toks: Vec<Token>,
    at: usize,
    gradients: HashMap<String, usize>,
    /// names readable in the current look: type and WGSL code
    locals: HashMap<String, (Ty, String)>,
    uses_time: bool,
    /// Arguments of the `look_shard` calls that still hold in the current
    /// look: `chips` and `seams` of one pattern share its costly search.
    shards: Vec<(String, usize)>,
    shard_count: usize,
    /// statements the expression being read needs before it
    before: String,
}

impl Parser {
    /// A variable of the current look takes a new value: shards worked out
    /// from the old one no longer hold.
    fn reassigned(&mut self, code: &str) {
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        self.shards.retain(|(args, _)| !args.match_indices(code).any(|(i, _)| !args[..i].ends_with(word) && !args[i + code.len()..].starts_with(word)));
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.at].tok
    }
    fn here(&self) -> (usize, usize) {
        (self.toks[self.at].line, self.toks[self.at].col)
    }
    fn err<T>(&self, msg: impl Into<String>) -> R<T> {
        let (line, col) = self.here();
        Err(LookError { line, col, msg: msg.into() })
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.at].tok.clone();
        if t != Tok::Eof {
            self.at += 1;
        }
        t
    }
    fn eat(&mut self, c: char) -> bool {
        if *self.peek() == Tok::Sym(c) {
            self.at += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> R<()> {
        if self.eat(c) {
            Ok(())
        } else {
            self.err(format!("expected '{c}'"))
        }
    }
    fn skip_lines(&mut self) {
        while *self.peek() == Tok::Newline || *self.peek() == Tok::Sym(';') {
            self.at += 1;
        }
    }
    fn ident(&mut self) -> R<String> {
        match self.next() {
            Tok::Ident(s) => Ok(s),
            _ => {
                self.at -= 1;
                self.err("expected a name")
            }
        }
    }

    fn expr(&mut self) -> R<Val> {
        let mut a = self.term()?;
        loop {
            let op = match self.peek() {
                Tok::Sym(c @ ('+' | '-')) => *c,
                _ => return Ok(a),
            };
            self.at += 1;
            let b = self.term()?;
            let ty = if a.ty == Ty::V || b.ty == Ty::V { Ty::V } else { Ty::F };
            a = Val { code: format!("({} {op} {})", a.code, b.code), ty };
        }
    }

    fn term(&mut self) -> R<Val> {
        let mut a = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Sym(c @ ('*' | '/')) => *c,
                _ => return Ok(a),
            };
            self.at += 1;
            let b = self.unary()?;
            let ty = if a.ty == Ty::V || b.ty == Ty::V { Ty::V } else { Ty::F };
            a = Val { code: format!("({} {op} {})", a.code, b.code), ty };
        }
    }

    fn unary(&mut self) -> R<Val> {
        if self.eat('-') {
            let v = self.unary()?;
            return Ok(Val { code: format!("(-{})", v.code), ty: v.ty });
        }
        let mut v = self.primary()?;
        while self.eat('.') {
            let (line, col) = self.here();
            let f = self.ident()?;
            if v.ty != Ty::V || !matches!(f.as_str(), "x" | "y" | "z" | "r" | "g" | "b") {
                return Err(LookError { line, col, msg: format!("'.{f}' needs a vec3 and one of x, y, z") });
            }
            let f = match f.as_str() {
                "r" => "x",
                "g" => "y",
                "b" => "z",
                o => o,
            };
            v = Val { code: format!("{}.{f}", v.code), ty: Ty::F };
        }
        Ok(v)
    }

    fn primary(&mut self) -> R<Val> {
        let (line, col) = self.here();
        match self.next() {
            Tok::Num(v) => Ok(Val { code: num(v), ty: Ty::F }),
            Tok::Color(c) => Ok(Val { code: format!("vec3<f32>({}, {}, {})", num(c[0] as f64), num(c[1] as f64), num(c[2] as f64)), ty: Ty::V }),
            Tok::Sym('(') => {
                let v = self.expr()?;
                self.expect(')')?;
                Ok(Val { code: format!("({})", v.code), ty: v.ty })
            }
            Tok::Ident(name) => {
                if self.eat('(') {
                    return self.call(&name, line, col);
                }
                if let Some((ty, code)) = self.locals.get(&name) {
                    return Ok(Val { code: code.clone(), ty: *ty });
                }
                let v = match name.as_str() {
                    "cell" => Val { code: "cell".into(), ty: Ty::V },
                    "surface" => Val { code: "surface".into(), ty: Ty::V },
                    "face" => Val { code: "face".into(), ty: Ty::V },
                    "normal" => Val { code: "normal".into(), ty: Ty::V },
                    "base" => Val { code: "base".into(), ty: Ty::V },
                    "time" => {
                        self.uses_time = true;
                        Val { code: "P.sun_dir.w".into(), ty: Ty::F }
                    }
                    "res" => Val { code: "f32(P.resolution.w)".into(), ty: Ty::F },
                    "pi" => Val { code: "3.14159265".into(), ty: Ty::F },
                    _ => return Err(LookError { line, col, msg: format!("unknown name '{name}'") }),
                };
                Ok(v)
            }
            _ => Err(LookError { line, col, msg: "expected a value".into() }),
        }
    }

    fn call(&mut self, name: &str, line: usize, col: usize) -> R<Val> {
        let bad = |msg: String| LookError { line, col, msg };
        // gradient's first argument is a gradient name, not a value
        if name == "gradient" {
            let (gl, gc) = self.here();
            let g = self.ident()?;
            let row = *self.gradients.get(&g).ok_or(LookError { line: gl, col: gc, msg: format!("no gradient '{g}' above this line") })?;
            self.expect(',')?;
            let s = self.expr()?;
            self.expect(')')?;
            if s.ty != Ty::F {
                return Err(bad("gradient(name, s): s must be a number".into()));
            }
            return Ok(Val { code: format!("look_gradient({row}u, {})", s.code), ty: Ty::V });
        }
        let mut args = vec![];
        if !self.eat(')') {
            loop {
                args.push(self.expr()?);
                if self.eat(')') {
                    break;
                }
                self.expect(',')?;
            }
        }
        let n = args.len();
        let want = |k: usize| -> R<()> {
            if n == k {
                Ok(())
            } else {
                Err(bad(format!("{name}() takes {k} argument{}, got {n}", if k == 1 { "" } else { "s" })))
            }
        };
        let is = |i: usize, ty: Ty, what: &str| -> R<()> {
            if args[i].ty == ty {
                Ok(())
            } else {
                Err(bad(format!("{name}(): {what} must be {}, got {}", ty.name(), args[i].ty.name())))
            }
        };
        let c = |i: usize| args[i].code.clone();
        Ok(match name {
            "noise" | "checker" | "flecks" => {
                want(2)?;
                is(0, Ty::V, "the position")?;
                is(1, Ty::F, "the size")?;
                Val { code: format!("look_{name}({}, {}, fp)", c(0), c(1)), ty: Ty::F }
            }
            "chips" | "seams" => {
                want(2)?;
                is(0, Ty::V, "the position")?;
                is(1, Ty::F, "the size")?;
                let args = format!("{}, {}", c(0), c(1));
                let k = match self.shards.iter().find(|s| s.0 == args) {
                    Some(s) => s.1,
                    None => {
                        let k = self.shard_count;
                        self.shard_count += 1;
                        self.before += &format!("            let shard_{k} = look_shard({args}, fp);\n");
                        self.shards.push((args, k));
                        k
                    }
                };
                Val { code: format!("shard_{k}.{}", if name == "chips" { "x" } else { "y" }), ty: Ty::F }
            }
            "hash" => {
                want(1)?;
                is(0, Ty::V, "the position")?;
                Val { code: format!("look_hash({})", c(0)), ty: Ty::F }
            }
            "hsv" => {
                want(3)?;
                for i in 0..3 {
                    is(i, Ty::F, "each part")?;
                }
                Val { code: format!("look_hsv({}, {}, {})", c(0), c(1), c(2)), ty: Ty::V }
            }
            "vec3" | "rgb" => match n {
                1 => Val { code: splat(&args[0]), ty: Ty::V },
                3 => {
                    for i in 0..3 {
                        is(i, Ty::F, "each part")?;
                    }
                    Val { code: format!("vec3<f32>({}, {}, {})", c(0), c(1), c(2)), ty: Ty::V }
                }
                _ => return Err(bad(format!("{name}() takes 1 or 3 numbers, got {n}"))),
            },
            "sin" | "cos" | "abs" | "fract" | "floor" | "sqrt" | "exp" => {
                want(1)?;
                Val { code: format!("{name}({})", c(0)), ty: args[0].ty }
            }
            "min" | "max" | "pow" | "step" => {
                want(2)?;
                let (a, b, ty) = unify(&args[0], &args[1]);
                Val { code: format!("{name}({a}, {b})"), ty }
            }
            "dot" => {
                want(2)?;
                is(0, Ty::V, "a")?;
                is(1, Ty::V, "b")?;
                Val { code: format!("dot({}, {})", c(0), c(1)), ty: Ty::F }
            }
            "length" => {
                want(1)?;
                is(0, Ty::V, "the argument")?;
                Val { code: format!("length({})", c(0)), ty: Ty::F }
            }
            "mix" => {
                want(3)?;
                let (a, b, ty) = unify(&args[0], &args[1]);
                let t = if args[2].ty == Ty::F || ty == Ty::V {
                    c(2)
                } else {
                    return Err(bad("mix(a, b, t): t cannot be a vec3 when a and b are numbers".into()));
                };
                Val { code: format!("mix({a}, {b}, {t})"), ty }
            }
            "clamp" | "smoothstep" => {
                want(3)?;
                let ty = if args.iter().any(|a| a.ty == Ty::V) { Ty::V } else { Ty::F };
                let s = |v: &Val| if ty == Ty::V { splat(v) } else { v.code.clone() };
                Val { code: format!("{name}({}, {}, {})", s(&args[0]), s(&args[1]), s(&args[2])), ty }
            }
            _ => return Err(bad(format!("unknown function '{name}'"))),
        })
    }
}

fn hex_srgb(c: [f32; 3]) -> [u8; 4] {
    // lookup texels are stored sRGB-encoded (decoded to linear on sampling)
    let enc = |l: f32| {
        let l = l.clamp(0.0, 1.0);
        let s = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    [enc(c[0]), enc(c[1]), enc(c[2]), 255]
}

/// Compile a recipe file. `keys` maps material keys to ids; `res` turns
/// length units into cells.
pub fn compile(src: &str, keys: &[(&str, u16)], res: i32) -> R<Looks> {
    let toks = lex(src, res)?;
    let key_id: HashMap<&str, u16> = keys.iter().copied().collect();
    let max_id = keys.iter().map(|k| k.1 as usize).max().unwrap_or(0);
    let mut lut = vec![[0u8, 0, 0, 255]; LUT_ROWS * LUT_WIDTH];
    let mut has_look = vec![false; max_id + 1];
    let mut cases = String::new();
    let mut reliefs = String::new();
    let mut raised: Vec<String> = vec![];
    let mut uses_time = false;
    let mut relief_live = false;
    let mut looks = 0;
    let mut p =
        Parser { toks, at: 0, gradients: HashMap::new(), locals: HashMap::new(), uses_time: false, shards: vec![], shard_count: 0, before: String::new() };
    loop {
        p.skip_lines();
        let (line, col) = p.here();
        let word = match p.next() {
            Tok::Eof => break,
            Tok::Ident(w) => w,
            _ => return Err(LookError { line, col, msg: "expected 'gradient' or 'look'".into() }),
        };
        match word.as_str() {
            "gradient" => {
                let name = p.ident()?;
                if p.gradients.contains_key(&name) {
                    return Err(LookError { line, col, msg: format!("gradient '{name}' defined twice") });
                }
                if p.gradients.len() == LUT_ROWS {
                    return Err(LookError { line, col, msg: format!("at most {LUT_ROWS} gradients") });
                }
                p.expect('=')?;
                let mut stops: Vec<(f32, [f32; 3])> = vec![];
                loop {
                    while *p.peek() == Tok::Newline {
                        p.at += 1;
                    }
                    let at = match p.next() {
                        Tok::Num(v) => v as f32,
                        _ => {
                            p.at -= 1;
                            return p.err("expected a stop position (0..1)");
                        }
                    };
                    let c = match p.next() {
                        Tok::Color(c) => c,
                        _ => {
                            p.at -= 1;
                            return p.err("expected a colour like #a0c060");
                        }
                    };
                    if stops.last().is_some_and(|s| s.0 > at) || !(0.0..=1.0).contains(&at) {
                        p.at -= 1;
                        return p.err("stop positions must rise from 0 to 1");
                    }
                    stops.push((at, c));
                    if !p.eat(',') {
                        break;
                    }
                }
                let row = p.gradients.len();
                for x in 0..LUT_WIDTH {
                    let s = x as f32 / (LUT_WIDTH - 1) as f32;
                    let k = stops.iter().position(|st| st.0 >= s).unwrap_or(stops.len());
                    let c = if k == 0 {
                        stops[0].1
                    } else if k == stops.len() {
                        stops[k - 1].1
                    } else {
                        let (a, b) = (stops[k - 1], stops[k]);
                        let t = if b.0 > a.0 { (s - a.0) / (b.0 - a.0) } else { 1.0 };
                        [0, 1, 2].map(|i| a.1[i] + (b.1[i] - a.1[i]) * t)
                    };
                    lut[row * LUT_WIDTH + x] = hex_srgb(c);
                }
                p.gradients.insert(name, row);
            }
            "look" => {
                let mut ids = vec![];
                loop {
                    let (kl, kc) = p.here();
                    let key = p.ident()?;
                    let id = *key_id.get(key.as_str()).ok_or(LookError { line: kl, col: kc, msg: format!("no material '{key}'") })?;
                    if has_look[id as usize] || ids.contains(&id) {
                        return Err(LookError { line: kl, col: kc, msg: format!("material '{key}' has a look already") });
                    }
                    ids.push(id);
                    if !p.eat(',') {
                        break;
                    }
                }
                while *p.peek() == Tok::Newline {
                    p.at += 1;
                }
                p.expect('{')?;
                p.locals.clear();
                p.uses_time = false;
                p.shards.clear();
                let mut body = String::new();
                let mut relief = None;
                loop {
                    p.skip_lines();
                    if p.eat('}') {
                        break;
                    }
                    let (sl, sc) = p.here();
                    let w = p.ident()?;
                    let (target, local) = if w == "let" { (p.ident()?, true) } else { (w, false) };
                    p.expect('=')?;
                    let v = p.expr()?;
                    body += &std::mem::take(&mut p.before);
                    if !matches!(p.peek(), Tok::Newline | Tok::Sym(';') | Tok::Sym('}')) {
                        return p.err("expected the end of the line");
                    }
                    let at = |msg: String| LookError { line: sl, col: sc, msg };
                    if local {
                        if matches!(
                            target.as_str(),
                            "cell" | "surface" | "face" | "normal" | "base" | "time" | "res" | "pi" | "albedo" | "emission" | "gloss" | "relief"
                        ) {
                            return Err(at(format!("'{target}' is taken")));
                        }
                        let ty_name = if v.ty == Ty::F { "f32" } else { "vec3<f32>" };
                        match p.locals.get(&target) {
                            None => {
                                body += &format!(
                                    "            var l_{target}: {ty_name} = {};
",
                                    v.code
                                );
                                p.locals.insert(target.clone(), (v.ty, format!("l_{target}")));
                            }
                            Some((ty, _)) if *ty == v.ty => {
                                body += &format!(
                                    "            l_{target} = {};
",
                                    v.code
                                );
                                p.reassigned(&format!("l_{target}"));
                            }
                            Some(_) => return Err(at(format!("'{target}' changes type"))),
                        }
                    } else if let Some((ty, code)) = p.locals.get(&target).filter(|_| target != "albedo" && target != "emission").cloned() {
                        // a name from an earlier `let` takes a new value
                        if ty != v.ty {
                            return Err(at(format!("'{target}' changes type")));
                        }
                        body += &format!(
                            "            {code} = {};
",
                            v.code
                        );
                        p.reassigned(&code);
                    } else if target == "albedo" || target == "emission" {
                        body += &format!(
                            "            o.{target} = {};
",
                            splat(&v)
                        );
                        p.reassigned(&format!("o.{target}"));
                        // later lines may read what was set
                        p.locals.insert(target.clone(), (Ty::V, format!("o.{target}")));
                    } else if target == "gloss" {
                        if v.ty != Ty::F {
                            return Err(at("gloss must be a number (0 dull .. 1 polished)".into()));
                        }
                        body += &format!("            o.gloss = {};\n", v.code);
                        p.reassigned("o.gloss");
                    } else if target == "relief" {
                        if v.ty != Ty::F {
                            return Err(at("relief must be a number (a depth)".into()));
                        }
                        if relief.is_some() {
                            return Err(at("relief is set already".into()));
                        }
                        // the marching needs the depth alone: only the lines
                        // above go into its function
                        relief_live |= p.uses_time;
                        relief = Some(format!("{body}            return {};\n", v.code));
                    } else {
                        return Err(at(format!("only 'albedo', 'emission', 'gloss', 'relief' or 'let name' can be set, not '{target}'")));
                    }
                }
                uses_time |= p.uses_time;
                for &id in &ids {
                    has_look[id as usize] = true;
                }
                let labels: Vec<String> = ids.iter().map(|i| format!("{i}u")).collect();
                cases += &format!("        case {}: {{\n{body}        }}\n", labels.join(", "));
                if let Some(code) = relief {
                    reliefs += &format!("        case {}: {{\n{code}        }}\n", labels.join(", "));
                    raised.extend(labels);
                }
                looks += 1;
            }
            _ => return Err(LookError { line, col, msg: format!("expected 'gradient' or 'look', got '{word}'") }),
        }
    }
    let wgsl = format!(
        "// generated from the appearance recipes (papinvox_render::looks)\n\
         fn look_eval(id: u32, cell: vec3<f32>, surface: vec3<f32>, face: vec3<f32>, normal: vec3<f32>, base: vec3<f32>, fp: f32) -> LookOut {{\n\
         \x20   var o: LookOut;\n\
         \x20   o.albedo = base;\n\
         \x20   o.emission = vec3<f32>(0.0);\n\
         \x20   o.gloss = 1.0;\n\
         \x20   switch id {{\n{cases}        default: {{}}\n    }}\n\
         \x20   return o;\n}}\n\
         // some depth changes with time\n\
         const LOOK_RELIEF_LIVE: bool = {relief_live};\n\
         // depth of the recess at a surface cell, in cells\n\
         fn look_relief(id: u32, cell: vec3<f32>, face: vec3<f32>, fp: f32) -> f32 {{\n\
         \x20   let surface = cell;\n\
         \x20   let normal = face;\n\
         \x20   let base = vec3<f32>(0.5);\n\
         \x20   var o: LookOut;\n\
         \x20   switch id {{\n{reliefs}        default: {{}}\n    }}\n\
         \x20   return 0.0;\n}}\n\
         fn look_raised(id: u32) -> bool {{\n    return {};\n}}\n",
        if raised.is_empty() { "false".into() } else { raised.iter().map(|i| format!("id == {i}")).collect::<Vec<_>>().join(" || ") }
    );
    Ok(Looks { wgsl, lut, has_look, animated: uses_time, count: (looks, p.gradients.len()) })
}

/// The periodic noise volume: `NOISE_SIZE³` bytes, smooth value noise of
/// three octaves that wraps on every axis, stretched to the full 0..1 range,
/// and its mip levels (box filtered), largest first.
pub fn noise_volume() -> Vec<Vec<u8>> {
    let n = NOISE_SIZE;
    let lattice = |period: usize, seed: u32| -> Vec<f32> {
        (0..period * period * period).map(|i| papinvox_core::rng::hash2(seed, i as i32, period as i32) as f32 / u32::MAX as f32).collect()
    };
    let mut acc = vec![0f32; n * n * n];
    for (oct, (period, amp)) in [(4usize, 0.55f32), (8, 0.3), (16, 0.15)].into_iter().enumerate() {
        let lat = lattice(period, 0x10_0C + oct as u32);
        let cell = n / period;
        let at = |x: usize, y: usize, z: usize| lat[(x % period) + (y % period) * period + (z % period) * period * period];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let f = |v: usize| {
                        let t = (v % cell) as f32 / cell as f32;
                        t * t * (3.0 - 2.0 * t)
                    };
                    let (x0, y0, z0) = (x / cell, y / cell, z / cell);
                    let (fx, fy, fz) = (f(x), f(y), f(z));
                    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
                    let c00 = lerp(at(x0, y0, z0), at(x0 + 1, y0, z0), fx);
                    let c10 = lerp(at(x0, y0 + 1, z0), at(x0 + 1, y0 + 1, z0), fx);
                    let c01 = lerp(at(x0, y0, z0 + 1), at(x0 + 1, y0, z0 + 1), fx);
                    let c11 = lerp(at(x0, y0 + 1, z0 + 1), at(x0 + 1, y0 + 1, z0 + 1), fx);
                    acc[x + y * n + z * n * n] += amp * lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz);
                }
            }
        }
    }
    let (lo, hi) = acc.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let mut level: Vec<f32> = acc.iter().map(|v| (v - lo) / (hi - lo).max(1e-6)).collect();
    let mut levels = vec![];
    let mut size = n;
    loop {
        levels.push(level.iter().map(|v| (v * 255.0 + 0.5) as u8).collect());
        if size == 1 {
            break;
        }
        let h = size / 2;
        let mut next = vec![0f32; h * h * h];
        for z in 0..h {
            for y in 0..h {
                for x in 0..h {
                    let mut s = 0.0;
                    for k in 0..8 {
                        let (a, b, c) = (2 * x + (k & 1), 2 * y + ((k >> 1) & 1), 2 * z + (k >> 2));
                        s += level[a + b * size + c * size * size];
                    }
                    next[x + y * h + z * h * h] = s / 8.0;
                }
            }
        }
        level = next;
        size = h;
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys() -> Vec<(&'static str, u16)> {
        papinvox_core::material::catalog().iter().map(|m| (m.key, m.id)).collect()
    }

    fn validate(extra: &str) {
        let src = format!("{}\n{}\n{extra}", crate::TRACE_WGSL, crate::palette::finish_source(&papinvox_core::material::catalog()));
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }

    /// The shipped recipes compile, the shader built from them validates,
    /// and units turn into cells.
    #[test]
    fn default_looks_compile_and_validate() {
        use papinvox_core::material::ids;
        for res in [1, 2, 4, 8] {
            let l = compile(DEFAULT_LOOKS, &keys(), res).unwrap_or_else(|e| panic!("looks.txt at res {res}: {e}"));
            assert!(l.count.0 >= 8 && l.count.1 >= 4, "{:?}", l.count);
            for id in [ids::STONE, ids::SANDSTONE, ids::DIRT, ids::BRICK, ids::GRAVEL, ids::GRASS, ids::LOG, ids::PLANKS, ids::LEAVES_PINK, ids::SAND] {
                assert!(l.has_look[id as usize], "missing recipe for material {id} at res {res}");
            }
            validate(&l.wgsl);
        }
        let u = compile("look stone { albedo = vec3(5cm + 1m) }", &keys(), 4).unwrap();
        assert!(u.wgsl.contains("(2.0 + 40.0)"), "{}", u.wgsl);
    }

    #[test]
    fn shipped_materials_keep_one_colour_per_voxel_face() {
        // Custom looks can use the exact hit position. The default palette
        // should never change within a face as the camera moves.
        for token in lex(DEFAULT_LOOKS, 4).unwrap() {
            assert!(!matches!(token.tok, Tok::Ident(ref name) if name == "surface"), "sub-voxel sample on line {}", token.line);
        }
    }

    #[test]
    fn every_feature_validates() {
        let src = "gradient g = 0 #000000, 0.5 #ff8000, 1 #ffffff\n\
                   look dirt, sand {\n  let n = noise(cell, 40cm)\n  let c = checker(cell * 2, 1) * chips(cell, 9cm) * seams(cell, 9cm)\n  n = n * 0.5 + hash(floor(cell / 4)) * 0.5\n\
                   albedo = mix(gradient(g, n), base, c * 0.3) * (0.9 + 0.1 * normal.y)\n\
                   emission = hsv(fract(cell.x / 16 + time), 0.5, 1) * max(0, sin(time * 3)) + pow(albedo, vec3(2)) * 0\n\
                   }\n\
                   look glow { relief = 2cm * hash(cell); albedo = clamp(base, 0, 1); emission = smoothstep(0, 1, base) * step(0.5, length(normal)) + rgb(dot(cell, normal) * 0, abs(-1), sqrt(exp(0))) }";
        let l = compile(src, &keys(), 4).unwrap_or_else(|e| panic!("{e}"));
        assert!(l.animated);
        validate(&l.wgsl);
    }

    #[test]
    fn relief_runs_only_the_lines_above_it() {
        let l = compile(
            "look stone, dirt { let a = hash(cell)\n relief = 2cm * a\n let b = noise(cell, 1m)\n albedo = vec3(b) }\nlook sand { albedo = base }",
            &keys(),
            8,
        )
        .unwrap();
        validate(&l.wgsl);
        let (_, f) = l.wgsl.split_once("fn look_relief").unwrap();
        assert!(f.contains("l_a") && !f.contains("l_b"), "{f}");
        use papinvox_core::material::ids;
        assert!(f.contains(&format!("return id == {}u || id == {}u;", ids::STONE, ids::DIRT)), "{f}");
        validate(&compile("look sand { albedo = base }", &keys(), 8).unwrap().wgsl);
        assert!(compile("look stone { relief = base }", &keys(), 4).unwrap_err().msg.contains("a number"));
        assert!(compile("look stone { relief = 1; relief = 2 }", &keys(), 4).unwrap_err().msg.contains("already"));
    }

    #[test]
    fn chips_and_seams_of_one_pattern_share_a_search() {
        let l = compile(
            "look stone { let p = cell * 2\n let a = chips(p, 9cm)\n relief = a * seams(p, 9cm)\n p = p + 1\n albedo = vec3(seams(p, 9cm) + seams(p, 4cm)) }",
            &keys(),
            8,
        )
        .unwrap();
        validate(&l.wgsl);
        let (colour, relief) = l.wgsl.split_once("fn look_relief").unwrap();
        // the same place once, the moved one and the other size on their own
        assert_eq!(colour.matches("look_shard(").count(), 3, "{colour}");
        assert_eq!(relief.matches("look_shard(").count(), 1, "{relief}");
        assert!(l.wgsl.contains("LOOK_RELIEF_LIVE: bool = false"));
        let moving = compile("look stone { relief = 1 + sin(time) }", &keys(), 8).unwrap();
        validate(&moving.wgsl);
        assert!(moving.wgsl.contains("LOOK_RELIEF_LIVE: bool = true"));
    }

    #[test]
    fn errors_point_at_the_mistake() {
        let e = |s: &str| compile(s, &keys(), 4).unwrap_err();
        assert_eq!(e("look stone {\n  albedo = nosie(cell, 1)\n}"), LookError { line: 2, col: 12, msg: "unknown function 'nosie'".into() });
        assert_eq!(e("look marble { }").msg, "no material 'marble'");
        assert_eq!(e("look stone { albedo = 1 + }").line, 1);
        assert!(e("look stone { albedo = noise(1, cell) }").msg.contains("must be a vec3"));
        assert!(e("look stone { albedo = gradient(nope, 0.5) }").msg.contains("no gradient 'nope'"));
        assert!(e("look stone { albedo = cell.w }").msg.contains(".w"));
        assert!(e("look stone {}\nlook stone {}").msg.contains("has a look already"));
        assert!(e("gradient g = 0.5 #000000, 0.2 #ffffff").msg.contains("rise"));
        assert!(e("look stone { albedo = 3furlong }").msg.contains("unknown unit"));
        assert!(e("look stone { colour = base }").msg.contains("only 'albedo'"));
    }

    #[test]
    fn noise_wraps_and_fills_the_range() {
        let v = noise_volume();
        assert_eq!(v.len(), 7);
        assert_eq!(v[0].len(), NOISE_SIZE.pow(3));
        assert_eq!(v[6].len(), 1);
        let l = &v[0];
        assert_eq!(*l.iter().min().unwrap(), 0);
        assert_eq!(*l.iter().max().unwrap(), 255);
        // neighbours across the wrap differ about as little as inside
        let n = NOISE_SIZE;
        let d = |a: usize, b: usize| (l[a] as i32 - l[b] as i32).abs();
        let wrap: i32 = (0..n).map(|y| d(n - 1 + y * n, y * n)).max().unwrap();
        let inside: i32 = (0..n).map(|y| d(n / 2 + y * n, n / 2 - 1 + y * n)).max().unwrap();
        assert!(wrap <= inside * 2 + 4, "seam {wrap} vs {inside}");
    }
}
