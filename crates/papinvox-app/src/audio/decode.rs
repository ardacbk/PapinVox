//! Sound files: WAV (through `hound`) and Ogg Vorbis (through `lewton`),
//! read whole into a [`Clip`] for effects, or a block at a time for music
//! ([`Stream`]). Both decoders are pure Rust.

use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;
use std::sync::Arc;

/// A decoded sound: interleaved samples, -1..1.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    /// Frames per second.
    pub rate: u32,
    /// Channels per frame (1 or 2 are used; more are cut to the first two).
    pub channels: u16,
    pub samples: Arc<[f32]>,
}

impl Clip {
    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    /// Length in seconds.
    pub fn seconds(&self) -> f32 {
        self.frames() as f32 / self.rate.max(1) as f32
    }

    /// Sample `frame` of the left and right channel (a mono clip gives the
    /// same to both); silence past the end.
    pub fn frame(&self, frame: usize) -> [f32; 2] {
        let c = self.channels.max(1) as usize;
        match self.samples.get(frame * c..frame * c + c) {
            Some(s) if c == 1 => [s[0], s[0]],
            Some(s) => [s[0], s[1]],
            None => [0.0; 2],
        }
    }
}

/// What kind of file the bytes are, from their first bytes.
fn kind(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WAVE") {
        Some("wav")
    } else if head.starts_with(b"OggS") {
        Some("ogg")
    } else {
        None
    }
}

/// Decode a whole WAV or Ogg Vorbis file held in memory.
pub fn decode(bytes: &[u8]) -> Result<Clip, String> {
    let mut s = Stream::new(Cursor::new(bytes.to_vec()))?;
    let (rate, channels) = (s.rate, s.channels);
    let mut samples = vec![];
    while let Some(block) = s.next_block()? {
        samples.extend(block);
    }
    Ok(Clip { rate, channels, samples: samples.into() })
}

/// Decode a WAV or Ogg Vorbis file.
pub fn load(path: &Path) -> Result<Clip, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

enum Decoder {
    Wav {
        reader: hound::WavReader<Box<dyn Source>>,
        scale: f32,
        float: bool,
    },
    /// The reader and the frames given out so far (the last page's granule
    /// position says where the stream ends: the last packet is cut there).
    Ogg(Box<lewton::inside_ogg::OggStreamReader<Box<dyn Source>>>, u64),
}

/// A sound file read a block at a time (music).
pub struct Stream {
    pub rate: u32,
    pub channels: u16,
    decoder: Decoder,
}

/// Frames per block of [`Stream::next_block`] (WAV; Vorbis gives its own packets).
const BLOCK: usize = 4096;

impl Stream {
    /// Open a file for reading a block at a time.
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        Self::new(BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn new(mut r: impl Read + Seek + Send + 'static) -> Result<Self, String> {
        let mut head = [0u8; 12];
        let n = r.read(&mut head).map_err(|e| e.to_string())?;
        r.seek(std::io::SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let r: Box<dyn Source> = Box::new(r);
        match kind(&head[..n]) {
            Some("wav") => {
                let reader = hound::WavReader::new(r).map_err(|e| format!("not a readable WAV file: {e}"))?;
                let spec = reader.spec();
                if spec.channels == 0 || spec.sample_rate == 0 {
                    return Err("WAV file without channels or rate".into());
                }
                let float = spec.sample_format == hound::SampleFormat::Float;
                if float && spec.bits_per_sample != 32 {
                    return Err(format!("{}-bit float WAV is not supported (32-bit is)", spec.bits_per_sample));
                }
                let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
                Ok(Self { rate: spec.sample_rate, channels: spec.channels, decoder: Decoder::Wav { reader, scale, float } })
            }
            Some(_) => {
                let ogg = lewton::inside_ogg::OggStreamReader::new(r).map_err(|e| format!("not a readable Ogg Vorbis file: {e}"))?;
                let (rate, channels) = (ogg.ident_hdr.audio_sample_rate, u16::from(ogg.ident_hdr.audio_channels));
                if channels == 0 || rate == 0 {
                    return Err("Ogg Vorbis file without channels or rate".into());
                }
                Ok(Self { rate, channels, decoder: Decoder::Ogg(Box::new(ogg), 0) })
            }
            None => Err("not a WAV or Ogg Vorbis file".into()),
        }
    }

    /// The next interleaved samples, `None` at the end.
    pub fn next_block(&mut self) -> Result<Option<Vec<f32>>, String> {
        match &mut self.decoder {
            Decoder::Wav { reader, scale, float } => {
                let n = BLOCK * self.channels as usize;
                let out: Result<Vec<f32>, _> = if *float {
                    reader.samples::<f32>().take(n).collect()
                } else {
                    let s = *scale;
                    reader.samples::<i32>().take(n).map(|v| v.map(|v| v as f32 * s)).collect()
                };
                let out = out.map_err(|e| format!("WAV data: {e}"))?;
                Ok((!out.is_empty()).then_some(out))
            }
            Decoder::Ogg(ogg, given) => loop {
                let c = self.channels as usize;
                match ogg.read_dec_packet_itl().map_err(|e| format!("Vorbis data: {e}"))? {
                    None => return Ok(None),
                    // the first packet decodes to nothing
                    Some(p) if p.is_empty() => continue,
                    Some(mut p) => {
                        let mut frames = (p.len() / c) as u64;
                        if let Some(end) = ogg.get_last_absgp().filter(|&g| *given + frames > g) {
                            frames = end.saturating_sub(*given);
                            p.truncate(frames as usize * c);
                        }
                        *given += frames;
                        if p.is_empty() {
                            continue;
                        }
                        return Ok(Some(p.into_iter().map(|v| f32::from(v) / 32768.0).collect()));
                    }
                }
            },
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV file of `frames` frames of a sine at `hz`, made with hound.
    pub(crate) fn wav(rate: u32, channels: u16, frames: usize, hz: f32, float: bool) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: if float { 32 } else { 16 },
            sample_format: if float { hound::SampleFormat::Float } else { hound::SampleFormat::Int },
        };
        let mut out = Cursor::new(vec![]);
        {
            let mut w = hound::WavWriter::new(&mut out, spec).unwrap();
            for i in 0..frames {
                let v = (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5;
                for c in 0..channels {
                    // the right channel at half the level, to tell them apart
                    let v = if c == 1 { v * 0.5 } else { v };
                    if float {
                        w.write_sample(v).unwrap();
                    } else {
                        w.write_sample((v * 32767.0) as i16).unwrap();
                    }
                }
            }
            w.finalize().unwrap();
        }
        out.into_inner()
    }

    /// The smallest Ogg Vorbis stream: one codebook, a floor that is never
    /// used, so every packet decodes to `frames` frames of silence (the
    /// last page's granule position cuts the end). Written bit by bit
    /// after the Vorbis I specification, to test the Ogg path without a
    /// file of unknown origin in the repository.
    pub(crate) fn silent_ogg(rate: u32, channels: u8, frames: u64) -> Vec<u8> {
        struct Bits(Vec<u8>, u32);
        impl Bits {
            fn put(&mut self, v: u64, n: u32) {
                for i in 0..n {
                    if self.1.is_multiple_of(8) {
                        self.0.push(0);
                    }
                    let bit = ((v >> i) & 1) as u8;
                    *self.0.last_mut().unwrap() |= bit << (self.1 % 8);
                    self.1 += 1;
                }
            }
        }
        let header = |kind: u8| {
            let mut b = Bits(vec![], 0);
            b.put(u64::from(kind), 8);
            for c in b"vorbis" {
                b.put(u64::from(*c), 8);
            }
            b
        };
        // identification: blocksizes 256 / 2048
        let mut id = header(1);
        id.put(0, 32);
        id.put(u64::from(channels), 8);
        id.put(u64::from(rate), 32);
        id.put(0, 32);
        id.put(0, 32);
        id.put(0, 32);
        id.put(8, 4);
        id.put(11, 4);
        id.put(1, 1);
        // comments: empty vendor, none
        let mut comment = header(3);
        comment.put(0, 32);
        comment.put(0, 32);
        comment.put(1, 1);
        // setup
        let mut s = header(5);
        s.put(0, 8); // one codebook
        s.put(0x564342, 24);
        s.put(1, 16); // dimensions
        s.put(2, 24); // entries
        s.put(0, 1); // not ordered
        s.put(0, 1); // not sparse
        s.put(0, 5); // both entries length 1
        s.put(0, 5);
        s.put(0, 4); // no lookup
        s.put(0, 6); // one time-domain transform
        s.put(0, 16);
        s.put(0, 6); // one floor, type 1
        s.put(1, 16);
        s.put(0, 5); // no partitions
        s.put(0, 2); // multiplier 1
        s.put(4, 4); // range bits
        s.put(0, 6); // one residue, type 0
        s.put(0, 16);
        s.put(0, 24); // begin
        s.put(0, 24); // end
        s.put(0, 24); // partition size 1
        s.put(0, 6); // one classification
        s.put(0, 8); // classbook 0
        s.put(0, 3); // cascade: no books
        s.put(0, 1);
        s.put(0, 6); // one mapping, type 0
        s.put(0, 16);
        s.put(0, 1); // one submap
        s.put(0, 1); // no coupling
        s.put(0, 2); // reserved
        s.put(0, 8); // submap: time, floor 0, residue 0
        s.put(0, 8);
        s.put(0, 8);
        s.put(0, 6); // one mode: short blocks, mapping 0
        s.put(0, 1);
        s.put(0, 16);
        s.put(0, 16);
        s.put(0, 8);
        s.put(1, 1);
        // an audio packet: type 0, the one mode, each channel's floor unused
        let mut audio = Bits(vec![], 0);
        audio.put(0, 1);
        for _ in 0..channels {
            audio.put(0, 1);
        }
        let blocks = frames.div_ceil(128) + 1;
        let mut out = vec![];
        let mut page = |packets: &[&[u8]], granule: u64, flags: u8, seq: u32| {
            let mut segs = vec![];
            for p in packets {
                let mut n = p.len();
                loop {
                    segs.push(n.min(255) as u8);
                    if n < 255 {
                        break;
                    }
                    n -= 255;
                }
            }
            let mut pg = b"OggS".to_vec();
            pg.push(0);
            pg.push(flags);
            pg.extend(granule.to_le_bytes());
            pg.extend(7u32.to_le_bytes());
            pg.extend(seq.to_le_bytes());
            pg.extend(0u32.to_le_bytes());
            pg.push(segs.len() as u8);
            pg.extend(&segs);
            for p in packets {
                pg.extend(*p);
            }
            let crc = crc(&pg);
            pg[22..26].copy_from_slice(&crc.to_le_bytes());
            out.extend(pg);
        };
        page(&[&id.0], 0, 2, 0);
        page(&[&comment.0, &s.0], 0, 0, 1);
        let packets: Vec<&[u8]> = (0..blocks).map(|_| audio.0.as_slice()).collect();
        page(&packets, frames, 4, 2);
        out
    }

    /// Ogg's CRC-32 (polynomial 0x04c11db7, no reflection).
    fn crc(data: &[u8]) -> u32 {
        let mut c = 0u32;
        for &b in data {
            c ^= u32::from(b) << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 { (c << 1) ^ 0x04c1_1db7 } else { c << 1 };
            }
        }
        c
    }

    #[test]
    fn wav_int_and_float_decode() {
        for float in [false, true] {
            let c = decode(&wav(22050, 2, 1000, 441.0, float)).unwrap();
            assert_eq!((c.rate, c.channels, c.frames()), (22050, 2, 1000));
            let peak = (0..c.frames()).map(|i| c.frame(i)).fold([0f32; 2], |m, f| [m[0].max(f[0].abs()), m[1].max(f[1].abs())]);
            assert!((peak[0] - 0.5).abs() < 0.01 && (peak[1] - 0.25).abs() < 0.01, "{peak:?}");
        }
        let mono = decode(&wav(8000, 1, 10, 100.0, false)).unwrap();
        assert_eq!(mono.frame(3)[0], mono.frame(3)[1]);
        assert_eq!(mono.frame(99), [0.0; 2]);
    }

    #[test]
    fn ogg_vorbis_decodes() {
        let c = decode(&silent_ogg(44100, 2, 1000)).unwrap();
        assert_eq!((c.rate, c.channels), (44100, 2));
        assert_eq!(c.frames(), 1000, "cut at the granule position");
        assert!(c.samples.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn bad_files_are_refused() {
        assert!(decode(b"").is_err());
        assert!(decode(b"PNG\r\n").is_err());
        assert!(decode(b"RIFF\0\0\0\0WAVEjunk").is_err());
        let mut ogg = silent_ogg(8000, 1, 10);
        ogg[30] ^= 0xff;
        assert!(decode(&ogg).is_err(), "checksum");
        assert!(load(Path::new("no/such/file.ogg")).is_err());
    }
}
