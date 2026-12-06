//! MagicaVoxel `.vox` reader (format v150): the first model's size, voxels
//! and palette. Scene graphs, materials and layers are ignored. File axes
//! are Z-up; [`VoxModel::engine_dims`] and [`VoxModel::dense`] give them in
//! the engine's Y-up order, file (x, y, z) → engine (x, z, y).

/// One model of a `.vox` file.
#[derive(Clone, Debug)]
pub struct VoxModel {
    /// File axes x, y, z (z up).
    pub size: [u32; 3],
    /// x, y, z, palette index (1..=255; 0 is never stored).
    pub voxels: Vec<[u8; 4]>,
    /// RGBA of palette index i + 1 (the file's convention).
    pub palette: Vec<[u8; 4]>,
}

fn u32le(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "vox: unexpected end of file".to_string())
}

impl VoxModel {
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.get(..4) != Some(b"VOX ") {
            return Err("vox: not a MagicaVoxel file".into());
        }
        let ver = u32le(b, 4)?;
        if ver < 150 {
            return Err(format!("vox: unsupported version {ver}"));
        }
        let (mut size, mut voxels, mut palette) = (None, None, None);
        // chunks: id, content bytes, children bytes; MAIN holds the rest as children
        let mut at = 8;
        while at + 12 <= b.len() {
            let id = &b[at..at + 4];
            let n = u32le(b, at + 4)? as usize;
            let kids = u32le(b, at + 8)? as usize;
            let body = b.get(at + 12..at + 12 + n).ok_or("vox: chunk runs past the end")?;
            match id {
                b"MAIN" => {
                    at += 12 + n;
                    continue;
                }
                b"SIZE" if size.is_none() => size = Some([u32le(body, 0)?, u32le(body, 4)?, u32le(body, 8)?]),
                b"XYZI" if voxels.is_none() => {
                    let count = u32le(body, 0)? as usize;
                    let raw = body.get(4..4 + 4 * count).ok_or("vox: voxel list runs past its chunk")?;
                    voxels = Some(raw.chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]).collect::<Vec<_>>());
                }
                b"RGBA" => palette = Some(body.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<_>>()),
                _ => {}
            }
            at += 12 + n + kids;
        }
        let size = size.ok_or("vox: no SIZE chunk")?;
        let voxels: Vec<[u8; 4]> = voxels.ok_or("vox: no XYZI chunk")?;
        if let Some(v) = voxels.iter().find(|v| (0..3).any(|k| v[k] as u32 >= size[k])) {
            return Err(format!("vox: voxel {:?} outside the model size {size:?}", &v[..3]));
        }
        Ok(Self { size, voxels, palette: palette.unwrap_or_default() })
    }

    /// Size in engine axes (x, up, z).
    pub fn engine_dims(&self) -> [usize; 3] {
        [self.size[0] as usize, self.size[2] as usize, self.size[1] as usize]
    }

    /// Dense palette indices in engine axes, index x + y·dx + z·dx·dy (0 = empty).
    pub fn dense(&self) -> Vec<u8> {
        let [dx, dy, dz] = self.engine_dims();
        let mut g = vec![0u8; dx * dy * dz];
        for v in &self.voxels {
            let (x, y, z) = (v[0] as usize, v[2] as usize, v[1] as usize);
            g[x + y * dx + z * dx * dy] = v[3];
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut o = id.to_vec();
        o.extend((body.len() as u32).to_le_bytes());
        o.extend(0u32.to_le_bytes());
        o.extend(body);
        o
    }

    #[test]
    fn reads_size_voxels_and_axes() {
        let mut size = vec![];
        for v in [3u32, 2, 4] {
            size.extend(v.to_le_bytes());
        }
        let mut xyzi = 2u32.to_le_bytes().to_vec();
        xyzi.extend([0, 1, 3, 7, 2, 0, 0, 9]);
        let kids = [chunk(b"SIZE", &size), chunk(b"XYZI", &xyzi)].concat();
        let mut f = b"VOX ".to_vec();
        f.extend(150u32.to_le_bytes());
        f.extend(b"MAIN");
        f.extend(0u32.to_le_bytes());
        f.extend((kids.len() as u32).to_le_bytes());
        f.extend(kids);
        let m = VoxModel::parse(&f).unwrap();
        assert_eq!(m.engine_dims(), [3, 4, 2]);
        let g = m.dense();
        // file (0, 1, 3) → engine (0, 3, 1)
        assert_eq!(g[3 * 3 + 3 * 4], 7);
        assert_eq!(g[2], 9);
        assert_eq!(g.iter().filter(|&&v| v != 0).count(), 2);
        assert!(VoxModel::parse(b"VOX \x96\0\0\0").is_err(), "no model");
        assert!(VoxModel::parse(b"PNG").is_err());
    }
}
