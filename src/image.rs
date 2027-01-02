//! An image for the vision encoder: decoded, sized, resized and normalized as llama.cpp's mtmd does for the
//! `qwen3vl_merger` projector (`mtmd-image.cpp`: `calc_size_preserved_ratio`, `resize_pillow`, `normalize`).

use crate::gguf::{Gguf, Value};

/// Pixels as 3 bytes each, red green blue, row by row.
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// The most pixels of an image file that is decoded.
const MAX_SOURCE_PIXELS: usize = 1 << 27;

/// llama.cpp's cap on the tokens of an image when the file and the user set none (`set_default_max_tokens(46 * 46)`).
const DEFAULT_MAX_TOKENS: usize = 46 * 46;

/// How a model wants its images before its encoder sees them.
pub trait Prepare {
    /// A PNG or JPEG file to pixels.
    fn decode(&self, file: &[u8]) -> Result<Rgb, String>;

    /// The size an image of `w` by `h` is resized to, both sides multiples of `cell`.
    fn size(&self, w: usize, h: usize) -> (usize, usize);

    /// Pixels a side of what becomes one row for the language model.
    fn cell(&self) -> usize;

    /// The rows an image of a target size becomes, breaks between the lines of the grid included.
    fn rows(&self, w: usize, h: usize) -> usize;

    /// The image in a target size, as the encoder takes it.
    fn pixels(&self, img: &Rgb, w: usize, h: usize) -> Vec<f32>;
}

impl Prepare for Prep {
    fn decode(&self, file: &[u8]) -> Result<Rgb, String> {
        decode(file)
    }

    fn size(&self, w: usize, h: usize) -> (usize, usize) {
        self.target_size(w, h)
    }

    fn cell(&self) -> usize {
        self.patch * self.merge
    }

    fn rows(&self, w: usize, h: usize) -> usize {
        self.tokens(w, h)
    }

    fn pixels(&self, img: &Rgb, w: usize, h: usize) -> Vec<f32> {
        self.normalize(&resize(img, w, h))
    }
}

/// What the sizing takes from the mmproj file.
#[derive(Debug, Clone, PartialEq)]
pub struct Prep {
    pub patch: usize,
    pub merge: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Prep {
    /// The values llama.cpp ends with for a `qwen3vl_merger` file that sets no pixel limits.
    pub fn new(patch: usize, merge: usize, file_min: Option<usize>, file_max: Option<usize>, mean: [f32; 3], std: [f32; 3]) -> Prep {
        let area = patch * patch * merge * merge;
        let max = file_max.unwrap_or(4096 * area).min(DEFAULT_MAX_TOKENS * area);
        Prep { patch, merge, min_pixels: file_min.unwrap_or(8 * area).min(max), max_pixels: max, mean, std }
    }

    pub fn from_gguf(g: &Gguf) -> Result<Prep, String> {
        let kind = g.meta.get("clip.projector_type").and_then(Value::as_str);
        if kind != Some("qwen3vl_merger") {
            return Err(format!("the projector type is {kind:?}, not \"qwen3vl_merger\""));
        }
        let int = |key: &str| g.meta.get(key).and_then(Value::as_u64).map(|v| v as usize);
        let three = |key: &str| match g.meta.get(key) {
            Some(Value::Floats(v)) if v.len() == 3 => Ok([v[0] as f32, v[1] as f32, v[2] as f32]),
            _ => Err(format!("{key}: 3 floats expected")),
        };
        let patch = int("clip.vision.patch_size").ok_or("clip.vision.patch_size is missing")?;
        let merge = int("clip.vision.spatial_merge_size").unwrap_or(2);
        if patch == 0 || merge != 2 {
            return Err(format!("patch size {patch} and merge size {merge}: the merge size must be 2"));
        }
        Ok(Prep::new(
            patch,
            merge,
            int("clip.vision.image_min_pixels"),
            int("clip.vision.image_max_pixels"),
            three("clip.vision.image_mean")?,
            three("clip.vision.image_std")?,
        ))
    }

    /// The size an image of `w` by `h` is resized to: both edges multiples of patch * merge, the ratio kept as
    /// well as that allows, the pixel count within the limits. In f32 as llama.cpp has it, ties to even.
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let f = (self.patch * self.merge) as i32;
        let (wf, hf, ff) = (w as f32, h as f32, f as f32);
        let round = |x: f32| (x / ff).round_ties_even() as i32 * f;
        let ceil = |x: f32| (x / ff).ceil() as i32 * f;
        let floor = |x: f32| (x / ff).floor() as i32 * f;
        let (mut wb, mut hb) = (f.max(round(wf)), f.max(round(hf)));
        if (hb as i64 * wb as i64) > self.max_pixels as i64 {
            let beta = (hf * wf / self.max_pixels as f32).sqrt();
            hb = f.max(floor(hf / beta));
            wb = f.max(floor(wf / beta));
        } else if (hb as i64 * wb as i64) < self.min_pixels as i64 {
            let beta = (self.min_pixels as f32 / (hf * wf)).sqrt();
            hb = ceil(hf * beta);
            wb = ceil(wf * beta);
        }
        (wb as usize, hb as usize)
    }

    /// The rows an image of this target size becomes for the language model.
    pub fn tokens(&self, w: usize, h: usize) -> usize {
        (w / (self.patch * self.merge)) * (h / (self.patch * self.merge))
    }

    /// (value / 255 - mean) / std per channel, pixels and channels in the order of `img`.
    pub fn normalize(&self, img: &Rgb) -> Vec<f32> {
        img.px.as_chunks::<3>().0.iter().flat_map(|p| [0, 1, 2].map(|c| (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c])).collect()
    }
}

/// A PNG or JPEG file to pixels. Alpha is dropped and gray becomes three equal channels, as stb_image does
/// when llama.cpp asks it for 3 channels.
pub fn decode(data: &[u8]) -> Result<Rgb, String> {
    decoded(data, false)
}

/// `decode`, but what is transparent shows white behind it, as Mistral's library has it.
pub fn decode_on_white(data: &[u8]) -> Result<Rgb, String> {
    decoded(data, true)
}

fn decoded(data: &[u8], on_white: bool) -> Result<Rgb, String> {
    let checked = |w: usize, h: usize| match w.checked_mul(h) {
        Some(n) if n > 0 && n <= MAX_SOURCE_PIXELS => Ok(()),
        _ => Err(format!("an image of {w} x {h} pixels is not read")),
    };
    if data.starts_with(&[0xFF, 0xD8]) {
        use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
        let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), opts);
        d.decode_headers().map_err(|e| format!("JPEG: {e:?}"))?;
        let info = d.info().ok_or("JPEG: no header")?;
        let (w, h) = (info.width as usize, info.height as usize);
        checked(w, h)?;
        let px = d.decode().map_err(|e| format!("JPEG: {e:?}"))?;
        if px.len() != w * h * 3 {
            return Err(format!("JPEG: {} bytes for {w} x {h} pixels", px.len()));
        }
        Ok(Rgb { w, h, px })
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut d = png::Decoder::new(std::io::Cursor::new(data));
        d.set_transformations(png::Transformations::normalize_to_color8());
        let mut r = d.read_info().map_err(|e| format!("PNG: {e}"))?;
        let (w, h) = (r.info().width as usize, r.info().height as usize);
        checked(w, h)?;
        let mut buf = vec![0u8; r.output_buffer_size().ok_or("PNG: too large")?];
        let frame = r.next_frame(&mut buf).map_err(|e| format!("PNG: {e}"))?;
        let n = frame.color_type.samples();
        if frame.bit_depth != png::BitDepth::Eight || buf.len() < w * h * n {
            return Err("PNG: not 8 bits a sample after the conversion".to_string());
        }
        let mut px = Vec::with_capacity(w * h * 3);
        for p in buf[..w * h * n].chunks_exact(n) {
            let rgb = if n < 3 { [p[0]; 3] } else { [p[0], p[1], p[2]] };
            match p[n - 1] as u32 {
                a if on_white && n % 2 == 0 => px.extend(rgb.map(|v| ((v as u32 * a + 255 * (255 - a) + 127) / 255) as u8)),
                _ => px.extend(rgb),
            }
        }
        Ok(Rgb { w, h, px })
    } else {
        Err("the image is neither PNG nor JPEG".to_string())
    }
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// The bicubic filter of Pillow, a = -0.5.
fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// For each output position: the first input position, the count of inputs, and `ksize` fixed-point weights.
fn weights(n_in: usize, n_out: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(n_out);
    let mut k = vec![0i32; n_out * ksize];
    let mut pre = vec![0.0f64; ksize];
    for xx in 0..n_out {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
        let count = xmax - xmin;
        let mut ww = 0.0;
        for x in 0..count {
            pre[x] = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += pre[x];
        }
        for x in 0..count {
            if ww != 0.0 {
                pre[x] /= ww;
            }
            // half added away from zero, then cut toward zero, as Pillow does
            let scaled = pre[x] * (1u32 << PRECISION_BITS) as f64 + if pre[x] < 0.0 { -0.5 } else { 0.5 };
            k[xx * ksize + x] = scaled as i32;
        }
        bounds.push((xmin, count));
    }
    (ksize, bounds, k)
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Pillow's bicubic resize in fixed point, as llama.cpp's `resize_pillow`: the rows first, then the columns.
pub fn resize(src: &Rgb, w: usize, h: usize) -> Rgb {
    if (w, h) == (src.w, src.h) {
        return Rgb { w, h, px: src.px.clone() };
    }
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut cur = Rgb { w: src.w, h: src.h, px: Vec::new() };
    let mut data: &[u8] = &src.px;
    if w != src.w {
        let (ksize, bounds, k) = weights(src.w, w);
        let mut out = vec![0u8; w * src.h * 3];
        for y in 0..src.h {
            let row = &data[y * src.w * 3..(y + 1) * src.w * 3];
            for (xx, &(xmin, count)) in bounds.iter().enumerate() {
                let mut acc = [half; 3];
                for x in 0..count {
                    let kx = k[xx * ksize + x];
                    for c in 0..3 {
                        acc[c] = acc[c].wrapping_add(row[(xmin + x) * 3 + c] as i32 * kx);
                    }
                }
                for c in 0..3 {
                    out[(y * w + xx) * 3 + c] = clip8(acc[c] >> PRECISION_BITS);
                }
            }
        }
        cur = Rgb { w, h: src.h, px: out };
        data = &cur.px;
    }
    if h != src.h {
        let (ksize, bounds, k) = weights(src.h, h);
        let row_len = w * 3;
        let mut out = vec![0u8; row_len * h];
        let mut acc = vec![0i32; row_len];
        for (yy, &(ymin, count)) in bounds.iter().enumerate() {
            acc.fill(half);
            for y in 0..count {
                let ky = k[yy * ksize + y];
                let row = &data[(ymin + y) * row_len..(ymin + y + 1) * row_len];
                for (a, v) in acc.iter_mut().zip(row) {
                    *a = a.wrapping_add(*v as i32 * ky);
                }
            }
            for (o, a) in out[yy * row_len..(yy + 1) * row_len].iter_mut().zip(&acc) {
                *o = clip8(*a >> PRECISION_BITS);
            }
        }
        cur = Rgb { w, h, px: out };
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prep() -> Prep {
        Prep::new(16, 2, None, None, [0.5; 3], [0.5; 3])
    }

    /// The sizes behind the prompt token counts llama-server gave for these images,
    /// less the 41 tokens of the text and the two image markers.
    #[test]
    fn sizes_as_llama_server() {
        let p = prep();
        assert_eq!((p.min_pixels, p.max_pixels), (8 * 1024, 2116 * 1024));
        for ((w, h), want, tokens) in [
            ((448, 448), (448, 448), 196),
            ((1024, 768), (1024, 768), 768),
            ((1280, 720), (1280, 704), 880),
            ((1920, 1080), (1920, 1088), 2040),
            ((2560, 1440), (1952, 1088), 2074),
            ((3840, 2160), (1952, 1088), 2074),
        ] {
            let got = p.target_size(w, h);
            assert_eq!(got, want, "{w} x {h}");
            assert_eq!(p.tokens(got.0, got.1), tokens, "{w} x {h}");
        }
        // below the least pixels: made larger
        assert_eq!(p.target_size(40, 20), (128, 64));
        assert_eq!(p.target_size(1, 1), (96, 96));
    }

    #[test]
    fn resize_keeps_a_flat_image_and_its_size() {
        let src = Rgb { w: 50, h: 30, px: [10u8, 200, 77].repeat(50 * 30) };
        let out = resize(&src, 64, 32);
        assert_eq!((out.w, out.h, out.px.len()), (64, 32, 64 * 32 * 3));
        assert!(out.px.as_chunks::<3>().0.iter().all(|p| *p == [10, 200, 77]));
        let same = resize(&src, 50, 30);
        assert_eq!(same.px, src.px);
    }

    #[test]
    fn normalize_maps_bytes_to_minus_one_and_one() {
        let v = prep().normalize(&Rgb { w: 1, h: 1, px: vec![0, 255, 51] });
        assert_eq!(v, [-1.0, 1.0, (51.0f32 / 255.0 - 0.5) / 0.5]);
    }

    const PNG: &[u8] = include_bytes!("../tests/images/rectangle.png");
    const JPEG: &[u8] = include_bytes!("../tests/images/blocks.jpg");

    #[test]
    fn reads_a_png_file() {
        let img = decode(PNG).unwrap();
        assert_eq!((img.w, img.h, img.px.len()), (640, 448, 640 * 448 * 3));
        let at = |x: usize, y: usize| &img.px[(y * 640 + x) * 3..][..3];
        assert_eq!((at(0, 0), at(639, 0), at(0, 447)), (&[0, 0, 200][..], &[254, 0, 200][..], &[0, 254, 200][..]));
        assert_eq!((at(200, 120), at(399, 299), at(400, 299)), (&[220, 30, 30][..], &[220, 30, 30][..], &[159, 170, 200][..]));
    }

    /// Six flat blocks of 8 x 8, made with only the first value of each; the colours turn a little on the way.
    #[test]
    fn reads_a_jpeg_file() {
        let img = decode(JPEG).unwrap();
        assert_eq!((img.w, img.h, img.px.len()), (24, 16, 24 * 16 * 3));
        let blocks = [[220, 30, 30], [30, 200, 60], [40, 60, 220], [255, 255, 255], [0, 0, 0], [128, 128, 128]];
        for (i, p) in img.px.as_chunks::<3>().0.iter().enumerate() {
            let want = blocks[i / 24 / 8 * 3 + i % 24 / 8];
            assert!(p.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 3), "pixel {i}: {p:?}, not {want:?}");
        }
    }

    #[test]
    fn png_of_other_kinds_becomes_rgb() {
        use png::{BitDepth::*, ColorType::*};
        let one = |color, depth, data: &[u8]| {
            let mut file = Vec::new();
            let mut e = png::Encoder::new(&mut file, 2, 1);
            e.set_color(color);
            e.set_depth(depth);
            if color == Indexed {
                e.set_palette(vec![1, 2, 3, 250, 251, 252]);
            }
            e.write_header().unwrap().write_image_data(data).unwrap();
            decode(&file).unwrap().px
        };
        assert_eq!(one(Grayscale, Eight, &[7, 200]), [7, 7, 7, 200, 200, 200]);
        assert_eq!(one(GrayscaleAlpha, Eight, &[7, 0, 200, 255]), [7, 7, 7, 200, 200, 200]);
        assert_eq!(one(Rgba, Eight, &[1, 2, 3, 0, 4, 5, 6, 255]), [1, 2, 3, 4, 5, 6]);
        assert_eq!(one(Indexed, Eight, &[1, 0]), [250, 251, 252, 1, 2, 3]);
        assert_eq!(one(Rgb, Sixteen, &[9, 0, 8, 0, 7, 0, 6, 0, 5, 0, 4, 0]), [9, 8, 7, 6, 5, 4]);
    }

    #[test]
    fn what_is_no_whole_image_is_refused() {
        for bad in [&b""[..], b"hello, this is no picture", &PNG[..8], &PNG[..PNG.len() / 2], &JPEG[..2], &JPEG[..40]] {
            assert!(decode(bad).is_err(), "{} bytes", bad.len());
        }
        // a header that asks for more pixels than are read
        let mut file = Vec::new();
        let mut w = png::Encoder::new(&mut file, 20_000, 20_000).write_header().unwrap();
        w.write_chunk(png::chunk::IDAT, &[]).unwrap();
        drop(w);
        assert!(decode(&file).err().unwrap().contains("20000 x 20000"));
    }
}
