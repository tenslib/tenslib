//! # A picture as the vision towers take it: 8-bit RGB
//!
//! Decodes a PNG or JPEG file into rows of red, green and blue bytes, the form the preprocessing of every vision
//! tower starts from (an RGB image of 8-bit values).
//!
//! ```text
//!   PNG   any colour type and depth --> RGB:  a palette looked up, grey repeated three times,
//!                                             16 bits cut to their high byte, transparency dropped
//!   JPEG  --> RGB
//! ```
//!
//! Then the picture is turned the way its EXIF orientation says, so that the model sees what a person sees.
//!
//! Where the common decoders (Pillow, stb_image) agree, this module does the same: alpha is dropped, not
//! blended; a palette is expanded; grey is repeated; low bit depths are scaled up; 16-bit samples are cut to their
//! high byte. Where they differ, it takes the high byte for 16-bit grey too, and applies the EXIF orientation as
//! transformers' `load_image` and image viewers do (stb_image does not apply it).
//!
//! The JPEG decoder here is zune-jpeg. JPEG leaves the rounding of its inverse transform and the upsampling of
//! its colour planes to the decoder, so Pillow's (libjpeg-turbo) and stb_image can differ from it
//! by a level or two in some pixels. A PNG's pixels are the same everywhere.
//!
//! This module reads no other formats, and does no resizing ([`super::resize`]).

// UPSTREAM transformers v5.22.2 src/transformers/image_utils.py load_image: PIL.ImageOps.exif_transpose

use crate::error::{Error, Result};

/// A picture: `height` rows of `width` pixels, each a red, a green and a blue byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Pixels in a row.
    pub(crate) width: usize,
    /// Rows.
    pub(crate) height: usize,
    /// `height * width * 3` bytes, row after row from the top.
    pub(crate) rgb: Vec<u8>,
}

fn unreadable(detail: String) -> Error {
    Error::Unsupported { path: Default::default(), detail }
}

/// The most bytes a decoded picture may take (three a pixel): the PNG decoder's default limit, applied to JPEG
/// pictures too.
const MAX_PICTURE_BYTES: usize = 64 << 20;

impl Image {
    /// Decodes the bytes of a PNG or JPEG file, and turns the picture as its EXIF orientation says.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for bytes that are neither, or a file its decoder cannot read.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let stored = Self::decode_as_stored(bytes)?;
        Ok(match orientation(bytes) {
            Some(orientation) => stored.turned(orientation),
            None => stored,
        })
    }

    /// Decodes the bytes of a PNG or JPEG file as its pixels are stored, without looking at an EXIF orientation.
    ///
    /// # Errors
    ///
    /// As for [`Image::decode`].
    pub fn decode_as_stored(bytes: &[u8]) -> Result<Self> {
        const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
        if bytes.starts_with(PNG) {
            Self::decode_png(bytes)
        } else if bytes.starts_with(&[0xff, 0xd8]) {
            Self::decode_jpeg(bytes)
        } else {
            Err(unreadable("the image is neither a PNG nor a JPEG file".into()))
        }
    }

    fn decode_png(bytes: &[u8]) -> Result<Self> {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        // A palette looked up and fewer than 8 bits widened (EXPAND), 16 bits cut to their high byte (STRIP_16).
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| unreadable(format!("the PNG image cannot be read: {e}")))?;
        let size = reader.output_buffer_size().ok_or_else(|| unreadable("the PNG image is too large".into()))?;
        let mut pixels = vec![0u8; size];
        let frame =
            reader.next_frame(&mut pixels).map_err(|e| unreadable(format!("the PNG image cannot be read: {e}")))?;
        pixels.truncate(frame.buffer_size());
        let (width, height) = (frame.width as usize, frame.height as usize);
        let rgb: Vec<u8> = match frame.color_type {
            png::ColorType::Rgb => pixels,
            png::ColorType::Rgba => pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(),
            png::ColorType::Grayscale => pixels.iter().flat_map(|&v| [v, v, v]).collect(),
            png::ColorType::GrayscaleAlpha => {
                pixels.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0]]).collect()
            }
            png::ColorType::Indexed => return Err(unreadable("the PNG image's palette was not looked up".into())),
        };
        Self::of(width, height, rgb)
    }

    fn decode_jpeg(bytes: &[u8]) -> Result<Self> {
        use zune_jpeg::zune_core::colorspace::ColorSpace;
        use zune_jpeg::zune_core::options::DecoderOptions;
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(std::io::Cursor::new(bytes), options);
        // The size is in the header, which a small file can make as large as 65,535 pixels a side: a picture is
        // held to the PNG decoder's limit (its default, 64 MiB of pixels) before any pixel is decoded.
        decoder.decode_headers().map_err(|e| unreadable(format!("the JPEG image cannot be read: {e}")))?;
        let (width, height) = decoder.dimensions().ok_or_else(|| unreadable("the JPEG image has no size".into()))?;
        if width * height * 3 > MAX_PICTURE_BYTES {
            return Err(unreadable(format!(
                "the JPEG image is {width} x {height} pixels, more than {} MiB decoded",
                MAX_PICTURE_BYTES >> 20
            )));
        }
        let rgb = decoder.decode().map_err(|e| unreadable(format!("the JPEG image cannot be read: {e}")))?;
        let (width, height) = decoder.dimensions().ok_or_else(|| unreadable("the JPEG image has no size".into()))?;
        Self::of(width, height, rgb)
    }

    /// The picture turned as an EXIF orientation of 2 to 8 says (Pillow's `ImageOps.exif_transpose`): 2 mirrored
    /// left to right, 3 turned half round, 4 mirrored top to bottom, 5 mirrored across its main diagonal, 6 a
    /// quarter turn clockwise, 7 mirrored across its other diagonal, 8 a quarter turn the other way. Any other
    /// value leaves it as it is.
    fn turned(self, orientation: u16) -> Self {
        let (w, h) = (self.width, self.height);
        if !(2..=8).contains(&orientation) {
            return self;
        }
        // Orientations 5 to 8 swap the sides.
        let (width, height) = if orientation >= 5 { (h, w) } else { (w, h) };
        let mut rgb = Vec::with_capacity(self.rgb.len());
        for y in 0..height {
            for x in 0..width {
                // The pixel of the stored picture that comes to (x, y).
                let (from_y, from_x) = match orientation {
                    2 => (y, w - 1 - x),
                    3 => (h - 1 - y, w - 1 - x),
                    4 => (h - 1 - y, x),
                    5 => (x, y),
                    6 => (h - 1 - x, y),
                    7 => (h - 1 - x, w - 1 - y),
                    _ => (x, w - 1 - y),
                };
                rgb.extend_from_slice(&self.rgb[(from_y * w + from_x) * 3..][..3]);
            }
        }
        Self { width, height, rgb }
    }

    fn of(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(unreadable(format!("the image's pixels do not fit its size of {width} x {height}")));
        }
        Ok(Self { width, height, rgb })
    }

    /// A picture from its pixels: `height` rows of `width` pixels, each a red, a green and a blue byte, row after
    /// row from the top.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when either side is 0 or `rgb` does not hold exactly `width * height * 3` bytes.
    pub fn from_rgb(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        Self::of(width, height, rgb)
    }

    /// Pixels in a row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows of pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The pixels: `height * width * 3` bytes, a red, a green and a blue byte for each, row after row from the top.
    #[must_use]
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
}

/// The EXIF orientation a PNG or JPEG file states (1 to 8), if it states one: in a JPEG's APP1 segment that
/// starts `Exif`, in a PNG's `eXIf` chunk.
fn orientation(bytes: &[u8]) -> Option<u16> {
    if bytes.starts_with(&[0xff, 0xd8]) {
        // Segments: FF, a marker, a two-byte length that counts itself, the payload. The scan data ends them.
        let mut at = 2;
        while let Some(&[0xff, marker, high, low]) =
            bytes.get(at..at + 4).and_then(|head| <&[u8; 4]>::try_from(head).ok())
        {
            let length = usize::from(u16::from_be_bytes([high, low]));
            let payload = bytes.get(at + 4..at + 2 + length)?;
            if marker == 0xe1 && payload.starts_with(b"Exif\0\0") {
                return tiff_orientation(&payload[6..]);
            }
            if marker == 0xda {
                return None;
            }
            at += 2 + length;
        }
        return None;
    }
    // A PNG's chunks: a four-byte length, a four-byte name, the data, a checksum.
    let mut at = 8;
    while let Some(head) = bytes.get(at..at + 8) {
        let length = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let data = bytes.get(at + 8..at + 8 + length)?;
        match &head[4..] {
            b"eXIf" => return tiff_orientation(data),
            b"IEND" => return None,
            _ => at += 12 + length,
        }
    }
    None
}

/// The orientation (tag 0x0112, one 16-bit number) in the first directory of EXIF data, which is a TIFF header
/// (`II` or `MM` for the byte order, 42, where the directory is) and the directory's 12-byte entries.
fn tiff_orientation(tiff: &[u8]) -> Option<u16> {
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let bytes: [u8; 2] = tiff.get(at..at + 2)?.try_into().ok()?;
        Some(if little { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let bytes: [u8; 4] = tiff.get(at..at + 4)?.try_into().ok()?;
        Some(if little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let directory = u32_at(4)? as usize;
    let entries = usize::from(u16_at(directory)?);
    (0..entries)
        .map(|entry| directory + 2 + entry * 12)
        .find(|&at| u16_at(at) == Some(0x0112))
        .and_then(|at| u16_at(at + 8))
        .filter(|orientation| (1..=8).contains(orientation))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EXIF data that says only the orientation, in either byte order.
    fn exif(orientation: u16, little: bool) -> Vec<u8> {
        let mut tiff = Vec::new();
        let two = |v: u16| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        let four = |v: u32| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        tiff.extend_from_slice(if little { b"II" } else { b"MM" });
        tiff.extend(two(42));
        tiff.extend(four(8));
        tiff.extend(two(1));
        tiff.extend(two(0x0112));
        tiff.extend(two(3));
        tiff.extend(four(1));
        tiff.extend(two(orientation));
        tiff.extend(two(0));
        tiff.extend(four(0));
        tiff
    }

    /// A picture of 3 x 2 pixels, each its own shade: a b c over d e f.
    fn picture() -> Image {
        let rgb = (b'a'..=b'f').flat_map(|v| [v, v, v]).collect();
        Image { width: 3, height: 2, rgb }
    }

    fn shades(image: &Image) -> String {
        let rows: Vec<String> =
            (image.rgb.chunks(image.width * 3)).map(|row| row.chunks(3).map(|p| p[0] as char).collect()).collect();
        rows.join("/")
    }

    /// Each EXIF orientation turns the picture as Pillow's `exif_transpose` does (the eight cases of the EXIF
    /// standard: where the stored picture's first row and first column end up).
    #[test]
    fn a_picture_is_turned_as_its_orientation_says() {
        let turned = |orientation| shades(&picture().turned(orientation));
        assert_eq!(turned(1), "abc/def");
        assert_eq!(turned(2), "cba/fed");
        assert_eq!(turned(3), "fed/cba");
        assert_eq!(turned(4), "def/abc");
        assert_eq!(turned(5), "ad/be/cf");
        assert_eq!(turned(6), "da/eb/fc");
        assert_eq!(turned(7), "fc/eb/da");
        assert_eq!(turned(8), "cf/be/ad");
        assert_eq!(turned(9), "abc/def");
    }

    /// The orientation is found in a JPEG's Exif segment and in a PNG's eXIf chunk, in either byte order, and a
    /// file without one has none.
    #[test]
    fn the_orientation_is_read_from_the_file() {
        for little in [true, false] {
            let tiff = exif(6, little);
            let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xe1];
            jpeg.extend(((tiff.len() + 8) as u16).to_be_bytes());
            jpeg.extend_from_slice(b"Exif\0\0");
            jpeg.extend_from_slice(&tiff);
            jpeg.extend_from_slice(&[0xff, 0xda, 0, 2]);
            assert_eq!(orientation(&jpeg), Some(6));
            let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
            png.extend([0, 0, 0, 1]);
            png.extend_from_slice(b"tEXt.\0\0\0\0");
            png.extend((tiff.len() as u32).to_be_bytes());
            png.extend_from_slice(b"eXIf");
            png.extend_from_slice(&tiff);
            png.extend([0; 4]);
            assert_eq!(orientation(&png), Some(6));
        }
        assert_eq!(orientation(&[0xff, 0xd8, 0xff, 0xda, 0, 2]), None);
        assert_eq!(orientation(b"\x89PNG\r\n\x1a\n\0\0\0\0IEND\0\0\0\0"), None);
        assert_eq!(tiff_orientation(&exif(0, true)), None);
    }
}
