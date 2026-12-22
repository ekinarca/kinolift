//! Raw video over NUT, FFmpeg's native container, between Kinolift and
//! FFmpeg processes.
//!
//! A raw pipe carries pixels but no timestamps, and recovering timestamps
//! afterwards needs either a second muxing tool or a libav binding. NUT
//! carries every frame's exact presentation timestamp in the stream's own
//! time base, so:
//!
//! - the decoder runs `ffmpeg ... -c:v rawvideo -f nut pipe:1` and
//!   [`NutReader`] yields each frame with the timestamp FFmpeg decoded, which
//!   also makes seeking verifiable;
//! - the encoder runs `ffmpeg -f nut -i pipe:0 ...` and [`NutWriter`] hands
//!   it frames stamped with the source's own timestamps, so variable frame
//!   rate video keeps its timing exactly and FFmpeg muxes audio, subtitles
//!   and chapters against the same clock.
//!
//! Only what this transport needs is implemented: one or more streams,
//! version 3 and 4 headers, elision headers, info packets (skipped), and
//! syncpoints. Header checksums are verified on read and written per the
//! specification (CRC-32, polynomial 0x04C11DB7, MSB first, initial value 0,
//! stored big-endian).

use crate::probe::Rational;
use std::io::{self, Read, Write};

const ID_STRING: &[u8; 25] = b"nut/multimedia container\0";

const fn startcode(tail: u64, tag: u8) -> u64 {
    tail + ((((b'N' as u64) << 8) + tag as u64) << 48)
}
const MAIN_STARTCODE: u64 = startcode(0x7A56_1F5F_04AD, b'M');
const STREAM_STARTCODE: u64 = startcode(0x1140_5BF2_F9DB, b'S');
const SYNCPOINT_STARTCODE: u64 = startcode(0xE4AD_EECA_4569, b'K');
const INDEX_STARTCODE: u64 = startcode(0xDD67_2F23_E64E, b'X');
const INFO_STARTCODE: u64 = startcode(0xAB68_B596_BA78, b'I');

const FLAG_KEY: u64 = 1;
const FLAG_CODED_PTS: u64 = 8;
const FLAG_STREAM_ID: u64 = 16;
const FLAG_SIZE_MSB: u64 = 32;
const FLAG_CHECKSUM: u64 = 64;
const FLAG_RESERVED: u64 = 128;
const FLAG_SM_DATA: u64 = 256;
const FLAG_HEADER_IDX: u64 = 1024;
const FLAG_MATCH_TIME: u64 = 2048;
const FLAG_CODED: u64 = 4096;
const FLAG_INVALID: u64 = 8192;

const MAIN_FLAG_BROADCAST: u64 = 1;

/// Largest header packet accepted (headers are a few hundred bytes).
const MAX_HEADER_PACKET: u64 = 1 << 20;
/// Largest frame accepted: 16K × 16K × 4 channels × 2 bytes.
const MAX_FRAME_BYTES: u64 = 16_384 * 16_384 * 8;

/// `MKTAG('R','G','B',48)`: packed 16-bit little-endian RGB.
pub const FOURCC_RGB48LE: [u8; 4] = [b'R', b'G', b'B', 48];

// ---- CRC ---------------------------------------------------------------

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i: u32 = 0;
    while i < 256 {
        let mut c = i << 24;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 0x8000_0000 != 0 {
                (c << 1) ^ 0x04C1_1DB7
            } else {
                c << 1
            };
            bit += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

fn crc_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = (crc << 8) ^ CRC_TABLE[((crc >> 24) as u8 ^ b) as usize];
    }
    crc
}

// ---- errors ------------------------------------------------------------

/// Problems reading or writing a NUT stream.
#[derive(Debug, thiserror::Error)]
pub enum NutError {
    /// Underlying read or write failed.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// The stream is not NUT or is damaged.
    #[error("invalid NUT stream: {0}")]
    Invalid(String),
    /// A valid NUT feature this transport does not implement.
    #[error("unsupported NUT feature: {0}")]
    Unsupported(String),
    /// The caller passed something that cannot be written.
    #[error("{0}")]
    BadInput(String),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, NutError> {
    Err(NutError::Invalid(msg.into()))
}

// ---- variable-length integers -------------------------------------------

fn v_len(mut val: u64) -> usize {
    let mut n = 1;
    while val >= 0x80 {
        val >>= 7;
        n += 1;
    }
    n
}

fn put_v(out: &mut Vec<u8>, val: u64) {
    let n = v_len(val);
    for i in (1..n).rev() {
        #[allow(clippy::cast_possible_truncation, reason = "masked to 7 bits")]
        out.push(0x80 | ((val >> (7 * i)) & 0x7F) as u8);
    }
    #[allow(clippy::cast_possible_truncation, reason = "masked to 7 bits")]
    out.push((val & 0x7F) as u8);
}

fn put_s(out: &mut Vec<u8>, val: i64) {
    let mag = val.unsigned_abs();
    put_v(out, 2 * mag - u64::from(val > 0));
}

fn put_vb(out: &mut Vec<u8>, data: &[u8]) {
    put_v(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// A cursor over a fully read header packet.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn byte(&mut self) -> Result<u8, NutError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| NutError::Invalid("header packet ends early".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn v(&mut self) -> Result<u64, NutError> {
        let mut val: u64 = 0;
        for _ in 0..10 {
            let b = self.byte()?;
            val = (val << 7) | u64::from(b & 0x7F);
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
        invalid("variable-length integer is too long")
    }

    fn s(&mut self) -> Result<i64, NutError> {
        let v = self.v()?.wrapping_add(1);
        #[allow(
            clippy::cast_possible_wrap,
            reason = "half of a u64 always fits in i64"
        )]
        let half = (v >> 1) as i64;
        Ok(if v & 1 == 1 { -half } else { half })
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], NutError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| NutError::Invalid("header field runs past the packet".into()))?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn vb(&mut self) -> Result<&'a [u8], NutError> {
        let n = usize::try_from(self.v()?)
            .map_err(|_| NutError::Invalid("field length overflows".into()))?;
        self.bytes(n)
    }
}

// ---- shared types --------------------------------------------------------

/// What kind of data a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamClass {
    /// Video.
    Video,
    /// Audio.
    Audio,
    /// Subtitles.
    Subtitle,
    /// Anything else.
    Data,
}

/// A stream as described by its NUT stream header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    /// Stream class.
    pub class: StreamClass,
    /// Codec tag (`RGB0x30` for rgb48le raw video).
    pub fourcc: Vec<u8>,
    /// Time base of the stream's timestamps.
    pub time_base: Rational,
    /// Width in pixels (video only).
    pub width: u32,
    /// Height in pixels (video only).
    pub height: u32,
    /// Sample aspect ratio, if signalled (video only).
    pub sar: Option<Rational>,
    /// Nominal frame rate from the stream's info packet, if any.
    pub frame_rate: Option<Rational>,
    /// Codec-specific data (FFmpeg's extradata: parameter sets and the
    /// like), empty for raw video.
    pub codec_data: Vec<u8>,
}

/// A frame read from a NUT stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    /// Stream the frame belongs to.
    pub stream: usize,
    /// Presentation timestamp in the stream's time base.
    pub pts: i64,
    /// Whether the frame is a keyframe.
    pub key: bool,
    /// Payload size in bytes.
    pub size: usize,
}

// ---- writer --------------------------------------------------------------

/// Description of the single raw video stream a [`NutWriter`] produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawVideoStream {
    /// Codec tag of the raw pixel format.
    pub fourcc: [u8; 4],
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes in one frame (checked on every write).
    pub frame_bytes: usize,
    /// Time base of the timestamps passed to [`NutWriter::write_frame`].
    pub time_base: Rational,
    /// Sample aspect ratio to signal.
    pub sar: Option<Rational>,
    /// Nominal frame rate to signal (encoders use it for rate control only).
    pub frame_rate: Option<Rational>,
}

/// Writes raw video frames with explicit timestamps as a NUT stream.
///
/// Every frame is preceded by a syncpoint and carries a header checksum,
/// which keeps FFmpeg's demuxer happy with frames of any size and with
/// arbitrary timestamp gaps.
pub struct NutWriter<W: Write> {
    out: W,
    stream: RawVideoStream,
    last_pts: Option<i64>,
    frames: u64,
    scratch: Vec<u8>,
}

const WRITER_MSB_PTS_SHIFT: u64 = 7;
const WRITER_FRAME_CODE: u8 = 0;
const WRITER_FRAME_FLAGS: u64 = FLAG_KEY | FLAG_CODED_PTS | FLAG_SIZE_MSB | FLAG_CHECKSUM;
const WRITER_MAX_DISTANCE: u64 = 32_768;

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn reduced(r: Rational) -> Result<(u64, u64), NutError> {
    let (Ok(num), Ok(den)) = (u64::try_from(r.num), u64::try_from(r.den)) else {
        return Err(NutError::BadInput(format!(
            "time base {r} must be positive"
        )));
    };
    if num == 0 || den == 0 {
        return Err(NutError::BadInput(format!(
            "time base {r} must be positive"
        )));
    }
    let g = gcd(num, den);
    let (num, den) = (num / g, den / g);
    if num >= 1 << 31 || den >= 1 << 31 {
        return Err(NutError::BadInput(format!(
            "time base {r} is too fine for NUT"
        )));
    }
    Ok((num, den))
}

/// The closest fraction to `num/den` whose numerator and denominator are
/// both at most `max` (the continued-fraction method of FFmpeg's
/// `av_reduce`). Inputs must be positive.
pub(crate) fn best_fraction(num: u128, den: u128, max: u128) -> (u128, u128) {
    let g = {
        let (mut a, mut b) = (num, den);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (mut num, mut den) = (num / g, den / g);
    if num <= max && den <= max {
        return (num, den);
    }
    // Convergents a0 = 0/1 and a1 = 1/0, then x·a1 + a0 for each partial
    // quotient x until the next one would exceed `max`; then the best
    // semiconvergent if it beats the last convergent.
    let (mut a0, mut a1) = ((0u128, 1u128), (1u128, 0u128));
    while den != 0 {
        let x = num / den;
        let next_den = num - den * x;
        let a2 = (x * a1.0 + a0.0, x * a1.1 + a0.1);
        if a2.0 > max || a2.1 > max {
            let mut x = u128::MAX;
            if let Some(limit) = (max - a0.0).checked_div(a1.0) {
                x = limit;
            }
            if let Some(limit) = (max - a0.1).checked_div(a1.1) {
                x = x.min(limit);
            }
            if den * (2 * x * a1.1 + a0.1) > num * a1.1 {
                a1 = (x * a1.0 + a0.0, x * a1.1 + a0.1);
            }
            break;
        }
        a0 = a1;
        a1 = a2;
        num = den;
        den = next_den;
    }
    a1
}

/// The frame rate to announce in the stream info, in the form FFmpeg's NUT
/// demuxer reads back exactly: it parses `r_frame_rate` with
/// `sscanf("%d/%d")`, so both terms must fit in 32-bit signed integers (a
/// larger value wraps, turning 30 fps into a fraction of a frame per
/// second), and it discards rates of 1000 fps or more. An exact rate
/// measured over a long variable-rate timeline easily has ten-digit terms,
/// so those are replaced by the closest fraction that fits. `None` when
/// there is nothing sensible to announce.
fn announced_rate(rate: Rational) -> Option<Rational> {
    const MAX: u128 = i32::MAX as u128;
    let (Ok(num), Ok(den)) = (u128::try_from(rate.num), u128::try_from(rate.den)) else {
        return None;
    };
    if num == 0 || den == 0 {
        return None;
    }
    let (num, den) = best_fraction(num, den, MAX);
    if num == 0 || num >= 1000 * den {
        return None;
    }
    Some(Rational::new(
        i64::try_from(num).ok()?,
        i64::try_from(den).ok()?,
    ))
}

fn write_packet(out: &mut impl Write, code: u64, body: &[u8]) -> io::Result<()> {
    let forward = body.len() as u64 + 4;
    let mut head = Vec::with_capacity(20);
    head.extend_from_slice(&code.to_be_bytes());
    put_v(&mut head, forward);
    if forward > 4096 {
        let crc = crc_update(0, &head);
        head.extend_from_slice(&crc.to_be_bytes());
    }
    out.write_all(&head)?;
    out.write_all(body)?;
    out.write_all(&crc_update(0, body).to_be_bytes())
}

impl<W: Write> NutWriter<W> {
    /// Write the file headers for `stream` and return a writer for frames.
    ///
    /// # Errors
    ///
    /// Fails on an invalid stream description or a write error.
    pub fn new(mut out: W, stream: RawVideoStream) -> Result<Self, NutError> {
        let (tb_num, tb_den) = reduced(stream.time_base)?;
        if stream.width == 0 || stream.height == 0 || stream.frame_bytes == 0 {
            return Err(NutError::BadInput("frame size must be non-zero".into()));
        }
        out.write_all(ID_STRING)?;

        // Main header: version 3, one stream, one time base, and a frame
        // code table in which every code means "keyframe of stream 0 with
        // coded pts, coded size and a header checksum".
        let mut body = Vec::with_capacity(64);
        put_v(&mut body, 3); // version
        put_v(&mut body, 1); // stream_count
        put_v(&mut body, WRITER_MAX_DISTANCE);
        put_v(&mut body, 1); // time_base_count
        put_v(&mut body, tb_num);
        put_v(&mut body, tb_den);
        put_v(&mut body, WRITER_FRAME_FLAGS);
        put_v(&mut body, 6); // fields: pts_delta, mul, stream, size, reserved, count
        put_s(&mut body, 0); // pts_delta
        put_v(&mut body, 1); // size_mul
        put_v(&mut body, 0); // stream_id
        put_v(&mut body, 0); // size_lsb
        put_v(&mut body, 0); // reserved_count
        put_v(&mut body, 255); // count: every code except 'N'
        put_v(&mut body, 0); // header_count_minus1: no elision headers
        write_packet(&mut out, MAIN_STARTCODE, &body)?;

        // Stream header.
        body.clear();
        put_v(&mut body, 0); // stream_id
        put_v(&mut body, 0); // stream_class: video
        put_vb(&mut body, &stream.fourcc);
        put_v(&mut body, 0); // time_base_id
        put_v(&mut body, WRITER_MSB_PTS_SHIFT);
        put_v(&mut body, tb_den); // max_pts_distance (unused: frames carry checksums)
        put_v(&mut body, 0); // decode_delay
        put_v(&mut body, 0); // stream_flags
        put_vb(&mut body, &[]); // codec_specific_data
        put_v(&mut body, u64::from(stream.width));
        put_v(&mut body, u64::from(stream.height));
        if let Some((n, d)) = stream.sar.map(reduced).transpose()? {
            put_v(&mut body, n);
            put_v(&mut body, d);
        } else {
            put_v(&mut body, 0);
            put_v(&mut body, 0);
        }
        put_v(&mut body, 0); // colorspace_type: unknown
        write_packet(&mut out, STREAM_STARTCODE, &body)?;

        // Stream info: the nominal frame rate, which FFmpeg reads as
        // r_frame_rate instead of guessing from the first timestamps.
        if let Some(rate) = stream.frame_rate.and_then(announced_rate) {
            body.clear();
            put_v(&mut body, 1); // stream_id_plus1
            put_s(&mut body, 0); // chapter_id
            put_v(&mut body, 0); // timestamp_start
            put_v(&mut body, 0); // length
            put_v(&mut body, 1); // count
            put_vb(&mut body, b"r_frame_rate");
            put_s(&mut body, -1); // type: UTF-8 string
            put_vb(&mut body, format!("{}/{}", rate.num, rate.den).as_bytes());
            write_packet(&mut out, INFO_STARTCODE, &body)?;
        }

        Ok(Self {
            out,
            stream,
            last_pts: None,
            frames: 0,
            scratch: Vec::with_capacity(32),
        })
    }

    /// Write one frame with presentation timestamp `pts`.
    ///
    /// # Errors
    ///
    /// Fails if the frame has the wrong size, the timestamp is negative or
    /// not later than the previous one, or the write fails (for a pipe, the
    /// reader has gone away).
    pub fn write_frame(&mut self, pts: i64, data: &[u8]) -> Result<(), NutError> {
        if data.len() != self.stream.frame_bytes {
            return Err(NutError::BadInput(format!(
                "frame {} has {} bytes, expected {}",
                self.frames,
                data.len(),
                self.stream.frame_bytes
            )));
        }
        let Ok(upts) = u64::try_from(pts) else {
            return Err(NutError::BadInput(format!(
                "frame {} has negative timestamp {pts}; offset the timeline first",
                self.frames
            )));
        };
        if let Some(last) = self.last_pts
            && pts <= last
        {
            return Err(NutError::BadInput(format!(
                "frame {} timestamp {pts} is not after the previous {last}",
                self.frames
            )));
        }

        // Syncpoint carrying this frame's timestamp.
        let s = &mut self.scratch;
        s.clear();
        put_v(s, upts); // global_key_pts (time_base_count is 1)
        put_v(s, 0); // back_ptr_div16 (no index)
        let body = std::mem::take(s);
        write_packet(&mut self.out, SYNCPOINT_STARTCODE, &body)?;
        *s = body;

        // Frame header: code, full pts, size, checksum.
        s.clear();
        s.push(WRITER_FRAME_CODE);
        put_v(s, upts + (1 << WRITER_MSB_PTS_SHIFT));
        put_v(s, data.len() as u64);
        let crc = crc_update(0, s);
        s.extend_from_slice(&crc.to_be_bytes());
        self.out.write_all(s)?;
        self.out.write_all(data)?;

        self.last_pts = Some(pts);
        self.frames += 1;
        Ok(())
    }

    /// Frames written so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Flush and return the underlying writer. Dropping it closes a pipe,
    /// which tells FFmpeg the stream has ended.
    ///
    /// # Errors
    ///
    /// Fails if the final flush fails.
    pub fn finish(mut self) -> Result<W, NutError> {
        self.out.flush()?;
        Ok(self.out)
    }

    /// The underlying writer, without flushing it: for abandoning a stream
    /// whose reader may have stopped reading (a buffered writer still holds
    /// its unwritten bytes; `BufWriter::into_parts` discards them).
    pub fn into_inner(self) -> W {
        self.out
    }
}

// ---- reader --------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct FrameCode {
    flags: u64,
    stream_id: usize,
    size_mul: u64,
    size_lsb: u64,
    pts_delta: i64,
    reserved_count: u64,
    header_idx: usize,
}

#[derive(Debug, Clone)]
struct StreamState {
    info: StreamInfo,
    time_base_id: usize,
    msb_pts_shift: u32,
    last_pts: i64,
}

/// Reads frames and their timestamps from a NUT stream.
pub struct NutReader<R: Read> {
    input: R,
    time_bases: Vec<Rational>,
    frame_codes: Box<[FrameCode; 256]>,
    elision: Vec<Vec<u8>>,
    main_flags: u64,
    streams: Vec<StreamState>,
    pending_syncpoint: bool,
    frames: u64,
}

fn read_exact_or_eof(input: &mut impl Read, buf: &mut [u8]) -> Result<bool, NutError> {
    let mut filled = 0;
    while filled < buf.len() {
        match input.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => return invalid("stream ends in the middle of a header"),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(true)
}

/// Reads a frame header byte by byte while accumulating its checksum.
struct HeaderReader<'a, R: Read> {
    input: &'a mut R,
    crc: u32,
}

impl<R: Read> HeaderReader<'_, R> {
    fn byte(&mut self) -> Result<u8, NutError> {
        let mut b = [0u8];
        if !read_exact_or_eof(self.input, &mut b)? {
            return invalid("stream ends inside a frame header");
        }
        self.crc = crc_update(self.crc, &b);
        Ok(b[0])
    }

    fn v(&mut self) -> Result<u64, NutError> {
        let mut val: u64 = 0;
        for _ in 0..10 {
            let b = self.byte()?;
            val = (val << 7) | u64::from(b & 0x7F);
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
        invalid("variable-length integer is too long")
    }

    fn s(&mut self) -> Result<i64, NutError> {
        let v = self.v()?.wrapping_add(1);
        #[allow(
            clippy::cast_possible_wrap,
            reason = "half of a u64 always fits in i64"
        )]
        let half = (v >> 1) as i64;
        Ok(if v & 1 == 1 { -half } else { half })
    }
}

fn rescale_down(val: i64, from: Rational, to: Rational) -> i64 {
    // val * from / to, rounded toward negative infinity.
    let num = i128::from(val) * i128::from(from.num) * i128::from(to.den);
    let den = i128::from(from.den) * i128::from(to.num);
    let q = num.div_euclid(den);
    i64::try_from(q).unwrap_or(if q < 0 { i64::MIN } else { i64::MAX })
}

impl<R: Read> NutReader<R> {
    /// Read the file headers up to the first syncpoint.
    ///
    /// # Errors
    ///
    /// Fails if the input is not a NUT stream or its headers are damaged.
    pub fn new(mut input: R) -> Result<Self, NutError> {
        let mut id = [0u8; 25];
        if !read_exact_or_eof(&mut input, &mut id)? {
            return invalid("empty stream");
        }
        if &id != ID_STRING {
            return invalid("missing NUT file identifier");
        }
        let mut reader = Self {
            input,
            time_bases: Vec::new(),
            frame_codes: Box::new([FrameCode::default(); 256]),
            elision: vec![Vec::new()],
            main_flags: 0,
            streams: Vec::new(),
            pending_syncpoint: false,
            frames: 0,
        };
        let mut main_seen = false;
        let mut stream_count = 0;
        loop {
            let mut code = [0u8; 8];
            if !read_exact_or_eof(&mut reader.input, &mut code)? {
                return invalid("stream ends before the first frame");
            }
            match u64::from_be_bytes(code) {
                MAIN_STARTCODE if !main_seen => {
                    let body = reader.read_packet(MAIN_STARTCODE)?;
                    stream_count = reader.parse_main(&body)?;
                    main_seen = true;
                }
                STREAM_STARTCODE if main_seen => {
                    let body = reader.read_packet(STREAM_STARTCODE)?;
                    reader.parse_stream(&body, stream_count)?;
                }
                INFO_STARTCODE if main_seen => {
                    let body = reader.read_packet(INFO_STARTCODE)?;
                    reader.parse_info(&body);
                }
                SYNCPOINT_STARTCODE if main_seen => {
                    if reader.streams.len() != stream_count {
                        return invalid(format!(
                            "{} of {stream_count} stream headers before the first frame",
                            reader.streams.len()
                        ));
                    }
                    reader.pending_syncpoint = true;
                    return Ok(reader);
                }
                MAIN_STARTCODE | STREAM_STARTCODE | INDEX_STARTCODE | INFO_STARTCODE => {
                    let code = u64::from_be_bytes(code);
                    reader.read_packet(code)?;
                }
                other => return invalid(format!("unexpected startcode {other:#018x}")),
            }
        }
    }

    /// The streams declared in the headers.
    pub fn streams(&self) -> impl Iterator<Item = &StreamInfo> {
        self.streams.iter().map(|s| &s.info)
    }

    /// The first video stream and its index.
    pub fn video(&self) -> Option<(usize, &StreamInfo)> {
        self.streams
            .iter()
            .enumerate()
            .find(|(_, s)| s.info.class == StreamClass::Video)
            .map(|(i, s)| (i, &s.info))
    }

    /// Frames read so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Read a header packet body after its startcode, verifying both
    /// checksums. The returned body excludes the trailing checksum.
    fn read_packet(&mut self, code: u64) -> Result<Vec<u8>, NutError> {
        let mut crc = crc_update(0, &code.to_be_bytes());
        let mut hr = HeaderReader {
            input: &mut self.input,
            crc,
        };
        let forward = hr.v()?;
        crc = hr.crc;
        if forward > 4096 {
            let mut check = [0u8; 4];
            if !read_exact_or_eof(&mut self.input, &mut check)? {
                return invalid("stream ends inside a packet header");
            }
            if crc_update(crc, &check) != 0 {
                return invalid("packet header checksum mismatch");
            }
        }
        if !(4..=MAX_HEADER_PACKET).contains(&forward) {
            return invalid(format!("implausible header packet size {forward}"));
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "bounded by MAX_HEADER_PACKET just above"
        )]
        let mut body = vec![0u8; forward as usize];
        if !read_exact_or_eof(&mut self.input, &mut body)? {
            return invalid("stream ends inside a header packet");
        }
        if crc_update(0, &body) != 0 {
            return invalid(format!("checksum mismatch in packet {code:#018x}"));
        }
        body.truncate(body.len() - 4);
        Ok(body)
    }

    /// The 256-entry frame code table of the main header.
    fn parse_frame_codes(
        &mut self,
        c: &mut Cursor<'_>,
        stream_count: usize,
    ) -> Result<(), NutError> {
        let (mut pts, mut mul, mut stream, mut head_idx) = (0i64, 1u64, 0u64, 0u64);
        let mut i = 0usize;
        while i < 256 {
            let flags = c.v()?;
            let fields = c.v()?;
            if fields > 0 {
                pts = c.s()?;
            }
            if fields > 1 {
                mul = c.v()?;
            }
            if fields > 2 {
                stream = c.v()?;
            }
            let size = if fields > 3 { c.v()? } else { 0 };
            let reserved = if fields > 4 { c.v()? } else { 0 };
            let count = if fields > 5 {
                c.v()?
            } else {
                mul.checked_sub(size)
                    .ok_or_else(|| NutError::Invalid("frame code size exceeds multiplier".into()))?
            };
            if fields > 6 {
                c.s()?; // match_time_delta
            }
            if fields > 7 {
                head_idx = c.v()?;
            }
            for _ in 8..fields {
                c.v()?;
            }
            let limit = 256 - usize::from(i <= usize::from(b'N')) - i;
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            if count == 0 || count > limit {
                return invalid(format!("frame code count {count} at {i}"));
            }
            // Unused codes (FFmpeg marks 0 and 255 invalid) may carry a zero
            // multiplier; only the stream reference must be sound.
            if stream >= stream_count as u64 {
                return invalid("frame code refers to a missing stream");
            }
            let mut j = 0u64;
            let mut placed = 0;
            while placed < count {
                if i == usize::from(b'N') {
                    self.frame_codes[i].flags = FLAG_INVALID;
                    i += 1;
                    continue;
                }
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the stream id was checked against the stream count above"
                )]
                {
                    self.frame_codes[i] = FrameCode {
                        flags,
                        stream_id: stream as usize,
                        size_mul: mul,
                        size_lsb: size + j,
                        pts_delta: pts,
                        reserved_count: reserved,
                        header_idx: head_idx as usize,
                    };
                }
                i += 1;
                j += 1;
                placed += 1;
            }
        }
        self.frame_codes[usize::from(b'N')].flags = FLAG_INVALID;
        Ok(())
    }

    fn parse_main(&mut self, body: &[u8]) -> Result<usize, NutError> {
        let mut c = Cursor::new(body);
        let version = c.v()?;
        if !(2..=4).contains(&version) {
            return Err(NutError::Unsupported(format!("NUT version {version}")));
        }
        if version > 3 {
            c.v()?; // minor_version
        }
        let stream_count = usize::try_from(c.v()?).unwrap_or(usize::MAX);
        if stream_count == 0 || stream_count > 64 {
            return invalid(format!("stream count {stream_count}"));
        }
        c.v()?; // max_distance
        let tb_count = c.v()?;
        if tb_count == 0 || tb_count > 64 {
            return invalid(format!("time base count {tb_count}"));
        }
        for _ in 0..tb_count {
            let num = c.v()?;
            let den = c.v()?;
            if num == 0 || den == 0 || num >= 1 << 31 || den >= 1 << 31 {
                return invalid(format!("time base {num}/{den}"));
            }
            #[allow(
                clippy::cast_possible_wrap,
                reason = "both were checked to be below 2^31 above"
            )]
            self.time_bases.push(Rational::new(num as i64, den as i64));
        }

        self.parse_frame_codes(&mut c, stream_count)?;

        if c.pos < body.len() {
            let header_count = c.v()? + 1;
            if header_count > 128 {
                return invalid("too many elision headers");
            }
            for _ in 1..header_count {
                let h = c.vb()?;
                self.elision.push(h.to_vec());
            }
        }
        if version > 3 && c.pos < body.len() {
            self.main_flags = c.v()?;
        }
        Ok(stream_count)
    }

    fn parse_stream(&mut self, body: &[u8], stream_count: usize) -> Result<(), NutError> {
        let mut c = Cursor::new(body);
        let id = usize::try_from(c.v()?).unwrap_or(usize::MAX);
        if id != self.streams.len() || id >= stream_count {
            return invalid(format!("stream header {id} out of order"));
        }
        let class = match c.v()? {
            0 => StreamClass::Video,
            1 => StreamClass::Audio,
            2 => StreamClass::Subtitle,
            _ => StreamClass::Data,
        };
        let fourcc = c.vb()?.to_vec();
        let time_base_id = usize::try_from(c.v()?).unwrap_or(usize::MAX);
        let time_base = *self
            .time_bases
            .get(time_base_id)
            .ok_or_else(|| NutError::Invalid("stream refers to a missing time base".into()))?;
        let msb_pts_shift = u32::try_from(c.v()?).unwrap_or(u32::MAX);
        if msb_pts_shift >= 16 {
            return invalid("msb_pts_shift out of range");
        }
        c.v()?; // max_pts_distance
        c.v()?; // decode_delay
        c.v()?; // stream_flags
        let codec_data = c.vb()?.to_vec();
        let (mut width, mut height, mut sar) = (0, 0, None);
        if class == StreamClass::Video {
            width = u32::try_from(c.v()?).unwrap_or(0);
            height = u32::try_from(c.v()?).unwrap_or(0);
            let (n, d) = (c.v()?, c.v()?);
            if n > 0 && d > 0 {
                #[allow(clippy::cast_possible_wrap, reason = "u32 values always fit in i64")]
                {
                    sar = Some(Rational::new(n as i64, d as i64));
                }
            }
            c.v()?; // colorspace_type
        }
        self.streams.push(StreamState {
            info: StreamInfo {
                class,
                fourcc,
                time_base,
                width,
                height,
                sar,
                frame_rate: None,
                codec_data,
            },
            time_base_id,
            msb_pts_shift,
            last_pts: 0,
        });
        Ok(())
    }

    /// Pick up the frame rate from stream info packets; anything that does
    /// not parse is ignored (info packets are advisory).
    fn parse_info(&mut self, body: &[u8]) {
        let mut parse = || -> Result<(), NutError> {
            let mut c = Cursor::new(body);
            let stream_plus1 = usize::try_from(c.v()?).unwrap_or(0);
            c.s()?; // chapter_id
            c.v()?; // timestamp_start
            c.v()?; // length
            let count = c.v()?;
            for _ in 0..count.min(1024) {
                let name = c.vb()?;
                let kind = c.s()?;
                let value: Option<&[u8]> = match kind {
                    -1 => Some(c.vb()?),
                    -2 => {
                        c.vb()?; // type name
                        Some(c.vb()?)
                    }
                    -3 | -5 | -6 => {
                        c.s()?;
                        None
                    }
                    -4 => {
                        c.v()?;
                        None
                    }
                    k if k < -4 => {
                        c.v()?;
                        None
                    }
                    _ => None,
                };
                if name == b"r_frame_rate"
                    && stream_plus1 > 0
                    && let Some(v) = value
                    && let Some(r) = std::str::from_utf8(v).ok().and_then(Rational::parse)
                    && let Some(s) = self.streams.get_mut(stream_plus1 - 1)
                {
                    s.info.frame_rate = Some(r);
                }
            }
            Ok(())
        };
        let _ = parse();
    }

    fn syncpoint(&mut self) -> Result<(), NutError> {
        let body = self.read_packet(SYNCPOINT_STARTCODE)?;
        let mut c = Cursor::new(&body);
        let coded = c.v()?;
        c.v()?; // back_ptr_div16
        if self.main_flags & MAIN_FLAG_BROADCAST != 0 {
            c.v()?;
        }
        let count = self.time_bases.len() as u64;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the remainder is below the number of time bases, a usize"
        )]
        let tb = self.time_bases[(coded % count) as usize];
        let ts = i64::try_from(coded / count).unwrap_or(i64::MAX);
        for s in &mut self.streams {
            s.last_pts = rescale_down(ts, tb, s.info.time_base);
        }
        Ok(())
    }

    /// Read the next frame into `buf` (resized to the payload).
    /// Returns `None` at the end of the stream.
    ///
    /// # Errors
    ///
    /// Fails on damaged or truncated data.
    pub fn read_frame(&mut self, buf: &mut Vec<u8>) -> Result<Option<FrameMeta>, NutError> {
        loop {
            let code = if self.pending_syncpoint {
                self.pending_syncpoint = false;
                self.syncpoint()?;
                None
            } else {
                let mut b = [0u8];
                if !read_exact_or_eof(&mut self.input, &mut b)? {
                    return Ok(None);
                }
                Some(b[0])
            };
            let frame_code = match code {
                Some(b'N') => {
                    let mut rest = [0u8; 7];
                    if !read_exact_or_eof(&mut self.input, &mut rest)? {
                        return invalid("stream ends inside a startcode");
                    }
                    let mut full = [0u8; 8];
                    full[0] = b'N';
                    full[1..].copy_from_slice(&rest);
                    match u64::from_be_bytes(full) {
                        SYNCPOINT_STARTCODE => {
                            self.syncpoint()?;
                            continue;
                        }
                        c @ (MAIN_STARTCODE | STREAM_STARTCODE | INDEX_STARTCODE) => {
                            self.read_packet(c)?;
                            continue;
                        }
                        INFO_STARTCODE => {
                            let body = self.read_packet(INFO_STARTCODE)?;
                            self.parse_info(&body);
                            continue;
                        }
                        other => return invalid(format!("unexpected startcode {other:#018x}")),
                    }
                }
                Some(c) => c,
                None => {
                    // After a syncpoint, the next byte is a frame code.
                    let mut b = [0u8];
                    if !read_exact_or_eof(&mut self.input, &mut b)? {
                        return Ok(None);
                    }
                    if b[0] == b'N' {
                        return invalid("syncpoint not followed by a frame");
                    }
                    b[0]
                }
            };
            if let Some(meta) = self.frame(frame_code, buf)? {
                self.frames += 1;
                return Ok(Some(meta));
            }
        }
    }

    /// Read a frame's data (elided header first) into `buf`; returns its
    /// size.
    fn read_payload(
        &mut self,
        header_idx: usize,
        size: u64,
        buf: &mut Vec<u8>,
    ) -> Result<usize, NutError> {
        if size > MAX_FRAME_BYTES {
            return invalid(format!("implausible frame size {size}"));
        }
        let elided = self
            .elision
            .get(header_idx)
            .ok_or_else(|| NutError::Invalid(format!("missing elision header {header_idx}")))?;
        let total =
            usize::try_from(size).map_err(|_| NutError::Invalid(format!("frame size {size}")))?;
        let payload = total
            .checked_sub(elided.len())
            .ok_or_else(|| NutError::Invalid("frame smaller than its elided header".into()))?;
        buf.clear();
        buf.reserve(total);
        buf.extend_from_slice(elided);
        buf.resize(total, 0);
        let start = elided.len();
        if !read_exact_or_eof(&mut self.input, &mut buf[start..])? && payload > 0 {
            return invalid("stream ends inside frame data");
        }
        Ok(total)
    }

    fn frame(&mut self, code: u8, buf: &mut Vec<u8>) -> Result<Option<FrameMeta>, NutError> {
        let fc = self.frame_codes[usize::from(code)];
        let mut flags = fc.flags;
        if flags & FLAG_INVALID != 0 {
            return invalid(format!("invalid frame code {code}"));
        }
        let mut hr = HeaderReader {
            input: &mut self.input,
            crc: crc_update(0, &[code]),
        };
        if flags & FLAG_CODED != 0 {
            flags ^= hr.v()?;
        }
        let mut stream_id = fc.stream_id;
        if flags & FLAG_STREAM_ID != 0 {
            stream_id = usize::try_from(hr.v()?).unwrap_or(usize::MAX);
        }
        let stream = self
            .streams
            .get(stream_id)
            .ok_or_else(|| NutError::Invalid(format!("frame for missing stream {stream_id}")))?;
        let shift = stream.msb_pts_shift;
        let last = stream.last_pts;
        let pts = if flags & FLAG_CODED_PTS != 0 {
            full_pts(hr.v()?, shift, last)?
        } else {
            last + fc.pts_delta
        };
        let mut size = fc.size_lsb;
        if flags & FLAG_SIZE_MSB != 0 {
            size = hr
                .v()?
                .checked_mul(fc.size_mul)
                .and_then(|m| m.checked_add(size))
                .ok_or_else(|| NutError::Invalid("frame size overflows".into()))?;
        }
        if flags & FLAG_MATCH_TIME != 0 {
            hr.s()?;
        }
        let mut header_idx = fc.header_idx;
        if flags & FLAG_HEADER_IDX != 0 {
            header_idx = usize::try_from(hr.v()?).unwrap_or(usize::MAX);
        }
        let mut reserved = fc.reserved_count;
        if flags & FLAG_RESERVED != 0 {
            reserved = hr.v()?;
        }
        for _ in 0..reserved.min(256) {
            hr.v()?;
        }
        if flags & FLAG_CHECKSUM != 0 {
            let expected = hr.crc;
            let mut check = [0u8; 4];
            if !read_exact_or_eof(hr.input, &mut check)? {
                return invalid("stream ends inside a frame header");
            }
            if u32::from_be_bytes(check) != expected {
                return invalid(format!(
                    "frame header checksum mismatch at frame {}",
                    self.frames
                ));
            }
        }
        if flags & FLAG_SM_DATA != 0 {
            return Err(NutError::Unsupported("frame side data".into()));
        }
        if size > 4096 {
            header_idx = 0;
        }
        let total = self.read_payload(header_idx, size, buf)?;
        let stream = &mut self.streams[stream_id];
        stream.last_pts = pts;
        let _ = stream.time_base_id;
        Ok(Some(FrameMeta {
            stream: stream_id,
            pts,
            key: flags & FLAG_KEY != 0,
            size: total,
        }))
    }
}

/// Reconstruct a full timestamp from a coded one: values below
/// `1 << shift` are the low bits nearest the stream's last timestamp
/// (NUT's `lsb2full`), larger ones are absolute, offset by `1 << shift`.
fn full_pts(coded: u64, shift: u32, last: i64) -> Result<i64, NutError> {
    if coded < 1 << shift {
        let mask: i64 = (1 << shift) - 1;
        let delta = last - mask / 2;
        let lsb =
            i64::try_from(coded).map_err(|_| NutError::Invalid("timestamp overflows".into()))?;
        Ok(((lsb - delta) & mask) + delta)
    } else {
        i64::try_from(coded - (1 << shift))
            .map_err(|_| NutError::Invalid("timestamp overflows".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(w: u32, h: u32) -> RawVideoStream {
        RawVideoStream {
            fourcc: FOURCC_RGB48LE,
            width: w,
            height: h,
            frame_bytes: (w * h * 6) as usize,
            time_base: Rational::new(1, 15360),
            sar: Some(Rational::new(32, 27)),
            frame_rate: Some(Rational::new(30000, 1001)),
        }
    }

    #[test]
    fn crc_matches_reference() {
        // CRC-32 with poly 0x04C11DB7, init 0, no reflection, no xor-out:
        // "123456789" → 0x89A1897F (the CRC-32/MPEG-2 check value with a
        // zero initial register).
        assert_eq!(crc_update(0, b"123456789"), 0x89A1_897F);
        // Appending the big-endian CRC leaves a zero remainder.
        let mut data = b"kinolift".to_vec();
        let c = crc_update(0, &data);
        data.extend_from_slice(&c.to_be_bytes());
        assert_eq!(crc_update(0, &data), 0);
    }

    #[test]
    fn varints_round_trip() {
        for v in [
            0u64,
            1,
            127,
            128,
            255,
            16_383,
            16_384,
            u64::from(u32::MAX),
            u64::MAX >> 1,
        ] {
            let mut out = Vec::new();
            put_v(&mut out, v);
            assert_eq!(out.len(), v_len(v));
            assert_eq!(Cursor::new(&out).v().unwrap(), v);
        }
        for s in [0i64, 1, -1, 63, -64, 1_000_000, -1_000_000] {
            let mut out = Vec::new();
            put_s(&mut out, s);
            assert_eq!(Cursor::new(&out).s().unwrap(), s, "{s}");
        }
    }

    #[test]
    fn writer_reader_round_trip() {
        let info = stream(8, 4);
        let mut w = NutWriter::new(Vec::new(), info.clone()).unwrap();
        let pts = [0i64, 512, 1024, 2048, 2560, 1_000_000_000];
        for (i, &p) in pts.iter().enumerate() {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "test frames are numbered from a byte on purpose"
            )]
            let frame = vec![i as u8; info.frame_bytes];
            w.write_frame(p, &frame).unwrap();
        }
        let bytes = w.finish().unwrap();

        let mut r = NutReader::new(bytes.as_slice()).unwrap();
        let (idx, v) = r.video().unwrap();
        assert_eq!(idx, 0);
        assert_eq!((v.width, v.height), (8, 4));
        assert_eq!(v.time_base, Rational::new(1, 15360));
        assert_eq!(v.sar, Some(Rational::new(32, 27)));
        assert_eq!(v.frame_rate, Some(Rational::new(30000, 1001)));
        assert_eq!(v.fourcc, FOURCC_RGB48LE.to_vec());
        let mut buf = Vec::new();
        for (i, &p) in pts.iter().enumerate() {
            let m = r.read_frame(&mut buf).unwrap().unwrap();
            assert_eq!(m.pts, p);
            assert!(m.key);
            assert_eq!(buf.len(), info.frame_bytes);
            assert!(buf.iter().all(|&b| usize::from(b) == i));
        }
        assert!(r.read_frame(&mut buf).unwrap().is_none());
    }

    #[test]
    fn announced_rates_fit_what_ffmpeg_reads() {
        let r = Rational::new;
        // Ordinary rates are kept exactly, reduced.
        assert_eq!(announced_rate(r(30000, 1001)), Some(r(30000, 1001)));
        assert_eq!(announced_rate(r(50, 2)), Some(r(25, 1)));
        // Exact averages of long VFR timelines have ten-digit terms that
        // would wrap in a 32-bit sscanf: the closest fitting fraction.
        for (num, den) in [(4_319_910_000, 144_369_283), (4_294_967_297, 143_165_577)] {
            let got = announced_rate(r(num, den)).unwrap();
            assert!(got.num <= i64::from(i32::MAX) && got.den <= i64::from(i32::MAX));
            #[allow(clippy::cast_precision_loss, reason = "small test values")]
            let exact = num as f64 / den as f64;
            assert!((got.as_f64() - exact).abs() < 1e-12 * exact, "{got}");
        }
        // Rates FFmpeg would discard, and nonsense, are not announced.
        assert_eq!(announced_rate(r(1000, 1)), None);
        assert_eq!(announced_rate(r(0, 1)), None);
        assert_eq!(announced_rate(r(-30, 1)), None);
        assert_eq!(announced_rate(r(30, 0)), None);
        // A rate far below one frame per second keeps working.
        assert_eq!(announced_rate(r(1, 3600)), Some(r(1, 3600)));
        // Best approximation, as FFmpeg's av_reduce finds it.
        assert_eq!(
            best_fraction(314_159_265_358, 100_000_000_000, 1000),
            (355, 113)
        );
        assert_eq!(best_fraction(3, 1, 2), (2, 1));
    }

    #[test]
    fn into_inner_does_not_flush() {
        let info = stream(2, 2);
        let mut w = NutWriter::new(
            io::BufWriter::with_capacity(1 << 16, Vec::new()),
            info.clone(),
        )
        .unwrap();
        w.write_frame(0, &vec![0u8; info.frame_bytes]).unwrap();
        let (inner, buffered) = w.into_inner().into_parts();
        assert!(inner.is_empty());
        assert!(!buffered.unwrap().is_empty());
    }

    #[test]
    fn writer_rejects_bad_frames() {
        let info = stream(2, 2);
        let mut w = NutWriter::new(Vec::new(), info.clone()).unwrap();
        let frame = vec![0u8; info.frame_bytes];
        assert!(w.write_frame(-1, &frame).is_err());
        w.write_frame(10, &frame).unwrap();
        assert!(w.write_frame(10, &frame).is_err());
        assert!(w.write_frame(11, &frame[1..]).is_err());
    }

    #[test]
    fn reader_detects_corruption() {
        let info = stream(4, 4);
        let mut w = NutWriter::new(Vec::new(), info.clone()).unwrap();
        w.write_frame(0, &vec![7u8; info.frame_bytes]).unwrap();
        let bytes = w.finish().unwrap();
        // Flip a byte inside the main header body.
        let mut bad = bytes.clone();
        bad[ID_STRING.len() + 10] ^= 0x40;
        assert!(NutReader::new(bad.as_slice()).is_err());
        // Truncate in the middle of the frame data.
        let cut = &bytes[..bytes.len() - 5];
        let mut r = NutReader::new(cut).unwrap();
        assert!(r.read_frame(&mut Vec::new()).is_err());
    }
}
