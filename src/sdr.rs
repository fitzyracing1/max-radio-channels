//! IQ sample sources: raw SDR capture files and synthetic sky signals.
//!
//! Supported raw formats (interleaved I, Q):
//! - `u8`: RTL-SDR / RTL-SDR Blog V4 default, offset binary, (x - 127.5) / 127.5
//! - `i8`: signed 8-bit, x / 128
//! - `f32`: little-endian 32-bit float

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqFormat {
    U8,
    I8,
    F32,
}

impl IqFormat {
    pub fn parse(s: &str) -> Option<IqFormat> {
        match s.to_ascii_lowercase().as_str() {
            "u8" | "rtlsdr" | "rtl" | "cu8" => Some(IqFormat::U8),
            "i8" | "s8" | "cs8" => Some(IqFormat::I8),
            "f32" | "cf32" | "float" => Some(IqFormat::F32),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            IqFormat::U8 => "u8",
            IqFormat::I8 => "i8",
            IqFormat::F32 => "f32",
        }
    }

    pub fn bytes_per_sample(&self) -> usize {
        match self {
            IqFormat::U8 | IqFormat::I8 => 2,
            IqFormat::F32 => 8,
        }
    }
}

/// Decode interleaved IQ bytes into normalized complex samples.
/// Trailing partial samples are ignored.
pub fn decode_iq(bytes: &[u8], fmt: IqFormat) -> (Vec<f64>, Vec<f64>) {
    let n = bytes.len() / fmt.bytes_per_sample();
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    match fmt {
        IqFormat::U8 => {
            for i in 0..n {
                re.push((bytes[2 * i] as f64 - 127.5) / 127.5);
                im.push((bytes[2 * i + 1] as f64 - 127.5) / 127.5);
            }
        }
        IqFormat::I8 => {
            for i in 0..n {
                re.push(bytes[2 * i] as i8 as f64 / 128.0);
                im.push(bytes[2 * i + 1] as i8 as f64 / 128.0);
            }
        }
        IqFormat::F32 => {
            for i in 0..n {
                let a = i * 8;
                re.push(f32::from_le_bytes([bytes[a], bytes[a + 1], bytes[a + 2], bytes[a + 3]]) as f64);
                im.push(f32::from_le_bytes([bytes[a + 4], bytes[a + 5], bytes[a + 6], bytes[a + 7]]) as f64);
            }
        }
    }
    (re, im)
}

/// Encode normalized samples as RTL-SDR u8 IQ (for tests and sample files).
pub fn encode_u8(re: &[f64], im: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(re.len() * 2);
    for i in 0..re.len() {
        out.push((re[i] * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8);
        out.push((im[i] * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8);
    }
    out
}

/// Radio-astronomy band preset.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub name: &'static str,
    pub description: &'static str,
    /// Tuner / band centre frequency, Hz.
    pub center_hz: f64,
    /// Complex sample rate, Hz.
    pub sample_rate_hz: f64,
    pub format: IqFormat,
}

pub const PRESETS: &[Preset] = &[
    Preset {
        name: "hi21",
        description: "Neutral hydrogen 21 cm line (1420.405751 MHz), 2.4 MS/s",
        center_hz: 1_420_405_751.0,
        sample_rate_hz: 2_400_000.0,
        format: IqFormat::U8,
    },
    Preset {
        name: "oh",
        description: "OH maser main line (1665.402 MHz), 2.4 MS/s",
        center_hz: 1_665_402_000.0,
        sample_rate_hz: 2_400_000.0,
        format: IqFormat::U8,
    },
    Preset {
        name: "pulsar-b0329+54",
        description: "Pulsar B0329+54 L-band observation (centred 1400 MHz), 2.4 MS/s",
        center_hz: 1_400_000_000.0,
        sample_rate_hz: 2_400_000.0,
        format: IqFormat::U8,
    },
    Preset {
        name: "seti-l",
        description: "SETI narrowband search, L-band (centred 1420 MHz), 2.4 MS/s",
        center_hz: 1_420_000_000.0,
        sample_rate_hz: 2_400_000.0,
        format: IqFormat::U8,
    },
    Preset {
        name: "rtlsdr-v4",
        description: "RTL-SDR Blog V4 raw capture, 2.4 MS/s, unsigned 8-bit IQ",
        center_hz: 100_000_000.0,
        sample_rate_hz: 2_400_000.0,
        format: IqFormat::U8,
    },
    Preset {
        name: "wideband-100m",
        description: "Wideband 100 MHz spectrometer (L-band, centred 1420.405751 MHz), f32 IQ",
        center_hz: 1_420_405_751.0,
        sample_rate_hz: 100_000_000.0,
        format: IqFormat::F32,
    },
];

pub fn preset(name: &str) -> Option<Preset> {
    PRESETS.iter().copied().find(|p| p.name.eq_ignore_ascii_case(name))
}

/// Deterministic xorshift64* generator.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15 | 1)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Approximately standard normal (sum of 4 uniforms, variance 1/3).
    #[inline]
    pub fn gaussian(&mut self) -> f64 {
        let s = self.uniform() + self.uniform() + self.uniform() + self.uniform() - 2.0;
        s * 3f64.sqrt()
    }
}

/// A synthetic narrowband signal.
#[derive(Clone, Copy, Debug)]
pub struct Tone {
    /// Frequency offset from band centre at sample 0, in cycles per sample.
    pub freq: f64,
    /// Drift rate, cycles per sample per sample.
    pub drift: f64,
    pub amplitude: f64,
    pub phase: f64,
}

impl Tone {
    pub fn cw(freq: f64, amplitude: f64) -> Tone {
        Tone { freq, drift: 0.0, amplitude, phase: 0.0 }
    }
}

/// A broad spectral line (sum of closely spaced tones is not needed; a
/// Gaussian-shaped line is synthesized as band-limited noise in the caller).
#[derive(Clone, Debug, Default)]
pub struct SkySignal {
    pub tones: Vec<Tone>,
    pub noise_sigma: f64,
    pub seed: u64,
}

/// Generate `n` complex samples starting at absolute sample index `start`.
pub fn synthesize(sig: &SkySignal, start: u64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    if sig.noise_sigma > 0.0 {
        // Noise keyed by absolute sample index, independent of block splitting.
        for i in 0..n {
            let s = start + i as u64;
            let mut rng = Rng::new(sig.seed ^ s.wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(0x632B_E59B_D9B4_E019));
            re[i] = sig.noise_sigma * rng.gaussian();
            im[i] = sig.noise_sigma * rng.gaussian();
        }
    }
    for t in &sig.tones {
        for i in 0..n {
            let s = (start + i as u64) as f64;
            // Drift is measured from the start of this block, so a drifted tone
            // begins each spectrometer frame at its nominal frequency.
            let local = i as f64;
            let ph = 2.0 * PI * (t.freq * s + 0.5 * t.drift * local * local) + t.phase;
            let (sn, cs) = ph.sin_cos();
            re[i] += t.amplitude * cs;
            im[i] += t.amplitude * sn;
        }
    }
    (re, im)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rtlsdr_u8() {
        let bytes = [0u8, 255, 127, 128, 255, 0];
        let (re, im) = decode_iq(&bytes, IqFormat::U8);
        assert_eq!(re.len(), 3);
        assert!((re[0] + 1.0).abs() < 1e-12);
        assert!((im[0] - 1.0).abs() < 1e-12);
        assert!((re[1] + 0.5 / 127.5).abs() < 1e-12);
        assert!((im[1] - 0.5 / 127.5).abs() < 1e-12);
        assert!((re[2] - 1.0).abs() < 1e-12);
        assert!((im[2] + 1.0).abs() < 1e-12);
        // trailing partial sample ignored
        let (re2, _) = decode_iq(&[10u8, 20, 30], IqFormat::U8);
        assert_eq!(re2.len(), 1);
    }

    #[test]
    fn parse_i8_and_f32() {
        let (re, im) = decode_iq(&[0x80, 0x7f], IqFormat::I8);
        assert!((re[0] + 1.0).abs() < 1e-12);
        assert!((im[0] - 127.0 / 128.0).abs() < 1e-12);
        let mut b = Vec::new();
        b.extend_from_slice(&0.25f32.to_le_bytes());
        b.extend_from_slice(&(-0.5f32).to_le_bytes());
        let (re, im) = decode_iq(&b, IqFormat::F32);
        assert_eq!(re[0], 0.25);
        assert_eq!(im[0], -0.5);
        assert_eq!(IqFormat::parse("rtlsdr"), Some(IqFormat::U8));
    }

    #[test]
    fn u8_roundtrip_tone() {
        let sig = SkySignal { tones: vec![Tone::cw(0.1, 0.5)], noise_sigma: 0.0, seed: 1 };
        let (re, im) = synthesize(&sig, 0, 64);
        let bytes = encode_u8(&re, &im);
        let (dr, di) = decode_iq(&bytes, IqFormat::U8);
        for i in 0..64 {
            assert!((dr[i] - re[i]).abs() < 1.0 / 127.5);
            assert!((di[i] - im[i]).abs() < 1.0 / 127.5);
        }
    }

    #[test]
    fn synthesis_is_block_order_independent() {
        let sig = SkySignal { tones: vec![Tone::cw(0.01, 0.2)], noise_sigma: 0.1, seed: 9 };
        let (a_re, _) = synthesize(&sig, 0, 200);
        let (b_re, _) = synthesize(&sig, 100, 100);
        assert_eq!(&a_re[100..], &b_re[..]);
    }

    #[test]
    fn presets_present() {
        assert_eq!(preset("hi21").unwrap().center_hz, 1_420_405_751.0);
        assert_eq!(preset("oh").unwrap().center_hz, 1_665_402_000.0);
        assert!(preset("pulsar-b0329+54").is_some());
        assert!(preset("seti-l").is_some());
        assert_eq!(preset("rtlsdr-v4").unwrap().sample_rate_hz, 2_400_000.0);
    }
}
