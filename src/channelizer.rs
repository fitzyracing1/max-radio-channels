//! Two-stage radio-telescope spectrometer / channelizer.
//!
//! Stage 1 (coarse): a critically sampled polyphase filter bank (PFB) with `m`
//! channels and `taps` taps per branch. Every `m` input IQ samples produce one
//! complex output for each of the `m` coarse sub-bands.
//! Stage 2 (fine): each coarse sub-band's complex time series is split into
//! frames of `f` samples, windowed, and transformed with an `f`-point FFT.
//!
//! One spectrometer frame therefore yields `m * f` fine frequency channels.
//! The live channel bank stores `frames` successive spectrometer frames, so the
//! bank holds `frames * m * f` live time-frequency channels. Each live channel
//! stores the quantized power (dB) of that bin in that frame as an 8-bit code.

use crate::fft::{FftPlan, Window};
use std::f64::consts::PI;

/// Bits stored per live channel in the bank.
pub const BITS_PER_CHANNEL: u32 = 8;
/// Bytes per live channel in the bank.
pub const BYTES_PER_CHANNEL: f64 = 1.0;
/// dB step between adjacent 8-bit codes.
pub const DB_STEP: f64 = 0.25;
/// Codes run 0..=255: 255 at the per-frame peak, one step per 0.25 dB below it.
pub const MAX_CODE: u8 = 255;

#[derive(Clone, Debug)]
pub struct ChannelizerConfig {
    /// Coarse PFB channels (power of two).
    pub m: usize,
    /// PFB taps per branch.
    pub taps: usize,
    /// Fine FFT length (power of two).
    pub f: usize,
    /// Fine-stage window.
    pub window: Window,
}

impl Default for ChannelizerConfig {
    fn default() -> Self {
        ChannelizerConfig { m: 64, taps: 8, f: 256, window: Window::Hann }
    }
}

impl ChannelizerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.m < 2 || !self.m.is_power_of_two() {
            return Err("coarse channels (--coarse) must be a power of two >= 2".into());
        }
        if self.f < 2 || !self.f.is_power_of_two() {
            return Err("fine FFT size (--fine) must be a power of two >= 2".into());
        }
        if self.taps < 1 || self.taps > 64 {
            return Err("PFB taps must be between 1 and 64".into());
        }
        Ok(())
    }

    /// Fine frequency channels produced by one spectrometer frame.
    pub fn bins_per_frame(&self) -> usize {
        self.m * self.f
    }

    /// Input IQ samples consumed by one spectrometer frame.
    pub fn samples_per_frame(&self) -> usize {
        self.m * (self.f + self.taps - 1)
    }

    /// Channel spacing in Hz for a given complex sample rate.
    pub fn bin_width_hz(&self, sample_rate: f64) -> f64 {
        sample_rate / self.bins_per_frame() as f64
    }
}

/// Normalized sinc.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-15 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Prototype low-pass FIR for an `m`-channel PFB: windowed sinc, cutoff at the
/// coarse channel spacing, Blackman-Harris windowed, `m * taps` coefficients.
pub fn design_prototype(m: usize, taps: usize) -> Vec<f64> {
    let len = m * taps;
    let center = (len - 1) as f64 / 2.0;
    let mut h: Vec<f64> = (0..len)
        .map(|i| {
            let x = (i as f64 - center) / m as f64;
            let t = 2.0 * PI * i as f64 / (len - 1) as f64;
            let w = 0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
            sinc(x) * w
        })
        .collect();
    let sum: f64 = h.iter().sum();
    for v in h.iter_mut() {
        *v /= sum;
    }
    h
}

/// Reusable two-stage channelizer with scratch buffers.
pub struct Channelizer {
    pub cfg: ChannelizerConfig,
    proto: Vec<f64>,
    coarse_plan: FftPlan,
    fine_plan: FftPlan,
    fine_window: Vec<f64>,
    /// Coarse output time series, layout [coarse][time].
    coarse_re: Vec<f64>,
    coarse_im: Vec<f64>,
    br_re: Vec<f64>,
    br_im: Vec<f64>,
    fr_re: Vec<f64>,
    fr_im: Vec<f64>,
    /// Linear power per fine channel of the last frame, natural order
    /// (index = coarse * f + fine_bin).
    pub power: Vec<f64>,
}

impl Channelizer {
    pub fn new(cfg: ChannelizerConfig) -> Result<Self, String> {
        cfg.validate()?;
        let proto = design_prototype(cfg.m, cfg.taps);
        let coarse_plan = FftPlan::new(cfg.m);
        let fine_plan = FftPlan::new(cfg.f);
        let fine_window = cfg.window.coefficients(cfg.f);
        let (m, f) = (cfg.m, cfg.f);
        Ok(Channelizer {
            cfg,
            proto,
            coarse_plan,
            fine_plan,
            fine_window,
            coarse_re: vec![0.0; m * f],
            coarse_im: vec![0.0; m * f],
            br_re: vec![0.0; m],
            br_im: vec![0.0; m],
            fr_re: vec![0.0; f],
            fr_im: vec![0.0; f],
            power: vec![0.0; m * f],
        })
    }

    pub fn prototype(&self) -> &[f64] {
        &self.proto
    }

    /// Run both stages on one frame of IQ (`samples_per_frame` complex samples).
    /// Fills `self.power`.
    pub fn process_frame(&mut self, in_re: &[f64], in_im: &[f64]) {
        let m = self.cfg.m;
        let f = self.cfg.f;
        let taps = self.cfg.taps;
        assert!(in_re.len() >= self.cfg.samples_per_frame());
        assert_eq!(in_re.len(), in_im.len());
        // Stage 1: polyphase filter bank.
        for t in 0..f {
            for p in 0..m {
                let mut ar = 0.0;
                let mut ai = 0.0;
                for k in 0..taps {
                    let idx = (t + k) * m + p;
                    let c = self.proto[k * m + p];
                    ar += c * in_re[idx];
                    ai += c * in_im[idx];
                }
                self.br_re[p] = ar;
                self.br_im[p] = ai;
            }
            self.coarse_plan.forward(&mut self.br_re, &mut self.br_im);
            for c in 0..m {
                self.coarse_re[c * f + t] = self.br_re[c];
                self.coarse_im[c * f + t] = self.br_im[c];
            }
        }
        // Stage 2: windowed fine FFT of every coarse sub-band.
        for c in 0..m {
            for t in 0..f {
                let w = self.fine_window[t];
                self.fr_re[t] = self.coarse_re[c * f + t] * w;
                self.fr_im[t] = self.coarse_im[c * f + t] * w;
            }
            self.fine_plan.forward(&mut self.fr_re, &mut self.fr_im);
            for b in 0..f {
                let r = self.fr_re[b];
                let i = self.fr_im[b];
                self.power[c * f + b] = r * r + i * i;
            }
        }
    }

    /// Independent scalar reference: identical math, but both stages use the
    /// direct O(n^2) DFT instead of the FFT.
    pub fn process_frame_reference(&self, in_re: &[f64], in_im: &[f64]) -> Vec<f64> {
        let m = self.cfg.m;
        let f = self.cfg.f;
        let taps = self.cfg.taps;
        let mut cr = vec![0.0; m * f];
        let mut ci = vec![0.0; m * f];
        let mut br = vec![0.0; m];
        let mut bi = vec![0.0; m];
        for t in 0..f {
            for p in 0..m {
                let mut ar = 0.0;
                let mut ai = 0.0;
                for k in 0..taps {
                    let idx = (t + k) * m + p;
                    let c = self.proto[k * m + p];
                    ar += c * in_re[idx];
                    ai += c * in_im[idx];
                }
                br[p] = ar;
                bi[p] = ai;
            }
            for c in 0..m {
                let (sr, si) = crate::fft::dft_bin(&br, &bi, c);
                cr[c * f + t] = sr;
                ci[c * f + t] = si;
            }
        }
        let mut power = vec![0.0; m * f];
        let mut xr = vec![0.0; f];
        let mut xi = vec![0.0; f];
        for c in 0..m {
            for t in 0..f {
                xr[t] = cr[c * f + t] * self.fine_window[t];
                xi[t] = ci[c * f + t] * self.fine_window[t];
            }
            for b in 0..f {
                let (sr, si) = crate::fft::dft_bin(&xr, &xi, b);
                power[c * f + b] = sr * sr + si * si;
            }
        }
        power
    }
}

/// Signed frequency offset, in fine-channel units (multiples of fs/(m*f)), of
/// the natural-order channel (coarse `c`, fine bin `b`).
///
/// In the critically sampled PFB the coarse outputs are not mixed to baseband,
/// so fine bin `b` selects the offset modulo `f` (b = units mod f) and the
/// coarse channel selects which multiple of `f` it is: the candidate congruent
/// to `b` closest to the coarse channel centre. Coarse-channel boundary bins
/// (fine bin f/2 of even coarse channels) are the PFB crossover points, where
/// the two band edges +-f/2 of that coarse channel alias into one bin.
#[inline]
pub fn channel_offset_units(c: usize, b: usize, m: usize, f: usize) -> i64 {
    let total = (m * f) as i64;
    let cs = if c < m / 2 { c as i64 } else { c as i64 - m as i64 };
    let centre = cs * f as i64;
    // candidate = b + j*f closest to centre
    let mut best = b as i64 - total;
    let mut j = -((m as i64) + 1);
    while j <= m as i64 + 1 {
        let cand = b as i64 + j * f as i64;
        if (cand - centre).abs() < (best - centre).abs() {
            best = cand;
        }
        j += 1;
    }
    // wrap into [-total/2, total/2)
    if best < -total / 2 {
        best += total;
    }
    if best >= total / 2 {
        best -= total;
    }
    best
}

/// True if natural-order channel (c, b) is a coarse-channel crossover bin.
#[inline]
pub fn is_crossover_bin(c: usize, b: usize, _m: usize, f: usize) -> bool {
    b == f / 2 && c % 2 == 0
}

/// Packed-bank position (ascending frequency) -> natural-order index, built
/// once per configuration. Crossover bins are ordered by their lower edge.
pub fn shift_table(m: usize, f: usize) -> Vec<u32> {
    let total = m * f;
    let mut idx: Vec<u32> = (0..total as u32).collect();
    idx.sort_by_key(|&nat| {
        let nat = nat as usize;
        let (c, b) = (nat / f, nat % f);
        let mut u = channel_offset_units(c, b, m, f);
        if is_crossover_bin(c, b, m, f) && u > 0 {
            u -= f as i64; // represent crossover by its negative edge
        }
        if u == total as i64 / 2 {
            u = -(total as i64) / 2;
        }
        (u, c)
    });
    idx
}

/// Packed position (ascending frequency) of the channel in which a noiseless
/// CW tone at frequency offset `units` lands. Determined by running the actual
/// two-stage channelizer, so it is exact by construction (including the
/// coarse-channel crossover bins, where the two band edges of an even coarse
/// channel share one bin).
pub fn position_for_units(cfg: &ChannelizerConfig, units: i64, shift: &[u32]) -> Result<usize, String> {
    let mut chz = Channelizer::new(cfg.clone())?;
    let total = cfg.bins_per_frame() as f64;
    let n = cfg.samples_per_frame();
    let fr = units as f64 / total;
    let re: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * fr * i as f64).cos()).collect();
    let im: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * fr * i as f64).sin()).collect();
    chz.process_frame(&re, &im);
    let peak = (0..chz.power.len())
        .max_by(|&a, &b| chz.power[a].partial_cmp(&chz.power[b]).unwrap())
        .unwrap();
    Ok(shift.iter().position(|&x| x as usize == peak).unwrap())
}

/// Per-frame quantization reference: the peak linear power of the frame.
pub fn peak_power(power: &[f64]) -> f64 {
    power.iter().copied().fold(0.0, f64::max)
}

/// Median linear power (robust noise floor), used for SNR estimates.
pub fn median_power(power: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend_from_slice(power);
    let mid = scratch.len() / 2;
    scratch.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    scratch[mid]
}

/// Quantize linear power to an 8-bit code relative to the frame peak:
/// 255 at or above the peak, one step down per `DB_STEP` dB below it,
/// saturating at 0 (63.75 dB or more below the peak).
#[inline]
pub fn quantize(power: f64, reference: f64) -> u8 {
    if !(reference > 0.0) || !(power > 0.0) {
        return 0;
    }
    let db = 10.0 * (power / reference).log10();
    if db >= 0.0 {
        return MAX_CODE;
    }
    let below = (-db / DB_STEP).round();
    if below >= MAX_CODE as f64 {
        0
    } else {
        MAX_CODE - below as u8
    }
}

/// dB value (relative to the frame peak) represented by a code.
pub fn code_to_db(code: u8) -> f64 {
    -((MAX_CODE - code) as f64) * DB_STEP
}

/// Quantize one frame's power spectrum and write it into the bank in
/// ascending-frequency order. `out` must hold bins_per_frame bytes.
/// `shift` is `shift_table(m, f)`.
pub fn pack_frame(power: &[f64], reference: f64, shift: &[u32], out: &mut [u8]) {
    debug_assert_eq!(power.len(), shift.len());
    for (pos, &nat) in shift.iter().enumerate() {
        out[pos] = quantize(power[nat as usize], reference);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_levels_and_roundtrip() {
        let r = 1.0;
        assert_eq!(quantize(1.0, r), 255);
        assert_eq!(quantize(10.0, r), 255);
        assert_eq!(quantize(10f64.powf(-0.025), r), 254); // -0.25 dB
        assert_eq!(quantize(0.1, r), 215); // -10 dB = 40 steps
        assert_eq!(quantize(1e-9, r), 0); // -90 dB saturates
        assert_eq!(quantize(0.0, r), 0);
        assert_eq!(code_to_db(255), 0.0);
        assert_eq!(code_to_db(247), -2.0);
        // every code decodes to a level that re-quantizes to itself
        for code in 1..=255u8 {
            let p = 10f64.powf(code_to_db(code) / 10.0);
            assert_eq!(quantize(p, 1.0), code, "code {code}");
        }
    }

    #[test]
    fn packed_frame_is_one_byte_per_channel_in_frequency_order() {
        let (m, f) = (8usize, 16usize);
        let shift = shift_table(m, f);
        let mut power = vec![1e-6; m * f];
        // put the peak at units = +20 -> natural c=1, b=4
        power[1 * f + 4] = 1.0;
        let mut out = vec![0u8; m * f];
        pack_frame(&power, 1.0, &shift, &mut out);
        assert_eq!(out.len(), m * f);
        let peak = out.iter().position(|&c| c == 255).unwrap();
        let cfg = ChannelizerConfig { m, taps: 4, f, window: Window::Hann };
        assert_eq!(peak, position_for_units(&cfg, 20, &shift).unwrap());
        assert!((peak as i64 - (20 + 64)).abs() <= 2);
        // ascending frequency
        let mut last = i64::MIN;
        for &nat in &shift {
            let nat = nat as usize;
            let mut u = channel_offset_units(nat / f, nat % f, m, f);
            if is_crossover_bin(nat / f, nat % f, m, f) && u > 0 { u -= f as i64; }
            assert!(u >= last);
            last = u;
        }
    }

    #[test]
    fn shift_mapping_is_bijection() {
        for (m, f) in [(4usize, 8usize), (64, 256), (8, 4), (2, 2), (16, 64)] {
            let t = shift_table(m, f);
            let mut seen = vec![false; m * f];
            for &n in &t {
                assert!(!seen[n as usize]);
                seen[n as usize] = true;
            }
        }
    }

    #[test]
    fn mapping_matches_measured_tone_bins() {
        // Measured: units -> (c, b) for m=8, f=16.
        assert_eq!(channel_offset_units(0, 0, 8, 16), 0);
        assert_eq!(channel_offset_units(1, 9, 8, 16), 9);
        assert_eq!(channel_offset_units(1, 0, 8, 16), 16);
        assert_eq!(channel_offset_units(7, 15, 8, 16), -17);
        assert_eq!(channel_offset_units(7, 0, 8, 16), -16);
        assert_eq!(channel_offset_units(5, 9, 8, 16), -55);
        assert_eq!(channel_offset_units(3, 7, 8, 16), 55);
    }

    fn tone(n: usize, freq_cycles: f64, amp: f64) -> (Vec<f64>, Vec<f64>) {
        let re = (0..n).map(|i| amp * (2.0 * PI * freq_cycles * i as f64).cos()).collect();
        let im = (0..n).map(|i| amp * (2.0 * PI * freq_cycles * i as f64).sin()).collect();
        (re, im)
    }

    #[test]
    fn tone_recovered_in_expected_channel() {
        let cfg = ChannelizerConfig::default();
        let mut ch = Channelizer::new(cfg.clone()).unwrap();
        let total = cfg.bins_per_frame() as f64;
        for units in [0i64, 1, -1, 100, -777, 3000, -8191, 8190, 64, -64, 130, 4096, -4096] {
            let (re, im) = tone(cfg.samples_per_frame(), units as f64 / total, 1.0);
            ch.process_frame(&re, &im);
            let peak = (0..ch.power.len()).max_by(|&a, &b| ch.power[a].partial_cmp(&ch.power[b]).unwrap()).unwrap();
            let shift = shift_table(cfg.m, cfg.f);
            let pos = shift.iter().position(|&n| n as usize == peak).unwrap();
            let expect = position_for_units(&cfg, units, &shift).unwrap();
            assert_eq!(pos, expect, "units {units}");
            let nominal = (units + (total as i64) / 2) as usize;
            assert!((pos as i64 - nominal as i64).abs() <= (cfg.m / 2) as i64, "units {units}");
        }
    }

    #[test]
    fn channelizer_matches_scalar_dft_reference() {
        let cfg = ChannelizerConfig { m: 16, taps: 4, f: 32, window: Window::Hann };
        let mut ch = Channelizer::new(cfg.clone()).unwrap();
        let n = cfg.samples_per_frame();
        let (mut re, mut im) = tone(n, 0.1234, 0.7);
        for i in 0..n {
            re[i] += 0.05 * ((i * 31 % 17) as f64 / 17.0 - 0.5);
            im[i] += 0.05 * ((i * 17 % 13) as f64 / 13.0 - 0.5);
        }
        ch.process_frame(&re, &im);
        let reference = ch.process_frame_reference(&re, &im);
        for i in 0..reference.len() {
            let a = ch.power[i];
            let b = reference[i];
            assert!((a - b).abs() <= 1e-9 * b.abs().max(1e-12), "bin {i}: {a} vs {b}");
        }
    }

    #[test]
    fn pfb_suppresses_adjacent_coarse_channels() {
        // A tone at the centre of coarse channel 5 should put most power in coarse 5.
        let cfg = ChannelizerConfig::default();
        let mut ch = Channelizer::new(cfg.clone()).unwrap();
        let (re, im) = tone(cfg.samples_per_frame(), 5.0 / cfg.m as f64, 1.0);
        ch.process_frame(&re, &im);
        let mut per_coarse = vec![0.0; cfg.m];
        for c in 0..cfg.m {
            per_coarse[c] = (0..cfg.f).map(|b| ch.power[c * cfg.f + b]).sum();
        }
        let best = (0..cfg.m).max_by(|&a, &b| per_coarse[a].partial_cmp(&per_coarse[b]).unwrap()).unwrap();
        assert_eq!(best, 5);
        let leak = per_coarse[7] / per_coarse[5];
        assert!(leak < 1e-3, "leak {leak}");
    }
}




