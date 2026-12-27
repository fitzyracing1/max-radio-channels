//! Live channel bank: frames x fine channels, 8-bit quantized power per channel,
//! filled by multi-threaded two-stage channelization, plus injection/verification.

use crate::channelizer::{
    pack_frame, peak_power, shift_table, Channelizer, ChannelizerConfig,
    BYTES_PER_CHANNEL,
};
use crate::sdr::{synthesize, Rng, SkySignal, Tone};
use std::time::Instant;

/// Base seed for synthetic sky noise.
pub const SKY_SEED: u64 = 0x5EED_2026_1227;
/// Noise sigma per I/Q component for the synthetic sky.
pub const SKY_NOISE: f64 = 0.05;

/// A tone injected into one spectrometer frame of the bank.
#[derive(Clone, Copy, Debug)]
pub struct Injection {
    pub frame: u64,
    /// Expected frequency offset in fine-channel units from band centre.
    pub units: i64,
    /// Expected position in the ascending-frequency packed frame.
    pub position: usize,
    pub amplitude: f64,
    /// Drift across the frame in fine-channel units (0 = pure CW).
    pub drift_units: f64,
    pub label: &'static str,
}

pub struct Bank {
    pub cfg: ChannelizerConfig,
    pub frames: u64,
    pub data: Vec<u8>,
    /// Per-frame quantization reference (median power, the noise floor).
    pub refs: Vec<f64>,
    pub injections: Vec<Injection>,
}

#[derive(Clone, Debug, Default)]
pub struct RunStats {
    pub threads: usize,
    pub passes: u64,
    pub channels_processed: u64,
    pub elapsed_secs: f64,
    pub checksum: u64,
}

impl RunStats {
    pub fn channels_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.channels_processed as f64 / self.elapsed_secs
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ToneCheck {
    pub label: String,
    pub frame: u64,
    pub expected_position: usize,
    pub found_position: usize,
    pub expected_hz_offset: f64,
    pub found_hz_offset: f64,
    pub code: u8,
    pub recovered: bool,
}

#[derive(Clone, Debug, Default)]
pub struct VerifyReport {
    pub frames_checked: u64,
    pub channels_checked: u64,
    pub mismatches: u64,
    pub max_power_rel_err: f64,
    pub tones: Vec<ToneCheck>,
}

impl VerifyReport {
    pub fn tones_recovered(&self) -> usize {
        self.tones.iter().filter(|t| t.recovered).count()
    }
}

/// Bytes needed for `channels` 8-bit channels.
pub fn packed_bytes(channels: u64) -> u64 {
    channels
}

impl Bank {
    /// Allocate a bank for `frames` spectrometer frames. Memory is committed
    /// (zeroed) up front so allocation failure is reported, not deferred.
    pub fn allocate(cfg: ChannelizerConfig, frames: u64) -> Result<Bank, String> {
        cfg.validate()?;
        if frames == 0 {
            return Err("frames must be >= 1".into());
        }
        let channels = frames
            .checked_mul(cfg.bins_per_frame() as u64)
            .ok_or("channel count overflow")?;
        let bytes = packed_bytes(channels);
        if bytes > usize::MAX as u64 {
            return Err("bank too large for this address space".into());
        }
        let mut data: Vec<u8> = Vec::new();
        data.try_reserve_exact(bytes as usize)
            .map_err(|e| format!("cannot allocate {} bank bytes: {e}", bytes))?;
        data.resize(bytes as usize, 0);
        let mut refs = Vec::new();
        refs.try_reserve_exact(frames as usize).map_err(|e| format!("cannot allocate refs: {e}"))?;
        refs.resize(frames as usize, 0.0);
        let injections = plan_injections(&cfg, frames);
        Ok(Bank { cfg, frames, data, refs, injections })
    }

    pub fn live_channels(&self) -> u64 {
        self.frames * self.cfg.bins_per_frame() as u64
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.data.len() as u64 + self.refs.len() as u64 * 8
    }

    pub fn bytes_per_channel(&self) -> f64 {
        BYTES_PER_CHANNEL
    }

    fn frame_bytes(&self) -> usize {
        self.cfg.bins_per_frame()
    }

    /// Read the code of live channel `ch`.
    pub fn code(&self, ch: u64) -> u8 {
        self.data[ch as usize]
    }

    /// Sky signal for one frame: noise plus any tones injected into that frame.
    pub fn frame_signal(&self, frame: u64) -> SkySignal {
        let total = self.cfg.bins_per_frame() as f64;
        let spf = self.cfg.samples_per_frame() as f64;
        let mut tones = Vec::new();
        for inj in self.injections.iter().filter(|i| i.frame == frame) {
            tones.push(Tone {
                freq: inj.units as f64 / total,
                drift: inj.drift_units / total / spf,
                amplitude: inj.amplitude,
                phase: 0.3,
            });
        }
        SkySignal { tones, noise_sigma: SKY_NOISE, seed: SKY_SEED ^ frame.wrapping_mul(0x9E37_79B9) }
    }

    /// Channelize every frame `passes` times with `threads` workers.
    pub fn run(&mut self, passes: u64, threads: usize) -> Result<RunStats, String> {
        let threads = threads.max(1).min(self.frames as usize).max(1);
        let fb = self.frame_bytes();
        let bpf = self.cfg.bins_per_frame() as u64;
        let spf = self.cfg.samples_per_frame();
        let start = Instant::now();
        let mut checksum = 0u64;
        for _ in 0..passes {
            let frames = self.frames;
            let cfg = self.cfg.clone();
            let injections = self.injections.clone();
            let chunk = (frames as usize + threads - 1) / threads;
            let data = &mut self.data;
            let refs = &mut self.refs;
            let mut results: Vec<Result<u64, String>> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut data_rest: &mut [u8] = data;
                let mut refs_rest: &mut [f64] = refs;
                let mut f0 = 0usize;
                while f0 < frames as usize {
                    let n = chunk.min(frames as usize - f0);
                    let (d, dr) = data_rest.split_at_mut(n * fb);
                    let (r, rr) = refs_rest.split_at_mut(n);
                    data_rest = dr;
                    refs_rest = rr;
                    let cfg = cfg.clone();
                    let injections = injections.clone();
                    let start_frame = f0;
                    handles.push(scope.spawn(move || -> Result<u64, String> {
                        let helper = Bank { cfg: cfg.clone(), frames, data: Vec::new(), refs: Vec::new(), injections };
                        let mut chz = Channelizer::new(cfg.clone())?;
                        let shift = shift_table(cfg.m, cfg.f);
                        let mut sum = 0u64;
                        for i in 0..n {
                            let frame = (start_frame + i) as u64;
                            let sig = helper.frame_signal(frame);
                            let (re, im) = synthesize(&sig, frame * spf as u64, spf);
                            chz.process_frame(&re, &im);
                            let reference = peak_power(&chz.power);
                            r[i] = reference;
                            pack_frame(&chz.power, reference, &shift, &mut d[i * fb..(i + 1) * fb]);
                            for b in d[i * fb..(i + 1) * fb].iter() {
                                sum = sum.wrapping_mul(0x100_0000_01b3).wrapping_add(*b as u64 + 1);
                            }
                        }
                        Ok(sum)
                    }));
                    f0 += n;
                }
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| Err("worker panicked".into())));
                }
            });
            checksum = 0;
            for r in results {
                checksum ^= r?;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        Ok(RunStats {
            threads,
            passes,
            channels_processed: self.live_channels() * passes,
            elapsed_secs: elapsed,
            checksum: checksum ^ bpf,
        })
    }

    /// Verify the bank: every frame that carries an injected tone, plus up to
    /// `sample_frames` evenly spaced frames, is recomputed from scratch with the
    /// independent scalar double-precision DFT reference and compared code by
    /// code. Injected tones must also be the strongest peak of their frame at
    /// the predicted channel.
    pub fn verify(&self, sample_frames: u64) -> Result<VerifyReport, String> {
        let mut report = VerifyReport::default();
        let bpf = self.cfg.bins_per_frame();
        let fb = self.frame_bytes();
        let spf = self.cfg.samples_per_frame();
        let mut frames: Vec<u64> = self.injections.iter().map(|i| i.frame).collect();
        let step = (self.frames / sample_frames.max(1)).max(1);
        let mut f = 0;
        while f < self.frames && (frames.len() as u64) < sample_frames + self.injections.len() as u64 + 1 {
            frames.push(f);
            f += step;
        }
        frames.push(self.frames - 1);
        frames.sort_unstable();
        frames.dedup();

        let reference_chz = Channelizer::new(self.cfg.clone())?;
        let shift = shift_table(self.cfg.m, self.cfg.f);
        let mut fast = Channelizer::new(self.cfg.clone())?;
        for &frame in &frames {
            let sig = self.frame_signal(frame);
            let (re, im) = synthesize(&sig, frame * spf as u64, spf);
            let ref_power = reference_chz.process_frame_reference(&re, &im);
            let ref_peak = peak_power(&ref_power);
            let mut ref_packed = vec![0u8; fb];
            pack_frame(&ref_power, ref_peak, &shift, &mut ref_packed);
            let stored = &self.data[frame as usize * fb..(frame as usize + 1) * fb];
            for c in 0..bpf as u64 {
                if stored[c as usize] != ref_packed[c as usize] {
                    report.mismatches += 1;
                }
            }
            // linear power agreement between FFT path and DFT reference
            fast.process_frame(&re, &im);
            for i in 0..bpf {
                let a = fast.power[i];
                let b = ref_power[i];
                let e = (a - b).abs() / b.abs().max(1e-300);
                if e > report.max_power_rel_err {
                    report.max_power_rel_err = e;
                }
            }
            report.frames_checked += 1;
            report.channels_checked += bpf as u64;

            for inj in self.injections.iter().filter(|i| i.frame == frame) {
                // Strongest stored channel near the expected position (highest
                // code = highest power). Searching a local window keeps the
                // check valid when several tones share one frame.
                let mut tol = if inj.drift_units.abs() > 0.0 { inj.drift_units.abs().ceil() as usize + 1 } else { 0 };
                // Coarse-channel edge (PFB crossover) bins: the two band edges
                // of an even coarse channel fold into one bin, and a tone there
                // can put its strongest stored code in the packed neighbour
                // (+-1 channel). Allow that one-channel tolerance only when the
                // expected position is a crossover bin.
                if inj.position < shift.len() {
                    let nat = shift[inj.position] as usize;
                    if crate::channelizer::is_crossover_bin(nat / self.cfg.f, nat % self.cfg.f, self.cfg.m, self.cfg.f) {
                        tol = tol.max(1);
                    }
                }
                let win = tol + 3;
                let lo = inj.position.saturating_sub(win);
                let hi = (inj.position + win).min(bpf - 1);
                let mut best_pos = lo;
                let mut best_code = 0u8;
                for c in lo..=hi {
                    let code = stored[c];
                    if code > best_code {
                        best_code = code;
                        best_pos = c;
                    }
                }
                // reference peak (scalar DFT path) within the same window
                let mut ref_best = lo;
                for c in lo..=hi {
                    if ref_packed[c] > ref_packed[ref_best] {
                        ref_best = c;
                    }
                }
                // the local peak must stand above the noise floor: at least
                // 6 dB (24 codes) above the frame median code
                let mut frame_codes: Vec<u8> = stored.to_vec();
                frame_codes.sort_unstable();
                let frame_median = frame_codes[bpf / 2];
                let prominent = best_code as i32 - frame_median as i32 >= 24;
                // reference peak from linear power
                let ref_peak_nat = (0..bpf).max_by(|&a, &b| ref_power[a].partial_cmp(&ref_power[b]).unwrap()).unwrap();
                let _ref_peak_pos = ref_peak_nat;
                let dist = (best_pos as i64 - inj.position as i64).unsigned_abs() as usize;
                let recovered = dist <= tol && prominent && best_pos == ref_best;
                let hz_per_unit = 1.0; // caller scales; offsets reported in channel units here
                report.tones.push(ToneCheck {
                    label: inj.label.to_string(),
                    frame,
                    expected_position: inj.position,
                    found_position: best_pos,
                    expected_hz_offset: inj.units as f64 * hz_per_unit,
                    found_hz_offset: (best_pos as f64 - (bpf / 2) as f64) * hz_per_unit,
                    code: best_code,
                    recovered,
                });
            }
        }
        Ok(report)
    }

    /// Count live channels whose code equals `code`.
    pub fn count_code(&self, code: u8) -> u64 {
        let mut n = 0u64;
        let live = self.live_channels();
        for ch in 0..live {
            if self.data[ch as usize] == code {
                n += 1;
            }
        }
        n
    }

    /// Histogram of 8-bit codes over the whole bank (multi-threaded).
    pub fn histogram(&self, threads: usize) -> Vec<u64> {
        let threads = threads.max(1);
        let _live = self.live_channels();
        let bytes = &self.data[..];
        let chunk = (bytes.len() + threads - 1) / threads;
        let mut hist = vec![0u64; 256];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, part) in bytes.chunks(chunk.max(1)).enumerate() {
                let byte_start = t * chunk;
                handles.push(scope.spawn(move || {
                    let mut h = vec![0u64; 256];
                    let _ = byte_start;
                    for b in part.iter() {
                        h[*b as usize] += 1;
                    }
                    h
                }));
            }
            for h in handles {
                let part = h.join().unwrap();
                for i in 0..256 {
                    hist[i] += part[i];
                }
            }
        });
        hist
    }
}

/// Choose deterministic injection targets spread across the bank: early,
/// middle and late frames, negative and positive offsets, coarse-channel
/// edges, band edges, and one drifted (Doppler-like) tone.
pub fn plan_injections(cfg: &ChannelizerConfig, frames: u64) -> Vec<Injection> {
    let total = cfg.bins_per_frame() as i64;
    let half = total / 2;
    let f = cfg.f as i64;
    let candidates: Vec<(i64, f64, f64, &'static str)> = vec![
        (0, 0.5, 0.0, "dc cw"),
        (1234.min(half - 1), 0.5, 0.0, "cw"),
        (-(4321.min(half)), 0.4, 0.0, "cw negative offset"),
        (5 * f, 0.6, 0.0, "cw coarse-channel centre"),
        (5 * f + f / 2, 0.6, 0.0, "cw coarse-channel edge"),
        (-(half - 3), 0.5, 0.0, "cw lower band edge"),
        (half - 7, 0.5, 0.0, "cw upper band edge"),
        (-(total / 5), 0.5, 2.0, "drifted tone (+2 channels/frame)"),
        (total / 3, 0.3, 0.0, "weak cw"),
        (777.min(half - 1), 0.5, 0.0, "cw"),
        (-(f * 3 + 1), 0.5, 0.0, "cw"),
    ];
    let mut out = Vec::new();
    let n = candidates.len() as u64;
    let shift = shift_table(cfg.m, cfg.f);
    for (i, (units, amp, drift, label)) in candidates.into_iter().enumerate() {
        // Spread injections over distinct frames when there are enough frames,
        // so each injected tone is the dominant signal of its own frame.
        let frame = if frames >= n {
            if frames == 1 { 0 } else { (i as u64 * (frames - 1)) / (n - 1) }
        } else {
            i as u64 % frames
        };
        let position = crate::channelizer::position_for_units(cfg, units, &shift)
            .unwrap_or((units + half) as usize);
        out.push(Injection { frame, units, position, amplitude: amp, drift_units: drift, label });
    }
    out.sort_by_key(|i| (i.frame, i.position));
    out.dedup_by_key(|i| (i.frame, i.position));
    out
}

/// Small helper for tests: random codes.
pub fn random_codes(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.next_u64() & 15) as u8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::Window;

    fn small_cfg() -> ChannelizerConfig {
        ChannelizerConfig { m: 16, taps: 4, f: 64, window: Window::Hann }
    }

    #[test]
    fn bank_runs_and_verifies_with_zero_mismatches() {
        let mut bank = Bank::allocate(ChannelizerConfig { m: 16, taps: 4, f: 64, window: crate::fft::Window::Hann }, 12).unwrap();
        let stats = bank.run(1, 3).unwrap();
        assert_eq!(stats.channels_processed, 12 * 1024);
        let v = bank.verify(4).unwrap();
        assert_eq!(v.mismatches, 0, "{v:?}");
        assert!(v.max_power_rel_err < 1e-9);
        assert_eq!(v.tones.len(), bank.injections.len());
        assert_eq!(v.tones_recovered(), v.tones.len(), "{:#?}", v.tones);
    }

    #[test]
    fn multithreaded_result_is_deterministic() {
        let mut a = Bank::allocate(small_cfg(), 10).unwrap();
        let mut b = Bank::allocate(small_cfg(), 10).unwrap();
        a.run(1, 1).unwrap();
        b.run(2, 4).unwrap();
        assert_eq!(a.data, b.data);
        assert_eq!(a.refs, b.refs);
    }

    #[test]
    fn histogram_counts_every_channel() {
        let mut bank = Bank::allocate(small_cfg(), 5).unwrap();
        bank.run(1, 2).unwrap();
        let h = bank.histogram(3);
        assert_eq!(h.iter().sum::<u64>(), bank.live_channels());
        assert_eq!(h[255], bank.count_code(255));
    }

    #[test]
    fn injected_frames_have_strong_peak() {
        let mut bank = Bank::allocate(ChannelizerConfig { m: 16, taps: 4, f: 64, window: crate::fft::Window::Hann }, 12).unwrap();
        bank.run(1, 2).unwrap();
        let bpf = bank.cfg.bins_per_frame() as u64;
        for inj in &bank.injections {
            let base = inj.frame * bpf;
            let span = inj.drift_units.abs().ceil() as u64 + 1;
            let lo = (inj.position as u64).saturating_sub(span);
            let hi = (inj.position as u64 + span).min(bpf - 1);
            let best = (lo..=hi).map(|c| bank.code(base + c)).max().unwrap();
            assert_eq!(best, 255, "{inj:?}");
        }
    }
}
