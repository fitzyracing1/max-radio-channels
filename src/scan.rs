//! Spectral scan: ingest raw IQ (RTL-SDR u8, i8, f32) or synthesize a sky sweep
//! with an HI line and narrowband signals, run the two-stage channelizer over
//! successive frames, integrate power, and report the strongest spectral peaks.

use crate::channelizer::{
    channel_offset_units, median_power, shift_table, Channelizer, ChannelizerConfig,
};
use crate::sdr::{decode_iq, synthesize, IqFormat, Preset, SkySignal, Tone};
use std::fs;

#[derive(Clone, Debug)]
pub struct Peak {
    pub position: usize,
    pub freq_hz: f64,
    pub offset_hz: f64,
    pub power_db: f64,
    pub snr_db: f64,
}

pub struct ScanResult {
    pub source: String,
    pub preset: Preset,
    pub cfg: ChannelizerConfig,
    pub frames: usize,
    pub bins: usize,
    pub bin_width_hz: f64,
    pub noise_floor: f64,
    pub integrated: Vec<f64>,
    pub peaks: Vec<Peak>,
    pub injected: Vec<(String, f64)>,
}

pub struct ScanOptions {
    pub iq_path: Option<String>,
    pub format: IqFormat,
    pub preset: Preset,
    pub cfg: ChannelizerConfig,
    pub max_frames: usize,
    pub top: usize,
    pub threshold_db: f64,
}

/// Load IQ samples from a file, or synthesize a sky sweep when no file is given.
pub fn load_or_synthesize(opts: &ScanOptions) -> Result<(Vec<f64>, Vec<f64>, String, Vec<(String, f64)>), String> {
    let spf = opts.cfg.samples_per_frame();
    if let Some(path) = &opts.iq_path {
        let bytes = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let (re, im) = decode_iq(&bytes, opts.format);
        if re.len() < spf {
            return Err(format!(
                "{path}: {} IQ samples ({}) is less than one spectrometer frame ({spf} samples)",
                re.len(),
                opts.format.name()
            ));
        }
        let desc = format!("{path} ({} IQ samples, {} format)", re.len(), opts.format.name());
        Ok((re, im, desc, Vec::new()))
    } else {
        let frames = opts.max_frames.max(1);
        let n = frames * spf;
        let fs = opts.preset.sample_rate_hz;
        let bw_bins = opts.cfg.bins_per_frame() as f64;
        // Offsets chosen in Hz relative to the preset centre.
        let hi_offset = 1_420_405_751.0 - opts.preset.center_hz;
        let mut tones = Vec::new();
        let mut injected = Vec::new();
        // HI line: a narrow cluster of tones spanning ~3 kHz (galactic HI is broader;
        // this is a compact synthetic stand-in centred on the line).
        let hi_in_band = hi_offset.abs() < fs / 2.0;
        if hi_in_band {
            for k in -3..=3 {
                let hz = hi_offset + k as f64 * 500.0;
                tones.push(Tone { freq: hz / fs, drift: 0.0, amplitude: 0.05, phase: 0.7 * k as f64 });
            }
            injected.push(("HI 21 cm line".to_string(), hi_offset));
        }
        let nb1 = 0.1731 * fs;
        let nb2 = -0.3117 * fs;
        let drift = 0.0419 * fs;
        tones.push(Tone::cw(nb1 / fs, 0.08));
        tones.push(Tone { freq: nb2 / fs, drift: 0.0, amplitude: 0.04, phase: 1.1 });
        tones.push(Tone { freq: drift / fs, drift: 0.0, amplitude: 0.02, phase: 2.0 });
        injected.push(("narrowband tone A".to_string(), nb1));
        injected.push(("narrowband tone B".to_string(), nb2));
        injected.push(("weak narrowband tone C".to_string(), drift));
        let _ = bw_bins;
        let sig = SkySignal { tones, noise_sigma: 0.05, seed: 0xA57A0 };
        let (re, im) = synthesize(&sig, 0, n);
        Ok((re, im, format!("synthetic sky sweep ({n} IQ samples)"), injected))
    }
}

pub fn scan(opts: &ScanOptions) -> Result<ScanResult, String> {
    opts.cfg.validate()?;
    let (re, im, source, injected) = load_or_synthesize(opts)?;
    let spf = opts.cfg.samples_per_frame();
    let bpf = opts.cfg.bins_per_frame();
    let frames = (re.len() / spf).min(opts.max_frames.max(1));
    let mut chz = Channelizer::new(opts.cfg.clone())?;
    let shift = shift_table(opts.cfg.m, opts.cfg.f);
    let mut integrated = vec![0.0f64; bpf];
    for fr in 0..frames {
        let a = fr * spf;
        chz.process_frame(&re[a..a + spf], &im[a..a + spf]);
        for pos in 0..bpf {
            integrated[pos] += chz.power[shift[pos] as usize];
        }
    }
    let mut scratch = Vec::new();
    let noise = median_power(&integrated, &mut scratch).max(1e-300);
    let bin_width = opts.cfg.bin_width_hz(opts.preset.sample_rate_hz);
    let half = (bpf / 2) as f64;

    // Local maxima above threshold, at least 3 bins apart.
    let mut cand: Vec<usize> = Vec::new();
    for pos in 0..bpf {
        let p = integrated[pos];
        let snr_db = 10.0 * (p / noise).log10();
        if snr_db < opts.threshold_db {
            continue;
        }
        let left = pos == 0 || integrated[pos - 1] <= p;
        let right = pos + 1 == bpf || integrated[pos + 1] <= p;
        if left && right {
            cand.push(pos);
        }
    }
    cand.sort_by(|&a, &b| integrated[b].partial_cmp(&integrated[a]).unwrap());
    let mut peaks: Vec<Peak> = Vec::new();
    for pos in cand {
        if peaks.iter().any(|p| (p.position as i64 - pos as i64).abs() < 3) {
            continue;
        }
        // Parabolic interpolation on log power for sub-bin frequency.
        let mut delta = 0.0;
        if pos > 0 && pos + 1 < bpf {
            let a = integrated[pos - 1].max(1e-300).ln();
            let b = integrated[pos].max(1e-300).ln();
            let c = integrated[pos + 1].max(1e-300).ln();
            let den = a - 2.0 * b + c;
            if den.abs() > 1e-12 {
                delta = (0.5 * (a - c) / den).clamp(-0.5, 0.5);
            }
        }
        let nat = shift[pos] as usize;
        let units = channel_offset_units(nat / opts.cfg.f, nat % opts.cfg.f, opts.cfg.m, opts.cfg.f) as f64;
        let _ = half;
        let offset_hz = (units + delta) * bin_width;
        let p = integrated[pos];
        peaks.push(Peak {
            position: pos,
            freq_hz: opts.preset.center_hz + offset_hz,
            offset_hz,
            power_db: 10.0 * (p / noise).log10(),
            snr_db: 10.0 * (p / noise).log10(),
        });
        if peaks.len() >= opts.top {
            break;
        }
    }
    Ok(ScanResult {
        source,
        preset: opts.preset,
        cfg: opts.cfg.clone(),
        frames,
        bins: bpf,
        bin_width_hz: bin_width,
        noise_floor: noise,
        integrated,
        peaks,
        injected,
    })
}

pub fn format_scan(r: &ScanResult) -> String {
    let mut s = String::new();
    s += "=== max-radio-channels scan ===\n";
    s += &format!("source            : {}\n", r.source);
    s += &format!(
        "preset            : {} ({})\n",
        r.preset.name, r.preset.description
    );
    s += &format!("centre frequency  : {:.6} MHz\n", r.preset.center_hz / 1e6);
    s += &format!("sample rate       : {:.3} MS/s\n", r.preset.sample_rate_hz / 1e6);
    s += &format!(
        "channelizer       : {} coarse PFB channels x {} taps, fine FFT {} ({})\n",
        r.cfg.m,
        r.cfg.taps,
        r.cfg.f,
        r.cfg.window.name()
    );
    s += &format!("frequency bins    : {}\n", r.bins);
    s += &format!("bin width         : {:.3} Hz\n", r.bin_width_hz);
    s += &format!("frames integrated : {}\n", r.frames);
    if !r.injected.is_empty() {
        s += "injected signals  :\n";
        for (name, off) in &r.injected {
            s += &format!(
                "  {:<24} {:>16.1} Hz offset  ({:.6} MHz)\n",
                name,
                off,
                (r.preset.center_hz + off) / 1e6
            );
        }
    }
    s += &format!("top {} peaks (SNR relative to median integrated power):\n", r.peaks.len());
    s += &format!(
        "  {:>4}  {:>18}  {:>16}  {:>9}  {:>8}\n",
        "rank", "frequency (MHz)", "offset (Hz)", "power dB", "SNR dB"
    );
    for (i, p) in r.peaks.iter().enumerate() {
        s += &format!(
            "  {:>4}  {:>18.6}  {:>16.1}  {:>9.2}  {:>8.2}\n",
            i + 1,
            p.freq_hz / 1e6,
            p.offset_hz,
            p.power_db,
            p.snr_db
        );
    }
    s
}

pub fn peaks_json(r: &ScanResult) -> String {
    let mut s = String::from("{\"source\":");
    s += &json_str(&r.source);
    s += &format!(
        ",\"preset\":{},\"center_hz\":{},\"sample_rate_hz\":{},\"bins\":{},\"bin_width_hz\":{:.6},\"frames\":{},\"peaks\":[",
        json_str(r.preset.name),
        r.preset.center_hz,
        r.preset.sample_rate_hz,
        r.bins,
        r.bin_width_hz,
        r.frames
    );
    for (i, p) in r.peaks.iter().enumerate() {
        if i > 0 {
            s += ",";
        }
        s += &format!(
            "{{\"rank\":{},\"position\":{},\"freq_hz\":{:.3},\"offset_hz\":{:.3},\"snr_db\":{:.3}}}",
            i + 1,
            p.position,
            p.freq_hz,
            p.offset_hz,
            p.snr_db
        );
    }
    s += "]}";
    s
}

pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            c if (c as u32) < 0x20 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o += "\"";
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdr::{encode_u8, preset};

    fn opts() -> ScanOptions {
        ScanOptions {
            iq_path: None,
            format: IqFormat::U8,
            preset: preset("hi21").unwrap(),
            cfg: ChannelizerConfig::default(),
            max_frames: 8,
            top: 10,
            threshold_db: 8.0,
        }
    }

    #[test]
    fn synthetic_scan_finds_hi_and_narrowband() {
        let r = scan(&opts()).unwrap();
        for (name, off) in &r.injected {
            let hit = r.peaks.iter().any(|p| (p.offset_hz - off).abs() < 3.0 * r.bin_width_hz + 1500.0);
            assert!(hit, "missing {name} at {off}: {:?}", r.peaks);
        }
    }

    #[test]
    fn rtlsdr_u8_file_scan_recovers_tone() {
        let cfg = ChannelizerConfig::default();
        let fs = 2_400_000.0;
        let off = 300_000.0;
        let n = cfg.samples_per_frame() * 4;
        let sig = SkySignal { tones: vec![Tone::cw(off / fs, 0.3)], noise_sigma: 0.03, seed: 5 };
        let (re, im) = synthesize(&sig, 0, n);
        let bytes = encode_u8(&re, &im);
        let path = std::env::temp_dir().join("max_radio_channels_test_tone.u8");
        fs::write(&path, &bytes).unwrap();
        let mut o = opts();
        o.iq_path = Some(path.to_string_lossy().to_string());
        o.format = IqFormat::U8;
        o.preset = preset("rtlsdr-v4").unwrap();
        let r = scan(&o).unwrap();
        let _ = fs::remove_file(&path);
        let top = &r.peaks[0];
        assert!((top.offset_hz - off).abs() < 2.0 * r.bin_width_hz, "top {:?}", top);
        assert!(top.snr_db > 20.0);
    }
}
