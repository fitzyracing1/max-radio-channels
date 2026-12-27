//! CLI for max-radio-channels.

use max_radio_channels::bank::Bank;
use max_radio_channels::channelizer::{ChannelizerConfig, BITS_PER_CHANNEL, BYTES_PER_CHANNEL, DB_STEP};
use max_radio_channels::fft::Window;
use max_radio_channels::scan::{format_scan, scan, ScanOptions};
use max_radio_channels::sdr::{preset, IqFormat, PRESETS};
use max_radio_channels::server::serve;
use max_radio_channels::{fmt_gib, fmt_u64, mem_available_kib, mem_total_kib, rss_kib};
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let result = match cmd {
        "bench" => cmd_bench(rest),
        "auto-max" => cmd_auto_max(rest),
        "scan" => cmd_scan(rest),
        "serve" => cmd_serve(rest),
        "presets" => cmd_presets(),
        other => Err(format!("unknown command '{other}'")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        process::exit(2);
    }
}

fn print_help() {
    println!(
        "max-radio-channels — two-stage polyphase + FFT radio-telescope spectrometer

USAGE:
  max-radio-channels auto-max [--passes P] [--mem-fraction 0.65] [--threads T] [--coarse M] [--fine F] [--taps K]
  max-radio-channels bench --channels <N|100m|1b|2b> [--passes P] [--threads T] [--coarse M] [--fine F] [--taps K]
  max-radio-channels scan [--iq FILE --format u8|i8|f32] [--preset NAME] [--center HZ] [--rate HZ]
                          [--frames N] [--top N] [--threshold-db D] [--coarse M] [--fine F]
  max-radio-channels serve [--port P] [--frames N] [--threads T]
  max-radio-channels presets

PRESETS: hi21, oh, pulsar-b0329+54, seti-l, rtlsdr-v4, wideband-100m"
    );
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).map(|s| s.as_str());
        }
        if let Some(v) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(v);
        }
        i += 1;
    }
    None
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn parse_usize(args: &[String], name: &str, default: usize) -> Result<usize, String> {
    match flag(args, name) {
        Some(s) => s.parse::<usize>().map_err(|_| format!("invalid {name}")).and_then(|n| {
            if n == 0 { Err(format!("{name} must be >= 1")) } else { Ok(n) }
        }),
        None => Ok(default),
    }
}

fn parse_cfg(args: &[String]) -> Result<ChannelizerConfig, String> {
    let d = ChannelizerConfig::default();
    let window = match flag(args, "--window") {
        Some(w) => Window::parse(w).ok_or_else(|| format!("unknown window '{w}'"))?,
        None => d.window,
    };
    let cfg = ChannelizerConfig {
        m: parse_usize(args, "--coarse", d.m)?,
        taps: parse_usize(args, "--taps", d.taps)?,
        f: parse_usize(args, "--fine", d.f)?,
        window,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Parse counts like 1000, 100k, 2.5m, 1b.
fn parse_count(s: &str) -> Result<u64, String> {
    let s = s.trim().to_ascii_lowercase().replace('_', "").replace(',', "");
    let (num, mult) = if let Some(x) = s.strip_suffix('k') {
        (x, 1_000f64)
    } else if let Some(x) = s.strip_suffix('m') {
        (x, 1_000_000f64)
    } else if let Some(x) = s.strip_suffix('b') {
        (x, 1_000_000_000f64)
    } else {
        (s.as_str(), 1f64)
    };
    let v: f64 = num.parse().map_err(|_| format!("invalid count '{s}'"))?;
    if !(v > 0.0) {
        return Err("count must be positive".into());
    }
    Ok((v * mult).round() as u64)
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let channels = match flag(args, "--channels") {
        Some(s) => parse_count(s)?,
        None => 100_000_000,
    };
    let passes = parse_usize(args, "--passes", 1)? as u64;
    let threads = parse_usize(args, "--threads", default_threads())?;
    let cfg = parse_cfg(args)?;
    let bpf = cfg.bins_per_frame() as u64;
    let frames = ((channels + bpf - 1) / bpf).max(1);
    run_bank("bench", cfg, frames, passes, threads, None)
}

fn cmd_auto_max(args: &[String]) -> Result<(), String> {
    let passes = parse_usize(args, "--passes", 1)? as u64;
    let threads = parse_usize(args, "--threads", default_threads())?;
    let cfg = parse_cfg(args)?;
    let fraction = match flag(args, "--mem-fraction") {
        Some(s) => s.parse::<f64>().map_err(|_| "invalid --mem-fraction".to_string())?,
        None => 0.65,
    };
    if !(0.05..=0.80).contains(&fraction) {
        return Err("--mem-fraction must be between 0.05 and 0.80".into());
    }
    let avail_kib = mem_available_kib().ok_or("cannot read MemAvailable from /proc/meminfo")?;
    let avail_bytes = avail_kib * 1024;
    let budget = (avail_bytes as f64 * fraction) as u64;
    // Reserve scratch: per-thread IQ + coarse series + FFT buffers, plus refs.
    let bpf = cfg.bins_per_frame() as u64;
    let scratch = 512 * 1024 * 1024u64;
    let usable = budget.saturating_sub(scratch);
    // 1 byte per channel plus 8 bytes of frame reference per frame.
    let per_frame = bpf + 8;
    let frames = (usable / per_frame).max(1);
    println!(
        "auto-max: MemAvailable {} of {}, target fraction {:.2}, budget {}, scratch reserve {}, planned frames {}, planned live channels {}",
        fmt_gib(avail_kib),
        mem_total_kib().map(fmt_gib).unwrap_or_else(|| "?".into()),
        fraction,
        fmt_gib(budget / 1024),
        fmt_gib(scratch / 1024),
        fmt_u64(frames),
        fmt_u64(frames * bpf)
    );
    run_bank("auto-max", cfg, frames, passes, threads, Some(budget))
}

fn run_bank(
    label: &str,
    cfg: ChannelizerConfig,
    frames: u64,
    passes: u64,
    threads: usize,
    budget: Option<u64>,
) -> Result<(), String> {
    let (rss0, _) = rss_kib();
    let mut bank = Bank::allocate(cfg.clone(), frames)?;
    if let Some(b) = budget {
        if bank.allocated_bytes() > b {
            return Err("planned allocation exceeds memory budget".into());
        }
    }
    let (rss_alloc, hwm_alloc) = rss_kib();
    let stats = bank.run(passes, threads)?;
    let (rss, hwm) = rss_kib();
    let verify_frames = 8;
    let v = bank.verify(verify_frames)?;
    let hist = bank.histogram(threads);
    let bpf = cfg.bins_per_frame() as f64;

    println!("=== max-radio-channels {label} ===");
    println!(
        "channelizer                : two-stage PFB ({} coarse channels, {} taps/branch) + {}-point {} fine FFT",
        cfg.m, cfg.taps, cfg.f, cfg.window.name()
    );
    println!("frequency bins per frame   : {}", fmt_u64(cfg.bins_per_frame() as u64));
    println!("spectrometer frames        : {}", fmt_u64(bank.frames));
    println!("live channels in RAM       : {}", fmt_u64(bank.live_channels()));
    println!("allocated bytes            : {}", fmt_u64(bank.allocated_bytes()));
    println!("bytes per channel          : {:.6}", bank.bytes_per_channel());
    println!("bits per channel           : {} (quantized dB power, {} dB/code, 63.75 dB range below frame peak)", BITS_PER_CHANNEL, DB_STEP);
    println!("threads                    : {}", stats.threads);
    println!("passes                     : {}", stats.passes);
    println!("channels processed         : {}", fmt_u64(stats.channels_processed));
    println!("elapsed seconds            : {:.4}", stats.elapsed_secs);
    println!(
        "throughput                 : {:.0} channels/sec ({:.4} billion channels/sec)",
        stats.channels_per_sec(),
        stats.channels_per_sec() / 1e9
    );
    println!("frequency resolution @2.4 MHz   : {:.6} Hz", 2_400_000.0 / bpf);
    println!("frequency resolution @100 MHz   : {:.6} Hz", 100_000_000.0 / bpf);
    println!(
        "RSS before / after alloc   : {} / {} KiB (VmHWM after alloc {} KiB)",
        rss0, rss_alloc, hwm_alloc
    );
    println!("VmRSS                      : {} KiB ({})", rss, fmt_gib(rss));
    println!("VmHWM                      : {} KiB ({})", hwm, fmt_gib(hwm));
    if let Some(a) = mem_available_kib() {
        println!("MemAvailable now           : {} KiB ({})", a, fmt_gib(a));
    }
    println!(
        "code histogram             : code 255 (frame peak) {} channels, code 0 (floor) {} channels",
        fmt_u64(hist[255]),
        fmt_u64(hist[0])
    );
    println!("injected tones             : {}", bank.injections.len());
    for t in &v.tones {
        println!(
            "  {:<34} frame {:>10} expected pos {:>7} found pos {:>7} code {:>3} {}",
            t.label,
            t.frame,
            t.expected_position,
            t.found_position,
            t.code,
            if t.recovered { "recovered" } else { "MISSED" }
        );
    }
    println!("injected tones recovered   : {}/{}", v.tones_recovered(), v.tones.len());
    println!(
        "reference verification     : {} frames, {} channels compared code-by-code against scalar f64 DFT reference, {} mismatches",
        v.frames_checked,
        fmt_u64(v.channels_checked),
        v.mismatches
    );
    println!("max FFT vs DFT power error : {:.3e} relative", v.max_power_rel_err);
    println!("checksum                   : {:#018x}", stats.checksum);
    let _ = BYTES_PER_CHANNEL;
    if v.mismatches != 0 || v.tones_recovered() != v.tones.len() {
        return Err("verification failed".into());
    }
    Ok(())
}

fn parse_hz(s: &str) -> Result<f64, String> {
    let t = s.trim().to_ascii_lowercase();
    let (num, mult) = if let Some(x) = t.strip_suffix("mhz") {
        (x, 1e6)
    } else if let Some(x) = t.strip_suffix("khz") {
        (x, 1e3)
    } else if let Some(x) = t.strip_suffix("ghz") {
        (x, 1e9)
    } else if let Some(x) = t.strip_suffix("hz") {
        (x, 1.0)
    } else {
        (t.as_str(), 1.0)
    };
    num.parse::<f64>().map(|v| v * mult).map_err(|_| format!("invalid frequency '{s}'"))
}

fn cmd_scan(args: &[String]) -> Result<(), String> {
    let mut p = match flag(args, "--preset") {
        Some(name) => preset(name).ok_or_else(|| {
            format!(
                "unknown preset '{name}'. known: {}",
                PRESETS.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")
            )
        })?,
        None => preset("hi21").unwrap(),
    };
    if let Some(c) = flag(args, "--center") {
        p.center_hz = parse_hz(c)?;
    }
    if let Some(r) = flag(args, "--rate") {
        p.sample_rate_hz = parse_hz(r)?;
    }
    let format = match flag(args, "--format") {
        Some(f) => IqFormat::parse(f).ok_or_else(|| format!("unknown IQ format '{f}' (u8, i8, f32)"))?,
        None => p.format,
    };
    let threshold_db = match flag(args, "--threshold-db") {
        Some(s) => s.parse::<f64>().map_err(|_| "invalid --threshold-db".to_string())?,
        None => 8.0,
    };
    let opts = ScanOptions {
        iq_path: flag(args, "--iq").map(|s| s.to_string()),
        format,
        preset: p,
        cfg: parse_cfg(args)?,
        max_frames: parse_usize(args, "--frames", 16)?,
        top: parse_usize(args, "--top", 10)?,
        threshold_db,
    };
    let r = scan(&opts)?;
    print!("{}", format_scan(&r));
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let port = match flag(args, "--port") {
        Some(s) => s.parse::<u16>().map_err(|_| "invalid --port".to_string())?,
        None => 8791,
    };
    let frames = parse_usize(args, "--frames", 64)? as u64;
    let threads = parse_usize(args, "--threads", default_threads())?;
    serve(port, frames, parse_cfg(args)?, threads)
}

fn cmd_presets() -> Result<(), String> {
    for p in PRESETS {
        println!(
            "{:<18} centre {:>16.1} Hz  rate {:>12.0} S/s  {:<4} {}",
            p.name,
            p.center_hz,
            p.sample_rate_hz,
            p.format.name(),
            p.description
        );
    }
    Ok(())
}
