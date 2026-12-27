//! max-radio-channels: zero-dependency two-stage radio-telescope spectrometer.
//!
//! Zero external dependencies (Rust `std` only).

pub mod bank;
pub mod channelizer;
pub mod fft;
pub mod scan;
pub mod sdr;
pub mod server;

/// Resident set size of this process, in KiB, from `/proc/self/status`.
/// Returns `(VmRSS, VmHWM)`; zeros when `/proc` is unavailable.
pub fn rss_kib() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss = 0;
    let mut hwm = 0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = parse_kib(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = parse_kib(rest);
        }
    }
    (rss, hwm)
}

fn parse_kib(rest: &str) -> u64 {
    rest.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()).unwrap_or(0)
}

fn meminfo_kib(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return Some(parse_kib(rest));
        }
    }
    None
}

/// `MemAvailable` from `/proc/meminfo`, in KiB.
pub fn mem_available_kib() -> Option<u64> {
    meminfo_kib("MemAvailable:")
}

/// `MemTotal` from `/proc/meminfo`, in KiB.
pub fn mem_total_kib() -> Option<u64> {
    meminfo_kib("MemTotal:")
}

pub fn fmt_u64(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn fmt_gib(kib: u64) -> String {
    format!("{:.2} GiB", kib as f64 / 1024.0 / 1024.0)
}
