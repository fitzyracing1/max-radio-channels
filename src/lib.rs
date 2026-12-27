//! max-radio-channels: zero-dependency two-stage radio-telescope spectrometer.
//!
//! Zero external dependencies (Rust `std` only).

pub mod bank;
pub mod channelizer;
pub mod fft;
pub mod scan;
pub mod sdr;
pub mod server;

/// Resident set size of this process, in KiB.
///
/// Linux: `VmRSS` and `VmHWM` from `/proc/self/status`.
/// Windows: working set and peak working set from `K32GetProcessMemoryInfo`.
/// Returns `(rss, hwm)`; zeros when unavailable.
pub fn rss_kib() -> (u64, u64) {
    #[cfg(windows)]
    {
        win::process_memory_kib()
    }
    #[cfg(not(windows))]
    {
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
}

#[cfg(not(windows))]
fn parse_kib(rest: &str) -> u64 {
    rest.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()).unwrap_or(0)
}

#[cfg(not(windows))]
fn meminfo_kib(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return Some(parse_kib(rest));
        }
    }
    None
}

/// Available physical memory in KiB.
/// Linux: `MemAvailable` from `/proc/meminfo`. Windows: `ullAvailPhys` from `GlobalMemoryStatusEx`.
pub fn mem_available_kib() -> Option<u64> {
    #[cfg(windows)]
    {
        win::memory_status_kib().map(|(_, avail)| avail)
    }
    #[cfg(not(windows))]
    {
        meminfo_kib("MemAvailable:")
    }
}

/// Total physical memory in KiB.
/// Linux: `MemTotal` from `/proc/meminfo`. Windows: `ullTotalPhys` from `GlobalMemoryStatusEx`.
pub fn mem_total_kib() -> Option<u64> {
    #[cfg(windows)]
    {
        win::memory_status_kib().map(|(total, _)| total)
    }
    #[cfg(not(windows))]
    {
        meminfo_kib("MemTotal:")
    }
}

/// Minimal Win32 bindings (kernel32 only) so memory reporting and `auto-max` work on Windows.
#[cfg(windows)]
mod win {
    use core::ffi::c_void;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
    }

    /// `(total, available)` physical memory in KiB.
    pub fn memory_status_kib() -> Option<(u64, u64)> {
        let mut st = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `st` is a correctly sized, writable MEMORYSTATUSEX with dwLength set.
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        if ok == 0 {
            None
        } else {
            Some((st.ull_total_phys / 1024, st.ull_avail_phys / 1024))
        }
    }

    /// `(working set, peak working set)` in KiB.
    pub fn process_memory_kib() -> (u64, u64) {
        let mut c = ProcessMemoryCounters { cb: core::mem::size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
        // SAFETY: `c` is a correctly sized, writable PROCESS_MEMORY_COUNTERS with cb set;
        // GetCurrentProcess returns a pseudo-handle that needs no close.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok == 0 {
            (0, 0)
        } else {
            (c.working_set_size as u64 / 1024, c.peak_working_set_size as u64 / 1024)
        }
    }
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
