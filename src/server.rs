//! Minimal std-only HTTP server: dashboard, health, stats, peaks.

use crate::bank::Bank;
use crate::channelizer::{ChannelizerConfig, BITS_PER_CHANNEL, BYTES_PER_CHANNEL, DB_STEP};
use crate::scan::{json_str, peaks_json, scan, ScanOptions};
use crate::sdr::{preset, IqFormat};
use crate::{fmt_u64, rss_kib};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

pub struct ServerState {
    pub bank: Mutex<Bank>,
    pub threads: usize,
    pub scan: ScanOptions,
    pub last_stats: Mutex<String>,
}

fn stats_json(state: &ServerState) -> String {
    let bank = state.bank.lock().unwrap();
    let (rss, hwm) = rss_kib();
    let hist = bank.histogram(state.threads);
    let live = bank.live_channels();
    format!(
        "{{\"live_channels\":{},\"frames\":{},\"bins_per_frame\":{},\"coarse_channels\":{},\"fine_fft\":{},\"bytes_per_channel\":{},\"bits_per_channel\":{},\"db_per_code\":{},\"allocated_bytes\":{},\"peak_code_channels\":{},\"injected_tones\":{},\"threads\":{},\"vmrss_kib\":{},\"vmhwm_kib\":{},\"last_run\":{}}}",
        live,
        bank.frames,
        bank.cfg.bins_per_frame(),
        bank.cfg.m,
        bank.cfg.f,
        BYTES_PER_CHANNEL,
        BITS_PER_CHANNEL,
        DB_STEP,
        bank.allocated_bytes(),
        hist[255],
        bank.injections.len(),
        state.threads,
        rss,
        hwm,
        state.last_stats.lock().unwrap()
    )
}

fn dashboard(state: &ServerState) -> String {
    let bank = state.bank.lock().unwrap();
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>max-radio-channels</title>\
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;background:#0b1020;color:#e6ecff}}\
a{{color:#8ecbff}}code{{background:#1a2340;padding:0 .3rem;border-radius:4px}}</style></head><body>\
<h1>max-radio-channels</h1>\
<p>Two-stage radio-telescope spectrometer: polyphase filter bank ({m} coarse channels) + windowed fine FFT ({f}).</p>\
<p>Live channels in RAM: <b>{live}</b> ({frames} frames x {bpf} bins), {bpc} byte/channel ({bits} bits), {step} dB per code.</p>\
<ul><li><a href=\"/health\">/health</a></li><li><a href=\"/stats\">/stats</a></li><li><a href=\"/peaks\">/peaks</a></li></ul>\
</body></html>",
        m = bank.cfg.m,
        f = bank.cfg.f,
        live = fmt_u64(bank.live_channels()),
        frames = fmt_u64(bank.frames),
        bpf = bank.cfg.bins_per_frame(),
        bpc = BYTES_PER_CHANNEL,
        bits = BITS_PER_CHANNEL,
        step = DB_STEP,
    )
}

pub fn route(path: &str, state: &ServerState) -> (u16, &'static str, String) {
    match path {
        "/" => (200, "text/html; charset=utf-8", dashboard(state)),
        "/health" => (200, "application/json", "{\"status\":\"ok\",\"service\":\"max-radio-channels\"}".to_string()),
        "/stats" => (200, "application/json", stats_json(state)),
        "/peaks" => match scan(&state.scan) {
            Ok(r) => (200, "application/json", peaks_json(&r)),
            Err(e) => (500, "application/json", format!("{{\"error\":{}}}", json_str(&e))),
        },
        _ => (404, "application/json", "{\"error\":\"not found\"}".to_string()),
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

pub fn handle(mut stream: TcpStream, state: &ServerState) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() > 65536 {
            break;
        }
    }
    let req = String::from_utf8_lossy(&buf);
    let first = req.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/");
    let (status, ctype, body) = if method != "GET" && method != "HEAD" {
        (405, "text/plain; charset=utf-8", "method not allowed\n".to_string())
    } else {
        route(path, state)
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
        reason = reason(status),
        len = body.len()
    );
    stream.write_all(resp.as_bytes())?;
    if method != "HEAD" {
        stream.write_all(body.as_bytes())?;
    }
    Ok(())
}

pub fn default_scan_options() -> ScanOptions {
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

pub fn serve(port: u16, frames: u64, cfg: ChannelizerConfig, threads: usize) -> Result<(), String> {
    let mut bank = Bank::allocate(cfg, frames)?;
    let stats = bank.run(1, threads)?;
    let last = format!(
        "{{\"passes\":{},\"elapsed_secs\":{:.4},\"channels_per_sec\":{:.0}}}",
        stats.passes, stats.elapsed_secs, stats.channels_per_sec()
    );
    let state = Arc::new(ServerState {
        bank: Mutex::new(bank),
        threads,
        scan: default_scan_options(),
        last_stats: Mutex::new(last),
    });
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("bind failed: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    println!("max-radio-channels serving http://{addr}/");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle(s, &st);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}
