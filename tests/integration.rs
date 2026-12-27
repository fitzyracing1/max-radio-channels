use max_radio_channels::bank::Bank;
use max_radio_channels::channelizer::{Channelizer, ChannelizerConfig};
use max_radio_channels::fft::{naive_dft, FftPlan};
use max_radio_channels::scan::{scan, ScanOptions};
use max_radio_channels::sdr::{decode_iq, encode_u8, preset, synthesize, IqFormat, SkySignal, Tone};
use max_radio_channels::server::{handle, default_scan_options, ServerState};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

#[test]
fn fft_vs_naive_dft_complex() {
    let n = 256;
    let plan = FftPlan::new(n);
    let re: Vec<f64> = (0..n).map(|i| ((i * 37) % 23) as f64 / 11.0 - 1.0).collect();
    let im: Vec<f64> = (0..n).map(|i| ((i * 53) % 19) as f64 / 9.0 - 1.0).collect();
    let (dr, di) = naive_dft(&re, &im);
    let (mut fr, mut fi) = (re.clone(), im.clone());
    plan.forward(&mut fr, &mut fi);
    for k in 0..n {
        assert!((fr[k] - dr[k]).abs() < 1e-8);
        assert!((fi[k] - di[k]).abs() < 1e-8);
    }
}

#[test]
fn channelizer_tone_and_reference() {
    let cfg = ChannelizerConfig::default();
    let mut c = Channelizer::new(cfg.clone()).unwrap();
    let n = cfg.samples_per_frame();
    let total = cfg.bins_per_frame() as f64;
    let units = -1234.0;
    let re: Vec<f64> = (0..n).map(|i| (std::f64::consts::TAU * units / total * i as f64).cos()).collect();
    let im: Vec<f64> = (0..n).map(|i| (std::f64::consts::TAU * units / total * i as f64).sin()).collect();
    c.process_frame(&re, &im);
    let r = c.process_frame_reference(&re, &im);
    for i in 0..r.len() {
        assert!((c.power[i] - r[i]).abs() <= 1e-8 * r[i].max(1e-9));
    }
}

#[test]
fn rtl_u8_decode() {
    let sig = SkySignal { tones: vec![Tone::cw(0.05, 0.4)], noise_sigma: 0.0, seed: 1 };
    let (re, im) = synthesize(&sig, 0, 32);
    let bytes = encode_u8(&re, &im);
    let (dr, _) = decode_iq(&bytes, IqFormat::U8);
    assert_eq!(dr.len(), 32);
    assert!((dr[0] - re[0]).abs() < 0.01);
}

#[test]
fn bank_determinism_and_verification() {
    let cfg = ChannelizerConfig { m: 32, taps: 6, f: 128, window: max_radio_channels::fft::Window::BlackmanHarris };
    let mut a = Bank::allocate(cfg.clone(), 9).unwrap();
    let mut b = Bank::allocate(cfg, 9).unwrap();
    a.run(1, 1).unwrap();
    b.run(1, 5).unwrap();
    assert_eq!(a.data, b.data);
    let v = b.verify(3).unwrap();
    assert_eq!(v.mismatches, 0);
    assert_eq!(v.tones_recovered(), v.tones.len());
}

#[test]
fn scan_synthetic() {
    let o = ScanOptions {
        iq_path: None,
        format: IqFormat::U8,
        preset: preset("seti-l").unwrap(),
        cfg: ChannelizerConfig::default(),
        max_frames: 4,
        top: 12,
        threshold_db: 8.0,
    };
    let r = scan(&o).unwrap();
    assert!(!r.peaks.is_empty());
}

fn request(addr: std::net::SocketAddr, path: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset && !buf.is_empty() => break,
            Err(e) => panic!("read failed: {e}"),
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn http_endpoints() {
    let mut bank = Bank::allocate(ChannelizerConfig::default(), 2).unwrap();
    bank.run(1, 2).unwrap();
    let state = Arc::new(ServerState {
        bank: Mutex::new(bank),
        threads: 2,
        scan: default_scan_options(),
        last_stats: Mutex::new("null".into()),
    });
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = Arc::clone(&state);
    thread::spawn(move || {
        for _ in 0..5 {
            if let Ok((s, _)) = listener.accept() {
                let _ = handle(s, &st);
            }
        }
    });
    let root = request(addr, "/");
    assert!(root.contains("200 OK"));
    assert!(root.contains("max-radio-channels"));
    let health = request(addr, "/health");
    assert!(health.contains("\"status\":\"ok\""));
    let stats = request(addr, "/stats");
    assert!(stats.contains("\"live_channels\":"));
    assert!(stats.contains("\"bytes_per_channel\":1"));
    let peaks = request(addr, "/peaks");
    assert!(peaks.contains("\"peaks\":["));
    let missing = request(addr, "/nope");
    assert!(missing.contains("404"));
}
