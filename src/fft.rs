//! Iterative radix-2 FFT (f64) with precomputed twiddles, plus a naive DFT reference.

use std::f64::consts::PI;

/// Precomputed plan for one power-of-two transform size.
#[derive(Clone, Debug)]
pub struct FftPlan {
    pub n: usize,
    rev: Vec<u32>,
    /// Twiddles for the forward transform, laid out per stage.
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl FftPlan {
    pub fn new(n: usize) -> Self {
        assert!(n >= 1 && n.is_power_of_two(), "FFT size must be a power of two");
        let bits = n.trailing_zeros();
        let rev = (0..n)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    (i as u32).reverse_bits() >> (32 - bits)
                }
            })
            .collect();
        let mut tw_re = Vec::with_capacity(n);
        let mut tw_im = Vec::with_capacity(n);
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            for j in 0..half {
                let ang = -2.0 * PI * j as f64 / len as f64;
                tw_re.push(ang.cos());
                tw_im.push(ang.sin());
            }
            len *= 2;
        }
        FftPlan { n, rev, tw_re, tw_im }
    }

    /// In-place forward FFT (negative exponent).
    pub fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        self.transform(re, im, false);
    }

    /// In-place inverse FFT, scaled by 1/n.
    pub fn inverse(&self, re: &mut [f64], im: &mut [f64]) {
        self.transform(re, im, true);
        let s = 1.0 / self.n as f64;
        for v in re.iter_mut() {
            *v *= s;
        }
        for v in im.iter_mut() {
            *v *= s;
        }
    }

    fn transform(&self, re: &mut [f64], im: &mut [f64], invert: bool) {
        let n = self.n;
        assert_eq!(re.len(), n);
        assert_eq!(im.len(), n);
        for i in 0..n {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        let mut base = 0;
        while len <= n {
            let half = len / 2;
            let mut start = 0;
            while start < n {
                for j in 0..half {
                    let wr = self.tw_re[base + j];
                    let mut wi = self.tw_im[base + j];
                    if invert {
                        wi = -wi;
                    }
                    let a = start + j;
                    let b = a + half;
                    let xr = re[b] * wr - im[b] * wi;
                    let xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
                start += len;
            }
            base += half;
            len *= 2;
        }
    }
}

/// Direct O(n^2) DFT, the independent reference.
pub fn naive_dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    let mut out_re = vec![0.0; n];
    let mut out_im = vec![0.0; n];
    for k in 0..n {
        let mut sr = 0.0;
        let mut si = 0.0;
        for t in 0..n {
            let ang = -2.0 * PI * (k * t % n) as f64 / n as f64;
            let (s, c) = ang.sin_cos();
            sr += re[t] * c - im[t] * s;
            si += re[t] * s + im[t] * c;
        }
        out_re[k] = sr;
        out_im[k] = si;
    }
    (out_re, out_im)
}

/// Single DFT bin k of a complex sequence (reference).
pub fn dft_bin(re: &[f64], im: &[f64], k: usize) -> (f64, f64) {
    let n = re.len();
    let mut sr = 0.0;
    let mut si = 0.0;
    for t in 0..n {
        let ang = -2.0 * PI * (k * t % n) as f64 / n as f64;
        let (s, c) = ang.sin_cos();
        sr += re[t] * c - im[t] * s;
        si += re[t] * s + im[t] * c;
    }
    (sr, si)
}

/// Window functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Rect,
    Hann,
    BlackmanHarris,
}

impl Window {
    pub fn parse(s: &str) -> Option<Window> {
        match s {
            "rect" | "rectangular" => Some(Window::Rect),
            "hann" => Some(Window::Hann),
            "bh" | "blackman-harris" | "blackmanharris" => Some(Window::BlackmanHarris),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Window::Rect => "rectangular",
            Window::Hann => "hann",
            Window::BlackmanHarris => "blackman-harris",
        }
    }

    /// Periodic window of length n (the form used in spectral analysis).
    pub fn coefficients(&self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let x = 2.0 * PI * i as f64 / n as f64;
                match self {
                    Window::Rect => 1.0,
                    Window::Hann => 0.5 - 0.5 * x.cos(),
                    Window::BlackmanHarris => {
                        0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
                    }
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_err(n: usize) -> f64 {
        let plan = FftPlan::new(n);
        let mut re: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 / 50.0 - 1.0).collect();
        let mut im: Vec<f64> = (0..n).map(|i| ((i * 104729) % 97) as f64 / 48.0 - 1.0).collect();
        let (dr, di) = naive_dft(&re, &im);
        plan.forward(&mut re, &mut im);
        let mut e: f64 = 0.0;
        for k in 0..n {
            e = e.max((re[k] - dr[k]).abs()).max((im[k] - di[k]).abs());
        }
        e
    }

    #[test]
    fn fft_matches_naive_dft() {
        for n in [1, 2, 4, 8, 16, 64, 256, 1024] {
            let e = max_err(n);
            assert!(e < 1e-9 * n as f64, "n={n} err={e}");
        }
    }

    #[test]
    fn fft_roundtrip() {
        let n = 128;
        let plan = FftPlan::new(n);
        let re0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let im0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos()).collect();
        let (mut re, mut im) = (re0.clone(), im0.clone());
        plan.forward(&mut re, &mut im);
        plan.inverse(&mut re, &mut im);
        for i in 0..n {
            assert!((re[i] - re0[i]).abs() < 1e-12);
            assert!((im[i] - im0[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn tone_lands_in_bin() {
        let n = 64;
        let k = 13;
        let plan = FftPlan::new(n);
        let mut re: Vec<f64> = (0..n).map(|t| (2.0 * PI * k as f64 * t as f64 / n as f64).cos()).collect();
        let mut im: Vec<f64> = (0..n).map(|t| (2.0 * PI * k as f64 * t as f64 / n as f64).sin()).collect();
        plan.forward(&mut re, &mut im);
        let p: Vec<f64> = (0..n).map(|i| re[i] * re[i] + im[i] * im[i]).collect();
        let peak = (0..n).max_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap()).unwrap();
        assert_eq!(peak, k);
        assert!((p[k] - (n * n) as f64).abs() < 1e-6);
    }

    #[test]
    fn windows_shape() {
        let h = Window::Hann.coefficients(8);
        assert!(h[0].abs() < 1e-12);
        assert!((h[4] - 1.0).abs() < 1e-12);
        let r = Window::Rect.coefficients(8);
        assert!(r.iter().all(|&v| v == 1.0));
        assert_eq!(Window::parse("bh"), Some(Window::BlackmanHarris));
    }
}
