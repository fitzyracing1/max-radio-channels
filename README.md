# max-radio-channels

A zero-dependency Rust radio-telescope spectrometer that packs as many live time-frequency channels as fit in RAM.

It is a two-stage channelizer:

1. **Coarse stage:** a critically sampled 64-channel polyphase filter bank (PFB) with 8 taps per branch.
2. **Fine stage:** a 256-point Hann-windowed FFT on each coarse sub-band.

One spectrometer frame therefore has **64 × 256 = 16,384 frequency bins**. The live channel bank stores successive frames, so it holds `frames × 16,384` live time-frequency channels. Each live channel is one byte: 8-bit quantized power in dB, with **0.25 dB per code**. Code 255 is the frame peak, and each step down is 0.25 dB, down to 63.75 dB below the peak. That is **1.000 byte/channel**.

## Verified `auto-max` benchmark

Command: `./target/release/max-radio-channels auto-max --passes 1` (exit code 0), run on this machine on Dec 27, 2026.

| Metric | Value |
| --- | --- |
| Channelizer | two-stage PFB (64 coarse channels, 8 taps/branch) + 256-point Hann fine FFT |
| Frequency bins per frame | 16,384 |
| Spectrometer frames | 329,926 |
| **Live channels in RAM** | **5,405,507,584** |
| Allocated bytes | 5,408,146,992 |
| Bytes per channel | 1.000000 |
| Bits per channel | 8 (quantized dB power, 0.25 dB/code) |
| Threads | 8 |
| Passes | 1 |
| Channels processed | 5,405,507,584 |
| Elapsed | 43.7175 s |
| Throughput | 123,646,225 channels/sec (0.1236 billion channels/sec) |
| Frequency resolution @ 2.4 MHz | 146.484375 Hz |
| Frequency resolution @ 100 MHz | 6103.515625 Hz |
| VmRSS | 5,285,672 KiB (5.04 GiB) |
| VmHWM | 5,289,780 KiB (5.04 GiB) |
| Reference verification | 19 frames, 311,296 channels compared code by code against a scalar f64 DFT reference, **0 mismatches** |
| Max FFT vs DFT power error | 1.586e-11 relative |
| **Injected tones recovered** | **11/11 (100%)** |
| Checksum | 0x174ffd5c5a3edac1 |

`auto-max` sized the bank from memory available at the time: MemAvailable 8.52 GiB of 15.63 GiB, target fraction 0.65, budget 5.54 GiB, scratch reserve 0.50 GiB. The live channel count therefore depends on free memory when the command runs.

The 11 injected tones are CW tones at DC, positive and negative offsets, a coarse-channel centre, a coarse-channel edge, both band edges, a weak tone, and one drifted tone (+2 channels/frame). A tone counts as recovered when the strongest stored channel near its predicted position is at least 6 dB above the frame median and matches the scalar DFT reference peak. CW tones must land exactly on the predicted channel. The drifted tone may land within its drift span plus one channel. At a coarse-channel edge (a PFB crossover bin, where the two band edges of an even coarse channel fold into one bin), a CW tone may land one packed channel away. In this run the coarse-channel edge tone was expected at position 9345 and found at 9344, within that tolerance.

`cargo test --release`: 28 passed, 0 failed (22 library tests + 6 integration tests).

## Build

```sh
cargo build --release
cargo test --release
```

## CLI

```text
max-radio-channels auto-max [--passes P] [--mem-fraction 0.65] [--threads T] [--coarse M] [--fine F] [--taps K]
max-radio-channels bench --channels <N|100m|1b|2b> [--passes P] [--threads T] [--coarse M] [--fine F] [--taps K]
max-radio-channels scan [--iq FILE --format u8|i8|f32] [--preset NAME] [--center HZ] [--rate HZ]
                        [--frames N] [--top N] [--threshold-db D] [--coarse M] [--fine F]
max-radio-channels serve [--port P] [--frames N] [--threads T]
max-radio-channels presets
```

- `auto-max`: allocate as many frames as fit in a fraction of available memory (default 0.65, allowed 0.05 to 0.80), channelize them, then verify.
- `bench`: same run and verification for a requested channel count (default 100,000,000).
- `scan`: channelize an IQ file, or a synthetic sky sweep if no file is given, integrate frames, and list the strongest peaks with SNR relative to the median integrated power.
- `serve`: HTTP server (default port 8791) with `/` (dashboard), `/health`, `/stats`, and `/peaks` (JSON).
- `presets`: list the built-in observation presets: `hi21`, `oh`, `pulsar-b0329+54`, `seti-l`, `rtlsdr-v4`, `wideband-100m`.

Both `auto-max` and `bench` exit non-zero if verification finds any reference mismatch or misses any injected tone.

## IQ input formats

`scan --iq FILE` reads interleaved I/Q samples:

- `u8`: RTL-SDR / RTL-SDR Blog V4 default, unsigned offset binary, `(x - 127.5) / 127.5`
- `i8`: signed 8-bit, `x / 128`
- `f32`: little-endian 32-bit float

## License

MIT. See [LICENSE](LICENSE).
