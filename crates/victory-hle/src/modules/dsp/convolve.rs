//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048, computed via a
//! 1024-point real-to-complex / complex-to-real FFT ([`super::fft`]). How the
//! hardware scales its result is not known; `dsp::GAIN` makes up for it.

use super::BLOCK_SIZE;
use super::fft::{
    CFFT_HALF, FFT_SIZE, HALF_BINS, Spectrum, bit_reverse_swap, c2r_pack, fft_plan, fft1024,
    pack_zero_padded_input, r2c_unpack,
};

const TRAILER: u32 = 0xFFFF_ACE1;

/// Circular ring index `delay` partitions behind `head` (`0 <= delay < len`).
#[inline(always)]
fn ring_slot(head: usize, len: usize, delay: usize) -> usize {
    debug_assert!(head < len && delay < len);
    if head >= delay {
        head - delay
    } else {
        head + len - delay
    }
}

#[inline(always)]
fn ring_next(head: usize, len: usize) -> usize {
    debug_assert!(head < len);
    if head + 1 == len { 0 } else { head + 1 }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins in aligned SoA form.
    ir_partitions: Vec<Spectrum>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    ring: Vec<Spectrum>,
    head: usize,
    fft_buf: Box<Spectrum>,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(FFT_SIZE) {
            return None;
        }
        let mut blocks = ir.len() / FFT_SIZE;
        if ir[(blocks - 1) * FFT_SIZE].to_bits() == TRAILER {
            blocks -= 1;
        }
        // Trailing windows of zeros add nothing.
        while blocks > 0
            && ir[(blocks - 1) * FFT_SIZE..blocks * FFT_SIZE]
                .iter()
                .all(|&v| v == 0.0)
        {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut ir_partitions = Vec::with_capacity(parts);
        for k in 0..blocks {
            let block = &ir[k * FFT_SIZE..(k + 1) * FFT_SIZE];
            let mut spec = Spectrum::ZERO;
            for bin in 0..HALF_BINS {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // A non-finite value is not response data; leave it out.
                spec.re[bin] = if r.is_finite() { r } else { 0.0 };
                spec.im[bin] = if i.is_finite() { i } else { 0.0 };
            }
            ir_partitions.push(spec);
        }
        if ir_partitions.is_empty() {
            ir_partitions.push(Spectrum::ZERO);
        }
        Some(Self {
            ir_partitions,
            parts,
            ring: vec![Spectrum::ZERO; parts],
            head: 0,
            fft_buf: Box::new(Spectrum::ZERO),
            quiet: usize::MAX,
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, scaled by
    /// `gain` and linearly ramped by `gains` across the block.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32, gains: [f32; 2]) {
        let input: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
        let output: &mut [f32; BLOCK_SIZE] = (&mut output[..BLOCK_SIZE]).try_into().unwrap();

        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        let n = self.parts;
        let head = self.head;
        let plan = fft_plan();
        if silent {
            self.ring[head].re.fill(0.0);
            self.ring[head].im.fill(0.0);
            if self.quiet >= n {
                self.head = ring_next(head, n);
                output.fill(0.0);
                return;
            }
        } else {
            pack_zero_padded_input(input, &mut self.fft_buf, plan);
            fft1024::<false, true>(&mut self.fft_buf, plan);
            r2c_unpack(&self.fft_buf, &mut self.ring[head], plan);
        }

        // sum over k of X[t-k] * H[k]
        {
            let x0 = &self.ring[head];
            let h0 = &self.ir_partitions[0];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] = x0.re[b] * h0.re[b] - x0.im[b] * h0.im[b];
                self.fft_buf.im[b] = x0.re[b] * h0.im[b] + x0.im[b] * h0.re[b];
            }
        }
        for k in 1..n {
            let x_part = &self.ring[ring_slot(head, n, k)];
            let ir_part = &self.ir_partitions[k];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] +=
                    x_part.re[b] * ir_part.re[b] - x_part.im[b] * ir_part.im[b];
                self.fft_buf.im[b] +=
                    x_part.re[b] * ir_part.im[b] + x_part.im[b] * ir_part.re[b];
            }
        }
        self.head = ring_next(head, n);

        // Nyquist stays 0; pack into 1024-pt complex spectrum and run IFFT.
        c2r_pack(&mut self.fft_buf, plan);
        bit_reverse_swap(&mut self.fft_buf, plan);
        fft1024::<true, false>(&mut self.fft_buf, plan);

        let scale = gain / FFT_SIZE as f32;
        let gain_start = gains[0] * scale;
        let gain_step = (gains[1] - gains[0]) * scale / (BLOCK_SIZE as f32);
        for j in 0..CFFT_HALF {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let g0 = gain_start + gain_step * (i0 as f32);
            let g1 = gain_start + gain_step * (i1 as f32);
            output[i0] = self.fft_buf.re[CFFT_HALF + j] * g0;
            output[i1] = self.fft_buf.im[CFFT_HALF + j] * g1;
        }
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // One window more than the response has blocks: its first half holds the last block.
    let blocks = ir.len().div_ceil(BLOCK_SIZE) + 1;
    let mut out = vec![0f32; (blocks + 1) * FFT_SIZE];
    let plan = fft_plan();
    let mut buf = Box::new(Spectrum::ZERO);
    let mut spec = Spectrum::ZERO;
    for k in 0..blocks {
        for j in 0..CFFT_HALF {
            let t0 = (k * BLOCK_SIZE + 2 * j) as isize - BLOCK_SIZE as isize;
            let t1 = t0 + 1;
            buf.re[j] = if t0 >= 0 && (t0 as usize) < ir.len() {
                ir[t0 as usize]
            } else {
                0.0
            };
            buf.im[j] = if t1 >= 0 && (t1 as usize) < ir.len() {
                ir[t1 as usize]
            } else {
                0.0
            };
        }
        for j in CFFT_HALF..HALF_BINS {
            let t0 = (k * BLOCK_SIZE + 2 * j) as isize - BLOCK_SIZE as isize;
            let t1 = t0 + 1;
            buf.re[j] = if t0 >= 0 && (t0 as usize) < ir.len() {
                ir[t0 as usize]
            } else {
                0.0
            };
            buf.im[j] = if t1 >= 0 && (t1 as usize) < ir.len() {
                ir[t1 as usize]
            } else {
                0.0
            };
        }
        bit_reverse_swap(&mut buf, plan);
        fft1024::<false, false>(&mut buf, plan);
        r2c_unpack(&buf, &mut spec, plan);
        for bin in 0..HALF_BINS {
            out[k * FFT_SIZE + 2 * bin] = spec.re[bin];
            out[k * FFT_SIZE + 2 * bin + 1] = if bin == 0 { 0.0 } else { spec.im[bin] };
        }
    }
    out[blocks * FFT_SIZE] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp())
            .collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..BLOCK_SIZE * 5)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0)
            .collect();
        let mut got = vec![0f32; BLOCK_SIZE * 5];
        for (i, o) in input.chunks(BLOCK_SIZE).zip(got.chunks_mut(BLOCK_SIZE)) {
            c.process(i, o, 1.0, [1.0, 1.0]);
        }
        for n in 0..BLOCK_SIZE * 5 {
            let want: f32 = (0..=n)
                .filter(|&m| n - m < ir.len())
                .map(|m| input[m] * ir[n - m])
                .sum();
            assert!(
                (got[n] - want).abs() < 2e-3,
                "sample {n}: {} vs {want}",
                got[n]
            );
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; BLOCK_SIZE];
        for _ in 0..4 {
            c.process(&[0.0; BLOCK_SIZE], &mut out, 1.0, [1.0, 1.0]);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn real_fft_matches_2048_reference_across_partitions() {
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_f32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        let gain_schedule = [
            [1.0f32, 1.0],
            [0.25, 0.75],
            [1.0, 0.0],
            [0.0, 1.0],
            [-0.5, 1.25],
        ];
        for &num_partitions in &[1usize, 2, 3, 5, 8, 13] {
            let ir_time: Vec<f32> = (0..num_partitions * BLOCK_SIZE)
                .map(|_| next_f32() * 0.05)
                .collect();
            let ir_freq = layout(&ir_time);
            let mut conv = Convolver::new(&ir_freq).unwrap();
            let blocks = num_partitions * 2 + 2;
            let mut all_in = Vec::with_capacity(blocks * BLOCK_SIZE);
            let mut got = vec![0.0f32; blocks * BLOCK_SIZE];
            for b in 0..blocks {
                let mut blk = vec![0.0f32; BLOCK_SIZE];
                for s in &mut blk {
                    *s = next_f32();
                }
                all_in.extend_from_slice(&blk);
                let gains = gain_schedule[b % gain_schedule.len()];
                conv.process(
                    &blk,
                    &mut got[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE],
                    2.0,
                    gains,
                );
            }
            for b in 0..blocks {
                let gains = gain_schedule[b % gain_schedule.len()];
                let step = (gains[1] - gains[0]) / BLOCK_SIZE as f32;
                for i in 0..BLOCK_SIZE {
                    let n = b * BLOCK_SIZE + i;
                    let direct: f32 = (0..=n)
                        .filter(|&m| n - m < ir_time.len())
                        .map(|m| all_in[m] * ir_time[n - m])
                        .sum();
                    let want = direct * 2.0 * (gains[0] + step * i as f32);
                    assert!(
                        (got[n] - want).abs() < 5e-3,
                        "partitions={num_partitions} block={b} i={i}: {} vs {want}",
                        got[n]
                    );
                }
            }
        }
    }
}
