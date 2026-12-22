use crate::asynchro::step_index;
use crate::asynchro_sinc::{
    interp_cubic, interp_cubic_weights, interp_lin, interp_lin_weights, SincInterpolationType,
};
use crate::error::{CpuFeature, MissingCpuFeature};
use crate::interpolation::{get_nearest_times_2, get_nearest_times_4};
use crate::sinc::make_sincs;
use crate::sinc_interpolator::{AlignedBuf, SincInterpolator};
use crate::windows::WindowFunction;
use crate::Sample;
use audioadapter::AdapterMut;
use core::arch::x86_64::{
    __m256, __m256d, _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_extractf128_pd,
    _mm256_extractf128_ps,
};
use core::arch::x86_64::{
    _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
    _mm256_setzero_pd, _mm256_storeu_pd, _mm_add_pd, _mm_hadd_pd, _mm_store_sd,
};
use core::arch::x86_64::{
    _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps, _mm_add_ps, _mm_hadd_ps, _mm_store_ss,
};
use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

/// Collection of CPU features required for this interpolator.
static FEATURES: &[CpuFeature] = &[CpuFeature::Avx, CpuFeature::Fma];

/// Runtime-length fallback with 4 accumulators; handles sinc lengths not in {64, 128, 256}.
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn dot_avx_f32_dyn(wave: &[f32], index: usize, sinc: &[f32], length: usize) -> f32 {
    let wave_cut = &wave[index..(index + length)];
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 32 {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wave_cut.get_unchecked(idx)),
            _mm256_loadu_ps(sinc.get_unchecked(idx)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wave_cut.get_unchecked(idx + 8)),
            _mm256_loadu_ps(sinc.get_unchecked(idx + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wave_cut.get_unchecked(idx + 16)),
            _mm256_loadu_ps(sinc.get_unchecked(idx + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wave_cut.get_unchecked(idx + 24)),
            _mm256_loadu_ps(sinc.get_unchecked(idx + 24)),
            acc3,
        );
        idx += 32;
    }
    for _ in 0..(length % 32) / 8 {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wave_cut.get_unchecked(idx)),
            _mm256_loadu_ps(sinc.get_unchecked(idx)),
            acc0,
        );
        idx += 8;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let acc_high = _mm256_extractf128_ps(acc, 1);
    let acc_low = _mm_add_ps(acc_high, _mm256_castps256_ps128(acc));
    let temp2 = _mm_hadd_ps(acc_low, acc_low);
    let temp1 = _mm_hadd_ps(temp2, temp2);
    let mut result = 0.0f32;
    _mm_store_ss(&mut result, temp1);
    result
}

/// Runtime-length fallback for f64; handles sinc lengths not in {64, 128, 256}.
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn dot_avx_f64_dyn(wave: &[f64], index: usize, sinc: &[f64], length: usize) -> f64 {
    let wave_cut = &wave[index..(index + length)];
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 16 {
        acc0 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wave_cut.get_unchecked(idx)),
            _mm256_loadu_pd(sinc.get_unchecked(idx)),
            acc0,
        );
        acc1 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wave_cut.get_unchecked(idx + 4)),
            _mm256_loadu_pd(sinc.get_unchecked(idx + 4)),
            acc1,
        );
        acc2 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wave_cut.get_unchecked(idx + 8)),
            _mm256_loadu_pd(sinc.get_unchecked(idx + 8)),
            acc2,
        );
        acc3 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wave_cut.get_unchecked(idx + 12)),
            _mm256_loadu_pd(sinc.get_unchecked(idx + 12)),
            acc3,
        );
        idx += 16;
    }
    for _ in 0..(length % 16) / 4 {
        acc0 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wave_cut.get_unchecked(idx)),
            _mm256_loadu_pd(sinc.get_unchecked(idx)),
            acc0,
        );
        idx += 4;
    }
    let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    let acc_high = _mm256_extractf128_pd(acc, 1);
    let temp2 = _mm_add_pd(acc_high, _mm256_castpd256_pd128(acc));
    let temp1 = _mm_hadd_pd(temp2, temp2);
    let mut result = 0.0f64;
    _mm_store_sd(&mut result, temp1);
    result
}

/// Trait governing what can be done with an AvxSample.
pub trait AvxSample: Sized + Send {
    /// Compute the dot product of `wave[index..]` with `sinc` using AVX instructions.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `wave[index..index+length]` and `sinc[..length]` are
    /// valid, and that `length` is a multiple of 8.
    unsafe fn get_sinc_dot_product_unsafe(
        wave: &[Self],
        index: usize,
        sinc: &[Self],
        length: usize,
    ) -> Self;

    /// Compute `out[..length] += scale * input[..length]` using AVX instructions.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `out[..length]` and `input[..length]` are valid,
    /// and that `length` is a multiple of 8.
    unsafe fn accumulate_scaled_unsafe(
        out: &mut [Self],
        scale: Self,
        input: &[Self],
        length: usize,
    );

    /// Whole-chunk AVX+FMA sinc interpolation loop for `Cubic` and `Linear` modes.
    ///
    /// Returns `Some(updated_idx)` if the chunk was processed, or `None` to fall back
    /// to the generic loop.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn process_chunk_unsafe(
        _sincs: &[AlignedBuf<Self>],
        _length: usize,
        _nbr_sincs: usize,
        _interpolation: SincInterpolationType,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<Self>],
        _wave_out: &mut dyn AdapterMut<Self>,
        _output_offset: usize,
        _combined: &mut [Self],
    ) -> Option<f64> {
        None
    }
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn hsum_pd(acc: __m256d) -> f64 {
    let acc_high = _mm256_extractf128_pd(acc, 1);
    let temp2 = _mm_add_pd(acc_high, _mm256_castpd256_pd128(acc));
    let temp1 = _mm_hadd_pd(temp2, temp2);
    let mut result = 0.0f64;
    _mm_store_sd(&mut result, temp1);
    result
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn hsum_ps(acc: __m256) -> f32 {
    let acc_high = _mm256_extractf128_ps(acc, 1);
    let acc_low = _mm_add_ps(acc_high, _mm256_castps256_ps128(acc));
    let temp2 = _mm_hadd_ps(acc_low, acc_low);
    let temp1 = _mm_hadd_ps(temp2, temp2);
    let mut result = 0.0f32;
    _mm_store_ss(&mut result, temp1);
    result
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn dot_2ch_avx_f64(
    w0: &[f64],
    w1: &[f64],
    index: usize,
    sinc: &[f64],
    length: usize,
) -> (f64, f64) {
    let w0_cut = &w0[index..index + length];
    let w1_cut = &w1[index..index + length];
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    let mut b1 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 8 {
        let s0 = _mm256_loadu_pd(sinc.get_unchecked(idx));
        let s1 = _mm256_loadu_pd(sinc.get_unchecked(idx + 4));
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx)), s0, a0);
        b0 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx)), s0, b0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx + 4)), s1, a1);
        b1 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx + 4)), s1, b1);
        idx += 8;
    }
    (
        hsum_pd(_mm256_add_pd(a0, a1)),
        hsum_pd(_mm256_add_pd(b0, b1)),
    )
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn dot_2ch_avx_f32(
    w0: &[f32],
    w1: &[f32],
    index: usize,
    sinc: &[f32],
    length: usize,
) -> (f32, f32) {
    let w0_cut = &w0[index..index + length];
    let w1_cut = &w1[index..index + length];
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 16 {
        let s0 = _mm256_loadu_ps(sinc.get_unchecked(idx));
        let s1 = _mm256_loadu_ps(sinc.get_unchecked(idx + 8));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), s0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), s0, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx + 8)), s1, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx + 8)), s1, b1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let s0 = _mm256_loadu_ps(sinc.get_unchecked(idx));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), s0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), s0, b0);
    }
    (
        hsum_ps(_mm256_add_ps(a0, a1)),
        hsum_ps(_mm256_add_ps(b0, b1)),
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cubic_fused_2ch_f64(
    w0_buf: &[f64],
    w1_buf: &[f64],
    base: usize,
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    s3: &[f64],
    weights: [f64; 4],
    length: usize,
) -> (f64, f64) {
    let w0_cut = &w0_buf[base..base + length];
    let w1_cut = &w1_buf[base..base + length];
    let c0 = _mm256_set1_pd(weights[0]);
    let c1 = _mm256_set1_pd(weights[1]);
    let c2 = _mm256_set1_pd(weights[2]);
    let c3 = _mm256_set1_pd(weights[3]);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    let mut b1 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 8 {
        let mut f0 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx)));
        let mut f1 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx + 4)));
        f0 = _mm256_fmadd_pd(c1, _mm256_loadu_pd(s1.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c1, _mm256_loadu_pd(s1.get_unchecked(idx + 4)), f1);
        f0 = _mm256_fmadd_pd(c2, _mm256_loadu_pd(s2.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c2, _mm256_loadu_pd(s2.get_unchecked(idx + 4)), f1);
        f0 = _mm256_fmadd_pd(c3, _mm256_loadu_pd(s3.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c3, _mm256_loadu_pd(s3.get_unchecked(idx + 4)), f1);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx)), f0, b0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx + 4)), f1, a1);
        b1 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx + 4)), f1, b1);
        idx += 8;
    }
    (
        hsum_pd(_mm256_add_pd(a0, a1)),
        hsum_pd(_mm256_add_pd(b0, b1)),
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cubic_fused_2ch_f32(
    w0_buf: &[f32],
    w1_buf: &[f32],
    base: usize,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    weights: [f32; 4],
    length: usize,
) -> (f32, f32) {
    let w0_cut = &w0_buf[base..base + length];
    let w1_cut = &w1_buf[base..base + length];
    let c0 = _mm256_set1_ps(weights[0]);
    let c1 = _mm256_set1_ps(weights[1]);
    let c2 = _mm256_set1_ps(weights[2]);
    let c3 = _mm256_set1_ps(weights[3]);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 16 {
        let mut f0 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx)));
        let mut f1 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx + 8)));
        f0 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx + 8)), f1);
        f0 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx + 8)), f1);
        f0 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx + 8)), f1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), f0, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx + 8)), f1, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx + 8)), f1, b1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let mut f0 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx)));
        f0 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx)), f0);
        f0 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx)), f0);
        f0 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx)), f0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), f0, b0);
    }
    (
        hsum_ps(_mm256_add_ps(a0, a1)),
        hsum_ps(_mm256_add_ps(b0, b1)),
    )
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn combine_4_avx_f64(
    combined: &mut [f64],
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    s3: &[f64],
    weights: [f64; 4],
    length: usize,
) {
    let c0 = _mm256_set1_pd(weights[0]);
    let c1 = _mm256_set1_pd(weights[1]);
    let c2 = _mm256_set1_pd(weights[2]);
    let c3 = _mm256_set1_pd(weights[3]);
    let mut idx = 0;
    for _ in 0..length / 8 {
        let mut f0 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx)));
        let mut f1 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx + 4)));
        f0 = _mm256_fmadd_pd(c1, _mm256_loadu_pd(s1.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c1, _mm256_loadu_pd(s1.get_unchecked(idx + 4)), f1);
        f0 = _mm256_fmadd_pd(c2, _mm256_loadu_pd(s2.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c2, _mm256_loadu_pd(s2.get_unchecked(idx + 4)), f1);
        f0 = _mm256_fmadd_pd(c3, _mm256_loadu_pd(s3.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_pd(c3, _mm256_loadu_pd(s3.get_unchecked(idx + 4)), f1);
        _mm256_storeu_pd(combined.get_unchecked_mut(idx) as *mut f64, f0);
        _mm256_storeu_pd(combined.get_unchecked_mut(idx + 4) as *mut f64, f1);
        idx += 8;
    }
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn combine_4_avx_f32(
    combined: &mut [f32],
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    weights: [f32; 4],
    length: usize,
) {
    let c0 = _mm256_set1_ps(weights[0]);
    let c1 = _mm256_set1_ps(weights[1]);
    let c2 = _mm256_set1_ps(weights[2]);
    let c3 = _mm256_set1_ps(weights[3]);
    let mut idx = 0;
    for _ in 0..length / 16 {
        let mut f0 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx)));
        let mut f1 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx + 8)));
        f0 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx + 8)), f1);
        f0 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx + 8)), f1);
        f0 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx)), f0);
        f1 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx + 8)), f1);
        _mm256_storeu_ps(combined.get_unchecked_mut(idx) as *mut f32, f0);
        _mm256_storeu_ps(combined.get_unchecked_mut(idx + 8) as *mut f32, f1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let mut f0 = _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx)));
        f0 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(s1.get_unchecked(idx)), f0);
        f0 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(s2.get_unchecked(idx)), f0);
        f0 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(s3.get_unchecked(idx)), f0);
        _mm256_storeu_ps(combined.get_unchecked_mut(idx) as *mut f32, f0);
    }
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn combine_2_avx_f64(
    combined: &mut [f64],
    s0: &[f64],
    s1: &[f64],
    weights: [f64; 2],
    length: usize,
) {
    let c0 = _mm256_set1_pd(weights[0]);
    let c1 = _mm256_set1_pd(weights[1]);
    let mut idx = 0;
    for _ in 0..length / 8 {
        let f0 = _mm256_fmadd_pd(
            c1,
            _mm256_loadu_pd(s1.get_unchecked(idx)),
            _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx))),
        );
        let f1 = _mm256_fmadd_pd(
            c1,
            _mm256_loadu_pd(s1.get_unchecked(idx + 4)),
            _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx + 4))),
        );
        _mm256_storeu_pd(combined.get_unchecked_mut(idx) as *mut f64, f0);
        _mm256_storeu_pd(combined.get_unchecked_mut(idx + 4) as *mut f64, f1);
        idx += 8;
    }
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn combine_2_avx_f32(
    combined: &mut [f32],
    s0: &[f32],
    s1: &[f32],
    weights: [f32; 2],
    length: usize,
) {
    let c0 = _mm256_set1_ps(weights[0]);
    let c1 = _mm256_set1_ps(weights[1]);
    let mut idx = 0;
    for _ in 0..length / 16 {
        let f0 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx))),
        );
        let f1 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx + 8)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx + 8))),
        );
        _mm256_storeu_ps(combined.get_unchecked_mut(idx) as *mut f32, f0);
        _mm256_storeu_ps(combined.get_unchecked_mut(idx + 8) as *mut f32, f1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let f0 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx))),
        );
        _mm256_storeu_ps(combined.get_unchecked_mut(idx) as *mut f32, f0);
    }
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cubic_fused_1ch_f64(
    wave: &[f64],
    base: usize,
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    s3: &[f64],
    length: usize,
) -> [f64; 4] {
    let wave_cut = &wave[base..base + length];
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 4 {
        let w = _mm256_loadu_pd(wave_cut.get_unchecked(idx));
        a0 = _mm256_fmadd_pd(w, _mm256_loadu_pd(s0.get_unchecked(idx)), a0);
        a1 = _mm256_fmadd_pd(w, _mm256_loadu_pd(s1.get_unchecked(idx)), a1);
        a2 = _mm256_fmadd_pd(w, _mm256_loadu_pd(s2.get_unchecked(idx)), a2);
        a3 = _mm256_fmadd_pd(w, _mm256_loadu_pd(s3.get_unchecked(idx)), a3);
        idx += 4;
    }
    [hsum_pd(a0), hsum_pd(a1), hsum_pd(a2), hsum_pd(a3)]
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cubic_fused_1ch_f32(
    wave: &[f32],
    base: usize,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    length: usize,
) -> [f32; 4] {
    let wave_cut = &wave[base..base + length];
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 8 {
        let w = _mm256_loadu_ps(wave_cut.get_unchecked(idx));
        a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(s0.get_unchecked(idx)), a0);
        a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(s1.get_unchecked(idx)), a1);
        a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(s2.get_unchecked(idx)), a2);
        a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(s3.get_unchecked(idx)), a3);
        idx += 8;
    }
    [hsum_ps(a0), hsum_ps(a1), hsum_ps(a2), hsum_ps(a3)]
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn linear_fused_2ch_f64(
    w0_buf: &[f64],
    w1_buf: &[f64],
    base: usize,
    s0: &[f64],
    s1: &[f64],
    weights: [f64; 2],
    length: usize,
) -> (f64, f64) {
    let w0_cut = &w0_buf[base..base + length];
    let w1_cut = &w1_buf[base..base + length];
    let c0 = _mm256_set1_pd(weights[0]);
    let c1 = _mm256_set1_pd(weights[1]);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    let mut b1 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 8 {
        let f0 = _mm256_fmadd_pd(
            c1,
            _mm256_loadu_pd(s1.get_unchecked(idx)),
            _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx))),
        );
        let f1 = _mm256_fmadd_pd(
            c1,
            _mm256_loadu_pd(s1.get_unchecked(idx + 4)),
            _mm256_mul_pd(c0, _mm256_loadu_pd(s0.get_unchecked(idx + 4))),
        );
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx)), f0, b0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(w0_cut.get_unchecked(idx + 4)), f1, a1);
        b1 = _mm256_fmadd_pd(_mm256_loadu_pd(w1_cut.get_unchecked(idx + 4)), f1, b1);
        idx += 8;
    }
    (
        hsum_pd(_mm256_add_pd(a0, a1)),
        hsum_pd(_mm256_add_pd(b0, b1)),
    )
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn linear_fused_2ch_f32(
    w0_buf: &[f32],
    w1_buf: &[f32],
    base: usize,
    s0: &[f32],
    s1: &[f32],
    weights: [f32; 2],
    length: usize,
) -> (f32, f32) {
    let w0_cut = &w0_buf[base..base + length];
    let w1_cut = &w1_buf[base..base + length];
    let c0 = _mm256_set1_ps(weights[0]);
    let c1 = _mm256_set1_ps(weights[1]);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 16 {
        let f0 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx))),
        );
        let f1 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx + 8)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx + 8))),
        );
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), f0, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx + 8)), f1, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx + 8)), f1, b1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let f0 = _mm256_fmadd_ps(
            c1,
            _mm256_loadu_ps(s1.get_unchecked(idx)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(s0.get_unchecked(idx))),
        );
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_cut.get_unchecked(idx)), f0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_cut.get_unchecked(idx)), f0, b0);
    }
    (
        hsum_ps(_mm256_add_ps(a0, a1)),
        hsum_ps(_mm256_add_ps(b0, b1)),
    )
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn linear_fused_1ch_f64(
    wave: &[f64],
    base: usize,
    s0: &[f64],
    s1: &[f64],
    length: usize,
) -> [f64; 2] {
    let wave_cut = &wave[base..base + length];
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    let mut b1 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 8 {
        let w0 = _mm256_loadu_pd(wave_cut.get_unchecked(idx));
        let w1 = _mm256_loadu_pd(wave_cut.get_unchecked(idx + 4));
        a0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(s0.get_unchecked(idx)), a0);
        b0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(s1.get_unchecked(idx)), b0);
        a1 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(s0.get_unchecked(idx + 4)), a1);
        b1 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(s1.get_unchecked(idx + 4)), b1);
        idx += 8;
    }
    [
        hsum_pd(_mm256_add_pd(a0, a1)),
        hsum_pd(_mm256_add_pd(b0, b1)),
    ]
}

#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn linear_fused_1ch_f32(
    wave: &[f32],
    base: usize,
    s0: &[f32],
    s1: &[f32],
    length: usize,
) -> [f32; 2] {
    let wave_cut = &wave[base..base + length];
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 16 {
        let w0 = _mm256_loadu_ps(wave_cut.get_unchecked(idx));
        let w1 = _mm256_loadu_ps(wave_cut.get_unchecked(idx + 8));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(s0.get_unchecked(idx)), a0);
        b0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(s1.get_unchecked(idx)), b0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(s0.get_unchecked(idx + 8)), a1);
        b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(s1.get_unchecked(idx + 8)), b1);
        idx += 16;
    }
    if (length % 16) >= 8 {
        let w0 = _mm256_loadu_ps(wave_cut.get_unchecked(idx));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(s0.get_unchecked(idx)), a0);
        b0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(s1.get_unchecked(idx)), b0);
    }
    [
        hsum_ps(_mm256_add_ps(a0, a1)),
        hsum_ps(_mm256_add_ps(b0, b1)),
    ]
}

/// Find the first two active channel indices and total active count.
#[inline]
fn active_channel_summary(channel_mask: &[bool]) -> (usize, usize, usize) {
    let mut count = 0usize;
    let mut ch0 = 0usize;
    let mut ch1 = 0usize;
    for (ch, &active) in channel_mask.iter().enumerate() {
        if active {
            if count == 0 {
                ch0 = ch;
            } else if count == 1 {
                ch1 = ch;
            }
            count += 1;
        }
    }
    (count, ch0, ch1)
}

macro_rules! impl_avx_process_chunk {
    (
        $fn_name:ident,
        $ty:ty,
        $dot1:ident,
        $dot2:ident,
        $cubic_fused_2ch:ident,
        $cubic_fused_1ch:ident,
        $combine_4:ident,
        $linear_fused_2ch:ident,
        $linear_fused_1ch:ident,
        $combine_2:ident
    ) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx", enable = "fma")]
        unsafe fn $fn_name(
            sincs: &[AlignedBuf<$ty>],
            length: usize,
            nbr_sincs: usize,
            interpolation: SincInterpolationType,
            mut idx: f64,
            nbr_frames: usize,
            channel_mask: &[bool],
            mut t_ratio: f64,
            t_ratio_increment: f64,
            wave_in: &[Vec<$ty>],
            wave_out: &mut dyn AdapterMut<$ty>,
            output_offset: usize,
            combined: &mut [$ty],
        ) -> Option<f64> {
            let (active_count, ch0, ch1) = active_channel_summary(channel_mask);
            if active_count == 0 {
                return None;
            }
            let pad = 2 * length as isize;
            let os_isize = nbr_sincs as isize;
            let os_f64 = nbr_sincs as f64;

            match interpolation {
                SincInterpolationType::Cubic => {
                    if nbr_sincs < 4 || combined.len() != length + 1 {
                        return None;
                    }
                    let mut nearest = [(0isize, 0isize); 4];
                    if active_count == 2 {
                        let w0_buf = &wave_in[ch0];
                        let w1_buf = &wave_in[ch1];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_4(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let weights = interp_cubic_weights(frac_offset);
                            let s0 = &sincs[nearest[0].1 as usize];
                            let s1 = &sincs[nearest[1].1 as usize];
                            let s2 = &sincs[nearest[2].1 as usize];
                            let s3 = &sincs[nearest[3].1 as usize];
                            let (r0, r1) = if nearest[0].0 == nearest[3].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                $cubic_fused_2ch(
                                    w0_buf, w1_buf, base, s0, s1, s2, s3, weights, length,
                                )
                            } else {
                                let min_idx = nearest[0]
                                    .0
                                    .min(nearest[1].0)
                                    .min(nearest[2].0)
                                    .min(nearest[3].0);
                                std::ptr::write_bytes(combined.as_mut_ptr(), 0, length + 1);
                                for (n, &w) in nearest.iter().zip(weights.iter()) {
                                    let shift = (n.0 - min_idx) as usize;
                                    <$ty as AvxSample>::accumulate_scaled_unsafe(
                                        &mut combined[shift..shift + length],
                                        w,
                                        &sincs[n.1 as usize],
                                        length,
                                    );
                                }
                                let base = (min_idx + pad) as usize;
                                let (d0, d1) =
                                    $dot2(w0_buf, w1_buf, base, &combined[..length], length);
                                let c_last = combined[length];
                                (
                                    d0 + c_last * w0_buf[base + length],
                                    d1 + c_last * w1_buf[base + length],
                                )
                            };
                            wave_out.write_sample(ch0, frame + output_offset, &r0);
                            wave_out.write_sample(ch1, frame + output_offset, &r1);
                        }
                    } else if active_count == 1 {
                        let w_buf = &wave_in[ch0];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_4(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let points = if nearest[0].0 == nearest[3].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                let s0 = &sincs[nearest[0].1 as usize];
                                let s1 = &sincs[nearest[1].1 as usize];
                                let s2 = &sincs[nearest[2].1 as usize];
                                let s3 = &sincs[nearest[3].1 as usize];
                                $cubic_fused_1ch(w_buf, base, s0, s1, s2, s3, length)
                            } else {
                                [
                                    $dot1(
                                        w_buf,
                                        (nearest[0].0 + pad) as usize,
                                        &sincs[nearest[0].1 as usize],
                                        length,
                                    ),
                                    $dot1(
                                        w_buf,
                                        (nearest[1].0 + pad) as usize,
                                        &sincs[nearest[1].1 as usize],
                                        length,
                                    ),
                                    $dot1(
                                        w_buf,
                                        (nearest[2].0 + pad) as usize,
                                        &sincs[nearest[2].1 as usize],
                                        length,
                                    ),
                                    $dot1(
                                        w_buf,
                                        (nearest[3].0 + pad) as usize,
                                        &sincs[nearest[3].1 as usize],
                                        length,
                                    ),
                                ]
                            };
                            let result = interp_cubic(frac_offset, &points);
                            wave_out.write_sample(ch0, frame + output_offset, &result);
                        }
                    } else {
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_4(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let weights = interp_cubic_weights(frac_offset);
                            if nearest[0].0 == nearest[3].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                $combine_4(
                                    &mut combined[..length],
                                    &sincs[nearest[0].1 as usize],
                                    &sincs[nearest[1].1 as usize],
                                    &sincs[nearest[2].1 as usize],
                                    &sincs[nearest[3].1 as usize],
                                    weights,
                                    length,
                                );
                                for (chan, &active) in channel_mask.iter().enumerate() {
                                    if active {
                                        let res = $dot1(
                                            &wave_in[chan],
                                            base,
                                            &combined[..length],
                                            length,
                                        );
                                        wave_out.write_sample(chan, frame + output_offset, &res);
                                    }
                                }
                            } else {
                                let min_idx = nearest[0]
                                    .0
                                    .min(nearest[1].0)
                                    .min(nearest[2].0)
                                    .min(nearest[3].0);
                                std::ptr::write_bytes(combined.as_mut_ptr(), 0, length + 1);
                                for (n, &w) in nearest.iter().zip(weights.iter()) {
                                    let shift = (n.0 - min_idx) as usize;
                                    <$ty as AvxSample>::accumulate_scaled_unsafe(
                                        &mut combined[shift..shift + length],
                                        w,
                                        &sincs[n.1 as usize],
                                        length,
                                    );
                                }
                                let base = (min_idx + pad) as usize;
                                let c_last = combined[length];
                                for (chan, &active) in channel_mask.iter().enumerate() {
                                    if active {
                                        let buf = &wave_in[chan];
                                        let res = $dot1(buf, base, &combined[..length], length)
                                            + c_last * buf[base + length];
                                        wave_out.write_sample(chan, frame + output_offset, &res);
                                    }
                                }
                            }
                        }
                    }
                    Some(idx)
                }
                SincInterpolationType::Linear => {
                    if nbr_sincs < 2 || combined.len() != length + 1 {
                        return None;
                    }
                    let mut nearest = [(0isize, 0isize); 2];
                    if active_count == 2 {
                        let w0_buf = &wave_in[ch0];
                        let w1_buf = &wave_in[ch1];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_2(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let s0 = &sincs[nearest[0].1 as usize];
                            let s1 = &sincs[nearest[1].1 as usize];
                            let (r0, r1) = if nearest[0].0 == nearest[1].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                let weights = interp_lin_weights(frac_offset);
                                $linear_fused_2ch(w0_buf, w1_buf, base, s0, s1, weights, length)
                            } else {
                                let b0 = (nearest[0].0 + pad) as usize;
                                let b1 = (nearest[1].0 + pad) as usize;
                                let (y0_0, y0_1) = $dot2(w0_buf, w1_buf, b0, s0, length);
                                let (y1_0, y1_1) = $dot2(w0_buf, w1_buf, b1, s1, length);
                                (
                                    interp_lin(frac_offset, &[y0_0, y1_0]),
                                    interp_lin(frac_offset, &[y0_1, y1_1]),
                                )
                            };
                            wave_out.write_sample(ch0, frame + output_offset, &r0);
                            wave_out.write_sample(ch1, frame + output_offset, &r1);
                        }
                    } else if active_count == 1 {
                        let w_buf = &wave_in[ch0];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_2(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let s0 = &sincs[nearest[0].1 as usize];
                            let s1 = &sincs[nearest[1].1 as usize];
                            let points = if nearest[0].0 == nearest[1].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                $linear_fused_1ch(w_buf, base, s0, s1, length)
                            } else {
                                [
                                    $dot1(w_buf, (nearest[0].0 + pad) as usize, s0, length),
                                    $dot1(w_buf, (nearest[1].0 + pad) as usize, s1, length),
                                ]
                            };
                            let result = interp_lin(frac_offset, &points);
                            wave_out.write_sample(ch0, frame + output_offset, &result);
                        }
                    } else {
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_2(idx, os_isize, &mut nearest);
                            let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as $ty;
                            let weights = interp_lin_weights(frac_offset);
                            if nearest[0].0 == nearest[1].0 {
                                let base = (nearest[0].0 + pad) as usize;
                                $combine_2(
                                    &mut combined[..length],
                                    &sincs[nearest[0].1 as usize],
                                    &sincs[nearest[1].1 as usize],
                                    weights,
                                    length,
                                );
                                for (chan, &active) in channel_mask.iter().enumerate() {
                                    if active {
                                        let res = $dot1(
                                            &wave_in[chan],
                                            base,
                                            &combined[..length],
                                            length,
                                        );
                                        wave_out.write_sample(chan, frame + output_offset, &res);
                                    }
                                }
                            } else {
                                let min_idx = nearest[0].0.min(nearest[1].0);
                                std::ptr::write_bytes(combined.as_mut_ptr(), 0, length + 1);
                                for (n, &w) in nearest.iter().zip(weights.iter()) {
                                    let shift = (n.0 - min_idx) as usize;
                                    <$ty as AvxSample>::accumulate_scaled_unsafe(
                                        &mut combined[shift..shift + length],
                                        w,
                                        &sincs[n.1 as usize],
                                        length,
                                    );
                                }
                                let base = (min_idx + pad) as usize;
                                let c_last = combined[length];
                                for (chan, &active) in channel_mask.iter().enumerate() {
                                    if active {
                                        let buf = &wave_in[chan];
                                        let res = $dot1(buf, base, &combined[..length], length)
                                            + c_last * buf[base + length];
                                        wave_out.write_sample(chan, frame + output_offset, &res);
                                    }
                                }
                            }
                        }
                    }
                    Some(idx)
                }
                _ => None,
            }
        }
    };
}

impl_avx_process_chunk!(
    process_chunk_avx_f64,
    f64,
    dot_avx_f64_dyn,
    dot_2ch_avx_f64,
    cubic_fused_2ch_f64,
    cubic_fused_1ch_f64,
    combine_4_avx_f64,
    linear_fused_2ch_f64,
    linear_fused_1ch_f64,
    combine_2_avx_f64
);

impl_avx_process_chunk!(
    process_chunk_avx_f32,
    f32,
    dot_avx_f32_dyn,
    dot_2ch_avx_f32,
    cubic_fused_2ch_f32,
    cubic_fused_1ch_f32,
    combine_4_avx_f32,
    linear_fused_2ch_f32,
    linear_fused_1ch_f32,
    combine_2_avx_f32
);

impl AvxSample for f32 {
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn accumulate_scaled_unsafe(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        let scale_vec = _mm256_set1_ps(scale);
        let mut idx = 0;
        for _ in 0..length / 8 {
            let x = _mm256_loadu_ps(input.get_unchecked(idx));
            let y = _mm256_loadu_ps(out.get_unchecked(idx));
            _mm256_storeu_ps(
                out.get_unchecked_mut(idx) as *mut f32,
                _mm256_fmadd_ps(scale_vec, x, y),
            );
            idx += 8;
        }
    }

    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn get_sinc_dot_product_unsafe(
        wave: &[f32],
        index: usize,
        sinc: &[f32],
        length: usize,
    ) -> f32 {
        dot_avx_f32_dyn(wave, index, sinc, length)
    }

    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn process_chunk_unsafe(
        sincs: &[AlignedBuf<f32>],
        length: usize,
        nbr_sincs: usize,
        interpolation: SincInterpolationType,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f32>],
        wave_out: &mut dyn AdapterMut<f32>,
        output_offset: usize,
        combined: &mut [f32],
    ) -> Option<f64> {
        process_chunk_avx_f32(
            sincs,
            length,
            nbr_sincs,
            interpolation,
            idx,
            nbr_frames,
            channel_mask,
            t_ratio,
            t_ratio_increment,
            wave_in,
            wave_out,
            output_offset,
            combined,
        )
    }
}

impl AvxSample for f64 {
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn accumulate_scaled_unsafe(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        let scale_vec = _mm256_set1_pd(scale);
        let mut idx = 0;
        for _ in 0..length / 4 {
            let x = _mm256_loadu_pd(input.get_unchecked(idx));
            let y = _mm256_loadu_pd(out.get_unchecked(idx));
            _mm256_storeu_pd(
                out.get_unchecked_mut(idx) as *mut f64,
                _mm256_fmadd_pd(scale_vec, x, y),
            );
            idx += 4;
        }
    }

    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn get_sinc_dot_product_unsafe(
        wave: &[f64],
        index: usize,
        sinc: &[f64],
        length: usize,
    ) -> f64 {
        // Use the looped _dyn path for f64. The const-generic versions
        // fully unroll the inner loop (~64–128 sequential FMAs for typical
        // sinc lengths), which cannot benefit from the Loop Stream Detector
        // and pays a larger μOp-cache delivery cost than the compact loop
        // body. The _dyn variant has the same 4-accumulator structure but
        // stays short enough for the LSD to replay at near-peak throughput.
        dot_avx_f64_dyn(wave, index, sinc, length)
    }

    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn process_chunk_unsafe(
        sincs: &[AlignedBuf<f64>],
        length: usize,
        nbr_sincs: usize,
        interpolation: SincInterpolationType,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<f64>,
        output_offset: usize,
        combined: &mut [f64],
    ) -> Option<f64> {
        process_chunk_avx_f64(
            sincs,
            length,
            nbr_sincs,
            interpolation,
            idx,
            nbr_frames,
            channel_mask,
            t_ratio,
            t_ratio_increment,
            wave_in,
            wave_out,
            output_offset,
            combined,
        )
    }
}

/// An AVX accelerated interpolator.
pub struct AvxInterpolator<T>
where
    T: AvxSample,
{
    sincs: Vec<AlignedBuf<T>>,
    length: usize,
    nbr_sincs: usize,
}

impl<T> SincInterpolator<T> for AvxInterpolator<T>
where
    T: AvxSample,
{
    #[inline]
    fn get_sinc_dot_product(&self, wave: &[T], index: usize, sinc: &[T]) -> T {
        unsafe { T::get_sinc_dot_product_unsafe(wave, index, sinc, self.length) }
    }

    #[inline]
    fn get_sincs(&self) -> &[AlignedBuf<T>] {
        &self.sincs
    }

    #[inline]
    fn nbr_points(&self) -> usize {
        self.length
    }

    #[inline]
    fn nbr_sincs(&self) -> usize {
        self.nbr_sincs
    }

    #[inline]
    fn prefetch_sinc(&self, subindex: usize) {
        if subindex < self.nbr_sincs {
            unsafe {
                let row = self.sincs.get_unchecked(subindex);
                _mm_prefetch::<_MM_HINT_T0>(row.as_ptr() as *const i8);
            }
        }
    }

    fn make_combined_sinc(
        &self,
        nearest: &[(isize, isize)],
        weights: &[T],
        combined: &mut [T],
    ) -> isize
    where
        T: crate::Sample,
    {
        debug_assert_eq!(
            combined.len(),
            self.length + 1,
            "combined must be nbr_points()+1: the extra element holds any spillover \
             from nearest points at the higher integer index"
        );
        let min_idx = nearest.iter().map(|n| n.0).min().unwrap();
        // memset to zero — valid for f32/f64 since all-zero bits represent 0.0.
        unsafe {
            std::ptr::write_bytes(combined.as_mut_ptr(), 0, combined.len());
        }
        for (n, &w) in nearest.iter().zip(weights.iter()) {
            let shift = (n.0 - min_idx) as usize;
            unsafe {
                <T as AvxSample>::accumulate_scaled_unsafe(
                    &mut combined[shift..shift + self.length],
                    w,
                    &self.sincs[n.1 as usize],
                    self.length,
                );
            }
        }
        min_idx
    }
}

impl<T> AvxInterpolator<T>
where
    T: AvxSample + Sample,
{
    /// Create a new AvxInterpolator.
    ///
    /// Parameters are:
    /// - `sinc_len`: Length of sinc functions.
    /// - `oversampling_factor`: Number of intermediate sincs (oversampling factor).
    /// - `f_cutoff`: Relative cutoff frequency.
    /// - `window`: Window function to use.
    pub fn new(
        sinc_len: usize,
        oversampling_factor: usize,
        f_cutoff: f32,
        window: WindowFunction,
    ) -> Result<Self, MissingCpuFeature> {
        if let Some(feature) = FEATURES.iter().find(|f| !f.is_detected()) {
            return Err(MissingCpuFeature(*feature));
        }

        assert!(
            sinc_len.is_multiple_of(8),
            "Sinc length must be a multiple of 8."
        );
        let raw_sincs: Vec<Vec<T>> = make_sincs(sinc_len, oversampling_factor, f_cutoff, window);
        let sincs = raw_sincs
            .into_iter()
            .map(|row| AlignedBuf::from_slice(&row))
            .collect();

        Ok(Self {
            sincs,
            length: sinc_len,
            nbr_sincs: oversampling_factor,
        })
    }

    /// Run a whole-chunk AVX+FMA interpolation loop for `Cubic` and `Linear` modes.
    ///
    /// Keeping the entire frame loop under a single `#[target_feature(enable = "avx", enable = "fma")]`
    /// entry point lets LLVM inline the FMA dot products and fuse sinc blending across
    /// the whole chunk without per-frame target-feature call boundaries.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_chunk(
        &self,
        interpolation: SincInterpolationType,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        wave_out: &mut dyn AdapterMut<T>,
        output_offset: usize,
        combined: &mut [T],
    ) -> Option<f64> {
        if !(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")) {
            return None;
        }
        unsafe {
            T::process_chunk_unsafe(
                &self.sincs,
                self.length,
                self.nbr_sincs,
                interpolation,
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                wave_out,
                output_offset,
                combined,
            )
        }
    }
}

// __m256/__m256d are used only inside #[target_feature]-gated functions. The compiler
// performs dead-code analysis before monomorphising those gates, so it cannot see the
// uses and would emit an unused-import warning without this suppression.
#[allow(dead_code)]
const _: () = {
    let _ = core::mem::size_of::<__m256>();
    let _ = core::mem::size_of::<__m256d>();
};

#[cfg(test)]
mod tests {
    use crate::sinc::make_sincs;
    use crate::sinc_interpolator::sinc_interpolator_avx::AvxInterpolator;
    use crate::sinc_interpolator::SincInterpolator;
    use crate::WindowFunction;
    use num_traits::Float;
    use test_log::test;

    fn get_sinc_interpolated<T: Float>(wave: &[T], index: usize, sinc: &[T]) -> T {
        let wave_cut = &wave[index..(index + sinc.len())];
        wave_cut
            .iter()
            .zip(sinc.iter())
            .fold(T::zero(), |acc, (x, y)| acc + *x * *y)
    }

    #[test]
    fn test_avx_interpolator_64() {
        let mut wave = Vec::new();
        for _ in 0..2048 {
            wave.push(rand::random::<f64>());
        }
        let sinc_len = 256;
        let f_cutoff = 0.94733715;
        let oversampling_factor = 256;
        let window = WindowFunction::BlackmanHarris2;
        let sincs = make_sincs::<f64>(sinc_len, oversampling_factor, f_cutoff, window);

        let interpolator =
            match AvxInterpolator::<f64>::new(sinc_len, oversampling_factor, f_cutoff, window) {
                Ok(interpolator) => interpolator,
                Err(..) => {
                    assert!(!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")));
                    return;
                }
            };

        let value = interpolator.get_sinc_interpolated(&wave, 333, 123);
        let check = get_sinc_interpolated(&wave, 333, &sincs[123]);
        assert!((value - check).abs() < 1.0e-9);
    }

    #[test]
    fn test_avx_interpolator_32() {
        let mut wave = Vec::new();
        for _ in 0..2048 {
            wave.push(rand::random::<f32>());
        }
        let sinc_len = 256;
        let f_cutoff = 0.94733715;
        let oversampling_factor = 256;
        let window = WindowFunction::BlackmanHarris2;
        let sincs = make_sincs::<f32>(sinc_len, oversampling_factor, f_cutoff, window);

        let interpolator =
            match AvxInterpolator::<f32>::new(sinc_len, oversampling_factor, f_cutoff, window) {
                Ok(interpolator) => interpolator,
                Err(..) => {
                    assert!(!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")));
                    return;
                }
            };

        let value = interpolator.get_sinc_interpolated(&wave, 333, 123);
        let check = get_sinc_interpolated(&wave, 333, &sincs[123]);
        assert!((value - check).abs() < 1.0e-6);
    }

    #[test]
    fn test_avx_whole_chunk_matches_scalar() {
        use crate::asynchro::InnerResampler;
        use crate::asynchro_sinc::{InnerSinc, SincInterpolationType};
        use crate::sinc_interpolator::{AnyInterpolator, ScalarInterpolator};
        use audioadapter::Adapter;
        use audioadapter_buffers::owned::InterleavedOwned;

        if !(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")) {
            return;
        }

        let f_cutoff = 0.94733715;
        let os = 64;
        let window = WindowFunction::BlackmanHarris2;
        let nbr_frames = 256;
        let ratio = 44100.0 / 96000.0;

        for &sinc_len in &[24usize, 128] {
            for &interp in &[SincInterpolationType::Cubic, SincInterpolationType::Linear] {
                for mask in [
                    &[true][..],
                    &[true, true][..],
                    &[true, false, true][..],
                    &[true, true, true, true][..],
                ] {
                    let channels = mask.len();
                    let buf_len = 4 * sinc_len + nbr_frames + 16;
                    let wave_f64: Vec<Vec<f64>> = (0..channels)
                        .map(|c| {
                            (0..buf_len)
                                .map(|i| ((i as f64 * 0.07) + c as f64 * 0.5).sin())
                                .collect()
                        })
                        .collect();
                    let wave_f32: Vec<Vec<f32>> = wave_f64
                        .iter()
                        .map(|ch| ch.iter().map(|&v| v as f32).collect())
                        .collect();

                    let mut avx_64 = InnerSinc::new(
                        AnyInterpolator::Avx(
                            AvxInterpolator::<f64>::new(sinc_len, os, f_cutoff, window).unwrap(),
                        ),
                        interp,
                    );
                    let mut scalar_64 = InnerSinc::new(
                        AnyInterpolator::Scalar(ScalarInterpolator::<f64>::new(
                            sinc_len, os, f_cutoff, window,
                        )),
                        interp,
                    );
                    let mut out_avx_64 = InterleavedOwned::new(0.0f64, channels, nbr_frames);
                    let mut out_sca_64 = InterleavedOwned::new(0.0f64, channels, nbr_frames);
                    let idx0 = -(sinc_len as f64 - 1.0);
                    let idx_a = avx_64.process(
                        idx0,
                        nbr_frames,
                        mask,
                        ratio,
                        0.0,
                        &wave_f64,
                        &mut out_avx_64,
                        0,
                    );
                    let idx_s = scalar_64.process(
                        idx0,
                        nbr_frames,
                        mask,
                        ratio,
                        0.0,
                        &wave_f64,
                        &mut out_sca_64,
                        0,
                    );
                    assert_eq!(idx_a, idx_s);
                    for f in 0..nbr_frames {
                        for ch in 0..channels {
                            let a = out_avx_64.read_sample(ch, f).unwrap();
                            let s = out_sca_64.read_sample(ch, f).unwrap();
                            assert!(
                                (a - s).abs() < 1.0e-12,
                                "f64 mismatch sinc_len={sinc_len} interp={interp:?} mask={mask:?} ch={ch} f={f}: {a} vs {s}"
                            );
                        }
                    }

                    let mut avx_32 = InnerSinc::new(
                        AnyInterpolator::Avx(
                            AvxInterpolator::<f32>::new(sinc_len, os, f_cutoff, window).unwrap(),
                        ),
                        interp,
                    );
                    let mut scalar_32 = InnerSinc::new(
                        AnyInterpolator::Scalar(ScalarInterpolator::<f32>::new(
                            sinc_len, os, f_cutoff, window,
                        )),
                        interp,
                    );
                    let mut out_avx_32 = InterleavedOwned::new(0.0f32, channels, nbr_frames);
                    let mut out_sca_32 = InterleavedOwned::new(0.0f32, channels, nbr_frames);
                    let idx_a = avx_32.process(
                        idx0,
                        nbr_frames,
                        mask,
                        ratio,
                        0.0,
                        &wave_f32,
                        &mut out_avx_32,
                        0,
                    );
                    let idx_s = scalar_32.process(
                        idx0,
                        nbr_frames,
                        mask,
                        ratio,
                        0.0,
                        &wave_f32,
                        &mut out_sca_32,
                        0,
                    );
                    assert_eq!(idx_a, idx_s);
                    for f in 0..nbr_frames {
                        for ch in 0..channels {
                            let a = out_avx_32.read_sample(ch, f).unwrap();
                            let s = out_sca_32.read_sample(ch, f).unwrap();
                            assert!(
                                (a - s).abs() < 1.0e-5,
                                "f32 mismatch sinc_len={sinc_len} interp={interp:?} mask={mask:?} ch={ch} f={f}: {a} vs {s}"
                            );
                        }
                    }
                }
            }
        }
    }
}
