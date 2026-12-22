use crate::error::{CpuFeature, MissingCpuFeature};
use crate::sinc::make_sincs;
use crate::sinc_interpolator::fused::SimdOps;
use crate::sinc_interpolator::{AlignedBuf, SincInterpolator};
use crate::windows::WindowFunction;
use crate::Sample;
use core::arch::x86_64::{
    __m256, __m256d, _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_extractf128_pd,
    _mm256_extractf128_ps, _mm_cvtsd_f64, _mm_cvtss_f32,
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
    let w = wave[index..(index + length)].as_ptr();
    let s = sinc.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut idx = 0;
    for _ in 0..length / 32 {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(idx)),      _mm256_loadu_ps(s.add(idx)),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(idx + 8)),  _mm256_loadu_ps(s.add(idx + 8)),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(idx + 16)), _mm256_loadu_ps(s.add(idx + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(idx + 24)), _mm256_loadu_ps(s.add(idx + 24)), acc3);
        idx += 32;
    }
    for _ in 0..(length % 32) / 8 {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(idx)), _mm256_loadu_ps(s.add(idx)), acc0);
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
    let w = wave[index..(index + length)].as_ptr();
    let s = sinc.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut idx = 0;
    for _ in 0..length / 16 {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(w.add(idx)),      _mm256_loadu_pd(s.add(idx)),      acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(w.add(idx + 4)),  _mm256_loadu_pd(s.add(idx + 4)),  acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(w.add(idx + 8)),  _mm256_loadu_pd(s.add(idx + 8)),  acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(w.add(idx + 12)), _mm256_loadu_pd(s.add(idx + 12)), acc3);
        idx += 16;
    }
    for _ in 0..(length % 16) / 4 {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(w.add(idx)), _mm256_loadu_pd(s.add(idx)), acc0);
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

/// The AVX+FMA vector operations for the fused kernels.
struct Avx;

impl SimdOps<f32> for Avx {
    type V = __m256;
    const LANES: usize = 8;
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn zero() -> __m256 { _mm256_setzero_ps() }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn splat(value: f32) -> __m256 { _mm256_set1_ps(value) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn load(ptr: *const f32) -> __m256 { _mm256_loadu_ps(ptr) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn store(ptr: *mut f32, value: __m256) { _mm256_storeu_ps(ptr, value) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn add(a: __m256, b: __m256) -> __m256 { _mm256_add_ps(a, b) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn mul(a: __m256, b: __m256) -> __m256 { _mm256_mul_ps(a, b) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn mul_add(acc: __m256, a: __m256, b: __m256) -> __m256 { _mm256_fmadd_ps(a, b, acc) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn hsum(value: __m256) -> f32 {
        let sum4 = _mm_add_ps(_mm256_extractf128_ps(value, 1), _mm256_castps256_ps128(value));
        let sum2 = _mm_hadd_ps(sum4, sum4);
        _mm_cvtss_f32(_mm_hadd_ps(sum2, sum2))
    }
}

impl SimdOps<f64> for Avx {
    type V = __m256d;
    const LANES: usize = 4;
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn zero() -> __m256d { _mm256_setzero_pd() }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn splat(value: f64) -> __m256d { _mm256_set1_pd(value) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn load(ptr: *const f64) -> __m256d { _mm256_loadu_pd(ptr) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn store(ptr: *mut f64, value: __m256d) { _mm256_storeu_pd(ptr, value) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn add(a: __m256d, b: __m256d) -> __m256d { _mm256_add_pd(a, b) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn mul(a: __m256d, b: __m256d) -> __m256d { _mm256_mul_pd(a, b) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn mul_add(acc: __m256d, a: __m256d, b: __m256d) -> __m256d { _mm256_fmadd_pd(a, b, acc) }
    #[inline]
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn hsum(value: __m256d) -> f64 {
        let sum2 = _mm_add_pd(_mm256_extractf128_pd(value, 1), _mm256_castpd256_pd128(value));
        _mm_cvtsd_f64(_mm_hadd_pd(sum2, sum2))
    }
}

// Both 1 and 4 accumulators measured slower than 2, with 4 running short of the
// 16 vector registers.
fused_kernels!(acc = 2, features = ["avx", "fma"]);

/// Trait governing what can be done with an AvxSample.
pub trait AvxSample: Sized + Send {
    /// Compute the dot product of `wave[index..]` with `sinc` using AVX instructions.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `sinc.len() >= length`, and that `length` is a multiple of 8.
    /// The function panics if `wave[index..index + length]` is out of bounds.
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
    unsafe fn accumulate_scaled_unsafe(out: &mut [Self], scale: Self, input: &[Self], length: usize);

    fused_sample_decls!();
}

impl AvxSample for f32 {
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn accumulate_scaled_unsafe(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        let scale_vec = _mm256_set1_ps(scale);
        let src = input.as_ptr();
        let dst = out.as_mut_ptr();
        let mut idx = 0;
        for _ in 0..length / 8 {
            let x = _mm256_loadu_ps(src.add(idx));
            let y = _mm256_loadu_ps(dst.add(idx));
            _mm256_storeu_ps(dst.add(idx), _mm256_fmadd_ps(scale_vec, x, y));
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

    fused_sample_methods!(f32, Avx);
}

impl AvxSample for f64 {
    #[target_feature(enable = "avx", enable = "fma")]
    unsafe fn accumulate_scaled_unsafe(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        let scale_vec = _mm256_set1_pd(scale);
        let src = input.as_ptr();
        let dst = out.as_mut_ptr();
        let mut idx = 0;
        for _ in 0..length / 4 {
            let x = _mm256_loadu_pd(src.add(idx));
            let y = _mm256_loadu_pd(dst.add(idx));
            _mm256_storeu_pd(dst.add(idx), _mm256_fmadd_pd(scale_vec, x, y));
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

    fused_sample_methods!(f64, Avx);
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
    T: AvxSample + Copy,
{
    #[inline]
    fn get_sinc_dot_product(&self, wave: &[T], index: usize, sinc: &[T]) -> T {
        // The kernel reads `self.length` values of `sinc` unchecked, so check the length here.
        let sinc = &sinc[..self.length];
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

    simd_interpolator_methods!(AvxSample);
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

        assert!(sinc_len.is_multiple_of(8), "Sinc length must be a multiple of 8.");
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
    use std::panic::AssertUnwindSafe;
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
    fn test_avx_dot_product_checks_lengths() {
        let interpolator = match AvxInterpolator::<f32>::new(64, 2, 0.9, WindowFunction::Hann) {
            Ok(interpolator) => interpolator,
            Err(..) => {
                assert!(!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")));
                return;
            }
        };
        let wave = vec![0.5f32; 128];
        let sinc = vec![1.0f32; 64];
        let dot = |index: usize, sinc: &[f32]| {
            std::panic::catch_unwind(AssertUnwindSafe(|| {
                interpolator.get_sinc_dot_product(&wave, index, sinc)
            }))
        };
        assert!(dot(64, &sinc).is_ok());
        assert!(dot(0, &sinc[..8]).is_err(), "short sinc must panic");
        assert!(dot(65, &sinc).is_err(), "index past the end of wave must panic");
        assert!(dot(usize::MAX, &sinc).is_err(), "overflowing index must panic");
    }
}
