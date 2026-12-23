//! Shared kernels of the SIMD interpolators.
//!
//! Besides the single dot product and `accumulate_scaled`,
//! there are kernels for the fused paths, which do in one pass what would otherwise take several:
//! blend the nearest sincs and dot the blend with two waves,
//! dot one wave with several sincs while loading the wave only once,
//! or write the blend of the nearest sincs without first clearing the output.
//!
//! The kernels are written once, generic over [SimdOps].
//! Each SIMD backend implements [SimdOps] for `f32` and `f64` on a marker type,
//! and stamps out the kernels with `simd_kernels!` under its own target features.

/// The vector operations a SIMD backend provides for one sample type.
///
/// # Safety
///
/// Every method requires the CPU features of the backend.
/// `load` and `store` also require `LANES` valid values at `ptr`.
pub(crate) trait SimdOps<T> {
    /// The vector register type.
    type Vector: Copy;
    /// The number of `T` values in one vector.
    const LANES: usize;
    unsafe fn zero() -> Self::Vector;
    unsafe fn splat(value: T) -> Self::Vector;
    unsafe fn load(ptr: *const T) -> Self::Vector;
    unsafe fn store(ptr: *mut T, value: Self::Vector);
    unsafe fn add(a: Self::Vector, b: Self::Vector) -> Self::Vector;
    unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector;
    /// `acc + a * b`, as a fused multiply-add where the backend has one.
    unsafe fn mul_add(acc: Self::Vector, a: Self::Vector, b: Self::Vector) -> Self::Vector;
    /// The sum of all lanes.
    unsafe fn hsum(value: Self::Vector) -> T;
}

/// Define the shared kernels for a SIMD backend, compiled with the target features `features`,
/// with `acc` vector accumulators per output in the fused kernels.
///
/// Every kernel requires `length` to be a multiple of 8,
/// and at least `length` valid values in every wave, row and output.
macro_rules! simd_kernels {
    (acc = $acc:expr, features = [$($feature:literal),+]) => {
        /// Number of vector accumulators per output in the fused kernels.
        const FUSED_ACC: usize = $acc;

        /// Blend the `ROWS` sinc `rows` with the splatted `weight_vecs` into `VECTORS`
        /// consecutive vectors starting at `offset`. The `VECTORS` blends run in lockstep,
        /// which keeps more independent operations in flight than finishing one blend
        /// before starting the next.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blend<T, Ops, const ROWS: usize, const VECTORS: usize>(
            rows: &[&[T]; ROWS],
            weight_vecs: &[Ops::Vector; ROWS],
            offset: usize,
        ) -> [Ops::Vector; VECTORS]
        where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let mut blends = [Ops::zero(); VECTORS];
            for vec_idx in 0..VECTORS {
                let sinc = Ops::load(rows[0].as_ptr().add(offset + vec_idx * Ops::LANES));
                blends[vec_idx] = Ops::mul(weight_vecs[0], sinc);
            }
            for row_idx in 1..ROWS {
                for vec_idx in 0..VECTORS {
                    let sinc = Ops::load(rows[row_idx].as_ptr().add(offset + vec_idx * Ops::LANES));
                    blends[vec_idx] = Ops::mul_add(blends[vec_idx], weight_vecs[row_idx], sinc);
                }
            }
            blends
        }

        /// Add up `ACCUMULATORS` accumulators and sum the lanes.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_sum<T, Ops, const ACCUMULATORS: usize>(
            acc: [Ops::Vector; ACCUMULATORS],
        ) -> T
        where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let mut total = acc[0];
            for part in &acc[1..] {
                total = Ops::add(total, *part);
            }
            Ops::hsum(total)
        }

        /// Splat each of the `ROWS` weights into a vector.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_splat<T: Copy, Ops, const ROWS: usize>(
            weights: [T; ROWS],
        ) -> [Ops::Vector; ROWS]
        where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let mut weight_vecs = [Ops::zero(); ROWS];
            for row_idx in 0..ROWS {
                weight_vecs[row_idx] = Ops::splat(weights[row_idx]);
            }
            weight_vecs
        }

        /// Blend the `ROWS` sinc `rows` with `weights` and dot the blend with two waves.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blended_dot_2ch<T: Copy, Ops, const ROWS: usize>(
            wave0: &[T],
            wave1: &[T],
            rows: [&[T]; ROWS],
            weights: [T; ROWS],
            length: usize,
        ) -> (T, T)
        where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let weight_vecs = fused_splat::<T, Ops, ROWS>(weights);
            let mut acc0 = [Ops::zero(); FUSED_ACC];
            let mut acc1 = [Ops::zero(); FUSED_ACC];
            let step = FUSED_ACC * Ops::LANES;
            let mut pos = 0;
            for _ in 0..length / step {
                let blends = fused_blend::<T, Ops, ROWS, FUSED_ACC>(&rows, &weight_vecs, pos);
                for vec_idx in 0..FUSED_ACC {
                    let offset = pos + vec_idx * Ops::LANES;
                    let wave0_vec = Ops::load(wave0.as_ptr().add(offset));
                    let wave1_vec = Ops::load(wave1.as_ptr().add(offset));
                    acc0[vec_idx] = Ops::mul_add(acc0[vec_idx], wave0_vec, blends[vec_idx]);
                    acc1[vec_idx] = Ops::mul_add(acc1[vec_idx], wave1_vec, blends[vec_idx]);
                }
                pos += step;
            }
            for _ in 0..(length % step) / Ops::LANES {
                let [blend] = fused_blend::<T, Ops, ROWS, 1>(&rows, &weight_vecs, pos);
                acc0[0] = Ops::mul_add(acc0[0], Ops::load(wave0.as_ptr().add(pos)), blend);
                acc1[0] = Ops::mul_add(acc1[0], Ops::load(wave1.as_ptr().add(pos)), blend);
                pos += Ops::LANES;
            }
            (
                fused_sum::<T, Ops, FUSED_ACC>(acc0),
                fused_sum::<T, Ops, FUSED_ACC>(acc1),
            )
        }

        /// Dot `wave` with each of the `ROWS` sinc `rows`, loading each part of the wave once,
        /// with `ACCUMULATORS` vector accumulators per row.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_dot_products<T: Copy, Ops, const ROWS: usize, const ACCUMULATORS: usize>(
            wave: &[T],
            rows: [&[T]; ROWS],
            length: usize,
        ) -> [T; ROWS]
        where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let mut acc = [[Ops::zero(); ACCUMULATORS]; ROWS];
            let step = ACCUMULATORS * Ops::LANES;
            let mut pos = 0;
            for _ in 0..length / step {
                for vec_idx in 0..ACCUMULATORS {
                    let offset = pos + vec_idx * Ops::LANES;
                    let wave_vec = Ops::load(wave.as_ptr().add(offset));
                    for row_idx in 0..ROWS {
                        let sinc = Ops::load(rows[row_idx].as_ptr().add(offset));
                        acc[row_idx][vec_idx] = Ops::mul_add(acc[row_idx][vec_idx], wave_vec, sinc);
                    }
                }
                pos += step;
            }
            for _ in 0..(length % step) / Ops::LANES {
                let wave_vec = Ops::load(wave.as_ptr().add(pos));
                for row_idx in 0..ROWS {
                    let sinc = Ops::load(rows[row_idx].as_ptr().add(pos));
                    acc[row_idx][0] = Ops::mul_add(acc[row_idx][0], wave_vec, sinc);
                }
                pos += Ops::LANES;
            }
            // Any value will do to initialise `out`, every element is overwritten.
            let mut out = [wave[0]; ROWS];
            for row_idx in 0..ROWS {
                out[row_idx] = fused_sum::<T, Ops, ACCUMULATORS>(acc[row_idx]);
            }
            out
        }

        /// Add `scale * input` to `out`.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn accumulate_scaled<T: Copy, Ops>(
            out: &mut [T],
            scale: T,
            input: &[T],
            length: usize,
        ) where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let scale = Ops::splat(scale);
            let (src, dst) = (input.as_ptr(), out.as_mut_ptr());
            let mut pos = 0;
            for _ in 0..length / Ops::LANES {
                let sum = Ops::mul_add(Ops::load(dst.add(pos)), scale, Ops::load(src.add(pos)));
                Ops::store(dst.add(pos), sum);
                pos += Ops::LANES;
            }
        }

        /// Write the blend of the `ROWS` sinc `rows` with `weights` to `out`.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blend_into<T: Copy, Ops, const ROWS: usize>(
            out: &mut [T],
            rows: [&[T]; ROWS],
            weights: [T; ROWS],
            length: usize,
        ) where
            Ops: $crate::sinc_interpolator::simd::SimdOps<T>,
        {
            let weight_vecs = fused_splat::<T, Ops, ROWS>(weights);
            let step = FUSED_ACC * Ops::LANES;
            let mut pos = 0;
            for _ in 0..length / step {
                let blends = fused_blend::<T, Ops, ROWS, FUSED_ACC>(&rows, &weight_vecs, pos);
                for vec_idx in 0..FUSED_ACC {
                    Ops::store(out.as_mut_ptr().add(pos + vec_idx * Ops::LANES), blends[vec_idx]);
                }
                pos += step;
            }
            for _ in 0..(length % step) / Ops::LANES {
                let [blend] = fused_blend::<T, Ops, ROWS, 1>(&rows, &weight_vecs, pos);
                Ops::store(out.as_mut_ptr().add(pos), blend);
                pos += Ops::LANES;
            }
        }
    };
}

/// Declare the fused-kernel methods in a SIMD sample trait.
macro_rules! fused_sample_decls {
    () => {
        /// Blend the `ROWS` sinc `rows` with `weights` and dot the result with two waves,
        /// in one pass.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `wave0`, `wave1` and every row hold at least `length`
        /// values, and that `length` is a multiple of 8.
        unsafe fn blended_dot_2ch_unsafe<const ROWS: usize>(
            wave0: &[Self],
            wave1: &[Self],
            rows: [&[Self]; ROWS],
            weights: [Self; ROWS],
            length: usize,
        ) -> (Self, Self);

        /// Dot `wave` with each of the `ROWS` sinc `rows`, loading each part of the wave once.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `wave` and every row hold at least `length` values,
        /// and that `length` is a multiple of 8.
        unsafe fn dot_products_unsafe<const ROWS: usize>(
            wave: &[Self],
            rows: [&[Self]; ROWS],
            length: usize,
        ) -> [Self; ROWS];

        /// Write the blend of the `ROWS` sinc `rows` with `weights` to `out`.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `out` and every row hold at least `length` values,
        /// and that `length` is a multiple of 8.
        unsafe fn blend_into_unsafe<const ROWS: usize>(
            out: &mut [Self],
            rows: [&[Self]; ROWS],
            weights: [Self; ROWS],
            length: usize,
        );
    };
}

/// Implement the kernel methods of a SIMD sample trait for the sample type `$float`,
/// with the vector operations of `$ops` and `$dot_acc` vector accumulators in the single
/// dot product, under the backend's target features `features`.
macro_rules! simd_sample_methods {
    ($float:ty, $ops:ty, dot_acc = $dot_acc:expr, features = [$($feature:literal),+]) => {
        // Kept out of the resampler loop, where inlining both forwarders slowed AVX by up to 9%.
        #[inline(never)]
        // The kernel inlines only into a function with the same target features.
        #[target_feature($(enable = $feature),+)]
        unsafe fn get_sinc_dot_product_unsafe(
            wave: &[$float],
            index: usize,
            sinc: &[$float],
            length: usize,
        ) -> $float {
            let wave = &wave[index..index + length];
            fused_dot_products::<$float, $ops, 1, $dot_acc>(wave, [sinc], length)[0]
        }

        // Kept out of the resampler loop, where inlining both forwarders slowed AVX by up to 9%.
        #[inline(never)]
        // The kernel inlines only into a function with the same target features.
        #[target_feature($(enable = $feature),+)]
        unsafe fn accumulate_scaled_unsafe(
            out: &mut [$float],
            scale: $float,
            input: &[$float],
            length: usize,
        ) {
            accumulate_scaled::<$float, $ops>(out, scale, input, length)
        }

        #[inline]
        unsafe fn blended_dot_2ch_unsafe<const ROWS: usize>(
            wave0: &[$float],
            wave1: &[$float],
            rows: [&[$float]; ROWS],
            weights: [$float; ROWS],
            length: usize,
        ) -> ($float, $float) {
            fused_blended_dot_2ch::<$float, $ops, ROWS>(wave0, wave1, rows, weights, length)
        }

        #[inline]
        unsafe fn dot_products_unsafe<const ROWS: usize>(
            wave: &[$float],
            rows: [&[$float]; ROWS],
            length: usize,
        ) -> [$float; ROWS] {
            fused_dot_products::<$float, $ops, ROWS, FUSED_ACC>(wave, rows, length)
        }

        #[inline]
        unsafe fn blend_into_unsafe<const ROWS: usize>(
            out: &mut [$float],
            rows: [&[$float]; ROWS],
            weights: [$float; ROWS],
            length: usize,
        ) {
            fused_blend_into::<$float, $ops, ROWS>(out, rows, weights, length)
        }
    };
}

/// The `SincInterpolator` methods that the SIMD interpolators share.
/// Expects `self.sincs` and `self.length`, and a sample type `T` bound by the backend's
/// sample trait `$sample`, which provides `accumulate_scaled_unsafe` and the fused-kernel methods.
macro_rules! simd_interpolator_methods {
    ($sample:ident) => {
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
            let len = self.length;
            let first = nearest[0].0;
            if nearest[nearest.len() - 1].0 == first {
                // All points share one integer index: blend in one pass, nothing spills over.
                let (out, last) = combined.split_at_mut(len);
                let blended =
                    with_blend_arrays!(self.sincs, nearest, weights, |rows, weights| unsafe {
                        <T as $sample>::blend_into_unsafe(out, rows, weights, len)
                    });
                if blended.is_some() {
                    last[0] = T::zero();
                    return first;
                }
            }
            let min_idx = nearest.iter().map(|point| point.0).min().unwrap();
            // memset to zero — valid for f32/f64 since all-zero bits represent 0.0.
            unsafe {
                std::ptr::write_bytes(combined.as_mut_ptr(), 0, combined.len());
            }
            for (point, &weight) in nearest.iter().zip(weights.iter()) {
                let shift = (point.0 - min_idx) as usize;
                unsafe {
                    <T as $sample>::accumulate_scaled_unsafe(
                        &mut combined[shift..shift + len],
                        weight,
                        &self.sincs[point.1 as usize],
                        len,
                    );
                }
            }
            min_idx
        }

        #[inline]
        fn blended_dot_2ch(
            &self,
            wave0: &[T],
            wave1: &[T],
            index: usize,
            nearest: &[(isize, isize)],
            weights: &[T],
        ) -> Option<(T, T)> {
            let len = self.length;
            let wave0 = &wave0[index..index + len];
            let wave1 = &wave1[index..index + len];
            with_blend_arrays!(self.sincs, nearest, weights, |rows, weights| unsafe {
                <T as $sample>::blended_dot_2ch_unsafe(wave0, wave1, rows, weights, len)
            })
        }

        #[inline]
        fn dot_products_1ch(
            &self,
            wave: &[T],
            index: usize,
            nearest: &[(isize, isize)],
            out: &mut [T],
        ) -> bool {
            let len = self.length;
            let wave = &wave[index..index + len];
            with_rows!(self.sincs, nearest, |rows| {
                let points = unsafe { <T as $sample>::dot_products_unsafe(wave, rows, len) };
                out[..points.len()].copy_from_slice(&points);
            })
            .is_some()
        }
    };
}
