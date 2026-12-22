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
//! and stamps out the kernels with `fused_kernels!` under its own target features.

/// The vector operations a SIMD backend provides for one sample type.
///
/// # Safety
///
/// Every method requires the CPU features of the backend.
/// `load` and `store` also require `LANES` valid values at `ptr`.
pub(crate) trait SimdOps<T> {
    /// The vector register type.
    type V: Copy;
    /// The number of `T` values in one vector.
    const LANES: usize;
    unsafe fn zero() -> Self::V;
    unsafe fn splat(value: T) -> Self::V;
    unsafe fn load(ptr: *const T) -> Self::V;
    unsafe fn store(ptr: *mut T, value: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    /// `acc + a * b`, as a fused multiply-add where the backend has one.
    unsafe fn mul_add(acc: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// The sum of all lanes.
    unsafe fn hsum(value: Self::V) -> T;
}

/// Define the shared kernels for a SIMD backend, compiled with the target features `features`,
/// with `acc` vector accumulators per output in the fused kernels.
///
/// Every kernel requires `length` to be a multiple of 8,
/// and at least `length` valid values in every wave, row and output.
macro_rules! fused_kernels {
    (acc = $acc:expr, features = [$($feature:literal),+]) => {
        /// Number of vector accumulators per output in the fused kernels.
        const FUSED_ACC: usize = $acc;

        /// Blend the `N` sinc `rows` with the splatted weights `w` into `K` consecutive vectors
        /// starting at offset `o`. The `K` blends run in lockstep, which keeps more independent
        /// operations in flight than finishing one blend before starting the next.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blend<T, S, const N: usize, const K: usize>(
            rows: &[&[T]; N],
            w: &[S::V; N],
            o: usize,
        ) -> [S::V; K]
        where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let mut f = [S::zero(); K];
            for k in 0..K {
                f[k] = S::mul(w[0], S::load(rows[0].as_ptr().add(o + k * S::LANES)));
            }
            for i in 1..N {
                for k in 0..K {
                    let r = S::load(rows[i].as_ptr().add(o + k * S::LANES));
                    f[k] = S::mul_add(f[k], w[i], r);
                }
            }
            f
        }

        /// Add up `K` accumulators and sum the lanes.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_sum<T, S, const K: usize>(acc: [S::V; K]) -> T
        where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let mut s = acc[0];
            for a in &acc[1..] {
                s = S::add(s, *a);
            }
            S::hsum(s)
        }

        /// Splat each of the `N` weights into a vector.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_splat<T: Copy, S, const N: usize>(weights: [T; N]) -> [S::V; N]
        where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let mut w = [S::zero(); N];
            for i in 0..N {
                w[i] = S::splat(weights[i]);
            }
            w
        }

        /// Blend the `N` sinc `rows` with `weights` and dot the blend with two waves.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blended_dot_2ch<T: Copy, S, const N: usize>(
            wave0: &[T],
            wave1: &[T],
            rows: [&[T]; N],
            weights: [T; N],
            length: usize,
        ) -> (T, T)
        where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let w = fused_splat::<T, S, N>(weights);
            let mut acc0 = [S::zero(); FUSED_ACC];
            let mut acc1 = [S::zero(); FUSED_ACC];
            let step = FUSED_ACC * S::LANES;
            let mut idx = 0;
            for _ in 0..length / step {
                let f = fused_blend::<T, S, N, FUSED_ACC>(&rows, &w, idx);
                for k in 0..FUSED_ACC {
                    let o = idx + k * S::LANES;
                    acc0[k] = S::mul_add(acc0[k], S::load(wave0.as_ptr().add(o)), f[k]);
                    acc1[k] = S::mul_add(acc1[k], S::load(wave1.as_ptr().add(o)), f[k]);
                }
                idx += step;
            }
            for _ in 0..(length % step) / S::LANES {
                let [f] = fused_blend::<T, S, N, 1>(&rows, &w, idx);
                acc0[0] = S::mul_add(acc0[0], S::load(wave0.as_ptr().add(idx)), f);
                acc1[0] = S::mul_add(acc1[0], S::load(wave1.as_ptr().add(idx)), f);
                idx += S::LANES;
            }
            (
                fused_sum::<T, S, FUSED_ACC>(acc0),
                fused_sum::<T, S, FUSED_ACC>(acc1),
            )
        }

        /// Dot `wave` with each of the `N` sinc `rows`, loading each part of the wave once,
        /// with `K` vector accumulators per row.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_dot_products<T: Copy, S, const N: usize, const K: usize>(
            wave: &[T],
            rows: [&[T]; N],
            length: usize,
        ) -> [T; N]
        where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let mut acc = [[S::zero(); K]; N];
            let step = K * S::LANES;
            let mut idx = 0;
            for _ in 0..length / step {
                for k in 0..K {
                    let o = idx + k * S::LANES;
                    let x = S::load(wave.as_ptr().add(o));
                    for i in 0..N {
                        acc[i][k] = S::mul_add(acc[i][k], x, S::load(rows[i].as_ptr().add(o)));
                    }
                }
                idx += step;
            }
            for _ in 0..(length % step) / S::LANES {
                let x = S::load(wave.as_ptr().add(idx));
                for i in 0..N {
                    acc[i][0] = S::mul_add(acc[i][0], x, S::load(rows[i].as_ptr().add(idx)));
                }
                idx += S::LANES;
            }
            // Any value will do to initialise `out`, every element is overwritten.
            let mut out = [wave[0]; N];
            for i in 0..N {
                out[i] = fused_sum::<T, S, K>(acc[i]);
            }
            out
        }

        /// Add `scale * input` to `out`.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_accumulate_scaled<T: Copy, S>(
            out: &mut [T],
            scale: T,
            input: &[T],
            length: usize,
        ) where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let scale = S::splat(scale);
            let (src, dst) = (input.as_ptr(), out.as_mut_ptr());
            let mut idx = 0;
            for _ in 0..length / S::LANES {
                let sum = S::mul_add(S::load(dst.add(idx)), scale, S::load(src.add(idx)));
                S::store(dst.add(idx), sum);
                idx += S::LANES;
            }
        }

        /// Write the blend of the `N` sinc `rows` with `weights` to `out`.
        #[inline]
        #[target_feature($(enable = $feature),+)]
        unsafe fn fused_blend_into<T: Copy, S, const N: usize>(
            out: &mut [T],
            rows: [&[T]; N],
            weights: [T; N],
            length: usize,
        ) where
            S: $crate::sinc_interpolator::fused::SimdOps<T>,
        {
            let w = fused_splat::<T, S, N>(weights);
            let step = FUSED_ACC * S::LANES;
            let mut idx = 0;
            for _ in 0..length / step {
                let f = fused_blend::<T, S, N, FUSED_ACC>(&rows, &w, idx);
                for k in 0..FUSED_ACC {
                    S::store(out.as_mut_ptr().add(idx + k * S::LANES), f[k]);
                }
                idx += step;
            }
            for _ in 0..(length % step) / S::LANES {
                let [f] = fused_blend::<T, S, N, 1>(&rows, &w, idx);
                S::store(out.as_mut_ptr().add(idx), f);
                idx += S::LANES;
            }
        }
    };
}

/// Declare the fused-kernel methods in a SIMD sample trait.
macro_rules! fused_sample_decls {
    () => {
        /// Blend the `N` sinc `rows` with `weights` and dot the result with two waves, in one pass.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `wave0`, `wave1` and every row hold at least `length`
        /// values, and that `length` is a multiple of 8.
        unsafe fn blended_dot_2ch_unsafe<const N: usize>(
            wave0: &[Self],
            wave1: &[Self],
            rows: [&[Self]; N],
            weights: [Self; N],
            length: usize,
        ) -> (Self, Self);

        /// Dot `wave` with each of the `N` sinc `rows`, loading each part of the wave once.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `wave` and every row hold at least `length` values,
        /// and that `length` is a multiple of 8.
        unsafe fn dot_products_unsafe<const N: usize>(
            wave: &[Self],
            rows: [&[Self]; N],
            length: usize,
        ) -> [Self; N];

        /// Write the blend of the `N` sinc `rows` with `weights` to `out`.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `out` and every row hold at least `length` values,
        /// and that `length` is a multiple of 8.
        unsafe fn blend_into_unsafe<const N: usize>(
            out: &mut [Self],
            rows: [&[Self]; N],
            weights: [Self; N],
            length: usize,
        );
    };
}

/// Implement the kernel methods of a SIMD sample trait for the sample type `$t`,
/// with the vector operations of `$ops` and `$k` vector accumulators in the single dot product.
///
/// `get_sinc_dot_product_unsafe` and `accumulate_scaled_unsafe` are compiled with the target
/// features `features`, which keeps them out of the resampler loop.
/// Inlined there, they slowed the AVX resampler by up to 9%, the fused paths included.
macro_rules! fused_sample_methods {
    ($t:ty, $ops:ty, dot_acc = $k:expr, features = [$($feature:literal),+]) => {
        #[target_feature($(enable = $feature),+)]
        unsafe fn get_sinc_dot_product_unsafe(
            wave: &[$t],
            index: usize,
            sinc: &[$t],
            length: usize,
        ) -> $t {
            let wave = &wave[index..index + length];
            fused_dot_products::<$t, $ops, 1, $k>(wave, [sinc], length)[0]
        }

        #[target_feature($(enable = $feature),+)]
        unsafe fn accumulate_scaled_unsafe(out: &mut [$t], scale: $t, input: &[$t], length: usize) {
            fused_accumulate_scaled::<$t, $ops>(out, scale, input, length)
        }

        #[inline]
        unsafe fn blended_dot_2ch_unsafe<const N: usize>(
            wave0: &[$t],
            wave1: &[$t],
            rows: [&[$t]; N],
            weights: [$t; N],
            length: usize,
        ) -> ($t, $t) {
            fused_blended_dot_2ch::<$t, $ops, N>(wave0, wave1, rows, weights, length)
        }

        #[inline]
        unsafe fn dot_products_unsafe<const N: usize>(
            wave: &[$t],
            rows: [&[$t]; N],
            length: usize,
        ) -> [$t; N] {
            fused_dot_products::<$t, $ops, N, FUSED_ACC>(wave, rows, length)
        }

        #[inline]
        unsafe fn blend_into_unsafe<const N: usize>(
            out: &mut [$t],
            rows: [&[$t]; N],
            weights: [$t; N],
            length: usize,
        ) {
            fused_blend_into::<$t, $ops, N>(out, rows, weights, length)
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
                let blended = with_blend_arrays!(self.sincs, nearest, weights, |rows, w| unsafe {
                    <T as $sample>::blend_into_unsafe(out, rows, w, len)
                });
                if blended.is_some() {
                    last[0] = T::zero();
                    return first;
                }
            }
            let min_idx = nearest.iter().map(|n| n.0).min().unwrap();
            // memset to zero — valid for f32/f64 since all-zero bits represent 0.0.
            unsafe {
                std::ptr::write_bytes(combined.as_mut_ptr(), 0, combined.len());
            }
            for (n, &w) in nearest.iter().zip(weights.iter()) {
                let shift = (n.0 - min_idx) as usize;
                unsafe {
                    <T as $sample>::accumulate_scaled_unsafe(
                        &mut combined[shift..shift + len],
                        w,
                        &self.sincs[n.1 as usize],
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
            let w0 = &wave0[index..index + len];
            let w1 = &wave1[index..index + len];
            with_blend_arrays!(self.sincs, nearest, weights, |rows, w| unsafe {
                <T as $sample>::blended_dot_2ch_unsafe(w0, w1, rows, w, len)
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
