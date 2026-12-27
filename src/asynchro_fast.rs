use crate::asynchro::{step_index, InnerResampler};
use crate::Sample;
use audioadapter::AdapterMut;
use std::marker::PhantomData;

macro_rules! t {
    // Shorter form of T::coerce(value)
    ($expression:expr) => {
        T::coerce($expression)
    };
}

/// Degree of the polynomial used for interpolation.
/// A higher degree gives a higher quality result, while taking longer to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolynomialDegree {
    /// Septic polynomial, fitted using 8 sample points.
    Septic,
    /// Quintic polynomial, fitted using 6 sample points.
    Quintic,
    /// Cubic polynomial, fitted using 4 sample points.
    Cubic,
    /// Linear polynomial, fitted using 2 sample points.
    Linear,
    /// Nearest, uses the nearest sample point without any fitting.
    Nearest,
}

impl PolynomialDegree {
    pub fn nbr_points(&self) -> usize {
        match self {
            PolynomialDegree::Nearest => 1,
            PolynomialDegree::Linear => 2,
            PolynomialDegree::Cubic => 4,
            PolynomialDegree::Quintic => 6,
            PolynomialDegree::Septic => 8,
        }
    }
}

/// Number of points before the one at x = 0, when interpolating between `nbr_points` points.
const fn points_before(nbr_points: usize) -> usize {
    (nbr_points - 1) / 2
}

/// Calculate the constant factors of the weights for Lagrange interpolation on `N` points.
fn lagrange_factors<T, const N: usize>() -> [T; N]
where
    T: Sample,
{
    std::array::from_fn(|n| {
        let product: f64 = (0..N)
            .filter(|m| *m != n)
            .map(|m| n as f64 - m as f64)
            .product();
        t!(1.0 / product)
    })
}

/// Calculate the weights of the `N` points for polynomial interpolation at x.
/// Points are assumed to be spaced by 1, with [points_before] points before x = 0.
#[inline(always)]
fn lagrange_weights<T, const N: usize>(x: T, factors: &[T; N]) -> [T; N]
where
    T: Sample,
{
    // Each weight is the product of the distances from x to all the other points.
    let distances: [T; N] = std::array::from_fn(|n| x - t!(n as f64 - points_before(N) as f64));
    let mut weights = *factors;
    let mut product = t!(1.0);
    for n in 0..N {
        weights[n] *= product;
        product *= distances[n];
    }
    product = t!(1.0);
    for n in (0..N).rev() {
        weights[n] *= product;
        product *= distances[n];
    }
    weights
}

/// Calculate the dot product, summing pairwise to let the compiler vectorize it.
#[inline(always)]
fn dot_product<T, const N: usize>(weights: &[T; N], yvals: &[T; N]) -> T
where
    T: Sample,
{
    let mut terms: [T; N] = std::array::from_fn(|n| weights[n] * yvals[n]);
    let mut len = N;
    while len > 1 {
        let half = len / 2;
        len -= half;
        for n in 0..half {
            terms[n] += terms[n + len];
        }
    }
    terms[0]
}

pub(crate) struct InnerPoly<T> {
    pub _phantom: PhantomData<T>,
    pub interpolation: PolynomialDegree,
}

/// Run the frame loop for interpolation between `N` points.
/// All channels of a frame share the same weights.
#[allow(clippy::too_many_arguments)]
fn process_frames<T, const N: usize>(
    mut idx: f64,
    nbr_frames: usize,
    channel_mask: &[bool],
    mut t_ratio: f64,
    t_ratio_increment: f64,
    wave_in: &[Vec<T>],
    wave_out: &mut dyn AdapterMut<T>,
    output_offset: usize,
) -> f64
where
    T: Sample,
{
    let factors = lagrange_factors::<T, N>();
    let start_offset = 2 * N as isize - points_before(N) as isize;
    for frame in 0..nbr_frames {
        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
        let idx_floor = idx.floor();
        let start = (idx_floor as isize + start_offset) as usize;
        let weights = lagrange_weights(t!(idx - idx_floor), &factors);
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                unsafe {
                    let buf = wave_in.get_unchecked(chan).get_unchecked(start..start + N);
                    let buf = &*(buf.as_ptr() as *const [T; N]);
                    wave_out.write_sample_unchecked(
                        chan,
                        frame + output_offset,
                        &dot_product(&weights, buf),
                    );
                }
            }
        }
    }
    idx
}

impl<T> InnerResampler<T> for InnerPoly<T>
where
    T: Sample,
{
    fn process(
        &mut self,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        wave_out: &mut dyn AdapterMut<T>,
        output_offset: usize,
    ) -> f64 {
        let process = match self.interpolation {
            PolynomialDegree::Septic => process_frames::<T, 8>,
            PolynomialDegree::Quintic => process_frames::<T, 6>,
            PolynomialDegree::Cubic => process_frames::<T, 4>,
            PolynomialDegree::Linear => process_frames::<T, 2>,
            PolynomialDegree::Nearest => process_frames::<T, 1>,
        };
        process(
            idx,
            nbr_frames,
            channel_mask,
            t_ratio,
            t_ratio_increment,
            wave_in,
            wave_out,
            output_offset,
        )
    }

    fn nbr_points(&self) -> usize {
        self.interpolation.nbr_points()
    }

    fn init_last_index(&self) -> f64 {
        -(self.interpolation.nbr_points() as f64 / 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audioadapter::Adapter;
    use audioadapter_buffers::owned::InterleavedOwned;
    use test_case::test_matrix;

    /// Interpolation on N points must reproduce any polynomial of a degree below N.
    #[test_log::test(test_matrix([
        PolynomialDegree::Septic,
        PolynomialDegree::Quintic,
        PolynomialDegree::Cubic,
        PolynomialDegree::Linear,
        PolynomialDegree::Nearest
    ]))]
    fn reproduces_polynomial(degree: PolynomialDegree) {
        let points = degree.nbr_points();
        // 1 + x + x^2 + ... with one term per point, scaled to be different for each channel.
        let polynomial = |chan: usize, pos: f64| {
            let x = pos / 20.0 - 1.0;
            (chan + 1) as f64 * (0..points).map(|n| x.powi(n as i32)).sum::<f64>()
        };
        let mut inner = InnerPoly {
            interpolation: degree,
            _phantom: PhantomData,
        };
        let (offset, nbr_frames, ratio, increment) = (2, 30, 0.7, 0.01);
        let start_idx = inner.init_last_index();
        let (mut idx, mut t_ratio) = (start_idx, ratio);
        let positions: Vec<f64> = (0..nbr_frames)
            .map(|_| {
                (idx, t_ratio) = step_index(idx, t_ratio, increment);
                idx
            })
            .collect();
        // Fill with NaN outside the points around the first and last positions,
        // to check that the points are centred on the position.
        let first = positions[0].floor() - ((points - 1) / 2) as f64;
        let last = positions[nbr_frames - 1].floor() + (points / 2) as f64;
        let wave_in: Vec<Vec<f64>> = (0..3)
            .map(|chan| {
                (0..60)
                    .map(|n| n as f64 - 2.0 * points as f64)
                    .map(|pos| {
                        if pos >= first && pos <= last {
                            polynomial(chan, pos)
                        } else {
                            f64::NAN
                        }
                    })
                    .collect()
            })
            .collect();
        let mut wave_out = InterleavedOwned::new(99.0, 3, nbr_frames + offset);
        let last_idx = inner.process(
            start_idx,
            nbr_frames,
            &[true, false, true],
            ratio,
            increment,
            &wave_in,
            &mut wave_out,
            offset,
        );
        for (frame, pos) in positions.iter().enumerate() {
            for chan in [0, 2] {
                let value = wave_out.read_sample(chan, frame + offset).unwrap();
                approx::assert_abs_diff_eq!(value, polynomial(chan, *pos), epsilon = 1e-10);
            }
            assert_eq!(wave_out.read_sample(1, frame + offset), Some(99.0));
        }
        assert_eq!(last_idx, idx);
    }
}
