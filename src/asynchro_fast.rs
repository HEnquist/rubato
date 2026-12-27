use crate::asynchro::{step_index, use_whole_frames, InnerResampler};
use crate::Sample;
use audioadapter::AdapterMut;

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

/// Interpolate between the `N` points of `buf` from `start`.
///
/// # Safety
///
/// The points must be within `buf`.
#[inline(always)]
unsafe fn interpolate<T, const N: usize>(buf: &[T], start: usize, weights: &[T; N]) -> T
where
    T: Sample,
{
    let points = buf.get_unchecked(start..start + N);
    dot_product(weights, &*(points.as_ptr() as *const [T; N]))
}

pub(crate) struct InnerPoly<T> {
    pub interpolation: PolynomialDegree,
    /// Buffer for writing whole frames, with one value per channel.
    pub frame_buf: Vec<T>,
}

/// Run the frame loop for interpolation between `N` points.
/// All channels of a frame share the same weights.
///
/// `WHOLE` is the result of [use_whole_frames].
/// It is a const parameter since having both ways in the same frame loop slows down both.
#[allow(clippy::too_many_arguments)]
fn process_frames<T, const N: usize, const WHOLE: bool>(
    mut idx: f64,
    nbr_frames: usize,
    channel_mask: &[bool],
    mut t_ratio: f64,
    t_ratio_increment: f64,
    wave_in: &[Vec<T>],
    nbr_history: usize,
    wave_out: &mut dyn AdapterMut<T>,
    output_offset: usize,
    frame_buf: &mut [T],
) -> f64
where
    T: Sample,
{
    let factors = lagrange_factors::<T, N>();
    let start_offset = nbr_history as isize - points_before(N) as isize;
    for frame in 0..nbr_frames {
        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
        let idx_floor = idx.floor();
        let start = (idx_floor as isize + start_offset) as usize;
        let weights = lagrange_weights(t!(idx - idx_floor), &factors);
        if WHOLE {
            for (sample, buf) in frame_buf.iter_mut().zip(wave_in) {
                *sample = unsafe { interpolate(buf, start, &weights) };
            }
            wave_out.copy_from_slice_to_frame(frame + output_offset, 0, frame_buf);
            continue;
        }
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                unsafe {
                    let value = interpolate(wave_in.get_unchecked(chan), start, &weights);
                    wave_out.write_sample_unchecked(chan, frame + output_offset, &value);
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
        nbr_history: usize,
        wave_out: &mut dyn AdapterMut<T>,
        output_offset: usize,
    ) -> f64 {
        let process = match (self.interpolation, use_whole_frames(channel_mask)) {
            (PolynomialDegree::Septic, false) => process_frames::<T, 8, false>,
            (PolynomialDegree::Septic, true) => process_frames::<T, 8, true>,
            (PolynomialDegree::Quintic, false) => process_frames::<T, 6, false>,
            (PolynomialDegree::Quintic, true) => process_frames::<T, 6, true>,
            (PolynomialDegree::Cubic, false) => process_frames::<T, 4, false>,
            (PolynomialDegree::Cubic, true) => process_frames::<T, 4, true>,
            (PolynomialDegree::Linear, false) => process_frames::<T, 2, false>,
            (PolynomialDegree::Linear, true) => process_frames::<T, 2, true>,
            (PolynomialDegree::Nearest, false) => process_frames::<T, 1, false>,
            (PolynomialDegree::Nearest, true) => process_frames::<T, 1, true>,
        };
        process(
            idx,
            nbr_frames,
            channel_mask,
            t_ratio,
            t_ratio_increment,
            wave_in,
            nbr_history,
            wave_out,
            output_offset,
            &mut self.frame_buf,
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
    /// The masks cover writing of both single samples and whole frames.
    #[test_log::test(test_matrix(
        [
            PolynomialDegree::Septic,
            PolynomialDegree::Quintic,
            PolynomialDegree::Cubic,
            PolynomialDegree::Linear,
            PolynomialDegree::Nearest
        ],
        [[true, false, true, true, true, true], [true; 6]]
    ))]
    fn reproduces_polynomial(degree: PolynomialDegree, mask: [bool; 6]) {
        let points = degree.nbr_points();
        // 1 + x + x^2 + ... with one term per point, scaled to be different for each channel.
        let polynomial = |chan: usize, pos: f64| {
            let x = pos / 20.0 - 1.0;
            (chan + 1) as f64 * (0..points).map(|n| x.powi(n as i32)).sum::<f64>()
        };
        let mut inner = InnerPoly {
            interpolation: degree,
            frame_buf: vec![0.0; mask.len()],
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
        let wave_in: Vec<Vec<f64>> = (0..mask.len())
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
        let mut wave_out = InterleavedOwned::new(99.0, mask.len(), nbr_frames + offset);
        let last_idx = inner.process(
            start_idx,
            nbr_frames,
            &mask,
            ratio,
            increment,
            &wave_in,
            2 * points,
            &mut wave_out,
            offset,
        );
        for (frame, pos) in positions.iter().enumerate() {
            for (chan, active) in mask.iter().enumerate() {
                let value = wave_out.read_sample(chan, frame + offset).unwrap();
                let expected = if *active {
                    polynomial(chan, *pos)
                } else {
                    99.0
                };
                approx::assert_abs_diff_eq!(value, expected, epsilon = 1e-10);
            }
        }
        assert_eq!(last_idx, idx);
    }
}
