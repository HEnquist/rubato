use crate::asynchro::{step_index, InnerResampler};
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

/// Perform septic polynomial interpolation to get value at x.
/// Input points are assumed to be at x = -3, -2, -1, 0, 1, 2, 3, 4.
pub fn interp_septic<T>(x: T, yvals: &[T]) -> T
where
    T: Sample,
{
    let a = yvals[0];
    let b = yvals[1];
    let c = yvals[2];
    let d = yvals[3];
    let e = yvals[4];
    let f = yvals[5];
    let g = yvals[6];
    let h = yvals[7];
    let k7 = -a + t!(7.0) * b - t!(21.0) * c + t!(35.0) * d - t!(35.0) * e + t!(21.0) * f
        - t!(7.0) * g
        + h;
    let k6 = t!(7.0) * a - t!(42.0) * b + t!(105.0) * c - t!(140.0) * d + t!(105.0) * e
        - t!(42.0) * f
        + t!(7.0) * g;
    let k5 = -t!(7.0) * a - t!(14.0) * b + t!(189.0) * c - t!(490.0) * d + t!(595.0) * e
        - t!(378.0) * f
        + t!(119.0) * g
        - t!(14.0) * h;
    let k4 = -t!(35.0) * a + t!(420.0) * b - t!(1365.0) * c + t!(1960.0) * d - t!(1365.0) * e
        + t!(420.0) * f
        - t!(35.0) * g;
    let k3 = t!(56.0) * a - t!(497.0) * b + t!(336.0) * c + t!(1715.0) * d - t!(3080.0) * e
        + t!(1869.0) * f
        - t!(448.0) * g
        + t!(49.0) * h;
    let k2 = t!(28.0) * a - t!(378.0) * b + t!(3780.0) * c - t!(6860.0) * d + t!(3780.0) * e
        - t!(378.0) * f
        + t!(28.0) * g;
    let k1 = -t!(48.0) * a + t!(504.0) * b - t!(3024.0) * c - t!(1260.0) * d + t!(5040.0) * e
        - t!(1512.0) * f
        + t!(336.0) * g
        - t!(36.0) * h;
    let k0 = t!(5040.0) * d;
    let val = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * (k5 + x * (k6 + x * k7))))));
    t!(1.0 / 5040.0) * val
}

/// Perform quintic polynomial interpolation to get value at x.
/// Input points are assumed to be at x = -2, -1, 0, 1, 2, 3.
pub fn interp_quintic<T>(x: T, yvals: &[T]) -> T
where
    T: Sample,
{
    let a = yvals[0];
    let b = yvals[1];
    let c = yvals[2];
    let d = yvals[3];
    let e = yvals[4];
    let f = yvals[5];
    let k5 = -a + t!(5.0) * b - t!(10.0) * c + t!(10.0) * d - t!(5.0) * e + f;
    let k4 = t!(5.0) * a - t!(20.0) * b + t!(30.0) * c - t!(20.0) * d + t!(5.0) * e;
    let k3 = -t!(5.0) * a - t!(5.0) * b + t!(50.0) * c - t!(70.0) * d + t!(35.0) * e - t!(5.0) * f;
    let k2 = -t!(5.0) * a + t!(80.0) * b - t!(150.0) * c + t!(80.0) * d - t!(5.0) * e;
    let k1 = t!(6.0) * a - t!(60.0) * b - t!(40.0) * c + t!(120.0) * d - t!(30.0) * e + t!(4.0) * f;
    let k0 = t!(120.0) * c;
    let val = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * k5))));
    t!(1.0 / 120.0) * val
}

/// Perform cubic polynomial interpolation to get value at x.
/// Input points are assumed to be at x = -1, 0, 1, 2.
pub fn interp_cubic<T>(x: T, yvals: &[T]) -> T
where
    T: Sample,
{
    let a0 = yvals[1];
    let a1 = -t!(1.0 / 3.0) * yvals[0] - t!(0.5) * yvals[1] + yvals[2] - t!(1.0 / 6.0) * yvals[3];
    let a2 = t!(0.5) * (yvals[0] + yvals[2]) - yvals[1];
    let a3 = t!(0.5) * (yvals[1] - yvals[2]) + t!(1.0 / 6.0) * (yvals[3] - yvals[0]);
    a0 + x * (a1 + x * (a2 + x * a3))
}

/// Linear interpolation between two points at x=0 and x=1.
pub fn interp_lin<T>(x: T, yvals: &[T]) -> T
where
    T: Sample,
{
    yvals[0] + x * (yvals[1] - yvals[0])
}

/// Number of frames to interpolate before writing them to the output.
const BLOCK_SIZE: usize = 64;

pub(crate) struct InnerPoly<T> {
    interpolation: PolynomialDegree,
    // Scratch space for one block of frames. The input samples are stored with one array for each
    // interpolation point, to let the compiler vectorize the interpolation.
    starts: [isize; BLOCK_SIZE],
    fracs: [T; BLOCK_SIZE],
    points: [[T; BLOCK_SIZE]; 8],
    output: [T; BLOCK_SIZE],
}

impl<T> InnerPoly<T>
where
    T: Sample,
{
    pub(crate) fn new(interpolation: PolynomialDegree) -> Self {
        Self {
            interpolation,
            starts: [0; BLOCK_SIZE],
            fracs: [T::zero(); BLOCK_SIZE],
            points: [[T::zero(); BLOCK_SIZE]; 8],
            output: [T::zero(); BLOCK_SIZE],
        }
    }

    /// Run the frame loop with `interpolate` on `N` points, where the first one is `before`
    /// samples before the integer part of the position.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn process_frames<const N: usize>(
        &mut self,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        wave_out: &mut dyn AdapterMut<T>,
        output_offset: usize,
        before: isize,
        interpolate: impl Fn(T, &[T]) -> T,
    ) -> f64 {
        let offset = 2 * N as isize - before;
        for first_frame in (0..nbr_frames).step_by(BLOCK_SIZE) {
            let block_len = BLOCK_SIZE.min(nbr_frames - first_frame);
            let starts = &mut self.starts[..block_len];
            (idx, t_ratio) = step_block(idx, t_ratio, t_ratio_increment, starts, &mut self.fracs);
            for (chan, active) in channel_mask.iter().enumerate() {
                if *active {
                    for (n, start) in starts.iter().enumerate() {
                        let start = (start + offset) as usize;
                        let yvals =
                            unsafe { wave_in.get_unchecked(chan).get_unchecked(start..start + N) };
                        for (point, yval) in self.points.iter_mut().zip(yvals) {
                            point[n] = *yval;
                        }
                    }
                    #[allow(clippy::needless_range_loop)]
                    for n in 0..block_len {
                        let yvals: [T; N] = std::array::from_fn(|p| self.points[p][n]);
                        self.output[n] = interpolate(self.fracs[n], &yvals);
                    }
                    wave_out.copy_from_slice_to_channel(
                        chan,
                        output_offset + first_frame,
                        &self.output[..block_len],
                    );
                }
            }
        }
        idx
    }
}

/// Step one frame for each element of `starts`, and store the positions split into integer and
/// fractional parts. Returns the updated `idx` and `t_ratio`.
// Not inlined, since that makes the compiler keep `t_ratio` on the stack.
#[inline(never)]
fn step_block<T>(
    mut idx: f64,
    mut t_ratio: f64,
    t_ratio_increment: f64,
    starts: &mut [isize],
    fracs: &mut [T],
) -> (f64, f64)
where
    T: Sample,
{
    for (start, frac) in starts.iter_mut().zip(fracs) {
        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
        *start = floor(idx);
        *frac = t!(idx - *start as f64);
    }
    (idx, t_ratio)
}

/// Same as `x.floor() as isize`, which is a slow library call on x86_64 without SSE4.1.
#[inline(always)]
fn floor(x: f64) -> isize {
    let truncated = x as isize;
    truncated - (truncated as f64 > x) as isize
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
        macro_rules! process_frames {
            ($nbr_points:literal, $before:literal, $interpolate:expr) => {
                self.process_frames::<$nbr_points>(
                    idx,
                    nbr_frames,
                    channel_mask,
                    t_ratio,
                    t_ratio_increment,
                    wave_in,
                    wave_out,
                    output_offset,
                    $before,
                    $interpolate,
                )
            };
        }
        match self.interpolation {
            PolynomialDegree::Septic => process_frames!(8, 3, interp_septic),
            PolynomialDegree::Quintic => process_frames!(6, 2, interp_quintic),
            PolynomialDegree::Cubic => process_frames!(4, 1, interp_cubic),
            PolynomialDegree::Linear => process_frames!(2, 0, interp_lin),
            PolynomialDegree::Nearest => process_frames!(1, 0, |_, yvals| yvals[0]),
        }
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
    use audioadapter_buffers::owned::InterleavedOwned;
    use test_case::test_matrix;

    /// The block processing must give the same result as interpolating one frame at a time,
    /// for numbers of frames around and above the block size.
    #[test_matrix(
        [
            PolynomialDegree::Septic,
            PolynomialDegree::Quintic,
            PolynomialDegree::Cubic,
            PolynomialDegree::Linear,
            PolynomialDegree::Nearest
        ],
        [1, 63, 64, 65, 200]
    )]
    fn blocks_match_single_frames(degree: PolynomialDegree, nbr_frames: usize) {
        let points = degree.nbr_points();
        let wave: Vec<Vec<f32>> = (1..=3)
            .map(|chan| (0..400).map(|n| ((n * n * chan) as f32).sin()).collect())
            .collect();
        let mask = [true, false, true];
        let (offset, start_idx, start_ratio, increment) = (5, -(points as f64), 1.7, -0.004);
        let mut output = InterleavedOwned::<f32>::new(9.0, 3, nbr_frames + 2 * offset);
        let end_idx = InnerPoly::new(degree).process(
            start_idx,
            nbr_frames,
            &mask,
            start_ratio,
            increment,
            &wave,
            &mut output,
            offset,
        );

        let mut expected = vec![9.0f32; 3 * (nbr_frames + 2 * offset)];
        let (mut idx, mut t_ratio) = (start_idx, start_ratio);
        for frame in 0..nbr_frames {
            (idx, t_ratio) = step_index(idx, t_ratio, increment);
            let start = idx.floor() as isize + 2 * points as isize - (points as isize - 1) / 2;
            let frac = (idx - idx.floor()) as f32;
            for chan in [0, 2] {
                let yvals = &wave[chan][start as usize..start as usize + points];
                expected[3 * (frame + offset) + chan] = match degree {
                    PolynomialDegree::Septic => interp_septic(frac, yvals),
                    PolynomialDegree::Quintic => interp_quintic(frac, yvals),
                    PolynomialDegree::Cubic => interp_cubic(frac, yvals),
                    PolynomialDegree::Linear => interp_lin(frac, yvals),
                    PolynomialDegree::Nearest => yvals[0],
                };
            }
        }
        assert_eq!(end_idx, idx);
        assert_eq!(output.take_data(), expected);
    }

    #[test]
    fn floor_matches_std() {
        for x in [-2.0, -1.5, -1.0, -0.1, -1e-300, 0.0, 0.1, 1.0, 1.9, 1e15] {
            assert_eq!(floor(x), x.floor() as isize);
        }
    }
}
