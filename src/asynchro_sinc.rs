use crate::asynchro::{step_index, use_whole_frames, InnerResampler};
use crate::interpolation::*;
#[cfg(target_arch = "x86_64")]
use crate::sinc_interpolator::sinc_interpolator_avx::AvxInterpolator;
#[cfg(target_arch = "aarch64")]
use crate::sinc_interpolator::sinc_interpolator_neon::NeonInterpolator;
#[cfg(target_arch = "x86_64")]
use crate::sinc_interpolator::sinc_interpolator_sse::SseInterpolator;
use crate::sinc_interpolator::{
    AlignedBuf, AnyInterpolator, AvxSample, NeonSample, ScalarInterpolator, SincInterpolator,
    SseSample,
};
use crate::windows::{calculate_cutoff, WindowFunction};
use crate::Sample;
use audioadapter::AdapterMut;

macro_rules! t {
    // Shorter form of T::coerce(value)
    ($expression:expr) => {
        T::coerce($expression)
    };
}

/// A struct holding the parameters for sinc interpolation.
#[derive(Debug, Clone, Copy)]
pub struct SincInterpolationParameters {
    /// Length of the windowed sinc interpolation filter.
    /// Higher values can allow a higher cut-off frequency leading to less high frequency roll-off
    /// at the expense of higher CPU usage. 256 is a good starting point.
    /// The value will be rounded up to the nearest multiple of 8.
    pub sinc_len: usize,
    /// Relative cutoff frequency of the sinc interpolation filter
    /// (relative to the lowest one of fs_in/2 or fs_out/2).
    ///
    /// `None` (the default) lets the resampler choose the cutoff automatically with
    /// [calculate_cutoff], which picks the highest cutoff that keeps aliasing below the
    /// window's sidelobe level for the given filter length. This is the recommended setting.
    ///
    /// Set `Some(value)` only to override the automatic choice, for example to roll off
    /// earlier for more guard band, or to push the cutoff higher to preserve more high end.
    pub f_cutoff: Option<f32>,
    /// The number of intermediate points to use for interpolation.
    /// Higher values use more memory for storing the sinc filters.
    /// Only the points actually needed are calculated during processing
    /// so a larger number does not directly lead to higher CPU usage.
    /// A lower value helps in keeping the sincs in the CPU cache. Start at 128.
    /// The value will be raised to the lowest one that works with the selected `interpolation`,
    /// 3 for `Cubic` and `Quadratic`, 2 for `Linear` and 1 for `Nearest`.
    pub oversampling_factor: usize,
    /// Interpolation type, see `SincInterpolationType`
    pub interpolation: SincInterpolationType,
    /// Window function to use.
    pub window: WindowFunction,
}

impl Default for SincInterpolationParameters {
    /// The defaults match [new](SincInterpolationParameters::new) called with a `sinc_len`
    /// of 256 and a [BlackmanHarris2](WindowFunction::BlackmanHarris2) window: an automatic
    /// cutoff, `oversampling_factor` 128 and [Cubic](SincInterpolationType::Cubic) interpolation.
    fn default() -> Self {
        Self::new(256, WindowFunction::BlackmanHarris2)
    }
}

impl SincInterpolationParameters {
    /// Create a [SincInterpolationParameters] from the two parameters that determine the
    /// filter's frequency response: the filter length `sinc_len` and the `window` function.
    ///
    /// The cutoff frequency is left automatic (`f_cutoff` is `None`), so the resampler derives
    /// it from `sinc_len` and `window` with [calculate_cutoff]. The remaining fields start at
    /// sensible defaults: `oversampling_factor` 128 and [Cubic](SincInterpolationType::Cubic)
    /// interpolation. Chain the setters to adjust them:
    ///
    /// ```
    /// use rubato::{SincInterpolationParameters, SincInterpolationType, WindowFunction};
    ///
    /// let params = SincInterpolationParameters::new(256, WindowFunction::Blackman2)
    ///     .oversampling_factor(256)
    ///     .interpolation(SincInterpolationType::Linear);
    /// ```
    pub fn new(sinc_len: usize, window: WindowFunction) -> Self {
        SincInterpolationParameters {
            sinc_len,
            f_cutoff: None,
            oversampling_factor: 128,
            interpolation: SincInterpolationType::Cubic,
            window,
        }
    }

    /// Set the length of the windowed sinc interpolation filter.
    #[must_use]
    pub fn sinc_len(mut self, sinc_len: usize) -> Self {
        self.sinc_len = sinc_len;
        self
    }

    /// Set the window function.
    #[must_use]
    pub fn window(mut self, window: WindowFunction) -> Self {
        self.window = window;
        self
    }

    /// Override the relative cutoff frequency of the sinc interpolation filter.
    /// By default (see [new](Self::new)) the cutoff is derived from `sinc_len` and `window`;
    /// only set it explicitly if you have a specific value in mind.
    #[must_use]
    pub fn f_cutoff(mut self, f_cutoff: f32) -> Self {
        self.f_cutoff = Some(f_cutoff);
        self
    }

    /// Set the number of intermediate points to use for interpolation.
    #[must_use]
    pub fn oversampling_factor(mut self, oversampling_factor: usize) -> Self {
        self.oversampling_factor = oversampling_factor;
        self
    }

    /// Set the interpolation type.
    #[must_use]
    pub fn interpolation(mut self, interpolation: SincInterpolationType) -> Self {
        self.interpolation = interpolation;
        self
    }
}

/// Interpolation methods that can be selected. For asynchronous interpolation where the
/// ratio between input and output sample rates can be any number, it's not possible to
/// pre-calculate all the needed interpolation filters.
/// Instead they have to be computed as needed, which becomes impractical since the
/// sincs are very expensive to generate in terms of CPU time.
/// It's more efficient to combine the sinc filters with some other interpolation technique.
/// Then, sinc filters are used to provide a fixed number of interpolated points between input samples,
/// and then, the new value is calculated by interpolation between those points.
///
/// # Performance scaling with channel count
///
/// The figures below are approximations; actual performance varies with CPU architecture,
/// SIMD width, cache behaviour, and compiler optimisation.
///
/// Each interpolation mode evaluates N sinc filters per output sample (one per nearest point).
/// When processing multiple channels that share the same playback position, those N filters are
/// blended once into a single combined filter, and every channel then performs only one dot
/// product. The build cost of the combined filter is roughly equivalent to N dot products, so
/// the break-even point depends on the mode:
///
/// | Mode      | Nearest points (N) | Combined sinc used when |
/// |-----------|-------------------|-------------------------|
/// | Cubic     | 4                 | 2 or more channels      |
/// | Quadratic | 3                 | 3 or more channels      |
/// | Linear    | 2                 | 3 or more channels      |
/// | Nearest   | 1                 | never (no benefit)      |
///
/// The table below shows the total cost in dot-product equivalents per output sample.
/// Building the combined filter requires one scaled-add pass over the sinc buffer for each
/// nearest point (comparable in cost to one dot product), then each channel runs one dot product:
///
/// | Mode      | 1 ch | 2 ch | 3 ch | 4 ch | M ch (above threshold) |
/// |-----------|------|------|------|------|------------------------|
/// | Cubic     | 4    | 6    | 7    | 8    | 4 + M (M ≥ 2)          |
/// | Quadratic | 3    | 6    | 6    | 7    | 3 + M (M ≥ 3)          |
/// | Linear    | 2    | 4    | 5    | 6    | 2 + M (M ≥ 3)          |
/// | Nearest   | 1    | 2    | 3    | 4    | M (always)             |
///
/// Once above the combined-sinc threshold, every mode costs exactly one additional
/// dot product per extra channel. Practical consequences:
///
/// - **Cubic at M channels ≈ Linear at M+2 channels** (both cost 4+M dp for M ≥ 3).
///   For example, 4-channel Cubic and 6-channel Linear both cost 8 dp per output sample.
/// - **Cubic at M channels ≈ Quadratic at M+1 channels** (both cost 4+M dp for M ≥ 3).
/// - **At 2 channels**, Cubic and Quadratic are equal (both 6 dp), so there is no reason
///   to choose Quadratic over Cubic for stereo content.
/// - **Upgrading from Linear to Cubic** above the threshold costs the same as adding
///   two more channels at the current mode — a fixed overhead, not a multiplier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SincInterpolationType {
    /// Cubic interpolation using the four nearest intermediate sinc points.
    /// A cubic polynomial is fitted to these points to compute each output sample.
    ///
    /// This gives the best quality-to-oversampling-factor trade-off: fewer intermediate
    /// points are needed compared to linear interpolation for the same artefact level.
    /// The cost relative to linear is roughly 2× at 1 channel, but at 2+ channels the
    /// combined-sinc optimisation brings it close to the cost of a single dot product
    /// per channel.
    Cubic,
    /// Quadratic interpolation using the three nearest intermediate sinc points.
    /// A quadratic polynomial is fitted to these points to compute each output sample.
    ///
    /// Quality and CPU cost lie between `Linear` and `Cubic`.
    /// The combined-sinc optimisation applies at 3 or more channels.
    Quadratic,
    /// Linear interpolation between the two nearest intermediate sinc points.
    ///
    /// This is the fastest mode for 1–2 channels but requires a larger
    /// `oversampling_factor` than cubic to achieve the same artefact floor.
    /// The combined-sinc optimisation applies at 3 or more channels.
    Linear,
    /// No interpolation: the nearest intermediate sinc point is used directly.
    ///
    /// This is useful when the ratio between input and output sample rates can be
    /// expressed exactly by a fraction with a small denominator, so that one of the
    /// pre-computed sinc points always falls exactly on the desired position.
    /// For example, upsampling 48 kHz to 96 kHz with `oversampling_factor = 2` is
    /// equivalent to synchronous resampling with no added artefacts.
    /// For 44.1 kHz to 48 kHz, `oversampling_factor = 160` achieves the same
    /// (since 48000 = 160/147 × 44100).
    ///
    /// Each output sample requires exactly one sinc dot product per channel regardless
    /// of channel count; there is no combined-sinc optimisation for this mode.
    Nearest,
}

/// Round the sinc length up to the multiple of 8 that the interpolators use.
pub(crate) fn round_sinc_len(sinc_len: usize) -> usize {
    sinc_len.next_multiple_of(8)
}

/// Resolve the relative cutoff frequency of the sinc filter.
///
/// An automatic cutoff is resolved against the rounded filter length, so that it
/// matches the filter that is actually built. When downsampling, the cutoff is
/// scaled by the resample ratio to keep it below the output Nyquist frequency.
pub(crate) fn resolve_cutoff(
    sinc_len: usize,
    resample_ratio: f64,
    f_cutoff: Option<f32>,
    window: WindowFunction,
) -> f32 {
    let f_cutoff = f_cutoff.unwrap_or_else(|| calculate_cutoff(round_sinc_len(sinc_len), window));
    if resample_ratio >= 1.0 {
        f_cutoff
    } else {
        f_cutoff * resample_ratio as f32
    }
}

pub fn make_interpolator<T>(
    sinc_len: usize,
    resample_ratio: f64,
    f_cutoff: Option<f32>,
    oversampling_factor: usize,
    window: WindowFunction,
) -> AnyInterpolator<T>
where
    T: AvxSample + SseSample + NeonSample + Sample,
{
    let f_cutoff = resolve_cutoff(sinc_len, resample_ratio, f_cutoff, window);
    let sinc_len = round_sinc_len(sinc_len);

    #[cfg(target_arch = "x86_64")]
    if let Ok(interpolator) =
        AvxInterpolator::<T>::new(sinc_len, oversampling_factor, f_cutoff, window)
    {
        return AnyInterpolator::Avx(interpolator);
    }

    #[cfg(target_arch = "x86_64")]
    if let Ok(interpolator) =
        SseInterpolator::<T>::new(sinc_len, oversampling_factor, f_cutoff, window)
    {
        return AnyInterpolator::Sse(interpolator);
    }

    #[cfg(target_arch = "aarch64")]
    if let Ok(interpolator) =
        NeonInterpolator::<T>::new(sinc_len, oversampling_factor, f_cutoff, window)
    {
        return AnyInterpolator::Neon(interpolator);
    }

    AnyInterpolator::Scalar(ScalarInterpolator::<T>::new(
        sinc_len,
        oversampling_factor,
        f_cutoff,
        window,
    ))
}

/// Get the fractional part of the subindex for time t.
///
/// This must round the same way as the `get_nearest_times_*` functions,
/// or the fraction can end up belonging to the neighbouring point.
#[inline]
fn subindex_fraction(t: f64, factor: usize) -> f64 {
    let subindex = (t - t.floor()) * factor as f64;
    subindex - subindex.floor()
}

/// Perform cubic polynomial interpolation to get value at x.
/// Input points are assumed to be at x = -1, 0, 1, 2.
#[inline]
pub fn interp_cubic<T>(x: T, yvals: &[T; 4]) -> T
where
    T: Sample,
{
    let a0 = yvals[1];
    let a1 = -t!(1.0 / 3.0) * yvals[0] - t!(0.5) * yvals[1] + yvals[2] - t!(1.0 / 6.0) * yvals[3];
    let a2 = t!(0.5) * (yvals[0] + yvals[2]) - yvals[1];
    let a3 = t!(0.5) * (yvals[1] - yvals[2]) + t!(1.0 / 6.0) * (yvals[3] - yvals[0]);
    let x2 = x * x;
    let x3 = x2 * x;
    a0 + a1 * x + a2 * x2 + a3 * x3
}

/// Compute the four blending weights for cubic interpolation at fractional position x.
/// These are the per-point coefficients such that interp_cubic(x, pts) == dot(weights, pts).
/// Input points are assumed to be at x = -1, 0, 1, 2.
#[inline]
pub fn interp_cubic_weights<T>(x: T) -> [T; 4]
where
    T: Sample,
{
    let x2 = x * x;
    let x3 = x2 * x;
    [
        t!(-1.0 / 3.0) * x + t!(0.5) * x2 - t!(1.0 / 6.0) * x3,
        t!(1.0) - t!(0.5) * x - x2 + t!(0.5) * x3,
        x + t!(0.5) * x2 - t!(0.5) * x3,
        -t!(1.0 / 6.0) * x + t!(1.0 / 6.0) * x3,
    ]
}

/// Perform quadratic polynomial interpolation to get value at x.
/// Input points are assumed to be at x = 0, 1, 2.
#[inline]
pub fn interp_quad<T>(x: T, yvals: &[T; 3]) -> T
where
    T: Sample,
{
    let a2 = yvals[0] - t!(2.0) * yvals[1] + yvals[2];
    let a1 = -t!(3.0) * yvals[0] + t!(4.0) * yvals[1] - yvals[2];
    let a0 = t!(2.0) * yvals[0];
    let x2 = x * x;
    t!(0.5) * (a0 + a1 * x + a2 * x2)
}

/// Compute the three blending weights for quadratic interpolation at fractional position x.
/// These are the per-point coefficients such that interp_quad(x, pts) == dot(weights, pts).
/// Input points are assumed to be at x = 0, 1, 2.
#[inline]
pub fn interp_quad_weights<T>(x: T) -> [T; 3]
where
    T: Sample,
{
    let x2 = x * x;
    [
        t!(0.5) * (t!(2.0) - t!(3.0) * x + x2),
        t!(0.5) * (t!(4.0) * x - t!(2.0) * x2),
        t!(0.5) * (x2 - x),
    ]
}

/// Perform linear interpolation between two points at x=0 and x=1.
#[inline]
pub fn interp_lin<T>(x: T, yvals: &[T; 2]) -> T
where
    T: Sample,
{
    yvals[0] + x * (yvals[1] - yvals[0])
}

/// Compute the two blending weights for linear interpolation at fractional position x.
/// These are the per-point coefficients such that interp_lin(x, pts) == dot(weights, pts).
#[inline]
pub fn interp_lin_weights<T>(x: T) -> [T; 2]
where
    T: Sample,
{
    [t!(1.0) - x, x]
}

pub(crate) struct InnerSinc<T>
where
    T: AvxSample + SseSample + NeonSample + Sample,
{
    pub interpolator: AnyInterpolator<T>,
    pub interpolation: SincInterpolationType,
    // Pre-allocated buffer for the combined sinc (used by the >2 channel path).
    // Length is interpolator.nbr_points() + 1. 32-byte aligned so 256-bit AVX
    // loads on it never cross a cache line boundary.
    combined: AlignedBuf<T>,
    // Buffer for writing whole frames, with one value per channel.
    frame_buf: Vec<T>,
}

impl<T> InnerSinc<T>
where
    T: AvxSample + SseSample + NeonSample + Sample,
{
    pub(crate) fn new(
        interpolator: AnyInterpolator<T>,
        interpolation: SincInterpolationType,
        nbr_channels: usize,
    ) -> Self {
        let len = interpolator.nbr_points() + 1;
        Self {
            interpolator,
            interpolation,
            combined: AlignedBuf::zeroed(len),
            frame_buf: vec![T::zero(); nbr_channels],
        }
    }

    /// Combined-sinc path: blend `nearest` sincs by `weights` into `self.combined`, then
    /// run one dot product per active channel. Used when channel count makes the build cost
    /// worthwhile (see `use_combined` thresholds in `process`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_combined_frame(
        &mut self,
        nearest: &[(isize, isize)],
        weights: &[T],
        interpolator_len: usize,
        channel_mask: &[bool],
        whole_frames: bool,
        wave_in: &[Vec<T>],
        nbr_history: usize,
        wave_out: &mut dyn AdapterMut<T>,
        frame: usize,
        output_offset: usize,
    ) {
        for n in nearest {
            self.interpolator.prefetch_sinc(n.1 as usize);
        }
        let min_idx = self
            .interpolator
            .make_combined_sinc(nearest, weights, &mut self.combined);
        let base = (min_idx + nbr_history as isize) as usize;
        if whole_frames {
            for (chan, buf) in wave_in.iter().enumerate() {
                self.frame_buf[chan] = self.combined_dot_product(buf, base, interpolator_len);
            }
            wave_out.copy_from_slice_to_frame(frame + output_offset, 0, &self.frame_buf);
            return;
        }
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                let result = self.combined_dot_product(&wave_in[chan], base, interpolator_len);
                wave_out.write_sample(chan, frame + output_offset, &result);
            }
        }
    }

    /// Dot product of `buf` from `base` with the combined sinc, including its extra last point.
    #[inline(always)]
    fn combined_dot_product(&self, buf: &[T], base: usize, interpolator_len: usize) -> T {
        self.interpolator
            .get_sinc_dot_product(buf, base, &self.combined[..interpolator_len])
            + self.combined[interpolator_len] * buf[base + interpolator_len]
    }

    /// Fused path for exactly two active channels `ch0` and `ch1`: blend the nearest sincs
    /// and dot both channels from `base` in one pass.
    /// Returns `false` if the interpolator has no fused implementation.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_fused_2ch_frame(
        &self,
        nearest: &[(isize, isize)],
        weights: &[T],
        base: usize,
        (ch0, ch1): (usize, usize),
        wave_in: &[Vec<T>],
        wave_out: &mut dyn AdapterMut<T>,
        frame: usize,
        output_offset: usize,
    ) -> bool {
        let Some((r0, r1)) =
            self.interpolator
                .blended_dot_2ch(&wave_in[ch0], &wave_in[ch1], base, nearest, weights)
        else {
            return false;
        };
        wave_out.write_sample(ch0, frame + output_offset, &r0);
        wave_out.write_sample(ch1, frame + output_offset, &r1);
        true
    }

    /// Fused path for exactly one active channel `chan`: dot the wave from `base` with each of
    /// the nearest sincs, loading the wave only once, and combine the results with `interp`.
    /// Returns `false` if the interpolator has no fused implementation.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_fused_1ch_frame<const N: usize>(
        &self,
        nearest: &[(isize, isize); N],
        base: usize,
        chan: usize,
        wave_in: &[Vec<T>],
        wave_out: &mut dyn AdapterMut<T>,
        frame: usize,
        output_offset: usize,
        interp: impl Fn(&[T; N]) -> T,
    ) -> bool {
        let mut points = [T::zero(); N];
        if !self
            .interpolator
            .dot_products_1ch(&wave_in[chan], base, nearest, &mut points)
        {
            return false;
        }
        wave_out.write_sample(chan, frame + output_offset, &interp(&points));
        true
    }

    /// Direct path: compute N separate sinc dot products per active channel and combine them
    /// with `interp`. Used for low channel counts where building a combined sinc costs more
    /// than the N separate dot products would.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_direct_frame<const N: usize>(
        &self,
        nearest: &[(isize, isize); N],
        channel_mask: &[bool],
        wave_in: &[Vec<T>],
        nbr_history: usize,
        wave_out: &mut dyn AdapterMut<T>,
        frame: usize,
        output_offset: usize,
        interp: impl Fn(&[T; N]) -> T,
    ) {
        let mut points = [T::zero(); N];
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                let buf = &wave_in[chan];
                for (ni, p) in nearest.iter().zip(points.iter_mut()) {
                    *p = self.interpolator.get_sinc_interpolated(
                        buf,
                        (ni.0 + nbr_history as isize) as usize,
                        ni.1 as usize,
                    );
                }
                wave_out.write_sample(chan, frame + output_offset, &interp(&points));
            }
        }
    }

    /// The frame loop for interpolation between `N` nearest sinc points.
    ///
    /// One or two active channels take the fused paths when the nearest points share one
    /// integer index. Otherwise the combined sinc is used from `combined_from` active channels
    /// up, and the direct path below that. An interpolator without a fused implementation
    /// is only asked once.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_points<const N: usize>(
        &mut self,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        nbr_history: usize,
        wave_out: &mut dyn AdapterMut<T>,
        output_offset: usize,
        combined_from: usize,
        get_nearest: impl Fn(f64, isize, &mut [(isize, isize); N]),
        get_weights: impl Fn(T) -> [T; N],
        interp: impl Fn(T, &[T; N]) -> T,
    ) -> f64 {
        let interpolator_len = self.interpolator.nbr_points();
        let oversampling_factor = self.interpolator.nbr_sincs();
        let active_count = channel_mask.iter().filter(|&&a| a).count();
        let mut active = channel_mask
            .iter()
            .enumerate()
            .filter(|(_, &a)| a)
            .map(|(c, _)| c);
        let mut fused = match active_count {
            1 => FusedChannels::One(active.next().unwrap()),
            2 => FusedChannels::Two(active.next().unwrap(), active.next().unwrap()),
            _ => FusedChannels::Other,
        };
        let use_combined = active_count >= combined_from;
        let whole_frames = use_whole_frames(channel_mask);
        let mut nearest = [(0isize, 0isize); N];
        for frame in 0..nbr_frames {
            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
            get_nearest(idx, oversampling_factor as isize, &mut nearest);
            let frac_offset = t!(subindex_fraction(idx, oversampling_factor));
            let first = nearest[0].0;
            if nearest[N - 1].0 == first {
                let base = (first + nbr_history as isize) as usize;
                let done = match fused {
                    FusedChannels::One(chan) => self.process_fused_1ch_frame(
                        &nearest,
                        base,
                        chan,
                        wave_in,
                        wave_out,
                        frame,
                        output_offset,
                        |pts| interp(frac_offset, pts),
                    ),
                    FusedChannels::Two(ch0, ch1) => self.process_fused_2ch_frame(
                        &nearest,
                        &get_weights(frac_offset),
                        base,
                        (ch0, ch1),
                        wave_in,
                        wave_out,
                        frame,
                        output_offset,
                    ),
                    FusedChannels::Other => false,
                };
                if done {
                    continue;
                }
                fused = FusedChannels::Other;
            }
            if use_combined {
                let weights = get_weights(frac_offset);
                self.process_combined_frame(
                    &nearest,
                    &weights,
                    interpolator_len,
                    channel_mask,
                    whole_frames,
                    wave_in,
                    nbr_history,
                    wave_out,
                    frame,
                    output_offset,
                );
            } else {
                self.process_direct_frame(
                    &nearest,
                    channel_mask,
                    wave_in,
                    nbr_history,
                    wave_out,
                    frame,
                    output_offset,
                    |pts| interp(frac_offset, pts),
                );
            }
        }
        idx
    }
}

/// Which fused path the active channels can take.
#[derive(Clone, Copy)]
enum FusedChannels {
    /// Exactly one active channel.
    One(usize),
    /// Exactly two active channels.
    Two(usize, usize),
    /// Any other number of active channels, or an interpolator without a fused path.
    Other,
}

impl<T> InnerResampler<T> for InnerSinc<T>
where
    T: AvxSample + SseSample + NeonSample + Sample,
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
        match self.interpolation {
            // 4 nearest points: the combined sinc pays off from 2 channels.
            SincInterpolationType::Cubic => self.process_points(
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                nbr_history,
                wave_out,
                output_offset,
                2,
                get_nearest_times_4,
                interp_cubic_weights,
                interp_cubic,
            ),
            // 3 nearest points: the combined sinc pays off from 3 channels.
            SincInterpolationType::Quadratic => self.process_points(
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                nbr_history,
                wave_out,
                output_offset,
                3,
                get_nearest_times_3,
                interp_quad_weights,
                interp_quad,
            ),
            // 2 nearest points: the combined sinc pays off from 3 channels.
            SincInterpolationType::Linear => self.process_points(
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                nbr_history,
                wave_out,
                output_offset,
                3,
                get_nearest_times_2,
                interp_lin_weights,
                interp_lin,
            ),
            SincInterpolationType::Nearest => {
                let mut t_ratio = t_ratio;
                let mut idx = idx;
                let oversampling_factor = self.interpolator.nbr_sincs();
                let whole_frames = use_whole_frames(channel_mask);
                let mut point;
                let mut nearest;
                for frame in 0..nbr_frames {
                    (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                    nearest = get_nearest_time(idx, oversampling_factor as isize);
                    if whole_frames {
                        for (chan, buf) in wave_in.iter().enumerate() {
                            self.frame_buf[chan] = self.interpolator.get_sinc_interpolated(
                                buf,
                                (nearest.0 + nbr_history as isize) as usize,
                                nearest.1 as usize,
                            );
                        }
                        wave_out.copy_from_slice_to_frame(
                            frame + output_offset,
                            0,
                            &self.frame_buf,
                        );
                        continue;
                    }
                    for (chan, active) in channel_mask.iter().enumerate() {
                        if *active {
                            let buf = &wave_in[chan];
                            point = self.interpolator.get_sinc_interpolated(
                                buf,
                                (nearest.0 + nbr_history as isize) as usize,
                                nearest.1 as usize,
                            );
                            wave_out.write_sample(chan, frame + output_offset, &point);
                        }
                    }
                }
                idx
            }
        }
    }

    fn nbr_points(&self) -> usize {
        self.interpolator.nbr_points()
    }

    fn init_last_index(&self) -> f64 {
        -(self.interpolator.nbr_points() as f64 - 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        interp_cubic, interp_cubic_weights, interp_lin, interp_lin_weights, interp_quad,
        interp_quad_weights,
    };

    #[test]
    fn int_cubic() {
        let yvals = [0.0f64, 2.0f64, 4.0f64, 6.0f64];
        let interp = interp_cubic(0.5f64, &yvals);
        assert_eq!(interp, 3.0f64);
    }

    #[test]
    fn int_lin_32() {
        let yvals = [1.0f32, 5.0f32];
        let interp = interp_lin(0.25f32, &yvals);
        assert_eq!(interp, 2.0f32);
    }

    #[test]
    fn int_cubic_32() {
        let yvals = [0.0f32, 2.0f32, 4.0f32, 6.0f32];
        let interp = interp_cubic(0.5f32, &yvals);
        assert_eq!(interp, 3.0f32);
    }

    /// Verify that interp_cubic_weights produces the same result as interp_cubic.
    #[test]
    fn cubic_weights_match_cubic() {
        let yvals = [1.3f64, -0.7f64, 2.1f64, 0.4f64];
        for x_int in 0..=10 {
            let x = x_int as f64 / 10.0;
            let direct = interp_cubic(x, &yvals);
            let w = interp_cubic_weights(x);
            let blended = w[0] * yvals[0] + w[1] * yvals[1] + w[2] * yvals[2] + w[3] * yvals[3];
            assert!((direct - blended).abs() < 1.0e-12, "mismatch at x={x}");
        }
    }

    /// Verify that interp_quad_weights produces the same result as interp_quad.
    #[test]
    fn quad_weights_match_quad() {
        let yvals = [1.3f64, -0.7f64, 2.1f64];
        for x_int in 0..=10 {
            let x = x_int as f64 / 10.0;
            let direct = interp_quad(x, &yvals);
            let w = interp_quad_weights(x);
            let blended = w[0] * yvals[0] + w[1] * yvals[1] + w[2] * yvals[2];
            assert!((direct - blended).abs() < 1.0e-12, "mismatch at x={x}");
        }
    }

    /// Verify that interp_lin_weights produces the same result as interp_lin.
    #[test]
    fn lin_weights_match_lin() {
        let yvals = [1.3f64, -0.7f64];
        for x_int in 0..=10 {
            let x = x_int as f64 / 10.0;
            let direct = interp_lin(x, &yvals);
            let w = interp_lin_weights(x);
            let blended = w[0] * yvals[0] + w[1] * yvals[1];
            assert!((direct - blended).abs() < 1.0e-12, "mismatch at x={x}");
        }
    }

    type MakeInterpolator<T> = fn(
        usize,
        usize,
        f32,
        crate::WindowFunction,
    ) -> crate::sinc_interpolator::AnyInterpolator<T>;

    /// Run 1 to 6 active channels through the interpolator from `make`, which takes the fused
    /// paths, the one-pass combined sinc and the whole-frame writes, and compare with the scalar
    /// interpolator run on one channel at a time, which takes the direct path.
    fn check_fused<T: crate::Sample + num_traits::ToPrimitive>(
        make: MakeInterpolator<T>,
        tol: f64,
    ) {
        use super::{InnerSinc, SincInterpolationType};
        use crate::asynchro::InnerResampler;
        use crate::sinc_interpolator::{AnyInterpolator, ScalarInterpolator};
        use crate::WindowFunction;
        use audioadapter::Adapter;
        use audioadapter_buffers::owned::InterleavedOwned;

        let (f_cutoff, os, window, nbr_frames) = (0.9, 64, WindowFunction::BlackmanHarris2, 256);
        let offset = 3;
        let masks: [&[bool]; 7] = [
            &[true],
            &[false, true, false],
            &[true, true],
            &[true, false, true],
            &[true, true, true],
            &[true, true, true, true],
            &[true; 6],
        ];
        let interps = [
            SincInterpolationType::Cubic,
            SincInterpolationType::Quadratic,
            SincInterpolationType::Linear,
            SincInterpolationType::Nearest,
        ];
        for sinc_len in [24usize, 256] {
            for interp in interps {
                for mask in masks {
                    let channels = mask.len();
                    let wave: Vec<Vec<T>> = (0..channels)
                        .map(|c| {
                            (0..4 * sinc_len + nbr_frames)
                                .map(|i| T::coerce((i as f64 * 0.07 + c as f64 * 0.5).sin()))
                                .collect()
                        })
                        .collect();
                    let run = |interpolator, mask: &[bool]| {
                        let mut inner = InnerSinc::new(interpolator, interp, channels);
                        let mut out =
                            InterleavedOwned::new(T::zero(), channels, offset + nbr_frames);
                        let start = inner.init_last_index();
                        let ratio = 44100.0 / 96000.0;
                        let end = inner.process(
                            start,
                            nbr_frames,
                            mask,
                            ratio,
                            0.0,
                            &wave,
                            2 * sinc_len,
                            &mut out,
                            offset,
                        );
                        (end, out)
                    };
                    let (end, fused) = run(make(sinc_len, os, f_cutoff, window), mask);
                    for ch in (0..channels).filter(|&c| mask[c]) {
                        let single: Vec<bool> = (0..channels).map(|c| c == ch).collect();
                        let scalar = ScalarInterpolator::<T>::new(sinc_len, os, f_cutoff, window);
                        let (ref_end, reference) = run(AnyInterpolator::Scalar(scalar), &single);
                        assert_eq!(end, ref_end);
                        for f in 0..offset + nbr_frames {
                            let a = fused.read_sample(ch, f).unwrap().to_f64().unwrap();
                            let r = reference.read_sample(ch, f).unwrap().to_f64().unwrap();
                            assert!(
                                (a - r).abs() < tol,
                                "len={sinc_len} {interp:?} mask={mask:?} ch={ch} f={f}: {a} vs {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn make_scalar<T: crate::Sample>(
        len: usize,
        os: usize,
        f_cutoff: f32,
        window: crate::WindowFunction,
    ) -> crate::sinc_interpolator::AnyInterpolator<T> {
        use crate::sinc_interpolator::{AnyInterpolator, ScalarInterpolator};
        AnyInterpolator::Scalar(ScalarInterpolator::new(len, os, f_cutoff, window))
    }

    #[cfg(target_arch = "aarch64")]
    fn make_neon<T: crate::Sample>(
        len: usize,
        os: usize,
        f_cutoff: f32,
        window: crate::WindowFunction,
    ) -> crate::sinc_interpolator::AnyInterpolator<T> {
        use crate::sinc_interpolator::sinc_interpolator_neon::NeonInterpolator;
        use crate::sinc_interpolator::AnyInterpolator;
        AnyInterpolator::Neon(NeonInterpolator::new(len, os, f_cutoff, window).unwrap())
    }

    #[cfg(target_arch = "x86_64")]
    fn make_avx<T: crate::Sample>(
        len: usize,
        os: usize,
        f_cutoff: f32,
        window: crate::WindowFunction,
    ) -> crate::sinc_interpolator::AnyInterpolator<T> {
        use crate::sinc_interpolator::sinc_interpolator_avx::AvxInterpolator;
        use crate::sinc_interpolator::AnyInterpolator;
        AnyInterpolator::Avx(AvxInterpolator::new(len, os, f_cutoff, window).unwrap())
    }

    #[cfg(target_arch = "x86_64")]
    fn make_sse<T: crate::Sample>(
        len: usize,
        os: usize,
        f_cutoff: f32,
        window: crate::WindowFunction,
    ) -> crate::sinc_interpolator::AnyInterpolator<T> {
        use crate::sinc_interpolator::sinc_interpolator_sse::SseInterpolator;
        use crate::sinc_interpolator::AnyInterpolator;
        AnyInterpolator::Sse(SseInterpolator::new(len, os, f_cutoff, window).unwrap())
    }

    #[test]
    fn fused_scalar() {
        check_fused::<f64>(make_scalar, 1.0e-12);
        check_fused::<f32>(make_scalar, 1.0e-5);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fused_neon() {
        check_fused::<f64>(make_neon, 1.0e-12);
        check_fused::<f32>(make_neon, 1.0e-5);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_avx() {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            check_fused::<f64>(make_avx, 1.0e-12);
            check_fused::<f32>(make_avx, 1.0e-5);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_sse() {
        check_fused::<f64>(make_sse, 1.0e-12);
        check_fused::<f32>(make_sse, 1.0e-5);
    }
}
