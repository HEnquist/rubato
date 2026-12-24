#![doc = include_str!("../README.md")]

#[cfg(feature = "log")]
extern crate log;

pub use audioadapter;
pub use audioadapter_buffers;

use audioadapter::{Adapter, AdapterMut};
use audioadapter_buffers::owned::InterleavedOwned;

// Logging wrapper macros to avoid cluttering the code with conditionals.
#[allow(unused)]
macro_rules! trace { ($($x:tt)*) => (
    #[cfg(feature = "log")] {
        log::trace!($($x)*)
    }
) }
#[allow(unused)]
macro_rules! debug { ($($x:tt)*) => (
    #[cfg(feature = "log")] {
        log::debug!($($x)*)
    }
) }
#[allow(unused)]
macro_rules! info { ($($x:tt)*) => (
    #[cfg(feature = "log")] {
        log::info!($($x)*)
    }
) }
#[allow(unused)]
macro_rules! warn { ($($x:tt)*) => (
    #[cfg(feature = "log")] {
        log::warn!($($x)*)
    }
) }
#[allow(unused)]
macro_rules! error { ($($x:tt)*) => (
    #[cfg(feature = "log")] {
        log::error!($($x)*)
    }
) }

mod asynchro;
mod asynchro_fast;
mod asynchro_sinc;
mod error;
pub mod interpolation;
mod sample;
mod sinc;
mod slip;
#[cfg(feature = "fft_resampler")]
mod synchro;
mod windows;

pub mod sinc_interpolator;

pub use crate::asynchro::{Async, FixedAsync};
pub use crate::asynchro_fast::PolynomialDegree;
pub use crate::asynchro_sinc::{SincInterpolationParameters, SincInterpolationType};
pub use crate::error::{
    CpuFeature, MissingCpuFeature, ResampleError, ResampleResult, ResamplerConstructionError,
};
pub use crate::sample::Sample;
pub use crate::slip::Slip;
#[cfg(feature = "fft_resampler")]
pub use crate::synchro::{Fft, FixedSync};
pub use crate::windows::{calculate_cutoff, WindowFunction};

/// A struct for providing optional parameters when calling
/// [process_into_buffer](Resampler::process_into_buffer).
///
/// All fields have sensible defaults: zero offsets, no partial length, and all channels active.
/// Pass `None` as the `indexing` argument to use these defaults without constructing the struct.
#[derive(Debug, Clone, Default)]
pub struct Indexing {
    /// Number of frames to skip at the beginning of the input buffer before reading.
    /// Use this to process a sub-region of a larger buffer without copying data.
    /// Defaults to `0` (read from the start of the buffer).
    pub input_offset: usize,

    /// Number of frames to skip at the beginning of the output buffer before writing.
    /// Use this to write results into a sub-region of a larger buffer.
    /// Defaults to `0` (write from the start of the buffer).
    pub output_offset: usize,

    /// Set to `Some(n)` when the input buffer contains fewer valid frames than
    /// [Resampler::input_frames_next] requires.
    /// The resampler will read the first `n` frames from the input buffer and
    /// treat the remaining frames as silence.
    /// This is useful for processing the very last (partial) chunk of a stream or audio clip.
    ///
    /// **Important:** even with `partial_len` set, the output buffer must still be large enough
    /// to hold at least [Resampler::output_frames_next] frames (plus `output_offset`),
    /// because the resampler always produces a full output chunk.
    ///
    /// Set to `Some(0)` to process a chunk of pure silence (e.g. to flush the resampler delay).
    ///
    /// Defaults to `None`, meaning the full [Resampler::input_frames_next] frames are read.
    pub partial_len: Option<usize>,

    /// Optional per-channel processing mask.
    /// When `Some(vec)`, each element corresponds to one channel:
    /// `true` means the channel is processed normally,
    /// `false` means the channel is skipped and its output is left unchanged.
    /// When `None`, all channels are processed.
    pub active_channels_mask: Option<Vec<bool>>,
}

impl Indexing {
    /// Create an [Indexing] with all fields at their defaults:
    /// zero offsets, no partial length, and all channels active.
    ///
    /// Chain the setters to configure only the fields you need:
    ///
    /// ```
    /// use rubato::Indexing;
    ///
    /// let indexing = Indexing::new()
    ///     .input_offset(128)
    ///     .partial_len(64);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of frames to skip at the start of the input buffer.
    #[must_use]
    pub fn input_offset(mut self, frames: usize) -> Self {
        self.input_offset = frames;
        self
    }

    /// Set the number of frames to skip at the start of the output buffer.
    #[must_use]
    pub fn output_offset(mut self, frames: usize) -> Self {
        self.output_offset = frames;
        self
    }

    /// Set the number of valid input frames available for a partial (final) chunk.
    #[must_use]
    pub fn partial_len(mut self, frames: usize) -> Self {
        self.partial_len = Some(frames);
        self
    }

    /// Set the per-channel processing mask.
    #[must_use]
    pub fn active_channels_mask(mut self, mask: Vec<bool>) -> Self {
        self.active_channels_mask = Some(mask);
        self
    }
}

pub(crate) fn get_offsets(indexing: &Option<&Indexing>) -> (usize, usize) {
    indexing
        .as_ref()
        .map(|idx| (idx.input_offset, idx.output_offset))
        .unwrap_or((0, 0))
}

pub(crate) fn get_partial_len(indexing: &Option<&Indexing>) -> Option<usize> {
    indexing.as_ref().and_then(|idx| idx.partial_len)
}

/// Helper to update the mask from an optional Indexing struct.
/// Returns [ResampleError::WrongNumberOfMaskChannels] if the provided mask has the wrong length.
pub(crate) fn update_mask(indexing: &Option<&Indexing>, mask: &mut [bool]) -> ResampleResult<()> {
    if let Some(idx) = indexing {
        if let Some(new_mask) = &idx.active_channels_mask {
            if new_mask.len() != mask.len() {
                return Err(ResampleError::WrongNumberOfMaskChannels {
                    expected: mask.len(),
                    actual: new_mask.len(),
                });
            }
            mask.copy_from_slice(new_mask);
            return Ok(());
        }
    }
    mask.iter_mut().for_each(|v| *v = true);
    Ok(())
}

/// A resampler that is used to resample a chunk of audio to a new sample rate.
/// For asynchronous resamplers, the rate can be adjusted as required.
pub trait Resampler<T>: Send
where
    T: Sample,
{
    /// This is a convenience wrapper for [process_into_buffer](Resampler::process_into_buffer)
    /// that allocates the output buffer with each call. For realtime applications, use
    /// [process_into_buffer](Resampler::process_into_buffer) with a pre-allocated buffer
    /// instead of this function.
    ///
    /// This resamples a single chunk of [input_frames_next](Resampler::input_frames_next)
    /// frames. To resample a whole clip that is already in memory, use
    /// [process_all](Resampler::process_all) instead. Do not size the resampler to the clip
    /// length and call this once: that wastes memory and leaves the resampler's startup delay
    /// as leading silence in the output.
    ///
    /// The output is returned as an [InterleavedOwned] struct that wraps a `Vec<T>`
    /// of interleaved samples.
    ///
    /// The optional `indexing` parameter has the same meaning as in
    /// [process_into_buffer](Resampler::process_into_buffer), with one exception: since the
    /// output buffer is allocated here, its `output_offset` field is ignored (the output always
    /// starts at frame zero). Use `input_offset` to start reading partway into a larger input
    /// buffer, `partial_len` to feed a final chunk that is shorter than
    /// [input_frames_next](Resampler::input_frames_next), and `active_channels_mask` to skip
    /// channels.
    fn process(
        &mut self,
        buffer_in: &dyn Adapter<T>,
        indexing: Option<&Indexing>,
    ) -> ResampleResult<InterleavedOwned<T>> {
        let frames = self.output_frames_next();
        let channels = self.nbr_channels();
        let mut buffer_out = InterleavedOwned::<T>::new(T::coerce_from(0.0), channels, frames);

        let indexing = Indexing {
            input_offset: get_offsets(&indexing).0,
            output_offset: 0,
            partial_len: get_partial_len(&indexing),
            active_channels_mask: indexing.and_then(|idx| idx.active_channels_mask.clone()),
        };
        self.process_into_buffer(buffer_in, &mut buffer_out, Some(&indexing))?;
        Ok(buffer_out)
    }

    /// Resample a buffer of audio to a pre-allocated output buffer.
    /// Use this in real-time applications where the unpredictable time required to allocate
    /// memory from the heap can cause glitches. If this is not a problem, you may use
    /// the [process](Resampler::process) method instead.
    ///
    /// The input and output buffers are buffers from the [audioadapter] crate.
    /// The input buffer must implement the [Adapter] trait,
    /// and the output the corresponding [AdapterMut] trait.
    /// This ensures that this method is able to both read and write
    /// audio data from and to buffers with different layout, as well as different sample formats.
    ///
    /// The `indexing` parameter is optional. When left out, the default values are used.
    ///  - `input_offset` and `output_offset`: these determine how many frames at the beginning
    ///    of the input and output buffers will be skipped before reading or writing starts.
    ///    See the `process_raw` example for how these may be used to process a longer sound clip.
    ///  - `partial_len`: If the input buffer has fewer frames than the required input length,
    ///    set `partial_len` to the available number.
    ///    The resampler will then insert silence in place of the missing frames.
    ///    This is useful for processing a longer buffer with repeated process calls,
    ///    where at the last iteration there may be fewer frames left than what the resampler needs.
    ///  - `active_channels_mask`: A vector of booleans determining what channels are to be processed.
    ///    Any channel marked as inactive by a false value will be skipped during processing
    ///    and the corresponding output will be left unchanged.
    ///    If `None` is given, all channels will be considered active.
    ///
    /// Before processing, the input and output buffer sizes are checked.
    /// If either has the wrong number of channels, or if the buffer can hold too few frames,
    /// a [ResampleError] is returned.
    /// Both input and output are allowed to be longer than required.
    /// Exactly [output_frames_next](Resampler::output_frames_next) frames are written,
    /// starting at `output_offset`.
    /// The output frames before and after those are left unchanged.
    /// The output buffer must hold at least `output_offset` plus
    /// [output_frames_next](Resampler::output_frames_next) frames.
    /// To allocate a buffer once that is large enough for every call,
    /// use [output_frames_max](Resampler::output_frames_max).
    /// The number of input frames consumed and the number of output frames written
    /// per channel is returned in a tuple, `(input_frames, output_frames)`.
    fn process_into_buffer(
        &mut self,
        buffer_in: &dyn Adapter<T>,
        buffer_out: &mut dyn AdapterMut<T>,
        indexing: Option<&Indexing>,
    ) -> ResampleResult<(usize, usize)>;

    /// Convenience method for processing audio clips of arbitrary length
    /// from and to buffers in memory.
    /// This method repeatedly calls [process_into_buffer](Resampler::process_into_buffer)
    /// until all frames of the input buffer have been processed.
    /// The processed frames are written to the output buffer,
    /// with the initial silence (caused by the resampler delay) trimmed off.
    ///
    /// Use [process_all_needed_output_len](Resampler::process_all_needed_output_len)
    /// to get the minimal length of the output buffer required
    /// to resample a clip of a given length.
    ///
    /// The `active_channels_mask` parameter has the same meaning as in
    /// [process_into_buffer](Resampler::process_into_buffer).
    ///
    /// Returns the lengths of the original input and the resampled output.
    ///
    /// # Example
    ///
    /// Resample one second of 44.1 kHz audio to 48 kHz, into a buffer allocated
    /// up front. This is the variant to use when allocating during processing is
    /// not acceptable, such as in a realtime thread. See
    /// [process_all](Resampler::process_all) for the allocating counterpart.
    ///
    /// ```
    /// # #[cfg(not(feature = "fft_resampler"))]
    /// # fn main() {}
    /// # #[cfg(feature = "fft_resampler")]
    /// # fn main() {
    /// use audioadapter_buffers::owned::InterleavedOwned;
    /// use rubato::{Fft, FixedSync, Resampler};
    ///
    /// let channels = 2;
    /// let input_len = 44100;
    /// let input = InterleavedOwned::<f64>::new(0.0, channels, input_len);
    ///
    /// let mut resampler =
    ///     Fft::<f64>::new(44100, 48000, 1024, channels, FixedSync::Both).unwrap();
    ///
    /// // Allocate an output buffer that is guaranteed to be big enough.
    /// let needed_len = resampler.process_all_needed_output_len(input_len);
    /// let mut output = InterleavedOwned::<f64>::new(0.0, channels, needed_len);
    ///
    /// let (consumed, produced) = resampler
    ///     .process_all_into_buffer(&input, &mut output, input_len, None)
    ///     .unwrap();
    ///
    /// // The resampled audio is the first `produced` frames of the buffer.
    /// // The rest is padding, since the buffer is sized for the worst case.
    /// assert_eq!(consumed, input_len);
    /// assert!(produced >= 48000);
    /// assert!(produced <= needed_len);
    /// # }
    /// ```
    fn process_all_into_buffer(
        &mut self,
        buffer_in: &dyn Adapter<T>,
        buffer_out: &mut dyn AdapterMut<T>,
        input_len: usize,
        active_channels_mask: Option<&[bool]>,
    ) -> ResampleResult<(usize, usize)> {
        let expected_output_len = (self.resample_ratio() * input_len as f64).ceil() as usize;

        let mut indexing = Indexing {
            input_offset: 0,
            output_offset: 0,
            active_channels_mask: active_channels_mask.map(|m| m.to_vec()),
            partial_len: None,
        };

        let mut frames_left = input_len;
        let mut output_len = 0;
        let mut frames_to_trim = self.output_delay();
        debug!(
            "resamping {} input frames to {} output frames, delay to trim off {} frames",
            input_len, expected_output_len, frames_to_trim
        );

        while frames_left > self.input_frames_next() {
            debug!("process, {} input frames left", frames_left);
            let (nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            frames_left -= nbr_in;
            output_len += nbr_out;
            indexing.input_offset += nbr_in;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        if frames_left > 0 {
            debug!("process the last partial chunk, len {}", frames_left);
            indexing.partial_len = Some(frames_left);
            let (_nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            output_len += nbr_out;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        indexing.partial_len = Some(0);
        // Any frames still to trim are on top of the output that was asked for, so keep pumping
        // until there are enough frames left once the delay has been dropped. A clip shorter
        // than one chunk never enters the loop above, so this is where its delay gets trimmed.
        while output_len < expected_output_len + frames_to_trim {
            debug!(
                "output is still too short, {} < {} + {}, pump zeros..",
                output_len, expected_output_len, frames_to_trim
            );
            let (_nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            output_len += nbr_out;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        Ok((input_len, expected_output_len))
    }

    /// Resample a whole audio clip in a single call, returning the result in a freshly
    /// allocated buffer.
    ///
    /// This is the allocating counterpart to
    /// [process_all_into_buffer](Resampler::process_all_into_buffer), and the right method
    /// for resampling a complete clip that is already in memory. It repeatedly calls
    /// [process_into_buffer](Resampler::process_into_buffer) under the hood, trims the
    /// resampler's startup delay, and returns an [InterleavedOwned] holding exactly the
    /// resampled frames (no leading silence and no trailing padding).
    ///
    /// Prefer this over a single [process](Resampler::process) call: `process` resamples one
    /// fixed-size chunk, so using it for a whole clip means oversizing the resampler to the
    /// clip length and leaves the startup delay untrimmed.
    ///
    /// For realtime use, where allocating on each call can cause glitches, use
    /// [process_all_into_buffer](Resampler::process_all_into_buffer) with a pre-allocated
    /// buffer instead.
    ///
    /// The resampler is [reset](Resampler::reset) first, so the clip is always resampled from
    /// a clean state regardless of any previous use.
    ///
    /// `input_len` is the length of the clip in frames. The `active_channels_mask` parameter
    /// has the same meaning as in [process_into_buffer](Resampler::process_into_buffer).
    fn process_all(
        &mut self,
        buffer_in: &dyn Adapter<T>,
        input_len: usize,
        active_channels_mask: Option<&[bool]>,
    ) -> ResampleResult<InterleavedOwned<T>> {
        self.reset();
        let channels = self.nbr_channels();
        let needed_len = self.process_all_needed_output_len(input_len);
        let mut buffer_out = InterleavedOwned::<T>::new(T::coerce_from(0.0), channels, needed_len);
        let (_input_len, output_len) = self.process_all_into_buffer(
            buffer_in,
            &mut buffer_out,
            input_len,
            active_channels_mask,
        )?;

        // The valid output is the first `output_len` frames; the rest is padding. Trim it off.
        // The buffer is interleaved, so `output_len` frames are the first `output_len * channels`
        // samples.
        let mut data = buffer_out.take_data();
        data.truncate(output_len * channels);
        Ok(InterleavedOwned::new_from(data, channels, output_len)
            .expect("trimmed length is consistent with the channel count"))
    }

    /// Calculate the minimal length of the output buffer
    /// needed to process a clip of length `input_len` using the
    /// [process_all_into_buffer](Resampler::process_all_into_buffer) method.
    ///
    /// Includes additional space needed by the resampler implementation. For
    /// the length of resampled output, see the return value of
    /// [process_all_into_buffer](Resampler::process_all_into_buffer).
    fn process_all_needed_output_len(&mut self, input_len: usize) -> usize {
        let delay_frames = self.output_delay();
        let output_frames_max = self.output_frames_max();
        let expected_output_len = (self.resample_ratio() * input_len as f64).ceil() as usize;
        delay_frames + output_frames_max + expected_output_len
    }

    /// Get the maximum possible number of input frames per channel the resampler could require.
    fn input_frames_max(&self) -> usize;

    /// Get the number of frames per channel needed for the next call to
    /// [process_into_buffer](Resampler::process_into_buffer) or [process](Resampler::process).
    fn input_frames_next(&self) -> usize;

    /// Get the number of channels this Resampler is configured for.
    fn nbr_channels(&self) -> usize;

    /// Get the maximum possible number of output frames per channel.
    fn output_frames_max(&self) -> usize;

    /// Get the number of frames per channel that will be output from the next call to
    /// [process_into_buffer](Resampler::process_into_buffer) or [process](Resampler::process).
    fn output_frames_next(&self) -> usize;

    /// Get the delay for the resampler, reported as a number of output frames.
    /// This gives how many frames any event in the input is delayed before it appears in the output.
    fn output_delay(&self) -> usize;

    /// Get the current resample ratio, defined as output sample rate divided by input sample rate.
    fn resample_ratio(&self) -> f64;

    /// Reset the resampler state and clear all internal buffers.
    fn reset(&mut self);

    /// If this resampler can change its resample ratio, borrow it as an [Adjustable],
    /// otherwise return `None`.
    ///
    /// Asynchronous resamplers return `Some`, synchronous resamplers return `None`. This lets
    /// you recover the adjust-ratio capability from a `&mut dyn Resampler` without knowing the
    /// concrete type:
    ///
    /// ```ignore
    /// if let Some(adjustable) = resampler.as_adjustable() {
    ///     adjustable.set_resample_ratio(new_ratio, true)?;
    /// }
    /// ```
    ///
    /// Any implementor of [Adjustable] must return `Some(self)` here, otherwise the capability
    /// is invisible through a trait object. This method is intentionally required rather than
    /// defaulted so that implementing [Adjustable] and advertising it cannot drift apart.
    fn as_adjustable(&mut self) -> Option<&mut dyn Adjustable<T>>;

    /// Returns `true` if this resampler is [Adjustable], meaning that
    /// [as_adjustable](Resampler::as_adjustable) returns `Some`.
    ///
    /// Unlike [as_adjustable](Resampler::as_adjustable) this takes a shared reference, so the
    /// capability can be queried through a `&dyn Resampler`. Implementors of [Adjustable] must
    /// override this to return `true`.
    fn is_adjustable(&self) -> bool {
        false
    }

    /// If this resampler can change its chunk size, borrow it as a [Resizable], otherwise
    /// return `None`.
    ///
    /// Any implementor of [Resizable] must return `Some(self)` here, otherwise the capability
    /// is invisible through a trait object. This method is intentionally required rather than
    /// defaulted so that implementing [Resizable] and advertising it cannot drift apart.
    fn as_resizable(&mut self) -> Option<&mut dyn Resizable<T>>;

    /// Returns `true` if this resampler is [Resizable], meaning that
    /// [as_resizable](Resampler::as_resizable) returns `Some`.
    ///
    /// Unlike [as_resizable](Resampler::as_resizable) this takes a shared reference, so the
    /// capability can be queried through a `&dyn Resampler`. Implementors of [Resizable] must
    /// override this to return `true`.
    fn is_resizable(&self) -> bool {
        false
    }
}

/// A [Resampler] whose resample ratio can be changed after construction.
///
/// Implemented by the asynchronous resamplers. From a `&mut dyn Resampler` it can be recovered
/// with [Resampler::as_adjustable].
///
/// The ratio is typically driven by a feedback loop that measures a buffer fill and nudges it to
/// track a small clock difference. [Slip] carries a complete worked example of such a loop; the
/// same pattern applies to any `Adjustable` resampler, including [Async].
pub trait Adjustable<T>: Resampler<T>
where
    T: Sample,
{
    /// Update the resample ratio.
    ///
    /// The ratio must be within `original / maximum` to `original * maximum`, where the original
    /// and maximum are the resampling ratios that were provided to the constructor. Trying to set
    /// the ratio outside these bounds will return [ResampleError::RatioOutOfBounds].
    ///
    /// If the argument `ramp` is set to true, the ratio will be ramped from the old to the new value
    /// during processing of the next chunk. This allows smooth transitions from one ratio to another.
    /// If `ramp` is false, the new ratio will be applied from the start of the next chunk.
    fn set_resample_ratio(&mut self, new_ratio: f64, ramp: bool) -> ResampleResult<()>;

    /// Update the resample ratio as a factor relative to the original one.
    ///
    /// The relative ratio must be within `1 / maximum` to `maximum`, where `maximum` is the maximum
    /// resampling ratio that was provided to the constructor. Trying to set the ratio outside these
    /// bounds will return [ResampleError::RatioOutOfBounds].
    ///
    /// Ratios above 1.0 slow down the output and lower the pitch, while ratios
    /// below 1.0 speed up the output and raise the pitch.
    fn set_resample_ratio_relative(&mut self, rel_ratio: f64, ramp: bool) -> ResampleResult<()>;
}

/// A [Resampler] whose chunk size can be changed after construction.
///
/// From a `&mut dyn Resampler` it can be recovered with [Resampler::as_resizable].
pub trait Resizable<T>: Resampler<T>
where
    T: Sample,
{
    /// Change the chunk size for the resampler.
    /// The value must be equal to or smaller than the chunk size value
    /// that the resampler was created with.
    /// [ResampleError::InvalidChunkSize] is returned if the value is zero or too large.
    ///
    /// The meaning of chunk size depends on the resampler,
    /// it refers to the input size for resamplers with fixed input size,
    /// and output size for resamplers with fixed output size.
    fn set_chunk_size(&mut self, chunksize: usize) -> ResampleResult<()>;
}

/// Drop the resampler startup delay from the front of the output buffer, by moving every frame
/// produced so far down to the start of the buffer.
///
/// Does nothing once the delay has been trimmed, or while no more frames than the delay have
/// been produced. `output_len` and `indexing.output_offset` are updated to match the move, and
/// `frames_to_trim` is set to zero once the trim has happened.
fn trim_startup_delay<T>(
    buffer_out: &mut dyn AdapterMut<T>,
    indexing: &mut Indexing,
    output_len: &mut usize,
    frames_to_trim: &mut usize,
) where
    T: Sample,
{
    if *frames_to_trim == 0 || *output_len <= *frames_to_trim {
        return;
    }
    debug!(
        "output, {} is longer than delay to trim, {}, trimming..",
        output_len, frames_to_trim
    );
    // move useful output data to start of output buffer
    buffer_out.copy_frames_within(*frames_to_trim, 0, *output_len - *frames_to_trim);
    // update counters
    *output_len -= *frames_to_trim;
    indexing.output_offset -= *frames_to_trim;
    *frames_to_trim = 0;
}

pub(crate) fn validate_buffers<T>(
    wave_in: &dyn Adapter<T>,
    wave_out: &dyn AdapterMut<T>,
    channels: usize,
    min_input_len: usize,
    min_output_len: usize,
) -> ResampleResult<()> {
    if wave_in.channels() != channels {
        return Err(ResampleError::WrongNumberOfInputChannels {
            expected: channels,
            actual: wave_in.channels(),
        });
    }
    if wave_in.frames() < min_input_len {
        return Err(ResampleError::InsufficientInputBufferSize {
            expected: min_input_len,
            actual: wave_in.frames(),
        });
    }
    if wave_out.channels() != channels {
        return Err(ResampleError::WrongNumberOfOutputChannels {
            expected: channels,
            actual: wave_out.channels(),
        });
    }
    if wave_out.frames() < min_output_len {
        return Err(ResampleError::InsufficientOutputBufferSize {
            expected: min_output_len,
            actual: wave_out.frames(),
        });
    }
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use crate::{Adjustable, Resampler};
    use crate::{
        Async, FixedAsync, Indexing, PolynomialDegree, ResampleError, SincInterpolationParameters,
        SincInterpolationType, Slip, WindowFunction,
    };
    #[cfg(feature = "fft_resampler")]
    use crate::{Fft, FixedSync};
    use audioadapter::Adapter;
    use audioadapter_buffers::direct::SequentialSliceOfVecs;
    use audioadapter_buffers::owned::InterleavedOwned;

    fn test_sinc_resampler() -> Async<f64> {
        Async::<f64>::new_sinc(
            88200.0 / 44100.0,
            1.1,
            &SincInterpolationParameters {
                sinc_len: 64,
                f_cutoff: Some(0.95),
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 16,
                window: WindowFunction::BlackmanHarris2,
            },
            1024,
            2,
            FixedAsync::Input,
        )
        .unwrap()
    }

    #[test_log::test]
    fn process_single_chunk() {
        let mut resampler = test_sinc_resampler();
        let in_len = resampler.input_frames_next();
        let samples: Vec<f64> = (0..in_len).map(|v| v as f64 / 10.0).collect();
        let input_data = vec![samples; 2];
        let input = SequentialSliceOfVecs::new(&input_data, 2, in_len).unwrap();

        // A full chunk with no indexing returns output_frames_next frames.
        let expected = resampler.output_frames_next();
        let out = resampler.process(&input, None).unwrap();
        assert_eq!(out.channels(), 2);
        assert_eq!(out.frames(), expected);

        // A final partial chunk fed via Indexing.partial_len still returns a full output chunk
        // (process does not trim); the missing input frames are treated as silence.
        let expected = resampler.output_frames_next();
        let out = resampler
            .process(&input, Some(&Indexing::new().partial_len(in_len / 2)))
            .unwrap();
        assert_eq!(out.frames(), expected);
    }

    #[test_log::test]
    fn wrong_length_mask_returns_error() {
        // A mask with the wrong number of channels must return an error, not panic.
        let mut resampler = test_sinc_resampler();
        let in_len = resampler.input_frames_next();
        let input_data = vec![vec![0.0f64; in_len]; 2];
        let input = SequentialSliceOfVecs::new(&input_data, 2, in_len).unwrap();

        let indexing = Indexing::new().active_channels_mask(vec![true, true, true]);
        let result = resampler.process(&input, Some(&indexing));
        assert!(matches!(
            result,
            Err(ResampleError::WrongNumberOfMaskChannels {
                expected: 2,
                actual: 3
            })
        ));
    }

    #[test_log::test]
    fn process_all() {
        let mut resampler = Async::<f64>::new_sinc(
            88200.0 / 44100.0,
            1.1,
            &SincInterpolationParameters {
                sinc_len: 64,
                f_cutoff: Some(0.95),
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 16,
                window: WindowFunction::BlackmanHarris2,
            },
            1024,
            2,
            FixedAsync::Input,
        )
        .unwrap();
        let input_len = 12345;
        let samples: Vec<f64> = (0..input_len).map(|v| v as f64 / 10.0).collect();
        let input_data = vec![samples; 2];
        // add a ramp to the input
        let input = SequentialSliceOfVecs::new(&input_data, 2, input_len).unwrap();
        let output_len = resampler.process_all_needed_output_len(input_len);
        let mut output_data = vec![vec![0.0f64; output_len]; 2];
        let mut output = SequentialSliceOfVecs::new_mut(&mut output_data, 2, output_len).unwrap();
        let (nbr_in, nbr_out) = resampler
            .process_all_into_buffer(&input, &mut output, input_len, None)
            .unwrap();
        assert_eq!(nbr_in, input_len);
        // This is a simple ratio, output should be twice as long as input
        assert_eq!(2 * nbr_in, nbr_out);

        // check that the output follows the input ramp, within suitable margins
        let increment = 0.1 / resampler.resample_ratio();
        let delay = resampler.output_delay();
        let margin = (delay as f64 * resampler.resample_ratio()) as usize;
        let mut expected = margin as f64 * increment;
        for frame in margin..(nbr_out - margin) {
            for chan in 0..2 {
                let val = output.read_sample(chan, frame).unwrap();
                assert!(
                    val - expected < 100.0 * increment,
                    "frame: {}, value: {}, expected: {}",
                    frame,
                    val,
                    expected
                );
                assert!(
                    expected - val < 100.0 * increment,
                    "frame: {}, value: {}, expected: {}",
                    frame,
                    val,
                    expected
                );
            }
            expected += increment;
        }
    }

    #[test_log::test]
    fn process_all_allocating() {
        let mut resampler = Async::<f64>::new_sinc(
            88200.0 / 44100.0,
            1.1,
            &SincInterpolationParameters {
                sinc_len: 64,
                f_cutoff: Some(0.95),
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 16,
                window: WindowFunction::BlackmanHarris2,
            },
            1024,
            2,
            FixedAsync::Input,
        )
        .unwrap();
        let input_len = 12345;
        let samples: Vec<f64> = (0..input_len).map(|v| v as f64 / 10.0).collect();
        let input_data = vec![samples; 2];
        let input = SequentialSliceOfVecs::new(&input_data, 2, input_len).unwrap();

        let output = resampler.process_all(&input, input_len, None).unwrap();
        // 2x upsampling, and the result must be trimmed to exactly the resampled length
        // (not the oversized internal buffer).
        let expected_len = 2 * input_len;
        assert_eq!(output.channels(), 2);
        assert_eq!(output.frames(), expected_len);

        // The delay is trimmed, so output frame f follows input position f / ratio.
        let increment = 0.1 / resampler.resample_ratio();
        let margin = (resampler.output_delay() as f64 * resampler.resample_ratio()) as usize;
        for frame in margin..(expected_len - margin) {
            let expected = frame as f64 * increment;
            for chan in 0..2 {
                let val = output.read_sample(chan, frame).unwrap();
                assert!(
                    (val - expected).abs() < 100.0 * increment,
                    "frame: {}, value: {}, expected: {}",
                    frame,
                    val,
                    expected
                );
            }
        }

        // A second call must reset internally and produce an identical result.
        let output2 = resampler.process_all(&input, input_len, None).unwrap();
        assert_eq!(output2.frames(), expected_len);
        for frame in 0..expected_len {
            for chan in 0..2 {
                assert_eq!(
                    output.read_sample(chan, frame),
                    output2.read_sample(chan, frame)
                );
            }
        }
    }

    // The startup delay is trimmed by moving the already produced frames to the start of the
    // output buffer. Moving too few frames leaves stale data behind, which shows up as a
    // corrupted first block of the result. See issue #142.
    #[cfg(feature = "fft_resampler")]
    #[test_log::test]
    fn process_all_trims_without_leaving_stale_frames() {
        let (fs_in, fs_out, freq) = (8000, 16000, 440.0);
        let input_len = fs_in;
        let samples: Vec<f64> = (0..input_len)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / fs_in as f64).sin())
            .collect();
        let input_data = vec![samples; 2];
        let input = SequentialSliceOfVecs::new(&input_data, 2, input_len).unwrap();

        let mut resampler = Fft::<f64>::new(fs_in, fs_out, 1024, 2, FixedSync::Input).unwrap();
        let delay = resampler.output_delay();
        let output = resampler.process_all(&input, input_len, None).unwrap();
        assert_eq!(output.frames(), 2 * input_len);

        // The whole output must follow the resampled sine, not just the part after the first
        // chunk. Skip the first `delay` frames, where the abrupt start of the sine gives a
        // genuine edge effect, and the tail, which is padded.
        for frame in delay..(output.frames() - 512) {
            let expected = (2.0 * std::f64::consts::PI * freq * frame as f64 / fs_out as f64).sin();
            for chan in 0..2 {
                let val = output.read_sample(chan, frame).unwrap();
                assert!(
                    (val - expected).abs() < 1e-6,
                    "frame: {}, channel: {}, value: {}, expected: {}",
                    frame,
                    chan,
                    val,
                    expected
                );
            }
        }
    }

    // A clip shorter than one chunk never enters the main processing loop, which is where the
    // startup delay used to be trimmed, so its result kept the leading silence. See issue #142.
    #[cfg(feature = "fft_resampler")]
    #[test_log::test]
    fn process_all_trims_delay_for_short_clip() {
        let (fs_in, fs_out, freq) = (8000, 16000, 440.0);
        let input_len = 300;
        let samples: Vec<f64> = (0..input_len)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / fs_in as f64).sin())
            .collect();
        let input_data = vec![samples; 2];
        let input = SequentialSliceOfVecs::new(&input_data, 2, input_len).unwrap();

        let mut resampler = Fft::<f64>::new(fs_in, fs_out, 1024, 2, FixedSync::Input).unwrap();
        assert!(input_len < resampler.input_frames_next());
        let output = resampler.process_all(&input, input_len, None).unwrap();
        assert_eq!(output.frames(), 2 * input_len);

        // The clip is short, so the abrupt start and end make up a noticeable part of it. Skip
        // 64 frames at each end, where that edge effect lives; over the rest the error is a few
        // times 1e-4. Untrimmed, the first 256 frames are the delay silence instead of the start
        // of the sine, which is off by around 1.0, so the tolerance is loose on purpose.
        for frame in 64..(output.frames() - 64) {
            let expected = (2.0 * std::f64::consts::PI * freq * frame as f64 / fs_out as f64).sin();
            for chan in 0..2 {
                let val = output.read_sample(chan, frame).unwrap();
                assert!(
                    (val - expected).abs() < 1e-2,
                    "frame: {}, channel: {}, value: {}, expected: {}",
                    frame,
                    chan,
                    val,
                    expected
                );
            }
        }
    }

    // The needed input size can grow while the clip is processed, so the check for if there is
    // enough input left for a full chunk must use the current value.
    #[test_log::test]
    fn process_all_with_growing_input_size() {
        for input_len in (1000..5000).step_by(100) {
            let mut resampler = Async::<f64>::new_poly(
                1.0,
                2.0,
                PolynomialDegree::Cubic,
                1024,
                1,
                FixedAsync::Output,
            )
            .unwrap();
            // The first chunk ramps to the lower ratio, the ones after it need more input.
            resampler.set_resample_ratio(0.5, true).unwrap();
            let input_data = vec![vec![0.0f64; input_len]];
            let input = SequentialSliceOfVecs::new(&input_data, 1, input_len).unwrap();
            let output_len = resampler.process_all_needed_output_len(input_len);
            let mut output = InterleavedOwned::<f64>::new(0.0, 1, output_len);
            resampler
                .process_all_into_buffer(&input, &mut output, input_len, None)
                .unwrap();
        }
    }

    // A long sinc filter on a tiny clip puts the delay beyond the end of the whole output, so
    // the resampler has to be pumped past the requested length before the delay can be trimmed.
    #[test_log::test]
    fn process_all_trims_delay_longer_than_the_clip() {
        let mut resampler = Async::<f64>::new_sinc(
            1.0,
            1.1,
            &SincInterpolationParameters {
                sinc_len: 256,
                f_cutoff: Some(0.95),
                interpolation: SincInterpolationType::Cubic,
                oversampling_factor: 16,
                window: WindowFunction::BlackmanHarris2,
            },
            64,
            1,
            FixedAsync::Input,
        )
        .unwrap();
        let input_len = 10;
        assert!(resampler.output_delay() > input_len);

        let input_data = vec![vec![1.0f64; input_len]];
        let input = SequentialSliceOfVecs::new(&input_data, 1, input_len).unwrap();
        let output = resampler.process_all(&input, input_len, None).unwrap();
        assert_eq!(output.frames(), input_len);

        // Ratio 1.0 on a constant signal, so every frame except the last, which sits on the
        // trailing edge, must come back close to the input value. Untrimmed they are all zero.
        for frame in 0..(input_len - 1) {
            let val = output.read_sample(0, frame).unwrap();
            assert!((val - 1.0).abs() < 0.1, "frame: {}, value: {}", frame, val);
        }
    }

    #[test_log::test]
    fn capability_queries() {
        // Async resamplers are adjustable and resizable.
        let mut resampler = test_sinc_resampler();
        assert!(resampler.is_adjustable());
        assert!(resampler.is_resizable());
        resampler
            .as_adjustable()
            .expect("Async should be adjustable")
            .set_resample_ratio_relative(1.05, false)
            .unwrap();
        assert!(resampler.as_resizable().is_some());

        // The capability is reachable through a trait object too, including through a shared
        // reference via the `is_*` probes.
        let mut boxed: Box<dyn Resampler<f64>> = Box::new(test_sinc_resampler());
        let shared: &dyn Resampler<f64> = boxed.as_ref();
        assert!(shared.is_adjustable());
        assert!(shared.is_resizable());
        assert!(boxed.as_adjustable().is_some());
        assert!(boxed.as_resizable().is_some());

        // Slip resamplers are adjustable and resizable, like the async resamplers.
        let mut slip = Slip::<f64>::new(1024, 2, FixedAsync::Output).unwrap();
        assert!(slip.is_adjustable());
        assert!(slip.is_resizable());
        assert!(slip.as_adjustable().is_some());
        assert!(slip.as_resizable().is_some());

        // Synchronous Fft resamplers are neither.
        #[cfg(feature = "fft_resampler")]
        {
            let mut fft = Fft::<f64>::new(44100, 48000, 1024, 2, FixedSync::Both).unwrap();
            assert!(!fft.is_adjustable());
            assert!(!fft.is_resizable());
            assert!(fft.as_adjustable().is_none());
            assert!(fft.as_resizable().is_none());
        }
    }

    // This tests that a Resampler can be boxed.
    #[test_log::test]
    fn boxed_resampler() {
        let mut boxed: Box<dyn Resampler<f64>> = Box::new(
            Async::<f64>::new_sinc(
                88200.0 / 44100.0,
                1.1,
                &SincInterpolationParameters {
                    sinc_len: 64,
                    f_cutoff: Some(0.95),
                    interpolation: SincInterpolationType::Cubic,
                    oversampling_factor: 16,
                    window: WindowFunction::BlackmanHarris2,
                },
                1024,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        );
        let max_frames_out = boxed.output_frames_max();
        let nbr_frames_in_next = boxed.input_frames_next();
        let waves = vec![vec![0.0f64; nbr_frames_in_next]; 2];
        let mut waves_out = vec![vec![0.0f64; max_frames_out]; 2];
        let input = SequentialSliceOfVecs::new(&waves, 2, nbr_frames_in_next).unwrap();
        let mut output = SequentialSliceOfVecs::new_mut(&mut waves_out, 2, max_frames_out).unwrap();
        process_with_boxed(&mut boxed, &input, &mut output);
    }

    fn process_with_boxed<'a>(
        resampler: &mut Box<dyn Resampler<f64>>,
        input: &SequentialSliceOfVecs<&'a [Vec<f64>]>,
        output: &mut SequentialSliceOfVecs<&'a mut [Vec<f64>]>,
    ) {
        resampler.process_into_buffer(input, output, None).unwrap();
    }

    fn impl_send<T: Send>() {
        fn is_send<T: Send>() {}
        is_send::<Async<T>>();
        is_send::<Slip<T>>();
        #[cfg(feature = "fft_resampler")]
        {
            is_send::<Fft<T>>();
        }
    }

    // This tests that all resamplers are Send.
    #[test]
    fn test_impl_send() {
        impl_send::<f32>();
        impl_send::<f64>();
    }

    pub fn expected_output_value(idx: usize, delay: usize, ratio: f64) -> f64 {
        if idx <= delay {
            return 0.0;
        }
        (idx - delay) as f64 * 0.1 / ratio
    }

    #[macro_export]
    macro_rules! check_output {
        ($resampler:ident, $fty:ty) => {
            let mut ramp_value: $fty = 0.0;
            let max_input_len = $resampler.input_frames_max();
            let max_output_len = $resampler.output_frames_max();
            let ratio = $resampler.resample_ratio() as $fty;
            let delay = $resampler.output_delay();
            let mut output_index = 0;

            let out_incr = 0.1 / ratio;

            let nbr_iterations =
                100000 / ($resampler.output_frames_next() + $resampler.input_frames_next());
            for _n in 0..nbr_iterations {
                let expected_frames_in = $resampler.input_frames_next();
                let expected_frames_out = $resampler.output_frames_next();
                // Check that lengths are within the reported max values
                assert!(expected_frames_in <= max_input_len);
                assert!(expected_frames_out <= max_output_len);
                let mut input_data = vec![vec![0.0 as $fty; expected_frames_in]; 2];
                for m in 0..expected_frames_in {
                    for ch in 0..2 {
                        input_data[ch][m] = ramp_value;
                    }
                    ramp_value += 0.1;
                }
                let input = SequentialSliceOfVecs::new(&input_data, 2, expected_frames_in).unwrap();
                let mut output_data = vec![vec![0.0 as $fty; expected_frames_out]; 2];
                let mut output =
                    SequentialSliceOfVecs::new_mut(&mut output_data, 2, expected_frames_out)
                        .unwrap();

                trace!("resample...");
                let (input_frames, output_frames) = $resampler
                    .process_into_buffer(&input, &mut output, None)
                    .unwrap();
                trace!("assert lengths");
                assert_eq!(input_frames, expected_frames_in);
                assert_eq!(output_frames, expected_frames_out);
                trace!("check output");
                for idx in 0..output_frames {
                    let expected = expected_output_value(output_index + idx, delay, ratio) as $fty;
                    for ch in 0..2 {
                        let value = output_data[ch][idx];
                        let margin = 3.0 * out_incr;
                        assert!(
                            value > expected - margin,
                            "Value at frame {} is too small, {} < {} - {}",
                            output_index + idx,
                            value,
                            expected,
                            margin
                        );
                        assert!(
                            value < expected + margin,
                            "Value at frame {} is too large, {} > {} + {}",
                            output_index + idx,
                            value,
                            expected,
                            margin
                        );
                    }
                }
                output_index += output_frames;
            }
            assert!(output_index > 1000, "Too few frames checked!");
        };
    }

    #[macro_export]
    macro_rules! check_ratio {
        ($resampler:ident, $repetitions:expr, $margin:expr, $fty:ty) => {
            let ratio = $resampler.resample_ratio();
            let max_input_len = $resampler.input_frames_max();
            let max_output_len = $resampler.output_frames_max();
            let waves_in = vec![vec![0.0 as $fty; max_input_len]; 2];
            let input = SequentialSliceOfVecs::new(&waves_in, 2, max_input_len).unwrap();
            let mut waves_out = vec![vec![0.0 as $fty; max_output_len]; 2];
            let mut output =
                SequentialSliceOfVecs::new_mut(&mut waves_out, 2, max_output_len).unwrap();
            let mut total_in = 0;
            let mut total_out = 0;
            for _ in 0..$repetitions {
                let out = $resampler
                    .process_into_buffer(&input, &mut output, None)
                    .unwrap();
                total_in += out.0;
                total_out += out.1
            }
            let measured_ratio = total_out as f64 / total_in as f64;
            assert!(
                measured_ratio / ratio > (1.0 - $margin),
                "Measured ratio is too small, measured / expected = {}",
                measured_ratio / ratio
            );
            assert!(
                measured_ratio / ratio < (1.0 + $margin),
                "Measured ratio is too large, measured / expected = {}",
                measured_ratio / ratio
            );
        };
    }

    #[macro_export]
    macro_rules! assert_fi_len {
        ($resampler:ident, $chunksize:expr) => {
            let nbr_frames_in_next = $resampler.input_frames_next();
            let nbr_frames_in_max = $resampler.input_frames_max();
            assert_eq!(
                nbr_frames_in_next, $chunksize,
                "expected {} for next input samples, got {}",
                $chunksize, nbr_frames_in_next
            );
            assert_eq!(
                nbr_frames_in_next, $chunksize,
                "expected {} for max input samples, got {}",
                $chunksize, nbr_frames_in_max
            );
        };
    }

    #[macro_export]
    macro_rules! assert_fo_len {
        ($resampler:ident, $chunksize:expr) => {
            let nbr_frames_out_next = $resampler.output_frames_next();
            let nbr_frames_out_max = $resampler.output_frames_max();
            assert_eq!(
                nbr_frames_out_next, $chunksize,
                "expected {} for next output samples, got {}",
                $chunksize, nbr_frames_out_next
            );
            assert_eq!(
                nbr_frames_out_next, $chunksize,
                "expected {} for max output samples, got {}",
                $chunksize, nbr_frames_out_max
            );
        };
    }

    #[macro_export]
    macro_rules! assert_fb_len {
        ($resampler:ident) => {
            let nbr_frames_out_next = $resampler.output_frames_next();
            let nbr_frames_out_max = $resampler.output_frames_max();
            let nbr_frames_in_next = $resampler.input_frames_next();
            let nbr_frames_in_max = $resampler.input_frames_max();
            let ratio = $resampler.resample_ratio();
            assert_eq!(
                nbr_frames_out_next, nbr_frames_out_max,
                "next output frames, {}, is different than max, {}",
                nbr_frames_out_next, nbr_frames_out_next
            );
            assert_eq!(
                nbr_frames_in_next, nbr_frames_in_max,
                "next input frames, {}, is different than max, {}",
                nbr_frames_in_next, nbr_frames_in_max
            );
            let frames_ratio = nbr_frames_out_next as f64 / nbr_frames_in_next as f64;
            assert_abs_diff_eq!(frames_ratio, ratio, epsilon = 0.000001);
        };
    }

    #[macro_export]
    macro_rules! check_reset {
        ($resampler:ident) => {
            let frames_in = $resampler.input_frames_next();

            let mut input_data = vec![vec![0.0f64; frames_in]; 2];
            input_data
                .iter_mut()
                .for_each(|ch| ch.iter_mut().for_each(|s| *s = rand::random()));

            let input = SequentialSliceOfVecs::new(&input_data, 2, frames_in).unwrap();

            let frames_out = $resampler.output_frames_next();
            let mut output_data_1 = vec![vec![0.0; frames_out]; 2];
            let mut output_1 =
                SequentialSliceOfVecs::new_mut(&mut output_data_1, 2, frames_out).unwrap();
            $resampler
                .process_into_buffer(&input, &mut output_1, None)
                .unwrap();
            $resampler.reset();
            assert_eq!(
                frames_in,
                $resampler.input_frames_next(),
                "Resampler requires different number of frames when new and after a reset."
            );
            let mut output_data_2 = vec![vec![0.0; frames_out]; 2];
            let mut output_2 =
                SequentialSliceOfVecs::new_mut(&mut output_data_2, 2, frames_out).unwrap();
            $resampler
                .process_into_buffer(&input, &mut output_2, None)
                .unwrap();
            assert_eq!(
                output_data_1, output_data_2,
                "Resampler gives different output when new and after a reset."
            );
        };
    }

    #[macro_export]
    macro_rules! check_input_offset {
        ($resampler:ident) => {
            let frames_in = $resampler.input_frames_next();

            let mut input_data_1 = vec![vec![0.0f64; frames_in]; 2];
            input_data_1
                .iter_mut()
                .for_each(|ch| ch.iter_mut().for_each(|s| *s = rand::random()));

            let offset = 123;
            let mut input_data_2 = vec![vec![0.0f64; frames_in + offset]; 2];
            for (ch, data) in input_data_2.iter_mut().enumerate() {
                data[offset..offset + frames_in].clone_from_slice(&input_data_1[ch][..])
            }

            let input_1 = SequentialSliceOfVecs::new(&input_data_1, 2, frames_in).unwrap();
            let input_2 = SequentialSliceOfVecs::new(&input_data_2, 2, frames_in + offset).unwrap();

            let frames_out = $resampler.output_frames_next();
            let mut output_data_1 = vec![vec![0.0; frames_out]; 2];
            let mut output_1 =
                SequentialSliceOfVecs::new_mut(&mut output_data_1, 2, frames_out).unwrap();
            $resampler
                .process_into_buffer(&input_1, &mut output_1, None)
                .unwrap();
            $resampler.reset();
            assert_eq!(
                frames_in,
                $resampler.input_frames_next(),
                "Resampler requires different number of frames when new and after a reset."
            );
            let mut output_data_2 = vec![vec![0.0; frames_out]; 2];
            let mut output_2 =
                SequentialSliceOfVecs::new_mut(&mut output_data_2, 2, frames_out).unwrap();

            let indexing = Indexing {
                input_offset: offset,
                output_offset: 0,
                active_channels_mask: None,
                partial_len: None,
            };
            $resampler
                .process_into_buffer(&input_2, &mut output_2, Some(&indexing))
                .unwrap();
            assert_eq!(
                output_data_1, output_data_2,
                "Resampler gives different output when new and after a reset."
            );
        };
    }

    #[macro_export]
    macro_rules! check_output_offset {
        ($resampler:ident) => {
            let frames_in = $resampler.input_frames_next();

            let mut input_data = vec![vec![0.0f64; frames_in]; 2];
            input_data
                .iter_mut()
                .for_each(|ch| ch.iter_mut().for_each(|s| *s = rand::random()));

            let input = SequentialSliceOfVecs::new(&input_data, 2, frames_in).unwrap();

            let frames_out = $resampler.output_frames_next();
            let mut output_data_1 = vec![vec![0.0; frames_out]; 2];
            let mut output_1 =
                SequentialSliceOfVecs::new_mut(&mut output_data_1, 2, frames_out).unwrap();
            $resampler
                .process_into_buffer(&input, &mut output_1, None)
                .unwrap();
            $resampler.reset();
            assert_eq!(
                frames_in,
                $resampler.input_frames_next(),
                "Resampler requires different number of frames when new and after a reset."
            );
            let offset = 123;
            let mut output_data_2 = vec![vec![0.0; frames_out + offset]; 2];
            let mut output_2 =
                SequentialSliceOfVecs::new_mut(&mut output_data_2, 2, frames_out + offset).unwrap();
            let indexing = Indexing {
                input_offset: 0,
                output_offset: offset,
                active_channels_mask: None,
                partial_len: None,
            };
            $resampler
                .process_into_buffer(&input, &mut output_2, Some(&indexing))
                .unwrap();
            assert_eq!(
                output_data_1[0][..],
                output_data_2[0][offset..],
                "Resampler gives different output when new and after a reset."
            );
            assert_eq!(
                output_data_1[1][..],
                output_data_2[1][offset..],
                "Resampler gives different output when new and after a reset."
            );
        };
    }

    #[macro_export]
    macro_rules! check_masked {
        ($resampler:ident) => {
            let frames_in = $resampler.input_frames_next();

            let mut input_data = vec![vec![0.0f64; frames_in]; 2];
            input_data
                .iter_mut()
                .for_each(|ch| ch.iter_mut().for_each(|s| *s = rand::random()));

            let input = SequentialSliceOfVecs::new(&input_data, 2, frames_in).unwrap();

            let frames_out = $resampler.output_frames_next();
            let mut output_data = vec![vec![0.0; frames_out]; 2];
            let mut output =
                SequentialSliceOfVecs::new_mut(&mut output_data, 2, frames_out).unwrap();

            let indexing = Indexing {
                input_offset: 0,
                output_offset: 0,
                active_channels_mask: Some(vec![false, true]),
                partial_len: None,
            };
            $resampler
                .process_into_buffer(&input, &mut output, Some(&indexing))
                .unwrap();

            let non_zero_chan_0 = output_data[0].iter().filter(|&v| *v != 0.0).count();
            let non_zero_chan_1 = output_data[1].iter().filter(|&v| *v != 0.0).count();
            // assert channel 0 is all zero
            assert_eq!(
                non_zero_chan_0, 0,
                "Some sample in the non-active channel has a non-zero value"
            );
            // assert channel 1 has some values
            assert!(
                non_zero_chan_1 > 0,
                "No sample in the active channel has a non-zero value"
            );
        };
    }

    #[macro_export]
    macro_rules! check_resize {
        ($resampler:ident) => {};
    }
}
