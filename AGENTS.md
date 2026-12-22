# Instructions for AI coding agents

Rubato is an audio sample rate conversion library,
with asynchronous sinc and polynomial resamplers and synchronous FFT resamplers.
These rules apply to human contributors too.

## Scope

- Read [CONTRIBUTING.md](CONTRIBUTING.md) first.
- Keep the diff as small as the change allows, and do only what the issue or PR is about.
- Reuse existing code instead of adding a parallel version of it.
  Do not reformat lines the change does not otherwise touch.
- The SIMD interpolators in `src/sinc_interpolator/` implement the `SincInterpolator` trait,
  and the resamplers call them through that trait.
  A new kernel or instruction set fits into that trait and the generic code around it,
  not into a parallel code path.
- A larger change needs an issue with a reply from the maintainer before any code is written.
  If there is none, stop and tell your user, since a larger PR without it is closed.
- Before finishing, go through the diff and ask for each part:
  why is it here, does it belong in this change, could it be smaller?
  Repeat until cutting more would remove something of real value.
- Doc comments and code comments follow the style and length of the docs around them.
  Link to the docs of the operating system or an upstream library instead of restating them.
  No caveats for cases that do not occur in practice.
  No comments that repeat what the code says.
- Keep issue text and PR descriptions short:
  what is wrong or what changed, with a minimal repro or the key numbers.
  Leave out background that does not change the fix, and any project or study backstory.
  Have your user check any finding before it goes into an issue.
  Only make claims that can be checked from the issue or PR itself.

## Validation

These are the checks CI runs:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo check --no-default-features
```
