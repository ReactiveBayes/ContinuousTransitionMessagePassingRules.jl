# Changelog

All notable changes to ContinuousTransitionMessagePassingRules.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A credits section in the README and the documentation: the package builds on Albert
  Podusenko's formulation of `ContinuousTransition`, first implemented in ReactiveMP.jl#309.

## [1.3.1] - 2026-12-24

### Fixed

- `CTVMP` no longer reuses local sparsity patterns across evaluation points or treats an empty
  local Hessian as proof that `f` is affine under `linear = :detect`. Only detectors known to be
  global — `SparseConnectivityTracer.TracerSparsityDetector`, registered through a weak-dependency
  extension — reuse their preparation and prove affinity; local detectors re-detect at each `q(a)`.
- Cached `CTVMP` snapshot comparisons now check element types in addition to values, so reusing a
  cached algorithm across precisions (such as `Float32` and `Float64`) no longer returns stale
  uncertainty or residual entries of the previous precision.
- `CTVMP` affine validation (`linear = true`) now scales an absolute tolerance by the magnitudes
  of the offset and Jacobian, avoiding false rejections when an affine `f` cancels to zero at the
  probe point.

## [1.3.0] - 2026-12-23

### Changed

- `CTVMP` differentiates `f` through DifferentiationInterface instead of calling ForwardDiff
  directly. ForwardDiff stays a dependency and the default backend, so `CTVMP(f)` works as
  before with no import.
- The marginal rule of `ContinuousTransition` returns the joint `q(y, x)` as an
  `MvNormalMeanCovariance` instead of an `MvNormalWeightedMeanPrecision`. It is the same
  distribution, inverted once by block elimination, where every rule reading it used to invert
  it again.

### Added

- `CTVMP(f; backend, linear, cache)`:
  - `backend`: any ADTypes backend. A sparse one (`AutoSparse`) returns the Jacobian already
    sparse and is prepared once, at a generic point rather than at zero. Use a global sparsity
    detector; a local one is correct only when the pattern does not depend on `a`.
  - `linear = true` declares an affine `f`: its constant Jacobian is built from `f` itself,
    with no backend, and checked at one point; with the cache it is built once. `linear = :detect` asks the sparsity
    detector of a sparse backend whether the Hessian pattern of `f` is empty.
  - `cache = true` keeps the Jacobian, the linearised matrix, the uncertainty term, the
    residual and the backend's preparation between the rules of one iteration, keyed on
    snapshots of the inputs. One cached instance per node: a shared one stays correct but loses
    the speedup. The rules under a cached algorithm are declared impure, since they mutate it;
    without the cache they are pure.
- A `CTVMP` prints as the call that builds it, with the keywords that differ from their
  defaults: `CTVMP(f; linear = true, cache = true)`.
- `benchmark/ctvmp.jl` times one iteration under each option; it reports the number of BLAS
  threads and does not set it.

### Optimization

- The rules of `CTVMP` keep the Jacobian of `f` by its non-zero entries and compute the
  uncertainty term, the message towards `a` and the residual as sums over pairs of those
  entries, in place of dense products over the rows of `A`. Results are unchanged. One
  iteration of a 32 × 32 reshape went from 9.2 s to 0.10 s, and to 15 ms with
  `linear = true, cache = true`; of a 14 × 14 convolution matrix from 1.3 s to 33 ms, and to
  7 ms (8 BLAS threads, one machine).
- The average energy under `CTVMP` takes its trace from the uncertainty term and no longer
  forms the residual.

## [1.2.0] - 2026-11-26

### Added

- `Conv2dContinuousTransition` (alias `Conv2dCT`) with
  `Conv2dVMP((H, W, C_in), C_out, (kh, kw); stride, pad, T, ports)`: a whole convolution as one
  node with flat scalar `y` and `x` ports, a shared kernel `a` and noise precision `W`, for
  `q(y,x)q(a)q(W)`, `q(y)q(x)q(a)q(W)` and observed or independent scalar inputs.
  - Latent inputs are solved exactly in a banded system over `x` (outputs eliminated per
    position, banded Cholesky, selected inverse): `O(nx b²)` time and `O(nx b)` memory for
    bandwidth `b`, with no dense matrix over the ports.
  - Group marginals are `Conv2dMarginal`s: means, variances, the message towards every port,
    the summed patch moments and the entropy. The messages towards `a` and `W` and the
    energy read those moments; kernel moments are cached across calls.
  - `ports = :joint`, `:separate` or `:observed` makes every port read its message from its
    group's marginal, with one solve per group marginal update; `:default` follows the
    engine's default scheme.
  - Tested against `ContinuousTransition` under `CTVMP` with the convolution matrix and
    independent (diagonal) state messages, for every rule. `benchmark/conv2d.jl` times the
    two rule by rule.

### Optimization

- Optimization for `lct_uncertainty!` method.
- Reuse scalar moment buffers in Conv2d's default port scheme and avoid duplicate
  cross-moment accumulation for independent inputs.

### Fixed

- Conv2d outgoing messages avoid cancellation against large incoming natural parameters;
  pixels outside all patches receive exact zero messages.
- Failed Conv2d solves invalidate cached results, and explicit observed inputs take
  precedence over moments retained by an older group marginal.
- Conv2d test keyword splatting is compatible with Julia 1.10–1.12.

## [1.1.0] - 2026-11-21

### Added

- `LinearContinuousTransition` with `LCTVMP(n, m)` for `A = reshape(a, n, m)`: exact mean-field
  and structured variational messages, joint marginal, and average energies without Jacobians.
  The message towards `a` requires no `q(a)` expansion point. Message and marginal rules reuse
  scratch matrices through the inference engine while keeping returned parameters independent.
  Equivalence, numeric-type, dimension, and scratch-reuse tests, and an isolated benchmark
  comparing every rule with reshape-based `CTVMP`.

## [1.0.0] - 2026-10-12

The first release: the ContinuousTransition node, a transition through a matrix built from a vector, developed in the
[ReactiveMP](https://github.com/ReactiveBayes/ReactiveMP.jl) repository, whose history this
repository keeps from the port to ReactiveMP 7 on; the earlier history is in ReactiveMP.

[Unreleased]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/compare/v1.3.1...HEAD
[1.3.1]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/releases/tag/v1.1.0
[1.0.0]: https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl/releases/tag/v1.0.0
