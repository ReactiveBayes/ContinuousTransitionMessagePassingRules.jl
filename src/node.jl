@doc raw"""
    ContinuousTransition

The stochastic node of a linear Gaussian transition whose matrix is itself learned:

```math
p(y \mid x, a, W) = \mathcal{N}\big(y \mid A x,\; W^{-1}\big), \qquad A = f(a),
```

taking an `m`-dimensional `x` to an `n`-dimensional `y` through the `n × m` matrix `f(a)`. The
transformation `f` is carried by the node's algorithm, [`CTVMP`](@ref), which the model must
give. [`CTransition`](@ref) is an alias.

# Interfaces

- `y`: the output, an `n`-dimensional vector;
- `x`: the input, an `m`-dimensional vector;
- `a`: the parameters of the matrix, always a vector, of length one for a single parameter;
- `W`: the `n × n` precision of the transition noise.

# Rules

Every rule is variational and runs under [`CTVMP`](@ref), in one of two factorisations:

- structured, `q(y, x) q(a) q(W)`: messages towards `y` and `x` from the messages on `x` and
  `y` (`MvNormal`), messages towards `a` and `W` and the average energy from the joint
  `q(y, x)` (`MvNormal`), and the marginal rule for `q(y, x)`, which returns it by its mean
  and covariance;
- mean-field, `q(y) q(x) q(a) q(W)`: every message and the average energy from the marginals.

`q(a)` must have a mean and a covariance, `q(W)` a mean and, for the average energy, the
expectation of `logdet`, as a Wishart has. The rule towards `a` also reads `q(a)`, its
expansion point, besides the inputs its factorisation gives it, so `q(a)` needs an initial
marginal.

# Linearisation

The rules treat each row of `A` as linear in `a`. With `Fᵢ` the Jacobian of the `i`-th row of `f`
at the mean `mₐ` of `q(a)`, and `Ā` the matrix they use for `f(mₐ)`,

```math
A(a) \approx O + \begin{bmatrix} (F_1 a)^\top \\ \vdots \\ (F_n a)^\top \end{bmatrix},
\qquad O = \bar{A} - \begin{bmatrix} (F_1 m_a)^\top \\ \vdots \\ (F_n m_a)^\top \end{bmatrix}.
```

`Ā` is `f` linearised at `mₐ + σₐ`, the mean plus one standard deviation of `q(a)` per
component, and evaluated at `mₐ`, which is `f(mₐ)` exactly for a linear `f`. The offset `O` is
zero for an `f` linear through the origin, such as `reshape`, and the rules towards `a` and `W`
and the average energy keep it for any other `f`, such as a rotation. The expectation of `AᵀWA`
then has the closed form `ĀᵀW̄Ā + Σᵢⱼ W̄ᵢⱼ Fᵢ Σₐ Fⱼᵀ`, `W̄` being the mean of `q(W)` and `Σₐ`
the covariance of `q(a)`, which every rule uses.

The message towards `a` is a normal with weighted mean and precision

```math
\xi = \sum_i F_i^\top \, \mathbb{E}\big[x (y - O x)^\top\big] \, \bar{W}_{:, i}, \qquad
\Lambda = \sum_i F_i^\top \, \mathbb{E}[x x^\top] \sum_j \bar{W}_{j i} F_j,
```

and the message towards `W` is a Wishart with `n + 2` degrees of freedom and the inverse scale
`E[(y - A x)(y - A x)ᵀ]`.

# Limitations

- Variational only: under the default algorithm,
  [`DefaultAlgorithm`](@extref MessagePassingRulesBase.DefaultAlgorithm), no rule exists, and a
  model that does not name [`CTVMP`](@ref) finds none.
- Multivariate normal messages and marginals on `y`, `x` and `a` only.
- A nonlinear `f` is linearised as above, so its rules are approximate.

# Examples

A 2 × 2 transition learned entry by entry, with `a` known almost exactly to be the identity:

```jldoctest
julia> using ContinuousTransitionMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, LinearAlgebra

julia> algorithm = CTVMP(a -> reshape(a, 2, 2));

julia> result = @call_message_update_rule(
           node = ContinuousTransition, target = :y, algorithm = algorithm,
           m = (x = MvNormalMeanCovariance([1.0, 2.0], [1.0 0.0; 0.0 1.0]),),
           q = (a = MvNormalMeanCovariance([1.0, 0.0, 0.0, 1.0], 1e-12 * Matrix(1.0I, 4, 4)), W = Wishart(3, [1.0 0.0; 0.0 1.0])),
       );

julia> m, V = mean_cov(getresult(result));

julia> m ≈ [1.0, 2.0] && V ≈ (1 + 1 / 3) * I
true
```

The covariance is `A Σₓ Aᵀ` plus the inverse of the mean of `q(W)`, `3 I`.

See also [`CTVMP`](@ref), [`CTransition`](@ref).
"""
struct ContinuousTransition end

"""
    CTransition

An alias for [`ContinuousTransition`](@ref).
"""
const CTransition = ContinuousTransition

"""
    CTVMP(f; backend = AutoForwardDiff(), linear = false, cache = backend isa AutoSparse)

The algorithm of [`ContinuousTransition`](@ref), carrying the transformation `f` that takes the
vector `a` to the matrix `A = f(a)`. The node declares no algorithm of its own, so a model must
give this one; its rules are variational.

`f` is differentiated through DifferentiationInterface with the given `backend`. ForwardDiff,
the default, is a dependency of this package; another backend's package must be loaded by the
caller. The Jacobian is kept
by its non-zero entries, and every rule contracts those entries only, so an `f` whose matrix
has few entries per parameter, such as a convolution, costs in proportion to them.

# Arguments

- `f`: a function of a vector returning an `n × m` matrix. The rules differentiate it at the
  mean of `q(a)`, and a nonlinear `f` is linearised there.

# Keywords

- `backend`: an ADTypes backend. A sparse one,
  `AutoSparse(AutoForwardDiff(); sparsity_detector, coloring_algorithm)`, returns the Jacobian
  already sparse; it is prepared once, at a generic point, which needs the cache. Prefer a global
  sparsity detector such as `TracerSparsityDetector`: the pattern of a local one holds only at
  the point where it is detected, so it is detected again at every `q(a)` and nothing is reused.
- `linear`: `true` declares `f` affine in `a`. Its Jacobian is then constant: it is built from
  `f` itself, with no backend, checked at one point, and kept by the cache if there is one. `:detect` asks the sparsity
  detector of a sparse `backend` whether the Hessian of `f` is empty, which proves `f` affine
  for a global detector such as `TracerSparsityDetector`, and falls back to differentiation
  otherwise. `false`, the default, differentiates at every `q(a)`.
- `cache`: `true` keeps what the rules share between calls with the same inputs: the Jacobian
  and the linearised matrix for `q(a)`, the uncertainty term for `q(W)`, the residual for the
  states, and the backend's preparation. The rules of one iteration then compute each once.
  A cached algorithm mutates its working memory, so its rules are impure and must not run
  concurrently. The entries are keyed on the values of the inputs, so an instance shared by
  several nodes still gives correct results but loses the speedup: **create one for every
  node**. Without the cache the algorithm is immutable, its rules are pure, and it may be shared.

# Examples

```jldoctest
julia> using ContinuousTransitionMessagePassingRules

julia> CTVMP(a -> reshape(a, 2, 2)).f([1.0, 2.0, 3.0, 4.0])
2×2 Matrix{Float64}:
 1.0  3.0
 2.0  4.0
```

A rotation by one angle, a single parameter:

```julia
CTVMP(a -> [cos(a[1]) -sin(a[1]); sin(a[1]) cos(a[1])])
```

A matrix that is affine in its parameters, declared so and cached for one node:

```julia
CTVMP(a -> [a[1] a[2]; 1 0]; linear = true, cache = true)
```
"""
struct CTVMP{F, B <: AbstractADType, C} <: AbstractAlgorithm
    f::F
    backend::B
    linear::Symbol # :no, :declared or :detect
    cache::C
end

# The Jacobian of `vec ∘ f` by its non-zero entries, grouped by the row of `A`: entry `s` in
# `ptr[i]:(ptr[i + 1] - 1)` is ∂A[i, col[s]] / ∂a[par[s]] = val[s].
struct CTJacobian{T}
    ny::Int
    nx::Int
    da::Int
    ptr::Vector{Int}
    col::Vector{Int}
    par::Vector{Int}
    val::Vector{T}
end

function ct_foreach_entry(g, J::AbstractMatrix)
    for α in axes(J, 2), r in axes(J, 1)
        v = J[r, α]
        iszero(v) || g(r, α, v)
    end
    return nothing
end

# A sparse backend's Jacobian: only the stored entries are visited.
function ct_foreach_entry(g, J::SparseMatrixCSC)
    rows, vals = rowvals(J), nonzeros(J)
    for α in axes(J, 2), s in nzrange(J, α)
        g(rows[s], α, vals[s])
    end
    return nothing
end

# From the `ny * nx × da` Jacobian of `vec ∘ f`, whose row `i + (k - 1) * ny` is A[i, k].
function CTJacobian(J::AbstractMatrix{T}, ny::Int, nx::Int) where {T}
    size(J, 1) == ny * nx || throw(DimensionMismatch("the Jacobian of f has $(size(J, 1)) rows, expected $ny × $nx"))
    ptr = zeros(Int, ny + 1)
    ct_foreach_entry((r, α, v) -> ptr[(r - 1) % ny + 2] += 1, J)
    ptr[1] = 1
    for i in 1:ny
        ptr[i + 1] += ptr[i]
    end
    next = ptr[1:ny]
    col, par, val = Vector{Int}(undef, ptr[end] - 1), Vector{Int}(undef, ptr[end] - 1), Vector{T}(undef, ptr[end] - 1)
    ct_foreach_entry(J) do r, α, v
        i = (r - 1) % ny + 1
        s = next[i]
        next[i] = s + 1
        col[s], par[s], val[s] = (r - 1) ÷ ny + 1, α, v
    end
    return CTJacobian{T}(ny, nx, size(J, 2), ptr, col, par, val)
end

# What the rules need from `q(a)`: the Jacobian at its mean, the linearised matrix `A`, the
# offset `O` of the rows `Oᵢ + (Fᵢ a)ᵀ` (`shifted` when it is not zero), and the covariance.
struct CTKernel{T, S, M <: AbstractMatrix, N <: AbstractMatrix, V <: AbstractMatrix}
    J::CTJacobian{T}
    A::M
    O::N
    shifted::Bool
    Va::V
    version::S
end

# The working memory of a cached `CTVMP`: each entry is valid while its key matches the inputs.
mutable struct CTCache
    version::Int
    affinekey::Any
    affine::Any
    akey::Any
    kernel::Any
    Kkey::Any
    K::Any
    Rkey::Any
    R::Any
    preparations::Dict{Any, Any}
end

CTCache() = CTCache(0, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, Dict{Any, Any}())

function CTVMP(f; backend::AbstractADType = AutoForwardDiff(), linear::Union{Bool, Symbol} = false, cache::Bool = backend isa AutoSparse)
    linear isa Bool || linear === :detect || throw(ArgumentError("linear must be true, false or :detect, got $(repr(linear))"))
    linear === :detect && !(backend isa AutoSparse) && throw(ArgumentError("linear = :detect needs a sparse backend, an AutoSparse with a sparsity detector"))
    mode = linear === false ? :no : linear === true ? :declared : :detect
    return CTVMP(f, backend, mode, cache ? CTCache() : nothing)
end

# The rules are defined once per kind of algorithm, since a rule's purity is fixed when it is
# defined, from its algorithm type: an uncached `CTVMP` is immutable and its rules are pure, a
# cached one mutates its cache and its rules are not.
const PureCTVMP = CTVMP{<:Any, <:Any, Nothing}
const CachedCTVMP = CTVMP{<:Any, <:Any, CTCache}

gettransformation(algo::CTVMP) = algo.f

# Printed as the call that builds it, with the keywords that differ from their defaults.
function Base.show(io::IO, algo::CTVMP)
    print(io, "CTVMP(")
    # A function by its name (`#2` for an anonymous one), any other callable as it shows itself.
    f = gettransformation(algo)
    f isa Function ? print(io, nameof(f)) : show(io, f)
    options = String[]
    algo.backend == AutoForwardDiff() || push!(options, "backend = " * repr(algo.backend; context = io))
    algo.linear === :declared && push!(options, "linear = true")
    algo.linear === :detect && push!(options, "linear = :detect")
    cached = algo.cache !== nothing
    cached == (algo.backend isa AutoSparse) || push!(options, "cache = $cached")
    isempty(options) || print(io, "; ", join(options, ", "))
    return print(io, ")")
end

MessagePassingRulesBase.ispure(::Type{<:CachedCTVMP}) = false

@define_factor_node(node = ContinuousTransition, type = Stochastic, interfaces = [:y, :x, :a, :W])

# Every target follows the factorisation; the one towards `a` also reads `q(a)`, its expansion
# point.
@define_dependencies(
    node = ContinuousTransition, algorithm = CTVMP,
    dependencies = [:y => (default,), :x => (default,), :a => (default, q[:a]), :W => (default,)],
)

function ct_check_backend(backend)
    DifferentiationInterface.check_available(backend) && return nothing
    throw(ArgumentError("CTVMP differentiates f with $backend, whose package is not loaded: load it first, or declare an affine f with `linear = true`"))
end

# A point with distinct entries in (0.3, 0.7], of the type of `a`: off the basis vectors and away
# from zero, where the derivatives of a product of parameters vanish.
function ct_probe(a::AbstractVector)
    T, n = eltype(a), length(a)
    probe = similar(a)
    for k in eachindex(probe)
        probe[k] = T(3) / 10 + T(2k) / (5 * n)
    end
    return probe
end

# Whether a sparsity detector's pattern holds at every point. Only such a pattern can be reused
# at another point or prove `f` affine; a detector is taken as local unless it declares itself.
ct_global_sparsity(detector) = false

ct_reusable(backend) = !(backend isa AutoSparse) || ct_global_sparsity(ADTypes.sparsity_detector(backend))

# `f(a)` and the Jacobian of `vec ∘ f` at `a`, with the backend's preparation kept by a cache.
function ct_value_and_jacobian(algo::CTVMP, a)
    f, backend = gettransformation(algo), algo.backend
    ct_check_backend(backend)
    # A local sparsity pattern is detected at `a` itself, every time.
    (algo.cache === nothing || !ct_reusable(backend)) && return DifferentiationInterface.value_and_jacobian(f, backend, a)
    # Prepared at a generic point, not at zero, where a product such as a[1] * a[2] has no
    # derivatives.
    preparation = get!(() -> DifferentiationInterface.prepare_jacobian(f, backend, ct_probe(a)), algo.cache.preparations, (typeof(a), length(a)))
    return DifferentiationInterface.value_and_jacobian(f, preparation, backend, a)
end

# The constant Jacobian of an affine `f`, column by column: ∂A/∂a[α] = f(eα) - f(0).
function ct_affine_jacobian(f, a::AbstractVector{T}) where {T}
    e = zeros(T, length(a))
    O = Matrix(f(e))
    ny, nx = size(O)
    # Gathered by its non-zero entries, never as a dense `ny nx × da` matrix: without a cache this
    # runs for every q(a).
    rows, cols, vals = Int[], Int[], eltype(O)[]
    for α in eachindex(e)
        e[α] = one(T)
        column = f(e)
        for r in eachindex(O)
            v = column[r] - O[r]
            iszero(v) || (push!(rows, r); push!(cols, α); push!(vals, v))
        end
        e[α] = zero(T)
    end
    return CTJacobian(sparse(rows, cols, vals, ny * nx, length(a)), ny, nx), O
end

# `O + [(Fᵢ a)ᵀ]ᵢ`, the matrix of an affine `f` from its Jacobian.
function ct_apply(J::CTJacobian, O, a)
    A = Matrix{promote_type(eltype(O), eltype(J.val), eltype(a))}(O)
    @inbounds for i in 1:J.ny, s in J.ptr[i]:(J.ptr[i + 1] - 1)
        A[i, J.col[s]] += J.val[s] * a[J.par[s]]
    end
    return A
end

# The constant Jacobian and offset `f(0)` of an affine `f`, or `nothing` when `f` is not declared
# or detected affine.
function ct_build_affine(algo::CTVMP, a)
    algo.linear === :no && return nothing
    f = gettransformation(algo)
    if algo.linear === :detect
        detector = ADTypes.sparsity_detector(algo.backend)
        # An empty Hessian at one point, all a local detector can report, does not prove f affine.
        ct_global_sparsity(detector) || return nothing
        any(!iszero, ADTypes.hessian_sparsity(x -> sum(f(x)), ct_probe(a), detector)) && return nothing
    end
    J, O = ct_affine_jacobian(f, a)
    if algo.linear === :declared
        # A declared f that is not affine fails at the probe, a point off the basis vectors.
        probe = ct_probe(a)
        rtol = sqrt(eps(float(real(eltype(O)))))
        atol = rtol * (LinearAlgebra.norm(O) + LinearAlgebra.norm(J.val))
        isapprox(ct_apply(J, O, probe), f(probe); rtol, atol) ||
            throw(ArgumentError("CTVMP was given linear = true, but f is not affine in a"))
    end
    return (; J, O)
end

# Uncached, the affine Jacobian is rebuilt from `f` for every `q(a)`, with no backend; cached, once
# per type and length of `a`.
ct_affine(algo::CTVMP, a) = ct_affine(algo.cache, algo, a)
ct_affine(::Nothing, algo, a) = ct_build_affine(algo, a)
function ct_affine(cache::CTCache, algo, a)
    algo.linear === :no && return nothing
    key = (typeof(a), length(a))
    cache.affinekey == key && return cache.affine
    cache.affinekey = nothing # A failed build must not leave a valid entry.
    cache.affine = ct_build_affine(algo, a)
    cache.affinekey = key
    return cache.affine
end

# The offset `Ā - [(Fᵢ m_a)ᵀ]ᵢ` of the linearised matrix, zero for an `f` linear through the
# origin, such as `reshape`.
function ct_offset(Ā, J::CTJacobian, ma)
    O = Matrix{promote_type(eltype(Ā), eltype(J.val), eltype(ma))}(Ā)
    @inbounds for i in 1:J.ny, s in J.ptr[i]:(J.ptr[i + 1] - 1)
        O[i, J.col[s]] -= J.val[s] * ma[J.par[s]]
    end
    return O
end

# `A` for the rules is `f` linearised at `a0 = m_a + σ_a` and evaluated at `m_a`, which is
# `f(m_a)` exactly for a linear `f`; the Jacobians of the rows are taken at `m_a`.
function ct_build_kernel(algo::CTVMP, q_a, version)
    ma, Va = mean_cov(q_a)
    ma = float(ma) # An integer mean is differentiated as a float.
    affine = ct_affine(algo, ma)
    if affine !== nothing
        A = Matrix(gettransformation(algo)(ma))
        return CTKernel(affine.J, A, affine.O, !iszero(affine.O), Va, version)
    end
    a0 = ma + sqrt.(var(q_a))
    A0, J0 = ct_value_and_jacobian(algo, a0)
    ny, nx = size(A0)
    A = A0 + reshape(J0 * (ma - a0), ny, nx)
    J = CTJacobian(a0 == ma ? J0 : last(ct_value_and_jacobian(algo, ma)), ny, nx)
    O = ct_offset(A, J, ma)
    return CTKernel(J, A, O, !iszero(O), Va, version)
end

# Snapshots of distribution parameters, not object identities: they may be mutated in place.
ct_params(q) = BayesBase.params(q)
ct_params(q::PointMass) = (mean(q),)
ct_key(q) = (typeof(q), map(copy, ct_params(q)))
ct_same(key, q) = key !== nothing && key[1] === typeof(q) && ct_equal(key[2], ct_params(q))

# Equality of snapshots, as `isequal`: arrays of one type are scanned with a vectorisable
# reduction, since a covariance of `a` is compared at every rule.
ct_equal(a, b) = eltype(a) === eltype(b) && isequal(a, b)
ct_equal(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(ct_equal, a, b))
function ct_equal(a::Array{T}, b::Array{T}) where {T <: Union{Float16, Float32, Float64}}
    size(a) == size(b) || return false
    same = true
    @inbounds @simd for i in eachindex(a, b)
        same &= (a[i] == b[i]) | ((a[i] != a[i]) & (b[i] != b[i]))
    end # COV_EXCL_LINE: non-executable @simd boundary.
    return same
end

ct_kernel(algo::CTVMP, q_a) = ct_kernel(algo.cache, algo, q_a)
ct_kernel(::Nothing, algo, q_a) = ct_build_kernel(algo, q_a, 0)
function ct_kernel(cache::CTCache, algo, q_a)
    ct_same(cache.akey, q_a) && return cache.kernel
    cache.akey = nothing # A failed build must not leave a valid entry.
    cache.version += 1
    cache.kernel = ct_build_kernel(algo, q_a, cache.version)
    cache.akey = ct_key(q_a)
    return cache.kernel
end

# The blocks of a joint q(y, x) over `dy` components of `y`: the means of `y` and `x`, their
# covariances, and the cross-covariance Cov(y, x), `dy × dx`.
function split_y_x(q_y_x, dy)
    m, V = mean_cov(q_y_x)
    y, x = 1:dy, (dy + 1):length(m)
    return m[y], V[y, y], m[x], V[x, x], V[y, x]
end
