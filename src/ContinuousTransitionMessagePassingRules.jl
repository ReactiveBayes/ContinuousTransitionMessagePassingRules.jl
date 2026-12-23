"""
    ContinuousTransitionMessagePassingRules

The [`ContinuousTransition`](@ref) node, `y ~ N(f(a) x, W⁻¹)`: a linear Gaussian transition from
`x` to `y` through a matrix built from the vector `a`, with the noise precision `W`, where `a`
and `W` are learned alongside the states. Its rules are variational, mean-field or structured
`q(y, x)`, with average energies, and run under [`CTVMP`](@ref), which carries `f` and which the
model must give. `f` is differentiated through DifferentiationInterface, with ForwardDiff by
default.

For `A = reshape(a, n, m)`, [`LinearContinuousTransition`](@ref) with [`LCTVMP`](@ref)`(n, m)`
computes the same variational updates directly, without Jacobians or linearisation.

# Examples

```jldoctest; setup = :(using ContinuousTransitionMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase)
julia> result = @call_message_update_rule(
           node = ContinuousTransition, target = :y, algorithm = CTVMP(a -> reshape(a, 1, 1)),
           q = (x = MvNormalMeanCovariance([2.0], [1.0;;]), a = MvNormalMeanCovariance([3.0], [1.0;;]), W = Wishart(2, [0.5;;])),
       );

julia> m, W = mean_precision(getresult(result));

julia> m ≈ [6.0] && W ≈ [1.0;;]
true
```

See also [`ContinuousTransition`](@ref), [`CTransition`](@ref).
"""
module ContinuousTransitionMessagePassingRules

using MessagePassingRulesBase, BayesBase, ExponentialFamily, Distributions
using MessagePassingRulesBase: AbstractAlgorithm
using ExponentialFamily: WishartFast
using FastCholesky: cholinv
import LinearAlgebra
using LinearAlgebra: tr, logdet, lu, lu!, ldiv!, mul!, kron, I, cholesky!, Symmetric, Diagonal, dot
import DifferentiationInterface, ADTypes
import ForwardDiff # the default backend: loading it activates DifferentiationInterface's extension
using ADTypes: AbstractADType, AutoForwardDiff, AutoSparse
using SparseArrays: SparseMatrixCSC, sparse, rowvals, nonzeros, nzrange
using MessagePassingRulesBase: add_outer, trace_product, negate!!, gaussian_cross_moment, gaussian_average_energy

export ContinuousTransition, CTransition, CTVMP
export AutoForwardDiff, AutoSparse
export LinearContinuousTransition, LCTVMP
export Conv2dContinuousTransition, Conv2dCT, Conv2dVMP, Conv2dMarginal

include("node.jl")
include("rules.jl")
include("linear_node.jl")
include("linear_rules.jl")
include("conv2d_banded.jl")
include("conv2d_node.jl")
include("conv2d_rules.jl")

end
