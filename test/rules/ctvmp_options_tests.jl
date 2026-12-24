@testsnippet CTVMPOptions begin
    using ContinuousTransitionMessagePassingRules, MessagePassingRulesBase, MessagePassingRulesTestUtils
    using BayesBase, ExponentialFamily, Distributions, LinearAlgebra, StableRNGs
    import ForwardDiff, SparseConnectivityTracer, SparseMatrixColorings

    spd(rng, T, d) = (L = randn(rng, T, d, d); L * L' / T(d) + Matrix{T}(I, d, d))
    sparse_backend() = AutoSparse(
        AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerSparsityDetector(),
        coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
    )

    # Two stacked rows of width w: a 2 × 3 kernel on top and a constant copy below, affine in a.
    function companion(w)
        return function (a)
            F = zeros(eltype(a), 2w, 2w)
            for j in 1:w
                F[j, j], F[j, w + j] = a[4], a[3]
                j > 1 && ((F[j, j - 1], F[j, w + j - 1]) = (a[2], a[1]))
                j < w && ((F[j, j + 1], F[j, w + j + 1]) = (a[6], a[5]))
                F[w + j, j] = one(eltype(a))
            end
            return F
        end
    end
    function convolution(a)
        B = zeros(eltype(a), 4, 6)
        for p in 1:4, j in 1:3
            B[p, p + j - 1] = a[j]
        end
        return B
    end
    rotation(a) = [cos(a[1]) -sin(a[1]); sin(a[1]) cos(a[1])]
    transformations = (
        (name = "reshape", f = a -> reshape(a, 2, 3), da = 6, affine = true),
        (name = "convolution", f = convolution, da = 3, affine = true),
        (name = "companion", f = companion(3), da = 6, affine = true),
        (name = "affine with a dense offset", f = a -> reshape(a, 2, 2) .+ [1.0 -2.0; 0.5 3.0], da = 4, affine = true),
        (name = "rotation", f = rotation, da = 1, affine = false),
        (name = "quadratic", f = a -> [a[1]^2 a[2]; a[1] * a[2] 1], da = 2, affine = false),
    )

    function inputs(rng, T, f, da)
        ny, nx = size(f(zeros(da)))
        qy, qx = MvNormalMeanCovariance(randn(rng, T, ny), spd(rng, T, ny)), MvNormalMeanCovariance(randn(rng, T, nx), spd(rng, T, nx))
        qa = MvNormalMeanCovariance(randn(rng, T, da), T(0.2) * spd(rng, T, da))
        qW = Wishart(T(ny + 3), spd(rng, T, ny) / T(ny + 3))
        qyx = MvNormalMeanCovariance([mean(qy); mean(qx)], spd(rng, T, ny + nx))
        return (; qy, qx, qa, qW, qyx)
    end

    # Every rule of the node, as one iteration would call them.
    function iteration(algorithm, in)
        (; qy, qx, qa, qW, qyx) = in
        message(target; kw...) = getresult(call_message_update_rule(ContinuousTransition, target; algorithm, kw...))
        energy(; kw...) = getresult(call_average_energy(ContinuousTransition; algorithm, kw...))
        clusters = ((:y, :x) => qyx,)
        return (
            joint = getresult(call_marginal_update_rule(ContinuousTransition, (:y, :x); algorithm, m = (y = qy, x = qx), q = (a = qa, W = qW))),
            y = message(:y; m = (x = qx,), q = (a = qa, W = qW)), y_meanfield = message(:y; q = (x = qx, a = qa, W = qW)),
            x = message(:x; m = (y = qy,), q = (a = qa, W = qW)), x_meanfield = message(:x; q = (y = qy, a = qa, W = qW)),
            a = message(:a; clusters, q = (a = qa, W = qW)), a_meanfield = message(:a; q = (y = qy, x = qx, a = qa, W = qW)),
            W = message(:W; clusters, q = (a = qa,)), W_meanfield = message(:W; q = (y = qy, x = qx, a = qa)),
            energy = energy(; clusters, q = (a = qa, W = qW)), energy_meanfield = energy(; q = (y = qy, x = qx, a = qa, W = qW)),
        )
    end
    same(actual::Real, expected::Real; tol...) = isapprox(actual, expected; tol...)
    same(actual, expected; tol...) = typeof(actual) === typeof(expected) && all(map((u, v) -> isapprox(u, v; tol...), params(actual), params(expected)))
    function check(actual, expected; tol...)
        for name in keys(expected)
            @test same(actual[name], expected[name]; tol...)
        end
        return
    end
end

@testitem "rules:CTVMP:options give the rules of the default algorithm" tags = [:rules] setup = [CTVMPOptions] begin
    rng = StableRNG(911)
    tol = (; atol = 1.0e-9, rtol = 1.0e-9)
    for (; name, f, da, affine) in transformations
        @testset "$name" begin
            options = Any[(; cache = true), (; backend = sparse_backend()), (; backend = sparse_backend(), linear = :detect), (; backend = sparse_backend(), linear = :detect, cache = false)]
            affine && append!(options, [(; linear = true), (; linear = true, cache = true)])
            for option in options
                algorithm = CTVMP(f; option...)
                # Three rounds with one instance: a cache must follow every change of its inputs.
                for round in 1:3
                    in = inputs(rng, Float64, f, da)
                    expected = iteration(CTVMP(f), in)
                    check(iteration(algorithm, in), expected; tol...)
                    # Again with the same inputs: a cached algorithm answers from its cache.
                    check(iteration(algorithm, in), expected; tol...)
                end
                if algorithm.linear !== :no
                    a = float(mean(inputs(rng, Float64, f, da).qa))
                    @test (ContinuousTransitionMessagePassingRules.ct_affine(algorithm, a) !== nothing) == affine
                end
            end
        end
    end
end

@testitem "rules:CTVMP:the cache follows inputs mutated in place and owns its results" tags = [:rules] setup = [CTVMPOptions] begin
    using MessagePassingRulesBase: ispure

    rng = StableRNG(912)
    tol = (; atol = 1.0e-10, rtol = 1.0e-10)
    f = companion(3)
    algorithm = CTVMP(f; cache = true)
    @test !ispure(algorithm) && ispure(CTVMP(f)) && ispure(CTVMP(f; linear = true))
    @test !ispure(CTVMP(f; backend = sparse_backend())) # A sparse backend is prepared once, in the cache.
    in = inputs(rng, Float64, f, 6)
    check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)
    # The same objects with new contents: q(a), then q(W), then the states.
    in.qa.μ .+= 0.3
    check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)
    in.qa.Σ .*= 1.7
    check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)
    in.qyx.μ .-= 0.2
    in.qy.μ .+= 0.1
    check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)
    qW = Wishart(9.0, spd(rng, Float64, 6) / 9)
    in = merge(in, (; qW))
    check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)

    # A returned message never aliases the cache: spoiling it leaves the next results intact.
    clusters = ((:y, :x) => in.qyx,)
    towards_W = getresult(call_message_update_rule(ContinuousTransition, :W; algorithm, clusters, q = (a = in.qa,)))
    energy = getresult(call_average_energy(ContinuousTransition; algorithm, clusters, q = (a = in.qa, W = in.qW)))
    fill!(towards_W.invS, NaN)
    @test getresult(call_average_energy(ContinuousTransition; algorithm, clusters, q = (a = in.qa, W = in.qW))) == energy
    again = getresult(call_message_update_rule(ContinuousTransition, :W; algorithm, clusters, q = (a = in.qa,)))
    @test all(isfinite, again.invS)
    towards_x = getresult(call_message_update_rule(ContinuousTransition, :x; algorithm, q = (y = in.qy, a = in.qa, W = in.qW)))
    saved = deepcopy(params(towards_x))
    fill!(last(params(towards_x)), NaN)
    @test all(isapprox.(params(getresult(call_message_update_rule(ContinuousTransition, :x; algorithm, q = (y = in.qy, a = in.qa, W = in.qW)))), saved))

    # Float32 inputs after Float64 ones, with one instance.
    in32 = inputs(rng, Float32, f, 6)
    check(iteration(algorithm, in32), iteration(CTVMP(f), in32); atol = 1.0f-3, rtol = 1.0f-3)
    @test eltype(mean(iteration(algorithm, in32).joint)) === Float32
end

@testitem "rules:CTVMP:the cache tracks changes to a point mass" tags = [:rules] setup = [CTVMPOptions] begin
    algorithm = CTVMP(a -> reshape(a, 1, 1); cache = true)
    a = [2]
    q = (x = PointMass([3.0]), a = PointMass(a), W = PointMass([1.0;;]))
    message() = getresult(call_message_update_rule(ContinuousTransition, :y; algorithm, q))

    @test mean(message()) == [6.0]
    a[1] = -1
    @test mean(message()) == [-3.0]
end

@testitem "rules:CTVMP:the Jacobian by its entries, and validation" tags = [:rules] setup = [CTVMPOptions] begin
    import DifferentiationInterface, SparseArrays
    using ContinuousTransitionMessagePassingRules: CTJacobian, ADTypes

    # The same entries from a dense Jacobian and from a sparse one, grouped by the row of A.
    f, a = companion(3), collect(0.1:0.1:0.6)
    dense = ForwardDiff.jacobian(a -> vec(f(a)), a)
    J, S = CTJacobian(dense, 6, 6), CTJacobian(SparseArrays.sparse(dense), 6, 6)
    @test (J.ptr, J.col, J.par, J.val) == (S.ptr, S.col, S.par, S.val)
    @test (J.ny, J.nx, J.da) == (6, 6, 6) && length(J.val) == count(!iszero, dense)
    rebuilt = zeros(36, 6)
    for i in 1:6, s in J.ptr[i]:(J.ptr[i + 1] - 1)
        rebuilt[i + (J.col[s] - 1) * 6, J.par[s]] = J.val[s]
    end
    @test rebuilt == dense
    @test_throws DimensionMismatch CTJacobian(dense, 5, 6)

    # Options are checked when the algorithm is built, f when it is first used.
    @test_throws ArgumentError CTVMP(f; linear = :maybe)
    @test_throws ArgumentError CTVMP(f; linear = :detect)
    in = inputs(StableRNG(913), Float64, rotation, 1)
    message(algorithm) = getresult(call_message_update_rule(ContinuousTransition, :y; algorithm, q = (x = in.qx, a = in.qa, W = in.qW)))
    @test_throws ArgumentError message(CTVMP(rotation; linear = true))
    # A backend whose package is not loaded is named in the error.
    error = try
        message(CTVMP(rotation; backend = ADTypes.AutoEnzyme()))
    catch e
        e
    end
    @test error isa ArgumentError && occursin("not loaded", error.msg) && occursin("Enzyme", error.msg)
    @test message(CTVMP(rotation)) isa MvNormalMeanPrecision
    # An integer mean is differentiated as a float.
    qa = MvNormalMeanCovariance([0], [1.0;;])
    @test getresult(call_message_update_rule(ContinuousTransition, :y; algorithm = CTVMP(rotation; cache = true), q = (x = in.qx, a = qa, W = in.qW))) isa MvNormalMeanPrecision{Float64}
    # A wrong size of q(W) is reported, not read out of bounds.
    @test_throws DimensionMismatch getresult(call_message_update_rule(ContinuousTransition, :y; algorithm = CTVMP(rotation), m = (x = in.qx,), q = (a = in.qa, W = PointMass(Matrix(1.0I, 3, 3)))))
end

@testitem "rules:CTVMP:rules are pure exactly when the algorithm has no cache" tags = [:rules] setup = [CTVMPOptions] begin
    using MessagePassingRulesBase: ispure, Target, ClusterTarget, interactive_args, find_message_rule, find_marginal_rule, find_average_energy

    f = a -> reshape(a, 2, 3)
    in = inputs(StableRNG(914), Float64, f, 6)
    args(; m = (;), q = (;), clusters = ()) = interactive_args(m, q, clusters)
    clusters = ((:y, :x) => in.qyx,)
    function specs(algorithm)
        message(target, a) = find_message_rule(ContinuousTransition, Target(target), algorithm, a)
        return (
            message(:y, args(; m = (x = in.qx,), q = (a = in.qa, W = in.qW))),
            message(:y, args(; q = (x = in.qx, a = in.qa, W = in.qW))),
            message(:x, args(; m = (y = in.qy,), q = (a = in.qa, W = in.qW))),
            message(:x, args(; q = (y = in.qy, a = in.qa, W = in.qW))),
            message(:a, args(; clusters, q = (a = in.qa, W = in.qW))),
            message(:a, args(; q = (y = in.qy, x = in.qx, a = in.qa, W = in.qW))),
            message(:W, args(; clusters, q = (a = in.qa,))),
            message(:W, args(; q = (y = in.qy, x = in.qx, a = in.qa))),
            find_marginal_rule(ContinuousTransition, ClusterTarget((:y, :x)), algorithm, args(; m = (y = in.qy, x = in.qx), q = (a = in.qa, W = in.qW))),
            find_average_energy(ContinuousTransition, algorithm, args(; clusters, q = (a = in.qa, W = in.qW))),
            find_average_energy(ContinuousTransition, algorithm, args(; q = (y = in.qy, x = in.qx, a = in.qa, W = in.qW))),
        )
    end
    # Without a cache the algorithm is immutable, `linear = true` included.
    for algorithm in (CTVMP(f), CTVMP(f; linear = true), CTVMP(f; backend = sparse_backend(), cache = false))
        @test ispure(algorithm)
        @test all(spec -> spec.pure, specs(algorithm))
    end
    # With one, every rule declares itself impure, which an engine's purity audit reads.
    for algorithm in (CTVMP(f; cache = true), CTVMP(f; linear = true, cache = true), CTVMP(f; backend = sparse_backend()))
        @test !ispure(algorithm)
        @test all(spec -> !spec.pure, specs(algorithm))
    end
    # Uncached, `linear = true` keeps nothing in the algorithm between calls.
    algorithm = CTVMP(f; linear = true)
    before = deepcopy(algorithm)
    iteration(algorithm, in)
    @test algorithm.linear === before.linear && algorithm.cache === nothing
end

@testitem "rules:CTVMP:sparse backends keep product derivatives" tags = [:rules] setup = [CTVMPOptions] begin
    # At a = 0 the derivatives of a[1] * a[2] vanish: a global detector prepares once at a generic
    # point away from zero, while a local detector detects its pattern at each evaluation point.
    f(a) = [a[1] * a[2] a[3]; a[4] a[2]]
    local_backend = AutoSparse(
        AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerLocalSparsityDetector(),
        coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
    )
    rng = StableRNG(915)
    tol = (; atol = 1.0e-9, rtol = 1.0e-9)
    for option in ((; backend = local_backend), (; backend = sparse_backend()))
        algorithm = CTVMP(f; option...)
        for round in 1:3
            in = inputs(rng, Float64, f, 4)
            check(iteration(algorithm, in), iteration(CTVMP(f), in); tol...)
        end
    end
end

@testitem "rules:CTVMP:prints as the call that builds it" tags = [:rules] setup = [CTVMPOptions] begin
    shown(algorithm) = sprint(show, algorithm)
    @test shown(CTVMP(identity)) == "CTVMP(identity)"
    @test shown(CTVMP(identity; linear = true, cache = true)) == "CTVMP(identity; linear = true, cache = true)"
    @test shown(CTVMP(identity; cache = true)) == "CTVMP(identity; cache = true)"
    # A sparse backend caches by default, so only turning the cache off is printed.
    sparse = shown(CTVMP(identity; backend = sparse_backend(), linear = :detect))
    @test startswith(sparse, "CTVMP(identity; backend = AutoSparse(") && endswith(sparse, ", linear = :detect)")
    @test endswith(shown(CTVMP(identity; backend = sparse_backend(), cache = false)), ", cache = false)")
    # A function by its name, anonymous or not, without its module.
    @test shown(CTVMP(companion)) == "CTVMP(companion)"
    @test startswith(shown(CTVMP(a -> reshape(a, 2, 2))), "CTVMP(#")
    # The REPL's display is the same.
    @test repr(MIME("text/plain"), CTVMP(identity; linear = true)) == "CTVMP(identity; linear = true)"
end

@testitem "rules:CTVMP:the cache recognises a point mass q(a), of floats or integers" tags = [:rules] setup = [CTVMPOptions] begin
    # The cache keys q(a) by a snapshot of its parameters: a point mass by its value, and arrays
    # that are not of floats through `isequal`. Each is called twice, so the second call is answered
    # from the cache, and compared with the uncached algorithm.
    rng = StableRNG(916)
    f = a -> reshape(a, 2, 2)
    in = inputs(rng, Float64, f, 4)
    function meanfield(algorithm, qa)
        q = (y = in.qy, x = in.qx, a = qa, W = in.qW)
        return (
            y = getresult(call_message_update_rule(ContinuousTransition, :y; algorithm, q = (x = in.qx, a = qa, W = in.qW))),
            W = getresult(call_message_update_rule(ContinuousTransition, :W; algorithm, q = (y = in.qy, x = in.qx, a = qa))),
            energy = getresult(call_average_energy(ContinuousTransition; algorithm, q)),
        )
    end
    # An integer point mass keeps its element type, so its key is not an array of floats.
    for qa in (PointMass([1.0, 0.5, -0.5, 2.0]), PointMass([1, 0, 0, 1]))
        algorithm = CTVMP(f; cache = true)
        expected = meanfield(CTVMP(f), qa)
        for _ in 1:2
            check(meanfield(algorithm, qa), expected; atol = 1.0e-12, rtol = 1.0e-12)
        end
        @test algorithm.cache.version == 1 # One kernel, built at the first call and reused.
    end
end

@testitem "rules:CTVMP:the cache respects changes in precision" tags = [:rules] setup = [CTVMPOptions] begin
    # Equal values at another precision are another input: the entries built for one must not
    # answer for the other.
    algorithm = CTVMP(a -> reshape(a, 1, 1); cache = true)
    qa = MvNormalMeanCovariance(Float32[0], Float32[1.1;;])
    for T in (Float32, Float64)
        state = MvNormalMeanCovariance(T[1], T[1;;])
        W = PointMass(T[1.3f0;;])
        x = getresult(call_message_update_rule(ContinuousTransition, :x; algorithm, q = (y = state, a = qa, W = W)))
        @test precision(x) == mean(W) * cov(qa)
        noise = getresult(call_message_update_rule(ContinuousTransition, :W; algorithm, q = (y = state, x = state, a = qa)))
        @test eltype(noise.invS) === T
    end
end

@testitem "rules:CTVMP:local sparsity follows the evaluation point" tags = [:rules] setup = [CTVMPOptions] begin
    # The pattern of a local detector holds at one point only: it is neither reused at another
    # q(a) nor taken as a proof that f is affine.
    backend = AutoSparse(
        AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerLocalSparsityDetector(),
        coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
    )
    f(a) = [a[1] > 0 ? a[1] : zero(a[1]);;]
    for linear in (false, :detect)
        algorithm = CTVMP(f; backend, linear)
        for μ in (2.0, -2.0, -0.5)
            q = (y = PointMass([1.0]), a = MvNormalMeanCovariance([μ], [1.0;;]), W = PointMass([1.0;;]))
            message(algo) = getresult(call_message_update_rule(ContinuousTransition, :x; algorithm = algo, q))
            @test params(message(algorithm)) == params(message(CTVMP(f)))
        end
    end
end

@testitem "rules:CTVMP:a local sparsity pattern is not reused at another point" tags = [:rules] setup = [CTVMPOptions] begin
    # The matrix depends on a[2] only where a[1] < 0. A local detector sees no dependence where
    # a[1] > 0, and a pattern kept from there would drop the derivative everywhere else.
    f(a) = [a[1] < 0 ? a[2] : zero(a[2]);;]
    backend = AutoSparse(
        AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerLocalSparsityDetector(),
        coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
    )
    q = (y = PointMass([1.0]), a = MvNormalMeanCovariance([-2.0, 1.0], [1.0 0.0; 0.0 1.0]), W = PointMass([1.0;;]))
    message(algorithm) = getresult(call_message_update_rule(ContinuousTransition, :x; algorithm, q))
    @test params(message(CTVMP(f; backend))) == params(message(CTVMP(f)))
end

@testitem "rules:CTVMP:affine validation tolerates cancellation at the probe" tags = [:rules] setup = [CTVMPOptions] begin
    # An affine f that vanishes at the probe leaves O(eps) rounding in `ct_apply`, which a
    # relative tolerance alone rejects. A small-scale nonlinear f must still be rejected.
    q = (y = PointMass([1.0]), a = MvNormalMeanCovariance([1.0, 2.0], [1.0 0.0; 0.0 1.0]), W = PointMass([1.0;;]))
    message(algorithm) = getresult(call_message_update_rule(ContinuousTransition, :x; algorithm, q))
    for f in (a -> [0.3 * a[1] + 0.1 * a[2] - 0.22;;], a -> [(2.1 * a[1] - 1.5 * a[2]) / 7;;])
        @test all(isapprox.(params(message(CTVMP(f; linear = true))), params(message(CTVMP(f)))))
    end
    q1 = (y = PointMass([1.0]), a = MvNormalMeanCovariance([1.0], [1.0;;]), W = PointMass([1.0;;]))
    @test_throws ArgumentError getresult(call_message_update_rule(ContinuousTransition, :x; algorithm = CTVMP(a -> [1.0e-12 * a[1]^2;;]; linear = true), q = q1))
end
