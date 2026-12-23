# One structured iteration of ContinuousTransition under CTVMP and its options: the joint
# q(y, x), the messages towards a and W and the energy from it, and the messages towards y and x.
# Run with julia --project=benchmark benchmark/ctvmp.jl. The number of BLAS threads is whatever
# the session has; it is reported and never set here.
using ContinuousTransitionMessagePassingRules, MessagePassingRulesBase, BayesBase, ExponentialFamily, LinearAlgebra, Printf, Random
import ForwardDiff, SparseConnectivityTracer, SparseMatrixColorings

function ctvmp_iteration(node, algorithm, in)
    (; my, mx, qa, qW) = in
    q = (a = qa, W = qW)
    joint = getresult(call_marginal_update_rule(node, (:y, :x); algorithm, m = (y = my, x = mx), q))
    clusters = ((:y, :x) => joint,)
    getresult(call_message_update_rule(node, :a; algorithm, clusters, q = node === ContinuousTransition ? q : (W = qW,)))
    getresult(call_message_update_rule(node, :W; algorithm, clusters, q = (a = qa,)))
    getresult(call_average_energy(node; algorithm, clusters, q))
    getresult(call_message_update_rule(node, :y; algorithm, m = (x = mx,), q))
    getresult(call_message_update_rule(node, :x; algorithm, m = (y = my,), q))
    return nothing
end

# The minimum time of one iteration in milliseconds. Two sets of inputs alternate, as the
# marginals of successive iterations do, so that a cache never answers a whole iteration.
function ctvmp_time(node, algorithm, inputs; budget = 0.5)
    run() = foreach(in -> ctvmp_iteration(node, algorithm, in), inputs)
    run()
    best, spent, runs = Inf, 0.0, 0
    while runs < 3 || (spent < budget && runs < 500)
        t = @elapsed run()
        best, spent, runs = min(best, t), spent + t, runs + 1
    end
    return 1.0e3 * best / length(inputs)
end

function ctvmp_benchmark()
    rng = MersenneTwister(11)
    spd(d) = (L = randn(rng, d, d); L * L' / d + I)
    println("Julia ", VERSION, "; CPU: ", Sys.CPU_NAME, "; BLAS threads (not set here): ", BLAS.get_num_threads())
    println("Minimum warmed time of one iteration, in milliseconds.")
    sparse_backend = AutoSparse(
        AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerSparsityDetector(),
        coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
    )
    function convolution(insize, kernel; options...)
        d = Conv2dVMP(insize, 1, kernel; options...)
        f = a -> begin
            B = zeros(eltype(a), d.ny, d.nx)
            for p in 1:d.positions, j in 1:d.m
                t = d.taps[j, p]
                t == 0 || (B[p, t] = a[j])
            end
            B
        end
        return f, d.m, nothing
    end
    function companion(w)
        f = a -> begin
            F = zeros(eltype(a), 2w, 2w)
            for j in 1:w
                F[j, j], F[j, w + j] = a[4], a[3]
                j > 1 && ((F[j, j - 1], F[j, w + j - 1]) = (a[2], a[1]))
                j < w && ((F[j, j + 1], F[j, w + j + 1]) = (a[6], a[5]))
                F[w + j, j] = one(eltype(a))
            end
            F
        end
        return f, 6, nothing
    end
    reshaped(n, m) = (a -> reshape(a, n, m), n * m, LCTVMP(n, m))
    cases = (
        ("reshape 4 × 4", reshaped(4, 4)), ("reshape 8 × 8", reshaped(8, 8)), ("reshape 16 × 16", reshaped(16, 16)), ("reshape 32 × 32", reshaped(32, 32)),
        ("strip convolution 2 × 24", convolution((2, 24, 1), (2, 3); pad = (0, 1))), ("companion strip, width 24", companion(24)),
        ("convolution 14 × 14, kernel 3 × 3", convolution((14, 14, 1), (3, 3))),
    )
    @printf("%-34s %5s %5s %5s | %10s %10s %10s %14s %14s %14s | %10s\n", "case", "ny", "nx", "da", "default", "linear", "cache", "linear, cache", "sparse", "sparse, detect", "LCTVMP")
    for (name, (f, da, linear)) in cases
        ny, nx = size(f(zeros(da)))
        inputs = map(1:2) do _
            Wy = spd(ny)
            (
                my = MvNormalWeightedMeanPrecision(Wy * randn(rng, ny), Wy), mx = MvNormalMeanCovariance(randn(rng, nx), spd(nx)),
                qa = MvNormalMeanCovariance(randn(rng, da), 0.1 * spd(da)),
                # A learned full precision for the reshapes, a fixed diagonal one for the structured matrices.
                qW = linear === nothing ? PointMass(Matrix(Diagonal(1 .+ 3 .* rand(rng, ny)))) : Wishart(ny + 3.0, spd(ny) / (ny + 3)),
            )
        end
        algorithms = (CTVMP(f), CTVMP(f; linear = true), CTVMP(f; cache = true), CTVMP(f; linear = true, cache = true), CTVMP(f; backend = sparse_backend), CTVMP(f; backend = sparse_backend, linear = :detect))
        times = map(algorithm -> ctvmp_time(ContinuousTransition, algorithm, inputs), algorithms)
        reference = linear === nothing ? "" : @sprintf("%.3f", ctvmp_time(LinearContinuousTransition, linear, inputs))
        @printf("%-34s %5d %5d %5d | %10.3f %10.3f %10.3f %14.3f %14.3f %14.3f | %10s\n", name, ny, nx, da, times..., reference)
        flush(stdout)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && ctvmp_benchmark()
