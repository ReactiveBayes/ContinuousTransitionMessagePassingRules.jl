# Defines a rule of `CTVMP` twice, with the same body: under `PureCTVMP`, pure, and under
# `CachedCTVMP`, impure. A rule's purity is fixed when it is defined, from its algorithm type, so
# a single rule under `CTVMP` would declare the cached rules pure.
macro ct_both(definition)
    Meta.isexpr(definition, :macrocall) || error("@ct_both takes a rule definition")
    function variant(algorithm, pure)
        ex = copy(definition)
        found = false
        for (k, arg) in enumerate(ex.args)
            if Meta.isexpr(arg, :(=)) && arg.args[1] === :algorithm
                arg.args[2] === :CTVMP || error("@ct_both: the rule must be defined under algorithm = CTVMP")
                ex.args[k], found = Expr(:(=), :algorithm, algorithm), true
            end
        end
        found || error("@ct_both: the rule names no algorithm")
        push!(ex.args, Expr(:(=), :pure, pure))
        return ex
    end
    return esc(Expr(:block, variant(:PureCTVMP, true), variant(:CachedCTVMP, false)))
end

# The rules of y ~ N(A x, W⁻¹), A = f(a), each in a structured `q(y, x)` and a mean-field form.
# Rows of A are linear in `a` through the Jacobians `Fᵢ`, so E[AᵀWA] = mAᵀ⟨W⟩mA + K, with
# K = Σᵢⱼ ⟨W⟩ⱼᵢ Fⱼ Va Fᵢᵀ the precision the uncertainty of `a` adds on `x`. Every term in the
# Jacobians is a sum over pairs of their non-zero entries, never over dense rows.
#
# K is symmetric, and the pair of rows (i, j) adds the transpose of what (j, i) adds: only the
# pairs with j ≥ i are visited, the diagonal ones at half weight, and K is the sum with its transpose.
function ct_uncertainty!(K, J::CTJacobian, mW, Va)
    fill!(K, zero(eltype(K)))
    ptr, col, par, val = J.ptr, J.col, J.par, J.val
    @inbounds for i in 1:J.ny, j in i:J.ny
        w = j == i ? mW[i, i] / 2 : mW[j, i]
        iszero(w) && continue
        for s in ptr[j]:(ptr[j + 1] - 1)
            k, wu = col[s], w * val[s]
            va = view(Va, :, par[s])
            for t in ptr[i]:(ptr[i + 1] - 1)
                K[k, col[t]] += wu * va[par[t]] * val[t]
            end
        end
    end
    @inbounds for l in axes(K, 2), k in 1:l
        K[k, l] = K[l, k] = K[k, l] + K[l, k]
    end
    return K
end

function ct_build_uncertainty(kernel::CTKernel, mW)
    J = kernel.J
    size(mW) == (J.ny, J.ny) || throw(DimensionMismatch("the mean of q(W) must be $(J.ny) × $(J.ny), got $(size(mW))"))
    T = promote_type(eltype(J.val), eltype(mW), eltype(kernel.Va))
    return ct_uncertainty!(Matrix{T}(undef, J.nx, J.nx), J, mW, kernel.Va)
end

ct_uncertainty(algo::CTVMP, kernel::CTKernel, mW) = ct_uncertainty(algo.cache, kernel, mW)
ct_uncertainty(::Nothing, kernel::CTKernel, mW) = ct_build_uncertainty(kernel, mW)
function ct_uncertainty(cache::CTCache, kernel::CTKernel, mW)
    key = cache.Kkey
    key !== nothing && key[1] == kernel.version && ct_equal(key[2], mW) && return cache.K
    cache.Kkey = nothing
    cache.K = ct_build_uncertainty(kernel, mW)
    cache.Kkey = (kernel.version, copy(mW))
    return cache.K
end

# Towards `y`: ∫ m_x(x) exp⟨log N(y; A x, W⁻¹)⟩ dx, whose `x` part is m_x(x) exp(-xᵀ K x / 2), a
# normal of precision Wx + K, pushed through mA with the noise ⟨W⟩⁻¹. Its moments are taken as
# (I + Vx K)⁻¹ (mx, Vx), which never inverts Vx and is m_x itself when `a` is known.
@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :y, algorithm = CTVMP,
    args = (m[:x]::MultivariateNormalDistributionsFamily, q[:a]::MultivariateNormalDistributionsFamily, q[:W]::Any),
    body = (algo, args) -> begin
        mx, Vx = mean_cov(args.m[:x])
        kernel = ct_kernel(algo, args.q[:a])
        mA, mW = kernel.A, mean(args.q[:W])
        G = lu(I + Vx * ct_uncertainty(algo, kernel, mW))
        MvNormalMeanCovariance(mA * (G \ mx), mA * (G \ Vx) * mA' + cholinv(mW))
    end,
)

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :y, algorithm = CTVMP,
    args = (q[:x]::Any, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> MvNormalMeanPrecision(ct_kernel(algo, args.q[:a]).A * mean(args.q[:x]), mean(args.q[:W])),
)

# Towards `x`: the precision mAᵀ W̃ mA plus the uncertainty of `a`, where W̃ is ⟨W⟩ combined with
# the message on `y` (Woodbury: (Wy⁻¹ + ⟨W⟩⁻¹)⁻¹ = Wy - Wy (Wy + ⟨W⟩)⁻¹ Wy), or ⟨W⟩ itself under
# mean-field.
function ct_towards_x(algo, W̃, my, q_a, q_W)
    kernel = ct_kernel(algo, q_a)
    mA = kernel.A
    return MvNormalWeightedMeanPrecision(mA' * W̃ * my, mA' * W̃ * mA + ct_uncertainty(algo, kernel, mean(q_W)))
end

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :x, algorithm = CTVMP,
    args = (m[:y]::MultivariateNormalDistributionsFamily, q[:a]::MultivariateNormalDistributionsFamily, q[:W]::Any),
    body = (algo, args) -> begin
        my, Wy = mean_precision(args.m[:y])
        mW = mean(args.q[:W])
        ct_towards_x(algo, Wy - Wy * cholinv(Wy + mW) * Wy, my, args.q[:a], args.q[:W])
    end,
)

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :x, algorithm = CTVMP,
    args = (q[:y]::Any, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> ct_towards_x(algo, mean(args.q[:W]), mean(args.q[:y]), args.q[:a], args.q[:W]),
)

# Towards `a`, from E[x yᵀ] and E[x xᵀ]; the Jacobians are taken at the mean of `q(a)`, which is
# why this rule reads it. The offset O of the linearised A enters as E[x (y - O x)ᵀ], which
# leaving it out would make exact only for an `f` linear through the origin. With the entries
# J[i, k, α] of the Jacobians, ξ[α] = Σ J[i, k, α] (E[x ỹᵀ] ⟨W⟩)[k, i] and
# Λ[α, β] = Σᵢⱼ ⟨W⟩ⱼᵢ Σ J[i, k, α] E[x xᵀ][k, l] J[j, l, β].
function ct_towards_a(kernel::CTKernel, Exy, Exx, mW)
    J = kernel.J
    ptr, col, par, val = J.ptr, J.col, J.par, J.val
    M = (kernel.shifted ? Exy - Exx * kernel.O' : Exy) * mW
    T = promote_type(eltype(val), eltype(M), eltype(Exx))
    ξ, Λ = zeros(T, J.da), zeros(T, J.da, J.da)
    # Λ is symmetric like K, and is accumulated over the pairs of rows with j ≥ i in the same way.
    @inbounds for i in 1:J.ny
        for s in ptr[i]:(ptr[i + 1] - 1)
            ξ[par[s]] += val[s] * M[col[s], i]
        end
        for j in i:J.ny
            w = j == i ? mW[i, i] / 2 : mW[j, i]
            iszero(w) && continue
            for s in ptr[i]:(ptr[i + 1] - 1)
                α, wu = par[s], w * val[s]
                exx = view(Exx, :, col[s])
                for t in ptr[j]:(ptr[j + 1] - 1)
                    Λ[α, par[t]] += wu * exx[col[t]] * val[t]
                end
            end
        end
    end
    @inbounds for β in axes(Λ, 2), α in 1:β
        Λ[α, β] = Λ[β, α] = Λ[α, β] + Λ[β, α]
    end
    return MvNormalWeightedMeanPrecision(ξ, Λ)
end

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :a, algorithm = CTVMP,
    args = (q[:y, :x]::MultivariateNormalDistributionsFamily, q[:a]::MultivariateNormalDistributionsFamily, q[:W]::Any),
    body = (algo, args) -> begin
        mW = mean(args.q[:W])
        my, _, mx, Vx, Vyx = split_y_x(args.q[:y, :x], size(mW, 1))
        ct_towards_a(ct_kernel(algo, args.q[:a]), gaussian_cross_moment(Vyx', mx, my), add_outer(Vx, mx), mW)
    end,
)

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :a, algorithm = CTVMP,
    args = (q[:y]::Any, q[:x]::Any, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> begin
        mx, Vx = mean_cov(args.q[:x])
        ct_towards_a(ct_kernel(algo, args.q[:a]), mx * mean(args.q[:y])', add_outer(Vx, mx), mean(args.q[:W]))
    end,
)

# E[(y - A x)(y - A x)ᵀ] over q(y, x) (or q(y) q(x), with no cross-covariance) and q(a), for the
# rule towards `W` and the energy: A's mean is the linearised f(m_a), its spread the Jacobians at
# m_a, which add Σ J[i, k, α] E[x xᵀ][k, l] J[j, l, β] Va[β, α] to entry (i, j).
# Symmetric by construction, so only j ≥ i is computed and the result is exactly symmetric: rounding would otherwise leave an asymmetry the
# Wishart's inversion refuses in a narrow float type such as Float32.
function ct_build_residual(kernel::CTKernel, my, Vy, mx, Vx, Vyx)
    J, mA, Va = kernel.J, kernel.A, kernel.Va
    ptr, col, par, val = J.ptr, J.col, J.par, J.val
    Exx = add_outer(Vx, mx)
    Eyx = gaussian_cross_moment(Vyx, my, mx)
    S = add_outer(Vy, my) - Eyx * mA' - mA * Eyx' + mA * Exx * mA'
    R = Matrix{promote_type(eltype(S), eltype(val), eltype(Va))}(undef, J.ny, J.ny)
    @inbounds for i in 1:J.ny, j in i:J.ny
        total = zero(eltype(R))
        for s in ptr[i]:(ptr[i + 1] - 1)
            u = val[s]
            exx, va = view(Exx, :, col[s]), view(Va, :, par[s])
            for t in ptr[j]:(ptr[j + 1] - 1)
                total += u * exx[col[t]] * val[t] * va[par[t]]
            end
        end
        R[i, j] = R[j, i] = total + (S[i, j] + S[j, i]) / 2
    end
    return R
end

# The residual is the same for the rule towards `W` and for the energy; a cache keeps it while
# the states and `q(a)` stay the same. It is never returned as a message parameter.
ct_residual(algo::CTVMP, my, Vy, mx, Vx, Vyx, q_a) = ct_residual(algo.cache, ct_kernel(algo, q_a), my, Vy, mx, Vx, Vyx)
ct_residual(::Nothing, kernel::CTKernel, my, Vy, mx, Vx, Vyx) = ct_build_residual(kernel, my, Vy, mx, Vx, Vyx)
function ct_residual(cache::CTCache, kernel::CTKernel, my, Vy, mx, Vx, Vyx)
    key, moments = cache.Rkey, (my, Vy, mx, Vx, Vyx)
    key !== nothing && key[1] == kernel.version && ct_equal(key[2], moments) && return cache.R
    cache.Rkey = nothing
    cache.R = ct_build_residual(kernel, my, Vy, mx, Vx, Vyx)
    cache.Rkey = (kernel.version, map(copy, moments))
    return cache.R
end

# Towards `W`: a Wishart with dy + 2 degrees of freedom and the inverse scale
# E[(y - A x)(y - A x)ᵀ], the energy's, with the rows of A as Oᵢ + (Fᵢ a)ᵀ so that the offset of an
# affine or nonlinear `f` is kept.
@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :W, algorithm = CTVMP,
    args = (q[:y, :x]::MultivariateNormalDistributionsFamily, q[:a]::MultivariateNormalDistributionsFamily),
    body = (algo, args) -> begin
        dy = ct_kernel(algo, args.q[:a]).J.ny
        my, Vy, mx, Vx, Vyx = split_y_x(args.q[:y, :x], dy)
        WishartFast(dy + 2, copy(ct_residual(algo, my, Vy, mx, Vx, Vyx, args.q[:a])))
    end,
)

@ct_both @define_message_update_rule(
    node = ContinuousTransition, target = :W, algorithm = CTVMP,
    args = (q[:y]::Any, q[:x]::Any, q[:a]::Any),
    body = (algo, args) -> begin
        my, Vy = mean_cov(args.q[:y])
        mx, Vx = mean_cov(args.q[:x])
        WishartFast(length(my) + 2, copy(ct_residual(algo, my, Vy, mx, Vx, zeros(eltype(my), length(my), length(mx)), args.q[:a])))
    end,
)

ct_symmetric(M) = (M + M') / 2

# The joint q(y, x) from the messages on `y` and `x`. Its precision is
# [Wy + ⟨W⟩, -⟨W⟩mA; -mAᵀ⟨W⟩, Wx + K + mAᵀ⟨W⟩mA]; it is returned by its mean and covariance,
# found once by eliminating `y`, so that the rules reading the joint do not each invert it.
@ct_both @define_marginal_update_rule(
    node = ContinuousTransition, target = (:y, :x), algorithm = CTVMP,
    args = (m[:y]::MultivariateNormalDistributionsFamily, m[:x]::MultivariateNormalDistributionsFamily, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> begin
        mW = mean(args.q[:W])
        kernel = ct_kernel(algo, args.q[:a])
        mA = kernel.A
        ξy, Wy = weightedmean_precision(args.m[:y])
        ξx, Wx = weightedmean_precision(args.m[:x])
        WA = mW * mA
        Σy = cholinv(ct_symmetric(Wy + mW))
        T = Σy * WA
        Vx = cholinv(ct_symmetric(Wx + ct_uncertainty(algo, kernel, mW) + mA' * WA - WA' * T))
        μx = Vx * (ξx + T' * ξy)
        Vyx = T * Vx
        MvNormalMeanCovariance([Σy * ξy + T * μx; μx], [ct_symmetric(Σy + Vyx * T') Vyx; Vyx' Vx])
    end,
)

# ⟨-log N(y; A x, W⁻¹)⟩ = dy/2 log 2π - ⟨log det W⟩/2 + tr(⟨W⟩ E[(y - A x)(y - A x)ᵀ])/2.
# The dimension is that of `y`, and the uncertainty of `a` meets E[x xᵀ] = Vx + mx mxᵀ.
ct_energy(algo, my, Vy, mx, Vx, Vyx, q_a, q_W) =
    gaussian_average_energy(length(my), trace_product(mean(q_W), ct_residual(algo, my, Vy, mx, Vx, Vyx, q_a)) - mean(logdet, q_W))

# Under CTVMP the trace needs no residual: the part of tr(⟨W⟩ E[(y - A x)(y - A x)ᵀ]) that the
# uncertainty of `a` adds is tr(K E[x xᵀ]), with the K of the rules over the states.
function ct_energy(algo::CTVMP, my, Vy, mx, Vx, Vyx, q_a, q_W)
    kernel, mW = ct_kernel(algo, q_a), mean(q_W)
    mA = kernel.A
    Exx = add_outer(Vx, mx)
    Eyx = gaussian_cross_moment(Vyx, my, mx)
    WA = mW * mA
    trace = trace_product(mW, add_outer(Vy, my)) - 2 * dot(WA, Eyx) + dot(WA, mA * Exx) + dot(ct_uncertainty(algo, kernel, mW), Exx)
    return gaussian_average_energy(length(my), trace - mean(logdet, q_W))
end

@ct_both @define_average_energy(
    node = ContinuousTransition, algorithm = CTVMP,
    args = (q[:y, :x]::Any, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> begin
        dy = size(mean(args.q[:W]), 1)
        my, Vy, mx, Vx, Vyx = split_y_x(args.q[:y, :x], dy)
        ct_energy(algo, my, Vy, mx, Vx, Vyx, args.q[:a], args.q[:W])
    end,
)

@ct_both @define_average_energy(
    node = ContinuousTransition, algorithm = CTVMP,
    args = (q[:y]::Any, q[:x]::Any, q[:a]::Any, q[:W]::Any),
    body = (algo, args) -> begin
        my, Vy = mean_cov(args.q[:y])
        mx, Vx = mean_cov(args.q[:x])
        ct_energy(algo, my, Vy, mx, Vx, zeros(eltype(my), length(my), length(mx)), args.q[:a], args.q[:W])
    end,
)
