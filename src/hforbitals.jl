
using ChainRulesCore


struct HFOrbital2D{T,VT<:AbstractVector{T}}
    coeffs::VT
    basis::Vector{CartesianHOState}
    ω::T
    energy::T
    index::Int
    occupied::Bool
end



function (orb::HFOrbital2D)(x, y)
    s = zero(promote_type(eltype(orb.coeffs), typeof(x), typeof(y)))
    @inbounds for a in eachindex(orb.coeffs)
        s += orb.coeffs[a] * phi2d(orb.basis[a], x, y; ω=orb.ω)
    end
    return s
end

function gradient(orb::HFOrbital2D, x, y)
    gx = zero(promote_type(eltype(orb.coeffs), typeof(x), typeof(y)))
    gy = gx
    @inbounds for a in eachindex(orb.coeffs)
        dx, dy = gradphi2d(orb.basis[a], x, y; ω=orb.ω)
        gx += orb.coeffs[a] * dx
        gy += orb.coeffs[a] * dy
    end
    return gx, gy
end

function hessian(orb::HFOrbital2D, x, y)
    dxx = zero(promote_type(eltype(orb.coeffs), typeof(x), typeof(y)))
    dxy = dxx
    dyy = dxx
    @inbounds for a in eachindex(orb.coeffs)
        txx, txy, tyy = hessphi2d(orb.basis[a], x, y; ω=orb.ω)
        dxx += orb.coeffs[a] * txx
        dxy += orb.coeffs[a] * txy
        dyy += orb.coeffs[a] * tyy
    end
    return dxx, dxy, dyy
end

function hessphi2d(st::CartesianHOState, x, y; ω::Real=1.0)
    dxx = d2ho1d(st.nx, x; ω=ω) * ho1d(st.ny, y; ω=ω)
    dyy = ho1d(st.nx, x; ω=ω) * d2ho1d(st.ny, y; ω=ω)
    dxy = dho1d(st.nx, x; ω=ω) * dho1d(st.ny, y; ω=ω)
    return dxx, dxy, dyy
end

function laplacian(orb::HFOrbital2D, x, y)
    dxx, _, dyy = hessian(orb, x, y)
    return dxx + dyy
end

function value_gradient_hessian(orb::HFOrbital2D, x, y)
    v = zero(promote_type(eltype(orb.coeffs), typeof(x), typeof(y)))
    gx = v
    gy = v
    dxx = v
    dxy = v
    dyy = v
    @inbounds for a in eachindex(orb.coeffs)
        c = orb.coeffs[a]
        st = orb.basis[a]
        v0 = phi2d(st, x, y; ω=orb.ω)
        g1, g2 = gradphi2d(st, x, y; ω=orb.ω)
        h1, h2, h3 = hessphi2d(st, x, y; ω=orb.ω)
        v += c * v0
        gx += c * g1
        gy += c * g2
        dxx += c * h1
        dxy += c * h2
        dyy += c * h3
    end
    return v, gx, gy, dxx, dxy, dyy
end

eval_orbital(orb::HFOrbital2D, x, y) = orb(x, y)

function eval_orbital_with_derivs(orb::HFOrbital2D, x, y)
    return value_gradient_hessian(orb, x, y)
end

function evaluate_orbitals(orbs, x, y)
    vals = zeros(Float64, length(orbs))
    for i in eachindex(orbs)
        vals[i] = orbs[i](x, y)
    end
    return vals
end

function ChainRulesCore.frule(
    (_, Δorb, Δx, Δy),
    ::typeof(eval_orbital),
    orb::HFOrbital2D,
    x,
    y
)
    v, gx, gy, _, _, _ = value_gradient_hessian(orb, x, y)

    dv = zero(v)

    if !(Δx isa NoTangent) && !(Δx isa ZeroTangent)
        dv += gx * Δx
    end
    if !(Δy isa NoTangent) && !(Δy isa ZeroTangent)
        dv += gy * Δy
    end

    if !(Δorb isa NoTangent) && !(Δorb isa ZeroTangent)
        if hasproperty(Δorb, :coeffs) && !(getproperty(Δorb, :coeffs) isa NoTangent)
            Δc = getproperty(Δorb, :coeffs)
            @inbounds for a in eachindex(orb.coeffs)
                dv += Δc[a] * phi2d(orb.basis[a], x, y; ω=orb.ω)
            end
        end
    end

    return v, dv
end

function ChainRulesCore.rrule(::typeof(eval_orbital), orb::HFOrbital2D, x, y)
    v, gx, gy, _, _, _ = value_gradient_hessian(orb, x, y)

    basis_vals = similar(orb.coeffs, promote_type(eltype(orb.coeffs), typeof(v)))
    @inbounds for a in eachindex(orb.coeffs)
        basis_vals[a] = phi2d(orb.basis[a], x, y; ω=orb.ω)
    end

    function pullback(ȳ)
        x̄ = ȳ * gx
        ȳ = ȳ * gy

        coeffs̄ = similar(orb.coeffs, promote_type(eltype(orb.coeffs), typeof(ȳ)))
        @inbounds for a in eachindex(coeffs̄)
            coeffs̄[a] = ȳ * basis_vals[a]
        end

        orb̄ = Tangent{HFOrbital2D}(
            coeffs=coeffs̄,
            basis=NoTangent(),
            ω=NoTangent(),
            energy=NoTangent(),
            index=NoTangent(),
            occupied=NoTangent()
        )

        return NoTangent(), orb̄, x̄, ȳ
    end

    return v, pullback
end

function ChainRulesCore.frule(
    (_, Δorb, Δx, Δy),
    ::typeof(eval_orbital_with_derivs),
    orb::HFOrbital2D,
    x,
    y
)
    v, gx, gy, dxx, dxy, dyy = value_gradient_hessian(orb, x, y)

    dv = zero(v)
    dgx = zero(gx)
    dgy = zero(gy)
    ddxx = zero(dxx)
    ddxy = zero(dxy)
    ddyy = zero(dyy)

    # x, y directions
    if !(Δx isa NoTangent) && !(Δx isa ZeroTangent)
        dv += gx * Δx
        dgx += dxx * Δx
        dgy += dxy * Δx
    end
    if !(Δy isa NoTangent) && !(Δy isa ZeroTangent)
        dv += gy * Δy
        dgx += dxy * Δy
        dgy += dyy * Δy
    end

    # coeff directions
    if !(Δorb isa NoTangent) && !(Δorb isa ZeroTangent)
        if hasproperty(Δorb, :coeffs) && !(getproperty(Δorb, :coeffs) isa NoTangent)
            Δc = getproperty(Δorb, :coeffs)
            @inbounds for a in eachindex(orb.coeffs)
                st = orb.basis[a]
                ϕ = phi2d(st, x, y; ω=orb.ω)
                ϕx, ϕy = gradphi2d(st, x, y; ω=orb.ω)
                ϕxx, ϕxy, ϕyy = hessphi2d(st, x, y; ω=orb.ω)
                dv += Δc[a] * ϕ
                dgx += Δc[a] * ϕx
                dgy += Δc[a] * ϕy
                ddxx += Δc[a] * ϕxx
                ddxy += Δc[a] * ϕxy
                ddyy += Δc[a] * ϕyy
            end
        end
    end

    return (v, gx, gy, dxx, dxy, dyy), (dv, dgx, dgy, ddxx, ddxy, ddyy)
end

function ChainRulesCore.rrule(::typeof(eval_orbital_with_derivs), orb::HFOrbital2D, x, y)
    v, gx, gy, dxx, dxy, dyy = value_gradient_hessian(orb, x, y)

    vals = similar(orb.coeffs, promote_type(eltype(orb.coeffs), typeof(v)))
    dxs = similar(vals)
    dys = similar(vals)
    dxxs = similar(vals)
    dxys = similar(vals)
    dyys = similar(vals)

    @inbounds for a in eachindex(orb.coeffs)
        st = orb.basis[a]
        vals[a] = phi2d(st, x, y; ω=orb.ω)
        dxs[a], dys[a] = gradphi2d(st, x, y; ω=orb.ω)
        dxxs[a], dxys[a], dyys[a] = hessphi2d(st, x, y; ω=orb.ω)
    end

    function pullback(ȳ)
        # ȳ is a tuple cotangent for (v, gx, gy, dxx, dxy, dyy)
        v̄, gx̄, gȳ, dxx̄, dxȳ, dyȳ = ȳ

        # x, y cotangents:
        # for exact reverse through dxx/dxy/dyy you'd need 3rd derivatives.
        # if the caller only differentiates through v/gx/gy, this is exact.
        x̄ = zero(x)
        ȳ = zero(y)

        if !(v̄ isa NoTangent)
            x̄ += v̄ * gx
            ȳ += v̄ * gy
        end
        if !(gx̄ isa NoTangent)
            x̄ += gx̄ * dxx
            ȳ += gx̄ * dxy
        end
        if !(gȳ isa NoTangent)
            x̄ += gȳ * dxy
            ȳ += gȳ * dyy
        end

        coeffs̄ = similar(orb.coeffs, promote_type(eltype(orb.coeffs), typeof(v)))
        fill!(coeffs̄, zero(eltype(coeffs̄)))

        @inbounds for a in eachindex(coeffs̄)
            if !(v̄ isa NoTangent)
                coeffs̄[a] += v̄ * vals[a]
            end
            if !(gx̄ isa NoTangent)
                coeffs̄[a] += gx̄ * dxs[a]
            end
            if !(gȳ isa NoTangent)
                coeffs̄[a] += gȳ * dys[a]
            end
            if !(dxx̄ isa NoTangent)
                coeffs̄[a] += dxx̄ * dxxs[a]
            end
            if !(dxȳ isa NoTangent)
                coeffs̄[a] += dxȳ * dxys[a]
            end
            if !(dyȳ isa NoTangent)
                coeffs̄[a] += dyȳ * dyys[a]
            end
        end

        orb̄ = Tangent{HFOrbital2D}(
            coeffs=coeffs̄,
            basis=NoTangent(),
            ω=NoTangent(),
            energy=NoTangent(),
            index=NoTangent(),
            occupied=NoTangent()
        )

        return NoTangent(), orb̄, x̄, ȳ
    end

    return (v, gx, gy, dxx, dxy, dyy), pullback
end



function evaluate_orbitals_with_derivatives(orbs, x, y)
    K = length(orbs)
    vals = zeros(Float64, K)
    grads = zeros(Float64, K, 2)
    hess = zeros(Float64, K, 3)  # xx, xy, yy
    for i in 1:K
        vals[i], grads[i, 1], grads[i, 2], hess[i, 1], hess[i, 2], hess[i, 3] =
            value_gradient_hessian(orbs[i], x, y)
    end
    return vals, grads, hess
end

function make_hf_orbitals_spinless(res; K::Int, Nocc::Int=res.Nα)
    K <= size(res.coeffs_α, 2) || error("K exceeds available coefficient columns.")
    orbs = Vector{HFOrbital2D{Float64,Vector{Float64}}}(undef, K)
    for i in 1:K
        orbs[i] = HFOrbital2D(
            Vector(res.coeffs_α[:, i]),
            res.basis,
            res.ω,
            res.orbital_energies_α[i],
            i,
            i <= Nocc
        )
    end
    return orbs
end
