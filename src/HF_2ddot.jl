module HF_2ddot

# Write your package code here.
using LinearAlgebra


# ------------------------------------------------------------
# 1D Hermite polynomial (physicists')
# ------------------------------------------------------------
function hermiteH(n::Int, x)
    n < 0 && throw(ArgumentError("n must be >= 0"))
    n == 0 && return one(x)
    n == 1 && return 2x
    Hnm2 = one(x)
    Hnm1 = 2x
    for k in 1:n-1
        Hn = 2x * Hnm1 - 2k * Hnm2
        Hnm2, Hnm1 = Hnm1, Hn
    end
    return Hnm1
end

# ------------------------------------------------------------
# Spin density matrix
# P_ab = sum_i C_ai C_bi
# ------------------------------------------------------------
function spin_density(C::AbstractMatrix, nocc::Int)
    if nocc == 0
        return zeros(eltype(C), size(C, 1), size(C, 1))
    end
    Cocc = C[:, 1:nocc]
    return Cocc * Cocc'
end

# ------------------------------------------------------------
# UHF Fock builders
# Fσ_ab = h_ab + sum_cd Ptot_cd (ab|cd) - sum_cd Pσ_cd (ad|cb)
# ------------------------------------------------------------
function build_uhf_fock(h::Matrix{Float64},
    eri::Array{Float64,4},
    Pα::Matrix{Float64},
    Pβ::Matrix{Float64})

    M = size(h, 1)
    Ptot = Pα + Pβ

    Fα = copy(h)
    Fβ = copy(h)

    for a in 1:M, b in 1:M
        sJ = 0.0
        sKα = 0.0
        sKβ = 0.0
        for c in 1:M, d in 1:M
            J = eri[a, b, c, d]
            K = eri[a, d, c, b]
            sJ += Ptot[c, d] * J
            sKα += Pα[c, d] * K
            sKβ += Pβ[c, d] * K
        end
        Fα[a, b] += sJ - sKα
        Fβ[a, b] += sJ - sKβ
    end

    return Symmetric(Fα), Symmetric(Fβ)
end

# ------------------------------------------------------------
# UHF energy
# E = sumσ Tr[Pσ h]
#   + 1/2 sumσ Tr[Pσ Gσ]
# where Gσ = Fσ - h
# ------------------------------------------------------------
function uhf_energy(h::Matrix{Float64},
    Fα::AbstractMatrix,
    Fβ::AbstractMatrix,
    Pα::Matrix{Float64},
    Pβ::Matrix{Float64})
    return tr((Pα + Pβ) * h) +
           0.5 * tr(Pα * (Matrix(Fα) - h)) +
           0.5 * tr(Pβ * (Matrix(Fβ) - h))
end


function formfactor_1d(k::Real, xs, ws, Φ)
    nmax = size(Φ, 2) - 1
    phase = exp.(1im .* k .* xs)

    F = Matrix{ComplexF64}(undef, nmax + 1, nmax + 1)
    for n in 0:nmax, m in 0:nmax
        s = 0.0 + 0.0im
        @inbounds for ix in eachindex(xs)
            s += ws[ix] * Φ[ix, n+1] * Φ[ix, m+1] * phase[ix]
        end
        F[n+1, m+1] = s
    end
    return F
end

# ------------------------------------------------------------
# Build an initial broken-symmetry guess
# ------------------------------------------------------------
function initial_uhf_guess(h::Matrix{Float64}, nα::Int, nβ::Int; δ::Float64=1e-3)
    M = size(h, 1)

    hα = copy(h)
    hβ = copy(h)

    # small opposite perturbations to encourage symmetry breaking
    for a in 1:M
        hα[a, a] += δ * (-1)^a
        hβ[a, a] += -δ * (-1)^a
    end

    eα = eigen(Symmetric(hα))
    eβ = eigen(Symmetric(hβ))

    Cα = eα.vectors
    Cβ = eβ.vectors

    Pα = spin_density(Cα, nα)
    Pβ = spin_density(Cβ, nβ)

    return Cα, Cβ, Pα, Pβ
end


# ------------------------------------------------------------
# Cartesian 2D basis state
# ------------------------------------------------------------
struct CartesianHOState
    nx::Int
    ny::Int
end

energy(st::CartesianHOState, ω) = (st.nx + st.ny + 1.0) * ω

function phi2d(st::CartesianHOState, x, y; ω::Real=1.0)
    return ho1d(st.nx, x; ω=ω) * ho1d(st.ny, y; ω=ω)
end

function gradphi2d(st::CartesianHOState, x, y; ω::Real=1.0)
    gx = dho1d(st.nx, x; ω=ω) * ho1d(st.ny, y; ω=ω)
    gy = ho1d(st.nx, x; ω=ω) * dho1d(st.ny, y; ω=ω)
    return gx, gy
end

function lapphi2d(st::CartesianHOState, x, y; ω::Real=1.0)
    return d2ho1d(st.nx, x; ω=ω) * ho1d(st.ny, y; ω=ω) +
           ho1d(st.nx, x; ω=ω) * d2ho1d(st.ny, y; ω=ω)
end

# ------------------------------------------------------------
# One-body Hamiltonian
# ------------------------------------------------------------
function build_one_body(basis::Vector{CartesianHOState}; ω::Real=1.0)
    M = length(basis)
    h = zeros(Float64, M, M)
    for a in 1:M
        h[a, a] = energy(basis[a], ω)
    end
    return h
end


# ------------------------------------------------------------
# Two-electron integrals via Fourier representation
#
# (ab|cd) = λ ∫_0^∞ dk ∫_0^{2π} dθ/(2π)
#           ρ_ab(k,θ) * conj(ρ_cd(k,θ))
#
# ρ_ab(kx,ky) = I_{nx_a,nx_b}(kx) * I_{ny_a,ny_b}(ky)
# ------------------------------------------------------------
# ------------------------------------------------------------
# Two-electron integrals via Fourier representation
#
# 1/|r-r'| = ∫ d^2k/(2π)^2 * (2π/|k|) * exp(i k·(r-r'))
#
# In polar coordinates d^2k = k dk dθ, so k from measure
# cancels 1/k from kernel:
#
# (ab|cd) = λ ∫_0^∞ dk ∫_0^{2π} dθ /(2π) * 2π *
#           ρ_ab(k,θ) * conj(ρ_cd(k,θ))
#
#         = λ ∫_0^∞ dk ∫_0^{2π} dθ
#           ρ_ab(k,θ) * conj(ρ_cd(k,θ))
#
# Therefore the final quadrature weight is simply λ * wk * wθ.
# ------------------------------------------------------------
function build_eri_fourier(basis::Vector{CartesianHOState};
    ω::Real=1.0,
    λ::Real=1.0,
    nq_x::Int=80,
    nq_k::Int=40,
    nq_θ::Int=32,
    kmax::Real=12.0)

    nmax_basis = maximum(max(st.nx, st.ny) for st in basis)

    xs, ws, Φ = ho1d_table_legendre(nmax_basis; ω=ω, nq_x=nq_x, L=10.0)

    # radial k quadrature on [0, kmax]
    xk, wk = gausslegendre(nq_k)
    ks = 0.5 .* kmax .* (xk .+ 1.0)
    wks = 0.5 .* kmax .* wk

    # angular quadrature on [0, 2π]
    xt, wt = gausslegendre(nq_θ)
    θs = π .* (xt .+ 1.0)
    wθs = π .* wt

    M = length(basis)
    eri = zeros(Float64, M, M, M, M)


    # cache 1D form factors
    cache = Dict{Float64,Matrix{ComplexF64}}()

    get_F(k) =
        get!(cache, round(k, digits=12)) do
            formfactor_1d(k, xs, ws, Φ)
        end

    ρ = Matrix{ComplexF64}(undef, M, M)

    for (ik, k) in enumerate(ks), (it, θ) in enumerate(θs)
        kx = k * cos(θ)
        ky = k * sin(θ)

        Fx = get_F(kx)
        Fy = get_F(ky)

        # ρ_ab(kx,ky)
        for a in 1:M, b in 1:M
            sa = basis[a]
            sb = basis[b]
            ρ[a, b] = Fx[sa.nx+1, sb.nx+1] * Fy[sa.ny+1, sb.ny+1]
        end

        # IMPORTANT:
        # after converting d^2k to polar coordinates, the Jacobian k
        # cancels the 1/k in the 2D Fourier transform of 1/r.
        w = λ * wks[ik] * wθs[it] / (2π)

        for a in 1:M, b in 1:M, c in 1:M, d in 1:M
            eri[a, b, c, d] += w * real(ρ[a, b] * conj(ρ[c, d]))
        end
    end

    # symmetrize
    for a in 1:M, b in 1:M, c in 1:M, d in 1:M
        v = eri[a, b, c, d]
        v = 0.5 * (v + eri[c, d, a, b])
        eri[a, b, c, d] = v
        eri[c, d, a, b] = v
    end

    return eri
end

using FastGaussQuadrature

function ho1d_table_legendre(nmax::Int; ω::Real=1.0, nq_x::Int=200, L::Real=10.0)
    xg, wg = gausslegendre(nq_x)

    xs = L .* xg
    ws = L .* wg

    Φ = zeros(Float64, length(xs), nmax + 1)
    for ix in eachindex(xs), n in 0:nmax
        Φ[ix, n+1] = ho1d(n, xs[ix]; ω=ω)
    end
    return xs, ws, Φ
end

# ------------------------------------------------------------
# 1D harmonic oscillator basis
# ------------------------------------------------------------
function ho1d(n::Int, x; ω::Real=1.0)
    ξ = sqrt(ω) * x
    norm = (ω / π)^(1 / 4) / sqrt((2.0^n) * factorial(n))
    return norm * hermiteH(n, ξ) * exp(-ξ^2 / 2)
end

function dho1d(n::Int, x; ω::Real=1.0)
    t1 = n >= 1 ? sqrt(ω * n / 2) * ho1d(n - 1, x; ω=ω) : zero(x)
    t2 = sqrt(ω * (n + 1) / 2) * ho1d(n + 1, x; ω=ω)
    return t1 - t2
end

function d2ho1d(n::Int, x; ω::Real=1.0)
    t1 = n >= 2 ? (ω / 2) * sqrt(n * (n - 1)) * ho1d(n - 2, x; ω=ω) : zero(x)
    t2 = -(ω / 2) * (2n + 1) * ho1d(n, x; ω=ω)
    t3 = (ω / 2) * sqrt((n + 1) * (n + 2)) * ho1d(n + 2, x; ω=ω)
    return t1 + t2 + t3
end

# ------------------------------------------------------------
# Basis enumeration
# ------------------------------------------------------------
function make_cartesian_basis(nmax::Int)
    states = CartesianHOState[]
    for shell in 0:nmax
        for nx in 0:shell
            ny = shell - nx
            push!(states, CartesianHOState(nx, ny))
        end
    end
    return states
end


# ------------------------------------------------------------
# Main UHF driver
# ------------------------------------------------------------
export uhf_2d_quantum_dot
function uhf_2d_quantum_dot(; N::Int,
    Nα::Union{Nothing,Int}=nothing,
    Nβ::Union{Nothing,Int}=nothing,
    Kα::Int=10,
    Kβ::Int=10,
    nmax::Int=4,
    ω::Float64=1.0,
    λ::Float64=1.0,
    maxiter::Int=100,
    tolE::Float64=1e-10,
    tolP::Float64=1e-8,
    mixing::Float64=0.25,
    guess_breaking::Float64=1e-3,
    verbose::Bool=true,
    # new params for Fourier ERI
    nq_x::Int=80,
    nq_k::Int=40,
    nq_θ::Int=32,
    kmax::Float64=12.0)

    if isnothing(Nα) && isnothing(Nβ)
        Nα = cld(N, 2)
        Nβ = fld(N, 2)
    elseif isnothing(Nα) || isnothing(Nβ)
        error("Specify both Nα and Nβ, or neither.")
    end
    (Nα + Nβ == N) || error("Need Nα + Nβ == N.")

    basis = make_cartesian_basis(nmax)
    M = length(basis)
    Kα <= M || error("Kα must satisfy Kα <= basis size M = $M")
    Kβ <= M || error("Kβ must satisfy Kβ <= basis size M = $M")

    verbose && println("Building one-body matrix...")
    h = build_one_body(basis; ω=ω)

    verbose && println("Building two-electron integrals (Fourier)...")
    eri = build_eri_fourier(basis;
        ω=ω, λ=λ,
        nq_x=nq_x,
        nq_k=nq_k,
        nq_θ=nq_θ,
        kmax=kmax)

    Cα, Cβ, Pα, Pβ = initial_uhf_guess(h, Nα, Nβ; δ=guess_breaking)
    Eold = Inf

    epsα = zeros(M)
    epsβ = zeros(M)

    for iter in 1:maxiter
        Fα, Fβ = build_uhf_fock(h, eri, Pα, Pβ)

        esα = eigen(Fα)
        esβ = eigen(Fβ)

        epsα = esα.values
        epsβ = esβ.values

        Cα_new = esα.vectors
        Cβ_new = esβ.vectors

        Pα_new = spin_density(Cα_new, Nα)
        Pβ_new = spin_density(Cβ_new, Nβ)

        Pα_mix = (1 - mixing) * Pα + mixing * Pα_new
        Pβ_mix = (1 - mixing) * Pβ + mixing * Pβ_new

        E = uhf_energy(h, Fα, Fβ, Pα_mix, Pβ_mix)

        dE = isfinite(Eold) ? abs(E - Eold) : Inf
        dP = norm(Pα_mix - Pα) + norm(Pβ_mix - Pβ)

        if verbose
            println("iter=$iter  E=$E  dE=$dE  dP=$dP")
        end

        if dE < tolE && dP < tolP
            orbitalsα = [
                HFOrbital2D(Vector(Cα_new[:, i]), basis, ω, epsα[i], i, i <= Nα)
                for i in 1:Kα
            ]
            orbitalsβ = [
                HFOrbital2D(Vector(Cβ_new[:, i]), basis, ω, epsα[i], i, i <= Nα)
                for i in 1:Kβ
            ]

            #orbitalsα = [HFOrbital2D(Cα_new[:, i], basis, ω) for i in 1:Kα]
            #orbitalsβ = [HFOrbital2D(Cβ_new[:, i], basis, ω) for i in 1:Kβ]
            return (
                energy=E,
                N=N,
                Nα=Nα,
                Nβ=Nβ,
                ω=ω,
                λ=λ,
                orbital_energies_α=epsα[1:Kα],
                orbital_energies_β=epsβ[1:Kβ],
                coeffs_α=Cα_new[:, 1:Kα],
                coeffs_β=Cβ_new[:, 1:Kβ],
                orbitals_α=orbitalsα,
                orbitals_β=orbitalsβ,
                density_α=Pα_mix,
                density_β=Pβ_mix,
                basis=basis,
                h=h,
                eri=eri,
                fock_α=Matrix(Fα),
                fock_β=Matrix(Fβ),
                Cα_full=Cα_new,
                Cβ_full=Cβ_new
            )
        end

        Pα = Pα_mix
        Pβ = Pβ_mix
        Eold = E
    end

    error("UHF SCF did not converge. Try smaller mixing or larger basis / quadrature.")
end

include("hforbitals.jl")
include("adtest.jl")
end
