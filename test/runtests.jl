using HF_2ddot
using Test

function test()

    res0 = uhf_2d_quantum_dot(
        N=10,
        Nα=10,
        Nβ=0,
        Kα=12,
        Kβ=0,
        nmax=5,
        ω=1.0,
        λ=0.0,
        mixing=0.20,
        maxiter=200,
        nq_x=80,
        nq_k=40,
        nq_θ=32,
        kmax=12.0,
        verbose=true
    )

    println("E(lambda=0) = ", res0.energy)

    res1 = uhf_2d_quantum_dot(
        N=10,
        Nα=10,
        Nβ=0,
        Kα=12,
        Kβ=0,
        nmax=5,
        ω=1.0,
        λ=1.0,
        mixing=0.15,
        maxiter=300,
        nq_x=100,
        nq_k=50,
        nq_θ=40,
        kmax=14.0,
        verbose=true
    )

    orbs = HF_2ddot.make_hf_orbitals_spinless(res1; K=12)
    HF_2ddot.test_forwarddiff_xy(orbs[1]; x=0.31, y=-0.27)
    HF_2ddot.test_zygote_coeffs(orbs[1]; x=0.31, y=-0.27)
end

@testset "HF_2ddot.jl" begin
    # Write your tests here.
    test()
end
