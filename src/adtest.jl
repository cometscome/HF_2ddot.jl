import ForwardDiff
import Zygote
# ============================================================
# Test 2: ForwardDiff on x,y through eval_orbital
# ============================================================

function test_forwarddiff_xy(orb; x=0.31, y=-0.27)
    #orb = make_test_orbital()
    f(z) = eval_orbital(orb, z[1], z[2])
    g_fd = ForwardDiff.gradient(f, [x, y])

    _, gx, gy, _, _, _ = eval_orbital_with_derivs(orb, x, y)

    println("=== ForwardDiff x,y gradient ===")
    println("analytic = ", [gx, gy])
    println("fd       = ", g_fd)
end

# ============================================================
# Test 3: Zygote on coeffs through eval_orbital
# ============================================================

function test_zygote_coeffs(orb; x=0.31, y=-0.27)
    #orb = make_test_orbital()

    loss(c) = begin
        orb2 = HFOrbital2D(c, orb.basis, orb.ω, orb.energy, orb.index, orb.occupied)
        val = eval_orbital(orb2, x, y)
        return val^2 + 0.1 * sum(abs2, c)
    end

    g = Zygote.gradient(loss, orb.coeffs)[1]

    println("=== Zygote coeff gradient through eval_orbital ===")
    println(g)
end
