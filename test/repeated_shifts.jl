@testset "Repeated $Op shifts" for Op ∈ (NormL0, NormL1)
  function check_repeated_norm(ψ, h, total::AbstractVector{R}) where {R <: Real}
    q = R[0.25, -1.75, 2.5, -0.5]
    σ = R(0.5)
    y = similar(q)
    expected = ProximalOperators.prox(h, total + q, σ)[1] - total

    @test ψ(zeros(R, 4)) == h(total)
    @test ψ(q) ≈ h(total + q)
    @test ψ(-total) == zero(R)
    val = prox!(y, ψ, q, σ)
    @test y ≈ expected
    if h isa NormL1
      @test val ≈ ψ(y)
    end
    @test ShiftedProximalOperators.prox(ψ, q, σ) ≈ expected
    q_inplace = copy(q)
    prox!(q_inplace, ψ, q_inplace, σ)
    @test q_inplace ≈ expected

    g = R[0.5, -1.0, 1.5, 2.0]
    d = R[2.0, 1.0, 4.0, 0.5]
    for i ∈ eachindex(expected)
      v = R[total[i] - g[i] / d[i]]
      expected[i] = ProximalOperators.prox(h, v, inv(d[i]))[1][1] - total[i]
    end
    @test iprox!(y, ψ, g, d) === y
    @test y ≈ expected
    @test iprox(ψ, g, d) ≈ expected
    g_inplace = copy(g)
    iprox!(g_inplace, ψ, g_inplace, d)
    @test g_inplace ≈ expected
    @test ψ(zeros(R, 4)) == h(total)
  end

  @testset "Three shifts and live updates" begin
    h = Op(1.0)
    x = [1.0, 0.0, 2.0, 0.0]
    s = [-1.0, 1.0, 0.0, 0.0]
    t = [0.0, -1.0, -2.0, 3.0]
    ψ = shifted(h, x)
    φ = shifted(ψ, s)
    ω = shifted(φ, t)
    @test ω.xk === x
    @test ω.sj === t
    @test ω(zeros(4)) == (Op === NormL0 ? 1.0 : 3.0)
    check_repeated_norm(ω, h, x + s + t)

    # Updating a parent must remain visible in all of its descendants.
    @test shift!(ψ, [2.0, 0.0, 2.0, 0.0]) === ψ
    @test shift!(φ, [-2.0, 2.0, 0.0, 0.0]) === φ
    check_repeated_norm(ω, h, x + s + t)
    @test shift!(ω, [0.0, -2.0, -2.0, 4.0]) === ω
    @test φ(-x - s) == 0.0
    check_repeated_norm(ω, h, x + s + t)

    x[1] = 3.0
    s[2] = 3.0
    t[3] = -1.0
    check_repeated_norm(ω, h, x + s + t)
  end

  @testset "Many shifts and independent branches" begin
    h = Op(1.0)
    x = [1.0, 0.0, 2.0, 0.0]
    ψ = shifted(h, x)
    total = copy(x)
    for k ∈ 1:100
      s = isodd(k) ? [-1.0, 1.0, -2.0, 3.0] : [1.0, -1.0, 2.0, -3.0]
      ψ = shifted(ψ, s)
      total += s
      @test ψ(-total) == 0.0
    end
    check_repeated_norm(ψ, h, total)

    left_shift = [-1.0, 0.0, -2.0, 1.0]
    right_shift = [0.0, 1.0, 0.0, 0.0]
    left = shifted(ψ, left_shift)
    right = shifted(ψ, right_shift)
    check_repeated_norm(left, h, total + left_shift)
    check_repeated_norm(right, h, total + right_shift)
    shift!(left, [-1.0, 0.0, -2.0, 0.0])
    check_repeated_norm(left, h, total + left_shift)
    check_repeated_norm(right, h, total + right_shift)
    check_repeated_norm(ψ, h, total)
  end

  @testset "Float32 views and mixed vector types" begin
    h = Op(1.0f0)
    storage = Float32[1, 9, 0, 9, 2, 9, 0, 9]
    x = view(storage, 1:2:8)
    s = Float32[-1, 1, 0, 0]
    t = view(Float32[0, 9, -1, 9, -2, 9, 3, 9], 1:2:8)
    u = Float32[0, 0, 0, -1]
    ψ = foldl(shifted, (x, s, t, u); init = h)
    @test ψ.xk === x
    @test ψ.sj === u
    @test ψ(zeros(Float32, 4)) isa Float32
    check_repeated_norm(ψ, h, x + s + t + u)
    t[2] = -2.0f0
    storage[1] = 2.0f0
    shift!(ψ, Float32[0, 1, 0, -2])
    check_repeated_norm(ψ, h, x + s + t + u)
  end
end
