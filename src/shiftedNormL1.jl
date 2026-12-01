export ShiftedNormL1

mutable struct ShiftedNormL1{
  R <: Real,
  V0 <: AbstractVector{R},
  V1 <: AbstractVector{R},
  V2 <: AbstractVector{R},
} <: ShiftedProximableFunction
  h::NormL1{R}
  xk::V0
  sj::V1
  sol::V2
  shifted_twice::Bool
  xsy::V2
  previous_shifts::Vector{AbstractVector{R}}

  function ShiftedNormL1(
    h::NormL1{R},
    xk::AbstractVector{R},
    sj::AbstractVector{R},
    shifted_twice::Bool,
    previous_shifts::Vector{AbstractVector{R}} = AbstractVector{R}[],
  ) where {R <: Real}
    sol = similar(xk)
    xsy = similar(xk)
    new{R, typeof(xk), typeof(sj), typeof(sol)}(h, xk, sj, sol, shifted_twice, xsy, previous_shifts)
  end
end

shifted(h::NormL1{R}, xk::AbstractVector{R}) where {R <: Real} =
  ShiftedNormL1(h, xk, zero(xk), false)
function shifted(
  ψ::ShiftedNormL1{R, V0, V1, V2},
  sj::AbstractVector{R},
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  previous_shifts = copy(ψ.previous_shifts)
  ψ.shifted_twice && push!(previous_shifts, ψ.sj)
  return ShiftedNormL1(ψ.h, ψ.xk, sj, true, previous_shifts)
end

fun_name(ψ::ShiftedNormL1) = "shifted L1 norm"
fun_expr(ψ::ShiftedNormL1) = "t ↦ ‖xk + sum(previous_shifts) + sj + t‖₁"
fun_params(ψ::ShiftedNormL1) =
  "xk = $(ψ.xk)\n" * " "^14 * "previous_shifts = $(ψ.previous_shifts)\n" *
  " "^14 * "sj = $(ψ.sj)"

_update_shift!(ψ::ShiftedNormL1) = _update_shift!(ψ.xsy, ψ.xk, ψ.sj, ψ.previous_shifts)

function (ψ::ShiftedNormL1)(y)
  _update_shift!(ψ)
  ψ.xsy .+= y
  return ψ.h(ψ.xsy)
end

function prox!(
  y::AbstractVector{R},
  ψ::ShiftedNormL1{R, V0, V1, V2},
  q::AbstractVector{R},
  σ::R,
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  λ = ψ.h.lambda
  _update_shift!(ψ)

  for i ∈ eachindex(y)
    y[i] = min(max(-ψ.xsy[i], q[i] - λ * σ), q[i] + λ * σ)
  end

  val = zero(R)
  @inbounds for i ∈ eachindex(y)
    val += λ * abs(y[i] + ψ.xsy[i])
  end
  return val
end

# arg min yᵀDy/2 - gᵀy + λ h(x + s + y)
# variable change v = x + s + y:
# arg min vᵀDv/2 - fᵀv + λ h(v)
# with fᵢ = gᵢ + dᵢ(xᵢ + sᵢ)
function iprox!(
  y::AbstractVector{R},
  ψ::ShiftedNormL1{R, V0, V1, V2},
  g::AbstractVector{R},
  d::AbstractVector{R},
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  λ = ψ.h.lambda
  _update_shift!(ψ)

  for i ∈ eachindex(y)
    @assert d[i] > 0
    y[i] = min(max(-ψ.xsy[i], -g[i] / d[i] - λ / d[i]), -g[i] / d[i] + λ / d[i])
  end

  return y
end
