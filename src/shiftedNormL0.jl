export ShiftedNormL0

mutable struct ShiftedNormL0{
  R <: Real,
  V0 <: AbstractVector{R},
  V1 <: AbstractVector{R},
  V2 <: AbstractVector{R},
} <: ShiftedProximableFunction
  h::NormL0{R}
  xk::V0  # first shift
  sj::V1  # most recent shift
  sol::V2   # internal storage
  shifted_twice::Bool
  xsy::V2
  previous_shifts::Vector{AbstractVector{R}}
  function ShiftedNormL0(
    h::NormL0{R},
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

fun_name(ψ::ShiftedNormL0) = "shifted L0 pseudo-norm"
fun_expr(ψ::ShiftedNormL0) = "t ↦ ‖xk + sum(previous_shifts) + sj + t‖₀"
fun_params(ψ::ShiftedNormL0) =
  "xk = $(ψ.xk)\n" * " "^14 * "previous_shifts = $(ψ.previous_shifts)\n" *
  " "^14 * "sj = $(ψ.sj)"

shifted(h::NormL0{R}, xk::AbstractVector{R}) where {R <: Real} =
  ShiftedNormL0(h, xk, zero(xk), false)
function shifted(
  ψ::ShiftedNormL0{R, V0, V1, V2},
  sj::AbstractVector{R},
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  previous_shifts = copy(ψ.previous_shifts)
  ψ.shifted_twice && push!(previous_shifts, ψ.sj)
  return ShiftedNormL0(ψ.h, ψ.xk, sj, true, previous_shifts)
end

_update_shift!(ψ::ShiftedNormL0) = _update_shift!(ψ.xsy, ψ.xk, ψ.sj, ψ.previous_shifts)

function (ψ::ShiftedNormL0)(y)
  _update_shift!(ψ)
  ψ.xsy .+= y
  return ψ.h(ψ.xsy)
end

function prox!(
  y::AbstractVector{R},
  ψ::ShiftedNormL0{R, V0, V1, V2},
  q::AbstractVector{R},
  σ::R,
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  λ = ψ.h.lambda
  c = sqrt(2 * λ * σ)
  val = zero(R)
  _update_shift!(ψ)
  for i ∈ eachindex(q)
    xps = ψ.xsy[i]
    if abs(xps + q[i]) ≤ c
      y[i] = -xps
    else
      y[i] = q[i]
    end
    if y[i] != 0.0
      val += 1
    end
  end
  return λ*val
end

# arg min yᵀDy/2 - gᵀy + λ h(x + s + y)
# variable change v = x + s + y:
# arg min vᵀDv/2 - fᵀv + λ h(v)
# with fᵢ = gᵢ + dᵢ(xᵢ + sᵢ)
function iprox!(
  y::AbstractVector{R},
  ψ::ShiftedNormL0{R, V0, V1, V2},
  g::AbstractVector{R},
  d::AbstractVector{R},
) where {R <: Real, V0 <: AbstractVector{R}, V1 <: AbstractVector{R}, V2 <: AbstractVector{R}}
  λ = ψ.h.lambda
  _update_shift!(ψ)
  for i ∈ eachindex(y)
    di = d[i]
    @assert di > 0
    ci = sqrt(2 * λ * di)
    xps = ψ.xsy[i]
    if abs(di * xps - g[i]) ≤ ci
      y[i] = -xps
    else
      y[i] = -g[i] / di
    end
  end
  return y
end
