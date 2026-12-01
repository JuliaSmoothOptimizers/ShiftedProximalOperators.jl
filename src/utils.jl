# non-allocating reshape
# see https://github.com/JuliaLang/julia/issues/36313
reshape_array(a, dims) = invoke(Base._reshape, Tuple{AbstractArray, typeof(dims)}, a, dims)

# This function barrier specializes the broadcast for each stored vector type.
function _add_shift!(total::AbstractVector, shift::AbstractVector)
  total .+= shift
  return nothing
end

function _update_shift!(
  total::AbstractVector,
  xk::AbstractVector,
  sj::AbstractVector,
  previous_shifts,
)
  total .= xk
  for shift in previous_shifts
    _add_shift!(total, shift)
  end
  total .+= sj
  return total
end
