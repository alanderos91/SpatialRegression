#
# COORDINATE CONVERSIONS
#
"""
Convert Cartesian coordinates `s` to barycentric coordinates with respect
to triangle vertices in `V`. Vertices are assumed to stored in columns.
"""
barycentric(s::AbstractVector, V) = barycentric!(zeros(eltype(s), 3), s, V)

function barycentric!(out, s::AbstractVector{T}, V::AbstractMatrix{T}) where T <: AbstractFloat
  @assert length(s) == 2
  A = SMatrix{3,3,T,9}( # remember: column major
    V[1,1], V[2,1], 1, # column 1
    V[1,2], V[2,2], 1, # column 2
    V[1,3], V[2,3], 1  # column 3
  )
  b = SVector{3,T}(s[1], s[2], 1)
  out .= A \ b
  return out
end

"""
Converts Cartesian coordinates in `S` (stored in columns) to barycentric coordinates, using triangle vertices in `V`.
"""
function barycentric(S::AbstractMatrix, V)
  out = zeros(eltype(S), 3, size(S, 2))
  for (o, s) in zip(eachcol(out), eachcol(S))
    barycentric!(o, s, V)
  end
  return out
end

"""
Convert barycentric coordinates `a` with respect to triangle vertices `V` to Cartesian coordinates.
Assumes vertices are stored in columns.
"""
cartesian(a::AbstractVector, V) = cartesian!(zeros(eltype(a), 2), a, V)
cartesian!(out, a::AbstractVector{T}, V::AbstractMatrix{T}) where T <: AbstractFloat = mul!(out, V, a)

"""
Converts barycentric coordinates in `A` (stored in columns) to Cartesian coordinates, using triangle vertices in `V.`
"""
function cartesian(A::AbstractMatrix, V)
  out = zeros(eltype(A), 2, size(A, 2))
  for (o, a) in zip(eachcol(out), eachcol(A))
    cartesian!(o, a, V)
  end
  return out
end

"""
    clamp_barycentric!(A)

Clamp barycentric weights to `[0, 1]` and apply unit normalization on columns.
"""
function clamp_barycentric!(A::AbstractVecOrMat)
  for a in eachcol(A)
    if any(x -> x < 0 || x > 1, a)
      clamp!(a, 0, 1)
      a ./= sum(a)
    end
  end
  return A
end
#
# BLAS TOOLS
#
macro safe_blas(code_block, options...)
  # This should evaluate at run time and therefore
  # guard against an unassigned variable.
  nchunks = :(Threads.nthreads())
  # This checks if the caller provided a different value.
  for option in options
    if Meta.isexpr(option, :(=)) && option.args[1] === :nchunks
      nchunks = option.args[2]
    end
  end
  expr = quote
    BLAS_THREADS = BLAS.get_num_threads()
    BLAS.set_num_threads(max(1, div(BLAS_THREADS, $nchunks)))
    try
      $(code_block)
    finally
      BLAS.set_num_threads(BLAS_THREADS)
    end
  end
  return esc(expr)
end

_dot_(x, beta) = length(beta) == 1 ? x[1]*beta[1] : dot(x, beta)

@inline function rank1_update!(∇, H, x, g, h)
  if length(x) == 1
    @inbounds ∇[1] += g * x[1]
    @inbounds H[1] += h * x[1] * x[1]
  else
    BLAS.axpy!(g, x, ∇)
    BLAS.syr!('U', h, x, H)
  end
  return nothing
end

@inline function solve_spd!(Δ, H, ∇; check::Bool = true)
  if length(∇) == 1
    h = @inbounds H[1]
    if !(h > zero(h)) # also catches NaN
      check && throw(PosDefException(1))
      return false
    end
    @inbounds Δ[1] = ∇[1] / h
    return true
  end
  # general case
  C = cholesky!(Symmetric(H, :U); check = false)
  if !issuccess(C)
    check && throw(PosDefException(C.info))
    return false
  end
  ldiv!(Δ, C, ∇)
  return true
end
#
# TRIANGULATION
#
function is_inside_mesh(Δ::Triangulation, s)
  triangle = find_triangle(Δ, s, concavity_protection = true)
 return all(>(0), triangle)
end

is_inside_mesh(Δ::Triangulation) = Base.Fix1(is_inside_mesh, Δ)
#
# DESCENT + LINESEARCH
#
function is_approx_decrease(f_new, f_old, rtol)
  return f_new <= f_old || isapprox(f_new, f_old, rtol = rtol)
end

function linesearch!(f, βₙ₊₁, βₙ, Δ, backtrack)
  # Backtracking line search
  t = 1.0
  objective = f(βₙ)
  for step in 0:backtrack
    @. βₙ₊₁ = βₙ - t * Δ
    objective_new = f(βₙ₊₁)
    if is_approx_decrease(objective_new, objective, sqrt(eps()))
      break
    elseif step < backtrack
      t /= 2
    else
      @. βₙ₊₁ = βₙ
      t = zero(t)
      break
    end
  end
  return t
end

# Trait for toggling linesearch depending on structure of surrogate.
# This uses an opt-out approach.
needs_linesearch(::UnivariateDistribution, ::Link) = true
needs_linesearch(::Normal, ::IdentityLink) = false
needs_linesearch(::ALD, ::IdentityLink) = false

function mm_step!(g, βnew, β, Δ, backtrack, do_linesearch)
  do_linesearch && return linesearch!(g, βnew, β, Δ, backtrack)
  @. βnew = β - Δ
  return 1.0
end
#
# MISC
#
macro get_triple(A, i)
  A = esc(A)
  i = esc(i)
  return quote ($A[1,$i], $A[2,$i], $A[3,$i]) end
end

# Overload to forbid unsupported (`family`, `link`) pairs.
check_family_link(family, link) = nothing
check_family_link(::ALD, link) = link isa IdentityLink ||
  throw(ArgumentError("The ALD family supports only the identity link; got $(link)."))

function check_XN(model, XN)
  q = nvar_shared(model)
  size(XN, 2) == q || throw(DimensionMismatch(
    "Model has $(q) non-spatial coefficients but XN has $(size(XN, 2)) columns."
  ))
  return nothing
end

"""
Check identifiability via Cholesky decomposition.
In particular, only one of `XN` or `X` may contain an intercept term.
"""
function check_design(X, XN)
  size(XN, 1) == size(X, 1) || throw(DimensionMismatch("XN has $(size(XN, 1)) rows but X has $(size(X, 1))."))
  isempty(XN) && return nothing
  G = [X'X X'XN; XN'X XN'XN]
  if rank(Symmetric(G)) < size(G, 2)
    throw(ArgumentError(
      "The joint design [X XN] is rank deficient; non-spatial coefficients are not identifiable. " *
      "Check that XN does not duplicate columns of X (e.g. an intercept)."
    ))
  end
  return nothing
end
