"""
Laplacian smoothing penalty, `0.5*tr(βᵀLβ) = 0.5*∑ wⱼₖ ||βⱼ - βₖ||²`
"""
struct L2Squared <: AbstractPenalty end

"""
Trend filtering penalty, `∑ wⱼₖ ||βⱼ - βₖ||₁`
"""
struct L1Approx <: AbstractPenalty
  epsilon::Float64

  function L1Approx(epsilon::Real)
    if epsilon <= 0
      error("The smooth approximation parameter ϵ must be positive.")
    end
    new(Float64(epsilon))
  end
end

function l1apx(x, ϵ)
  return sqrt(x*x + ϵ*ϵ)
end

@inline _edge_term(::L2Squared, x) = abs2(x)
@inline _edge_term(p::L1Approx, x) = l1apx(x, p.epsilon)

@inline _edge_scale(::L2Squared) = 1//4
@inline _edge_scale(::L1Approx)  = 1//2

function eval_penalty(p::AbstractPenalty, vmod)
  penalty = zero(Float64)
  for v in vmod
    for (idx, k) in enumerate(v.neighbors)
      u = vmod[k]
      diff = zero(eltype(v.beta))
      @inbounds @simd for j in eachindex(v.beta)
        diff += _edge_term(p, v.beta[j] - u.beta[j])
      end
      penalty += _edge_scale(p) * v.weights[idx] * diff
    end
  end
  return penalty
end

@inline _surrogate_term(::L2Squared, b, g, bn) = abs2(b - g)
@inline function _surrogate_term(p::L1Approx, b, g, bn)
  eta = bn - g
  q = l1apx(eta, p.epsilon/2)
  return 1 / (2*q) * ((b - g)^2 - eta^2) + q
end

function eval_penalty_surrogate(p::AbstractPenalty, beta::AbstractVector, weights, gamma, betan)
  penalty = zero(Float64)
  for (idx, γ) in enumerate(eachcol(gamma))
    diff = zero(eltype(beta))
    @inbounds @simd for k in eachindex(beta)
      diff += _surrogate_term(p, beta[k], γ[k], betan[k])
    end
    penalty += weights[idx] * diff
  end
  return penalty
end

function eval_penalty_surrogate(penalty::AbstractPenalty, ::Real, weights, gamma, betan)
  eval_penalty_surrogate(penalty, betan, weights, gamma, betan)
end

function accumulate_penalty_derivs!(::L2Squared, grad, hess, v, gamma, lambda)
  beta, weights = v.beta, v.weights
  wsum = sum(weights)
  wlambda = 2 * lambda
  nvar = length(beta)
  if nvar > 1
    BLAS.gemv!('N', -wlambda, gamma, weights, true, grad)
    BLAS.axpy!(wlambda*wsum, beta, grad)
    @inbounds @simd for k in axes(hess, 2)
      hess[k,k] += wlambda*wsum
    end
  else
    grad[1] = grad[1] - wlambda*dot(gamma, weights) + wlambda*wsum*beta[1]
    hess[1] = hess[1] + wlambda*wsum
  end
end

function accumulate_penalty_derivs!(p::L1Approx, grad, hess, v, gamma, lambda)
  beta, weights = v.beta, v.weights
  epsilon = p.epsilon
  for k in eachindex(beta)
    c, d = zero(Float64), zero(Float64)
    for (idx, γ) in enumerate(eachcol(gamma))
      eta = beta[k] - γ[k]
      q = l1apx(eta, epsilon/2)
      c += weights[idx] / q
      d += eta * weights[idx] / q
    end
    grad[k] += lambda*d
    hess[k,k] += lambda*c
  end
end

function accumulate_penalty_terms!(::L2Squared, RHS, LHS, v, gamma, lambda)
  beta, weights = v.beta, v.weights
  wsum = sum(weights)
  wlambda = 2 * lambda
  nvar = length(beta)
  if nvar > 1
    BLAS.gemv!('N', wlambda, gamma, weights, true, RHS)
    @inbounds @simd for k in axes(LHS, 2)
      LHS[k,k] += wlambda*wsum
    end
  else
    RHS[1] = RHS[1] + wlambda*dot(gamma, weights)
    LHS[1] = LHS[1] + wlambda*wsum
  end
end

function accumulate_penalty_terms!(p::L1Approx, RHS, LHS, v, gamma, lambda)
  beta, weights = v.beta, v.weights
  epsilon = p.epsilon
  for k in eachindex(beta)
    c, d = zero(Float64), zero(Float64)
    for (idx, γ) in enumerate(eachcol(gamma))
      eta = beta[k] - γ[k]
      q = l1apx(eta, epsilon/2)
      c += weights[idx] / q
      d += γ[k] * weights[idx] / q
    end
    RHS[k] += lambda*d
    LHS[k,k] += lambda*c
  end
end

function update_empty_case!(::L2Squared, v, weights, caches)
  gamma = caches.gamma[v.index]
  mul!(v.beta_new, gamma, weights)
  sumw = sum(weights)
  @. v.beta_new = v.beta_new / sumw
  return v
end

function update_empty_case!(p::L1Approx, v, weights, caches)
  gamma = caches.gamma[v.index]
  epsilon = p.epsilon
  beta = v.beta
  for k in eachindex(beta)
    num, den = zero(Float64), zero(Float64)
    for (idx, γ) in enumerate(eachcol(gamma))
      eta = beta[k] - γ[k]
      q = l1apx(eta, epsilon/2)
      num += γ[k] * weights[idx] / q
      den += weights[idx] / q
    end
    v.beta_new[k] = num / den
  end
  return v
end
