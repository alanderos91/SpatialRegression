#
# HELPER FUNCTIONS
#
function prox_pinball(r, tau, mu)
  if r >= mu*tau
    r - mu*tau
  elseif -mu*(1-tau) < r < mu*tau
    zero(r)
  else # r <= -mu*(1-tau)
    r + mu*(1-tau)
  end
end

function moreau_pinball(r, tau, mu)
  if r >= mu*tau
    tau*r - 1//2*mu*abs2(tau)
  elseif r <= -mu * (1-tau)
    -(1-tau)*r - 1//2*mu*abs2(1-tau)
  else
    1//2 * inv(mu) * abs2(r)
  end
end

"""
    ald_majorizer_weight(r_anchor, tau, xi)

Curvature `w` of the quadratic majorizer of the Moreau-smoothed pinball loss at
the anchor residual.

`a = 2τ - 1`
`c = aξ/2`
`Mξ(r) = (a/2) r + H(r - c) + const`,

where `H` is a Huber function with threshold `ξ/2`.
Thus, `H(s) ≤ H(sₜ) + (w/2)(s² - sₜ²)` with `w = min(1/ξ, 1/(2|sₜ|))`
This is tight at `sₜ = rₜ - c`.
"""
@inline function ald_majorizer_weight(r_anchor, tau, xi)
  s = r_anchor - (2tau - 1) * xi / 2
  # s == 0 gives min(1/ξ, Inf) = 1/ξ
  return min(inv(xi), inv(2 * abs(s)))
end
#
# MOREAU REGULARIZATION
#
@inline function cache_logf(family::ALD, link, y, eta, mu, phi, xi)
  τ = family.τ
  return log(τ * (1 - τ)) + log(phi) - moreau_pinball(y - mu, τ, xi)*phi
end

"""
Majorizer of the Moreau-smoothed pinball loss at the anchor residual `rₜ = y - μₜ`:
`Mξ(rₜ) + (a/2)(r - rₜ) + (w/2)((r - c)² - (rₜ - c)²)`; see `ald_majorizer_weight`.
"""
function surrogate_logf(family::ALD, link, y, eta, mu_anchor, phi, xi)
  tau = family.τ
  a = 2tau - 1
  c = a * xi / 2
  rt = y - mu_anchor
  w = ald_majorizer_weight(rt, tau, xi)
  r = y - meanfun(link, eta)
  M = moreau_pinball(rt, tau, xi) + a / 2 * (r - rt) + w / 2 * (abs2(r - c) - abs2(rt - c))
  return -phi * M + log(tau * (1 - tau)) + log(phi)
end

function irls_pair(family::ALD, link, y, eta, mu, zweight, xi)
  tau = family.τ
  a = 2tau - 1
  c = a * xi / 2
  w = ald_majorizer_weight(y - mu, tau, xi)
  dμdη = meanderiv(link, eta) # = 1.0
  # The majorizer is minimized at y - μ = c - a/(2w).
  # The working residual is the distance to it.
  r = (y - mu - c + a / (2w)) / dμdη
  d = zweight * dμdη * w
  return d, r
end

@inline pair_deviance(family::ALD, y, mu, xi) = moreau_pinball(y - mu, family.τ, xi)

check_family_link(::ALD, link) = link isa IdentityLink ||
  throw(ArgumentError("The ALD family supports only the identity link; got $(link)."))

"""
Seed the scale σ̂ from the exact pinball loss at the current coefficients, then start the
smoothing schedule at `smooth_max * σ̂`.
"""
function init_smoothing!(model::SpatialVertexModel{<:VertexGLM{<:ALD}}, opt)
  xi = model.caches.xi
  xi[] = 0.0                                   # Moreau envelope at ξ = 0 is the pinball loss
  update_caches!(model; nchunks = opt.nchunks)
  update_dispersion!(model, opt, opt.nchunks)  # σ̂ = Σ z ρ_τ(r) / Σ z
  xi[] = opt.smooth_max * user_dispersion(first(model.vertex))
  return nothing
end

"""
Set ξ = level(iter) * σ̂. Returns `true` if ξ changed. At the floor ξ only follows σ̂ when it
has drifted by more than `smooth_rtol`, so the loop can converge at a fixed objective.
"""
function update_smoothing!(model::SpatialVertexModel{<:VertexGLM{<:ALD}}, opt, iter)
  xi = model.caches.xi
  level = smoothing_schedule(iter, opt.smooth_max, opt.smooth_min, opt.smooth_itr)
  xi_next = level * user_dispersion(first(model.vertex))
  at_floor = iter >= opt.smooth_itr
  if at_floor && abs(xi_next - xi[]) <= opt.smooth_rtol * xi[]
    return false
  end
  xi[] = xi_next
  return true
end

# Exact (unsmoothed pinball) negative log-likelihood
report_negloglik(model::SpatialVertexModel{<:VertexGLM{<:ALD}}, nchunks) = eval_negloglik(model; nchunks)

"""
    fitqreg(VertexGLM, y, X, S, tri; quantile = 0.5, kwargs...)

Quantile regression: `fitmodel` with `family = ALD(quantile)` and the identity link.
"""
function fitqreg(::Type{VertexGLM}, yfull, Xfull, Sfull, tri;
    quantile::Real = 0.5,
    kwargs...
  )
  #
  fitmodel(VertexGLM, yfull, Xfull, Sfull, tri;
    family = ALD(quantile),
    link = IdentityLink(),
    kwargs...
  )
end

"""
Smoothing level after `iter` completed iterations: geometric decay from
`smooth_max` to `smooth_min` over `smooth_itr` iterations, then constant.
"""
function smoothing_schedule(iter, smooth_max, smooth_min, smooth_itr)
  iter >= smooth_itr && return Float64(smooth_min)
  return Float64(smooth_max * (smooth_min / smooth_max) ^ (iter / smooth_itr))
end
#
# CROSS VALIDATION
#
function cv(::Type{VertexGLM{ALD}}, yfull, Xfull, Sfull, tri;
    quantile::Real = 0.5,
    kwargs...
  )
  #
  cv(VertexGLM, yfull, Xfull, Sfull, tri;
    family = ALD(quantile),
    link = IdentityLink(),
    kwargs...
  )
end
