struct VertexGLM{D <: UnivariateDistribution, L <: Link} <: AbstractVertexModel
  index::Int                  # vertex index, needed for consistency with triangulation
  part::Vector{UnitRange{Int}}# partition of indices into incident triangles
  triangles::Vector{Int}      # index set representing incident triangles
  neighbors::Vector{Int}      # index set representing neighboring vertices in penalty
  weights::Vector{Float64}    # penalty weights, w in ∑ w P(B)

  nobs::Int                   # number of incident observations
  nvar::Int                   # number of variables + intercept 
  family::D                   # distribution
  link::L                     # link function, g(μ) = η
  beta::Vector{Float64}       # coefficients, β
  beta_new::Vector{Float64}   # proposed update
  eta::Vector{Float64}        # linear predictor, η = xᵀβ + x_Nᵀβ_N
  mu::Vector{Float64}         # mean parameter vector, μ = g⁻¹(η)
  offset::Vector{Float64}     # contribution of shared coefficients, x_Nᵀβ_N
  dispersion::Float64         # inverse dispersion ϕ (global, internal)
end

# convenience accessors to hide implementation details
get_family(v::VertexGLM) = v.family
get_link(v::VertexGLM) = v.link
needs_dispersion(v::VertexGLM) = needs_dispersion(get_family(v))

get_family(model::SpatialVertexModel{V}) where V <: VertexGLM = get_family(first(model.vertex))
get_link(model::SpatialVertexModel{V}) where V <: VertexGLM = get_link(first(model.vertex))
needs_dispersion(model::SpatialVertexModel{V}) where V <: VertexGLM = needs_dispersion(first(model.vertex))

infer_vertex_type(::Type{VertexGLM}, ::D, ::L) where {D <: UnivariateDistribution, L <: Link} = VertexGLM{D,L}

function create_vertex(::Type{VertexGLM{D,L}}, index, part, triangles, neighbors, weights, nobs, nvar;
  family::D = Normal(),
  link::L   = IdentityLink(),
  ) where {D <: UnivariateDistribution, L <: Link}
  #
  beta = zeros(nvar)
  beta_new = similar(beta)
  eta = zeros(nobs)
  mu = zeros(nobs)
  offset = zeros(nobs)
  dispersion = 1.0
  return VertexGLM(
    index, part, triangles, neighbors, weights,
    nobs, nvar, family, link, beta, beta_new,
    eta, mu, offset, dispersion
  )
end
#
# CACHES
#
function build_caches(triobs::Vector{TriangleObs}, vertex::Vector{V}, ::AbstractPenalty, nvar, nchunks) where V <: VertexGLM
  nmax = maximum(T -> length(T.y), triobs)
  q = size(first(triobs).XN, 2)
  return (;
    # Store log-likelihoods and MM weights for each triangle
    logf = init_cache_logf(triobs),
    zwts = init_cache_logf(triobs),
    # matrix of local average coefficients in MM algorithm, Γ
    gamma = init_cache_gamma(vertex, nvar),
    # ∇L, ∇²L, Δ
    workspace = [(zeros(nvar), zeros(nvar, nvar), zeros(nvar)) for _ in 1:nchunks],
    # Δ for shared coefficients β_N
    workspace_N = (
      zeros(size(first(triobs).XN, 2)),
      [
        (
          zeros(q),       # ∇
          zeros(q, q),    # ∇²
          zeros(nmax, q), # W
          zeros(nmax),    # s
          zeros(nmax),    # u
        ) for _ in 1:nchunks
      ]
    ),
    # Moreau smoothing level ξ for the ALD family (ignored otherwise). Owned by this model,
    # mutated in place while annealing; the concrete Ref type keeps `caches` type-stable.
    xi = Ref{Float64}(1.0),
  )
end

"""
Recompute `v.offset = XN βN` for every vertex. Call after `model.beta_N` changes.
"""
function update_offsets!(model::SpatialVertexModel{<:VertexGLM})
  beta_N = model.beta_N
  for v in eachvertex(model)
    for (k, idxrange) in zip(v.triangles, v.part)
      mul!(view(v.offset, idxrange), model.triobs[k].XN, beta_N)
    end
  end
  return nothing
end

function update_caches!(model::SpatialVertexModel{<:VertexGLM}; nchunks::Int = Threads.nthreads())
  workitr = ChannelLike(eachindex(model.triobs))
  tforeach(1:nchunks; chunking = false) do _
    for t in workitr
      update_cache_logf!(model.caches, model.vertex, model.triobs, t)
    end
  end
  for v in eachvertex(model)
    update_cache_gamma!(model.caches.gamma, v, model.vertex)
  end
end

function update_caches_serial!(model::SpatialVertexModel{<:VertexGLM})
  for t in eachindex(model.triobs)
    update_cache_logf!(model.caches, model.vertex, model.triobs, t)
  end
  for v in eachvertex(model)
    update_cache_gamma!(model.caches.gamma, v, model.vertex)
  end
end
#
# SURROGATE
#
#
# Per-pair kernels, dispatched on family. Each (i, j) pair is observation i
# paired with component (vertex) j; `z` is z_ij at the anchor.
#
"""
    surrogate_logf(family, link, y, eta, mu_anchor, phi, xi)

Log-density term used in the surrogate for one pair at linear predictor `eta`.
`mu_anchor` is the mean at the anchor; only the smoothed ALD kernel uses it (and `xi`).
"""
function surrogate_logf(family, link, y, eta, mu_anchor, phi, xi)
  mu = meanfun(link, eta)
  return GLMUtilities.loglik(family, link, y, eta, mu, phi, xi)
end

function _eval_loss_surrogate_(etafun::F, v::VertexGLM, triobs, caches) where F
  family, link, phi, xi = v.family, v.link, v.dispersion, caches.xi[]
  logl = foldl_mixtures(0.0, v, triobs, caches) do acc, T, i, idx, z
    eta = etafun(T, i, idx)
    acc + z * surrogate_logf(family, link, T.y[i], eta, v.mu[idx], phi, xi)
  end
  return -logl
end

# Surrogate in βⱼ, with β_N fixed (enters through v.offset)
function eval_loss_surrogate(beta, v, triobs, caches)
  _eval_loss_surrogate_(v, triobs, caches) do T, i, idx
    _dot_(view(T.X, i, :), beta) + v.offset[idx] # etafun
  end
end

# Surrogate in β_N, with βⱼ fixed at the anchor
function eval_loss_surrogate_shared(beta_N, v, triobs, caches)
  _eval_loss_surrogate_(v, triobs, caches) do T, i, idx
    v.eta[idx] - v.offset[idx] + _dot_(view(T.XN, i, :), beta_N)   # xᵀβⱼ is fixed here; reuse it
  end
end
#
# UPDATES
#
function irls_pair(family::UnivariateDistribution, link::Link, y, eta, mu, xi)
  if cancancel(family, link)
    # canonical link: dμ/dη = V(μ), so d = V(μ) and d·r = y − μ
    return varfun(family, mu), y - mu
  else
    dμdη = meanderiv(link, eta)
    V = varfun(family, mu)
    return abs2(dμdη) / V, dμdη * (y - mu) / V   # d, d·r
  end
end

function accumulate_irls!(row::R, ∇, H, v::VertexGLM, triobs, caches) where R
  family, link, phi, xi = v.family, v.link, v.dispersion, caches.xi[]
  foreach_mixture(v, triobs, caches) do T, i, idx, z
    d, dr = irls_pair(family, link, T.y[i], v.eta[idx], v.mu[idx], xi)
    rank1_update!(∇, H, row(T, i), -z * dr * phi, z * d * phi)
  end
  return nothing
end

function accumulate_shared_derivs!(∇, H, W, s, u, vertex, triobs::Vector{TriangleObs}, caches, t)
  T, xi = triobs[t], caches.xi[]
  y, XN, zwts = T.y, T.XN, caches.zwts[T.triangle]
  n = length(y)
  W, s, u = view(W, 1:n, :), view(s, 1:n), view(u, 1:n)
  fill!(s, 0); fill!(u, 0)

  # Combine the IRLS weights of the triangle's three vertices
  for (k, j) in enumerate(T.triangle)
    v = vertex[j]
    idx = v.part[findfirst(==(t), v.triangles)]
    η, μ = view(v.eta, idx), view(v.mu, idx)
    family, link, φ = get_family(v), get_link(v), v.dispersion
    @inbounds for i in eachindex(y)
      z = zwts[k, i]
      iszero(z) && continue
      d, dr = irls_pair(family, link, y[i], η[i], μ[i], xi)
      s[i] += z * d * φ
      u[i] += z * dr * φ
    end
  end
  @. s = sqrt(s)

  mul!(∇, XN', u, -1.0, 1.0)              # ∇ -= XNᵀ u
  @. W = s * XN
  BLAS.syrk!('U', 'T', 1.0, W, 1.0, H)    # H += WᵀW (upper triangle)
  return nothing
end

function mm_update_coef!(
    penalty::AbstractPenalty,
    g::CoefficientSurrogate,
    v::VertexGLM,
    triobs::Vector{TriangleObs},
    workspace,
    caches
  )
  # Setup local variables to match notation
  Γ = caches.gamma[v.index]
  ∇L, ∇²L, Δ = workspace
  do_linesearch = needs_linesearch(get_family(v), get_link(v))

  fill!(∇L, 0); fill!(∇²L, 0)
  accumulate_irls!(∇L, ∇²L, v, triobs, caches) do T, i
    view(T.X, i, :)
  end
  accumulate_penalty_derivs!(penalty, ∇L, ∇²L, v, Γ, g.opt.lambda)
  solve_spd!(Δ, ∇²L, ∇L)
  dec = _dot_(∇L, Δ) / 2
  t = mm_step!(g, v.beta_new, v.beta, Δ, dec, g.opt.backtrack, do_linesearch)

  return t, dec
end

"""
Vertex `v`'s contribution `(∑ zᵢⱼ, ∑ zᵢⱼ Dᵢⱼ)` to the dispersion update, with
`Dᵢⱼ = deviance(family, yᵢ, μᵢⱼ, ξ)` at the anchor. `update_dispersion!` reduces
the sums across vertices as `2 κ * a / b`, where κ is the dispersion exponent.
"""
function local_deviance(v::VertexGLM, triobs::Vector{TriangleObs}, caches)
  family, mu, xi = get_family(v), v.mu, caches.xi[]
  foldl_mixtures((0.0, 0.0), v, triobs, caches) do (n, dev), T, i, idx, z
    n_new = n + z
    dev_new = dev + z * GLMUtilities.deviance(family, T.y[i], mu[idx], xi)
    return (n_new, dev_new)
  end
end
#
# ESTIMATION
#
"""
    fitmodel(VertexGLM, y, X, S, tri; family, link, lambda, XN, penalty, maxiter, tol, kwargs...)

Fit a spatial mixture of GLMs to responses `y` with spatial covariates `X` (n × p) at
locations `S` (2 × n) over the triangulation `tri`. Covariates in `XN` (n × q), if any, have
coefficients shared across the whole domain.

Returns a named tuple `(; iterations, model, negloglik, converged)`: the number of iterations,
the fitted model, its negative log-likelihood (without the penalty) and whether the fit
converged. The fit stops when no single update is predicted to lower the penalized objective
by more than `tol`, or after `maxiter` iterations.

For `family = ALD(τ)` the pinball loss is smoothed during fitting, starting at
`smooth_max` and decreasing to `smooth_min` over `smooth_itr` iterations, both
relative to the current scale estimate.

Set `optimizer=:lbfgs` to use L-BFGS, with `update=:joint` (default) or
`:block`. The default evaluator `:auto` selects a specialized family-link
kernel when available. Use `:generic` or `:specialized` to select it explicitly.
The default preconditioner is `:jacobi_empirical_fisher`. Alternatives are
`:jacobi_mm` and, for binary logit models, `:jacobi_expected_fisher`.
L-BFGS uses a gradient infinity-norm tolerance and fixes ALD smoothing.
Set `fixed_smoothing` to choose that level explicitly and to run the original
MM steps with the same stopping rule.
"""
function fitmodel(::Type{VertexGLM}, yfull, Xfull, Sfull, tri;
    XN = zeros(eltype(Xfull), size(Xfull, 1), 0),
    family::D = Normal(),
    link::L = IdentityLink(),
    maxiter::Int = 100,
    backtrack::Int = 5,
    tol::Real = 1e-3,
    lambda::Real = 1.0,
    optimizer::Symbol = :mm,
    update::Symbol = :joint,
    evaluator::Symbol = :auto,
    preconditioner::Symbol = :jacobi_empirical_fisher,
    fixed_smoothing::Union{Nothing,Real} = nothing,
    smooth_max::Real = 10.0,   # ALD only
    smooth_min::Real = 0.1,    # ALD only
    smooth_itr::Real = 20,     # ALD only
    smooth_rtol::Real = 0.1,   # ALD only
    nchunks::Int = Threads.nthreads(),
    verbose::Bool = false,
    kwargs...
  ) where {D <: UnivariateDistribution, L <: Link}
  haskey(kwargs, :method) && throw(ArgumentError("Use optimizer and update in place of method"))
  haskey(kwargs, :backend) && throw(ArgumentError("Use evaluator in place of backend"))
  check_family_link(family, link)
  VT = infer_vertex_type(VertexGLM, family, link)
  model = create_model(VT, yfull, Xfull, Sfull, tri; XN, nchunks, family, link, kwargs...)
  initialize!(model)

  opt = (; lambda, backtrack, verbose, smooth_max, smooth_min, smooth_itr, smooth_rtol)
  if optimizer !== :mm || !isnothing(fixed_smoothing)
    iter, model, nlogl = fit_optional_coefficients!(model,fixed_smoothing,opt,maxiter,tol,nchunks;
      optimizer,update,evaluator,preconditioner)
  else
    iter, model, nlogl = _fitmodel_loop_(model, maxiter, tol, nchunks, opt)
  end
  model.state.converged || @warn "The fit did not converge in $(maxiter) iterations." tol
  model.state.lsfailure > 0 && @warn "The line search failed $(model.state.lsfailure) times; those updates were skipped." backtrack
  return (; iterations = iter, model, negloglik = nlogl, converged = model.state.converged)
end

function _fitmodel_loop_(model::SpatialVertexModel{V}, maxiter, tol, nchunks, opt) where V <: VertexGLM
  # unpacking + convenient definitions
  length(model.caches.workspace) == nchunks || 
    throw(ArgumentError("Model workspace size does not match `nchunks`. Something has gone wrong."))
  lambda, verbose = opt.lambda, opt.verbose
  update_phi = needs_dispersion(get_family(model))
  f = model

  # ALD: objective is the Moreau-smoothed likelihood at the current level ξ.
  # ξ is fixed within an iteration and may change between iterations.
  # Other families never change ξ so that init_smoothing() and update_smoothing
  # do nothing.
  seed_dispersion!(model, nchunks)
  init_smoothing!(model, opt)
  update_caches!(model; nchunks)

  # Main loop
  nlogl = f(lambda; nchunks)
  nlogl_prev = zero(nlogl)
  iter = 0
  converged = false
  nfail = 0
  dmax = Inf

  while iter < maxiter && !converged
    iter += 1

    # Visit each vertex once to update local regression coefficients
    nfail_iter, dmax = update_coefficients!(model, nchunks, opt)

    # Re-anchor then update shared coefficients with every βⱼ fixed
    if has_shared(model)
      update_caches!(model; nchunks)
      nfail_N, dec_N = update_shared_coefficients!(model, nchunks, opt)
      nfail_iter += nfail_N
      dmax = max(dmax, dec_N)
    end

    # Visit each vertex once to update auxiliary parameters
    update_phi && update_caches!(model; nchunks)
    update_phi && update_dispersion!(model, nchunks)

    # Synchronize algorithm state and evaluate current model
    update_caches!(model; nchunks)
    nlogl_prev = nlogl
    nlogl = f(lambda; nchunks)
    verbose && @show iter, nlogl, nlogl_prev - nlogl, dmax, nfail_iter
    @assert is_approx_decrease(nlogl, nlogl_prev, sqrt(eps()))
    # No single update is predicted to lower the objective by more than tol
    converged = dmax <= tol
    nfail += nfail_iter

    # A new smoothing level defines a new objective.
    if update_smoothing!(model, opt, iter)
      update_caches!(model; nchunks)
      nlogl = f(lambda; nchunks)
      converged = false
    end
  end

  # Report the negative log-likelihood without penalty (exact pinball for ALD)
  nlogl = eval_negloglik(model; nchunks)

  # Reflect updated state in model
  model = Accessors.@set model.state = FittedState(true, converged, lambda, nfail, dmax)

  return iter, model, nlogl
end
#
# COEFFICIENTS
#
"""
    coefficients(m::SpatialVertexModel, s; kwargs...)

Retrieve the interpolated coefficient estimate `β(s)`. All `kwargs`
are passed to `locate()` for identifying the enclosing triangle.
"""
function coefficients(m::SpatialVertexModel, s; kwargs...)
  alpha = zeros(3)
  j, k, l = locate_barycentric!(alpha, zeros(2, 3), m.mesh, s; kwargs...)
  return alpha[1] * m.vertex[j].beta +
    alpha[2] * m.vertex[k].beta +
    alpha[3] * m.vertex[l].beta
end
#
# PREDICTION
#
"""
    assemble_mixture(x, s, model; XN)

The fitted three-component mixture at location `s` with covariates `x`, and `XN` for the
shared coefficients if the model has any.
"""
function assemble_mixture(x, s, m::SpatialVertexModel; XN = zeros(0))
  return _assemble_mixture_(x, s, m, mixture_buffers(m), dot(XN, m.beta_N))
end

# Buffers for `_assemble_mixture_`: components, barycentric weights, vertex locations
function mixture_buffers(m::SpatialVertexModel)
  T = typeof(create_component(get_family(m), get_link(m), 0.0, 1.0))
  return (Vector{T}(undef, 3), zeros(3), zeros(2, 3))
end

# `offset` is the shared contribution x_Nᵀβ_N, if any. The result aliases `buffers`.
function _assemble_mixture_(x, s, m::SpatialVertexModel, buffers, offset = 0.0)
  prob, alpha, V = buffers
  for (i, t) in enumerate(locate_barycentric!(alpha, V, m.mesh, s))
    v = m.vertex[t]
    prob[i] = create_component(v.family, v.link, dot(x, v.beta) + offset, user_dispersion(v))
  end
  return MixtureModel(prob, alpha)
end

"""
    predict(model, X, S; XN, kind = :mean)

Predicted response for row `i` of `X` at location `S[:, i]`.
  
- With `kind = :mean` this is the mixture mean.
- With `kind = :mode` this is the mixture mode. Only available for `Normal`.
- `XN` holds the covariates for the shared coefficients, if the model has any.
"""
function predict(m::SpatialVertexModel, X, S; XN = zeros(eltype(X), size(X, 1), 0), kind = :mean)
  yhat = zeros(size(X, 1))
  buffers = mixture_buffers(m)
  predict!(yhat, m, X, S, buffers; XN, kind)
end

function predict!(yhat, m::SpatialVertexModel, X, S, buffers; XN = zeros(eltype(X), size(X, 1), 0), kind = :mean)
  kind in (:mean, :mode) || throw(ArgumentError("kind must be :mean or :mode, got $(repr(kind))."))
  check_XN(m, XN)
  @views for i in axes(X, 1)
    s = S[:, i]
    x = X[i, :]
    h = _assemble_mixture_(x, s, m, buffers, dot(XN[i, :], m.beta_N))
    
    yhat[i] = if kind == :mean
      mean(h)
    elseif kind == :mode
      _search_mode_(h)
    end
  end
  return yhat
end

function _search_mode_(h)
  # Initialize the predicted value using the weighted mean.
  y = mean(h)

  # Use an MM algorithm to search for a mode
  mu = [mean(d) for d in components(h)]
  logf = Distributions.logpdf.(components(h), y)
  logh = Distributions.logpdf(h, y)
  logh_prev = logh*10
  while abs(logh - logh_prev) > 1e-6 * (1 + abs(logh_prev))
    logh_prev = logh
    y = __mm_update_mode__(component_type(h), Distributions.probs(h), mu, logf)
    logf .= Distributions.logpdf.(components(h), y)
    logh = Distributions.logpdf(h, y)
  end

  return y
end

function __mm_update_mode__(::Type{Normal{T}}, alpha, mu, logf) where T <: Real
  num = den = zero(first(mu))
  for k in 1:3
    weight = stable_convex_weight(k, alpha, logf)
    num += weight * mu[k]
    den += weight # should be 1?
  end
  @assert den ≈ one(den)
  return num / den
end

# function __mm_update_mode__(::Union{Binomial,Bernoulli}, alpha, mu, logf)
#   a = b = zero(first(mu))
#   for k in 1:3
#     weight = stable_eval_mm_weight(k, alpha, logf)
#     a += weight * log(mu[k])
#     b += weight * log1p(-mu[k])
#   end
#   return a > b ? zero
# end

# function __mm_update_mode__(::Poisson, alpha, mu, logf)

# end

function average_response(m::SpatialVertexModel, s, X, XN; yhat = zeros(size(X, 1)), offset = zeros(size(X, 1)))
  check_XN(m, XN)
  alpha = zeros(3)
  vertex = map(t -> m.vertex[t], locate_barycentric!(alpha, zeros(2, 3), m.mesh, s))
  mul!(offset, XN, m.beta_N)
  mu = zeros(3)
  for (i, v) in enumerate(vertex)
    copyto!(yhat, offset)
    mul!(yhat, X, v.beta, 1.0, 1.0)   # yhat holds η here
    disp = user_dispersion(v)
    mu[i] = mean(eta -> mean(create_component(v.family, v.link, eta, disp)), yhat)
  end
  return alpha[1] * mu[1] +
  alpha[2] * mu[2] +
  alpha[3] * mu[3]
end
#
# DIAGNOSTICS
#
"""
    pit_residuals(model, y, X, S; XN, rng = default_rng())

PIT residuals on the standard normal scale: `Φ⁻¹(u)`, where `u` is the fitted
mixture CDF at `y[i]`.

For discrete families, `u` is randomized uniformly over the jump at `y[i]`,
with `u = (1 - V) F(y[i] - 1) + V F(y[i])` and `V ~ U(0, 1)`. Residuals are
exactly standard normal under the model.
"""
function pit_residuals(m::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    rng::AbstractRNG = default_rng()
  )
  #
  res = zeros(size(X, 1))
  buffers = mixture_buffers(m)
  pit_residuals!(res, m, y, X, S, buffers; XN, rng)
end

function pit_residuals!(res, m::SpatialVertexModel, y, X, S, buffers;
    XN = zeros(eltype(X), size(X, 1), 0),
    rng::AbstractRNG = default_rng()
  )
  #
  check_XN(m, XN)
  is_discrete = get_family(m) isa Distributions.DiscreteUnivariateDistribution
  @views for i in axes(X, 1)
    h  = _assemble_mixture_(
      X[i, :], S[:, i], m, buffers, dot(XN[i, :], m.beta_N)
    )
    yi = y[i]
    alpha = ntuple(k -> h.prior.p[k], Val(3))
    logF  = ntuple(k -> Distributions.logcdf(h.components[k], yi), Val(3))
    logS  = ntuple(k -> Distributions.logccdf(h.components[k], yi), Val(3))
    logL = weighted_logsumexp(alpha, logF)   # log P(Y ≤ yᵢ)
    logU = weighted_logsumexp(alpha, logS)   # log P(Y > yᵢ)
    if is_discrete
      # log P(Y ≤ yᵢ - 1) and log P(Y > yᵢ - 1) bound the jump at yᵢ
      logL0 = weighted_logsumexp(alpha,
        ntuple(k -> Distributions.logcdf(h.components[k], yi - 1), Val(3)))
      logU0 = weighted_logsumexp(alpha,
        ntuple(k -> Distributions.logccdf(h.components[k], yi - 1), Val(3)))
      V = rand(rng)
      logL = weighted_logsumexp((1 - V, V), (logL0, logL))   # log u
      logU = weighted_logsumexp((1 - V, V), (logU0, logU))   # log(1 - u)
    end
    if logL < logU
      res[i] = Distributions.invlogcdf(Normal(), logL)
    else
      res[i] = Distributions.invlogccdf(Normal(), logU)
    end
  end
  return res
end
