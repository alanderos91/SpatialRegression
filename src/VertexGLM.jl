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
  d::Vector{Float64}          # IRLS weights, determined by GLM + mixture coefficients
  beta::Vector{Float64}       # coefficients, β
  beta_new::Vector{Float64}   # proposed update
  eta::Vector{Float64}        # linear predictor, η = xᵀβ + x_Nᵀβ_N
  mu::Vector{Float64}         # mean parameter vector, μ = g⁻¹(η)
  offset::Vector{Float64}     # contribution of shared coefficients, x_Nᵀβ_N
  workres::Vector{Float64}    # working residuals, (y - μ) g'(μ)
  dispersion::Float64         # inverse dispersion ϕ (internal)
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
  d = zeros(nobs)
  beta = zeros(nvar)
  beta_new = similar(beta)
  eta = zeros(nobs)
  mu = zeros(nobs)
  offset = zeros(nobs)
  workres = zeros(nobs)
  dispersion = 1.0
  return VertexGLM(
    index, part, triangles, neighbors, weights,
    nobs, nvar, family, link, d, beta, beta_new,
    eta, mu, offset, workres, dispersion
  )
end
#
# CACHES
#
function build_caches(triobs::Vector{TriangleObs}, vertex::Vector{V}, ::AbstractPenalty, nvar, nchunks) where V <: VertexGLM
  return (;
    # Store log-likelihood values for each triangle
    logf = init_cache_logf(triobs),
    # matrix of local average coefficients in MM algorithm, Γ
    gamma = init_cache_gamma(vertex, nvar),
    # ∇L, ∇²L, Δ
    workspace = [(zeros(nvar), zeros(nvar, nvar), zeros(nvar)) for _ in 1:nchunks],
    # Δ for shared coefficients β_N
    workspace_N = zeros(size(first(triobs).XN, 2)),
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
  workitr = ChannelLike(eachvertex(model))
  @safe_blas begin
    tforeach(1:nchunks; chunking = false) do _
      for v in workitr
        update_cache_logf!(model.caches, v, model.triobs)
        update_cache_gamma!(model.caches.gamma, v, model.vertex)
      end
    end
  end nchunks=nchunks
end

function update_caches_serial!(model::SpatialVertexModel{<:VertexGLM})
  for v in eachvertex(model)
    update_cache_logf!(model.caches, v, model.triobs)
    update_cache_gamma!(model.caches.gamma, v, model.vertex)
  end
end
#
# SURROGATE
#
#
# Per-pair kernels, dispatched on family. Each (i, j) pair is observation i
# paired with component (vertex) j; `zweight` is z_ij at the anchor.
#

"""
    irls_pair(family, link, y, eta, mu, zweight, xi) -> (d, r)

IRLS weight `d` (including `zweight`) and working residual `r` for one pair, evaluated
at the anchor `(eta, mu)`. The gradient of the surrogate w.r.t. η is `-d * r * dispfun(family, φ)`.
`xi` is only used by the smoothed ALD kernel.
"""
function irls_pair(family, link, y, eta, mu, zweight, xi)
  dμdη = meanderiv(link, eta)
  r = (y - mu) / dμdη
  d = zweight * stable_irls_weight(family, link, eta, mu, dμdη)
  return d, r
end

"""
    surrogate_logf(family, link, y, eta, mu_anchor, phi, xi)

Log-density term used in the surrogate for one pair at linear predictor `eta`.
`mu_anchor` is the mean at the anchor; only the smoothed ALD kernel uses it (and `xi`).
"""
function surrogate_logf(family, link, y, eta, mu_anchor, phi, xi)
  mu = meanfun(link, eta)
  return GLMUtilities.logpdf(y, mu, phi, eta, family, link)
end

# z * log f + z * (log α - log z), dropping pairs with negligible weight
surrogate_term(zweight, alpha_t, logf) = zweight < eps() ? zero(zweight) : zweight * logf + zweight * (log(alpha_t) + log(inv(zweight)))

_dot_(x, beta) = length(beta) > 1 ? dot(x, beta) : x[1]*beta[1]

"""
Evaluate `-∑ᵢ zᵢⱼ log f(yᵢ | ηᵢⱼ) + const` over observations incident to vertex `v`,
where `etafun(T, i, idx)` returns ηᵢⱼ for row `i` of triangle `T` (vertex-local index `idx`).
"""
function _eval_loss_surrogate_(etafun::F, v::VertexGLM, triobs::Vector{TriangleObs}, caches, xi) where F
  cache = caches.logf
  logl = zero(Float64)
  phi = v.dispersion
  j, family, link = v.index, v.family, v.link
  for ((triidx, T), idxrange) in zip(eachtriobs(triobs, v), v.part)
    t = get_triangle_vertices(T, j)
    Fₜ = cache[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      alpha = @get_triple T.A i
      logf = @get_triple Fₜ i

      # Evaluate log-likelihood term at the candidate point
      eta = etafun(T, i, idx)
      logfⱼ = surrogate_logf(family, link, T.y[i], eta, v.mu[idx], phi, xi)

      # Evaluate terms dependent on the anchor point
      zweight = stable_convex_weight(t, alpha, logf, pivot(alpha, logf))
      logl += surrogate_term(zweight, alpha[t], logfⱼ)
    end
  end
  return -logl
end

# Surrogate in βⱼ, with β_N fixed (enters through v.offset)
function eval_loss_surrogate(beta::Vector, v::VertexGLM, triobs::Vector{TriangleObs}, caches, xi)
  _eval_loss_surrogate_(v, triobs, caches, xi) do T, i, idx
    _dot_(view(T.X, i, :), beta) + v.offset[idx]
  end
end

# Surrogate in β_N, with βⱼ fixed at the anchor
function eval_loss_surrogate_shared(beta_N::Vector, v::VertexGLM, triobs::Vector{TriangleObs}, caches, xi)
  _eval_loss_surrogate_(v, triobs, caches, xi) do T, i, idx
    _dot_(view(T.X, i, :), v.beta) + dot(view(T.XN, i, :), beta_N)
  end
end
#
# UPDATES
#
function _global_linpred!(eta, T::TriangleObs, theta, p)
  # η = X θ[1:p] + XN θ[p+1:end] for the rows of one triangle
  mul!(eta, T.X, view(theta, 1:p))
  mul!(eta, T.XN, view(theta, p+1:length(theta)), true, true)
  return eta
end

"""
Negative log-likelihood of a single GLM with dispersion 1.
"""
struct GlobalGLMObjective{D,L}
  triobs::Vector{TriangleObs}
  family::D
  link::L
  p::Int
  eta::Vector{Float64}   # buffer, length = largest triangle
end

function (f::GlobalGLMObjective)(theta)
  nll = zero(Float64)
  for T in f.triobs
    eta = _global_linpred!(view(f.eta, eachindex(T.y)), T, theta, f.p)
    for (i, y) in enumerate(T.y)
      mu = meanfun(f.link, eta[i])
      nll -= GLMUtilities.logpdf(y, mu, one(Float64), eta[i], f.family, f.link)
    end
  end
  return nll
end

"""
    global_glm_coefficients(triobs, family, link; maxiter = 50, tol = 1e-8, backtrack = 10)

Fit one GLM of `y` on `[X XN]` across all triangles by Fisher scoring.
Streams over `triobs` to avoid data duplication. Returns `(beta, beta_N)`.
"""
function global_glm_coefficients(triobs::Vector{TriangleObs}, family, link;
  maxiter::Int = 50,
  tol::Real = 1e-8,
  backtrack::Int = 10,
  )
  #
  p, q = size(first(triobs).X, 2), size(first(triobs).XN, 2)
  m = p + q
  theta, theta_new = zeros(m), zeros(m)
  ∇, H, Δ, xt = zeros(m), zeros(m, m), zeros(m), zeros(m)
  f = GlobalGLMObjective(triobs, family, link, p, zeros(maximum(T -> length(T.y), triobs)))

  nll = f(theta)
  converged = false
  for _ in 1:maxiter
    fill!(∇, 0); fill!(H, 0)
    for T in triobs
      eta = _global_linpred!(view(f.eta, eachindex(T.y)), T, theta, p)
      for (i, y) in enumerate(T.y)
        mu = meanfun(link, eta[i])
        d, r = irls_pair(family, link, y, eta[i], mu, one(Float64), one(Float64))
        copyto!(xt, 1, view(T.X, i, :), 1, p)
        copyto!(xt, p+1, view(T.XN, i, :), 1, q)
        BLAS.axpy!(-d*r, xt, ∇)        # gradient of the negative log-likelihood
        BLAS.syr!('U', d, xt, H)       # Fisher information (upper triangle)
      end
    end
    C = cholesky!(Symmetric(H, :U); check = false)
    issuccess(C) || throw(ArgumentError(
      "Could not fit the starting GLM: its information matrix is singular. " *
      "Check X and XN for collinear columns, or, for Bernoulli, for separated data."))
    ldiv!(Δ, C, ∇)
    t = linesearch!(f, theta_new, theta, Δ, backtrack)
    iszero(t) && break                  # no decrease along the scoring direction
    nll_new = f(theta_new)
    copyto!(theta, theta_new)
    converged = abs(nll - nll_new) <= tol * (1 + abs(nll))
    nll = nll_new
    converged && break
  end
  converged || @warn "Global GLM initialization did not converge; continuing from the last iterate."
  return theta[1:p], theta[p+1:end]
end

function mm_update_coef!(penalty::AbstractPenalty, g::CoefficientSurrogate, v::VertexGLM, triobs::Vector{TriangleObs}, workspace, caches)
  # Setup local variables to match notation
  family = v.family
  link = v.link
  Γ = caches.gamma[v.index]
  d = v.d
  r = v.workres
  η = v.eta
  μ = v.mu
  w = v.weights
  ∇L, ∇²L, Δ = workspace

  fill!(∇L, 0); fill!(∇²L, 0)
  itr = zip(eachtriobs(triobs, v), v.part)
  phi = v.dispersion
  xi = caches.xi[]

  # Update the coefficients using IRWLS
  for ((triidx, T), idxrange) in itr
    y, X, A, t = T.y, T.X, T.A, get_triangle_vertices(T, v.index)
    F = caches.logf[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      x = view(X, i, :)
      alpha = @get_triple A i
      logf = @get_triple F i
      zweight = stable_convex_weight(t, alpha, logf, pivot(alpha, logf))
      d[idx], r[idx] = irls_pair(family, link, y[i], η[idx], μ[idx], zweight, xi)
      if iszero(zweight)
          d[idx] = one(zweight)
          r[idx] = zero(zweight)
      end

      # Evaluate gradient + Hessian
      if v.nvar > 1
        BLAS.axpy!(-d[idx]*r[idx] * dispfun(family, phi), x, ∇L)
        BLAS.syr!('U', d[idx] * dispfun(family, phi), x, ∇²L)
      else
        ∇L[1] = ∇L[1] - d[idx]*r[idx] * dispfun(family, phi) * x[1]
        ∇²L[1] = ∇²L[1] + d[idx] * dispfun(family, phi) * x[1]*x[1]
      end
    end
  end
  accumulate_penalty_derivs!(penalty, ∇L, ∇²L, v, Γ, g.opt.lambda)
  if v.nvar > 1
    H = Symmetric(∇²L, :U)
    ldiv!(Δ, cholesky!(H), ∇L)
  else
    Δ[1] = ∇L[1] / ∇²L[1]
  end
  dec = dot(∇L, Δ) / 2   # Newton decrement: decrease of the local surrogate predicted by the full step
  t = linesearch!(g, v.beta_new, v.beta, Δ, g.opt.backtrack)
  return v, t, dec
end

"""
Add vertex `v`'s contribution to the gradient `∇` and (upper triangle of) Fisher information `H`
of the shared-coefficient surrogate, evaluated at the anchor stored in `v.eta`, `v.mu`, and `caches`.

Unlike `mm_update_coef!`, pairs with zero weight contribute nothing (no `d = 1` substitution).
"""
function accumulate_shared_derivs!(∇, H, v::VertexGLM, triobs::Vector{TriangleObs}, caches, xi)
  family, link = v.family, v.link
  c = dispfun(family, v.dispersion)
  for ((triidx, T), idxrange) in zip(eachtriobs(triobs, v), v.part)
    t = get_triangle_vertices(T, v.index)
    F = caches.logf[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      alpha = @get_triple T.A i
      logf = @get_triple F i
      zweight = stable_convex_weight(t, alpha, logf, pivot(alpha, logf))
      iszero(zweight) && continue
      d, r = irls_pair(family, link, T.y[i], v.eta[idx], v.mu[idx], zweight, xi)
      XN = view(T.XN, i, :)
      BLAS.axpy!(-d*r*c, XN, ∇)
      BLAS.syr!('U', d*c, XN, H)
    end
  end
  return nothing
end

function local_deviance(::UnivariateDistribution, v::VertexGLM, triobs::Vector{TriangleObs}, caches)
  error("local_deviance() not implemented for the $(v.family) case.")
end

"""
Vertex `v`'s contribution `(∑ zᵢⱼ, ∑ zᵢⱼ Dᵢⱼ)` to the dispersion update, with
`Dᵢⱼ = pair_deviance(family, yᵢ, μᵢⱼ, ξ)` at the anchor. `update_dispersion!` reduces the
sums across vertices as `a / b`.
"""
function local_deviance(family::Union{Normal,ALD}, v::VertexGLM, triobs::Vector{TriangleObs}, caches)
  mu = v.mu
  xi = caches.xi[]
  n_j = dev = zero(eltype(v.beta))
  for ((triidx, T), idxrange) in zip(eachtriobs(triobs, v), v.part)
    y, A, t = T.y, T.A, get_triangle_vertices(T, v.index)
    F = caches.logf[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      alpha = @get_triple A i
      logf = @get_triple F i
      zweight = stable_convex_weight(t, alpha, logf, pivot(alpha, logf))
      dev += zweight * pair_deviance(family, y[i], mu[idx], xi)
      n_j += zweight
    end
  end
  return n_j, dev
end

@inline pair_deviance(family::Normal, y, mu, xi) = deviance(family, y, mu)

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
"""
function fitmodel(::Type{VertexGLM}, yfull, Xfull, Sfull, tri;
    XN = zeros(eltype(Xfull), size(Xfull, 1), 0),
    family::D = Normal(),
    link::L = IdentityLink(),
    maxiter::Int = 100,
    backtrack::Int = 5,
    tol::Real = 1e-3,
    lambda::Real = 1.0,
    smooth_max::Real = 10.0,   # ALD only
    smooth_min::Real = 0.1,    # ALD only
    smooth_itr::Real = 20,     # ALD only
    smooth_rtol::Real = 0.1,   # ALD only
    nchunks::Int = Threads.nthreads(),
    verbose::Bool = false,
    kwargs...
  ) where {D <: UnivariateDistribution, L <: Link}
  check_family_link(family, link)
  VT = infer_vertex_type(VertexGLM, family, link)
  model = create_model(VT, yfull, Xfull, Sfull, tri; XN, nchunks, family, link, kwargs...)
  initialize!(model)

  opt = (; lambda, backtrack, verbose, nchunks, smooth_max, smooth_min, smooth_itr, smooth_rtol)
  iter, model, nlogl = _fitmodel_loop_(model, maxiter, tol, opt)
  model.state.converged || @warn "The fit did not converge in $(maxiter) iterations." tol
  model.state.lsfailure > 0 && @warn "The line search failed $(model.state.lsfailure) times; those updates were skipped." backtrack
  return (; iterations = iter, model, negloglik = nlogl, converged = model.state.converged)
end

function _fitmodel_loop_(model::SpatialVertexModel{V}, maxiter, tol, opt) where V <: VertexGLM
  # unpacking + convenient definitions
  lambda, verbose, nchunks = opt.lambda, opt.verbose, opt.nchunks
  update_phi = needs_dispersion(get_family(model))
  f = model

  # For ALD the objective is the Moreau-smoothed likelihood at the current level ξ.
  # ξ is fixed within an iteration, so each MM step must decrease that objective.
  # When ξ changes between iterations the objective changes too: re-evaluate it as the new
  # baseline and reset the convergence test. Other families never change ξ.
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
    nfail_iter, dmax = update_coefficients!(model, opt, nchunks)

    # Re-anchor, then update shared coefficients with every βⱼ fixed
    if has_shared(model)
      update_caches!(model; nchunks)
      nfail_N, dec_N = update_shared_coefficients!(model, opt, nchunks)
      nfail_iter += nfail_N
      dmax = max(dmax, dec_N)
    end

    # Visit each vertex once to update auxiliary parameters
    update_phi && update_caches!(model; nchunks)
    update_phi && update_dispersion!(model, opt, nchunks)

    # Synchronize algorithm state and evaluate current model
    update_caches!(model; nchunks)
    nlogl_prev = nlogl
    nlogl = f(lambda; nchunks)
    verbose && @show iter, nlogl, nlogl_prev - nlogl, dmax, nfail_iter
    @assert is_approx_decrease(nlogl, nlogl_prev, sqrt(eps()))
    # No single update is predicted to lower the objective by more than tol
    converged = dmax <= tol
    nfail += nfail_iter

    # A new smoothing level defines a new objective: re-baseline
    if update_smoothing!(model, opt, iter)
      update_caches!(model; nchunks)
      nlogl = f(lambda; nchunks)
      converged = false
    end
  end

  # Report the negative log-likelihood without penalty (exact pinball for ALD)
  nlogl = report_negloglik(model, nchunks)

  # Reflect updated state in model
  model = Accessors.@set model.state = FittedState(true, converged, lambda, nfail, dmax)

  return iter, model, nlogl
end
#
# CROSS VALIDATION
#
"""
    cv(VertexGLM, y, X, S, tri; grid_lambda, nfolds = 5, train_prop = 0.8, rng, kwargs...)

Choose the penalty strength `lambda` from `grid_lambda` by `nfolds`-fold cross validation.
The grid is evaluated, and returned, in descending order.

A random `train_prop` share of the data is used for cross validation and the rest is held out
as a test set; `rng` controls this split. Each subset is scored by its negative
log-likelihood. Other keywords (`family`, `link`, `penalty`, `maxiter`, `tol`, ...) are used
as in `fitmodel`.

Returns a named tuple with
- `grid_lambda`: the grid, sorted in descending order;
- `score_tra`, `score_val`, `score_tes`: scores, one row per entry of the returned
  `grid_lambda` and one column per fold;
- `cv_scores`: mean validation score for each entry of the returned `grid_lambda`;
- `best_lambda`, `best_lambda_index`, `best_score`: the minimizer of `cv_scores`;
- `niter_tra`, `nlogl_tra`, `conv_tra`: iterations, training negative log-likelihood and
  convergence flag of each fit;
- `idx_cv`, `idx_tes`, and timings.
"""
function cv(::Type{VertexGLM}, yfull, Xfull, Sfull, tri;
    XN = zeros(eltype(Xfull), size(Xfull, 1), 0),
    train_prop::Real = 0.8,
    nfolds::Int = 5,
    rng::AbstractRNG = default_rng(),
    grid_lambda::AbstractVector=[1e-6, 1e-3, 1.0],
    family::D = Normal(),
    link::L = IdentityLink(),
    maxiter::Int = 100,
    backtrack::Int = 5,
    tol::Real = 1e-3,
    nchunks::Int = Threads.nthreads(),
    verbose::Bool = false,
    smooth_max::Real = 10.0,   # ALD only
    smooth_min::Real = 0.1,    # ALD only
    smooth_itr::Real = 20,     # ALD only
    smooth_rtol::Real = 0.1,   # ALD only
    penalty::P = L2Squared(),
    kwargs...
    # intercept = all(isequal(1), view(Xfull, :, 1)),
  ) where {D <: UnivariateDistribution, L <: Link, P <: AbstractPenalty}
  check_family_link(family, link)
  # Build the mesh once; it is shared by every fold
  mesh = VertexMesh(tri)
  check_design(Xfull, XN)

  # Shuffle data, then split data into CV subset and test subset.
  n = length(yfull)
  idx_shuffle = shuffleobs(rng, 1:n)
  aa, bb = splitobs(n; at = train_prop)
  idx_cv, idx_tes = getobs(idx_shuffle, aa), getobs(idx_shuffle, bb)

  # Buffers to help us materialize data.
  dst, src = cv_buffers(yfull, Xfull, XN, Sfull, idx_cv, idx_tes, nfolds)

  # Setup before any CV or model fitting takes place
  itr = sort(grid_lambda; rev = true)
  nvals = length(itr)
  nvar = size(Xfull, 2)
  VT = infer_vertex_type(VertexGLM, family, link)

  score_tra = zeros(nvals, nfolds)
  score_val = zeros(nvals, nfolds)
  score_tes = zeros(nvals, nfolds)

  niter_tra = zeros(Int, nvals, nfolds)
  nlogl_tra = zeros(nvals, nfolds)
  conv_tra  = falses(nvals, nfolds)

  times_fit = zeros(nvals, nfolds)
  times_tra = zeros(nvals, nfolds)
  times_val = zeros(nvals, nfolds)
  times_tes = zeros(nvals, nfolds)

  result1 = (score_tra, score_val, score_tes)
  result2 = (times_tra, times_val, times_tes)

  for (k, (idx_tra, idx_val)) in enumerate(kfolds(idx_cv; k=nfolds))
    # iterator specifying each of the three subsets
    sub = (idx_tra, idx_val, idx_tes)

    # retrieve training data
    y_tra, X_tra, XN_tra, S_tra = materialize_data!(dst, src, idx_tra)

    # Initialize model with training data
    triobs = create_triobs_set(y_tra, X_tra, S_tra, mesh; XN = XN_tra, nchunks)
    vertex = create_vertex_set(VT, mesh, triobs, nvar; family, link, kwargs...)
    caches = build_caches(triobs, vertex, penalty, nvar, nchunks)
    model = SpatialVertexModel(mesh, triobs, vertex, penalty, caches)
    initialize!(model)

    # Cross validate on penalty strength, lambda
    for (i, lambda) in enumerate(itr)
      verbose && println("Fold $(k), lambda = $(round(lambda, sigdigits=4))")
      # fit model with target hyperparameter + other fixed parameters
      opt = (; lambda, backtrack, verbose=false, nchunks, smooth_max, smooth_min, smooth_itr, smooth_rtol)
      fitstats = @timed _fitmodel_loop_(model, maxiter, tol, opt)

      # record model fit information
      niter_tra[i,k] = fitstats.value[1]
      nlogl_tra[i,k] = fitstats.value[3]
      conv_tra[i,k]  = fitstats.value[2].state.converged
      times_fit[i,k] = fitstats.time

      # score model on different subsets
      for (idx, arr1, arr2) in zip(sub, result1, result2)
        y, X, XN_, S = materialize_data!(dst, src, idx)
        predstats = @timed eval_negloglik(model, y, X, S; XN = XN_, nchunks)
        arr1[i,k] = predstats.value
        arr2[i,k] = predstats.time
      end
    end
  end

  # assemble results
  cv_scores = mean(score_val, dims=2) |> vec
  idx = argmin(cv_scores)

  best_lambda = itr[idx]
  results = (;
    # cross validation settings
    idx_cv, idx_tes, nfolds, train_prop,
    # cross validation results
    score_tra, score_val, score_tes,
    times_fit, niter_tra, nlogl_tra, conv_tra,
    times_tra, times_val, times_tes,
    cv_scores,
    # optimal hyperparameter(s)
    grid_lambda = itr,
    best_score = cv_scores[idx],
    best_lambda,
    best_lambda_index = idx,
  )

  return results
end

"""
Allocate buffers large enough for any training, validation, or test subset, so data can be
materialized without reallocating. Returns `(dst, src)` as `(y, X, XN, S)` tuples.
"""
function cv_buffers(yfull, Xfull, XN, Sfull, idx_cv, idx_tes, nfolds)
  tmp_tra, tmp_val = kfolds(length(idx_cv), nfolds)
  max_size_tra = maximum(length, tmp_tra)
  max_size_val = maximum(length, tmp_val)
  max_size_tes = length(idx_tes)
  n_buf = max(max_size_tra, max_size_val, max_size_tes)
  y_buf = similar(yfull, n_buf)
  X_buf = similar(Xfull, (n_buf, size(Xfull, 2)))
  XN_buf = similar(XN, (n_buf, size(XN, 2)))
  S_buf = similar(Sfull, (size(Sfull, 1), n_buf))
  dst = (y_buf, X_buf, XN_buf, S_buf)
  src = (yfull, Xfull, XN, Sfull)
  return dst, src
end

# Helper functions to materialize data from (y, X, XN, S) tuples
function materialize_data!(dst, src, idx, obsdim)
  src_lazy = obsview(src, idx, obsdim)
  n = length(src_lazy)
  src_view = _get_view_(src_lazy, n, obsdim)
  dst_view = _get_view_(dst, n, obsdim)
  dst_view .= src_view
  return dst_view
end

function materialize_data!(dst, src, idx)
  y_  = materialize_data!(dst[1], src[1], idx, ObsDim(1))
  X_  = materialize_data!(dst[2], src[2], idx, ObsDim(1))
  XN_ = materialize_data!(dst[3], src[3], idx, ObsDim(1))
  S_  = materialize_data!(dst[4], src[4], idx, ObsDim(2))
  return y_, X_, XN_, S_
end

# Always guarantee linear indexing to ensure BLAS/LAPACK work
_get_view_(dst::MLUtils.ArrayObsView{1,<:Vector,<:AbstractVector}, _, _) = view(dst.data, dst.indices)
_get_view_(dst::MLUtils.ArrayObsView{1,<:Matrix,<:AbstractVector}, _, _) = view(dst.data, dst.indices, :)
_get_view_(dst::MLUtils.ArrayObsView{2,<:Matrix,<:AbstractVector}, _, _) = view(dst.data, :, dst.indices)
_get_view_(dst::Vector, n, ::ObsDim{1}) = view(dst, 1:n)
_get_view_(dst::Matrix, n, ::ObsDim{1}) = view(dst, 1:n, :)
_get_view_(dst::Matrix, n, ::ObsDim{2}) = view(dst, :, 1:n)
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

Predicted response for row `i` of `X` at location `S[:, i]`. With `kind = :mean` this is the
mean of the fitted mixture; for `ALD(τ)` fits that is the mean of the fitted distribution,
not its τ-quantile. `kind = :mode` gives the mixture mode and is currently available for
Normal fits only. `XN` holds the covariates for the shared coefficients, if the model has any.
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

function pit_residuals(m::SpatialVertexModel, y, X, S; XN = zeros(eltype(X), size(X, 1), 0))
  res = zeros(size(X, 1))
  buffers = mixture_buffers(m)
  pit_residuals!(res, m, y, X, S, buffers; XN)
end

function pit_residuals!(res, m::SpatialVertexModel, y, X, S, buffers; XN = zeros(eltype(X), size(X, 1), 0))
  @inline function lse_update(m, s, t)
    t == -Inf && return m, s  # zero-weight / underflowed term
    t <= m ? (m, s + exp(t - m)) : (t, s * exp(m - t) + one(s))
  end
  check_XN(m, XN)
  @views for i in axes(X, 1)
    s = S[:, i]
    x = X[i, :]
    h = _assemble_mixture_(x, s, m, buffers, dot(XN[i, :], m.beta_N))
    mL, sL = -Inf, 0.0
    mU, sU = -Inf, 0.0
    for k in 1:3
      logalpha = log(h.prior.p[k])
      mL, sL = lse_update(mL, sL, logalpha + Distributions.logcdf(h.components[k], y[i]))
      mU, sU = lse_update(mU, sU, logalpha + Distributions.logccdf(h.components[k], y[i]))
    end
    logL = mL + log(sL)
    logU = mU + log(sU)
    res[i] = logL < logU ? Distributions.invlogcdf(Normal(), logL) : Distributions.invlogccdf(Normal(), logU)
  end
  return res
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
    weight = stable_convex_weight(k, alpha, logf, pivot(alpha, logf))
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
