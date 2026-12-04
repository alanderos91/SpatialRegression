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
#
# MOREAU REGULARIZATION
#
function update_cache_logf!(caches, v::VertexGLM{<:ALD}, triobs::Vector{TriangleObs})
  cache = caches.logf
  j, β, η, μ = v.index, v.beta, v.eta, v.mu
  family, link = v.family, v.link
  φ = v.dispersion
  τ = family.τ
  xi = caches.xi[] # objective is smoothed at the current level, matching the surrogate
  for (k, idxrange) in zip(v.triangles, v.part)
    T = triobs[k]
    triidx, y, X = T.triangle, T.y, T.X
    t = get_triangle_vertices(T, j)
    logf = view(cache[triidx], t, :)
    ηₜ = view(η, idxrange)
    mul!(ηₜ, X, β)                    # η = Xβ
    ηₜ .+= view(v.offset, idxrange)   # η = Xβ + XN βN
    @inbounds for (i, idx) in zip(eachindex(logf, y), idxrange)
      μ[idx] = meanfun(link, η[idx])
      # REPLACE PINBALL LOSS WITH MOREAU ENVELOPE
      logfᵢ = log(τ * (1 - τ)) + log(φ) - moreau_pinball(y[i] - μ[idx], τ, xi)*φ
      logf[i] = logfᵢ
    end
  end
end
#
# PER-PAIR KERNELS (smoothed ALD)
#
# The generic surrogate evaluation and MM updates in VertexGLM.jl call these.
#
"""
Majorizer of the Moreau-smoothed pinball loss at the anchor: with uₜ = prox(rₜ) evaluated at
the anchor residual rₜ = y - μₜ, use pinball(uₜ) + (r - uₜ)²/(2ξ) ≥ envelope(r).
"""
function surrogate_logf(family::ALD, link, y, eta, mu_anchor, phi, xi)
  tau = family.τ
  ut = prox_pinball(y - mu_anchor, tau, xi)
  r = y - meanfun(link, eta)
  logf = -phi*(pinball(ut, tau) + 1//2*inv(xi)*abs2(r - ut))
  return logf + log(tau * (1 - tau)) + log(phi)
end

function irls_pair(family::ALD, link, y, eta, mu, zweight, xi)
  # Evaluate prox of pinball function
  u = prox_pinball(y - mu, family.τ, xi)
  # Setup IRWLS structure
  dμdη = meanderiv(link, eta) # = 1.0
  r = (y - u - mu) / dμdη
  d = zweight * dμdη / xi
  return d, r
end

"""
Contribution of vertex `v` to the dispersion update under the Moreau-smoothed objective.

With coefficients fixed, the φ-dependent part of the surrogate is
`∑ᵢⱼ zᵢⱼ [log φ - φ Mξ(yᵢ - μᵢⱼ)]`, where `Mξ` is the Moreau envelope of the pinball loss at
the current smoothing level `caches.xi[]`. Its maximizer is `φ = ∑ zᵢⱼ / ∑ zᵢⱼ Mξ(rᵢⱼ)`;
this returns the two sums for vertex `v`, which `update_dispersion!` reduces as `a / b`.
"""
function local_deviance(::ALD, v::VertexGLM, triobs::Vector{TriangleObs}, workspace, caches)
  # Setup local variables to match notation
  mu = v.mu
  tau = v.family.τ
  xi = caches.xi[]

  itr = zip(eachtriobs(triobs, v), v.part)

  # Fix β, update φ
  n_j = loss = zero(eltype(v.beta))
  for ((triidx, T), idxrange) in itr
    y, A, t = T.y, T.A, get_triangle_vertices(T, v.index)
    F = caches.logf[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      alpha = @get_triple A i
      logf = @get_triple F i
      zweight = stable_convex_weight(t, alpha, logf)
      loss += zweight * moreau_pinball(y[i] - mu[idx], tau, xi)
      n_j += zweight
    end
  end

  return n_j, loss
end

function fitqreg(::Type{VertexGLM}, yfull, Xfull, Sfull, tri;
    XN = zeros(eltype(Xfull), size(Xfull, 1), 0),
    maxiter::Int = 100,
    backtrack::Int = 5,
    tol::Real = 1e-3,
    rho::Real = 1.0,
    quantile::Real = 0.5,
    smooth_max::Real = 10.0,
    smooth_min::Real = 0.1,
    smooth_itr::Real = 20,
    nchunks::Int = Threads.nthreads(),
    verbose::Bool = false,
    kwargs...
    # intercept = all(isequal(1), view(Xfull, :, 1)),
  )
  # Initialize
  tau = quantile
  family, link = ALD(tau), IdentityLink() # need to propagate tau!
  VT = infer_vertex_type(VertexGLM, family, link)
  model = create_model(VT, yfull, Xfull, Sfull, tri; XN, nchunks, family, link, kwargs...)
  initialize!(model)

  opt = (;
    rho, backtrack, verbose, nchunks,
    smooth_max, smooth_min, smooth_itr # unique to QREG
  )
  _fitqreg_loop_(model, maxiter, tol, opt, true)
end

"""
Smoothing level after `iter` completed iterations: geometric decay from `smooth_max`
to `smooth_min` over `smooth_itr` iterations, then constant.
"""
function smoothing_schedule(iter, smooth_max, smooth_min, smooth_itr)
  iter >= smooth_itr && return Float64(smooth_min)
  return Float64(smooth_max * (smooth_min / smooth_max) ^ (iter / smooth_itr))
end

function _fitqreg_loop_(model::SpatialVertexModel{V}, maxiter, tol, opt, needs_transform) where V <: VertexGLM
  # unpacking + convenient definitions
  rho, verbose, nchunks = opt.rho, opt.verbose, opt.nchunks
  smooth_max, smooth_min, smooth_itr = opt.smooth_max, opt.smooth_min, opt.smooth_itr
  xi = model.caches.xi # per-model smoothing level; objective and surrogate both use xi[]
  f = model

  # The objective is the Moreau-smoothed likelihood at the current level xi[].
  # Within an iteration xi[] is fixed, so each MM step must decrease that objective.
  # Between iterations xi[] may decrease, which changes the objective itself; we then
  # re-evaluate it to obtain a new baseline. Convergence is only declared at xi[] = smooth_min.
  xi[] = smooth_max
  update_caches!(model; nchunks)

  # Main loop
  nlogl = f(rho; nchunks)
  nlogl_prev = zero(nlogl)
  iter = 0
  converged = false

  while iter < maxiter && !converged
    iter += 1

    # Visit each vertex once to update local regression coefficients
    update_coefficients!(model, opt, nchunks)

    # Re-anchor, then update shared coefficients with every βⱼ fixed
    if has_shared(model)
      update_caches!(model; nchunks)
      update_shared_coefficients!(model, opt, nchunks)
    end

    # Visit each vertex once to update auxiliary parameters
    update_caches!(model; nchunks)
    update_dispersion!(model, opt, nchunks)

    # Synchronize algorithm state and evaluate current model at the same xi[]
    update_caches!(model; nchunks)
    nlogl_prev = nlogl
    nlogl = f(rho; nchunks)
    verbose && @show iter, xi[], nlogl, nlogl_prev - nlogl
    @assert is_approx_decrease(nlogl, nlogl_prev, sqrt(eps()))
    converged = abs(nlogl - nlogl_prev) <= (1 + abs(nlogl_prev)) * tol

    # Anneal: a new smoothing level defines a new objective, so re-baseline
    xi_next = smoothing_schedule(iter, smooth_max, smooth_min, smooth_itr)
    if xi_next != xi[]
      xi[] = xi_next
      update_caches!(model; nchunks)
      nlogl = f(rho; nchunks)
      converged = false
    end
  end

  # Report the exact (unsmoothed pinball) negative log-likelihood, without penalty.
  # Must precede transform_parameters!, since model.state is not yet updated.
  nlogl = eval_negloglik(model; nchunks)

  # Transform parameters as needed
  needs_transform && transform_parameters!(model)

  # Reflect updated state in model
  model = Accessors.@set model.state =
    FittedState(true, needs_transform, rho)

  return iter, model, nlogl
end
#
# CROSS VALIDATION
#
function cv(::Type{VertexGLM{AsymmetricLaplace}}, yfull, Xfull, Sfull, tri;
    XN = zeros(eltype(Xfull), size(Xfull, 1), 0),
    train_prop::Real = 0.8,
    nfolds::Int = 5,
    grid_rho::AbstractVector=[1e-6, 1e-3, 1.0],
    maxiter::Int = 100,
    backtrack::Int = 5,
    tol::Real = 1e-3,
    nchunks::Int = Threads.nthreads(),
    verbose::Bool = false,
    penalty::P = L2Squared(),
    quantile::Real = 0.5,
    smooth_max::Real = 10.0,
    smooth_min::Real = 0.1,
    smooth_itr::Real = 20,
    kwargs...
    # intercept = all(isequal(1), view(Xfull, :, 1)),
  ) where {P <: AbstractPenalty}
  # Setup QREG-specific information
  tau = quantile
  family, link = ALD(tau), IdentityLink() # propagate tau

  # Build the mesh once; it is shared by every fold
  mesh = VertexMesh(tri)
  check_design(Xfull, XN)

  # Shuffle data, then split data into CV subset and test subset.
  n = length(yfull)
  idx_shuffle = shuffleobs(1:n)
  aa, bb = splitobs(n; at = train_prop)
  idx_cv, idx_tes = getobs(idx_shuffle, aa), getobs(idx_shuffle, bb)

  # Buffers to help us materialize data.
  dst, src = cv_buffers(yfull, Xfull, XN, Sfull, idx_cv, idx_tes, nfolds)

  # Setup before any CV or model fitting takes place
  itr = grid_rho
  nvals = length(itr)
  nvar = size(Xfull, 2)
  VT = infer_vertex_type(VertexGLM, family, link)
  PT = create_component(family, link, 0.0, 1.0) |> typeof
  buffers = (Vector{PT}(undef, 3), zeros(3))

  score_tra = zeros(nvals, nfolds)
  score_val = zeros(nvals, nfolds)
  score_tes = zeros(nvals, nfolds)

  niter_tra = zeros(Int, nvals, nfolds)
  nlogl_tra = zeros(nvals, nfolds)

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

    # Cross validate on penalty strength, rho
    for (i, rho) in enumerate(itr)
      verbose && println("Fold $(k), rho = $(round(rho, sigdigits=4))")
      # fit model with target hyperparameter + other fixed parameters
      opt = (; rho, backtrack, verbose=false, nchunks,
        smooth_max, smooth_min, smooth_itr # unique to QREG
      )
      fitstats = @timed _fitqreg_loop_(model, maxiter, tol, opt, false)

      # record model fit information
      niter_tra[i,k] = fitstats.value[1]
      nlogl_tra[i,k] = fitstats.value[3]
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

  best_rho = grid_rho[idx]
  results = (;
    # cross validation settings
    idx_cv, idx_tes, nfolds, train_prop,
    # cross validation results
    score_tra, score_val, score_tes,
    times_fit, niter_tra, nlogl_tra,
    times_tra, times_val, times_tes,
    cv_scores,
    # optimal hyperparameter(s)
    grid_rho,
    best_score = cv_scores,
    best_rho,
    best_rho_index = idx,
  )

  return results
end