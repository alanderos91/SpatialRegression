# Fisher-standardized probability derivatives. U has only the three active
# vertex blocks. Multiplying each row by e gives the likelihood score.
function _logit_scores(t, rows, B, gamma)
  p = size(B, 1)
  cols = [(v-1)*p+j for v in t.triangle for j in 1:p]
  X, V = t.X[rows, :], t.XN[rows, :]
  eta = X * B[:, collect(t.triangle)] .+ V * gamma
  U = Matrix{Float64}(undef, length(rows), 3p)
  e = Vector{Float64}(undef, length(rows))
  for (i, r) in enumerate(rows)
    # Compute both tails directly to avoid cancellation near probability one.
    prob = complement = slope = 0.0
    for k in 1:3
      x = eta[i, k]
      z = exp(-abs(x))
      u = inv(1 + z)
      q, qc = x >= 0 ? (u, z*u) : (z*u, u)
      w = t.A[k, r]
      prob += w*q
      complement += w*qc
      b = w*q*qc
      slope += b
      for j in 1:p
        U[i, (k-1)*p+j] = b * X[i, j]
      end
    end
    h = sqrt(prob)*sqrt(complement)
    h > 0 || error("Degenerate fitted probability at observation $(t.idx[r]).")
    e[i] = (isone(t.y[r]) ? complement : -prob) / h
    for j in axes(U, 2)
      U[i, j] /= h
    end
    for j in axes(V, 2)
      V[i, j] *= slope / h
    end
  end
  return cols, U, V, e
end

# Exact ALD mixture scores for the vertex coefficients, log scale and shared
# coefficients. Their outer products estimate information under the ALD model.
function _ald_scores(t, rows, B, gamma, tau, sigma)
  p = size(B, 1)
  cols = [(v-1)*p+j for v in t.triangle for j in 1:p]
  push!(cols, length(B)+1)
  X, V = t.X[rows, :], t.XN[rows, :]
  eta = X * B[:, collect(t.triangle)] .+ V * gamma
  U = zeros(length(rows), 3p+1)
  for (i,r) in enumerate(rows)
    z = ntuple(k -> (t.y[r]-eta[i,k])/sigma, 3)
    # Midpoint subgradient at an exact tie.
    slope = ntuple(k -> tau - (z[k] < 0 ? 1.0 : iszero(z[k]) ? 0.5 : 0.0), 3)
    logw = ntuple(k -> log(t.A[k,r]) - z[k]*slope[k], 3)
    w = exp.(logw .- maximum(logw))
    resp = w ./ sum(w)
    shift = 0.0
    for k in 1:3
      s = resp[k]*slope[k]/sigma
      shift += s
      for j in 1:p
        U[i,(k-1)*p+j] = s*X[i,j]
      end
      U[i,end] += resp[k]*(z[k]*slope[k]-1)
    end
    for j in axes(V,2)
      V[i,j] *= shift
    end
  end
  return cols, U, V, ones(length(rows))
end

function _score_projection(blocks, ids, k, B, gamma, ridge, scores, m)
  C = zeros(m, length(gamma))
  ii, jj, values = Int[], Int[], Float64[]
  for t in blocks
    rows = findall(i -> ids[i] != k, t.idx)
    isempty(rows) && continue
    cols, U, V, _ = scores(t, rows, B, gamma)
    C[cols, :] .+= U' * V
    H = U' * U
    # Triangle vertices are sorted. Shared edges contribute to the same entries.
    for j in eachindex(cols), i in 1:j
      iszero(H[i, j]) && continue
      push!(ii, cols[i])
      push!(jj, cols[j])
      push!(values, H[i, j])
    end
  end
  H = Symmetric(sparse(ii, jj, values, m, m), :U)
  P = cholesky(H; shift=ridge) \ C
  residual = H*P - C
  imbalance = maximum(norm(r)/max(norm(c), eps()) for (r,c) in zip(eachcol(residual), eachcol(C)))
  return P, imbalance
end

# Restore the original observation order for bootstrap or one training fold.
function _inference_data(model, ids=nothing, k=0)
  index = isnothing(ids) ? Base.OneTo(sum(t -> length(t.idx), model.triobs)) : cumsum(ids .!= k)
  n = last(index)
  X = zeros(n, nvar(model))
  Z = zeros(n, nvar_shared(model))
  S, y = zeros(2, n), zeros(n)
  for t in model.triobs
    for (r, i) in enumerate(t.idx)
      !isnothing(ids) && ids[i] == k && continue
      j = index[i]
      y[j] = t.y[r]
      X[j, :] .= view(t.X, r, :)
      Z[j, :] .= view(t.XN, r, :)
      S[:, j] .= view(t.S, :, r)
    end
  end
  return y, X, S, Z
end

function _orthogonal_refit(model, ids, k, options)
  y, X, S, Z = _inference_data(model, ids, k)
  fit = fitmodel(VertexGLM, y, X, S, model.mesh.tri; options..., XN=Z,
    family=get_family(model), link=get_link(model), penalty=model.penalty,
    lambda=param_lambda(model))
  fit.converged || error("Training fit for fold $k did not converge. Check fit options.")
  vertex_ids(fit.model) == vertex_ids(model) || error("Vertex order changed in fold $k.")
  return (; B=param_vertex_coeff(fit.model), gamma=param_shared_coeff(fit.model),
          iterations=fit.iterations, sigma=param_dispersion(fit.model))
end

function _orthogonal_fold(blocks, ids, k, B, gamma, ridge, scores, m)
  P, imbalance = _score_projection(blocks, ids, k, B, gamma, ridge, scores, m)
  q = length(gamma)
  score, J, meat = zeros(q), zeros(q,q), zeros(q,q)
  nvalid = 0
  for t in blocks
    rows = findall(i -> ids[i] == k, t.idx)
    isempty(rows) && continue
    nvalid += length(rows)
    cols, U, V, e = scores(t, rows, B, gamma)
    R = V - U * P[cols, :]
    J .+= R' * V
    score .+= R' * e
    R .*= e
    meat .+= R' * R
  end
  return (; J, meat, score, imbalance, nvalid)
end

"""
    inference(model; method=:dml, options=(;), rng=default_rng(), alpha=0.05,
              keep=false, progress=false, kwargs...)

Compute marginal confidence intervals from a fitted model. Both methods expose
shared coefficients in `beta_N.estimate`, `beta_N.lb` and `beta_N.ub`, in XN
column order. Pass optimizer and convergence keywords for refits in `options`.

* `method=:dml` (default) uses cross-fitted one-step inference for the shared
  coefficients of binary logit and identity-link ALD mixtures. For ALD,
  the exact likelihood scores include log scale as a nuisance parameter.
  Information is estimated by score outer products. The model must be
  correctly specified and smoothing bias must be negligible. The mesh and penalty are fixed.
  `folds=5` accepts a count or a vector of labels 1:K in original row order.
  `ridge=0.1` shifts the summed local Fisher information independently of lambda.
  With `keep=true`, reuse the training fits by passing `folds=ci.fold_ids` and
  `fold_coefficients=ci.fold_coefficients` for the same data and model.
  Inspect `diagnostics` for projection imbalance and `condition` for conditioning.
  The normal intervals assume independent records, an identified regular model
  and negligible regularization and one-step errors. They do not account for
  model selection, spatial clustering or multiple comparisons.
* `method=:bootstrap` uses the original parametric [`bootstrap`](@ref) on data
  reconstructed from the model. Pass `replicates=100`, `undersmooth=0.1`,
  `refit=false` or `cv_options` as needed. Also returns vertex intervals in
  `beta` and dispersion intervals in `scale` when applicable. Set `keep=true`
  to retain bootstrap draws.
"""
function inference(model::SpatialVertexModel{<:VertexGLM};
    method::Symbol=:dml, options::NamedTuple=(;), rng::AbstractRNG=default_rng(),
    alpha::Real=0.05, keep::Bool=false, progress::Bool=false, kwargs...)
  method in (:dml, :bootstrap) || throw(ArgumentError("method must be :dml or :bootstrap."))
  model.state.converged || throw(ArgumentError("The input model must have converged."))
  0 < alpha < 1 || throw(ArgumentError("alpha must be in (0, 1)."))
  for key in (:family, :link, :penalty, :lambda, :XN)
    haskey(options, key) && throw(ArgumentError("$key comes from the fitted model."))
  end
  common = (; options, rng, alpha, keep, progress)
  if method === :dml
    ci = _dml_inference(model; common..., kwargs...)
    beta_N = (; ci.estimate, ci.se, ci.lb, ci.ub)
    return (; method, ci..., beta_N)
  end
  return _bootstrap_inference(model; common..., kwargs...)
end

function _bootstrap_inference(model; options, replicates::Int=100, undersmooth::Real=0.1,
    refit::Bool=false, cv_options::NamedTuple=(;), rng, alpha, keep, progress)
  replicates > 0 || throw(ArgumentError("replicates must be positive."))
  y, X, S, XN = _inference_data(model)
  ci = bootstrap(model, y, X, S, options; XN, replicates, undersmooth, refit,
                 cv_options, rng, alpha, keep, progress)
  return (; method=:bootstrap, ci...)
end

function _dml_inference(model::SpatialVertexModel{<:VertexGLM};
    folds=5, rng::AbstractRNG=default_rng(), alpha::Real=0.05, ridge::Real=0.1,
    options::NamedTuple=(;), keep::Bool=false, fold_coefficients=nothing,
    progress::Bool=false)
  family, link = get_family(model), get_link(model)
  ald = family isa ALD && link isa IdentityLink
  ald || coefficient_kernel(family, link) === Val(:binary) ||
    throw(ArgumentError("DML requires a binary logit or identity-link ALD model."))
  has_shared(model) || throw(ArgumentError("Fit with shared predictors XN."))
  isfinite(ridge) && ridge >= 0 || throw(ArgumentError("ridge must be finite and nonnegative."))
  n = sum(t -> length(t.idx), model.triobs)
  ald || all(t -> all(y -> iszero(y) || isone(y), t.y), model.triobs) ||
    throw(ArgumentError("Responses must be zero or one."))
  if folds isa Integer
    isnothing(fold_coefficients) || throw(ArgumentError("Supply fold labels with saved coefficients."))
    2 <= folds <= n || throw(ArgumentError("Require 2 to n folds."))
    ids = zeros(Int,n)
    ids[randperm(rng,n)] .= mod1.(1:n,folds)
  elseif folds isa AbstractVector{<:Integer}
    length(folds) == n || throw(DimensionMismatch("Expected $n fold labels."))
    ids = collect(Int, folds)
  else
    throw(ArgumentError("folds must be a count or vector of integer labels."))
  end
  K = maximum(ids)
  2 <= K <= n && minimum(ids) == 1 && length(unique(ids)) == K ||
    throw(ArgumentError("Use consecutive fold labels 1:K with K >= 2."))
  isnothing(fold_coefficients) || length(fold_coefficients) == K ||
    throw(DimensionMismatch("Expected $K training coefficient sets."))
  q = nvar_shared(model)
  J, meat, rhs = zeros(q,q), zeros(q,q), zeros(q)
  diagnostics = NamedTuple[]
  saved = keep ? NamedTuple[] : nothing
  for k in 1:K
    progress && println("Orthogonal inference | fold $k/$K")
    fit = isnothing(fold_coefficients) ? _orthogonal_refit(model, ids, k, options) : fold_coefficients[k]
    if !isnothing(fold_coefficients)
      get(fit, :k, k) == k && get(fit, :n, n) == n &&
        get(fit, :lam, param_lambda(model)) == param_lambda(model) &&
        get(fit, :ids, model.mesh.ids) == model.mesh.ids ||
        throw(ArgumentError("Saved training metadata do not match fold $k."))
    end
    B, gamma = fit.B, fit.gamma
    size(B) == (nvar(model),nvertices(model)) && size(gamma) == (q,) ||
      throw(DimensionMismatch("Coefficient dimensions do not match the model in fold $k."))
    all(isfinite,B) && all(isfinite,gamma) || throw(ArgumentError("Nonfinite coefficients in fold $k."))
    sigma = get(fit, :sigma, NaN)
    scores = if ald
      isfinite(sigma) && sigma > 0 || throw(ArgumentError("Invalid ALD scale in fold $k."))
      (t, rows, b, g) -> _ald_scores(t, rows, b, g, family.τ, sigma)
    else
      _logit_scores
    end
    r = _orthogonal_fold(model.triobs, ids, k, B, gamma, Float64(ridge), scores, length(B)+ald)
    J .+= r.J
    meat .+= r.meat
    rhs .+= r.J * gamma + r.score
    push!(diagnostics, (; fold=k, r.nvalid, r.imbalance, iterations=get(fit,:iterations,missing)))
    keep && push!(saved, (; k, n, lam=param_lambda(model), ids=vertex_ids(model), B, gamma, sigma))
  end
  condition = cond(J)
  isfinite(condition) && condition < 1e12 || error("Ill-conditioned shared information matrix.")
  estimate = J \ rhs
  covariance = Symmetric((J \ meat) / J')
  se = sqrt.(diag(covariance))
  all(isfinite,estimate) && all(x -> isfinite(x) && x > 0, se) ||
    error("Invalid estimate or standard error. Check model identification.")
  half = Distributions.quantile(Normal(), 1-alpha/2) .* se
  return (; estimate, se, lb=estimate-half, ub=estimate+half, covariance,
          full_estimate=param_shared_coeff(model), alpha, ridge, condition,
          diagnostics, fold_ids=ids, fold_coefficients=saved)
end
