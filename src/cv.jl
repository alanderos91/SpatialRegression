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
- `niter_tra`, `conv_tra`: iterations and convergence flag of each fit;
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
      opt = (; lambda, backtrack, verbose=false, smooth_max, smooth_min, smooth_itr, smooth_rtol)
      fitstats = @timed _fitmodel_loop_(model, maxiter, tol, nchunks, opt)

      # record model fit information
      niter_tra[i,k] = fitstats.value[1]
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
    times_fit, niter_tra, conv_tra,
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
