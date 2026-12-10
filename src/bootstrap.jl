"""
Parametric resampler for the observations a model was fit to. Each draw uses the triangle and
barycentric weights stored in `model.triobs`, so no point location is needed.
"""
struct ResampleHelper{M <: SpatialVertexModel}
  model::M
  n::Int
end

create_resampler(model::SpatialVertexModel) = ResampleHelper(model, sum(T -> length(T.y), model.triobs))

# Draw a new response for every training observation, in the original data order.
function resample!(rng::AbstractRNG, y, rh::ResampleHelper)
  model = rh.model
  V = model.vertex
  for T in model.triobs
    j, k, l = T.triangle
    for i in eachobsindex(T)
      # Choose a component with the barycentric weights, then draw from it
      u = Distributions.rand(rng)
      a1, a2 = T.A[1, i], T.A[2, i]
      v = V[u < a1 ? j : u < a1 + a2 ? k : l]
      eta = dot(view(T.X, i, :), v.beta) + dot(view(T.XN, i, :), model.beta_N)
      y[T.idx[i]] = Distributions.rand(rng, create_component(v.family, v.link, eta, user_dispersion(v)))
    end
  end
  return y
end

"""
    bootstrap(model, y, X, S, options; XN, rng, replicates = 100, alpha = 0.05,
      undersmooth = 0.1, refit = false, cv_options, keep = false, progress = false)

Parametric bootstrap intervals for a fitted model. `(y, X, S, XN)` must be the data the model
was fit to, and `options` the other `fitmodel` keywords used for the fit (e.g. `maxiter`, `tol`,
`nchunks`), as a named tuple.

Each replicate draws new responses from the fitted model and refits it with penalty strength
`undersmooth * lambda`. With `refit = true`, `lambda` is chosen again for every replicate by
cross validation using `cv_options` (see `?SpatialRegression.cv`); otherwise it is the
model's own `lambda`. `rng` controls the draws and the cross-validation splits.

Returns a named tuple with `beta` (vertex coefficients, columns as in `model.vertex`),
`beta_N` (shared coefficients) and `scale` (dispersion on the user scale; `nothing` for
families without one). Each holds the `estimate`, the bootstrap `bias`, and the basic
`1 - alpha` interval `lb`, `ub`; the replicates are kept in `data` if `keep = true`.
`lambda` holds the penalty strength used by each replicate.
"""
function bootstrap(model::SpatialVertexModel{V}, y, X, S, options;
    XN = zeros(eltype(X), size(X, 1), 0),
    rng::AbstractRNG = default_rng(),
    cv_options::NamedTuple = (;),
    refit::Bool = false,
    replicates::Int = 100,
    alpha::Real = 0.05,
    undersmooth::Real = 0.1,
    keep::Bool = false,
    progress::Bool = false,
  ) where V <: VertexGLM
  #
  refit && isempty(cv_options) &&
    throw(ArgumentError("Using `refit = true` requires careful consideration of cross validation settings. Reference `?SpatialRegression.cv` and specify settings with `cv_options = (<key> = <value>, ...)`."))
  0 < alpha < 1 || throw(ArgumentError("alpha must be in (0, 1); got $(alpha)."))
  0 < undersmooth <= 1 || throw(ArgumentError("undersmooth must be in (0, 1]; got $(undersmooth)."))
  check_XN(model, XN)
  helper = create_resampler(model)
  n = helper.n
  length(y) == size(X, 1) == size(S, 2) == size(XN, 1) == n || throw(DimensionMismatch(
    "The model was fit to $(n) observations; got length(y) = $(length(y)), size(X, 1) = $(size(X, 1)), " *
    "size(S, 2) = $(size(S, 2)) and size(XN, 1) = $(size(XN, 1))."))
  tri = model.mesh.tri

  beta_b = zeros(nvar(model), nvertices(model), replicates)
  beta_N_b = zeros(nvar_shared(model), replicates)
  scale_b = zeros(replicates)
  lambda_b = zeros(replicates)
  y_b = zeros(n)

  # use parametric bootstrap to generate bootstrap data
  for b in 1:replicates
    resample!(rng, y_b, helper)
    tbeg = progress ? time() : 0.0
    r_b = bootstrap_replicate(model, y_b, X, S, XN, tri, rng, cv_options, options, refit, undersmooth)
    tend = progress ? time() : 0.0
    progress && println("Replicate $(lpad(b, ndigits(replicates))) / $(replicates): $(rpad(round(tend - tbeg, sigdigits = 4), 5)) seconds")
    beta_b[:, :, b] .= param_vertex_coeff(r_b.model)
    beta_N_b[:, b] .= param_shared_coeff(r_b.model)
    scale_b[b] = param_dispersion(r_b.model)
    lambda_b[b] = param_lambda(r_b.model)
  end

  # compute intervals from the bootstrap data
  beta = bootstrap_ci(param_vertex_coeff(model), beta_b, alpha, keep)
  beta_N = bootstrap_ci(param_shared_coeff(model), beta_N_b, alpha, keep)
  scale = if needs_dispersion(model)
    # basic interval for log σ, so the bounds stay positive
    s = bootstrap_ci(fill(param_dispersion(model)), scale_b, alpha, keep; transform = log, inverse = exp)
    (; estimate = s.estimate[], bias = s.bias[], lb = s.lb[], ub = s.ub[], data = s.data)
  else
    nothing
  end
  results = (;
    model, replicates, refit, alpha, undersmooth, beta, beta_N, scale, lambda = lambda_b,
  )
  return results
end

function bootstrap_replicate(model, y_b, X, S, XN, tri, rng, cv_options, options, refit, undersmooth)
  # get information from model object
  family, link, penalty = get_family(model), get_link(model), model.penalty
  lambda_b = if refit
    # need to determine smoothing parameters w/ cross validation
    results = cv(VertexGLM, y_b, X, S, tri;
      cv_options..., options..., XN, rng, family, link, penalty,
    )
    undersmooth * results.best_lambda
  else
    # conditional bootstrap; here be dragons
    undersmooth * param_lambda(model)
  end
  # fit the model; `fitmodel` covers ALD as well
  niter, model_b, nlogl = fitmodel(VertexGLM, y_b, X, S, tri;
    options..., XN, family, link, penalty, lambda = lambda_b,
  )
  return (; model = model_b, niter, nlogl,)
end

"""
Basic bootstrap interval for each entry of `theta`; `boot` holds the replicates along its
last dimension. With `transform`/`inverse` (e.g. `log`/`exp`) the interval is computed on the
transformed scale and mapped back. The bias is on the original scale.
"""
function bootstrap_ci(theta::AbstractArray, boot::AbstractArray, alpha, keep;
    transform = identity,
    inverse = identity,
  )
  #
  dims = ndims(boot)
  size(boot)[1:end-1] == size(theta) || throw(DimensionMismatch("Replicates do not match the estimate."))
  bias, lb, ub = similar(theta, Float64), similar(theta, Float64), similar(theta, Float64)
  for I in CartesianIndices(theta)
    bias[I] = mean(boot[I, b] for b in axes(boot, dims)) - theta[I]
    t = transform(theta[I])
    d = [transform(boot[I, b]) - t for b in axes(boot, dims)]
    lb[I] = inverse(t - quantile(d, 1 - alpha/2))
    ub[I] = inverse(t - quantile(d, alpha/2))
  end
  return (; estimate = theta, bias, lb, ub, data = keep ? boot : nothing)
end
