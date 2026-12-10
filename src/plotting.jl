#
# PLOTTING: backend-independent helpers. The figures themselves are drawn by the Makie
# extension (ext/SpatialRegressionMakieExt.jl), which adds methods to the `plot_*` functions
# declared at the end of this file.
#

"""
    mesh_faces(model; buffer = true) -> Matrix{Int}

The solid triangles of the model's mesh as a T × 3 matrix; entries are vertex positions in
`model.vertex`. With `buffer = false`, triangles where no vertex has observations are dropped.
"""
function mesh_faces(model::SpatialVertexModel; buffer::Bool = true)
  mesh = model.mesh
  faces = NTuple{3,Int}[]
  for T in DelaunayTriangulation.each_solid_triangle(mesh.tri)
    i, j, k = DelaunayTriangulation.triangle_vertices(T)
    f = (mesh.id2loc[i], mesh.id2loc[j], mesh.id2loc[k])
    buffer || any(t -> model.vertex[t].nobs > 0, f) || continue
    push!(faces, f)
  end
  return [f[c] for f in faces, c in 1:3]
end

"""
    vertex_means(model, x; xN) -> Vector

The mean of each vertex's component for covariates `x` (and `xN`, if the model has shared
coefficients). The predicted mean at a location is the barycentric average of these values,
so a surface coloured by them shows the prediction exactly.
"""
function vertex_means(model::SpatialVertexModel, x::AbstractVector; xN::AbstractVector = zeros(nvar_shared(model)))
  _check_covariates(model, x, xN)
  offset = dot(xN, model.beta_N)
  return [mean(create_component(v.family, v.link, dot(x, v.beta) + offset, user_dispersion(v)))
          for v in eachvertex(model)]
end

"""
    vertex_means_ci(model, boot, x; xN)

Basic bootstrap intervals for `vertex_means(model, x; xN)`, from the replicates of a
`bootstrap(...; keep = true)` result. Returns `(; estimate, bias, lb, ub)` per vertex.
"""
function vertex_means_ci(model::SpatialVertexModel, boot, x::AbstractVector; xN::AbstractVector = zeros(nvar_shared(model)))
  _check_covariates(model, x, xN)
  boot.beta.data === nothing && throw(ArgumentError(
    "Prediction intervals need the bootstrap replicates: run `bootstrap(...; keep = true)`."))
  Bb, BNb = boot.beta.data, boot.beta_N.data
  nrep = size(Bb, 3)
  family, link = get_family(model), get_link(model)
  M = zeros(nvertices(model), nrep)
  for b in 1:nrep
    offset = dot(xN, view(BNb, :, b))
    disp = boot.scale === nothing ? 1.0 : boot.scale.data[b]
    for j in axes(M, 1)
      M[j, b] = mean(create_component(family, link, dot(x, view(Bb, :, j, b)) + offset, disp))
    end
  end
  ci = bootstrap_ci(vertex_means(model, x; xN), M, boot.alpha, false)
  return (; ci.estimate, ci.bias, ci.lb, ci.ub)
end

function _check_covariates(model, x, xN)
  length(x) == nvar(model) || throw(DimensionMismatch(
    "The model has $(nvar(model)) spatial covariates; got length(x) = $(length(x))."))
  length(xN) == nvar_shared(model) || throw(DimensionMismatch(
    "The model has $(nvar_shared(model)) shared covariates; got length(xN) = $(length(xN))."))
  return nothing
end

"""
    residuals(model, y, X, S; XN, kind = :pit)

Residuals of `y`: `kind = :pit` gives PIT residuals on the standard normal scale (see
`pit_residuals`), `kind = :response` gives `y - predict(model, X, S; XN)`.
"""
function residuals(model::SpatialVertexModel, y, X, S; XN = zeros(eltype(X), size(X, 1), 0), kind::Symbol = :pit)
  kind === :pit && return pit_residuals(model, y, X, S; XN)
  kind === :response && return y .- predict(model, X, S; XN)
  throw(ArgumentError("kind must be :pit or :response, got $(repr(kind))."))
end

"""
    face_means(model, S, z; buffer = true) -> (faces, means)

Mean of `z` over the observations at locations `S` (2 × n) in each triangle of
`mesh_faces(model; buffer)`; `NaN` for triangles without observations.
"""
function face_means(model::SpatialVertexModel, S, z; buffer::Bool = true)
  size(S, 2) == length(z) || throw(DimensionMismatch("S has $(size(S, 2)) columns but z has $(length(z)) entries."))
  F = mesh_faces(model; buffer)
  key = Dict(Tuple(sort(F[t, :])) => t for t in axes(F, 1))
  total, count = zeros(size(F, 1)), zeros(Int, size(F, 1))
  for i in eachindex(z)
    t = get(key, locate(model.mesh, view(S, :, i)), 0)
    t == 0 && continue
    total[t] += z[i]
    count[t] += 1
  end
  return F, [count[t] > 0 ? total[t] / count[t] : NaN for t in eachindex(total)]
end

"""
    semivariogram(S, z; nbins = 20, maxdist) -> (; distance, gamma, npairs)

Empirical (Matheron) semivariogram of `z` at locations `S` (2 × n) from all pairs closer than
`maxdist`, in `nbins` equal-width distance bins: `gamma` is half the mean squared difference
in each bin and `distance` the mean pair distance (`NaN` for empty bins). `maxdist` defaults
to a third of the diagonal of the bounding box of `S`. The cost grows with n²; subsample
large data first.
"""
function semivariogram(S::AbstractMatrix, z::AbstractVector; nbins::Int = 20, maxdist::Real = default_maxdist(S))
  n = length(z)
  size(S) == (2, n) || throw(DimensionMismatch("S must be 2 × $(n); got $(size(S))."))
  nbins > 0 || throw(ArgumentError("nbins must be positive; got $(nbins)."))
  maxdist > 0 || throw(ArgumentError("maxdist must be positive; got $(maxdist)."))
  width = maxdist / nbins
  dsum, gsum, npairs = zeros(nbins), zeros(nbins), zeros(Int, nbins)
  @inbounds for j in 2:n, i in 1:j-1
    d = hypot(S[1, i] - S[1, j], S[2, i] - S[2, j])
    d < maxdist || continue
    b = min(nbins, floor(Int, d / width) + 1)
    dsum[b] += d
    gsum[b] += abs2(z[i] - z[j])
    npairs[b] += 1
  end
  distance = [npairs[b] > 0 ? dsum[b] / npairs[b] : NaN for b in 1:nbins]
  gamma = [npairs[b] > 0 ? gsum[b] / (2 * npairs[b]) : NaN for b in 1:nbins]
  return (; distance, gamma, npairs)
end

default_maxdist(S) = hypot(-(reverse(extrema(view(S, 1, :)))...), -(reverse(extrema(view(S, 2, :)))...)) / 3

"""
    semivariogram_data(model, y, X, S; XN, kind = :pit, npoints = 2000, rng, nbins = 20, maxdist)

Semivariograms of the data `y` and of its residuals (`kind` as in `residuals`), from the same
random subsample of `npoints` observations. Returns `(; data, residuals, kind, npoints, maxdist)`.
"""
function semivariogram_data(model::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    kind::Symbol = :pit,
    npoints::Int = 2000,
    rng::AbstractRNG = default_rng(),
    nbins::Int = 20,
    maxdist::Real = default_maxdist(S),
  )
  #
  n = length(y)
  idx = n <= npoints ? collect(1:n) : sort!(randperm(rng, n)[1:npoints])
  ys, Xs, Ss, XNs = y[idx], X[idx, :], S[:, idx], XN[idx, :]
  r = residuals(model, ys, Xs, Ss; XN = XNs, kind)
  return (;
    data = semivariogram(Ss, ys; nbins, maxdist),
    residuals = semivariogram(Ss, r; nbins, maxdist),
    kind, npoints = length(idx), maxdist,
  )
end

"""
    qq_data(r) -> (; theoretical, sample)

Points of a normal Q-Q plot: standard normal quantiles at `(i - 1/2)/n` and the sorted `r`.
"""
function qq_data(r::AbstractVector)
  n = length(r)
  return (; theoretical = [quantile(Normal(), (i - 0.5) / n) for i in 1:n], sample = sort(r))
end

#
# Figures (methods are added by the Makie extension)
#
const _MAKIE_HINT = "Plotting needs Makie: load a backend first, e.g. `using CairoMakie`."

"""
    plot_coefficients(model; boot = nothing, coef = 1:p, names, buffer = true, wireframe = true)

Maps of the vertex coefficient surfaces, one row per coefficient in `coef`. With a `bootstrap`
result `boot`, each row shows the lower bound, the estimate and the upper bound on one colour
scale. The scale covers the vertices with observations; values beyond it (usually in the
buffer) take the end colours. `buffer = false` hides triangles where no vertex has
observations; `wireframe = false` hides the mesh edges. Requires Makie.
"""
function plot_coefficients end

"""
    plot_vertices(model; coef = 1, name, buffer = true)

The mesh with each vertex coloured by its coefficient `coef`; vertices without observations
are drawn as open circles. Requires Makie.
"""
function plot_vertices end

"""
    plot_prediction(model, x; xN, boot = nothing, buffer = true, wireframe = true)

Map of the predicted mean for fixed covariates `x` (and `xN`). With a
`bootstrap(...; keep = true)` result `boot`, shows the lower bound, the estimate and the upper
bound on one colour scale, set as in `plot_coefficients`. Requires Makie.
"""
function plot_prediction end

"""
    plot_observed(model, y, X, S; XN)

Predicted mean against observed response, with the 1:1 line. Requires Makie.
"""
function plot_observed end

"""
    plot_residuals(model, y, X, S; XN, kind = :pit, aggregate = :none, buffer = true)

Map of residuals (`kind` as in `residuals`) at the observation locations. With
`aggregate = :triangle`, each triangle is coloured by the mean residual of its observations
instead, which suits very large data; triangles inside the data region with no observations
are hatched. Requires Makie.
"""
function plot_residuals end

"""
    plot_pit(model, y, X, S; XN)

Normal Q-Q plot of the PIT residuals. Requires Makie.
"""
function plot_pit end

"""
    plot_semivariogram(model, y, X, S; XN, kind = :pit, npoints = 2000, rng, nbins = 20, maxdist)

Empirical semivariograms of the data and of the residuals, side by side; see
`semivariogram_data`. Requires Makie.
"""
function plot_semivariogram end

"""
    plot_cv(results)

Validation score against `lambda` from a `cv` result: the mean over folds, each fold, and the
selected `lambda`. Requires Makie.
"""
function plot_cv end

# Without the extension, say how to load it; with it, the arguments did not match any method.
function _no_plot_method(f, args)
  Base.get_extension(@__MODULE__, :SpatialRegressionMakieExt) === nothing || throw(MethodError(f, args))
  error(_MAKIE_HINT * " If a Makie backend is already loaded, the SpatialRegressionMakieExt " *
    "extension did not load: check the [weakdeps] and [extensions] entries in Project.toml and " *
    "look for an extension error in the output of `using`.")
end

for f in (:plot_coefficients, :plot_vertices, :plot_prediction, :plot_observed,
          :plot_residuals, :plot_pit, :plot_semivariogram, :plot_cv)
  @eval $f(args...; kwargs...) = _no_plot_method($f, args)
end
