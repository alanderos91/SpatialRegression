#
# PLOTTING HELPERS
#
"""
    mesh_faces(model; buffer = true)

The solid triangles of the model's mesh as a T × 3 matrix. Each entry is the
vertex positions in `model.vertex`.

With `buffer = false`, triangles where no vertex has observations are dropped.
"""
function mesh_faces(model::SpatialVertexModel;
    buffer::Bool = true,
  )
  #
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
    vertex_means(model, x; xN)

The mean of each vertex's component for covariates `x` (and `xN`, if the model
has shared coefficients).
"""
function vertex_means(model::SpatialVertexModel, x::AbstractVector;
    xN::AbstractVector = zeros(nvar_shared(model)),
  )
  #
  _check_covariates(model, x, xN)
  family, link, itr = get_family(model), get_link(model), eachvertex(model)
  offset = dot(xN, model.beta_N)
  vmeans = zeros(length(itr))
  for (j, v) in enumerate(itr)
    mu = dot(x, v.beta) + offset
    vmeans[j] = mean(create_component(family, link, mu, user_dispersion(v)))
  end
  return vmeans
end

"""
    vertex_means_ci(model, boot, x; xN)

Basic bootstrap intervals for `vertex_means(model, x; xN)`, from the replicates
of a `bootstrap(...; keep = true)` result.

Returns `(; estimate, bias, lb, ub)` per vertex.
"""
function vertex_means_ci(model::SpatialVertexModel, boot, x::AbstractVector;
    xN::AbstractVector = zeros(nvar_shared(model)),
  )
  #
  _check_covariates(model, x, xN)
  if isnothing(boot.beta.data)
    throw(ArgumentError(
      "Prediction intervals require bootstrap replicates. run `bootstrap(...;keep = true)`."
    ))
  end
  Bb, BNb = boot.beta.data, boot.beta_N.data
  nrep = size(Bb, 3)
  family, link = get_family(model), get_link(model)
  M = zeros(nvertices(model), nrep)
  for b in 1:nrep
    offset = dot(xN, view(BNb, :, b))
    disp = isnothing(boot.scale) ? 1.0 : boot.scale.data[b]
    for j in axes(M, 1)
      mu = dot(x, view(Bb, :, j, b)) + offset
      M[j, b] = mean(create_component(family, link, mu, disp))
    end
  end
  ci = bootstrap_ci(vertex_means(model, x; xN), M, boot.alpha, false)
  return (; ci.estimate, ci.bias, ci.lb, ci.ub)
end

function _check_covariates(model, x, xN)
  if length(x) != nvar(model)
    throw(DimensionMismatch(
      "The model has $(nvar(model)) spatial covariates; got length(x) = $(length(x))."
    ))
  end
  if length(xN) != nvar_shared(model)
    throw(DimensionMismatch(
      "The model has $(nvar_shared(model)) shared covariates; got length(xN) = $(length(xN))."
    ))
  end
  return nothing
end

"""
    surface_grid(model; resolution = 200, buffer = false)

Generate a regular grid over the model's mesh.

Returns a `NamedTuple` with the following fields:

- `xs` and `ys`: 2D coordinates for each point in the grid.
- `tri`: Each entry `tri[:,i,j]` represents the vertices of the triangle
  containing a point `(xs[i], ys[j])`. `tri` is 0 if a point is outside the
  mesh and, if `buffer = false`, in triangles in which vertices lack data.
- `alpha`: Each entry `alpha[:,i,j]` reprsents the barycentric coordinates of a
  point `(xs[i], ys[j])`. 

The longer side of the bounding box gets `resolution` points.
See also [`surface_values`](@ref).
"""
function surface_grid(model::SpatialVertexModel;
    resolution::Int = 200,
    buffer::Bool = false,
  )
  #
  if resolution <= 1
    throw(ArgumentError("resolution must be at least 2; got $(resolution)."))
  end
  P, F = vertex_locations(model), mesh_faces(model; buffer)
  (x0, x1), (y0, y1) = extrema(view(P, 1, vec(F))), extrema(view(P, 2, vec(F)))
  h = max(x1 - x0, y1 - y0) / (resolution - 1)
  xs = range(x0, x1; length = round(Int, (x1 - x0) / h) + 1)
  ys = range(y0, y1; length = round(Int, (y1 - y0) / h) + 1)
  tri = zeros(Int, 3, length(xs), length(ys))
  alpha = zeros(3, length(xs), length(ys))
  observed = [v.nobs > 0 for v in eachvertex(model)]
  a, V = zeros(3), zeros(2, 3)
  for (j, y) in enumerate(ys), (i, x) in enumerate(xs)
    s = SVector(x, y)
    is_inside_mesh(model.mesh.tri, s) || continue
    t = locate_barycentric!(a, V, model.mesh, s)
    buffer || any(k -> observed[k], t) || continue
    tri[:, i, j] .= t
    alpha[:, i, j] .= a
  end
  return (; xs, ys, tri, alpha)
end

"""
    surface_values(grid, values)

Barycentric interpolation of the vertex `values` across a `grid`.
Evaluates to `NaN` if a grid point is not covered.

- With `values = B[k, :]` this is the coefficient surface.
- With `vertex_means(model, x)` it is the predicted mean.
"""
function surface_values(grid, values::AbstractVector)
  Z = fill(NaN, length(grid.xs), length(grid.ys))
  for I in CartesianIndices(Z)
    iszero(grid.tri[1, I]) && continue
    Z[I] = sum(k -> grid.alpha[k, I] * values[grid.tri[k, I]], 1:3)
  end
  return Z
end

"""
    residuals(model, y, X, S; XN, kind = :pit, rng = default_rng())

Residuals of `y` under the fitted `model`.

- `kind = :pit` gives PIT residuals on the standard normal scale.
  See [`pit_residuals`](@ref) for additional details.
- `kind = :response` gives `y - predict(model, X, S; XN)`.
"""
function residuals(model::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    kind::Symbol = :pit,
    rng::AbstractRNG = default_rng(),
  )
  #
  kind == :pit && return pit_residuals(model, y, X, S; XN, rng)
  kind == :response && return y .- predict(model, X, S; XN)
  throw(ArgumentError("kind must be :pit or :response, got $(repr(kind))."))
end

"""
    face_means(model, S, z; buffer = true)

Mean of `z` over the observations at locations `S` (2 × n) in each triangle of
`mesh_faces(model; buffer)`. Has `NaN` for triangles without observations.
"""
function face_means(model::SpatialVertexModel, S, z;
    buffer::Bool = true,
  )
  #
  if size(S, 2) != length(z)
    throw(DimensionMismatch(
      "S has $(size(S, 2)) columns but z has $(length(z)) entries."
    ))
  end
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
    vertex_average(model, S, z) -> Vector

Average of `z` at each vertex, weighting each observation by its barycentric 
coordinate for that vertex; i.e. `∑ᵢ αᵢⱼ zᵢ / ∑ᵢ αᵢⱼ`, a local average with a
tent-shaped kernel. `NaN` at vertices without data.

Interpolating `z̄` across the triangles gives a smoothed surface.
Observations outside the mesh and non-finite `z` are skipped.
"""
function vertex_average(model::SpatialVertexModel, S, z)
  size(S, 2) == length(z) || throw(DimensionMismatch("S has $(size(S, 2)) columns but z has $(length(z)) entries."))
  total, wsum = zeros(nvertices(model)), zeros(nvertices(model))
  a, V = zeros(3), zeros(2, 3)
  for i in eachindex(z)
    s = view(S, :, i)
    isfinite(z[i]) && is_inside_mesh(model.mesh.tri, s) || continue
    for (k, j) in enumerate(locate_barycentric!(a, V, model.mesh, s))
      total[j] += a[k] * z[i]
      wsum[j] += a[k]
    end
  end
  return [w > 0 ? t / w : NaN for (t, w) in zip(total, wsum)]
end

"""
    semivariogram(S, z; nbins = 20, maxdist) -> (; distance, gamma, npairs)

Empirical (Matheron) semivariogram of `z` at locations `S` (2 × n) from all 
pairs closer than `maxdist`, in `nbins` equal-width distance bins:

- `gamma` is half the mean squared difference in each bin.
- `distance` the mean pair distance (`NaN` for empty bins).
- `maxdist` defaults to a third of the diagonal of the bounding box of `S`.

Cost scales as O(n²). Subsample large data with [`semivariogram_data`](@ref).
"""
function semivariogram(S::AbstractMatrix, z::AbstractVector;
    nbins::Int = 20,
    maxdist::Real = default_maxdist(S),
  )
  #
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

function default_maxdist(S)
  a = -(reverse(extrema(view(S, 1, :)))...)
  b = -(reverse(extrema(view(S, 2, :)))...)
  return hypot(a, b) / 3
end

"""
    semivariogram_data(model, y, X, S; XN, kind = :pit, npoints = 2000, rng, 
      nbins = 20, maxdist)

Semivariograms of the data `y` and the model's residuals, from a random 
subsample of `npoints` observations. See also [`residuals`](@ref).

Returns `(; data, residuals, kind, npoints, maxdist)`.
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
  r = residuals(model, ys, Xs, Ss; XN = XNs, kind, rng)
  return (;
    data = semivariogram(Ss, ys; nbins, maxdist),
    residuals = semivariogram(Ss, r; nbins, maxdist),
    kind, npoints = length(idx), maxdist,
  )
end

"""
    qq_data(r)

Points of a normal Q-Q plot: standard normal quantiles at `(i - 1/2)/n` and the
sorted vector `r` of length `n`.

Return a `NamedTuple` of the form `(; theoretical, sample)`.
"""
function qq_data(r::AbstractVector)
  n = length(r)
  return (; theoretical = [quantile(Normal(), (i - 0.5) / n) for i in 1:n], sample = sort(r))
end
#
# FIGURES: Methods are added by the Makie extension.
#
# Every figure takes the same customization keywords:
#   figure = (;)    merged into `Figure(...)`
#   axis = (;)      merged into each `Axis(...)`
#   colorbar = (;)  merged into each `Colorbar(...)` (map figures)
#   kwargs...       any other keyword goes to the main plot call;
#                   e.g. (`markersize`, `colormap`, `colorrange`, ...)
#
const _MAKIE_HINT_ = 
  "Requires Makie: load a backend first, e.g. `using CairoMakie`."

"""
    plot_coefficients(model; boot = nothing, coef = 1:p, names, buffer = true, 
      wireframe = true, figure, axis, colorbar, kwargs...)

Maps of the vertex coefficients, one row per coefficient in `coef`, colored
across each triangle from its vertices. With a `bootstrap` result `boot`, each
row shows the lower bound, the estimate and the upper bound on a shared color scale.

- `buffer = false`: hide values on triangles without data.
- `wireframe = false`: hide the mesh edges.

See [`plot_surface`](@ref) for the same surfaces evaluated on a grid.
"""
function plot_coefficients end

"""
    plot_surface(model; boot = nothing, coef = 1:p, names, resolution = 200,
      buffer = false, wireframe = false, figure, axis, colorbar, kwargs...)

Maps of `β(s)`, the barycentric interpolation of the vertex coefficients,
evaluated on a grid and drawn as heatmaps. Displays one row per coefficient in
`coef`. With a `bootstrap` result `boot`, each row includes bootstrap bands as
in `plot_coefficients`.

- `buffer = false`: hide values on triangles without data.
- `wireframe = false`: hide the mesh edges.

See [`surface_grid`](@ref) for a smoothed alternative.
"""
function plot_surface end

"""
    plot_vertices(model; coef = 1, name, buffer = true, wireframe = true, 
      figure, axis, colorbar, kwargs...)

Plot the mesh with each vertex colored by its coefficient `coef`. Vertices
without observations are drawn as open circles.

- `buffer = false`: hide values on triangles without data.
- `wireframe = false`: hide the mesh edges.
"""
function plot_vertices end

"""
    plot_prediction(model, x; xN, boot = nothing, buffer = true,
      wireframe = true, figure, axis, colorbar, kwargs...)

Map of the predicted mean for fixed covariates `x` (and `xN`). With a 
`bootstrap` result `boot`, each row includes bootstrap bands as in 
`plot_coefficients`.

- `buffer = false`: hide values on triangles without data.
- `wireframe = false`: hide the mesh edges.
"""
function plot_prediction end

"""
    plot_observed(model, y, X, S; XN, figure, axis, kwargs...)

Predicted mean against the observed response.
"""
function plot_observed end

"""
    plot_residuals(model, y, X, S; XN, kind = :pit, aggregate = :none,
      buffer = true, wireframe = true, rng, figure, axis, colorbar, kwargs...)

Map of residuals with optional aggregation (suitable for large data):

- `aggregate = :none`: Plot each residual at its observation location.
- `aggregate = :triangle`: Color each triangle by the mean residual of its 
    observations. Triangles without observations are hatched.
- `aggregate = :vertex`: a smooth surface, interpolated from barycentric 
    residual averages at the vertices (see [`vertex_average`](@ref)).

See [`residuals`](@ref) for different `kind` options.

- `buffer = false`: hide values on triangles without data.
- `wireframe = false`: hide the mesh edges.
"""
function plot_residuals end

"""
    plot_pit(model, y, X, S; XN, rng, figure, axis, kwargs...)

Normal Q-Q plot of the model's PIT residuals.
"""
function plot_pit end

"""
    plot_semivariogram(model, y, X, S; XN, kind = :pit, npoints = 2000, rng, 
      nbins = 20, maxdist, figure, axis)

Empirical semivariograms of the data and of the residuals, side by side.

See also [`semivariogram_data`](@ref).
"""
function plot_semivariogram end

"""
    plot_cv(results; figure, axis)

Validation score against `lambda` from a `cv` result:

- the mean over folds,
- values for each fold, and
- the selected `lambda` (larger circle).
"""
function plot_cv end

# Without the extension, say how to load it; with it, the arguments did not match any method.
function _no_plot_method(f, args)
  isnothing(Base.get_extension(@__MODULE__, :SpatialRegressionMakieExt)) || throw(MethodError(f, args))
  error(_MAKIE_HINT_)
end

PLOT_INTERFACE = (
  :plot_coefficients, :plot_surface, :plot_vertices,
  :plot_prediction, :plot_observed, :plot_residuals, :plot_pit, :plot_semivariogram,
  :plot_cv
)

for f in PLOT_INTERFACE
  @eval $f(args...; kwargs...) = _no_plot_method($f, args)
end
