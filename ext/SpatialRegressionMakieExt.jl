module SpatialRegressionMakieExt

using Makie
using Statistics: quantile
using SpatialRegression
using SpatialRegression: SpatialVertexModel, mesh_faces, vertex_means, vertex_means_ci,
  residuals, face_means, vertex_average, surface_grid, surface_values, semivariogram_data,
  qq_data, vertex_locations, param_vertex_coeff, nvar, predict, pit_residuals
import SpatialRegression: plot_coefficients, plot_surface, plot_vertices, plot_prediction,
  plot_observed, plot_residuals, plot_pit, plot_semivariogram, plot_cv

#
# Style: one sequential hue (blue, light → dark) for magnitudes; a blue ↔ red diverging map
# with a gray midpoint for signed residuals; recessive ink for axes, mesh and reference lines.
#
const SEQUENTIAL = cgrad(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
const DIVERGING = cgrad(["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a6a6", "#ec4647", "#a51e1f"])
const ACCENT = Makie.to_color("#257de0")
const INK_SECONDARY = Makie.to_color("#666666")
const MESH_INK = Makie.to_color("#c2c2c2")
const SURFACE = Makie.to_color("#ffffff")
const PANEL = 320   # panel width in pixels

_points(model) = permutedims(vertex_locations(model))   # V × 2

# Default marker size for scatter plots: smaller when there are many points
_markersize(n) = n > 5000 ? 3 : 6

function _wireframe!(ax, P, F)
  segs = Point2f[]
  for t in axes(F, 1), (a, b) in ((1, 2), (2, 3), (3, 1))
    push!(segs, Point2f(P[F[t, a], :]), Point2f(P[F[t, b], :]))
  end
  linesegments!(ax, segs; color = (MESH_INK, 0.6), linewidth = 0.4)
end

# Colour limits over the values that are drawn; never a zero-width range
function _limits(vals...)
  lo = minimum(v -> minimum(filter(isfinite, v); init = Inf), vals)
  hi = maximum(v -> maximum(filter(isfinite, v); init = -Inf), vals)
  isfinite(lo) && isfinite(hi) || return (-1.0, 1.0)
  lo == hi && return (lo - max(1.0, abs(lo)) * 1e-6, hi + max(1.0, abs(hi)) * 1e-6)
  return (lo, hi)
end

# Colour keywords shared by a plot and its colorbar: the caller's keywords override the
# defaults, and the clip colours follow the colormap. The other keywords go to the plot only.
function _style(kwargs, colormap, colorrange)
  kw = values(kwargs)
  cmap = get(kw, :colormap, colormap)
  colors = Makie.to_colormap(cmap)
  style = (; colormap = cmap, colorrange = get(kw, :colorrange, colorrange),
    lowclip = get(kw, :lowclip, first(colors)), highclip = get(kw, :highclip, last(colors)))
  return style, Base.structdiff(kw, NamedTuple{(:colormap, :colorrange, :lowclip, :highclip)})
end

#
# MAP SCAFFOLD
#
# `rows` holds `(; name, style, panels)`; each panel is `(; title, fill!, points!)`, where `fill!`
# and `points!` are optional functions of the axis, drawn below and above the mesh edges. Each
# row gets one colorbar from its `style`. `legend = (entries, labels)` goes below the last row.
# The cells are shaped like the data, so the maps fill them and each colorbar matches its row.
#
function _map_grid(model, rows;
    buffer,
    wireframe = true,
    legend = nothing,
    figure = (;),
    axis = (;),
    colorbar = (;),
  )
  #
  P, F = _points(model), mesh_faces(model; buffer)
  fig = Figure(; figure...)
  nrow, ncol = length(rows), maximum(r -> length(r.panels), rows)
  for (r, row) in enumerate(rows)
    for (c, p) in enumerate(row.panels)
      ax = Axis(fig[r, c]; title = p.title, titlefont = :regular, aspect = DataAspect(),
        xgridvisible = false, ygridvisible = false, axis...)
      haskey(p, :fill!) && p.fill!(ax)
      wireframe && _wireframe!(ax, P, F)
      haskey(p, :points!) && p.points!(ax)
    end
    span = !isnothing(legend) && r == nrow ? (r:r+1) : r   # the last colorbar runs beside the legend
    Colorbar(fig[span, ncol + 1]; row.style..., label = row.name, colorbar...)
  end
  isnothing(legend) || Legend(fig[nrow + 1, 1:ncol], legend...;
    orientation = :horizontal, framevisible = false, tellheight = true)
  (x0, x1), (y0, y1) = extrema(view(P, vec(F), 1)), extrema(view(P, vec(F), 2))
  foreach(c -> colsize!(fig.layout, c, Fixed(PANEL)), 1:ncol)
  foreach(r -> rowsize!(fig.layout, r, Aspect(1, (y1 - y0) / (x1 - x0))), 1:nrow)
  resize_to_layout!(fig)
  return fig
end

# Map rows from rows of `(; name, panels = [(; label, values)])`, one colour scale per row over
# `scale(values)`; `draw(ax, values; kw...)` draws a panel
function _map_rows(rows, scale, draw, kwargs)
  return map(rows) do row
    style, rest = _style(kwargs, SEQUENTIAL, _limits(map(p -> scale(p.values), row.panels)...))
    panels = [(; title = "$(row.name): $(p.label)", fill! = ax -> draw(ax, p.values; style..., rest...))
              for p in row.panels]
    (; row.name, style, panels)
  end
end

_band_panels(lb, est, ub) = [(; label = "lower bound", values = lb), (; label = "estimate", values = est),
                             (; label = "upper bound", values = ub)]

# Vertex coefficients, one row per `coef`, with bootstrap bands when `boot` is given
function _coef_rows(model, coef, names, boot)
  B = param_vertex_coeff(model)
  return map(coef) do k
    panels = isnothing(boot) ? [(; label = "estimate", values = B[k, :])] :
      _band_panels(boot.beta.lb[k, :], B[k, :], boot.beta.ub[k, :])
    (; name = names[k], panels)
  end
end

# Vertex values coloured across the triangles. The scale is set by the vertices with
# observations; buffer values beyond it are clipped, so wide bounds in the buffer do not wash
# out the data region.
function _vertex_maps(model, rows;
    buffer,
    wireframe = true,
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  P, F = _points(model), mesh_faces(model; buffer)
  observed = [v.nobs > 0 for v in model.vertex]
  idx = any(observed) ? findall(observed) : unique(vec(F))
  draw(ax, values; kw...) = mesh!(ax, P, F; color = values, kw...)
  return _map_grid(model, _map_rows(rows, v -> v[idx], draw, kwargs); buffer, wireframe, figure, axis, colorbar)
end

#
# MAPS
#
function plot_coefficients(model::SpatialVertexModel;
    boot = nothing,
    coef = 1:nvar(model),
    names = ["β$(k)" for k in 1:nvar(model)],
    buffer::Bool = true,
    wireframe::Bool = true,
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  rows = _coef_rows(model, coef, names, boot)
  return _vertex_maps(model, rows; buffer, wireframe, figure, axis, colorbar, kwargs...)
end

function plot_surface(model::SpatialVertexModel;
    boot = nothing,
    coef = 1:nvar(model),
    names = ["β$(k)" for k in 1:nvar(model)],
    resolution::Int = 200,
    buffer::Bool = false,
    wireframe::Bool = false,
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  grid = surface_grid(model; resolution, buffer)
  rows = map(_coef_rows(model, coef, names, boot)) do row
    (; row.name, panels = [(; p.label, values = surface_values(grid, p.values)) for p in row.panels])
  end
  draw(ax, Z; kw...) = heatmap!(ax, grid.xs, grid.ys, Z; nan_color = :transparent, kw...)
  return _map_grid(model, _map_rows(rows, identity, draw, kwargs); buffer, wireframe, figure, axis, colorbar)
end

function plot_prediction(model::SpatialVertexModel, x::AbstractVector;
    xN::AbstractVector = zeros(length(model.beta_N)),
    boot = nothing,
    buffer::Bool = true,
    wireframe::Bool = true,
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  panels = if isnothing(boot)
    [(; label = "estimate", values = vertex_means(model, x; xN))]
  else
    ci = vertex_means_ci(model, boot, x; xN)
    _band_panels(ci.lb, ci.estimate, ci.ub)
  end
  rows = [(; name = "predicted mean", panels)]
  return _vertex_maps(model, rows; buffer, wireframe, figure, axis, colorbar, kwargs...)
end

function plot_vertices(model::SpatialVertexModel;
    coef::Int = 1,
    name = "β$(coef)",
    buffer::Bool = true,
    wireframe::Bool = true,
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  P = _points(model)
  used = falses(size(P, 1)); used[vec(mesh_faces(model; buffer))] .= true
  values = param_vertex_coeff(model)[coef, :]
  observed = [v.nobs > 0 for v in model.vertex]
  fill_idx, open_idx = findall(observed .& used), findall(.!observed .& used)
  style, rest = _style(kwargs, SEQUENTIAL, _limits(values[fill_idx]))
  rest = merge((; markersize = 9, strokewidth = 0), rest)
  function points!(ax)
    scatter!(ax, P[open_idx, 1], P[open_idx, 2]; color = :transparent, strokecolor = INK_SECONDARY,
      strokewidth = 1, markersize = rest.markersize)
    scatter!(ax, P[fill_idx, 1], P[fill_idx, 2]; color = values[fill_idx], style..., rest...)
  end
  legend = isempty(open_idx) ? nothing : (
    [MarkerElement(marker = :circle, color = SEQUENTIAL[0.6], strokewidth = 0, markersize = 9),
     MarkerElement(marker = :circle, color = :transparent, strokecolor = INK_SECONDARY, strokewidth = 1, markersize = 9)],
    ["with observations", "no observations"])
  rows = [(; name, style, panels = [(; title = "$(name) at the vertices", points!)])]
  return _map_grid(model, rows; buffer, wireframe, legend, figure, axis, colorbar)
end

function plot_residuals(model::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    kind::Symbol = :pit,
    aggregate::Symbol = :none,
    buffer::Bool = true,
    wireframe::Bool = true,
    rng = SpatialRegression.default_rng(),
    figure = (;),
    axis = (;),
    colorbar = (;),
    kwargs...
  )
  #
  aggregate in (:none, :triangle, :vertex) ||
    throw(ArgumentError("aggregate must be :none, :triangle or :vertex, got $(repr(aggregate))."))
  r = residuals(model, y, X, S; XN, kind, rng)
  P, F = _points(model), mesh_faces(model; buffer)
  Fm, z = aggregate == :triangle ? face_means(model, S, r; buffer) :
          aggregate == :vertex ? (F, vertex_average(model, S, r)) : (F, r)
  m = quantile(abs.(filter(isfinite, z)), 0.99)   # symmetric range over what is drawn; the extreme 1% clip
  style, rest = _style(kwargs, DIVERGING, m > 0 ? (-m, m) : (-1.0, 1.0))

  # one copy of the vertices per face, so each face gets a single colour; empty triangles
  # inside the data region would read as "mean ≈ 0", so they are hatched instead
  function faces!(ax)
    Pf = P[vec(permutedims(Fm)), :]
    Ff = collect(reshape(1:3size(Fm, 1), 3, :)')
    mesh!(ax, Pf, Ff; color = repeat(z; inner = 3), nan_color = :transparent, style..., rest...)
    observed = [v.nobs > 0 for v in model.vertex]
    holes = [t for t in axes(Fm, 1) if isnan(z[t]) && all(j -> observed[j], view(Fm, t, :))]
    isempty(holes) && return
    tris = [[Point2f(P[j, 1], P[j, 2]) for j in view(Fm, t, :)] for t in holes]
    hatch = Makie.Pattern('/'; width = 1, tilesize = (6, 6), linecolor = INK_SECONDARY,
      background_color = :transparent)
    poly!(ax, tris; color = hatch, strokewidth = 0)
    ax.subtitle = "hatched: no observations inside"
  end

  panel = if aggregate == :none
    (; title = "Residuals at the observations", points! = ax -> scatter!(ax, view(S, 1, :), view(S, 2, :);
      color = r, markersize = _markersize(length(r)), style..., rest...))
  elseif aggregate == :triangle
    (; title = "Mean residual per triangle", fill! = faces!)
  else
    (; title = "Residuals averaged at the vertices",
      fill! = ax -> mesh!(ax, P, F; color = z, nan_color = :transparent, style..., rest...))
  end
  rows = [(; name = kind == :pit ? "PIT residual" : "y − ŷ", style, panels = [panel])]
  return _map_grid(model, rows; buffer, wireframe, figure, axis, colorbar)
end

#
# OTHER FIGURES
#
function plot_observed(model::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    figure = (;),
    axis = (;),
    kwargs...
  )
  #
  yhat = predict(model, X, S; XN)
  fig = Figure(; figure...)
  ax = Axis(fig[1, 1]; title = "Predicted mean vs observed response", titlefont = :regular,
    xlabel = "observed", ylabel = "predicted mean", aspect = 1, width = PANEL, height = PANEL, axis...)
  ablines!(ax, 0, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
  scatter!(ax, y, yhat; color = (ACCENT, 0.5), markersize = _markersize(length(y)), kwargs...)
  resize_to_layout!(fig)
  return fig
end

function plot_pit(model::SpatialVertexModel, y, X, S;
    XN = zeros(eltype(X), size(X, 1), 0),
    rng = SpatialRegression.default_rng(),
    figure = (;),
    axis = (;),
    kwargs...
  )
  #
  q = qq_data(pit_residuals(model, y, X, S; XN, rng))
  fig = Figure(; figure...)
  ax = Axis(fig[1, 1]; title = "Normal Q-Q plot of PIT residuals", titlefont = :regular,
    xlabel = "standard normal quantile", ylabel = "PIT residual", aspect = 1,
    width = PANEL, height = PANEL, axis...)
  ablines!(ax, 0, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
  scatter!(ax, q.theoretical, q.sample; color = ACCENT, markersize = _markersize(length(q.sample)), kwargs...)
  resize_to_layout!(fig)
  return fig
end

function plot_semivariogram(model::SpatialVertexModel, y, X, S;
    figure = (;),
    axis = (;),
    kwargs...
  )
  #
  sv = semivariogram_data(model, y, X, S; kwargs...)
  fig = Figure(; figure...)
  sub = "$(sv.npoints) observations, pairs closer than $(round(sv.maxdist, sigdigits = 3))"
  rlabel = sv.kind == :pit ? "PIT residuals" : "Response residuals"
  for (c, (title, g)) in enumerate((("Data", sv.data), (rlabel, sv.residuals)))
    ax = Axis(fig[1, c]; title, subtitle = sub, titlefont = :regular, xlabel = "distance",
      ylabel = "semivariance", width = PANEL, height = 3PANEL ÷ 4, axis...)
    if c == 2 && sv.kind == :pit
      hlines!(ax, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
      text!(ax, 0, 1; text = "variance of N(0, 1)", align = (:left, :bottom), color = INK_SECONDARY, fontsize = 11)
    end
    keep = isfinite.(g.gamma)
    scatterlines!(ax, g.distance[keep], g.gamma[keep]; color = ACCENT, linewidth = 2, markersize = 8)
    ylims!(ax, 0, nothing)
  end
  resize_to_layout!(fig)
  return fig
end

function plot_cv(results;
    figure = (;),
    axis = (;),
  )
  #
  lam, scores = results.grid_lambda, results.score_val
  best = round(results.best_lambda, sigdigits = 3)
  at_edge = results.best_lambda in extrema(lam)
  sub = "best λ = $(best)" * (at_edge ? " (at the edge of the grid; consider extending it)" : "")
  fig = Figure(; figure...)
  ax = Axis(fig[1, 1]; title = "Cross validation", subtitle = sub, titlefont = :regular, xscale = log10,
    xlabel = "λ", ylabel = "validation negative log-likelihood", width = PANEL + 120,
    height = 3PANEL ÷ 4, axis...)
  for k in axes(scores, 2)
    lines!(ax, lam, scores[:, k]; color = (INK_SECONDARY, 0.35), linewidth = 1,
      label = k == 1 ? "each fold" : nothing)
  end
  scatterlines!(ax, lam, results.cv_scores; color = ACCENT, linewidth = 2, markersize = 8, label = "mean over folds")
  scatter!(ax, [results.best_lambda], [results.best_score]; color = ACCENT, markersize = 14,
    strokecolor = SURFACE, strokewidth = 2, label = "selected λ")
  Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, tellheight = true)
  resize_to_layout!(fig)
  return fig
end

end # module
