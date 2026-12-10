module SpatialRegressionMakieExt

using Makie
using Statistics: quantile
using SpatialRegression
using SpatialRegression: SpatialVertexModel, mesh_faces, vertex_means, vertex_means_ci,
  residuals, face_means, semivariogram_data, qq_data, vertex_locations, param_vertex_coeff,
  nvar, get_family, predict, pit_residuals
import SpatialRegression: plot_coefficients, plot_vertices, plot_prediction, plot_observed,
  plot_residuals, plot_pit, plot_semivariogram, plot_cv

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
const PANEL = 320   # panel size in pixels

_points(model) = permutedims(vertex_locations(model))   # V × 2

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

_map_axis(pos, title) = Axis(pos; title, aspect = DataAspect(), titlefont = :regular,
  xgridvisible = false, ygridvisible = false)

# Rows of panels (lower | estimate | upper, or estimate alone), one colour scale per row.
# The scale is set by the vertices with observations; buffer values beyond it are clipped,
# so the wide bounds in the buffer do not wash out the data region.
function _surface_rows(model, rows; buffer, wireframe, colormap = SEQUENTIAL)
  P, F = _points(model), mesh_faces(model; buffer)
  observed = [v.nobs > 0 for v in model.vertex]
  scale_idx = any(observed) ? findall(observed) : unique(vec(F))
  clip = (; lowclip = colormap[0.0], highclip = colormap[1.0])
  ncol = maximum(r -> length(r.panels), rows)
  fig = Figure(size = (PANEL * ncol + 90, PANEL * length(rows)))
  for (r, row) in enumerate(rows)
    lims = _limits((p.values[scale_idx] for p in row.panels)...)
    for (c, p) in enumerate(row.panels)
      ax = _map_axis(fig[r, c], "$(row.name): $(p.label)")
      mesh!(ax, P, F; color = p.values, colormap, colorrange = lims, clip...)
      wireframe && _wireframe!(ax, P, F)
    end
    Colorbar(fig[r, ncol + 1]; colormap, limits = lims, clip..., label = row.name)
  end
  return fig
end

_band_panels(lb, est, ub) = [(; label = "lower bound", values = lb), (; label = "estimate", values = est),
                             (; label = "upper bound", values = ub)]

function plot_coefficients(model::SpatialVertexModel; boot = nothing, coef = 1:nvar(model),
    names = ["β$(k)" for k in 1:nvar(model)], buffer::Bool = true, wireframe::Bool = true)
  #
  B = param_vertex_coeff(model)
  rows = map(coef) do k
    panels = boot === nothing ? [(; label = "estimate", values = B[k, :])] :
      _band_panels(boot.beta.lb[k, :], B[k, :], boot.beta.ub[k, :])
    (; name = names[k], panels)
  end
  return _surface_rows(model, rows; buffer, wireframe)
end

function plot_prediction(model::SpatialVertexModel, x::AbstractVector;
    xN::AbstractVector = zeros(length(model.beta_N)), boot = nothing, buffer::Bool = true,
    wireframe::Bool = true)
  #
  panels = if boot === nothing
    [(; label = "estimate", values = vertex_means(model, x; xN))]
  else
    ci = vertex_means_ci(model, boot, x; xN)
    _band_panels(ci.lb, ci.estimate, ci.ub)
  end
  return _surface_rows(model, [(; name = "predicted mean", panels)]; buffer, wireframe)
end

function plot_vertices(model::SpatialVertexModel; coef::Int = 1, name = "β$(coef)", buffer::Bool = true)
  P, F = _points(model), mesh_faces(model; buffer)
  used = falses(size(P, 1)); used[vec(F)] .= true
  values = param_vertex_coeff(model)[coef, :]
  observed = [v.nobs > 0 for v in model.vertex]
  fill_idx, open_idx = findall(observed .& used), findall(.!observed .& used)
  lims = _limits(values[fill_idx])
  fig = Figure(size = (PANEL + 90, PANEL + 40))
  ax = _map_axis(fig[1, 1], "$(name) at the vertices")
  _wireframe!(ax, P, F)
  scatter!(ax, P[open_idx, 1], P[open_idx, 2]; color = :transparent, strokecolor = INK_SECONDARY,
    strokewidth = 1, markersize = 8)
  scatter!(ax, P[fill_idx, 1], P[fill_idx, 2]; color = values[fill_idx], colormap = SEQUENTIAL,
    colorrange = lims, strokecolor = SURFACE, strokewidth = 1, markersize = 9)
  Colorbar(fig[1, 2]; colormap = SEQUENTIAL, limits = lims, label = name)
  if !isempty(open_idx)
    entries = [MarkerElement(marker = :circle, color = SEQUENTIAL[0.6], strokecolor = SURFACE, strokewidth = 1, markersize = 9),
               MarkerElement(marker = :circle, color = :transparent, strokecolor = INK_SECONDARY, strokewidth = 1, markersize = 8)]
    Legend(fig[2, 1], entries, ["with observations", "no observations"];
      orientation = :horizontal, framevisible = false, tellheight = true)
  end
  return fig
end

function plot_observed(model::SpatialVertexModel, y, X, S; XN = zeros(eltype(X), size(X, 1), 0))
  yhat = predict(model, X, S; XN)
  fig = Figure(size = (PANEL + 40, PANEL + 20))
  ax = Axis(fig[1, 1]; title = "Predicted mean vs observed response", titlefont = :regular,
    xlabel = "observed", ylabel = "predicted mean", aspect = 1)
  ablines!(ax, 0, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
  scatter!(ax, y, yhat; color = (ACCENT, 0.5), markersize = length(y) > 5000 ? 3 : 6)
  return fig
end

function plot_residuals(model::SpatialVertexModel, y, X, S; XN = zeros(eltype(X), size(X, 1), 0),
    kind::Symbol = :pit, aggregate::Symbol = :none, buffer::Bool = true)
  #
  aggregate in (:none, :triangle) || throw(ArgumentError("aggregate must be :none or :triangle, got $(repr(aggregate))."))
  r = residuals(model, y, X, S; XN, kind)
  P, F = _points(model), mesh_faces(model; buffer)
  Fm, z = aggregate === :triangle ? face_means(model, S, r; buffer) : (F, r)
  m = quantile(abs.(filter(isfinite, z)), 0.99)   # symmetric range over what is drawn; the extreme 1% clip
  m = m > 0 ? m : 1.0
  label = kind === :pit ? "PIT residual" : "y − ŷ"
  fig = Figure(size = (PANEL + 90, PANEL))
  title = aggregate === :none ? "Residuals at the observations" : "Mean residual per triangle"
  ax = _map_axis(fig[1, 1], title)
  clip = (; lowclip = DIVERGING[0.0], highclip = DIVERGING[1.0])
  style = (; colormap = DIVERGING, colorrange = (-m, m), clip...)
  if aggregate === :triangle
    # one copy of the vertices per face, so each face gets a single colour
    Pf = P[vec(permutedims(Fm)), :]
    Ff = reshape(1:3size(Fm, 1), 3, :)' |> collect
    mesh!(ax, Pf, Ff; color = repeat(z; inner = 3), nan_color = :transparent, style...)
    # empty triangles inside the data region would read as "mean ≈ 0"; hatch them instead
    observed = [v.nobs > 0 for v in model.vertex]
    holes = [t for t in axes(Fm, 1) if isnan(z[t]) && all(j -> observed[j], view(Fm, t, :))]
    if !isempty(holes)
      tris = [[Point2f(P[j, 1], P[j, 2]) for j in view(Fm, t, :)] for t in holes]
      hatch = Makie.Pattern('/'; width = 1, tilesize = (6, 6), linecolor = INK_SECONDARY,
        background_color = :transparent)
      poly!(ax, tris; color = hatch, strokewidth = 0)
      ax.subtitle = "hatched: no observations inside"
    end
    _wireframe!(ax, P, F)
  else
    _wireframe!(ax, P, F)
    scatter!(ax, view(S, 1, :), view(S, 2, :); color = r, markersize = length(r) > 5000 ? 3 : 6, style...)
  end
  Colorbar(fig[1, 2]; colormap = DIVERGING, limits = (-m, m), clip..., label)
  return fig
end

function plot_pit(model::SpatialVertexModel, y, X, S; XN = zeros(eltype(X), size(X, 1), 0))
  q = qq_data(pit_residuals(model, y, X, S; XN))
  discrete = get_family(model) isa Union{SpatialRegression.Distributions.Bernoulli,
    SpatialRegression.Distributions.Binomial, SpatialRegression.Distributions.Poisson}
  fig = Figure(size = (PANEL + 40, PANEL + 20))
  ax = Axis(fig[1, 1]; title = "Normal Q-Q plot of PIT residuals", titlefont = :regular,
    subtitle = discrete ? "Not randomized: discrete responses show steps" : "",
    xlabel = "standard normal quantile", ylabel = "PIT residual", aspect = 1)
  ablines!(ax, 0, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
  scatter!(ax, q.theoretical, q.sample; color = ACCENT, markersize = length(q.sample) > 5000 ? 3 : 6)
  return fig
end

function plot_semivariogram(model::SpatialVertexModel, y, X, S; kwargs...)
  sv = semivariogram_data(model, y, X, S; kwargs...)
  fig = Figure(size = (2PANEL + 40, PANEL))
  sub = "$(sv.npoints) observations, pairs closer than $(round(sv.maxdist, sigdigits = 3))"
  rlabel = sv.kind === :pit ? "PIT residuals" : "Response residuals"
  for (c, (title, g)) in enumerate((("Data", sv.data), (rlabel, sv.residuals)))
    ax = Axis(fig[1, c]; title, subtitle = sub, titlefont = :regular,
      xlabel = "distance", ylabel = "semivariance")
    if c == 2 && sv.kind === :pit
      hlines!(ax, 1; color = INK_SECONDARY, linestyle = :dash, linewidth = 1)
      text!(ax, 0, 1; text = "variance of N(0, 1)", align = (:left, :bottom), color = INK_SECONDARY, fontsize = 11)
    end
    keep = isfinite.(g.gamma)
    scatterlines!(ax, g.distance[keep], g.gamma[keep]; color = ACCENT, linewidth = 2, markersize = 8)
    ylims!(ax, 0, nothing)
  end
  return fig
end

function plot_cv(results)
  lam, scores = results.grid_lambda, results.score_val
  best = round(results.best_lambda, sigdigits = 3)
  at_edge = results.best_lambda in extrema(lam)
  sub = "best λ = $(best)" * (at_edge ? " (at the edge of the grid; consider extending it)" : "")
  fig = Figure(size = (PANEL + 160, PANEL + 40))
  ax = Axis(fig[1, 1]; title = "Cross validation", subtitle = sub, titlefont = :regular, xscale = log10,
    xlabel = "λ", ylabel = "validation negative log-likelihood")
  for k in axes(scores, 2)
    lines!(ax, lam, scores[:, k]; color = (INK_SECONDARY, 0.35), linewidth = 1,
      label = k == 1 ? "each fold" : nothing)
  end
  scatterlines!(ax, lam, results.cv_scores; color = ACCENT, linewidth = 2, markersize = 8, label = "mean over folds")
  scatter!(ax, [results.best_lambda], [results.best_score]; color = ACCENT, markersize = 14,
    strokecolor = SURFACE, strokewidth = 2, label = "selected λ")
  Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, tellheight = true)
  return fig
end

end # module
