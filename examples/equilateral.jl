"""
Benchmarks over an equilateral spatial domain.

Main functions:

- `plot_meshes()`: Plot meshes used in the benchmarks.
- `get_meshes()`: Retrieve meshes used in the benchmarks.
- `run_balanced()`: Run benchmarks. Spatial data are sampled uniformly over domain.

"""
module Equilateral

using LinearAlgebra, Random, Statistics, Distributions, GLM
using DelaunayTriangulation
using SpatialRegression
using CairoMakie
using DataFrames, PrettyTables, CategoricalArrays, Printf
using JLD2
using SpatialRegression: L2Squared, L1Approx, AsymmetricLaplace, ALD
using SparseArrays

LABEL_FONTSIZE = 24
SCALE_FACTOR = 4

function equilateral_refinement(Δ, max_area)
  Δnew = refine!(deepcopy(Δ),
    max_area = max_area,
  )
  return Δnew
end

default_indices(mesh) =
  DelaunayTriangulation.each_solid_vertex(mesh) |> collect |> sort!

"""
    mesh_edges(mesh, k = 1; indices = default_indices(mesh))

Unordered vertex pairs `(j, m)` with `j < m`, given as positions in `indices`,
such that `m` lies in the k-th iterated neighbourhood of `j`.Each undirected
pair appears once. Ghost vertices, and any vertex not listed in `indices`, are
dropped.
"""
function mesh_edges(mesh, k::Integer = 1; indices = default_indices(mesh))
  id2col = Dict(id => j for (j, id) in enumerate(indices))
  edges = Tuple{Int,Int}[]
  for (j, id) in enumerate(indices)
    for other in DelaunayTriangulation.iterated_neighbourhood(mesh, id, k)
      m = get(id2col, other, 0)  # ghost vertices map to 0
      if m > j                   # drops self and keeps each pair once
        push!(edges, (j, m))
      end
    end
  end
  sort!(edges)
  return edges
end

function mesh_weights(f, mesh, k::Integer = 1;
    indices = default_indices(mesh),
    edges = mesh_edges(mesh, k; indices),
  )
  w = Vector{Float64}(undef, length(edges))
  for (e, (j, m)) in enumerate(edges)
    p = DelaunayTriangulation.get_point(mesh, indices[j])
    q = DelaunayTriangulation.get_point(mesh, indices[m])
    w[e] = f(DelaunayTriangulation.dist(p, q))
  end
  return w
end

"""
    forward_difference_matrix(mesh, k = 1; indices = default_indices(mesh),
                              edges = mesh_edges(mesh, k; indices))

Oriented edge-incidence matrix, size |E| x n. Row e = (j, m) has -1 in column j
and +1 in column m, so (D * β)[e] = β[m] - β[j]. Weights are applied by the 
caller in edge space.
"""
function forward_difference_matrix(mesh, k::Integer = 1;
    indices = default_indices(mesh),
    edges = mesh_edges(mesh, k; indices),
  )
  #
  n, ne = length(indices), length(edges)
  rows = repeat(1:ne, inner = 2)
  cols = Vector{Int}(undef, 2ne)
  vals = Vector{Float64}(undef, 2ne)
  for (e, (j, m)) in enumerate(edges)
    cols[2*e-1], vals[2*e-1] = j, -1.0
    cols[2*e], vals[2*e] = m, 1.0
  end
  return sparse(rows, cols, vals, ne, n)
end

"Number of connected components of the graph. Equals the null-space dimension of D'D."
function n_components(n::Integer, edges)
  parent = collect(1:n)
  function find(i)
    while parent[i] != i
      parent[i] = parent[parent[i]]
      i = parent[i]
    end
    return i
  end
  for (j, m) in edges
    rj, rm = find(j), find(m)
    if rj != rm
      parent[rj] = rm
    end
  end
  return count(i -> find(i) == i, 1:n)
end

"""
    check_difference_operator(D, edges)

Sanity checks; throws on failure, returns the number of connected components.
"""
function check_difference_operator(D, edges)
  ne, n = size(D)
  @assert ne == length(edges)
  @assert nnz(D) == 2ne "each row should have exactly two entries"
  @assert all(iszero, D * ones(n)) "constants must be in the null space"
  L = D' * D
  @assert issymmetric(L)
  deg = diag(L)
  @assert all(deg .>= 0)
  if all(deg .> 0)
    @assert nnz(L) == n + 2ne "L should have n + 2|E| nonzeros"
  end
  return n_components(n, edges)
end

function simulate_data(n, p, Δ, family, link; lambda = 1.0, phi = 1.0)
  # Extract graphical structure
  indices = default_indices(Δ)
  vertices = [[get_point(Δ, v)...] for v in indices]
  points = get_points(Δ)
  id2vertex = Dict{Int,Int}(id => j for (j, id) in enumerate(indices))
  edges = mesh_edges(Δ, 1; indices)
  D = forward_difference_matrix(Δ, 1; indices, edges)
  W = mesh_weights(inv, Δ, 1; indices, edges) |> Diagonal
  W.diag .= W.diag / mean(W.diag)
  L = Matrix(transpose(D) * W * D)
  Q = Symmetric(L + 1e-2*I)
  Σb = inv(lambda * Q)

  # Sample from the standard 2-simplex, then convert to Cartesian coords
  A = rand(Dirichlet(ones(3)), n)
  V = [0 1; -sqrt(3)/2 -1/2; sqrt(3)/2 -1/2] |> Transpose |> Matrix{Float64}
  S = SpatialRegression.cartesian(A, V)

  # Simulate responses at each location according to true model
  Bfun(x, y) = -10*sin(7*π*(x + 0.15)) + 10*sin(7*π*y)
  X = 1/p*rand(Uniform(-1, 1), n, p)
  X[:, 1] .= 1
  B = [1//8 * Bfun(s[1], s[2]) for j in 1:p, s in vertices] .+
    permutedims(rand(MvNormal(zeros(length(vertices)), Σb), p))

  y = zeros(n)
  H = MixtureModel[]
  for i in 1:n
    s = @views S[:, i]
    j, k, l = SpatialRegression.locate(Δ, s)
    v1, v2, v3 = points[[j,k,l]]
    j, k, l = id2vertex[j], id2vertex[k], id2vertex[l]
    b1, b2, b3 = @views begin B[:, j], B[:, k], B[:, l] end
    a1, a2, a3 = SpatialRegression.barycentric(s, [v1 v2 v3])
    mixture = @views MixtureModel(
      [
        SpatialRegression.create_component(family, link, dot(X[i, :], b1), phi),
        SpatialRegression.create_component(family, link, dot(X[i, :], b2), phi),
        SpatialRegression.create_component(family, link, dot(X[i, :], b3), phi),
      ],
      [a1, a2, a3]
    )
    y[i] = rand(mixture)
    push!(H, mixture)
  end
  return y, X, S, B, phi, H
end
#
# TRIANGULATIONS
#
function default_equilateral_domain()
  # Vertices of equilateral triangle centered at (0, 0), inscribed in unit circle
  # Create boundary points of triangle area; use CCW orientation
  return [[0.0, 1.0], [-sqrt(3)/2, -1/2], [sqrt(3)/2, -1/2]]
end

function boundary()
  pts = default_equilateral_domain()
  pts = [pts; [pts[1]]]
  return (x=[first(xi) for xi in pts], y=[last(yi) for yi in pts])
end

function init_triangulation(boundary_points = default_equilateral_domain())
  triangulate_convex(boundary_points, [1, 2, 3]; delete_ghosts = false)
end

function mesh_identifier(Δ)
  stats = statistics(Δ)
  return "mesh-$(stats.num_solid_vertices)-$(stats.num_solid_triangles)"
end

function get_meshes()
  boundary_points = default_equilateral_domain()
  s = norm(boundary_points[1] - boundary_points[2])
  init_area = sqrt(3)/4 * s*s

  Random.seed!(1903)
  Δ₀ = init_triangulation(boundary_points)
  Δ₁ = AdaptiveRefinement.build_mesh(;
    data = boundary_points,
    inner = (; min_angle = 30.0, max_edge = 0.1*s)
  )
  Δ₂ = AdaptiveRefinement.build_mesh(;
    data = boundary_points,
    inner = (; min_angle = 30.0, max_edge = sqrt(1e-3)*s)
  )
  
  return (Δ₀, Δ₁, Δ₂)
end
#
# PLOTS
#
function get_tri_title(Δ)
  stats = statistics(Δ)
  return "$(stats.num_solid_triangles) triangles, $(stats.num_solid_vertices) vertices"
end

function plot_meshes()
  global LABEL_FONTSIZE, SCALE_FACTOR
  Δs = get_meshes()
  figtri = Figure(size = (400*length(Δs), 400));
  for (j, Δ) in enumerate(Δs)
    ax = Axis(figtri[1,j], title = get_tri_title(Δ), titlesize = LABEL_FONTSIZE)
    plt = triplot!(ax, Δ)
    plt.rasterize = SCALE_FACTOR
  end
  save(joinpath("figures", "Equilateral-Meshes.pdf"), figtri,)
  return nothing
end

# Per-family colour treatment. The colour range is built from the truth + fitted
# means (NOT from observed y), so the fits use the full colormap.
function family_style(family_name, mu, fits)
  vals = vcat(mu, fits...)
  if family_name == "Normal"
    # Diverging, centred at 0
    m = maximum(abs, vals)
    return (; colormap = :vik, colorscale = identity,
      colorrange = (-m, m), ticks = Makie.automatic)
  elseif family_name == "Binomial"
    # Sequential on the probability scale
    return (; colormap = :devon, colorscale = identity,
      colorrange = (0.0, 1.0), ticks = 0:0.2:1)
  else
    # Poisson: mass near zero -> sqrt colour scale
    vmax = maximum(vals)
    ticks = filter(≤(vmax), [0, 1, 2, 5, 10, 15, 20, 30, 50, 100])
    return (; colormap = :devon, colorscale = sqrt,
      colorrange = (0.0, vmax), ticks = ticks)
  end
end

function triangle_axis(cell, xlims, ylims)
  ax = Axis(cell; limits = (xlims, ylims))
  hidedecorations!(ax)
  hidespines!(ax)
  b = boundary()
  lines!(ax, b.x, b.y; color = :black, linewidth = 0.4)
  return ax
end

function plot_consolidated(scenarios;
    width_cm      = 8.7,   # figure width, in cm
    fontsize      = 7,     # label font size
    ticklabelsize = 6,     # colorbar ticks
    markersize    = 0.6,   # in pt
    rasterize     = 8,     # 8 x 72 = 576 dpi for the scatter layers
  )
  global DATA_DIR, MODEL_DIR
  PENALTIES = ["Ridge", "L1Smooth"]
  CM = 72 / 2.54   # points per cm (saved with pt_per_unit = 1)

  # Axis limits: the triangle's bounding box plus a small margin so the outline
  # is not clipped. Panel height/width follows from these to keep data aspect 1.
  TRI_XLIMS = (-0.89, 0.89)
  TRI_YLIMS = (-0.53, 1.03)
  TRI_RATIO = (TRI_YLIMS[2] - TRI_YLIMS[1]) / (TRI_XLIMS[2] - TRI_XLIMS[1])
  panel(cell) = triangle_axis(cell, TRI_XLIMS, TRI_YLIMS)

  # fixed geometry (in pt)
  # Columns: 1 block label | 2 sub-label | 3:5 families
  # Rows:    1 family header | 2:3 Reference | 4:5 Ridge | 6:7 L1Smooth | 8 colourbars
  pad    = 2
  lab_w  = 9                    # width of a rotated 7-pt label column
  cgaps  = (2, 4, 3, 3)         # gaps after columns 1, 2, 3, 4
  pw     = (width_cm * CM - 2pad - 2lab_w - sum(cgaps)) / 3   # panel width
  ph     = pw * TRI_RATIO                                     # panel height

  ref_rows = 2:3
  pen_rows = Dict("Ridge" => 4:5, "L1Smooth" => 6:7)
  cbar_row = 8

  fig = Figure(;
    size = (width_cm * CM, 16 * CM),   # height is trimmed by resize_to_layout!
    fontsize,
    figure_padding = (pad, pad, pad, pad),
  )

  # row label helpers
  rowlabel(rows, text; kw...) = Label(fig[rows, 1], text;
    rotation = pi/2,
    font = :bold,
    tellheight = false,
    kw...
  )
  sublabel(row, text) = Label(fig[row, 2], text;
    rotation = pi/2,
    tellheight = false
  )

  # add row labels
  rowlabel(ref_rows, "Reference")
  for pen in PENALTIES
    rowlabel(pen_rows[pen], pen)
  end
  sublabel(ref_rows[1], "Observed")
  sublabel(ref_rows[2], "Truth")

  for (r, scenario) in enumerate(scenarios)
    col = 2 + r
    fam = string(nameof(typeof(scenario.family)))

    # reference: data + ground truth
    datafile = only(filter(startswith(scenario.name * "_"), readdir(DATA_DIR)))
    y, X, S, H = load_data(datafile, "y", "X", "S", "H")
    mu = mean.(H)

    # models
    modelfiles = filter(startswith(scenario.name * "_"), readdir(MODEL_DIR))
    # Drop the single-triangle mesh (3 vertices); keep the refined meshes.
    tris = sort!(filter(>(1), unique(extract_mesh_triangles.(modelfiles))))
    @assert length(tris) == 2 "expected 2 refined meshes, got $(tris)"
    key(f) = (PENALTIES[extract_penalty(f)], extract_mesh_triangles(f))
    bykey = Dict(key(f) => f for f in modelfiles)

    fits, meshes = Dict(), Dict()
    for pen in PENALTIES, t in tris
      model, mesh = load_model(bykey[(pen, t)], "model", "mesh")
      fits[(pen, t)] = SpatialRegression.predict(model, X, S; kind = :mean)
      meshes[t] = mesh
    end

    st = family_style(fam, mu, collect(values(fits)))
    sc_kw = (; colormap = st.colormap, colorscale = st.colorscale,
      colorrange = st.colorrange, markersize, strokewidth = 0, rasterize)
    cmap_colors = to_colormap(st.colormap)

    # colum header
    Label(fig[1, col], "$('A' + r - 1)  $(fam)"; font = :bold, tellwidth = false)

    # REFERENCE
    # Observed y can exceed the colour range (Normal noise, Poisson counts):
    # clip to the end colours so the scale is set by the means.
    ax = panel(fig[ref_rows[1], col])
    scatter!(ax, S[1, :], S[2, :]; color = y, sc_kw...,
      lowclip = first(cmap_colors), highclip = last(cmap_colors))
    ax = panel(fig[ref_rows[2], col])
    scatter!(ax, S[1, :], S[2, :]; color = mu, sc_kw...)

    # FITTED
    local last_plot
    for pen in PENALTIES, (k, t) in enumerate(tris)
      row = pen_rows[pen][k]
      ax = panel(fig[row, col])
      last_plot = scatter!(ax, S[1, :], S[2, :]; color = fits[(pen, t)], sc_kw...)

      if r == 1   # sub-label: mesh size, once per row
        nv = statistics(meshes[t]).num_solid_vertices
        sublabel(row, "$(nv) vertices")
      end
    end

    # One horizontal colourbar per family, under its column.
    # Ticks are in data units.
    Colorbar(fig[cbar_row, col], last_plot;
      vertical = false,
      flipaxis = false,
      ticks = st.ticks,
      ticklabelsize,
      height = 4,
      width = Relative(0.9),
      ticksize = 2,
      tickwidth = 0.5,
      spinewidth = 0.5
    )
  end

  # sizes and spacing
  colsize!(fig.layout, 1, Fixed(lab_w))
  colsize!(fig.layout, 2, Fixed(lab_w))
  for c in 3:5
    colsize!(fig.layout, c, Fixed(pw))
  end
  for row in 2:7
    rowsize!(fig.layout, row, Fixed(ph))
  end
  for (c, g) in enumerate(cgaps)
    colgap!(fig.layout, c, g)
  end

  rowgap!(fig.layout, 2)    # tight inside blocks
  rowgap!(fig.layout, 3, 6) # Reference | Ridge
  rowgap!(fig.layout, 5, 6) # Ridge | L1Smooth
  rowgap!(fig.layout, 7, 4) # L1Smooth | colourbars

  resize_to_layout!(fig)    # width stays width_cm; height shrinks to fit
  return fig
end
#
# MISC
#
get_penalty_name(::L2Squared) = "Ridge"
get_penalty_name(::L1Approx) = "L1Smooth"

function run_benchmark(scenario_name, Δ, y, X, S, family, link, penalty, opts)
  # Precompile
  @timed SpatialRegression.fitmodel(VertexGLM, y, X, S, Δ;
    family    = family,
    link      = link,
    penalty   = penalty,
    lambda    = opts.lambda,
    tol       = opts.tol,
    backtrack = opts.backtrack,
    maxiter   = 10,
    nchunks   = opts.nthreads,
  )

  # Fit a model with our MM algorithm
  timed_result = @timed SpatialRegression.fitmodel(VertexGLM, y, X, S, Δ;
    family    = family,
    link      = link,
    penalty   = penalty,
    lambda    = opts.lambda,
    tol       = opts.tol,
    backtrack = opts.backtrack,
    maxiter   = opts.maxiter,
    nchunks   = opts.nthreads,
  )

  # Collect results and save
  stats  = statistics(Δ)
  niter, model, loss = timed_result.value
  timing = timed_result.time
  metadata = (;
    scenario  = scenario_name,
    dims      = size(X),
    vertices  = stats.num_solid_vertices,
    triangles = stats.num_solid_triangles,
    mesh_id   = mesh_identifier(Δ),
    family, link, penalty,
    penalty_name = get_penalty_name(penalty),
    opts...,
    niter, loss, timing,
  )

  return model, metadata
end
#
# DATA GENERATION & PERSISTENCE
#
const DATA_DIR  = joinpath("data")
const MODEL_DIR = joinpath("models")
const FIG_DIR   = joinpath("figures")

function instantiate_directories()
  global DATA_DIR
  global MODEL_DIR
  global FIG_DIR
  for relative_dir in (DATA_DIR, MODEL_DIR, FIG_DIR)
    !isdir(relative_dir) && mkdir(relative_dir)
  end
end

function save_data(filename, args...)
  global DATA_DIR
  JLD2.save(joinpath(DATA_DIR, filename), args...)
end

function load_data(filename, args...)
  global DATA_DIR
  JLD2.load(joinpath(DATA_DIR, filename), args...)
end

function filename_data(name, (n, p), mesh_id, seed)
  "$(name)_dims-$(n)-$(p)_$(mesh_id)_seed-$(seed).jld2"
end

function retrieve_data(scenario, seed)
  filename = filename_data(
    scenario.name, scenario.dims, mesh_identifier(scenario.mesh), seed
  )
  if !isfile(joinpath(DATA_DIR, filename))
    let
      Random.seed!(seed)
      y, X, S, B, Φ, H = scenario.data(scenario.mesh)
      save_data(
        filename,
        "y",  y,
        "X",  X,
        "S",  S,
        "B",  B,
        "Φ",  Φ,
        "H",  H,
        "mesh", scenario.mesh,
      )
    end
  end
  return load_data(filename, "y", "X", "S")
end

function save_model(model, mesh, metadata)
  global MODEL_DIR
  filename = filename_model(
    metadata.scenario, metadata.dims, metadata.mesh_id, metadata.seed, metadata.penalty_name
  )
  JLD2.save(joinpath(MODEL_DIR, filename),
    "model",    model,
    "mesh",     mesh,
    "metadata", metadata,
  )
end

function load_model(filename, args...)
  global MODEL_DIR
  JLD2.load(joinpath(MODEL_DIR, filename), args...)
end

function filename_model(name, (n, p), mesh_id, seed, penalty)
  "$(name)_dims-$(n)-$(p)_$(mesh_id)_seed-$(seed)_$(penalty).jld2"
end

function extract_parts(filename)
  bn = basename(filename) |> splitext |> first
  return split(bn, '_')
end

function extract_family(filename)
  parts = extract_parts(filename)
  return split(parts[1], '-')[3]
end

function extract_mesh_id(filename)
  parts = extract_parts(filename)
  return parts[findfirst(contains("mesh"), parts)]
end

function extract_mesh_triangles(filename)
  parts = extract_parts(filename)
  mesh_id = parts[findfirst(contains("mesh"), parts)]
  return parse(Int, split(mesh_id, '-')[3])
end

function extract_penalty(filename)
  parts = extract_parts(filename)
  penalty_name = last(parts)
  return penalty_name == "Ridge" ? 1 : 2
end
#
# TABLES
#
function table_summary(; coef_kwargs = (;))
  tbl = DataFrame(
    family    = String[],
    vertices  = Int[],
    triangles = Int[],
    penalty   = String[],
    itr       = Int[],
    sec       = Float64[],
    rmse0     = Float64[],
    rmse1     = Float64[],
    rmse2     = Float64[],
    rmse3     = Float64[],
  )
  data_filenames = filter(contains("Equilateral-Uniform"), readdir(DATA_DIR))
  map(data_filenames) do fn
    file_basename = basename(fn) |> splitext |> first
    file_basename = split(file_basename, "_mesh") |> first
    family = extract_family(fn)
    (y, X, S, B, Φ, H, MESH) = load_data(fn, "y", "X", "S", "B", "Φ", "H", "mesh")
    matching_models = filter(contains(file_basename), readdir(MODEL_DIR))
    map(matching_models) do modelfile
      model, mesh, metadata = load_model(modelfile, "model", "mesh", "metadata")
      stats = statistics(mesh)

      indices  = each_solid_vertex(MESH) |> collect |> sort
      vertices = [[get_point(MESH, v)...] for v in indices]

      yhat = SpatialRegression.predict(model, X, S; kind = :mean)
      Bhat = hcat([SpatialRegression.coefficients(model, v; coef_kwargs...) for v in vertices]...)
      Φhat = param_dispersion(model)

      @assert length(y) == length(yhat) "Observed: $(length(yhat)); Expected: $(length(y))"
      @assert length(B) == length(Bhat) "Observed: $(length(Bhat)); Expected: $(length(B))"
      @assert length(Φ) == length(Φhat)
      
      rmse0 = mean(abs2, mean.(H) - y) |> sqrt
      rmse1 = mean(abs2, y - yhat) |> sqrt
      rmse2 = mean(abs2, B - Bhat) |> sqrt
      rmse3 = mean(abs2, Φ - Φhat) |> sqrt
      
      push!(tbl, (
        family, stats.num_solid_vertices, stats.num_solid_triangles,
        metadata.penalty_name, metadata.niter, metadata.timing,
        rmse0, rmse1, rmse2, rmse3,
      ))
    end
  end
  return tbl
end

function fancy_table(df; io = stdout)
  FAMILIES  = ["Normal", "Binomial", "Poisson"]
  PENALTIES = ["Ridge", "L1Smooth"]

  # Work on a copy; order rows family -> mesh size -> penalty so each
  # Ridge/L1Smooth pair sits together.
  d = copy(df)
  d.family  = categorical(string.(d.family),  ordered = true, levels = FAMILIES)
  d.penalty = categorical(string.(d.penalty), ordered = true, levels = PENALTIES)
  sort!(d, [:family, :vertices, :penalty])

  # RMSE0 depends only on the family (true mean vs y).
  # Report it once per family.
  rmse0 = Dict{String,Float64}()
  for fam in FAMILIES
    vals = d.rmse0[string.(d.family) .== fam]
    isempty(vals) && continue
    @assert all(≈(first(vals)), vals) "RMSE0 should be constant within $(fam)"
    rmse0[fam] = first(vals)
  end

  # Pre-formatted cells (7 columns). Vertices shown on the Ridge row only;
  # dispersion RMSE only exists for Normal ("--" renders as an en dash).
  n = nrow(d)
  M = Matrix{Any}(undef, n, 7)
  for (i, row) in enumerate(eachrow(d))
    fam, pen = string(row.family), string(row.penalty)
    M[i, 1] = pen == "Ridge" ? string(row.vertices) : ""
    M[i, 2] = pen
    M[i, 3] = string(row.itr)
    M[i, 4] = @sprintf("%.2f", row.sec)
    M[i, 5] = @sprintf("%.3f", row.rmse1)
    M[i, 6] = @sprintf("%.3f", row.rmse2)
    M[i, 7] = fam == "Normal" ? @sprintf("%.3f", row.rmse3) : "--"
  end

  # One group label per family, placed at the family's first row.
  row_groups = Pair{Int,String}[]
  for i in 1:n
    if i == 1 || d.family[i] != d.family[i-1]
      fam = string(d.family[i])
      r0  = @sprintf("%.3f", rmse0[fam])
      push!(row_groups,
        i => "$(fam) (RMSE0 = $(r0))")
    end
  end

  # Disable \textbf{} and \textit{}
  style = LatexTableStyle(
    first_line_column_label        = String[],
    column_label                   = String[],
    first_line_merged_column_label = String[],
    merged_column_label            = String[],
    row_group_label                = String[],
  )

  pretty_table(io, M;
    backend = :latex,
    table_format = latex_table_format__booktabs,
    column_labels = [
      ["", "", "", "", "RMSE", "", ""],
      ["Vertices", "Penalty", "Iterations", "Time (s)",
        LatexCell("\$y\$"), LatexCell("\$\\beta\$"), LatexCell("\$\\phi\$")],
    ],
    merge_column_label_cells = [MergeCells(1, 5, 3, "RMSE", :c)],
    alignment = [:r, :l, :r, :r, :r, :r, :r],
    row_group_labels = row_groups,
    style
  )
  return nothing
end
#
# MAIN FUNCTIONS
#
function run_balanced(; bench=true, plot=true)
  instantiate_directories()

  n, p      = 4*10^4, 1
  lambda    = 1e0
  phi       = 1e-1
  tol       = 1e-6
  seed      = 1234
  maxiter   = 2*10^3
  nthreads  = 4
  backtrack = 100
  penalties = (L2Squared(), L1Approx(sqrt(1e-4)))
  meshes = get_meshes()
  MESH = meshes[end]

  scenarios = [
    #
    # SCENARIO 1: Uniform over domain, Normal response
    #
    (;
      name    = "Equilateral-Uniform-Normal",
      dims    = (n, p),
      data    = Δ -> simulate_data(n, p, Δ, Normal(), IdentityLink(); lambda = 1e+2lambda, phi = phi),
      family  = Normal(),
      link    = IdentityLink(),
      mesh    = MESH,
    ),
    #
    # SCENARIO 2: Uniform over domain, Binomial response
    #
    (;
      name    = "Equilateral-Uniform-Binomial",
      dims    = (n, p),
      data    = Δ -> simulate_data(n, p, Δ, Binomial(), LogitLink(); lambda = 1e+2lambda, phi = 1.0),
      family  = Binomial(),
      link    = LogitLink(),
      mesh    = MESH,
    ),
    #
    # SCENARIO 3: Uniform over domain, Poisson response
    #
    (;
      name    = "Equilateral-Uniform-Poisson",
      dims    = (n, p),
      data    = Δ -> simulate_data(n, p, Δ, Poisson(), LogLink(); lambda = 1e+2lambda, phi = 1.0),
      family  = Poisson(),
      link    = LogLink(),
      mesh    = MESH,
    ),
  ];

  opts = (; lambda, tol, maxiter, nthreads, backtrack)

  bench && for scenario in scenarios, Δ in meshes
    stats = statistics(Δ)
    vertices = stats.num_solid_vertices
    triangles = stats.num_solid_triangles
    y, X, S = retrieve_data(scenario, seed)
    for penalty in penalties
      @info "Running $(scenario.name)..." penalty = get_penalty_name(penalty) vertices triangles
      model, _metadata = run_benchmark(scenario.name, Δ, y, X, S, scenario.family, scenario.link, penalty, opts)
      metadata = (; _metadata..., seed)
      @info "Saving model..."
      save_model(model, Δ, metadata)
    end
  end

  if plot
    # Save with `pt_per_unit = 1` so the PDF is exactly width_cm wide
    # and fonts are at true size.
    fig = plot_consolidated(scenarios)
    save(joinpath(FIG_DIR, "Equilateral-Uniform.pdf"), fig, pt_per_unit = 1)
  end
end
end # module

#
# MAIN
#
if !isinteractive()
  Equilateral.plot_meshes()
  Equilateral.run_balanced()
else
  import Pkg
  Pkg.activate(".")
end
