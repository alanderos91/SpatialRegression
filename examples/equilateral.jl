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
using DataFrames, PrettyTables, CategoricalArrays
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

function plot_fitted(datasets; markersize = 4.0, kwargs...)
  global MODEL_DIR, LABEL_FONTSIZE, SCALE_FACTOR
  @assert length(datasets) == 1
  dataset_name = datasets |> first

  _models, mesh_dims = String[], String[]
  dataset_name = basename(dataset_name) |> splitext |> first
  fn = first(split(dataset_name, "_mesh-"))
  for model_file in filter(contains(fn), readdir(MODEL_DIR))
    push!(_models, model_file)
    push!(mesh_dims, extract_mesh_id(model_file))
  end

  unique!(mesh_dims)
  sort!(_models, by = extract_penalty)
  sort!(_models, by = extract_mesh_triangles)

  local W = 400
  local H = 400
  local NCOL = length(mesh_dims)
  local NROW = 1 + div(length(_models), NCOL)

  models = reshape(_models, NROW - 1, NCOL)

  # Initialize figure with column labels
  fig = Figure(size = (W * NCOL, H * NROW))
  Label(fig[2,1], "Observed", font = :bold, fontsize = LABEL_FONTSIZE, rotation = pi/2, tellheight = false)

  cmap = :lightrainbow
  cr = Observable((0.0, 1.0))

  # Retrieve data
  y, X, S = load_data(dataset_name*".jld2", "y", "X", "S")

  # Update minimum and maximum values for color scale
  ymin, ymax = cr[]
  cr[] = (min(minimum(y), ymin), max(maximum(y), ymax))

  # Predictions
  for k in axes(models, 2)
    # Add a panel for observed data
    ax = Axis(fig[2,1+k]; aspect = 1)
    scatter!(ax, S[1,:], S[2,:];
      color = y,
      colormap = cmap,
      colorrange = cr,
      markersize,
      rasterize = SCALE_FACTOR,
      kwargs...
    )

    for j in axes(models, 1)
      model_name = models[j,k]
      model, mesh, metadata = load_model(model_name, "model", "mesh", "metadata")

      # Add a row label with triangulation characteristics
      Label(fig[1,1+k], get_tri_title(mesh), font = :bold, fontsize = LABEL_FONTSIZE, tellwidth = false)

      if k == 1
        Label(fig[2+j,1], metadata.penalty_name, font = :bold, fontsize = LABEL_FONTSIZE, rotation = pi/2, tellheight = false)
      end

      yhat = SpatialRegression.predict(model, X, S; kind = :mean)
      ymin, ymax = cr[]
      cr[] = (min(minimum(yhat), ymin), max(maximum(yhat), ymax))
      ax = Axis(fig[2+j,1+k]; aspect = 1)
      scatter!(ax, S[1,:], S[2,:];
        color = yhat,
        colormap = cmap,
        colorrange = cr,
        markersize,
        rasterize = SCALE_FACTOR,
        kwargs...
      )
    end
  end

  Colorbar(fig[2:(1+NROW), 2+NCOL], colormap = cmap, colorrange = cr, vertical = true)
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

function fancy_table(df)
  # Sort for cleaner grouping
  df.family = categorical(df.family, ordered = true, levels = ["Normal", "Binomial", "Poisson"])
  df.penalty = categorical(df.penalty, ordered = true, levels = ["Ridge", "L1Smooth"])
  sort!(df, [:family, :penalty, :vertices])

row_groups = [
    10  => "Binomial — L1Smooth",
    7   => "Binomial — Ridge",
    4   => "Normal — L1Smooth",
    1   => "Normal — Ridge",
    16  => "Poisson — L1Smooth",
    13  => "Poisson — Ridge",
]

# Booktabs-style format
table_format = LatexTableFormat(
    horizontal_line_at_beginning = true,
    horizontal_line_after_column_labels = true,
    horizontal_lines_at_data_rows = :none,
    vertical_lines_at_data_columns = :none,
)

pretty_table(
    select(df, Not([:family, :penalty]));   # remove redundant columns
    backend = :latex,

    table_format = table_format,

    column_labels = [
        "Vertices",
        "Triangles",
        "Itrations",
        "Time (s)",
        "RMSE0",
        "RMSE1",
        "RMSE2",
        "RMSE3",
    ],

    formatters = [
        fmt__printf("%.2f", [4]),
        fmt__printf("%.3f", [5, 6, 7, 8]),
    ],

    alignment = [
        :r, :r, :r, :r, :r, :r, :r, :r
    ],

    row_group_labels = row_groups,
)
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

  plot && for scenario in scenarios
    global DATA_DIR
    global FIG_DIR
    datasets = filter(contains(scenario.name), readdir(DATA_DIR))
    fig = plot_fitted(datasets)
    save(joinpath(FIG_DIR, scenario.name*".pdf"), fig)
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
