"""
Benchmarks for 2019 HMDA data; CONUS only.

Main functions:

- `initialize(; spacing = DEFAULT_SPACING, ...)`: Pre-process the data, build the US boundary
  (buffered for the mesh, plain for the overlay on the maps) and the benchmark mesh, and
  report how many observations fall outside the mesh. The keyword defaults document the
  settings; the mesh settings are also saved with the mesh.
- `plot_mesh()`: Plot the benchmark mesh (`figures/HMDA-mesh.pdf`).
- `get_mesh()`: Retrieve the benchmark mesh.
- `prepare_data(mesh)`: Full data set inside the mesh, standardized, with covariates split
  into spatial (vertex) and shared (non-spatial) columns.
- `run_yu2025(; start = :cv)`: Benchmark MM against L-BFGS on the full data for each penalty:
  cross validation for lambda (MM, shared by both optimizers), the fits, 5-fold cross-fitted
  DML intervals for the shared coefficients, then tables (regression, runtime, comparison,
  calibration) and a few diagnostic figures. Each stage is checkpointed; `start = :fit`,
  `:inference` or `:report` resumes from the checkpoints. Uses the covariates of Yu, Wang,
  and Wang (2025).

"""
module HMDA

using DataFrames, CSV, Arrow, ZipFile, PrettyTables
using Tables, TableOperations
using CategoricalArrays
using LibGEOS, Shapefile
import GeometryOps as GO
import GeoInterface as GI
import ArchGDAL as AD

using LinearAlgebra, Random, Statistics, StatsBase, StatsModels, Distributions, GLM
using Logging, Printf
using DelaunayTriangulation
using SpatialRegression
using CairoMakie
using SpatialRegression: L2Squared, L1Approx
import SpatialRegression as SR

import JLD2

const INCLUDED_AGE_LEVELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]
const EXCLUDED_DTI_VALUES = ["Exempt", "NA"]
const INCLUDED_ETHNICITY_LEVELS = ["Not Hispanic or Latino", "Hispanic or Latino"]
const INCLUDED_RACE_LEVELS = ["White", "Asian", "Black or African American"]
const EXCLUDED_STATE_CODES = ["AK", "HI", "PR", "VI", "NA"]
const EXCLUDED_STATEFP = [2, 15, 60, 66, 69, 72, 78] # Alaska, Hawaii, US territories
const INCLUDED_SEX_LEVELS = ["Male", "Female"]
const DTI_BINS = Dict(
  "<20%"      => 15,
  "20%-<30%"  => 25,
  "30%-<36%"  => 33,
  "50%-60%"   => 55,
  ">60%"      => 65
)

# See Table C.2 in Supplementary Materials of Yu et al 2025.
# Data: https://s3.amazonaws.com/cfpb-hmda-public/prod/snapshot-data/2019/2019_public_lar_csv.zip
# Source: https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset/2019
# Data Dictionary: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields
const COLUMN_SPEC = Dict(
  "activity_year"   => Union{Missing, Int16},
  "lei"             => Union{Missing, String31},
  "derived_msa_md"  => Union{Missing, Int},
  "state_code"      => Union{Missing, String3},
  "county_code"     => Union{Missing, String7},
  "census_tract"    => Union{Missing, String15},
  "derived_dwelling_category"       => Union{Missing, String},
  "business_or_commercial_purpose"  => Union{Missing, Int16},
  "loan_term"                       => Union{Missing, String},
  "loan_type"                       => Union{Missing, Int16},
  "loan_purpose"                    => Union{Missing, Int},
  "lien_status"                     => Union{Missing, Int},
  "open_end_line_of_credit"         => Union{Missing, Int},
  "reverse_mortgage"                => Union{Missing, Int},
  "occupancy_type"                  => Union{Missing, Int},
  "derived_loan_product_type"       => Union{Missing, String31},
  "applicant_ethnicity_observed"    => Union{Missing, Int16},
  "derived_ethnicity"               => Union{Missing, String31},
  "applicant_race_observed" => Union{Missing, Int16},
  "derived_race"            => Union{Missing, String},
  "applicant_sex_observed"  => Union{Missing, Int16},
  "derived_sex"             => Union{Missing, String31},
  "applicant_age"           => Union{Missing, String7},     # Need to handle categories > age 64
  "income"                  => Union{Missing, String15},    # Income, thousands of dollars
  "debt_to_income_ratio"    => Union{Missing, String15},    # DTI
  #
  "tract_population"                  => Union{Missing, Int32},   # Tpop
  "tract_minority_population_percent" => Union{Missing, Float64}, # Tminority
  "tract_to_msa_income_percentage"    => Union{Missing, Int16},   # Tincome
  "ffiec_msa_md_median_family_income" => Union{Missing, Int32},   # Mincome
  "action_taken"                      => Union{Missing, Int8},    # 1-8; 3 indicates application was denied
)
const ARCHIVE_FILENAME = joinpath("data", "2019_public_lar_csv.zip")
const CSV_FILENAME = "2019_public_lar_csv.csv"
const ARROW_FILENAME = joinpath("data", "hmda2019.arrow")
const SHAPEFILE = joinpath("data", "cb_2019_us_tract_500k.zip")
const VSIZIP_SHAPEFILE = joinpath("/vsizip", "data", "cb_2019_us_tract_500k.zip", "cb_2019_us_tract_500k.shp")
const ARROW_CLEANED = joinpath("data", "hmda2019_clean.arrow")

# Default spacing (degrees) of the boundary vertices; the mesh sizing is derived from it.
const DEFAULT_SPACING = 0.5

# Default outward buffer (degrees) of the land before the boundary is thinned; see
# `extract_shapefile_boundary`. It fills Lake Michigan, so the maps overlay the plain boundary.
const DEFAULT_BUFFER = 0.025

function empty_factor(::Type{T}, levels::Vector{T};
    ordered = false,
  ) where T
  #
  return CategoricalVector{T}(undef, 0; levels = levels, ordered = ordered)
end

function parse_dti(str)
  global DTI_BINS
  something(tryparse(Int, str), get(DTI_BINS, str, missing))
end

function included_in_study(row)
  global INCLUDED_AGE_LEVELS, EXCLUDED_DTI_VALUES, INCLUDED_ETHNICITY_LEVELS, INCLUDED_RACE_LEVELS, EXCLUDED_STATE_CODES, INCLUDED_SEX_LEVELS
  !any(ismissing, row) &&
    row.loan_purpose == 1 &&    # Home purchase
    row.lien_status == 1 &&     # First lien
    row.business_or_commercial_purpose == 2 &&  # Not business or commercial
    row.occupancy_type == 1 &&                  # Primary residence
    row.reverse_mortgage == 2 &&                # Not a reverse mortgage
    row.open_end_line_of_credit == 2 &&         # Not open-ended
    row.derived_msa_md != 0 &&
    row.derived_sex ∈ INCLUDED_SEX_LEVELS &&
    row.applicant_age ∈ INCLUDED_AGE_LEVELS &&
    # only non-negative income values; reporting for this and DTI is confusing
    # see for example: https://mycomplianceresource.com/forums/topic/hmda-dti/
    !isnothing(tryparse(Int, row.debt_to_income_ratio)) && # numeric only
    parse(Int, row.income) > 0 &&
    row.derived_ethnicity ∈ INCLUDED_ETHNICITY_LEVELS &&
    contains(row.derived_dwelling_category, "Single Family") &&
    row.derived_race ∈ INCLUDED_RACE_LEVELS &&
    row.state_code ∉ EXCLUDED_STATE_CODES &&
    row.loan_term != "Exempt" &&
    row.action_taken ∈ (1, 3) # 1 - Loan originated; 3 - Application denied
end

function csv2arrow()
  global COLUMN_SPEC, ARCHIVE_FILENAME, ARROW_FILENAME, CSV_FILENAME
  archive = ZipFile.Reader(ARCHIVE_FILENAME) # make sure to clean this up!
  file = filter(x -> x.name == CSV_FILENAME, archive.files) |> first
  itr = CSV.Rows(file,
    header = true,
    select = collect(keys(COLUMN_SPEC)),
    types = COLUMN_SPEC,
    reusebuffer = false,
    missingstring = ["", "NA", "Na", "na"],
  )
  open(ARROW_FILENAME, "w") do io
    Arrow.write(io, DataFrame(itr); compress = :zstd, file = true)
  end
  close(archive)
  return ARROW_FILENAME
end

function load_conus_shapefile()
  global SHAPEFILE, EXCLUDED_STATEFP
  shapefile = Shapefile.Table(SHAPEFILE) |> DataFrame
  transform!(shapefile, :geometry => ByRow(GO.centroid) => [:long, :lat])
  # STATEFP is a string field ("02"); parse it before comparing.
  filter!(:STATEFP => fp -> parse(Int, string(fp)) ∉ EXCLUDED_STATEFP, shapefile)
  return shapefile
end

function clean()
  global ARROW_FILENAME, ARROW_CLEANED

  # get coordinates
  shapefile = load_conus_shapefile()
  select!(shapefile, [:GEOID, :long, :lat])

  # add coordinates to HMDA
  arrow = Arrow.Table(ARROW_FILENAME)
  tmp = TableOperations.filter(included_in_study, arrow) |> DataFrame
  tmp = innerjoin(tmp, shapefile, on = [:census_tract => :GEOID])

  hmda = DataFrame()

  # RESPONSE
  # convert response to 0/1 scale, 1 - loan denied
  hmda.Denial = tmp.action_taken .== 3
  # ---------------------------------------------------

  # LOAN INFO
  hmda.LoanTerm = parse.(Int16, tmp.loan_term)
  hmda.LoanType = CategoricalArrays.recode(tmp.loan_type,
    1   => "Conventional", # baseline
    2   => "FHA",
    3:4 => "VA-USDA"
  ) |> x -> CategoricalVector(x; levels = ["Conventional", "FHA", "VA-USDA"])

  # APPLICANT INFO
  hmda.Ethnicity = CategoricalArrays.recode(tmp.derived_ethnicity,
    "Hispanic or Latino"      => "HL",
    "Not Hispanic or Latino"  => "NHL", # baseline
  ) |> x -> CategoricalVector(x; levels = ["NHL", "HL"])
  hmda.Race = CategoricalArrays.recode(tmp.derived_race,
    "White"                     => "White", # baseline
    "Asian"                     => "Asian",
    "Black or African American" => "AA",
  ) |> x -> CategoricalVector(x; levels = ["White", "Asian", "AA"])
  hmda.Sex = CategoricalArrays.recode(tmp.derived_sex,
    "Male"    => "Male", # baseline
    "Female"  => "Female",  
  ) |> x -> CategoricalVector(x; levels = ["Male", "Female"])
  hmda.Age = CategoricalArrays.recode(tmp.applicant_age,
    "<25"   => "<25", # baseline
    "25-34" => "25-34",
    "35-44" => "35-44",
    "45-54" => "45-54",
    "55-64" => "55-64",
    "65-74" => ">64",
    ">74"   => ">64",
  ) |> x -> CategoricalVector(x; levels = ["<25", "25-34", "35-44", "45-54", "55-64", ">64"])
  hmda.Income = parse.(Int, tmp.income)
  hmda.DTI = parse_dti.(tmp.debt_to_income_ratio)

  # CENSUS TRACT DEMOGRAPHIC CHARACTERISTICS
  hmda.Tpop = tmp.tract_population
  hmda.Tminority = tmp.tract_minority_population_percent
  hmda.Tincome = tmp.tract_to_msa_income_percentage
  hmda.Mincome = tmp.ffiec_msa_md_median_family_income

  # SPATIAL COORDINATES
  hmda.Lat = tmp.lat
  hmda.Long = tmp.long

  open(ARROW_CLEANED, "w") do io
    Arrow.write(io, hmda; compress = :zstd, file = true)
  end
  return ARROW_CLEANED
end

# Drop ring vertices closer than min_spacing (degrees) to the previously kept vertex.
# Rings are closed: first == last.
function thin_ring(ring, min_spacing)
  dist(p, q) = hypot(p[1] - q[1], p[2] - q[2])
  out = [ring[1]]
  for p in ring[2:end-1]
    if dist(p, out[end]) >= min_spacing push!(out, p) end
  end
  while length(out) > 3 && dist(out[end], ring[1]) < min_spacing pop!(out) end
  push!(out, ring[1])
  length(out) >= 4 ? out : nothing
end

# Polygons of a GEOS geometry: the geometry itself if it is a Polygon, else its members.
polygon_parts(g) = g isa LibGEOS.Polygon ? [g] : [LibGEOS.getGeometry(g, i) for i in 1:LibGEOS.numGeometries(g)]
largest_polygon(g) = (parts = polygon_parts(g); parts[argmax(LibGEOS.area.(parts))])

# tol:         small DP tolerance (degrees) that preserves shape, e.g. Michigan
# min_spacing: minimum spacing between boundary vertices (degrees), about 0.3-0.5 x mesh spacing;
#              thinning avoids fans of thin triangles along the boundary. 0 keeps every vertex.
# buffer:      outward buffer (degrees) of the land, so thinning chords cut through water and
#              nearby islands join the mainland. Straits narrower than 2 x buffer close; at 0.025
#              this fills Lake Michigan.
function extract_shapefile_boundary(;
    tol = 0.05,
    min_spacing = 0.5,
    buffer = 0.0,
  )
  #
  global VSIZIP_SHAPEFILE
  excluded = EXCLUDED_STATEFP

  # Collect geometries for census tracts
  geoms = MultiPolygon[]
  AD.read(VSIZIP_SHAPEFILE) do dataset
    layer = AD.getlayer(dataset, 0)
    for feature in layer
      key = parse(Int, AD.getfield(feature, "STATEFP"))
      if key in excluded continue end
      geom = GI.convert(LibGEOS,
        AD.forceto(AD.getgeom(feature), AD.wkbMultiPolygon)
      )
      push!(geoms, geom)
    end
  end

  # Combine into a single MultiPolygon with a cascaded union
  multipoly = geoms |> GeometryCollection |> LibGEOS.unaryUnion

  # Grow the land outward (a light simplification first keeps the buffer fast)
  if buffer > 0
    multipoly = LibGEOS.buffer(LibGEOS.topologyPreserveSimplify(multipoly, buffer / 10), buffer)
  end

  # Keep only the largest component (a Polygon can't hold disjoint pieces)
  main = largest_polygon(multipoly)

  # Small-tolerance simplification, then thin out vertices that are too close together.
  # Only the exterior ring is kept: interior holes (lakes, etc.) are dropped.
  ring = GI.coordinates(LibGEOS.topologyPreserveSimplify(main, tol))[1]
  out = LibGEOS.Polygon([thin_ring(ring, min_spacing)])

  if !LibGEOS.isValid(out)
    # Thinning can make a chord cross another part of the ring (e.g. across a narrow sound).
    # The GEOS reason includes the coordinates of the problem.
    @warn "Thinning made the boundary invalid: $(LibGEOS.isValidReason(out)); repairing with buffer(0)"
    ring = GI.coordinates(largest_polygon(LibGEOS.buffer(out, 0.0)))[1]
    out = LibGEOS.Polygon([ring])
    LibGEOS.isValid(out) || @warn "Boundary is still invalid after repair"
  end
  return out
end

function save_boundary_csv(out::Polygon, label)
  # Save a plot to check!
  fig = CairoMakie.plot(out)
  filename = joinpath("data", "USBoundary_$(label)")
  CairoMakie.save(filename * ".pdf", fig)
  coords = LibGEOS.boundary(out) |> LibGEOS.getCoordSeq |> LibGEOS.getCoordinates
  open(filename * ".csv", "w") do io
    CSV.write(io, [], writeheader = true, header = ["x", "y"])
    for (x, y) in coords
      CSV.write(io, (; x = [x], y = [y]), append = true)
    end
  end
end

function load_conus_triangulation(filepath;
    sizing = nothing,
    kwargs...
  )
  #
  boundary_points = [(row[1], row[2]) for row in eachrow(CSV.read(filepath, DataFrame))]
  boundary_unique = unique(boundary_points)
  lookup = Dict(key => i for (i, key) in enumerate(boundary_unique))
  curve = map(key -> lookup[key], boundary_points)
  mesh = AdaptiveRefinement.build_mesh(;
    data = boundary_unique,
    boundary_nodes = reverse(curve),
    kwargs...,
    sizing,
  )
  
  return mesh
end

# Settings that define a mesh; all are saved in the mesh's JLD2 file, under these names.
const MESH_SETTINGS = (:min_spacing, :buffer, :tol, :min_angle, :K, :min_sites, :min_area, :amin, :max_edge)

boundary_label(spacing, buffer, tol) = "min_spacing=$(spacing)_buffer=$(buffer)_tol=$(tol)"
boundary_path(spacing, buffer, tol) = joinpath("data", "USBoundary_$(boundary_label(spacing, buffer, tol)).csv")
mesh_path(spacing) = joinpath("data", "hmda-mesh_min_spacing=$(spacing).jld2")

# Boundary drawn over the maps: no buffer and no thinning, so Lake Michigan is visible.
overlay_path(tol = 0.05) = boundary_path(0.0, 0.0, tol)

# Draw the overlay boundary over every map panel of `fig` (axes with `DataAspect`).
function overlay_boundary!(fig;
    tol = 0.05,
    color = :black,
  )
  #
  bdd = CSV.read(overlay_path(tol), DataFrame)
  for ax in fig.content
    ax isa Axis && ax.aspect[] isa DataAspect || continue
    lines!(ax, bdd.x, bdd.y; color, linewidth = 0.75, xautolimits = false, yautolimits = false)
  end
  return fig
end

"""
    initialize(; spacing = DEFAULT_SPACING, buffer = DEFAULT_BUFFER, tol = 0.05,
      min_angle = 30.0, K = 500, min_sites = 10, min_area = sqrt(3) / 4 * spacing^2,
      amin = 3 * min_area, max_edge = 10 * spacing, rebuild = false)

Make sure the data, the US boundaries and the benchmark mesh exist, building whatever is missing.

Boundaries (`data/USBoundary_<settings>.csv`, see `extract_shapefile_boundary`):
- for the mesh: thinned to `spacing` and buffered by `buffer` (degrees), which fills Lake Michigan;
- for the overlay on the maps (`overlay_path`): no thinning and no buffer;
- `tol`: tolerance of the initial shape-preserving simplification, for both.

Mesh (`data/hmda-mesh_min_spacing=<spacing>.jld2`):
- `min_angle`, `min_area`, `max_edge`: quality and size limits of the triangles; `min_area`
  defaults to the area of an equilateral triangle with edge `spacing`;
- `K`, `min_sites`, `amin`: the density sizing field built from the observation locations
  (`AdaptiveRefinement.DensitySizing`); `amin` is the smallest triangle area it asks for.

The mesh is rebuilt when `rebuild = true` or when its saved settings differ from these;
`rebuild = true` also rebuilds the boundaries. The JLD2 file holds the mesh, every setting above
and the number of observations outside the mesh. That number is printed at the end.
"""
function initialize(;
    spacing = DEFAULT_SPACING,
    buffer = DEFAULT_BUFFER,
    tol = 0.05,
    min_angle = 30.0,
    K = 500,
    min_sites = 10,
    min_area = sqrt(3) / 4 * spacing^2,
    amin = 3 * min_area,
    max_edge = 10 * spacing,
    rebuild = false,
  )
  # Make sure the clean HMDA data is available in Arrow format.
  @info "Verifying we can load HMDA data"
  !ispath(ARROW_FILENAME) && @time "Missing Arrow file; this will take a while..." csv2arrow()
  !ispath(ARROW_CLEANED) && @time "Preprocessing data; this will take a while..." clean()
  tbl = @time "Loading clean Arrow file" load_data()
  sites = combine(groupby(tbl, [:Long, :Lat]), nrow => :n)   # observation locations and counts

  # US boundaries: buffered and thinned for the mesh, plain for the overlay on the maps
  label = boundary_label(spacing, buffer, tol)
  csv_bdd = boundary_path(spacing, buffer, tol)
  for (s, b) in ((spacing, buffer), (0.0, 0.0))
    if rebuild || !ispath(boundary_path(s, b, tol))
      @time "Building US boundary $(boundary_label(s, b, tol))" begin
        bdd = extract_shapefile_boundary(; tol, min_spacing = s, buffer = b)
        save_boundary_csv(bdd, boundary_label(s, b, tol))
      end
    end
  end

  # Mesh, adapted to the density of the observations
  settings = (; min_spacing = spacing, buffer, tol, min_angle, K, min_sites, min_area, amin, max_edge)
  path = mesh_path(spacing)
  if rebuild || !ispath(path) || !isequal(mesh_settings(; spacing), settings)
    ispath(path) && !rebuild && @info "Mesh settings changed; rebuilding $(path)"
    mesh = @time "Building mesh $(label)" begin
      xy = permutedims(Matrix{Float64}(sites[:, [:Long, :Lat]]))
      sizing = AdaptiveRefinement.DensitySizing(xy, sites.n; K, min_sites, amin)
      load_conus_triangulation(csv_bdd; inner = (; max_edge, min_angle, min_area), sizing)
    end
    cov = coverage(mesh, sites)
    JLD2.save(path, Dict{String,Any}(
      "mesh" => mesh,
      (String(k) => v for (k, v) in pairs(settings))...,
      "dropped" => cov.dropped,
      "nobs" => cov.n,
    ))
  else
    cov = coverage(get_mesh(; spacing), sites)
  end
  println("$(label): dropped $(cov.dropped) of $(cov.n) observations ",
    "($(round(100 * cov.dropped / cov.n; digits = 2))%) at $(cov.sites_dropped) of $(cov.sites) locations")
  return nothing
end

"""
    coverage(mesh, sites) -> (; dropped, n, sites_dropped, sites)

Observations outside `mesh`, from the distinct locations `sites` (columns `Long`, `Lat`, and
`n`, the number of observations at each).
"""
function coverage(mesh, sites)
  inside = [is_inside_mesh(mesh, (x, y)) for (x, y) in zip(sites.Long, sites.Lat)]
  return (;
    dropped = sum(sites.n[.!inside]; init = 0),
    n = sum(sites.n),
    sites_dropped = count(!, inside),
    sites = length(inside),
  )
end

"""
    get_mesh(; spacing = DEFAULT_SPACING)

The benchmark mesh built by `initialize(; spacing)`.
"""
function get_mesh(;
    spacing = DEFAULT_SPACING,
  )
  #
  path = mesh_path(spacing)
  isfile(path) || throw(ArgumentError("No mesh at $(path); run `initialize(; spacing = $(spacing))` first."))
  return JLD2.load(path, "mesh")
end

"""
    mesh_settings(; spacing = DEFAULT_SPACING)

The settings saved with the mesh, as a named tuple over `MESH_SETTINGS` (`missing` for any
the file does not hold, or for all of them if there is no file).
"""
function mesh_settings(;
    spacing = DEFAULT_SPACING,
  )
  #
  path = mesh_path(spacing)
  saved = isfile(path) ? JLD2.load(path) : Dict{String,Any}()
  return NamedTuple{MESH_SETTINGS}(Tuple(get(saved, String(k), missing) for k in MESH_SETTINGS))
end

function get_tri_title(mesh)
  stats = statistics(mesh)
  return "$(stats.num_solid_triangles) triangles, $(stats.num_solid_vertices) vertices"
end

"""
    plot_mesh(; spacing = DEFAULT_SPACING)

Plot the benchmark mesh, with the overlay boundary in red, and save it as `figures/HMDA-mesh.pdf`.
"""
function plot_mesh(;
    spacing = DEFAULT_SPACING,
  )
  #
  mesh = get_mesh(; spacing)
  fig = Figure(size = (800, 500))
  ax = Axis(fig[1, 1]; title = get_tri_title(mesh), aspect = DataAspect())
  triplot!(ax, mesh)
  overlay_boundary!(fig; color = :firebrick)
  mkpath("figures")
  save(joinpath("figures", "HMDA-mesh.pdf"), fig)
  return fig
end

function is_inside_mesh(mesh::Triangulation, s)
  return DelaunayTriangulation.dist(mesh, s) >= 0
end

is_inside_mesh(mesh::Triangulation) = Base.Fix1(is_inside_mesh, mesh)

function formula_yu2025()
  return @formula(0 ~
    LoanTerm + LoanType +
    Ethnicity + Race + Sex + Age +
    log(Income) + log(DTI) + log(Tpop) + 
    Tminority + log(Tincome) + log(Mincome)
  )
end

function get_modelmatrix(tbl)
  formula = formula_yu2025()
  mf = ModelFrame(formula, tbl)
  mm = ModelMatrix(mf)
  return mf, mm
end

function load_data()
  tbl_full = Arrow.Table(ARROW_CLEANED) |> DataFrame
  tbl_full = filter(row -> row.Income > 0 && row.DTI > 0 && row.Tpop > 0 && row.Tincome > 0 && row.Mincome > 0, tbl_full)
  return tbl_full
end

function get_subsample(tbl_full, sample_pct)
  n_full = nrow(tbl_full)
  n_sample = round(Int, n_full * sample_pct)
  mask = zeros(Bool, n_full)
  mask[1:n_sample] .= 1
  shuffle!(mask)
  return tbl_full[mask, :]
end

#
# DATA FOR THE FULL-DATA BENCHMARK
#

# Columns of the Yu et al. design that get vertex-specific coefficients; all other columns are
# shared (non-spatial). Names as given by `coefnames(mf)`. The two sets are disjoint, so the
# shared coefficients are identifiable (no overlap with the constant field in the penalty's
# null space).
const SPATIAL_COEFS = ["(Intercept)", "LoanTerm", "log(DTI)"]

"""
    standardize!(M) -> (mu, sd)

Centre and scale each column of `M` in place, except 0/1 columns (the intercept and the
dummies), which keep `mu = 0`, `sd = 1`.
"""
function standardize!(M::AbstractMatrix)
  mu, sd = zeros(size(M, 2)), ones(size(M, 2))
  for j in axes(M, 2)
    x = view(M, :, j)
    all(xi -> iszero(xi) || isone(xi), x) && continue
    mu[j] = mean(x)
    sd[j] = std(x; mean = mu[j])
    @. x = (x - mu[j]) / sd[j]
  end
  return mu, sd
end

"""
    prepare_data(mesh; spatial_coefs = SPATIAL_COEFS)

Load the full cleaned data (no subsampling), keep the observations inside `mesh`, standardize
the design on that sample, and split it into the spatial `X` and shared `XN` columns. `mesh`
may also be a collection of meshes, to keep the sample they share. Returns
`(; y, X, XN, S, spatial_names, shared_names, standardization)`.
"""
function prepare_data(meshes;
    spatial_coefs = SPATIAL_COEFS,
  )
  #
  tbl = load_data()
  mf, mm = get_modelmatrix(tbl)
  names = coefnames(mf)

  # Resolve the column split first, so a bad name fails before the expensive steps.
  idx_spatial = map(spatial_coefs) do name
    j = findfirst(==(name), names)
    isnothing(j) && throw(ArgumentError("Spatial coefficient $(repr(name)) is not in the design; columns are $(names)."))
    j
  end
  idx_shared = setdiff(axes(mm.m, 2), idx_spatial)

  # Observations inside the mesh (inside all of them, for several); (Long, Lat) is the
  # coordinate order of the meshes.
  meshes = meshes isa Triangulation ? (meshes,) : meshes
  S_all = permutedims([tbl.Long tbl.Lat])
  inside = [all(mesh -> is_inside_mesh(mesh, s), meshes) for s in eachcol(S_all)]
  n_all, n = length(inside), count(inside)
  outside = length(meshes) == 1 ? "outside the mesh" : "outside at least one of the $(length(meshes)) meshes"
  @info "Kept $(n) of $(n_all) observations; $(n_all - n) lie $(outside)."

  M = mm.m[inside, :]
  mu, sd = standardize!(M)

  return (;
    y = Float64.(tbl.Denial[inside]),
    X = M[:, idx_spatial],
    XN = M[:, idx_shared],
    S = S_all[:, inside],
    spatial_names = names[idx_spatial],
    shared_names = names[idx_shared],
    standardization = (; names, mu, sd),
  )
end


#
# BENCHMARK: checkpointed stages
#
# For each penalty, cross validation chooses lambda once, with MM. Two cases are then fitted at
# that lambda, one per optimizer (see `OPTIMIZERS`):
#
#   mm      the package's own MM loop; `tol` bounds the largest per-vertex Newton decrement
#   lbfgs   `fit_coefficient_options!` with joint L-BFGS steps and the MM Jacobi
#           preconditioner; `tol` bounds ‖∇F‖∞, F the penalized negative log-likelihood
#
# The two stopping rules differ, so after every fit `fit_accuracy` measures both models with
# the same code: F/n and (1/n)‖∇F‖∞. By default the L-BFGS tolerance is set to the gradient the
# MM fit reaches, so both optimizers stop at the same accuracy.
#
# Checkpoints, in `models/`:
#
#   <penalty case>_cv.jld2   :cv         lambda by cross validation (MM), shared by both optimizers
#   <case>_fit.jld2          :fit        fit at the CV lambda; parameters and accuracy
#   <case>_inference.jld2    :inference  5-fold cross-fitted DML for the shared coefficients
#   <case>_report.jld2       :report     table rows, figures and diagnostics
#
# `run_yu2025(; start = s)` loads the stages before `s` from their checkpoints and runs `s` and
# every stage after it:
#   start = :fit        reuse the CV lambda, then fit + inference + report
#   start = :inference  reuse the fitted parameters, then inference + report
#   start = :report     reuse everything; only redraw tables and figures
#
# Checkpoints hold plain parameters, never the model object, because the model holds the data
# (> 1M observations). The model is rebuilt from the data and the mesh; see `restore_model`.
#

const STAGES = (:cv, :fit, :inference, :report)

# Whether `stage` runs when the benchmark starts at `start`.
runs(start, stage) = findfirst(==(stage), STAGES) >= findfirst(==(start), STAGES)

# `fitmodel` keywords shared by CV, the fits and the DML refits.
const DEFAULT_OPTS = (;
  maxiter = 2000,
  backtrack = 16,
  nchunks = 1,
  verbose = false,
)

# Optimizer-specific `fitmodel` keywords. The L-BFGS `tol` is added at run time as `n * epsilon`
# (see `run_yu2025`): its stopping rule is on the gradient of the sum over all n observations.
const OPTIMIZERS = (;
  mm = (; optimizer = :mm, tol = 1e-4),   # largest per-vertex Newton decrement
  lbfgs = (; optimizer = :lbfgs, update = :joint, preconditioner = :jacobi_mm),
)

const DEFAULT_CV = (;
  # The likelihood is a sum over ~1M observations, so lambda is relative to the
  # counts at the vertices: at 1e3 nearly every vertex is penalty-dominated,
  # which is close to a global GLM.
  grid_lambda = reverse(logrange(1e-1, 1e2, 10)),
  nfolds = 5,
  train_prop = 0.8,
)

# Cross-fitted DML for the shared coefficients; see `?SpatialRegression.inference`.
const DML_OPTS = (;
  folds = 5,
  ridge = 0.1,
  alpha = 0.05,
)

penalty_label(::L2Squared) = "Ridge"
penalty_label(::L1Approx) = "L1Smooth"
optimizer_label(o::Symbol) = o === :mm ? "MM" : o === :lbfgs ? "L-BFGS" : string(o)
mesh_label(spacing) = "min_spacing=$(spacing)"
penalty_case(penalty, spacing) = "HMDA_full_$(penalty_label(penalty))_$(mesh_label(spacing))"
case_name(penalty, optimizer, spacing) = "HMDA_full_$(penalty_label(penalty))_$(optimizer)_$(mesh_label(spacing))"

checkpoint_path(case, stage) = joinpath("models", "$(case)_$(stage).jld2")

function save_checkpoint(case, stage, x)
  JLD2.save(checkpoint_path(case, stage), String(stage), x)
  return x
end

function load_checkpoint(case, stage)
  path = checkpoint_path(case, stage)
  isfile(path) || throw(ArgumentError("No checkpoint $(path); start from an earlier stage."))
  @info "Loading checkpoint $(path)"
  return JLD2.load(path, String(stage))
end

# Cheap summary of the data, saved with the fit so a restore can check it gets the same data.
data_fingerprint(data) = (; n = length(data.y), y = sum(data.y), X = sum(data.X), XN = sum(data.XN), S = sum(data.S))

function check_fingerprint(saved, data)
  current = data_fingerprint(data)
  all(isapprox(saved[k], current[k]; rtol = 1e-10) for k in keys(current)) || throw(ArgumentError(
    "The data differ from the checkpoint (saved $(saved), now $(current)); start from an earlier stage."))
  return nothing
end

"""
    vertex_permutation(saved, model) -> perm

`perm[k]` is the column of a checkpoint that belongs to column `k` of
`param_vertex_coeff(model)`. `saved` holds the `ids` (`SR.vertex_ids`, triangulation ids) and
`locations` (`SR.vertex_locations`) recorded with that checkpoint. Columns are matched by id,
then the locations are compared, so a different mesh is an error rather than a silent mix-up.
The mesh is loaded from the same JLD2 file, so `perm` is normally the identity.
"""
function vertex_permutation(saved, model)
  ids = SR.vertex_ids(model)
  length(ids) == length(saved.ids) || throw(DimensionMismatch(
    "The mesh has $(length(ids)) vertices; the checkpoint has $(length(saved.ids))."))
  perm = if ids == saved.ids
    collect(eachindex(ids))
  else
    lookup = Dict(id => j for (j, id) in enumerate(saved.ids))
    p = map(ids) do id
      get(lookup, id) do
        throw(ArgumentError("Vertex id $(id) is not in the checkpoint: the mesh has changed."))
      end
    end
    @info "Vertex order differs from the checkpoint; matched by triangulation id."
    p
  end
  SR.vertex_locations(model) == saved.locations[:, perm] ||
    throw(ArgumentError("Vertex locations differ from the checkpoint: the mesh has changed."))
  return perm
end

"""
    fit_accuracy(model; nchunks) -> (; objective, gradient)

`F/n` and `(1/n)‖∇F‖∞` at the fitted parameters, where `F` is the penalized negative
log-likelihood (`model(lambda)`) and `n` the number of observations. The gradient is the
package's generic coefficient gradient over the vertex and shared coefficients, as its MM
driver evaluates it. Every fit is measured with this one function, so the numbers are
comparable whatever stopping rule the fit used.
"""
function fit_accuracy(model;
    nchunks,
  )
  #
  lambda = SR.param_lambda(model)
  SR.update_caches!(model; nchunks)
  F = model(lambda; nchunks)
  work = SR.CoefficientWork(model, nchunks)
  g, _, _ = SR.coefficient_derivatives(model, work, lambda, :joint, :none)
  n = sum(T -> length(T.y), model.triobs)
  return (; objective = F / n, gradient = norm(g, Inf) / n)
end

"""
    restore_model(fit, data, mesh, penalty) -> model

Rebuild the fitted model from a `:fit` checkpoint without refitting:

1. Build and initialize the model from the data and the mesh, as `fitmodel` does, and make
   sure it carries `penalty` (the DML refits read the penalty from the model).
2. Set the saved parameters with the package setters, columns matched by `vertex_permutation`.
   `set_param_shared_coeff!` also refreshes the per-vertex offsets.
3. Refresh the caches, which the setters leave stale.
4. Restore the fit state (`param_lambda` reads `model.state.lambda`, and `inference` requires
   `model.state.converged`).
5. Check the penalized objective `F/n` against the checkpoint; this also checks the penalty
   and lambda.

The order of `model.triobs` doesn't matter: parameters live on vertices, and each
`TriangleObs` keeps the original indices of its observations (`T.idx`).
"""
function restore_model(fit, data, mesh, penalty)
  (; y, X, XN, S) = data
  check_fingerprint(fit.fingerprint, data)
  fit.penalty == penalty_label(penalty) || throw(ArgumentError(
    "The checkpoint is for penalty $(fit.penalty), not $(penalty_label(penalty))."))
  family, link, nchunks = Binomial(), LogitLink(), fit.opts.nchunks

  # 1. Build and initialize.
  VT = SR.infer_vertex_type(VertexGLM, family, link)
  model = SR.create_model(VT, y, X, S, mesh; XN, nchunks, family, link)
  SR.initialize!(model)
  isequal(model.penalty, penalty) || (model = SR.Accessors.@set model.penalty = penalty)

  # 2.-3. Parameters, then caches.
  (; B, beta_N, dispersion, lambda) = fit.params
  SR.set_param_vertex_coeff!(model, B[:, vertex_permutation(fit, model)])
  SR.set_param_shared_coeff!(model, beta_N)
  SR.needs_dispersion(model) && SR.set_param_dispersion!(model, dispersion)
  SR.update_caches!(model; nchunks)

  # 4. Fit state: (fitted, converged, lambda, line-search failures, max decrement).
  state = SR.FittedState(true, fit.converged, lambda, fit.lsfailure, fit.decrement)
  model = SR.Accessors.@set model.state = state

  # 5. Check.
  acc = fit_accuracy(model; nchunks)
  if isapprox(acc.objective, fit.objective; rtol = 1e-10)
    @info "Restored the fitted model; F/n = $(acc.objective) matches the checkpoint."
  else
    @warn "Restored F/n = $(acc.objective) differs from the checkpoint's $(fit.objective)."
  end
  return model
end

# Compile the fit (and the accuracy measure) for one (penalty, optimizer) on a small subsample,
# so the timed fit excludes compilation.
function warmup!(warmed, data, mesh, penalty, opts, seed;
    pct = 0.01,
  )
  #
  key = (typeof(penalty), opts.optimizer)
  key in warmed && return nothing
  (; y, X, XN, S) = data
  n = length(y)
  iw = sort!(randperm(Xoshiro(seed), n)[1:min(n, max(1000, round(Int, pct * n)))])
  with_logger(NullLogger()) do   # non-convergence warnings are expected here
    r = SR.fitmodel(VertexGLM, y[iw], X[iw, :], S[:, iw], mesh;
      merge(opts, (; XN = XN[iw, :], family = Binomial(), link = LogitLink(), penalty, lambda = 1.0, maxiter = 10))...)
    fit_accuracy(r.model; nchunks = opts.nchunks)
  end
  push!(warmed, key)
  return nothing
end

#
# FIGURES
#
# In the style of the package's Makie extension, reusing its helpers and palette.
#
function makie_ext()
  E = Base.get_extension(SpatialRegression, :SpatialRegressionMakieExt)
  isnothing(E) && error("The SpatialRegression Makie extension is not loaded.")
  return E
end

"""
    face_sums(model, S, z; buffer = false) -> (F, total, count)

As `SR.face_means`, but the sum and the number of the `z` in each triangle of
`SR.mesh_faces(model; buffer)`.
"""
function face_sums(model, S, z;
    buffer = false,
  )
  #
  F = SR.mesh_faces(model; buffer)
  key = Dict(Tuple(sort(F[t, :])) => t for t in axes(F, 1))
  total, count = zeros(size(F, 1)), zeros(Int, size(F, 1))
  for i in eachindex(z)
    t = get(key, SR.locate(model.mesh, view(S, :, i)), 0)
    t == 0 && continue
    total[t] += z[i]
    count[t] += 1
  end
  return F, total, count
end

# Panel filler that colours each face of `F` by `values` (NaN faces are transparent). Each face
# gets its own copy of the vertices, so it gets a single colour.
function face_fill(P, F, values, style;
    subtitle = nothing,
  )
  #
  Pf = P[vec(permutedims(F)), :]
  Ff = collect(reshape(1:3size(F, 1), 3, :)')
  color = repeat(values; inner = 3)
  return function (ax)
    mesh!(ax, Pf, Ff; color, nan_color = :transparent, style...)
    isnothing(subtitle) || (ax.subtitle = subtitle)
  end
end

# PIT histogram (uniform under the model) and normal Q-Q plot of the randomized PIT residuals.
function plot_pit_diagnostics(z;
    rng,
    nqq = 50_000,
  )
  #
  E = makie_ext()
  n = length(z)
  zq = n <= nqq ? z : z[randperm(rng, n)[1:nqq]]
  q = SR.qq_data(zq)
  fig = Figure()
  ax = Axis(fig[1, 1]; title = "Randomized PIT histogram", subtitle = "uniform under the model",
    titlefont = :regular, xlabel = "u", ylabel = "density", width = E.PANEL, height = E.PANEL)
  hist!(ax, cdf.(Normal(), z); bins = 20, normalization = :pdf, color = (E.ACCENT, 0.7),
    strokecolor = E.SURFACE, strokewidth = 1)
  hlines!(ax, 1; color = E.INK_SECONDARY, linestyle = :dash, linewidth = 1)
  ax = Axis(fig[1, 2]; title = "Normal Q-Q plot of randomized PIT residuals",
    subtitle = "$(length(zq)) of $(n) observations", titlefont = :regular,
    xlabel = "standard normal quantile", ylabel = "PIT residual", aspect = 1,
    width = E.PANEL, height = E.PANEL)
  ablines!(ax, 0, 1; color = E.INK_SECONDARY, linestyle = :dash, linewidth = 1)
  scatter!(ax, q.theoretical, q.sample; color = E.ACCENT, markersize = 3, rasterize = 2)
  resize_to_layout!(fig)
  return fig
end

# Map of √n × mean PIT residual per triangle, which is N(0, 1) under the model whatever the
# number of observations n in the triangle (a plain mean is mostly noise in small triangles).
function plot_pit_map(model, S, z;
    buffer = false,
  )
  #
  E = makie_ext()
  P = permutedims(SR.vertex_locations(model))
  F, total, count = face_sums(model, S, z; buffer)
  stat = [c > 0 ? t / sqrt(c) : NaN for (t, c) in zip(total, count)]
  style = (; colormap = E.DIVERGING, colorrange = (-3, 3),
    lowclip = E.DIVERGING[0.0], highclip = E.DIVERGING[1.0])
  fill! = face_fill(P, F, stat, style; subtitle = "√n × mean; N(0, 1) under the model")
  rows = [(; name = "√n × mean PIT residual", style,
    panels = [(; title = "Randomized PIT residual per triangle", fill!)])]
  return E._map_grid(model, rows; buffer)
end

# Observed denial rate and mean fitted probability per triangle, side by side on one scale.
# Triangles with fewer than `min_count` observations are left blank.
function plot_observed_predicted(model, S, y, phat;
    buffer = false,
    min_count = 10,
  )
  #
  E = makie_ext()
  P = permutedims(SR.vertex_locations(model))
  F, obs, count = face_sums(model, S, y; buffer)
  _, pred, _ = face_sums(model, S, phat; buffer)
  rate(total) = [c >= min_count ? t / c : NaN for (t, c) in zip(total, count)]
  obs_rate, pred_rate = rate(obs), rate(pred)
  shown = filter(isfinite, vcat(obs_rate, pred_rate))
  hi = isempty(shown) ? 1.0 : quantile(shown, 0.99)
  cmap = isdefined(E, :SEQUENTIAL) ? E.SEQUENTIAL : :viridis
  top = cmap isa Symbol ? cgrad(cmap)[1.0] : cmap[1.0]
  style = (; colormap = cmap, colorrange = (0.0, hi), highclip = top)
  sub = "triangles with ≥ $(min_count) observations"
  rows = [(; name = "P(denial)", style, panels = [
    (; title = "Observed denial rate", fill! = face_fill(P, F, obs_rate, style; subtitle = sub)),
    (; title = "Mean fitted probability", fill! = face_fill(P, F, pred_rate, style; subtitle = sub)),
  ])]
  return E._map_grid(model, rows; buffer)
end

"""
    calibration_table(y, p; nbins = 10)

Observed denial rate against mean predicted probability in `nbins` quantile bins of `p`.
"""
function calibration_table(y, p;
    nbins = 10,
  )
  #
  edges = quantile(p, range(0, 1; length = nbins + 1))
  bin = clamp.(searchsortedlast.(Ref(edges), p), 1, nbins)
  rows = map(1:nbins) do b
    mask = bin .== b
    (; bin = b, n = count(mask), mean_pred = mean(p[mask]), obs_rate = mean(y[mask]))
  end
  return DataFrame(rows)
end

#
# Stages
#

function stage_cv(pcase, data, mesh, penalty, opts, cv_opts, seed)
  (; y, X, XN, S) = data
  @info "$(pcase): cross validation (MM) over lambda ∈ $(collect(cv_opts.grid_lambda))"
  timed = @timed SR.cv(VertexGLM, y, X, S, mesh;
    XN, rng = Xoshiro(seed), family = Binomial(), link = LogitLink(), penalty, opts..., cv_opts...)
  # Drop the n-sized index vectors; keep the scores and settings (`plot_cv` uses them).
  res = merge(Base.structdiff(timed.value, NamedTuple{(:idx_cv, :idx_tes)}), (; time = timed.time))
  i, m = res.best_lambda_index, length(res.grid_lambda)
  (i == 1 || i == m) &&
    @warn "$(pcase): the CV choice lambda = $(res.best_lambda) is at the edge of the grid; widen `grid_lambda`."
  all(res.conv_tra) ||
    @warn "$(pcase): $(count(!, res.conv_tra)) of $(length(res.conv_tra)) CV fits did not converge."
  return save_checkpoint(pcase, :cv, res)
end

function stage_fit(case, data, mesh, spacing, penalty, lambda, opts)
  (; y, X, XN, S) = data
  nchunks = opts.nchunks
  @info "$(case): fitting at lambda = $(lambda) with $(optimizer_label(opts.optimizer)), tol = $(opts.tol)"
  timed = @timed SR.fitmodel(VertexGLM, y, X, S, mesh;
    XN, family = Binomial(), link = LogitLink(), penalty, lambda, opts...)
  (; iterations, model, converged) = timed.value
  converged ||
    @warn "$(case): did not converge in $(iterations) iterations; its time is time to maxiter, and DML is skipped."
  acc = fit_accuracy(model; nchunks)
  @info "$(case): $(iterations) iterations in $(round(timed.time / 60; digits = 2)) min; " *
    "F/n = $(acc.objective), (1/n)‖∇F‖∞ = $(acc.gradient)"
  fit = (;
    penalty = penalty_label(penalty), optimizer = opts.optimizer, spacing,
    params = SR.param_all(model),            # (; B, beta_N, dispersion, lambda); B is p × V
    ids = SR.vertex_ids(model),              # triangulation id of each column of B
    locations = SR.vertex_locations(model),  # 2 × V, same column order
    nobs = SR.vertex_nobs(model),
    iterations, converged, time = timed.time,
    negloglik = SR.eval_negloglik(model; nchunks),
    acc.objective, acc.gradient,             # F/n and (1/n)‖∇F‖∞, see `fit_accuracy`
    decrement = model.state.decrement,       # NaN for L-BFGS
    lsfailure = model.state.lsfailure,
    fingerprint = data_fingerprint(data), opts,
    data.spatial_names, data.shared_names, data.standardization,
  )
  save_checkpoint(case, :fit, fit)
  return fit, model
end

"""
    stage_inference(case, model, opts, dml_opts, seed)

Cross-fitted DML for the shared coefficients (`SR.inference(model; method = :dml)`). The
training refits use `opts`, i.e. the case's own optimizer and tolerance. The fold labels
depend only on `seed` and `n`, so every case uses the same folds. A fit that did not converge,
or a refit that fails, is recorded (`ok = false`, with the `reason`) instead of stopping the
benchmark.
"""
function stage_inference(case, model, opts, dml_opts, seed)
  if !model.state.converged
    @warn "$(case): the fit did not converge; skipping DML."
    return save_checkpoint(case, :inference, (; ok = false, reason = "the fit did not converge", time = NaN))
  end
  @info "$(case): DML inference, $(dml_opts.folds) folds"
  t0 = time()
  ci = try
    SR.inference(model; method = :dml, dml_opts..., options = opts,
      rng = Xoshiro(seed + 1), keep = true, progress = true)
  catch e
    e isa InterruptException && rethrow()
    reason = sprint(showerror, e)
    @warn "$(case): DML failed: $(reason)"
    return save_checkpoint(case, :inference, (; ok = false, reason, time = time() - t0))
  end
  elapsed = time() - t0
  @info "$(case): DML condition number $(ci.condition); largest projection imbalance " *
    "$(maximum(d.imbalance for d in ci.diagnostics))"
  # `beta_N` repeats estimate/se/lb/ub; `fold_coefficients` (keep = true) allows reusing the
  # training fits with `folds = fold_ids`.
  res = merge(Base.structdiff(ci, NamedTuple{(:method, :beta_N)}), (; ok = true, reason = "", time = elapsed))
  return save_checkpoint(case, :inference, res)
end

"""
    stage_report(case, data, model, fit, ci; seed)

Figures (saved as `figures/<case>_<name>.pdf`) and the rows of the tables. Maps show the
plain boundary (`overlay_boundary!`), since the mesh covers Lake Michigan.
"""
function stage_report(case, data, model, fit, ci;
    seed,
  )
  #
  (; y, X, XN, S, spatial_names, shared_names) = data
  figpath(name) = joinpath("figures", "$(case)_$(name).pdf")
  savemap(name, fig) = save(figpath(name), overlay_boundary!(fig))

  # Coefficient surfaces β(s), estimates only: the spatial effects are nuisance parameters.
  savemap("coefficients",
    SR.plot_coefficients(model; coef = 1:length(spatial_names), names = spatial_names, buffer = false))

  # Fitted probabilities on the observed data against the observed denial rate.
  phat = SR.predict(model, X, S; XN)
  savemap("prediction", plot_observed_predicted(model, S, y, phat))

  # Randomized PIT residuals: histogram + Q-Q plot, and a calibrated map per triangle.
  z = SR.pit_residuals(model, y, X, S; XN, rng = Xoshiro(seed + 2))
  save(figpath("pit"), plot_pit_diagnostics(z; rng = Xoshiro(seed)))
  savemap("residuals_pit", plot_pit_map(model, S, z))

  penalty, optimizer = fit.penalty, optimizer_label(fit.optimizer)
  regression = map(eachindex(shared_names)) do j
    (; Penalty = penalty, Optimizer = optimizer, Term = shared_names[j],
      Estimate = ci.ok ? ci.estimate[j] : missing, SE = ci.ok ? ci.se[j] : missing,
      lb = ci.ok ? ci.lb[j] : missing, ub = ci.ok ? ci.ub[j] : missing)
  end
  calibration = Tables.columntable(calibration_table(y, phat))
  diagnostics = (; brier = mean(abs2, y .- phat),
    pit_mean = mean(z),   # ≈ 0 under the model
    pit_sd = std(z))      # ≈ 1 under the model
  @info "$(case): Brier score $(diagnostics.brier); PIT mean $(diagnostics.pit_mean), sd $(diagnostics.pit_sd)"
  return (; regression, calibration, diagnostics)
end

# Fit, inference and report for one (penalty, optimizer) at the CV lambda.
function run_case(data, mesh, spacing, penalty, lambda;
    start,
    opts,
    dml_opts,
    seed,
    warmed,
  )
  #
  case = case_name(penalty, opts.optimizer, spacing)

  if runs(start, :fit)
    warmup!(warmed, data, mesh, penalty, opts, seed)
    fit, model = stage_fit(case, data, mesh, spacing, penalty, lambda, opts)
  else
    fit = load_checkpoint(case, :fit)
    fit.optimizer == opts.optimizer || throw(ArgumentError(
      "$(case): the checkpoint is for optimizer $(fit.optimizer), not $(opts.optimizer)."))
    isapprox(fit.params.lambda, lambda) ||
      @warn "$(case): the fit checkpoint used lambda = $(fit.params.lambda), but CV chose $(lambda)."
    model = restore_model(fit, data, mesh, penalty)
  end

  # The options the fit actually used, so the DML refits match it even after a restore.
  ci = runs(start, :inference) ? stage_inference(case, model, fit.opts, dml_opts, seed) :
    load_checkpoint(case, :inference)

  timed = @timed stage_report(case, data, model, fit, ci; seed)
  report = save_checkpoint(case, :report, merge(timed.value, (; time = timed.time)))
  return (; fit, ci, report)
end

# CV with MM, then both optimizers at the CV lambda.
function run_penalty(data, mesh, spacing, penalty;
    start,
    opts,
    optimizers,
    epsilon,
    cv_opts,
    dml_opts,
    seed,
    warmed,
  )
  #
  pcase = penalty_case(penalty, spacing)
  # CV goes through the package's MM loop; it gets the MM tolerance but not the `optimizer` key.
  cv_fit_opts = merge(opts, Base.structdiff(optimizers.mm, NamedTuple{(:optimizer,)}))
  cvres = runs(start, :cv) ? stage_cv(pcase, data, mesh, penalty, cv_fit_opts, cv_opts, seed) :
    load_checkpoint(pcase, :cv)
  save(joinpath("figures", "$(pcase)_cv.pdf"), SR.plot_cv(cvres))
  lambda = cvres.best_lambda

  mm = run_case(data, mesh, spacing, penalty, lambda;
    start, opts = merge(opts, optimizers.mm), dml_opts, seed, warmed)

  # L-BFGS stops on ‖∇F‖∞ ≤ tol; by default at the accuracy MM reached.
  eps = something(epsilon, mm.fit.gradient)
  isfinite(eps) && eps > 0 || throw(ArgumentError("Invalid L-BFGS tolerance epsilon = $(eps)."))
  if !mm.fit.converged && isnothing(epsilon)
    @warn "$(pcase): MM did not converge; L-BFGS is held to the accuracy MM reached at maxiter."
  end
  lbfgs = run_case(data, mesh, spacing, penalty, lambda;
    start, opts = merge(opts, optimizers.lbfgs, (; tol = length(data.y) * eps)), dml_opts, seed, warmed)

  cases = (mm, lbfgs)
  runtime = [runtime_row(c, i == 1 ? cvres.time : missing) for (i, c) in enumerate(cases)]
  return (; cases, runtime, comparison = comparison_row(mm, lbfgs))
end

minutes(t) = ismissing(t) || isnan(t) ? missing : round(t / 60; digits = 2)

function runtime_row(c, cv_time)
  return (;
    Penalty = c.fit.penalty,
    Optimizer = optimizer_label(c.fit.optimizer),
    lambda = c.fit.params.lambda,
    tol = c.fit.opts.tol,
    cv_minutes = minutes(cv_time),        # CV runs once per penalty, with MM
    fit_minutes = minutes(c.fit.time),
    dml_minutes = minutes(c.ci.time),     # all DML folds, refits included
    report_minutes = minutes(c.report.time),
    iterations = c.fit.iterations,
    converged = c.fit.converged,
    objective = round(c.fit.objective; sigdigits = 10),   # F/n
    gradient = round(c.fit.gradient; sigdigits = 3),      # (1/n)‖∇F‖∞
  )
end

# How far apart the two optimizers end up on the same problem (L-BFGS minus MM).
function comparison_row(mm, lbfgs)
  a, b = mm.fit, lbfgs.fit
  perm = indexin(a.ids, b.ids)
  any(isnothing, perm) && throw(ArgumentError("The MM and L-BFGS fits use different meshes."))
  both = mm.ci.ok && lbfgs.ci.ok
  return (;
    Penalty = a.penalty,
    lambda = a.params.lambda,
    objective_diff = b.objective - a.objective,
    max_abs_diff_B = maximum(abs, b.params.B[:, perm] .- a.params.B),
    max_abs_diff_beta_N = maximum(abs, b.params.beta_N .- a.params.beta_N),
    max_abs_diff_estimate = both ? maximum(abs, lbfgs.ci.estimate .- mm.ci.estimate) : missing,
    max_rel_diff_se = both ? maximum(abs.(lbfgs.ci.se .- mm.ci.se) ./ mm.ci.se) : missing,
  )
end

function write_table(path, tbl)
  open(path, "w") do io
    pretty_table(io, tbl; backend = :latex)
  end
  display(tbl)
  return path
end

fmt3(x) = ismissing(x) ? missing : round(x; digits = 3)
ci_string(lb, ub) = ismissing(lb) ? missing : @sprintf("[%.3f, %.3f]", lb, ub)

"""
    run_yu2025(; start = :cv, penalties, spacing = DEFAULT_SPACING, epsilon = nothing,
      opts = DEFAULT_OPTS, optimizers = OPTIMIZERS, cv_opts = DEFAULT_CV,
      dml_opts = DML_OPTS, seed = 1903)

Full-data benchmark of MM against L-BFGS (joint updates, MM Jacobi preconditioner) on the mesh
from `initialize(; spacing)`. For each penalty, CV chooses lambda once with MM; both optimizers
are fitted at that lambda, and the shared coefficients get marginal intervals from 5-fold
cross-fitted DML. Stages run from `start` on (see `STAGES`; earlier stages are loaded from
`models/`).

L-BFGS stops when `(1/n)‖∇F‖∞ ≤ epsilon`. With `epsilon = nothing` (default) it is the value
the MM fit reaches, so both stop at the same accuracy. The DML training folds hold about
`(K - 1)/K` of the data, so the same absolute tolerance is slightly looser per observation there.

Writes, with `<mesh>` = `min_spacing=<spacing>`:

- `tables/HMDA_full_<mesh>_regression.txt`: `Penalty, Optimizer, Term, Estimate, SE, 95% CI`
  for the shared coefficients, on the standardized log-odds scale; `Estimate` is the
  cross-fitted DML estimate;
- `tables/HMDA_full_<mesh>_runtime.txt`: per case, lambda, tolerance, CV / fit / DML / report
  minutes, iterations, convergence, `objective` = F/n and `gradient` = (1/n)‖∇F‖∞;
- `tables/HMDA_full_<mesh>_comparison.txt`: per penalty, L-BFGS minus MM: F/n, largest
  coefficient differences, largest DML estimate difference and relative SE difference;
- `tables/HMDA_full_<mesh>_calibration.txt`: decile calibration for each case;
- `figures/HMDA_full_<penalty>_<mesh>_cv.pdf`, and per case
  `figures/HMDA_full_<penalty>_<optimizer>_<mesh>_*.pdf`: `coefficients` (estimates),
  `prediction` (observed rate and mean fitted probability per triangle), `pit` (histogram and
  Q-Q plot), `residuals_pit`;
- `models/`: the checkpoints.

Examples:

    HMDA.run_yu2025()                                  # everything
    HMDA.run_yu2025(start = :fit)                      # reuse the CV lambda
    HMDA.run_yu2025(start = :inference)                # reuse the fitted parameters
    HMDA.run_yu2025(start = :report)                   # only redraw tables and figures
    HMDA.run_yu2025(start = :fit, epsilon = 1e-7)      # fixed L-BFGS accuracy
"""
function run_yu2025(;
    start::Symbol = :cv,
    penalties = (L2Squared(), L1Approx(sqrt(1e-4))),
    spacing = DEFAULT_SPACING,
    epsilon = nothing,
    opts = DEFAULT_OPTS,
    optimizers = OPTIMIZERS,
    cv_opts = DEFAULT_CV,
    dml_opts = DML_OPTS,
    seed = 1903,
  )
  # Add nchunks to optimizer options
  opts = (; opts..., nchunks = Threads.nthreads(), )
  start in STAGES || throw(ArgumentError("start must be one of $(STAGES); got $(repr(start))."))
  for key in (:lambda, :tol, :optimizer, :family, :link, :penalty, :XN)
    haskey(opts, key) && throw(ArgumentError("Remove `$(key)` from `opts`; it is set per optimizer or by the benchmark."))
  end
  mkpath.(("tables", "figures", "models"))

  mesh = get_mesh(; spacing)
  isfile(overlay_path()) || throw(ArgumentError("No $(overlay_path()); run `initialize()` first."))
  data = prepare_data(mesh)
  stats = statistics(mesh)
  @info "Mesh $(mesh_label(spacing)): $(stats.num_solid_triangles) triangles, $(stats.num_solid_vertices) vertices; " *
    "n = $(length(data.y)), $(size(data.X, 2)) spatial and $(size(data.XN, 2)) shared columns"

  warmed = Set{Tuple{DataType,Symbol}}()
  results = [run_penalty(data, mesh, spacing, penalty;
               start, opts, optimizers, epsilon, cv_opts, dml_opts, seed, warmed)
             for penalty in penalties]
  cases = [c for r in results for c in r.cases]
  prefix = joinpath("tables", "HMDA_full_$(mesh_label(spacing))")

  # Regression table: shared coefficients, standardized log-odds scale.
  rows = [row for c in cases for row in c.report.regression]
  regression = DataFrame(
    "Penalty" => [r.Penalty for r in rows],
    "Optimizer" => [r.Optimizer for r in rows],
    "Term" => [r.Term for r in rows],
    "Estimate" => [fmt3(r.Estimate) for r in rows],
    "SE" => [fmt3(r.SE) for r in rows],
    "$(round(Int, 100 * (1 - dml_opts.alpha)))% CI" => [ci_string(r.lb, r.ub) for r in rows],
  )
  write_table("$(prefix)_regression.txt", regression)

  runtime = DataFrame(Tables.dictrowtable([row for r in results for row in r.runtime]))
  write_table("$(prefix)_runtime.txt", runtime)
  all(runtime.converged) ||
    @warn "Not every fit converged; their timings are time to maxiter = $(opts.maxiter)."
  failed = [c for c in cases if !c.ci.ok]
  isempty(failed) || @warn "DML has no intervals for: " *
    join(("$(c.fit.penalty) $(optimizer_label(c.fit.optimizer)) ($(c.ci.reason))" for c in failed), "; ")

  comparison = DataFrame(Tables.dictrowtable([r.comparison for r in results]))
  write_table("$(prefix)_comparison.txt", comparison)

  calibration = reduce(vcat, [insertcols(DataFrame(c.report.calibration), 1,
      :Penalty => c.fit.penalty, :Optimizer => optimizer_label(c.fit.optimizer)) for c in cases])
  write_table("$(prefix)_calibration.txt", calibration)
  return nothing
end

end # module
