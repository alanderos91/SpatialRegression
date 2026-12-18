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
- `run_yu2025(; start = :cv)`: Run the benchmark on the full data for each penalty: cross
  validation for lambda, the fit, a parametric bootstrap, then tables and figures. Each stage
  is checkpointed; `start = :fit`, `:bootstrap` or `:report` resumes from the checkpoints.
  Uses the covariates of Yu, Wang, and Wang (2025).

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
# Each case (penalty, on the benchmark mesh) runs four stages, each saved to
# `models/<case>_<stage>.jld2`:
#
#   :cv         choose lambda by cross validation
#   :fit        fit at the CV lambda; saves the parameters
#   :bootstrap  parametric bootstrap, refits at undersmooth × lambda
#   :report     tables, figures and diagnostics
#
# `run_yu2025(; start = s)` loads the stages before `s` from their checkpoints and runs `s` and
# every stage after it:
#   start = :fit        reuse the CV lambda, then fit + bootstrap + report
#   start = :bootstrap  reuse the fitted parameters, then bootstrap + report
#   start = :report     reuse everything; only redraw tables and figures
#
# Checkpoints hold plain parameters, never the model object, because the model holds the data
# (> 1M observations). The model is rebuilt from the data and the mesh; see `restore_model`.
#

const STAGES = (:cv, :fit, :bootstrap, :report)

# `fitmodel` keywords shared by CV, the fit and the bootstrap refits.
const DEFAULT_OPTS = (;
  maxiter = 2000,
  tol = 1e-4,       # largest per-vertex Newton decrement
  backtrack = 16,
  nchunks = Threads.nthreads(),
  verbose = false,
)

const DEFAULT_CV = (;
  # The likelihood is a sum over ~1M observations, so lambda is relative to the 
  # counts at the vertices: at 1e3 nearly every vertex is penalty-dominated,
  # which is close to a global GLM.
  grid_lambda = reverse(logrange(1e-1, 1e2, 10)),
  nfolds = 5,
  train_prop = 0.8,
)

const DEFAULT_BOOT = (;
  replicates = 199,
  alpha = 0.05,
  undersmooth = 0.1,
  refit = false,      # do not re-run CV!!!
  progress = true,
)

penalty_label(::L2Squared) = "Ridge"
penalty_label(::L1Approx) = "L1Smooth"
mesh_label(spacing) = "min_spacing=$(spacing)"
case_name(penalty, spacing) = "HMDA_full_$(penalty_label(penalty))_$(mesh_label(spacing))"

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
    restore_model(fit, data, mesh, penalty, opts) -> model

Rebuild the fitted model from a `:fit` checkpoint without refitting:

1. Build and initialize the model from the data and the mesh, as `fitmodel` does.
2. Set the saved parameters with the package setters, columns matched by `vertex_permutation`.
   `set_param_shared_coeff!` also refreshes the per-vertex offsets.
3. Refresh the caches, which the setters leave stale.
4. Restore the fit state (`param_lambda` reads `model.state.lambda`), as `_fitmodel_loop_` sets it.
5. Check the negative log-likelihood against the checkpoint.

The order of `model.triobs` doesn't matter: parameters live on vertices, and each
`TriangleObs` keeps the original indices of its observations (`T.idx`), which is also how
`bootstrap` writes its resampled responses.
"""
function restore_model(fit, data, mesh, penalty, opts)
  (; y, X, XN, S) = data
  check_fingerprint(fit.fingerprint, data)
  fit.penalty == penalty_label(penalty) || throw(ArgumentError(
    "The checkpoint is for penalty $(fit.penalty), not $(penalty_label(penalty))."))
  family, link, nchunks = Binomial(), LogitLink(), opts.nchunks

  # 1. Build and initialize.
  VT = SR.infer_vertex_type(VertexGLM, family, link)
  model = SR.create_model(VT, y, X, S, mesh; XN, nchunks, family, link)
  SR.initialize!(model)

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
  nll = SR.eval_negloglik(model; nchunks)
  if isapprox(nll, fit.negloglik; rtol = 1e-10)
    @info "Restored the fitted model; negative log-likelihood $(nll) matches the checkpoint."
  else
    @warn "Restored negative log-likelihood $(nll) differs from the checkpoint's $(fit.negloglik)."
  end
  return model
end

# Re-order the vertex columns of a loaded bootstrap result to match `model`.
function align_bootstrap(boot, model)
  perm = vertex_permutation(boot, model)
  perm == 1:length(perm) && return boot
  ci = boot.beta
  beta = merge(ci, (;
    estimate = ci.estimate[:, perm], bias = ci.bias[:, perm], lb = ci.lb[:, perm], ub = ci.ub[:, perm],
    data = isnothing(ci.data) ? nothing : ci.data[:, perm, :],
  ))
  return merge(boot, (; beta, ids = boot.ids[perm], locations = boot.locations[:, perm]))
end

# Compile the fit on a small subsample so the timed fit excludes compilation.
function warmup!(warmed, data, mesh, penalty, opts, seed;
    pct = 0.01,
  )
  #
  typeof(penalty) in warmed && return nothing
  (; y, X, XN, S) = data
  n = length(y)
  iw = sort!(randperm(Xoshiro(seed), n)[1:min(n, max(1000, round(Int, pct * n)))])
  with_logger(NullLogger()) do   # non-convergence warnings are expected here
    SR.fitmodel(VertexGLM, y[iw], X[iw, :], S[:, iw], mesh;
      merge(opts, (; XN = XN[iw, :], family = Binomial(), link = LogitLink(), penalty, lambda = 1.0, maxiter = 10))...)
  end
  push!(warmed, typeof(penalty))
  return nothing
end

#
# DIAGNOSTICS NOT COVERED BY THE PACKAGE PLOTS
#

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

"""
    population_means(B, beta_N, Xs, XNs, link) -> Vector

Mean predicted probability at each vertex over the applicants `(Xs, XNs)`:
`mean_i g⁻¹(x_iᵀβⱼ + x_{N,i}ᵀβ_N)`. At a vertex this equals `SR.average_response(model, s, Xs, XNs)`,
and since the mixture mean is linear in the barycentric weights, interpolating the vertex
values gives the population average exactly everywhere.
"""
function population_means(B, beta_N, Xs, XNs, link)
  eta = Xs * B .+ XNs * beta_N   # nsub × V
  return vec(mean(GLM.linkinv.(Ref(link), eta); dims = 1))
end

# Population means with basic bootstrap intervals, as `SR.vertex_means_ci` does for a fixed x.
function population_means_ci(model, boot, Xs, XNs)
  link = SR.get_link(model)
  est = population_means(SR.param_vertex_coeff(model), SR.param_shared_coeff(model), Xs, XNs, link)
  Bb, BNb = boot.beta.data, boot.beta_N.data
  M = reduce(hcat, [population_means(view(Bb, :, :, b), view(BNb, :, b), Xs, XNs, link) for b in axes(Bb, 3)])
  return SR.bootstrap_ci(est, M, boot.alpha, false)
end

# Semivariograms of the data and both residuals, on one subsample.
function semivariogram_panels(S, y, r, z;
    rng,
    npoints = 5000,
    nbins = 20,
    maxdist = 5.0,
  )
  #
  n = length(y)
  idx = n <= npoints ? collect(1:n) : sort!(randperm(rng, n)[1:npoints])
  Ss = S[:, idx]
  return (;
    data = SR.semivariogram(Ss, y[idx]; nbins, maxdist),
    response = SR.semivariogram(Ss, r[idx]; nbins, maxdist),
    pit = SR.semivariogram(Ss, z[idx]; nbins, maxdist),
    npoints = length(idx), maxdist,
  )
end

#
# Figures in the style of the package's Makie extension, reusing its helpers and palette.
#
function makie_ext()
  E = Base.get_extension(SpatialRegression, :SpatialRegressionMakieExt)
  isnothing(E) && error("The SpatialRegression Makie extension is not loaded.")
  return E
end

# Band of the population-average prediction: lower bound | estimate | upper bound.
function plot_population_mean(model, ci)
  E = makie_ext()
  rows = [(; name = "population-average P(denial)", panels = E._band_panels(ci.lb, ci.estimate, ci.ub))]
  return E._vertex_maps(model, rows; buffer = false)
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
  # one copy of the vertices per face, so each face gets a single colour
  function faces!(ax)
    Pf = P[vec(permutedims(F)), :]
    Ff = collect(reshape(1:3size(F, 1), 3, :)')
    mesh!(ax, Pf, Ff; color = repeat(stat; inner = 3), nan_color = :transparent, style...)
    ax.subtitle = "√n × mean; N(0, 1) under the model"
  end
  rows = [(; name = "√n × mean PIT residual", style,
    panels = [(; title = "Randomized PIT residual per triangle", fill! = faces!)])]
  return E._map_grid(model, rows; buffer)
end

function plot_semivariograms(sv)
  E = makie_ext()
  fig = Figure()
  sub = "$(sv.npoints) observations, pairs closer than $(sv.maxdist)°"
  panels = (("Data", sv.data), ("Response residuals", sv.response), ("Randomized PIT residuals", sv.pit))
  for (c, (title, g)) in enumerate(panels)
    ax = Axis(fig[1, c]; title, subtitle = sub, titlefont = :regular,
      xlabel = "distance (degrees)", ylabel = "semivariance", width = E.PANEL, height = 3E.PANEL ÷ 4)
    c == 3 && hlines!(ax, 1; color = E.INK_SECONDARY, linestyle = :dash, linewidth = 1)
    keep = isfinite.(g.gamma)
    scatterlines!(ax, g.distance[keep], g.gamma[keep]; color = E.ACCENT, linewidth = 2, markersize = 8)
    ylims!(ax, 0, nothing)
  end
  resize_to_layout!(fig)
  return fig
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

function stage_cv(case, data, mesh, penalty, opts, cv_opts, seed)
  (; y, X, XN, S) = data
  @info "$(case): cross validation over lambda ∈ $(collect(cv_opts.grid_lambda))"
  timed = @timed SR.cv(VertexGLM, y, X, S, mesh;
    XN, rng = Xoshiro(seed), family = Binomial(), link = LogitLink(), penalty, opts..., cv_opts...)
  # Drop the n-sized index vectors; keep the scores and settings (`plot_cv` uses them).
  res = merge(Base.structdiff(timed.value, NamedTuple{(:idx_cv, :idx_tes)}), (; time = timed.time))
  i, m = res.best_lambda_index, length(res.grid_lambda)
  (i == 1 || i == m) &&
    @warn "$(case): the CV choice lambda = $(res.best_lambda) is at the edge of the grid; widen `grid_lambda`."
  all(res.conv_tra) ||
    @warn "$(case): $(count(!, res.conv_tra)) of $(length(res.conv_tra)) CV fits did not converge."
  return save_checkpoint(case, :cv, res)
end

function stage_fit(case, data, mesh, spacing, penalty, lambda, opts)
  (; y, X, XN, S) = data
  @info "$(case): fitting at lambda = $(lambda)"
  timed = @timed SR.fitmodel(VertexGLM, y, X, S, mesh;
    XN, family = Binomial(), link = LogitLink(), penalty, lambda, opts...)
  (; iterations, model, negloglik, converged) = timed.value
  fit = (;
    penalty = penalty_label(penalty), spacing,
    params = SR.param_all(model),            # (; B, beta_N, dispersion, lambda); B is p × V
    ids = SR.vertex_ids(model),              # triangulation id of each column of B
    locations = SR.vertex_locations(model),  # 2 × V, same column order
    nobs = SR.vertex_nobs(model),
    iterations, converged, negloglik, time = timed.time,
    decrement = model.state.decrement, lsfailure = model.state.lsfailure,
    fingerprint = data_fingerprint(data), opts,
    data.spatial_names, data.shared_names, data.standardization,
  )
  save_checkpoint(case, :fit, fit)
  return fit, model
end

function stage_bootstrap(case, data, model, opts, cv_opts, boot_opts, seed)
  (; y, X, XN, S) = data
  @info "$(case): bootstrap, $(boot_opts.replicates) replicates at $(boot_opts.undersmooth) × lambda"
  timed = @timed SR.bootstrap(model, y, X, S, opts;
    XN, rng = Xoshiro(seed + 1), cv_options = cv_opts, keep = true, progress = true, boot_opts...)
  # Drop the model (it holds the data); keep the vertex ids and locations to align columns on reload.
  boot = merge(Base.structdiff(timed.value, NamedTuple{(:model,)}),
    (; ids = SR.vertex_ids(model), locations = SR.vertex_locations(model), time = timed.time))
  return save_checkpoint(case, :bootstrap, boot)
end

"""
    stage_report(case, data, mesh, model, fit, cvres, boot; seed, npop = 5000)

Figures (saved as `figures/<case>_<name>.pdf`) and the numbers for the tables. Maps show the
plain boundary (`overlay_boundary!`), since the mesh covers Lake Michigan.
"""
function stage_report(case, data, mesh, model, fit, cvres, boot;
    seed,
    npop = 5000,
  )
  #
  (; y, X, XN, S, spatial_names, shared_names) = data
  n = length(y)
  figpath(name) = joinpath("figures", "$(case)_$(name).pdf")
  savemap(name, fig) = save(figpath(name), overlay_boundary!(fig))

  # Validation score against lambda, with the CV choice.
  save(figpath("cv"), SR.plot_cv(cvres))

  # Coefficient surfaces β(s): lower bound, estimate and upper bound per row, on one scale.
  savemap("coefficients",
    SR.plot_coefficients(model; boot, coef = 1:length(spatial_names), names = spatial_names, buffer = false))

  # Vertices without data (open circles): their values are set by the penalty.
  savemap("vertices", SR.plot_vertices(model; coef = 1, name = spatial_names[1], buffer = false))

  # Predicted denial probability, with bootstrap bounds, for a reference applicant: continuous
  # covariates at their mean (0 after standardizing), dummies at baseline (Conventional, NHL,
  # White, Male, <25). The reference applicant is the baseline of both Race (White) and
  # Ethnicity (NHL); each other level is the same applicant with that one dummy set.
  x = [name == "(Intercept)" ? 1.0 : 0.0 for name in spatial_names]
  xN = zeros(length(shared_names))
  savemap("prediction_reference", SR.plot_prediction(model, x; xN, boot, buffer = false))
  for (factor, levels) in (("Race", ("Asian", "AA")), ("Ethnicity", ("HL",)))
    for level in levels
      j = findfirst(==("$(factor): $(level)"), shared_names)
      if isnothing(j)
        @warn "$(case): no shared column $(repr("$(factor): $(level)")); skipping its prediction map."
        continue
      end
      xN_level = copy(xN); xN_level[j] = 1.0
      savemap("prediction_$(lowercase(factor))$(level)",
        SR.plot_prediction(model, x; xN = xN_level, boot, buffer = false))
    end
  end

  # Population-average denial probability: the national applicant pool (a random subsample of
  # `npop`) placed at each location, so composition differences between regions drop out.
  ip = sort!(randperm(Xoshiro(seed + 3), n)[1:min(n, npop)])
  population = population_means_ci(model, boot, X[ip, :], XN[ip, :])
  savemap("prediction_population", plot_population_mean(model, population))

  # Spatial calibration: mean (observed - predicted) per triangle; scales to the full data.
  savemap("residuals_response",
    SR.plot_residuals(model, y, X, S; XN, kind = :response, aggregate = :triangle, buffer = false))

  # Randomized PIT residuals: histogram + Q-Q plot, and a calibrated map per triangle.
  phat = SR.predict(model, X, S; XN)
  z = SR.pit_residuals(model, y, X, S; XN, rng = Xoshiro(seed + 2))
  save(figpath("pit"), plot_pit_diagnostics(z; rng = Xoshiro(seed)))
  savemap("residuals_pit", plot_pit_map(model, S, z))

  # Semivariograms of the data, the response residuals and the PIT residuals. S is in degrees
  # (lon/lat), and many observations share a tract centroid, so expect a nugget in the first bin.
  sv = semivariogram_panels(S, y, y .- phat, z; rng = Xoshiro(seed), npoints = 25_000)
  save(figpath("semivariogram"), plot_semivariograms(sv))

  stats = statistics(mesh)
  summary = (;
    mesh = mesh_label(fit.spacing),
    penalty = fit.penalty,
    triangles = stats.num_solid_triangles,
    vertices = stats.num_solid_vertices,
    vertices_with_data = count(>(0), SR.vertex_nobs(model)),
    n,
    p_spatial = size(X, 2),
    p_shared = size(XN, 2),
    lambda = fit.params.lambda,
    cv_minutes = cvres.time / 60,
    fit_minutes = fit.time / 60,
    boot_minutes = boot.time / 60,
    iterations = fit.iterations,
    converged = fit.converged,
    negloglik = fit.negloglik,
    negloglik_per_obs = fit.negloglik / n,
    brier = mean(abs2, y .- phat),
    pit_mean = mean(z),   # ≈ 0 under the model
    pit_sd = std(z),      # ≈ 1 under the model
    replicates = boot.replicates,
    undersmooth = boot.undersmooth,
  )
  shared = (; variable = shared_names, boot.beta_N.estimate, boot.beta_N.bias, boot.beta_N.lb, boot.beta_N.ub)
  calibration = Tables.columntable(calibration_table(y, phat))

  return save_checkpoint(case, :report,
    (; summary, shared, calibration, semivariogram = sv, population, alpha = boot.alpha))
end

function run_case(data, mesh, spacing, penalty;
    start,
    opts,
    cv_opts,
    boot_opts,
    seed,
    warmed,
  )
  #
  case = case_name(penalty, spacing)
  runs(stage) = findfirst(==(stage), STAGES) >= findfirst(==(start), STAGES)

  cvres = runs(:cv) ? stage_cv(case, data, mesh, penalty, opts, cv_opts, seed) : load_checkpoint(case, :cv)

  if runs(:fit)
    warmup!(warmed, data, mesh, penalty, opts, seed)
    fit, model = stage_fit(case, data, mesh, spacing, penalty, cvres.best_lambda, opts)
  else
    fit = load_checkpoint(case, :fit)
    isapprox(fit.params.lambda, cvres.best_lambda) ||
      @warn "$(case): the fit checkpoint used lambda = $(fit.params.lambda), but CV chose $(cvres.best_lambda)."
    model = restore_model(fit, data, mesh, penalty, opts)
  end

  boot = if runs(:bootstrap)
    stage_bootstrap(case, data, model, opts, cv_opts, boot_opts, seed)
  else
    align_bootstrap(load_checkpoint(case, :bootstrap), model)
  end

  return stage_report(case, data, mesh, model, fit, cvres, boot; seed)
end

function write_table(path, tbl)
  open(path, "w") do io
    pretty_table(io, tbl; backend = :latex)
  end
  display(tbl)
  return path
end

"""
    run_yu2025(; start = :cv, penalties, spacing = DEFAULT_SPACING,
      opts = DEFAULT_OPTS, cv_opts = DEFAULT_CV, boot_opts = DEFAULT_BOOT, seed = 1903)

Full-data benchmark on the mesh from `initialize(; spacing)`. For each penalty, run the stages
from `start` on (see `STAGES`; earlier stages are loaded from `models/`), then write, with
`<mesh>` = `min_spacing=<spacing>`:

- `tables/HMDA_full_<mesh>_summary.txt`: one row per penalty (size, lambda, timings,
  convergence, fit, PIT mean and sd);
- `tables/HMDA_full_<mesh>_shared.txt`: shared coefficients, with columns
  `<penalty> estimate`, `<penalty> lower` and `<penalty> upper` (the basic `1 - alpha`
  bootstrap interval) for each penalty;
- `tables/HMDA_full_<mesh>_calibration.txt`: decile calibration for each penalty;
- `figures/HMDA_full_<penalty>_<mesh>_*.pdf`: `cv`, `coefficients` (surfaces with bounds),
  `vertices`, `prediction_{reference,raceAsian,raceAA,ethnicityHL,population}` (with bounds;
  `reference` is the White, NHL applicant), `residuals_response`,
  `residuals_pit`, `pit` (histogram and Q-Q plot), `semivariogram`;
- `models/HMDA_full_<penalty>_<mesh>_{cv,fit,bootstrap,report}.jld2`: the checkpoints.

Examples:

    HMDA.run_yu2025()                                  # everything
    HMDA.run_yu2025(start = :fit)                      # reuse the CV lambda
    HMDA.run_yu2025(start = :bootstrap)                # reuse the fitted parameters
    HMDA.run_yu2025(start = :report)                   # only redraw tables and figures
    HMDA.run_yu2025(start = :report, penalties = (L2Squared(),))
"""
function run_yu2025(;
    start::Symbol = :cv,
    penalties = (L2Squared(), L1Approx(sqrt(1e-4))),
    spacing = DEFAULT_SPACING,
    opts = DEFAULT_OPTS,
    cv_opts = DEFAULT_CV,
    boot_opts = DEFAULT_BOOT,
    seed = 1903,
  )
  start in STAGES || throw(ArgumentError("start must be one of $(STAGES); got $(repr(start))."))
  haskey(opts, :lambda) && throw(ArgumentError("`lambda` is chosen by cross validation; remove it from `opts`."))
  mkpath.(("tables", "figures", "models"))

  mesh = get_mesh(; spacing)
  isfile(overlay_path()) || throw(ArgumentError("No $(overlay_path()); run `initialize()` first."))
  data = prepare_data(mesh)
  warmed = Set{DataType}()
  reports = [run_case(data, mesh, spacing, penalty; start, opts, cv_opts, boot_opts, seed, warmed)
             for penalty in penalties]
  labels = [r.summary.penalty for r in reports]
  prefix = joinpath("tables", "HMDA_full_$(mesh_label(spacing))")

  summary = DataFrame([r.summary for r in reports])
  write_table("$(prefix)_summary.txt", summary)
  all(summary.converged) ||
    @warn "Not every fit converged; their timings are time to maxiter = $(opts.maxiter)."

  # Three columns per penalty; the penalty prefix keeps the names unique across penalties.
  shared = DataFrame(variable = data.shared_names)
  for (label, r) in zip(labels, reports)
    shared[!, "$(label) estimate"] = round.(r.shared.estimate; digits = 3)
    shared[!, "$(label) lower"] = round.(r.shared.lb; digits = 3)
    shared[!, "$(label) upper"] = round.(r.shared.ub; digits = 3)
  end
  write_table("$(prefix)_shared.txt", shared)

  calibration = reduce(vcat,
    [insertcols(DataFrame(r.calibration), 1, :penalty => label) for (label, r) in zip(labels, reports)])
  write_table("$(prefix)_calibration.txt", calibration)
  return nothing
end

end # module
