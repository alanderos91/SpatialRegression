#
# VertexMesh AND TRIANGLE LOCATION
#
"""
    VertexMesh(tri::Triangulation)

Wraps a `Triangulation` together with the mapping between triangulation vertex ids
and *local* vertex labels `1:nvertices`. Local labels index `model.vertex`, and are
assigned by sorting the solid vertex ids of `tri`.

Build this once per triangulation; it is never mutated and may be shared across models.

- `tri`: the underlying triangulation.
- `ids[j]`: triangulation id of local vertex `j`.
- `id2loc[id]`: local label of triangulation vertex `id`.
- `loc[j]`: Cartesian coordinates of local vertex `j`.
"""
struct VertexMesh{TT <: Triangulation}
  tri::TT
  ids::Vector{Int}
  id2loc::Dict{Int,Int}
  loc::Vector{NTuple{2,Float64}}
end

function VertexMesh(tri::Triangulation)
  # Make sure `tri` has necessary ghost triangles
  DelaunayTriangulation.add_ghost_triangles!(tri)
  check_vertex_spacing(tri)
  # Handle bookkeeping between our model's vertices and the triangulation
  ids = each_solid_vertex(tri) |> collect |> sort
  loc = Vector{NTuple{2,Float64}}(undef, length(ids))
  id2loc = Dict{Int,Int}()
  for (j, id) in enumerate(ids)
    v = DelaunayTriangulation.get_point(tri, id)
    loc[j] = (v[1], v[2])
    id2loc[id] = j
  end
  return VertexMesh(tri, ids, id2loc, loc)
end

nvertices(mesh::VertexMesh) = length(mesh.ids)

"""
Throw an `ArgumentError` if some edge of `tri` is shorter than `rtol` times
the median edge length. Near-duplicate vertices make the penalty weights
degenerate.
"""
function check_vertex_spacing(tri; rtol = 1e-8)
  d = [DelaunayTriangulation.dist(DelaunayTriangulation.get_point(tri, e[1]), DelaunayTriangulation.get_point(tri, e[2]))
       for e in DelaunayTriangulation.each_solid_edge(tri)]
  sort!(d)
  dmin, dmed = first(d), d[cld(length(d), 2)]
  if dmin <= rtol * dmed
    throw(ArgumentError(
      "The mesh has an edge of length $(dmin) (median $(dmed)): some vertices nearly coincide. " *
      "Rebuild the mesh without near-duplicate points."
    ))
  end
  return nothing
end

"""
    locate(mesh::VertexMesh, s; kwargs...)

Return the local labels `(j, k, l)`, sorted so that `j < k < l`, of the triangle containing `s`.

## Optional Arguments

- `max_attempts`: Limits the number of searches when a point is on the boundary.
- `is_convex`: Used to trigger concavity protection on non-convex domains in `find_triangle()`.
- `tol`: Tolerance for checking signed distance to mesh; i.e. dist < -tol. Negative values below the threshold are a signal that `s` lies outside `mesh`.
"""
function locate(mesh::VertexMesh, s; kwargs...)
  j, k, l = locate(mesh.tri, s; kwargs...)
  return sort((mesh.id2loc[j], mesh.id2loc[k], mesh.id2loc[l]))
end

"""
    locate(mesh::Triangulation, s; kwargs...)

Return the local labels `(j, k, l)`, sorted so that `j < k < l`, of the triangle containing `s`.

## Optional Arguments

- `max_attempts`: Limits the number of searches when a point is on the boundary.
- `is_convex`: Used to trigger concavity protection on non-convex domains in `find_triangle()`.
- `tol`: Tolerance for checking signed distance to mesh; i.e. dist < -tol. Negative values below the threshold are a signal that `s` lies outside `mesh`.
"""
function locate(mesh::Triangulation, s;
  max_attempts::Int = 20,
  is_convex = false,
  tol = 0.0,
  )
  #
  # First check that the point s lies within the region covered by the mesh.
  if DelaunayTriangulation.dist(mesh, s) < -tol
    throw(ArgumentError("The point $(s) has a negative distance to `mesh`, indicating it lies outside its boundary."))
  end
  # Now we know `s` is within the boundary, so it makes sense to search for it.
  T = find_triangle(mesh, s; concavity_protection = !is_convex)
  attempts = 1
  while DelaunayTriangulation.is_ghost_triangle(T)
    attempts > max_attempts && error("Failed to find a solid triangle near s = $(s); got $(T).")
    attempts += 1
    # Try one orientation after dropping the negative index.
    l, k, _ = DelaunayTriangulation.sort_triangle(T)
    j = DelaunayTriangulation.get_adjacent(mesh, k, l)
    # If the previous attempt fails, try switching orientation.
    if DelaunayTriangulation.is_ghost_triangle((j, k, l))
      j = DelaunayTriangulation.get_adjacent(mesh, l, k)
    end
    # If we failed again, try searching for the triangle again.
    if DelaunayTriangulation.is_ghost_triangle((j, k, l))
      T = find_triangle(mesh, s; concavity_protection = !is_convex)
    else
      T = (j, k, l)
    end
  end
  return sort(T)
end

"""
    locate_barycentric!(alpha, V, mesh, s; kwargs...)

Find the enclosing triangle of `s` and write clamped barycentric coordinates
to `alpha`. `V` is a 2×3 buffer for the triangle's vertex locations; `kwargs` are propagated to `locate`.
"""
@inline function locate_barycentric!(alpha, V, mesh, s; kwargs...)
  j, k, l = locate(mesh, s; kwargs...)
  for (col, t) in enumerate((j, k, l)), row in 1:2
    V[row, col] = mesh.loc[t][row]
  end
  barycentric!(alpha, s, V)
  clamp_barycentric!(alpha)
  return j, k, l
end
#
# TriangleObs
#
"""
    TriangleObs(triangle, idx, y, X, XN, S, A, V)

Represents a collection of observations, `(y, X, XN, S)`, that lie within a `triangle`.
`X` holds spatial covariates (coefficients vary by vertex) and `XN` holds non-spatial
covariates (coefficients `beta_N` shared by all vertices); `XN` may have zero columns.

Users should create `TriangleObs` instances using `create_triangle_set()` instead of invoking this type's constructors directly.

The following invariants hold for instances of `TriangleObs`:

- `triangle` is a tuple of vertex indices in ascending order (`j < k < l`).
- `idx` contains indices into the parent arrays of `(y, X, S)`.
"""
struct TriangleObs
  triangle::Tuple{Int,Int,Int} # vertex indices (j,k,l) in ascending order
  idx::Vector{Int}    # set of indices into original data (y, X)
  y::Vector{Float64}  # response local to triangle
  X::Matrix{Float64}  # spatial covariates local to triangle, stored in rows
  XN::Matrix{Float64} # non-spatial covariates local to triangle, stored in rows
  S::Matrix{Float64}  # Cartesian coordinates, stored in columns
  A::Matrix{Float64}  # mixture weights as barycentric coordinates, stored in columns
  V::Matrix{Float64}  # vertices of triangle, stored in columns

  function TriangleObs(
    triangle::NTuple{3,Int},
    idx::Vector{Int},
    y::Vector{Float64},
    X::Matrix{Float64},
    XN::Matrix{Float64},
    S::Matrix{Float64},
    A::Matrix{Float64},
    V::Matrix{Float64}
  )
    #
    @assert triangle[1] < triangle[2] < triangle[3] "Encountered violation of triangle invariant j < k < l"
    @assert length(y) == length(idx)
    @assert length(y) == size(X, 1)
    @assert length(y) == size(XN, 1)
    @assert length(y) == size(S, 2)
    @assert length(y) == size(A, 2)
    @assert size(V) == (2, 3)
    new(triangle, idx, y, X, XN, S, A, V)
  end
end

function Base.show(io::IO, tobs::TriangleObs)
  T = tobs.triangle
  n, p = size(tobs.X)
  q = size(tobs.XN, 2)
  print(io, "Triangle $(T)\n")
  print(io, "  number of samples: $(n)\n")
  print(io, "  number of spatial features: $(p)\n")
  print(io, "  number of non-spatial features: $(q)\n")
end

"""
    create_triobs_set(y, X, S, mesh::VertexMesh; XN = zeros(n, 0), nchunks::Int = Threads.nthreads())

Create a `Vector` of `TriangleObs` instances from the spatial data `(y, X, XN, S)` over `mesh`.

This effectively assigns each observation to a unique triangle within the mesh.

# Arguments

- `y`: The dependent variable or response, given as an `n` by `1` vector-like object.
- `X`: The spatial predictors (coefficients vary by vertex), given as an `n` by `p` matrix-like object.
- `S`: The spatial (Cartesian) coordinates for each observation, given as an `2` by `n` matrix-like object.
- `mesh`: A `VertexMesh` (or a `Triangulation`, which is wrapped) implementing a mesh for a spatial domain.

# Optional

- `XN`: The non-spatial predictors (coefficients shared across vertices), given as an `n` by `q`
  matrix-like object. Defaults to `q = 0`.
- `nchunks`: The number of parallel tasks to use in assigning each observation to a triangle.
  The default references the result of `Threads.nthreads()`.
"""
function create_triobs_set(y, X, S, mesh::VertexMesh;
  XN = zeros(eltype(X), size(X, 1), 0),
  nchunks::Int = Threads.nthreads()
  )
  #
  size(XN, 1) == size(X, 1) || throw(DimensionMismatch("XN has $(size(XN, 1)) rows but X has $(size(X, 1))."))
  # Assign each observation to a triangle in parallel
  nonempty_triangles, tri2idx = _assign_data_to_triangles(mesh, S, nchunks)

  # Create TriangleObs for each 'active' triangle
  triobs = Vector{TriangleObs}(undef, nonempty_triangles)
  for (i, (triidx, idx)) in enumerate(tri2idx)
    sort!(idx) # mitigate random access patterns as much as possible
    VT = [mesh.loc[ijk][r] for r in 1:2, ijk in triidx]
    ST = S[:, idx]
    AT = clamp_barycentric!(barycentric(ST, VT))
    triobs[i] = TriangleObs(triidx, idx, y[idx], X[idx, :], XN[idx, :], ST, AT, VT)
  end
  return triobs
end

create_triobs_set(y, X, S, tri::Triangulation; kwargs...) = create_triobs_set(y, X, S, VertexMesh(tri); kwargs...)

function _assign_data_to_triangles(mesh::VertexMesh, S, nchunks)
  TriType = Tuple{Int,Int,Int}
  IdxType = Vector{Int}
  cases = ChannelLike(axes(S, 2))

  # Build mapping in parallel; don't care about sorting keys or indices yet.
  tmp = tmap(Dict{TriType,IdxType}, 1:nchunks; chunking = false) do _
    local tri2idx = Dict{TriType,IdxType}()
    for i in cases
      # Find the triangle (local labels, sorted) containing the i-th case
      triidx = locate(mesh, view(S, :, i))

      # Associate index i to triangle key (j,k,l)
      if !haskey(tri2idx, triidx)
        tri2idx[triidx] = Int[]
      end
      push!(tri2idx[triidx], i)
    end
    return tri2idx
  end
  
  # Aggregate results across tasks
  tri2idx = Dict{TriType,IdxType}()
  mergewith!(union!, tri2idx, tmp...)
  nonempty_triangles = length(keys(tri2idx))

  return nonempty_triangles, tri2idx
end

function get_triangle_vertices(Tobs::TriangleObs, index)
  j, k, l = Tobs.triangle
  if index == j
    pos = 1
  elseif index == k
    pos = 2
  elseif index == l
    pos = 3
  else
    error("The index $(index) is not in the triangle $(Tobs.triangle).")
  end
  return pos
end
#
# TriangleObsIterator
#
struct TriangleObsIterator{T}
  triobs::Vector{TriangleObs}
  subset::T
end

TriangleObsIterator(triobs::Vector{TriangleObs}) = TriangleObsIterator(triobs, eachindex(triobs))
TriangleObsIterator(triobs::Vector{TriangleObs}, subset::Base.OneTo{Int}) = TriangleObsIterator(triobs, UnitRange(subset))

ChunkSplitters.is_chunkable(::TriangleObsIterator) = true

Base.length(itr::TriangleObsIterator) = length(itr.subset)

function Base.eltype(itr::TriangleObsIterator)
  triobs = itr.triobs
  return Tuple{typeof(first(triobs).triangle), eltype(triobs)}
end

function Base.iterate(itr::TriangleObsIterator, state = 1)
  if state > length(itr.subset)
    return nothing
  else
    k = itr.subset[state]
    triobs = itr.triobs[k]
    triidx = triobs.triangle
    item = (triidx, triobs)
    return (item, state + 1)
  end
end

Base.firstindex(::TriangleObsIterator) = 1
Base.lastindex(itr::TriangleObsIterator) = length(itr.subset)
Base.view(itr::TriangleObsIterator, idx::UnitRange) = TriangleObsIterator(itr.triobs, @views itr.subset[idx])
Base.view(itr::TriangleObsIterator, idx::StepRange) = TriangleObsIterator(itr.triobs, @views itr.subset[idx])
