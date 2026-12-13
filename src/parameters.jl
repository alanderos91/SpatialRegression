#
# INTERNAL HELPERS
#
"""
    user_dispersion(v)

Dispersion of vertex `v`. `v.dispersion` is stored as inverse dispersion, so
this helper inverts the stored value.
"""
@inline user_dispersion(v::VertexGLM) = inv(v.dispersion)

"""
    _set_phi!(m::SpatialVertexModel, phi)

Set the inverse dispersion φ of every vertex to `phi`.

Not thread-safe. Leaves the caches stale; call `update_caches!` before 
`eval_loss` or resuming a fit.
"""
function _set_phi!(m::SpatialVertexModel{<:VertexGLM}, phi::Real)
  phi = Float64(phi)
  for (j, v) in enumerate(eachvertex(m))
    m.vertex[j] = Accessors.@set v.dispersion = phi
  end
  return m
end
#
# SIZES AND MESH-SIDE ACCESSORS
#
"Number of vertices `V` in the model's mesh."
nvertices(m::SpatialVertexModel) = nvertices(m.mesh)

"Number of spatial covariates `p` (columns of `X`, length of each `βⱼ`)."
nvar(m::SpatialVertexModel) = length(first(m.vertex).beta)

"""
    vertex_locations(m::SpatialVertexModel)

Cartesian coordinates of each vertex, stored in a 2 × V matrix.

Matches the column order in `param_vertex_coeff(m)`.
"""
function vertex_locations(m::SpatialVertexModel)
  loc = m.mesh.loc
  return [loc[j][r] for r in 1:2, j in eachindex(loc)]
end

"""
    vertex_ids(m::SpatialVertexModel)

Triangulation id of each local vertex, i.e. `vertex_ids(m)[j]` is the id of 
column `j` of `param_vertex_coeff(m)` in the underlying `Triangulation`.
"""
vertex_ids(m::SpatialVertexModel) = copy(m.mesh.ids)

"""
    vertex_nobs(m::SpatialVertexModel)

Number of training observations incident to each vertex.
"""
vertex_nobs(m::SpatialVertexModel) = [v.nobs for v in eachvertex(m)]
#
# PARAMETER ACCESSORS
#
"""
    param_vertex_coeff(m::SpatialVertexModel)

Vertex coefficients `B` as a p × V matrix.

Column `j` is `βⱼ` at local vertex `j`.
See also [`vertex_locations`](@ref) and [`vertex_ids`](@ref).
"""
function param_vertex_coeff(m::SpatialVertexModel)
  B = Matrix{Float64}(undef, nvar(m), nvertices(m))
  for (b, v) in zip(eachcol(B), eachvertex(m))
    copyto!(b, v.beta)
  end
  return B
end

"""
    param_shared_coeff(m::SpatialVertexModel)

Non-spatial coefficients `β_N` shared by all vertices.
"""
param_shared_coeff(m::SpatialVertexModel) = copy(m.beta_N)

"""
    param_dispersion(m::SpatialVertexModel{<:VertexGLM})

Retrieve the shared dispersion parameter. Defaults to `1.0` for families
without a dispersion parameter.

- `Normal`: Variance parameter, `σ²`.
- `ALD`: Scale parameter, `σ`.
"""
function param_dispersion(m::SpatialVertexModel{<:VertexGLM})
  return needs_dispersion(m) ? user_dispersion(first(m.vertex)) : 1.0
end

"""
    param_lambda(m::SpatialVertexModel)

Penalty strength `λ` used in the most recent fit.
"""
param_lambda(m::SpatialVertexModel) = m.state.lambda

"""
    param_all(m::SpatialVertexModel)

Returns a `NamedTuple` `(; B, beta_N, dispersion, lambda)` of all model
parameters. Arrays are copies of internal values in `m`.
"""
function param_all(m::SpatialVertexModel)
  return (;
    B = param_vertex_coeff(m),
    beta_N = param_shared_coeff(m),
    dispersion = param_dispersion(m),
    lambda = param_lambda(m),
  )
end
#
# PARAMETER SETTERS
#
"""
    set_param_vertex_coeff!(m::SpatialVertexModel, B)

Overwrite the vertex coefficients with columns of `B` (p × V). Order must match
that of `param_vertex_coeff(m)`.

Not thread-safe. Leaves the caches stale; call `update_caches!` before
`eval_loss` or resuming a fit.
"""
function set_param_vertex_coeff!(m::SpatialVertexModel, B::AbstractMatrix)
  size(B) == (nvar(m), nvertices(m)) || throw(DimensionMismatch(
    "Expected B of size $((nvar(m), nvertices(m))), got $(size(B))."
  ))
  all(isfinite, B) || throw(ArgumentError("B contains non-finite values."))
  for (v, b) in zip(eachvertex(m), eachcol(B))
    copyto!(v.beta, b)
  end
  return m
end

"""
    set_param_shared_coeff!(m::SpatialVertexModel{<:VertexGLM}, beta_N)

Overwrite the shared coefficients and refresh the per-vertex offsets `x_Nᵀβ_N`.

Not thread-safe. Leaves the caches stale; call `update_caches!` before
`eval_loss` or resuming a fit.
"""
function set_param_shared_coeff!(m::SpatialVertexModel{<:VertexGLM}, beta_N::AbstractVector)
  length(beta_N) == nvar_shared(m) || throw(DimensionMismatch(
    "Model has $(nvar_shared(m)) shared coefficients but got $(length(beta_N))."
  ))
  all(isfinite, beta_N) || throw(ArgumentError("beta_N contains non-finite values."))
  copyto!(m.beta_N, beta_N)
  update_offsets!(m)
  return m
end

"""
    set_param_dispersion!(m::SpatialVertexModel{<:VertexGLM}, disp)

Set the shared dispersion parameter.

Not thread-safe. Leaves the caches stale; call `update_caches!` before `eval_loss` or resuming a fit.
"""
function set_param_dispersion!(m::SpatialVertexModel{<:VertexGLM}, disp::Real)
  needs_dispersion(m) || throw(ArgumentError(
    "The family $(get_family(m)) has no dispersion parameter."
  ))
  (isfinite(disp) && disp > 0) || throw(ArgumentError("Dispersion must be positive and finite; got $(disp)."))
  return _set_phi!(m, inv(float(disp)))
end