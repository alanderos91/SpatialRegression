struct FittedState
  is_fitted::Bool
  is_transformed::Bool
  rho::Float64
end

struct SpatialVertexModel{V <: AbstractVertexModel, P <: AbstractPenalty, C, M <: VertexMesh} <: AbstractSpatialModel
  mesh::M
  triobs::Vector{TriangleObs}
  vertex::Vector{V}
  beta_N::Vector{Float64}     # coefficients of non-spatial covariates XN, shared by all vertices
  beta_N_new::Vector{Float64} # proposed update
  penalty::P
  caches::C
  state::FittedState
end

function SpatialVertexModel(mesh, triobs, vertex, penalty, caches)
  q = size(first(triobs).XN, 2)
  state = FittedState(false, false, 0.0)
  return SpatialVertexModel(mesh, triobs, vertex, zeros(q), zeros(q), penalty, caches, state)
end

nvar_shared(model::SpatialVertexModel) = length(model.beta_N)
has_shared(model::SpatialVertexModel) = !isempty(model.beta_N)
shared_coefficients(model::SpatialVertexModel) = model.beta_N

function check_XN(model::SpatialVertexModel, XN)
  q = nvar_shared(model)
  size(XN, 2) == q || throw(DimensionMismatch(
    "Model has $(q) non-spatial coefficients but XN has $(size(XN, 2)) columns."
  ))
  return nothing
end

function create_vertex_set(
  ::Type{VT},
  mesh::VertexMesh,
  triobs::Vector{TriangleObs},
  nvar::Int;
  kwargs...
) where VT <: AbstractVertexModel
  vertex = VT[]
  tri = mesh.tri
  id2vertex = mesh.id2loc

  # This assumes triangles in tobs are labeled using OUR scheme, not the one in the triangulation.
  wmin, wmax = Inf, -Inf
  for (j, id) in enumerate(mesh.ids)
    # count the total number of samples incident with vertex j
    nobs, part, triangles = 0, UnitRange{Int}[], Int[]
    for k in eachindex(triobs)
      if has_vertex(triobs[k], j)
        n = length(triobs[k].y)
        push!(part, (1+nobs):(nobs+n))
        push!(triangles, k)
        nobs += n
      end
    end

    # determine the number of incident vertices
    neighbors = [id2vertex[u] for u in DelaunayTriangulation.iterated_neighbourhood(tri, id, 1)]
    nneighbors = length(neighbors)

    # initialize weights
    weights = ones(nneighbors)
    for (k, other) in enumerate(DelaunayTriangulation.iterated_neighbourhood(tri, id, 1))
      weights[k] = DelaunayTriangulation.dist(get_point(tri, id), get_point(tri, other))
      wmin = min(wmin, weights[k])
      wmax = max(wmax, weights[k])
    end

    push!(vertex,
      create_vertex(VT, j, part, triangles, neighbors, weights, nobs, nvar; kwargs...)
    )
  end
  
  for v in vertex
    v.weights .= v.weights
  end

  return vertex
end

function create_model(::Type{VT}, y::Vector{T}, X::Matrix{T}, S::Matrix{T}, tri::Triangulation;
  XN::AbstractMatrix = zeros(T, size(X, 1), 0),
  penalty::P = L2Squared(),
  nchunks::Int = Threads.nthreads(),
  kwargs...
  ) where {VT <: AbstractVertexModel, T <: Real, P <: AbstractPenalty}
  #
  !isconcretetype(VT) && @warn "Detected non-concrete type for vertices. Performance may be degraded." VT
  check_design(X, XN)
  nvar = size(X, 2)
  mesh = VertexMesh(tri)
  triobs = create_triobs_set(y, X, S, mesh; XN, nchunks)
  vertex = create_vertex_set(VT, mesh, triobs, nvar; kwargs...)
  caches = build_caches(triobs, vertex, penalty, nvar, nchunks)
  return SpatialVertexModel(mesh, triobs, vertex, penalty, caches)
end

"""
Check that the joint design `[X XN]` has full column rank, so that `beta_N` is identifiable.
In particular `XN` must not contain an intercept when `X` does.
"""
function check_design(X, XN)
  size(XN, 1) == size(X, 1) || throw(DimensionMismatch("XN has $(size(XN, 1)) rows but X has $(size(X, 1))."))
  isempty(XN) && return nothing
  M = hcat(X, XN)
  if rank(Symmetric(M' * M)) < size(M, 2)
    throw(ArgumentError(
      "The joint design [X XN] is rank deficient; non-spatial coefficients are not identifiable. " *
      "Check that XN does not duplicate columns of X (e.g. an intercept)."
    ))
  end
  return nothing
end
#
# INITIALIZATION HEURISTICS
#
function initialize!(model::SpatialVertexModel)
  # Shared coefficients first, so that local fits can treat them as an offset
  if has_shared(model)
    initialize_shared_coefficients!(model)
    update_offsets!(model)
  end
  for v in eachvertex(model)
    if !isempty(v.triangles)
      model.vertex[v.index] = initialize_coefficients!(v, model.triobs; use_offset = has_shared(model))
      model.vertex[v.index] = Accessors.@set v.dispersion = 1.0
    end
  end
end
#
# ITERATION
#
eachobsindex(triobs::TriangleObs) = eachindex(triobs.y)

eachtriobs(triobs::Vector{TriangleObs}) = TriangleObsIterator(triobs)
eachtriobs(triobs::Vector{TriangleObs}, v::AbstractVertexModel) = TriangleObsIterator(triobs, v.triangles)
eachtriobs(model::SpatialVertexModel) = eachtriobs(model.triobs)
eachtriobs(model::SpatialVertexModel, v::AbstractVertexModel) = eachtriobs(model.triobs, v.triangles)

eachvertex(model::SpatialVertexModel) = model.vertex
#
# CACHES
#
function init_cache_logf(triobs)
  return Dict(triidx => zeros(3, length(t.y)) for (triidx, t) in TriangleObsIterator(triobs))
end

function update_cache_logf!(caches, v::AbstractVertexModel, triobs::Vector{TriangleObs})
  cache = caches.logf
  j, β, η, μ = v.index, v.beta, v.eta, v.mu
  family, link = v.family, v.link
  φ = v.dispersion
  for (k, idxrange) in zip(v.triangles, v.part)
    T = triobs[k]
    triidx, y, X = T.triangle, T.y, T.X
    t = get_triangle_vertices(T, j)
    logf = view(cache[triidx], t, :)
    ηₜ = view(η, idxrange)
    mul!(ηₜ, X, β)                    # η = Xβ
    ηₜ .+= view(v.offset, idxrange)   # η = Xβ + XN βN
    @inbounds for (i, idx) in zip(eachindex(logf, y), idxrange)
      μ[idx] = meanfun(link, η[idx])
      logfᵢ = GLMUtilities.logpdf(y[i], μ[idx], φ, η[idx], family, link)
      logf[i] = logfᵢ
    end
  end
end

function init_cache_gamma(vertex, nvar)
  return [zeros(nvar, length(v.neighbors)) for v in vertex]
end

function update_cache_gamma!(cache, v::V, vertex::Vector{V}) where V <: AbstractVertexModel
  β = v.beta
  Γ = cache[v.index]
  for (i, k) in zip(axes(Γ, 2), v.neighbors)
    βₖ = vertex[k].beta
    @views begin
      @. Γ[:, i] = 1//2 * (β + βₖ)
    end
  end
end
#
# LOSS
#
function (f::SpatialVertexModel)(rho; kwargs...)
  loss = eval_loss(f.triobs, f.vertex, f.caches; kwargs...)
  penalty1 = eval_penalty(f.penalty, f.vertex)
  return loss + rho*penalty1
end

function eval_loss(triobs::Vector{TriangleObs}, ::Vector{<:AbstractVertexModel}, caches; nchunks::Int = Threads.nthreads(), kwargs...)
  cache = caches.logf
  logl = @tasks for T in triobs
    @set begin
      ntasks = nchunks
      reducer = +
      outputtype = Float64
    end
    triidx = T.triangle # can't use eachtriobs() here due to type instability
    F = cache[triidx]
    local c = zero(Float64)
    for i in eachobsindex(T)
      alpha = @get_triple T.A i
      logf = @get_triple F i
      if any(<(0), alpha)
        display(T)
        display(alpha)
        display(T.S[:, i])
        throw(DomainError("Negative barycentric weights"))
      end
      tmp = weighted_logsumexp(alpha, logf)
      c += tmp
    end
    c
  end
  return -logl
end

"""
    vertex_logpdf(model, v, y, x, offset)

Exact log-density of `y` under the component at vertex `v`, with linear predictor
`xᵀβⱼ + offset`. Uses the family's own `logpdf` (e.g. the unsmoothed pinball loss for ALD),
so it does not depend on caches or smoothing. Respects `model.state.is_transformed`.
"""
@inline function vertex_logpdf(model::SpatialVertexModel, v, y, x, offset)
  family, link = v.family, v.link
  if needs_dispersion(family)
    phi = model.state.is_transformed ? 1 / v.dispersion : v.dispersion
  else
    phi = one(v.dispersion)
  end
  eta = dot(x, v.beta) + offset
  mu = meanfun(link, eta)
  return GLMUtilities.logpdf(y, mu, phi, eta, family, link)
end

"""
    eval_negloglik(model; nchunks)

Exact negative log-likelihood of the training data stored in `model`.

Unlike `eval_loss`, this ignores the caches and any smoothing used during optimization
(e.g. the Moreau envelope for ALD) and evaluates each component's actual log-density.
It is valid at any point, including after fitting and after `transform_parameters!`,
provided `model.state` reflects whether parameters are transformed.

See also `eval_negloglik(model, y, X, S; XN)` for new data.
"""
function eval_negloglik(model::SpatialVertexModel; nchunks::Int = Threads.nthreads())
  beta_N = model.beta_N
  logl = @tasks for T in model.triobs
    @set begin
      ntasks = nchunks
      reducer = +
      outputtype = Float64
    end
    local c = zero(Float64)
    j, k, l = T.triangle
    vj, vk, vl = model.vertex[j], model.vertex[k], model.vertex[l]
    for i in eachobsindex(T)
      x = view(T.X, i, :)
      offset = dot(view(T.XN, i, :), beta_N)
      alpha = @get_triple T.A i
      logf = (
        vertex_logpdf(model, vj, T.y[i], x, offset),
        vertex_logpdf(model, vk, T.y[i], x, offset),
        vertex_logpdf(model, vl, T.y[i], x, offset),
      )
      c += weighted_logsumexp(alpha, logf)
    end
    c
  end
  return -logl
end

"""
    eval_negloglik(model, y, X, S; XN, nchunks)

Exact negative log-likelihood of new data `(y, X, XN, S)` under `model`; see `eval_negloglik(model)`.
"""
function eval_negloglik(model::SpatialVertexModel, y, X, S;
  XN = zeros(eltype(X), size(X, 1), 0),
  nchunks::Int = Threads.nthreads(),
  )
  #
  check_XN(model, XN)
  mesh = model.mesh
  beta_N = model.beta_N
  logl = @tasks for idxset in chunks(eachindex(y); n = nchunks)
    @set begin
      chunking = false
      reducer = +
      outputtype = Float64
    end
    local c = zero(Float64)
    local alpha = zeros(Float64, 3)
    local logf = zeros(Float64, 3)
    local V = zeros(Float64, 2, 3)
    @views for i in idxset
      s = S[:, i]
      x = X[i, :]
      offset = dot(XN[i, :], beta_N)
      # Assemble matrix V containing vertices of enclosing triangle
      j, k, l = locate(mesh, s)
      for (col, t) in enumerate((j, k, l)), row in 1:2
        V[row, col] = mesh.loc[t][row]
      end
      # Solve for barycentric coordinates
      barycentric!(alpha, s, V)
      # Evaluate log-likelihood terms in triangle
      for (m, t) in enumerate((j, k, l))
        logf[m] = vertex_logpdf(model, model.vertex[t], y[i], x, offset)
      end
      c += weighted_logsumexp(alpha, logf)
    end
    return c
  end
  return -logl
end
#
# SURROGATE
#
struct CoefficientSurrogate{V <: AbstractVertexModel, P <: AbstractPenalty, C, M, NT}
  index::Int
  model::SpatialVertexModel{V,P,C,M}
  opt::NT
end

function (g::CoefficientSurrogate)(beta)
  model = g.model
  caches = model.caches
  j = g.index
  v = model.vertex[j]
  loss = eval_loss_surrogate(beta, v, model.triobs, caches, caches.xi[])
  penalty1 = eval_penalty_surrogate(model.penalty, beta, v.weights, caches.gamma[j], v.beta)
  return loss + g.opt.rho*penalty1
end

"""
Surrogate for the shared coefficients `beta_N`, with every vertex coefficient `beta_j`
held fixed at the current anchor. The penalty does not involve `beta_N`, so it is omitted.
"""
struct SharedSurrogate{MOD <: SpatialVertexModel, NT}
  model::MOD
  opt::NT
end

function (g::SharedSurrogate)(beta_N)
  model = g.model
  xi = model.caches.xi[]
  loss = @tasks for v in eachvertex(model)
    @set begin
      ntasks = g.opt.nchunks
      reducer = +
      outputtype = Float64
    end
    isempty(v.triangles) ? zero(Float64) : eval_loss_surrogate_shared(beta_N, v, model.triobs, model.caches, xi)
  end
  return loss
end
#
# ESTIMATION
#
function update_coefficients!(model, opt, nchunks)
  workspace = ChannelLike(model.caches.workspace)
  workitr = ChannelLike(eachvertex(model))
  @safe_blas begin
    tforeach(1:nchunks; chunking = false) do _
      map(workspace) do wrk
        for v in workitr
          local g = CoefficientSurrogate(v.index, model, opt)
          if isempty(v.triangles)
            # Case: Incident observation sets are empty
            # Update the coefficients using the penalty term
            model.vertex[v.index] = update_empty_case!(model.penalty, v, v.weights, model.caches)
          else
            # Case: There is at least one non-empty observation set
            model.vertex[v.index] = mm_update_coef!(model.penalty, g, v, model.triobs, wrk, model.caches)
          end
        end
      end
    end
  end nchunks=nchunks

  # Apply all updates
  for v in eachvertex(model)
    @. v.beta = v.beta_new
  end

  return nothing
end

function update_dispersion!(model, opt, nchunks)
  add_tuple(x, y) = x .+ y
  workspace = model.caches.workspace
  workitr = ChannelLike(eachvertex(model))
  a, b = @tasks for i in 1:nchunks
    @set begin
      chunking = false
      reducer = add_tuple
      init = (0.0, 0.0)
      outputtype = Tuple{Float64,Float64}
    end
    local wrk = workspace[i]
    local a = 0.0
    local b = 0.0
    for v in workitr
      aj, bj = local_deviance(v.family, v, model.triobs, wrk, model.caches)
      a += aj
      b += bj
    end
    (a, b) # return value for reduction
  end

  phi = a / b

  for v in eachvertex(model)
    model.vertex[v.index] = (Accessors.@set v.dispersion = phi)
  end

  return nothing
end

"""
    update_shared_coefficients!(model, opt, nchunks)

One MM step for the shared coefficients `beta_N` with every `beta_j` fixed.

Requires caches anchored at the current `(B, beta_N)`. Minimizes the surrogate
`-∑ⱼ ∑ᵢ zᵢⱼ log f(yᵢ | xᵢᵀβⱼ + x_{N,i}ᵀβ_N)` via a Fisher scoring step with backtracking,
then refreshes the per-vertex offsets. Caches must be updated afterwards.
"""
function update_shared_coefficients!(model, opt, nchunks)
  has_shared(model) || return nothing
  add_pair(a, b) = (a[1] .+ b[1], a[2] .+ b[2])
  q = nvar_shared(model)
  xi = model.caches.xi[]
  workitr = ChannelLike(eachvertex(model))

  ∇L, ∇²L = @safe_blas begin
    @tasks for _ in 1:nchunks
      @set begin
        chunking = false
        reducer = add_pair
        outputtype = Tuple{Vector{Float64},Matrix{Float64}}
      end
      local ∇ = zeros(q)
      local H = zeros(q, q)
      for v in workitr
        isempty(v.triangles) || accumulate_shared_derivs!(∇, H, v, model.triobs, model.caches, xi)
      end
      (∇, H)
    end
  end nchunks=nchunks

  Δ = model.caches.workspace_N
  ldiv!(Δ, cholesky!(Symmetric(∇²L, :U)), ∇L)
  g = SharedSurrogate(model, opt)
  linesearch!(g, model.beta_N_new, model.beta_N, Δ, opt.backtrack)
  model.beta_N .= model.beta_N_new
  update_offsets!(model)

  return nothing
end
