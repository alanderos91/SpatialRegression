struct FittedState
  is_fitted::Bool
  converged::Bool
  lambda::Float64
  lsfailure::Int         # number of linsearch failures
  decrement::Float64  # largest decrement in the last update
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
  state = FittedState(false, false, 0.0, 0, Inf)
  return SpatialVertexModel(mesh, triobs, vertex, zeros(q), zeros(q), penalty, caches, state)
end

check_family_link(family, link) = nothing
init_smoothing!(model::SpatialVertexModel, opt) = nothing
update_smoothing!(model::SpatialVertexModel, opt, iter) = false
report_negloglik(model::SpatialVertexModel, nchunks) =
  eval_loss(model.triobs, model.vertex, model.caches; nchunks)  
nvar_shared(model::SpatialVertexModel) = length(model.beta_N)
has_shared(model::SpatialVertexModel) = !isempty(model.beta_N)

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

  # Incident triangles of each vertex, in increasing order.
  # This assumes triangles in triobs are labeled using OUR scheme, not the one in the triangulation.
  incident = [Int[] for _ in eachindex(mesh.ids)]
  for (k, T) in enumerate(triobs), j in T.triangle
    push!(incident[j], k)
  end

  sumw, nw = 0.0, 0
  for (j, id) in enumerate(mesh.ids)
    # count the total number of samples incident with vertex j
    nobs, part, triangles = 0, UnitRange{Int}[], incident[j]
    for k in triangles
      n = length(triobs[k].y)
      push!(part, (1+nobs):(nobs+n))
      nobs += n
    end

    # neighbors and penalty weights from a single pass over the neighbourhood
    nbhd = collect(DelaunayTriangulation.iterated_neighbourhood(tri, id, 1))
    neighbors = [id2vertex[u] for u in nbhd]
    weights = [1 / DelaunayTriangulation.dist(get_point(tri, id), get_point(tri, u)) for u in nbhd]
    for w in weights
      sumw += w
    end
    nw += length(weights)

    push!(vertex,
      create_vertex(VT, j, part, triangles, neighbors, weights, nobs, nvar; kwargs...)
    )
  end
  
  wmean = sumw / nw
  for v in vertex
    @. v.weights = v.weights / wmean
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
  G = [X'X X'XN; XN'X XN'XN]
  if rank(Symmetric(G)) < size(G, 2)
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
  # ALD should start from the mean fit
  family = get_family(model) isa ALD ? Normal() : get_family(model)
  beta, beta_N = global_glm_coefficients(model.triobs, family, get_link(model))
  set_param_shared_coeff!(model, beta_N)  # also refreshes offsets
  set_param_vertex_coeff!(model, repeat(beta, 1, nvertices(model)))
  _set_phi!(model, 1.0)
  # Seed φ from the starting fit
  if needs_dispersion(model)
    nchunks = length(model.caches.workspace)
    model.caches.xi[] = 0.0
    update_caches!(model; nchunks)
    update_dispersion!(model, (;), nchunks)
  end
  return model
end
#
# ITERATION
#
eachobsindex(triobs::TriangleObs) = eachindex(triobs.y)

eachtriobs(triobs::Vector{TriangleObs}) = TriangleObsIterator(triobs)
eachtriobs(triobs::Vector{TriangleObs}, v::AbstractVertexModel) = TriangleObsIterator(triobs, v.triangles)
eachtriobs(model::SpatialVertexModel) = eachtriobs(model.triobs)
eachtriobs(model::SpatialVertexModel, v::AbstractVertexModel) = eachtriobs(model.triobs, v)

eachvertex(model::SpatialVertexModel) = model.vertex
#
# CACHES
#
function init_cache_logf(triobs)
  return Dict(triidx => zeros(3, length(t.y)) for (triidx, t) in TriangleObsIterator(triobs))
end

@inline cache_logf(family, link, y, eta, mu, phi, xi) = GLMUtilities.logpdf(y, mu, phi, eta, family, link)

function update_cache_logf!(caches, v::AbstractVertexModel, triobs::Vector{TriangleObs})
  cache = caches.logf
  j, β, η, μ = v.index, v.beta, v.eta, v.mu
  family, link = v.family, v.link
  φ = v.dispersion
  xi = caches.xi[] # smoothing level, matching the surrogate (ALD only)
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
      logf[i] = cache_logf(family, link, y[i], η[idx], μ[idx], φ, xi)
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
function (f::SpatialVertexModel)(lambda; kwargs...)
  loss = eval_loss(f.triobs, f.vertex, f.caches; kwargs...)
  penalty1 = eval_penalty(f.penalty, f.vertex)
  return loss + lambda*penalty1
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
      tmp = weighted_logsumexp(alpha, logf, pivot(alpha, logf))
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
so it does not depend on caches or smoothing.
"""
@inline function vertex_logpdf(model::SpatialVertexModel, v, y, x, offset)
  family, link = v.family, v.link
  phi = needs_dispersion(family) ? v.dispersion : one(v.dispersion)
  eta = dot(x, v.beta) + offset
  mu = meanfun(link, eta)
  return GLMUtilities.logpdf(y, mu, phi, eta, family, link)
end

"""
Exact log-density of `y` under the mixture of the components at vertices
`(j, k, l)` with barycentric weights `alpha`, a 3-tuple.
"""
@inline function mixture_logpdf(model::SpatialVertexModel, (j, k, l), alpha, y, x, offset)
  V = model.vertex
  logf = (
    vertex_logpdf(model, V[j], y, x, offset),
    vertex_logpdf(model, V[k], y, x, offset),
    vertex_logpdf(model, V[l], y, x, offset),
  )
  return weighted_logsumexp(alpha, logf, pivot(alpha, logf))
end

"""
    locate_barycentric!(alpha, V, mesh, s; kwargs...)

Enclosing triangle of `s` and its clamped barycentric coordinates, written to `alpha`.
`V` is a 2×3 buffer for the triangle's vertex locations; `kwargs` go to `locate`.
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

"""
    eval_negloglik(model; nchunks)

Exact negative log-likelihood of the training data stored in `model`.

Unlike `eval_loss`, this ignores the caches and any smoothing used during optimization
(e.g. the Moreau envelope for ALD) and evaluates each component's actual log-density.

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
    for i in eachobsindex(T)
      x = view(T.X, i, :)
      offset = dot(view(T.XN, i, :), beta_N)
      alpha = @get_triple T.A i
      c += mixture_logpdf(model, T.triangle, alpha, T.y[i], x, offset)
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
    local V = zeros(Float64, 2, 3)
    @views for i in idxset
      tri = locate_barycentric!(alpha, V, mesh, S[:, i])
      a = (alpha[1], alpha[2], alpha[3])
      offset = dot(XN[i, :], beta_N)
      c += mixture_logpdf(model, tri, a, y[i], X[i, :], offset)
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
  return loss + g.opt.lambda*penalty1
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
"""
One MM step for every vertex coefficient vector `βⱼ`, in parallel.

Returns `(nfail, dmax)`: the number of failed line searches (those `βⱼ` are unchanged) and the
largest Newton decrement over vertices.
"""
function update_coefficients!(model, opt, nchunks)
  # helper function to:
  #   1: accumulate linesearch failures
  #   2: compute the largest decrement
  reduce_stats(a, b) = (a[1] + b[1], max(a[2], b[2]))
  workitr = ChannelLike(eachvertex(model))
  nfail, dmax = @safe_blas begin
    @tasks for i in 1:nchunks
      @set begin
        chunking = false
        reducer = reduce_stats
        outputtype = Tuple{Int,Float64}
      end
      local wrk = model.caches.workspace[i]
      local nfail = 0
      local dmax = 0.0
      for v in workitr
        g = CoefficientSurrogate(v.index, model, opt)
        if isempty(v.triangles)
          # Case: Incident observation sets are empty
          # Update the coefficients using the penalty term
          model.vertex[v.index] = update_empty_case!(model.penalty, v, v.weights, model.caches)
          # The update is the exact minimizer of a quadratic surrogate, so the decrease is the decrement
          dec = g(v.beta) - g(v.beta_new)
        else
          # Case: There is at least one non-empty observation set
          v_new, t, dec = mm_update_coef!(model.penalty, g, v, model.triobs, wrk, model.caches)
          model.vertex[v.index] = v_new
          nfail += iszero(t)
        end
        dmax = max(dmax, dec)
      end
      (nfail, dmax)
    end
  end nchunks=nchunks

  # Apply all updates
  for v in eachvertex(model)
    @. v.beta = v.beta_new
  end

  return nfail, dmax
end

function update_dispersion!(model, opt, nchunks)
  add_tuple(x, y) = x .+ y
  workitr = ChannelLike(eachvertex(model))
  a, b = @tasks for i in 1:nchunks
    @set begin
      chunking = false
      reducer = add_tuple
      init = (0.0, 0.0)
      outputtype = Tuple{Float64,Float64}
    end
    local a = 0.0
    local b = 0.0
    for v in workitr
      aj, bj = local_deviance(v.family, v, model.triobs, model.caches)
      a += aj
      b += bj
    end
    (a, b) # return value for reduction
  end

  phi = a / b
  isfinite(phi) && phi > 0 || throw(DomainError(phi,
    "The dispersion update failed."))
  _set_phi!(model, phi)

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
  has_shared(model) || return (0, 0.0)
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
  dec = dot(∇L, Δ) / 2   # Newton decrement of the shared surrogate
  g = SharedSurrogate(model, opt)
  t = linesearch!(g, model.beta_N_new, model.beta_N, Δ, opt.backtrack)
  set_param_shared_coeff!(model, model.beta_N_new)

  return Int(iszero(t)), dec
end
