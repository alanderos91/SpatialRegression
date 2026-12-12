"""
`FittedState` stores the state of a `SpatialVertexModel`.

- `is_fitted`: Indicates whether `fitmodel` has been called on the model.
- `converged`: `true` only if tolerance is met within iteration budget.
- `lambda`: Value of the penalty coefficient.
- `lsfailure`: Counts the number of linesearch failures.
- `decrement`: Reports the magnitude of the largest decrement after the last
   update to model parameters.
"""
struct FittedState
  is_fitted::Bool
  converged::Bool
  lambda::Float64
  lsfailure::Int
  decrement::Float64
end

"""
`SpatialVertexModel` is a coupled collection of local GLM regressions defined
at the vertices of a `mesh`.

- `mesh`: A `VertexMesh` wrapper for the `Triangulation` of a complex domain.
- `triobs`: A `Vector` of `TriangleObs` collecting data across mesh triangles.
- `vertex`: A `Vector` of `AbstractVertexModel` objects.
- `beta_N`: Shared coefficients for non-spatial covariates.
- `beta_N_new`: The last proposed update to shared coefficients.
- `penalty`: A penalty regularizing the GLMs.
- `caches`: Internal caches for updating a model.
- `state`: See [`FittedState`](@ref).
"""
struct SpatialVertexModel{
  V <: AbstractVertexModel,
  P <: AbstractPenalty,
  C,
  M <: VertexMesh} <: AbstractSpatialModel
  #
  mesh::M
  triobs::Vector{TriangleObs}
  vertex::Vector{V}
  beta_N::Vector{Float64}
  beta_N_new::Vector{Float64}
  penalty::P
  caches::C
  state::FittedState
end

function SpatialVertexModel(mesh, triobs, vertex, penalty, caches)
  q = size(first(triobs).XN, 2)
  state = FittedState(false, false, 0.0, 0, Inf)
  return SpatialVertexModel(mesh, triobs, vertex, zeros(q), zeros(q), penalty, caches, state)
end

# Used for Moreau majorization. Defaults to a no-op except the ALD case.
init_smoothing!(model::SpatialVertexModel, opt) = nothing
update_smoothing!(model::SpatialVertexModel, opt, iter) = false

# Convenience functions
nvar_shared(model::SpatialVertexModel) = length(model.beta_N)
has_shared(model::SpatialVertexModel) = !isempty(model.beta_N)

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
#
# INITIALIZATION: HEURISTICS
#
function initialize!(model::SpatialVertexModel)
  # ALD should start from the mean fit
  family = get_family(model) isa ALD ? Normal() : get_family(model)
  beta, beta_N = global_glm_coefficients(model.triobs, family, get_link(model))
  set_param_shared_coeff!(model, beta_N)  # also refreshes offsets
  set_param_vertex_coeff!(model, repeat(beta, 1, nvertices(model)))
  _set_phi!(model, 1.0)
  return model
end

function seed_dispersion!(model::SpatialVertexModel, nchunks)
  needs_dispersion(model) || return nothing
  model.caches.xi[] = 0.0 # needed for exact deviance in ALD
  update_caches!(model; nchunks)
  update_dispersion!(model, nchunks)
  return nothing
end
#
# INITIALIZATION: GLOBAL GLM
#
function _global_linpred!(eta, T::TriangleObs, theta, p)
  # η = X θ[1:p] + XN θ[p+1:end] for the rows of one triangle
  mul!(eta, T.X, view(theta, 1:p))
  mul!(eta, T.XN, view(theta, p+1:length(theta)), true, true)
  return eta
end

"""
Negative log-likelihood of a single GLM with dispersion 1.
"""
struct GlobalGLMObjective{D,L}
  triobs::Vector{TriangleObs}
  family::D
  link::L
  p::Int
  eta::Vector{Float64}   # buffer, length = largest triangle
end

function (f::GlobalGLMObjective)(theta)
  nll = zero(Float64)
  for T in f.triobs
    eta = _global_linpred!(view(f.eta, eachindex(T.y)), T, theta, f.p)
    for (i, y) in enumerate(T.y)
      mu = meanfun(f.link, eta[i])
      nll -= GLMUtilities.loglik(f.family, f.link, y, eta[i], mu, one(Float64), zero(Float64))
    end
  end
  return nll
end

"""
    global_glm_coefficients(triobs, family, link; maxiter = 50, tol = 1e-8, backtrack = 10)

Fit one GLM of `y` on `[X XN]` across all triangles by Fisher scoring.
Streams over `triobs` to avoid data duplication. Returns `(beta, beta_N)`.
"""
function global_glm_coefficients(triobs::Vector{TriangleObs}, family, link;
  maxiter::Int = 50,
  tol::Real = 1e-8,
  backtrack::Int = 10,
  )
  #
  p, q = size(first(triobs).X, 2), size(first(triobs).XN, 2)
  m = p + q
  nmax = maximum(T -> length(T.y), triobs)
  theta, theta_new = zeros(m), zeros(m)
  ∇, H, Δ = zeros(m), zeros(m, m), zeros(m)
  W, s, u = zeros(nmax, m), zeros(nmax), zeros(nmax)   # sqrt(D)[X XN], sqrt(d), d*r
  f = GlobalGLMObjective(triobs, family, link, p, zeros(nmax))

  nll = f(theta)
  converged = false
  for _ in 1:maxiter
    fill!(∇, 0); fill!(H, 0)
    for T in triobs
      n = length(T.y)
      eta = _global_linpred!(view(f.eta, 1:n), T, theta, p)
      sv, uv, Wv = view(s, 1:n), view(u, 1:n), view(W, 1:n, :)
      for i in 1:n
        d, dr = irls_pair(family, link, T.y[i], eta[i], meanfun(link, eta[i]), zero(Float64))
        sv[i] = sqrt(d)
        uv[i] = dr
      end
      mul!(view(∇, 1:p),   T.X',  uv, -1.0, 1.0)   # ∇ -= [X XN]' (d .* r)
      mul!(view(∇, p+1:m), T.XN', uv, -1.0, 1.0)
      @. Wv[:, 1:p]   = sv * T.X
      @. Wv[:, p+1:m] = sv * T.XN
      BLAS.syrk!('U', 'T', 1.0, Wv, 1.0, H)        # H += W'W (upper triangle)
    end
    solve_spd!(Δ, H, ∇; check = false) || throw(ArgumentError(
      "Could not fit the starting GLM: its information matrix is singular. " *
      "Check X and XN for collinear columns, or, for Bernoulli, for separated data."))
    t = linesearch!(f, theta_new, theta, Δ, dot(∇, Δ) / 2, backtrack)
    iszero(t) && break  # no decrease along the scoring direction
    nll_new = f(theta_new)
    copyto!(theta, theta_new)
    converged = abs(nll - nll_new) <= tol * (1 + abs(nll))
    nll = nll_new
    converged && break
  end
  converged || @warn "Global GLM initialization did not converge; continuing from the last iterate."
  return theta[1:p], theta[p+1:end]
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

function foldl_mixtures(op::F, init, v, triobs, caches) where F
  acc = init
  for ((triidx, T), idxrange) in zip(eachtriobs(triobs, v), v.part)
    t = get_triangle_vertices(T, v.index)
    zwts = caches.zwts[triidx]
    for (i, idx) in zip(eachobsindex(T), idxrange)
      z = zwts[t, i]
      iszero(z) && continue
      acc = op(acc, T, i, idx, z)
    end
  end
  return acc
end

# Mutating version: accumulator is `nothing`
function foreach_mixture(f::F, v, triobs, caches) where F
  foldl_mixtures(nothing, v, triobs, caches) do _, T, i, idx, z
    f(T, i, idx, z)
    return nothing
  end
end
#
# CACHES
#
function init_cache_logf(triobs)
  return Dict(triidx => zeros(3, length(t.y)) for (triidx, t) in TriangleObsIterator(triobs))
end

function mixture_weights(alpha, logfᵢ)
  m = pivot(alpha, logfᵢ)
  logf_m = logfᵢ[m]

  if isinf(logf_m)
    return ntuple(k -> stable_convex_weight(k, alpha, logfᵢ, m), Val(3))
  end

  o = ntuple(k -> iszero(alpha[k]) ? zero(logf_m) : alpha[k] * exp(logfᵢ[k] - logf_m), Val(3))
  s = sum(o)

  return ntuple(k -> o[k] / s, Val(3))
end

function update_cache_logf!(caches, vertex, triobs, t)
  T, xi = triobs[t], caches.xi[]
  y, X, logf = T.y, T.X, caches.logf[T.triangle]

  # Cache the log-likelihoods and related values
  for (k, j) in enumerate(T.triangle)
    # Retrieve the j-th VertexGLM and its buffers
    v = vertex[j]
    idx = v.part[findfirst(==(t), v.triangles)]
    η, μ, offset = view(v.eta, idx), view(v.mu, idx), view(v.offset, idx)
    family, link, φ = get_family(v), get_link(v), v.dispersion

    # Compute η = Xβ + XN βN
    copyto!(η, offset)
    mul!(η, X, v.beta, true, true)

    # Fill in mean and log-likelihood contributions
    @inbounds for i in eachindex(y)
      μ[i] = meanfun(link, η[i])
      logf[k, i] = GLMUtilities.loglik(family, link, y[i], η[i], μ[i], φ, xi)
    end
  end

  # Cache the MM weights
  zwts = caches.zwts[T.triangle]
  @inbounds for i in eachindex(y)
    alpha = @get_triple T.A i
    logfᵢ = @get_triple logf i
    z = mixture_weights(alpha, logfᵢ)
    @inbounds for k in eachindex(alpha)
      zwts[k, i] = ifelse(z[k] < eps(), zero(z[k]), z[k])
    end
  end
  return nothing
end

# Used to store 0.5*(βⱼ + βₖ)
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
  loss = eval_loss(f.triobs, f.caches; kwargs...)
  penalty1 = eval_penalty(f.penalty, f.vertex)
  return loss + lambda*penalty1
end

function eval_loss(triobs::Vector{TriangleObs}, caches;
    nchunks::Int = Threads.nthreads()
  )
  #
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
      tmp = weighted_logsumexp(alpha, logf)
      c += tmp
    end
    c
  end
  return -logl
end
#
# REPORTING & SCORING (EXACT LOG-LIKELIHOOD)
#
"""
    vertex_logpdf(v, y, x, offset)

Evaluate the log probability density of `y` under the GLM at vertex `v`, with linear predictor `xᵀβⱼ + offset`.
"""
@inline function vertex_logpdf(v::AbstractVertexModel, y, x, offset)
  family, link = v.family, v.link
  phi = v.dispersion
  eta = _dot_(x, v.beta) + offset
  mu = meanfun(link, eta)
  return GLMUtilities.loglik(family, link, y, eta, mu, phi, zero(phi))
end

"""
Evaluate the log probability density of `y` under the GLM mixture at triangle
`(j, k, l)` with barycentric weights `alpha`.
"""
@inline function mixture_logpdf(vertex::AbstractVector{<:AbstractVertexModel},
  (j, k, l), alpha::NTuple{3}, y, x, offset
  )
  #
  logf = (
    vertex_logpdf(vertex[j], y, x, offset),
    vertex_logpdf(vertex[k], y, x, offset),
    vertex_logpdf(vertex[l], y, x, offset),
  )
  return weighted_logsumexp(alpha, logf)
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
    @views for i in eachobsindex(T)
      x = T.X[i, :]
      offset = _dot_(T.XN[i, :], beta_N)
      alpha = @get_triple T.A i
      c += mixture_logpdf(model.vertex, T.triangle, alpha, T.y[i], x, offset)
    end
    return c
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
    local a = zeros(Float64, 3)
    local V = zeros(Float64, 2, 3)
    @views for i in idxset
      tri = locate_barycentric!(a, V, mesh, S[:, i])
      x = X[i, :]
      offset = _dot_(XN[i, :], beta_N)
      alpha = (a[1], a[2], a[3])
      c += mixture_logpdf(model.vertex, tri, alpha, y[i], x, offset)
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
  loss = eval_loss_surrogate(beta, v, model.triobs, caches)
  penalty1 = eval_penalty_surrogate(model.penalty, beta, v.weights, caches.gamma[j], v.beta)
  return loss + g.opt.lambda*penalty1
end

"""
Surrogate for the shared coefficients `beta_N`.

Every other model parameter, including the vertex coefficients, are held fixed.
"""
struct SharedSurrogate{MOD <: SpatialVertexModel, NT}
  model::MOD
  nchunks::Int
  opt::NT
end

function (g::SharedSurrogate)(beta_N)
  model = g.model
  loss = @tasks for v in eachvertex(model)
    @set begin
      ntasks = g.nchunks
      reducer = +
      outputtype = Float64
    end
    if isempty(v.triangles)
      zero(Float64)
    else
      eval_loss_surrogate_shared(beta_N, v, model.triobs, model.caches) |> Float64
    end
  end
  return loss
end
#
# ESTIMATION
#
"""
One MM step for every vertex coefficient vector `βⱼ`, in parallel.

Requires caches anchored at the current parameters. Updates to each vertex are
carried out by minimizing a vertex-specific surrogate function.

Returns `(nfail, dmax)`: the number of failed line searches (those `βⱼ` are unchanged) and the largest Newton decrement over vertices.
"""
function update_coefficients!(model, nchunks, opt)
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
          update_empty_case!(model.penalty, v, v.weights, model.caches)
          # The update is the exact minimizer of a quadratic surrogate, so the decrease is the decrement
          dec = g(v.beta) - g(v.beta_new)
        else
          # Case: There is at least one non-empty observation set
          t, dec = mm_update_coef!(model.penalty, g, v, model.triobs, wrk, model.caches)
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

"""
    update_shared_coefficients!(model, nchunks, opt)

One MM step for the shared coefficients `beta_N` with every `beta_j` fixed.

Requires caches anchored at the current parameters. Minimizes the surrogate
`-∑ⱼ ∑ᵢ zᵢⱼ log f(yᵢ | xᵢᵀβⱼ + x_{N,i}ᵀβ_N)` via a Fisher scoring step, then
refreshes the per-vertex offsets. Caches must be updated afterwards.

Returns `(nfail, dec)`: the number of failed line searches and the Newton
decrement of the shared surrogate.
"""
function update_shared_coefficients!(model, nchunks, opt)
  has_shared(model) || return (0, 0.0)
  add_pair(a, b) = (a[1] .+ b[1], a[2] .+ b[2])
  triobs, vertex, caches = model.triobs, model.vertex, model.caches
  workitr = ChannelLike(eachindex(triobs))
  do_linesearch = needs_linesearch(get_family(model), get_link(model))
  Δ, local_buffers = model.caches.workspace_N

  ∇L, ∇²L = @safe_blas begin
    @tasks for i in 1:nchunks
      @set begin
        chunking = false
        reducer = add_pair
        outputtype = Tuple{Vector{Float64},Matrix{Float64}}
      end
      local ∇, H, W, s, u = local_buffers[i]
      fill!(∇, 0); fill!(H, 0);
      for t in workitr
        accumulate_shared_derivs!(∇, H, W, s, u, vertex, triobs, caches, t)
      end
      (∇, H)
    end
  end nchunks=nchunks

  solve_spd!(Δ, ∇²L, ∇L)
  dec = dot(∇L, Δ) / 2   # Newton decrement of the shared surrogate
  g = SharedSurrogate(model, nchunks, opt)
  t = mm_step!(g, model.beta_N_new, model.beta_N, Δ, dec, opt.backtrack, do_linesearch)
  set_param_shared_coeff!(model, model.beta_N_new)

  return Int(iszero(t)), dec
end

"""
Updates the inverse dispersion parameter `phi`.
"""
function update_dispersion!(model, nchunks)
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
      aj, bj = local_deviance(v, model.triobs, model.caches)
      a += aj
      b += bj
    end
    (a, b) # return value for reduction
  end

  phi = 2 * dispersion_exponent(get_family(model)) * a / b
  isfinite(phi) && phi > 0 || throw(DomainError(phi,
    "The dispersion update failed."))
  _set_phi!(model, phi)

  return nothing
end
