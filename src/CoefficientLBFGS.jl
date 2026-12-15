# Optional coefficient solvers. The likelihood, mixture cache, MM steps,
# parameter setters, and dispersion updates come from SpatialRegression.
const COEFFICIENT_OPTIMIZERS = (:mm, :lbfgs)
const COEFFICIENT_UPDATES = (:block, :joint)
const COEFFICIENT_DIAGONALS = (:jacobi_mm, :jacobi_empirical_fisher, :jacobi_expected_fisher)
const COEFFICIENT_MEMORY = 12
const COEFFICIENT_DAMPING = 1e-6

struct CoefficientWork
  chunks::Vector{Vector{Int}}
  first_rows::Vector{NTuple{3,Int}}
  gradient::Vector{Vector{Float64}}
  diagonal::Vector{Vector{Float64}}
  calls::Vector{Int}
  objective::Vector{Float64}
  unscaled_loss::Vector{Matrix{Float64}}
end

function CoefficientWork(model, nchunks, kernel=Val(:generic))
  Tobs = model.triobs
  n = nvar(model) * nvertices(model) + nvar_shared(model)
  chunks = [Int[] for _ in 1:min(nchunks,length(Tobs))]
  loads = zeros(Int,length(chunks))
  for t in sortperm(Tobs; by=T -> length(T.y),rev=true)
    k = argmin(loads)
    push!(chunks[k],t)
    loads[k] += length(Tobs[t].y)
  end
  first_rows = map(eachindex(Tobs)) do t
    map(Tobs[t].triangle) do j
      v = model.vertex[j]
      first(v.part[findfirst(==(t),v.triangles)])
    end
  end
  unscaled_loss = has_scale_cache(kernel) ? [zeros(3,length(T.y)) for T in Tobs] : Matrix{Float64}[]
  return CoefficientWork(chunks,first_rows,[zeros(n) for _ in chunks],
                         [zeros(n) for _ in chunks],zeros(Int,length(chunks)),zeros(length(chunks)),unscaled_loss)
end

@inline coefficient_edge_grad(::L2Squared,d) = 2d
@inline coefficient_edge_grad(p::L1Approx,d) = d/_edge_term(p,d)
@inline coefficient_mm_edge_diag(::L2Squared,d) = 2.0
@inline coefficient_mm_edge_diag(p::L1Approx,d) = inv(l1apx(d/2,p.epsilon/2))
@inline coefficient_exact_edge_diag(::L2Squared,d) = 2.0
@inline coefficient_exact_edge_diag(p::L1Approx,d) = p.epsilon^2/_edge_term(p,d)^3

function add_coefficient_penalty!(g,D,model,lambda,mode)
  p = nvar(model)
  penalty = model.penalty
  for v in model.vertex, (k,j) in enumerate(v.neighbors), a in 1:p
    i1,i2 = (v.index-1)*p+a,(j-1)*p+a
    d = v.beta[a] - model.vertex[j].beta[a]
    weight = lambda*v.weights[k]
    value = weight*_edge_scale(penalty)*coefficient_edge_grad(penalty,d)
    g[i1] += value
    g[i2] -= value
    if mode in COEFFICIENT_DIAGONALS
      D[i1] += weight*coefficient_mm_edge_diag(penalty,d)
    elseif mode === :exact
      diagonal = weight*_edge_scale(penalty)*coefficient_exact_edge_diag(penalty,d)
      D[i1] += diagonal
      D[i2] += diagonal
    end
  end
  return nothing
end

# Each call accumulates the requested block(s) at one fixed parameter point.
# Block updates request one coefficient group at a time. Joint updates reuse
# each component score immediately across both coefficient groups.
function coefficient_derivatives(model, work, lambda, block, mode; kernel=Val(:generic))
  p = nvar(model)
  q = nvar_shared(model)
  nB = p*nvertices(model)
  verts = model.vertex
  family,link = get_family(model),get_link(model)
  phi,xi = first(verts).dispersion,model.caches.xi[]
  expected = mode === :jacobi_expected_fisher
  need_mm = mode === :jacobi_mm
  expected && coefficient_kernel(family, link) !== Val(:binary) &&
    throw(ArgumentError("Expected Fisher Jacobi requires a binary logit model"))
  do_vertex, do_shared = block !== :shared, block !== :vertex && q > 0
  mode === :exact && !(family isa ALD) &&
    throw(ArgumentError("Exact diagonal diagnostics require ALD"))

  Threads.@threads for chunk in eachindex(work.chunks)
    local g = work.gradient[chunk]
    local D = work.diagonal[chunk]
    fill!(g,0.0)
    fill!(D,0.0)
    local calls = 0
    for t in work.chunks[chunk]
      T = model.triobs[t]
      zcache = model.caches.zwts[T.triangle]
      logf = model.caches.logf[T.triangle]
      row_starts = work.first_rows[t]
      for i in eachindex(T.y)
        omega = mode === :exact ? mixture_weights(@get_triple(T.A,i),@get_triple(logf,i)) :
                                 @get_triple(zcache,i)
        expected_scores = expected ? binary_expected_scores(T, i, verts, row_starts) : (0.0, 0.0, 0.0)
        A,mm,exact_mean,exact_square = 0.0,0.0,0.0,0.0
        for (k,j) in enumerate(T.triangle)
          w = omega[k]
          iszero(w) && !expected && continue
          v = verts[j]
          idx = row_starts[k]+i-1
          mu = v.mu[idx]
          d,dr = coefficient_pair(kernel,family,link,T.y[i],v.eta[idx],mu,xi,need_mm)
          calls += 1
          a = phi*w*dr
          b = phi*w*d
          A += a
          mm += b
          local curvature = 0.0
          if mode === :exact
            r = T.y[i]-mu
            h = (family.τ-1)*xi < r < family.τ*xi ? inv(xi) : 0.0
            exact_mean += phi*w*h
            exact_square += w*abs2(phi*dr)
            curvature = phi*w*h - phi^2*w*(1-w)*dr^2
          elseif mode === :jacobi_mm
            curvature = b
          elseif mode === :jacobi_empirical_fisher
            curvature = abs2(a)
          elseif expected
            curvature = abs2(expected_scores[k])
          end
          if do_vertex
            @inbounds for c in 1:p
              x = T.X[i,c]
              g[(j-1)*p+c] -= a*x
              D[(j-1)*p+c] += curvature*abs2(x)
            end
          end
        end
        if do_shared
          curvature = mode === :jacobi_mm ? mm : mode === :jacobi_empirical_fisher ? abs2(A) :
                      mode === :exact ? exact_mean-exact_square+abs2(A) :
                      expected ? abs2(sum(expected_scores)) : 0.0
          @inbounds for c in 1:q
            z = T.XN[i,c]
            g[nB+c] -= A*z
            D[nB+c] += curvature*abs2(z)
          end
        end
      end
    end
    work.calls[chunk] = calls
  end
  g,D = if length(work.chunks) == 1
    copy(only(work.gradient)),copy(only(work.diagonal))
  else
    sum(work.gradient),sum(work.diagonal)
  end
  do_vertex && add_coefficient_penalty!(g,D,model,lambda,mode)
  return g,D,sum(work.calls)
end

mutable struct CoefficientStats
  objective_seconds::Float64
  derivative_seconds::Float64
  cache_seconds::Float64
  dispersion_seconds::Float64
  line_seconds::Float64
  objective_evals::Int
  gradient_evals::Int
  diagonal_evals::Int
  derivative_calls::Int
  cache_refreshes::Int
  trials::Int
  accepted::Int
end
CoefficientStats() = CoefficientStats(0.,0.,0.,0.,0.,0,0,0,0,0,0,0)

function measured_derivatives(model,work,lambda,block,mode,::Nothing; kernel=Val(:generic))
  g,D,_ = coefficient_derivatives(model,work,lambda,block,mode; kernel)
  return g,D
end

function measured_derivatives(model,work,lambda,block,mode,stats::CoefficientStats; kernel=Val(:generic))
  stats.derivative_seconds += @elapsed g,D,n = coefficient_derivatives(model,work,lambda,block,mode; kernel)
  stats.gradient_evals += 1
  stats.diagonal_evals += mode !== :none
  stats.derivative_calls += n
  return g,D
end

measured_cache!(model,nchunks,::Nothing) = update_caches!(model;nchunks)

function measured_cache!(model,nchunks,stats::CoefficientStats)
  stats.cache_seconds += @elapsed update_caches!(model;nchunks)
  stats.cache_refreshes += 1
  return nothing
end

measured_objective(model,lambda,nchunks,::Nothing) = model(lambda;nchunks)

function measured_objective(model,lambda,nchunks,stats::CoefficientStats)
  stats.objective_seconds += @elapsed value = model(lambda;nchunks)
  stats.objective_evals += 1
  return value
end

coefficient_history() = Tuple{Vector{Float64},Vector{Float64},Float64}[]

function coefficient_direction(g,D,history)
  q = copy(g)
  alpha = zeros(length(history))
  for k in reverse(eachindex(history))
    s,y,rho = history[k]
    alpha[k] = rho*dot(s,q)
    q .-= alpha[k].*y
  end
  r = q ./ (D .+ COEFFICIENT_DAMPING)
  for k in eachindex(history)
    s,y,rho = history[k]
    r .+= (alpha[k]-rho*dot(y,r)).*s
  end
  return -r
end

function install_coefficient_trial!(model,theta,nB,block)
  if block !== :shared
    set_param_vertex_coeff!(model,reshape(view(theta,1:nB),nvar(model),:))
  end
  if block !== :vertex && length(theta)>nB
    set_param_shared_coeff!(model,view(theta,nB+1:length(theta)))
  end
  return nothing
end

function coefficient_objective!(model, work, ::Val{:generic}, lambda, nchunks, stats; predictors=true)
  measured_cache!(model,nchunks,stats)
  return measured_objective(model,lambda,nchunks,stats)
end

function coefficient_objective!(model, work, kernel, lambda, nchunks, stats; predictors=true)
  isnothing(stats) && return specialized_objective!(model,work,kernel,lambda; predictors)
  stats.objective_seconds += @elapsed value = specialized_objective!(model,work,kernel,lambda; predictors)
  stats.objective_evals += 1
  stats.cache_refreshes += 1
  return value
end

function coefficient_step!(model,work,history,value,block,mode,lambda,nchunks,stats,kernel=Val(:generic);
                           cached_derivatives=nothing, retain_diagonal=false)
  nB = nvar(model)*nvertices(model)
  theta = [vec(param_vertex_coeff(model)); param_shared_coeff(model)]
  g,D = isnothing(cached_derivatives) ?
    measured_derivatives(model,work,lambda,block,mode,stats; kernel) : cached_derivatives
  iszero(norm(g,Inf)) && return value,0,nothing
  all(isfinite,D) && all(>=(0),D) || error("Invalid Jacobi diagonal")
  direction = coefficient_direction(g,D,history)
  slope = dot(g,direction)
  if !(isfinite(slope) && slope<0)
    empty!(history)
    direction = -g ./ (D .+ COEFFICIENT_DAMPING)
    slope = dot(g,direction)
  end
  start = isnothing(stats) ? UInt64(0) : time_ns()
  for k in 0:35
    step = exp2(-k).*direction
    install_coefficient_trial!(model,theta+step,nB,block)
    isnothing(stats) || (stats.trials += 1)
    trial = coefficient_objective!(model,work,kernel,lambda,nchunks,stats)
    if isfinite(trial) && trial <= value+1e-4*dot(g,step)
      if !isnothing(stats)
        stats.line_seconds += (time_ns()-start)*1e-9
        stats.accepted += 1
      end
      next_mode = retain_diagonal ? mode : :none
      after,diagonal = measured_derivatives(model,work,lambda,block,next_mode,stats; kernel)
      change = after-g
      sy = dot(step,change)
      if sy > 1e-12*norm(step)*norm(change)
        length(history)==COEFFICIENT_MEMORY && popfirst!(history)
        push!(history,(step,change,inv(sy)))
      end
      return trial,0,(after,diagonal)
    end
  end
  isnothing(stats) || (stats.line_seconds += (time_ns()-start)*1e-9)
  install_coefficient_trial!(model,theta,nB,block)
  coefficient_objective!(model,work,kernel,lambda,nchunks,stats)
  empty!(history)
  return value,1,nothing
end

function coefficient_scale_score(model)
  needs_dispersion(get_family(model)) || return 0.0
  phi = first(model.vertex).dispersion
  k = dispersion_exponent(get_family(model))
  return sum(model.vertex) do v
    n,dev = local_deviance(v,model.triobs,model.caches)
    phi*dev/2-k*n
  end
end

function fit_coefficient_options!(model,opt,maxiter,tol,nchunks;
                                  optimizer=:mm, update=:joint, evaluator=:auto,
                                  preconditioner=:jacobi_empirical_fisher,
                                  checkpoint=nothing, stats=nothing)
  optimizer in COEFFICIENT_OPTIMIZERS || throw(ArgumentError("Unsupported optimizer $optimizer"))
  update in COEFFICIENT_UPDATES || throw(ArgumentError("Unsupported coefficient update $update"))
  mode = preconditioner
  mode in COEFFICIENT_DIAGONALS || throw(ArgumentError("Unsupported preconditioner $mode"))
  kernel = coefficient_evaluator(model, optimizer === :mm ? :generic : evaluator)
  optimizer === :lbfgs && mode === :jacobi_expected_fisher &&
    coefficient_kernel(get_family(model), get_link(model)) !== Val(:binary) &&
    throw(ArgumentError("Expected Fisher Jacobi requires a binary logit model"))
  update_phi = needs_dispersion(get_family(model))
  # Only reuse derivatives if the accepted coefficients and dispersion still
  # describe the parameter point at the start of the next coefficient step.
  retain_diagonal = !update_phi && optimizer === :lbfgs && update === :joint
  work = CoefficientWork(model,nchunks,kernel)
  history,shared_history = coefficient_history(),coefficient_history()
  lambda = opt.lambda
  value = coefficient_objective!(model,work,kernel,lambda,nchunks,stats)
  g,_ = measured_derivatives(model,work,lambda,:joint,:none,stats; kernel)
  gradient = max(norm(g,Inf),abs(coefficient_scale_score(model)))
  iter,nfail = 0,0
  isnothing(checkpoint) || checkpoint(iter,model,work)
  cached_derivatives = nothing
  while gradient > tol && iter < maxiter
    previous = value
    accepted_derivatives = nothing
    if optimizer === :mm
      local failed, _ = update_coefficients!(model,nchunks,opt)
      nfail += failed
      measured_cache!(model,nchunks,stats)
      if has_shared(model)
        failed,_ = update_shared_coefficients!(model,nchunks,opt)
        nfail += failed
        measured_cache!(model,nchunks,stats)
      end
    elseif update === :block
      value,failed,_ = coefficient_step!(model,work,history,value,:vertex,mode,lambda,nchunks,stats,kernel)
      nfail += failed
      if has_shared(model)
        value,failed,_ = coefficient_step!(model,work,shared_history,value,:shared,mode,lambda,nchunks,stats,kernel)
        nfail += failed
      end
    else
      value,failed,accepted_derivatives = coefficient_step!(
        model,work,history,value,:joint,mode,lambda,nchunks,stats,kernel;
        cached_derivatives,retain_diagonal)
      nfail += failed
    end
    if update_phi
      if isnothing(stats)
        update_dispersion!(model,nchunks)
      else
        stats.dispersion_seconds += @elapsed update_dispersion!(model,nchunks)
      end
      value = coefficient_objective!(model,work,kernel,lambda,nchunks,stats; predictors=false)
      accepted_derivatives = nothing
    elseif optimizer === :mm
      value = measured_objective(model,lambda,nchunks,stats)
    end
    @assert is_approx_decrease(value,previous,sqrt(eps()))
    cached_derivatives = retain_diagonal ? accepted_derivatives : nothing
    if isnothing(accepted_derivatives)
      g,_ = measured_derivatives(model,work,lambda,:joint,:none,stats; kernel)
    else
      g = first(accepted_derivatives)
    end
    gradient = max(norm(g,Inf),abs(coefficient_scale_score(model)))
    iter += 1
    isnothing(checkpoint) || checkpoint(iter,model,work)
  end
  if kernel !== Val(:generic)
    for v in eachvertex(model)
      update_cache_gamma!(model.caches.gamma, v, model.vertex)
    end
  end
  converged = gradient <= tol
  model = Accessors.@set model.state = FittedState(true,converged,lambda,nfail,NaN)
  return (;model,iterations=iter,objective=value,gradient,converged,stats,failures=nfail)
end


function fit_optional_coefficients!(model, fixed_smoothing, opt, maxiter, tol, nchunks;
                                    optimizer, update, evaluator, preconditioner)
  seed_dispersion!(model,nchunks)
  if get_family(model) isa ALD
    xi = isnothing(fixed_smoothing) ? opt.smooth_min*param_dispersion(model) : fixed_smoothing
    isfinite(xi) && xi > 0 || throw(ArgumentError("fixed_smoothing must be finite and positive for ALD"))
    model.caches.xi[] = xi
  end
  result = fit_coefficient_options!(model,opt,maxiter,tol,nchunks; optimizer,update,evaluator,preconditioner)
  return result.iterations,result.model,eval_negloglik(result.model;nchunks)
end
