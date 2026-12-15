# Family-specific evaluation for the optional coefficient optimizer.
coefficient_kernel(family, link) = Val(:generic)
coefficient_kernel(::Bernoulli, ::LogitLink) = Val(:binary)
# VertexGLM's existing Binomial API represents one trial.
coefficient_kernel(::Binomial, ::LogitLink) = Val(:binary)
coefficient_kernel(::Normal, ::IdentityLink) = Val(:gaussian)
coefficient_kernel(::Poisson, ::LogLink) = Val(:poisson)
coefficient_kernel(::ALD, ::IdentityLink) = Val(:ald)

function coefficient_evaluator(model, evaluator)
  evaluator in (:generic, :specialized, :auto) ||
    throw(ArgumentError("Unsupported coefficient evaluator $evaluator"))
  evaluator === :generic && return Val(:generic)
  kernel = coefficient_kernel(get_family(model), get_link(model))
  evaluator === :specialized && kernel === Val(:generic) &&
    throw(ArgumentError("No specialized kernel for this family and link"))
  return kernel
end

@inline evaluation_constant(kernel, family, phi) = zero(phi)
@inline evaluation_constant(::Val{:gaussian}, family, phi) = -0.5 * log(2π / phi)
@inline evaluation_constant(::Val{:ald}, family, phi) = log(family.τ * (1 - family.τ)) + log(phi)

@inline observation_constant(kernel, y) = zero(y)
@inline observation_constant(::Val{:poisson}, y) = -GLMUtilities.loggamma(y + 1)

@inline component_value(::Val{:binary}, family, link, y, eta, mu, phi, xi) =
  GLMUtilities.loglik(family, link, y, eta, mu, phi, xi)
@inline component_value(::Val{:gaussian}, family, link, y, eta, mu, phi, xi) =
  -0.5 * phi * abs2(y - mu)
@inline component_value(::Val{:poisson}, family, link, y, eta, mu, phi, xi) =
  isfinite(mu) ? y * eta - mu : -Inf
@inline component_value(::Val{:ald}, family, link, y, eta, mu, phi, xi) =
  -phi * moreau_pinball(y - mu, family.τ, xi)

# Reuse cached probabilities for ordinary binary observations. Fall back to
# the original log-domain component values when a predictor is extreme.
@inline function coefficient_mixture(::Val{:binary}, alpha, logs, y, vertices, starts, i)
  if minimum(logs) > -30
    terms = ntuple(Val(3)) do k
      mu = @inbounds vertices[k].mu[starts[k] + i - 1]
      alpha[k] * (isone(y) ? mu : 1 - mu)
    end
    total = sum(terms)
    return log(total), terms, total
  end
  return shifted_coefficient_mixture(alpha, logs)
end
@inline coefficient_mixture(kernel, alpha, logs, y, vertices, starts, i) =
  shifted_coefficient_mixture(alpha, logs)

@inline function shifted_coefficient_mixture(alpha, logs)
  anchor = logs[pivot(alpha, logs)]
  isfinite(anchor) || return anchor, mixture_weights(alpha, logs), 1.0
  terms = map((a, l) -> iszero(a) ? zero(a) : a * exp(l - anchor), alpha, logs)
  total = sum(terms)
  return anchor + log(total), terms, total
end

@inline function store_coefficient_weights!(weights, i, terms, total)
  @inbounds for k in 1:3
    w = terms[k] / total
    weights[k, i] = ifelse(w < eps(), zero(w), w)
  end
end

has_scale_cache(kernel) = false
has_scale_cache(::Union{Val{:gaussian},Val{:ald}}) = true

@inline unscaled_loss(::Val{:gaussian}, family, residual, xi) = -0.5 * abs2(residual)
@inline unscaled_loss(::Val{:ald}, family, residual, xi) = -moreau_pinball(residual, family.τ, xi)

# Leave each vertex's predictors and log densities contiguous in the inner
# loops. A separate short pass over the triangle reduces the three components.
function specialized_triangle!(model, work, kernel, t, family, link, phi, xi, predictors)
  T = model.triobs[t]
  starts = work.first_rows[t]
  vertices = map(j -> model.vertex[j], T.triangle)
  logs = model.caches.logf[T.triangle]
  zwts = model.caches.zwts[T.triangle]
  scaled = has_scale_cache(kernel) && !isempty(work.unscaled_loss)
  if !predictors && scaled
    base = work.unscaled_loss[t]
    @inbounds @simd for j in eachindex(logs, base)
      logs[j] = phi * base[j]
    end
  else
    for (k, vertex) in enumerate(vertices)
      rows = starts[k]:(starts[k] + length(T.y) - 1)
      eta, mu = view(vertex.eta, rows), view(vertex.mu, rows)
      copyto!(eta, view(vertex.offset, rows))
      mul!(eta, T.X, vertex.beta, true, true)
      @inbounds for i in eachindex(T.y)
        mu[i] = meanfun(link, eta[i])
        if scaled
          base = unscaled_loss(kernel, family, T.y[i] - mu[i], xi)
          work.unscaled_loss[t][k, i] = base
          logs[k, i] = phi * base
        else
          logs[k, i] = component_value(kernel, family, link, T.y[i], eta[i], mu[i], phi, xi)
        end
      end
    end
  end

  constant = evaluation_constant(kernel, family, phi)
  value = 0.0
  @inbounds for i in eachindex(T.y)
    y = T.y[i]
    alpha = @get_triple T.A i
    component_logs = @get_triple logs i
    logmass, terms, total = coefficient_mixture(kernel, alpha, component_logs, y, vertices, starts, i)
    normalizer = constant + observation_constant(kernel, y)
    for k in 1:3
      logs[k, i] = component_logs[k] + normalizer
    end
    store_coefficient_weights!(zwts, i, terms, total)
    value -= logmass + normalizer
  end
  return value
end

function specialized_objective!(model, work, kernel, lambda; predictors=true)
  family, link = get_family(model), get_link(model)
  phi, xi = first(model.vertex).dispersion, model.caches.xi[]
  Threads.@threads for chunk in eachindex(work.chunks)
    value = 0.0
    for t in work.chunks[chunk]
      value += specialized_triangle!(model, work, kernel, t, family, link, phi, xi, predictors)
    end
    work.objective[chunk] = value
  end
  return sum(work.objective) + lambda * eval_penalty(model.penalty, model.vertex)
end

# v_j / sqrt(p(1-p)) from the two normalized hypothetical response weights.
@inline function binary_expected_scores(T, i, vertices, starts)
  eta = map((j, firstrow) -> vertices[j].eta[firstrow + i - 1], T.triangle, starts)
  yes = map(GLMUtilities.loglogistic, eta)
  no = map(GLMUtilities.log1mlogistic, eta)
  alpha = @get_triple T.A i
  wy, wn = mixture_weights(alpha, yes), mixture_weights(alpha, no)
  return ntuple(k -> sqrt(wy[k] * wn[k]) * exp((yes[k] + no[k]) / 2), Val(3))
end

@inline coefficient_pair(kernel, family, link, y, eta, mu, xi, need_mm) =
  irls_pair(family, link, y, eta, mu, xi)
@inline coefficient_pair(::Val{:binary}, family, link, y, eta, mu, xi, need_mm) =
  (need_mm ? mu * (1 - mu) : zero(mu), y - mu)
@inline coefficient_pair(::Val{:gaussian}, family, link, y, eta, mu, xi, need_mm) =
  (need_mm ? one(mu) : zero(mu), y - mu)
@inline coefficient_pair(::Val{:poisson}, family, link, y, eta, mu, xi, need_mm) =
  (need_mm ? mu : zero(mu), y - mu)

@inline function coefficient_pair(::Val{:ald}, family, link, y, eta, mu, xi, need_mm)
  r, tau = y - mu, family.τ
  score = clamp(r / xi, tau - 1, tau)
  return need_mm ? ald_majorizer_weight(r, tau, xi) : zero(mu), score
end
