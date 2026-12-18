import SpatialRegression as SR
import DelaunayTriangulation as DT
using Random: MersenneTwister, randn
using LinearAlgebra: I, diag

@testset "Shared logistic coefficients" begin
  rng = MersenneTwister(4321)
  mesh = DT.triangulate([(0.,0.), (1.,0.), (1.,1.), (0.,1.), (0.45,0.6)]; rng)
  n = 900
  S = rand(rng,2,n)
  X = hcat(ones(n), randn(rng,n))
  Z = randn(rng,n,2)
  eta = S[1,:] + X[:,2]*0.4 + Z*[0.6,-0.3]
  y = Float64.(rand(rng,n) .< 1 ./ (1 .+ exp.(-eta)))
  options = (; optimizer=:lbfgs, preconditioner=:jacobi_mm, tol=1e-4,
             nchunks=1, maxiter=500, backtrack=15)
  fit = SR.fitmodel(SR.VertexGLM,y,X,S,mesh; family=SR.Binomial(),
    link=SR.LogitLink(), XN=Z, penalty=SR.L2Squared(), lambda=1.0, options...)
  model = fit.model
  original = SR.param_shared_coeff(model)
  @test_throws ArgumentError SR.inference(model; method=:unknown)
  @test_throws ArgumentError SR.inference(model; method=:bootstrap, replicates=0)
  bootopts = (; replicates=4, undersmooth=0.3, keep=true, alpha=0.1)
  boot = SR.inference(model; method=:bootstrap, options, rng=MersenneTwister(91), bootopts...)
  direct = SR.bootstrap(model, y, X, S, options; XN=Z, rng=MersenneTwister(91), bootopts...)
  @test boot.method === :bootstrap
  @test boot.beta_N.estimate == original
  @test boot.beta_N.data ≈ direct.beta_N.data
  @test boot.beta.data ≈ direct.beta.data
  @test boot.beta_N.lb ≈ direct.beta_N.lb
  @test boot.beta_N.ub ≈ direct.beta_N.ub
  @test boot.lambda == direct.lambda
  result = SR.inference(model; folds=3, rng, options, keep=true)
  @test result.method === :dml
  @test result.beta_N.estimate == result.estimate
  @test result.beta_N.lb == result.lb && result.beta_N.ub == result.ub
  @test result.full_estimate == original == SR.param_shared_coeff(model)
  @test length(result.estimate) == 2
  @test all(result.lb .< result.estimate .< result.ub)
  @test sum(d.nvalid for d in result.diagnostics) == n
  ids, fits = result.fold_ids, result.fold_coefficients
  cached = SR.inference(model; method=:dml, folds=ids, fold_coefficients=fits, alpha=0.1)
  @test cached.estimate ≈ result.estimate
  @test cached.covariance ≈ result.covariance
  @test all(cached.ub .< result.ub)
  @test isnothing(cached.fold_coefficients)

  # Independent dense reference: differentiate the mixture probabilities
  # and solve all local projection equations simultaneously.
  J, meat, rhs = zeros(2,2), zeros(2,2), zeros(2)
  for (k, c) in enumerate(fits)
    U, V, e = zeros(n,length(c.B)), zeros(n,2), zeros(n)
    for t in model.triobs, (r,i) in enumerate(t.idx)
      q = 1 ./ (1 .+ exp.(-(c.B[:,collect(t.triangle)]' * X[i,:] .+ Z[i,:]'*c.gamma)))
      prob = t.A[:,r]'*q
      h = sqrt(prob*(1-prob))
      e[i] = (y[i]-prob)/h
      w = t.A[:,r] .* q .* (1 .- q) ./ h
      for (a,v) in enumerate(t.triangle)
        U[i,2v-1:2v] .= X[i,:]*w[a]
      end
      V[i,:] .= Z[i,:]*sum(w)
    end
    tr, te = ids .!= k, ids .== k
    P = (U[tr,:]'*U[tr,:]+0.1I) \ (U[tr,:]'*V[tr,:])
    R = V[te,:]-U[te,:]*P
    Jk = R'*V[te,:]
    J .+= Jk
    rhs .+= Jk*c.gamma+R'*e[te]
    scores = R .* e[te]
    meat .+= scores'*scores
  end
  @test result.estimate ≈ J \ rhs
  @test result.covariance ≈ (J \ meat)/J'
  @test result.se ≈ sqrt.(diag(result.covariance))
  @test_throws ArgumentError SR.inference(model; folds=ids, fold_coefficients=reverse(fits))
  @test_throws ArgumentError SR.inference(model; options=(;lambda=0.2))
  @test_throws ArgumentError SR.inference(model; folds=1)
  @test_throws ArgumentError SR.inference(model; folds=fill(2,n))
  @test_throws ArgumentError SR.inference(model; ridge=-1)
  @test_throws ArgumentError SR.inference(model; fold_coefficients=fits)
  @test_throws DimensionMismatch SR.inference(model; folds=ids, fold_coefficients=fits[1:2])
end

@testset "Shared ALD coefficients" begin
  rng = MersenneTwister(1903)
  tri = DT.triangulate([(0.,0.), (1.,0.), (1.,1.), (0.,1.), (0.5,0.6)]; rng)
  n = 900
  S, X, Z = rand(rng,2,n), ones(n,1), randn(rng,n,2)
  y = S[1,:] + Z*[0.5,-0.25] + randn(rng,n)
  options = (; optimizer=:lbfgs, preconditioner=:jacobi_mm, tol=0.01, nchunks=1,
             fixed_smoothing=0.05, maxiter=1000, backtrack=20)
  for tau in (0.5,0.9)
    model = SR.fitqreg(SR.VertexGLM,y,X,S,tri; quantile=tau, XN=Z, lambda=1., options...).model
    B, g, sigma = SR.param_vertex_coeff(model), SR.param_shared_coeff(model), SR.param_dispersion(model)
    t = first(filter(t->!isempty(t.idx),model.triobs))
    cols, U, V, _ = SR._ald_scores(t, [1], B, g, tau, sigma)
    theta = [vec(B); log(sigma); g]
    function loglik(x)
      log(sum(t.A[k,1]*SR.Distributions.pdf(SR.ALD(x[v]+sum(t.XN[1,:].*x[end-1:end]),
          exp(x[end-2]),tau),t.y[1]) for (k,v) in enumerate(t.triangle)))
    end
    grad = map([cols; length(B)+2; length(B)+3]) do j
      h = zeros(length(theta))
      h[j] = 1e-6
      (loglik(theta+h)-loglik(theta-h))/2e-6
    end
    @test [vec(U); vec(V)] ≈ grad atol=1e-7
    ci = SR.inference(model; options, rng, folds=5, keep=true)
    @test all(ci.lb .< ci.estimate .< ci.ub)
    @test all(c->c.sigma>0,ci.fold_coefficients)
    cached = SR.inference(model; folds=ci.fold_ids,fold_coefficients=ci.fold_coefficients)
    @test cached.estimate ≈ ci.estimate
    @test cached.se ≈ ci.se
  end
end
