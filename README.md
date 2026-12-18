# SpatialRegression

[![Build Status](https://github.com/alanderos91/SpatialRegression.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/alanderos91/SpatialRegression.jl/actions/workflows/CI.yml?query=branch%3Amain)

## Spatial logistic and quantile regression

From the repository root, start Julia with `julia --project=.` and run
`using Pkg; Pkg.instantiate()` to install the project dependencies.

A spatial fit takes a response vector `y`, a design matrix `X` with one
row per observation, a coordinate matrix `S` with one column per observation,
and a triangulation that covers the coordinates. Coefficients for columns
of `X` vary across vertices. Pass a separate matrix as `XN` for coefficients
shared across the domain. Omit `XN` if every coefficient varies by vertex.

### Optimizer configurations

| Configuration | `optimizer` | `update` | `preconditioner` |
| --- | --- | --- | --- |
| Original MM | `:mm` | — | — |
| Joint L-BFGS with MM Jacobi | `:lbfgs` | `:joint` | `:jacobi_mm` |
| Joint L-BFGS with empirical Fisher Jacobi | `:lbfgs` | `:joint` | `:jacobi_empirical_fisher` |
| Block L-BFGS with MM Jacobi | `:lbfgs` | `:block` | `:jacobi_mm` |
| Block L-BFGS with empirical Fisher Jacobi | `:lbfgs` | `:block` | `:jacobi_empirical_fisher` |

Joint L-BFGS updates the vertex and shared coefficients together with one
line search. Block L-BFGS updates the two coefficient groups in separate
steps when shared coefficients are present.

### Fit both models with all five configurations

Both models use the same [sample of 2023 EPA PM₂.₅ site-days](examples/us-pm25-site-days.csv)
from the contiguous United States and Washington, DC. The site intercept varies across
the mesh. Annual sine and cosine terms and a weekend indicator are shared across it.
Logistic regression models the probability that daily PM₂.₅ exceeds the sample's
75th percentile. Quantile regression models the concentration directly.

The input comes from [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html),
file `daily_88101_2023.zip`. The sample keeps site-days with at least 75% observation
completeness and chooses up to six monitors per state or district, with one day per
quarter from each selected monitor. The included coordinates use NAD83 / Conus Albers
(1 unit = 1,000 km). The code locates the sample in the loaded package.

```julia
import SpatialRegression as SR
import DelaunayTriangulation as DT
using Dates: Date, dayofweek, dayofyear
using DelimitedFiles: readdlm
using Random: MersenneTwister
using Statistics: quantile

sample_path = joinpath(pkgdir(SR), "examples", "us-pm25-site-days.csv")
data = readdlm(sample_path, ',', Any; skipstart = 1)
dates = Date.(string.(data[:, 2]))
S = permutedims(Float64.(data[:, 3:4]))
y_continuous = Float64.(data[:, 5])
threshold = quantile(y_continuous, 0.75)
y_logistic = Float64.(y_continuous .> threshold)

angle = 2π .* (dayofyear.(dates) .- 1) ./ 365
X = ones(length(dates), 1)
Z = hcat(sin.(angle), cos.(angle), Float64.(dayofweek.(dates) .>= 6))

boundary = [(-2.40, 0.20), (2.31, 0.20), (2.31, 3.22), (-2.40, 3.22)]
sites = unique(collect(Tuple.(eachcol(S))))
sizing = SR.AdaptiveRefinement.build_constraint(stack(sites); lb = 0.10, scaling = 7.0)
mesh = SR.AdaptiveRefinement.build_mesh(;
    data = boundary,
    sizing,
    inner = (; min_angle = 25.0, max_area = 0.40, rng = MersenneTwister(456)),
    rng = MersenneTwister(456),
)

configurations = (
    ("MM", (; optimizer = :mm)),
    ("Joint L-BFGS / MM Jacobi",
        (; optimizer = :lbfgs, update = :joint, preconditioner = :jacobi_mm)),
    ("Joint L-BFGS / empirical Fisher Jacobi",
        (; optimizer = :lbfgs, update = :joint, preconditioner = :jacobi_empirical_fisher)),
    ("Block L-BFGS / MM Jacobi",
        (; optimizer = :lbfgs, update = :block, preconditioner = :jacobi_mm)),
    ("Block L-BFGS / empirical Fisher Jacobi",
        (; optimizer = :lbfgs, update = :block, preconditioner = :jacobi_empirical_fisher)),
)

settings = (; XN = Z, lambda = 1.0, penalty = SR.L2Squared(),
    tol = 0.01, maxiter = 2000)

tau = 0.9  # Change to 0.5 for the median.
results = map(configurations) do (name, solver)
    logistic = SR.fitmodel(SR.VertexGLM, y_logistic, X, S, mesh;
        family = SR.Binomial(), link = SR.LogitLink(), settings..., solver...)

    smoothing = solver.optimizer === :lbfgs ? (; fixed_smoothing = 0.2) : (;)
    qreg = SR.fitqreg(SR.VertexGLM, y_continuous, X, S, mesh;
        quantile = tau, settings..., solver..., smoothing...)

    fitted_probability = SR.predict(logistic.model, X, S; XN = Z)
    println((; configuration = name,
        logistic = (; logistic.iterations, logistic.negloglik, logistic.converged),
        quantile = (; tau, qreg.iterations, qreg.negloglik, qreg.converged),
        first_fitted_probability = first(fitted_probability)))
    return (; name, logistic, qreg)
end
```

`fitqreg(...; quantile = tau)` is shorthand for `fitmodel` with
`family = SR.ALD(tau)` and `link = SR.IdentityLink()`. For a fitted
quantile, invert the CDF of the distribution returned by
`SR.assemble_mixture` at the desired probability. `SR.predict` returns
the mixture mean by default.

### Example results

![U.S. monitoring sites, adaptive triangulation, logistic probability, and PM₂.₅ 90th percentile](docs/adaptive-example.png)

All five configurations use the same 1,160 site-days from 290 monitors
and the same 49-vertex, 79-triangle mesh. The logistic response indicates
a daily concentration above **10.10625 µg/m³**, the sample's 75th percentile.
The two surfaces show Joint L-BFGS with empirical Fisher Jacobi, with the
calendar predictors set to April 3, 2023. State boundaries are from the
[U.S. Census Bureau's 2023 cartographic boundary files](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2023.html).

One run with Julia 1.12.4 and four threads produced the results below.
All ten fits converged. The reported negative log-likelihood excludes the
spatial penalty.

| Configuration | Logistic iterations | Logistic negative log-likelihood | Quantile iterations (τ = 0.9) | ALD negative log-likelihood |
| --- | ---: | ---: | ---: | ---: |
| Original MM | 6 | 617.6378 | 81 | 4455.0161 |
| Joint L-BFGS with MM Jacobi | 13 | 616.8640 | 39 | 4443.4719 |
| Joint L-BFGS with empirical Fisher Jacobi | 11 | 616.8568 | 31 | 4443.4578 |
| Block L-BFGS with MM Jacobi | 13 | 616.8640 | 36 | 4443.4669 |
| Block L-BFGS with empirical Fisher Jacobi | 11 | 616.8563 | 31 | 4443.4904 |

MM and L-BFGS use different stopping criteria in this example. For ALD
they also use different smoothing schedules. The iteration counts show
the behavior of these settings on the sample.

### Fitting options

| Keyword | Choices and defaults |
| --- | --- |
| `optimizer` | `:mm` (default), `:lbfgs`. |
| `update` | `:joint` (default), `:block`. Used by L-BFGS. |
| `evaluator` | `:auto` (default) selects a specialized L-BFGS evaluator when available and otherwise uses the generic one. `:generic` forces generic evaluation. `:specialized` requires a matching family and link. |
| `preconditioner` | `:jacobi_empirical_fisher` (default), `:jacobi_mm`, `:jacobi_expected_fisher`. Expected Fisher is available for binary logistic models, including single-trial Binomial. |
| `fixed_smoothing` | A positive absolute Moreau smoothing level for ALD. With `nothing` (default), original MM uses its continuation schedule and L-BFGS uses a fixed level derived from the initial scale. |
| `smooth_max`, `smooth_min`, `smooth_itr`, `smooth_rtol` | ALD smoothing settings. Defaults are `10.0`, `0.1`, `20`, and `0.1`, respectively. For L-BFGS with no explicit fixed level, the level is `smooth_min` times the initial ALD scale. |
| `penalty`, `lambda` | Spatial penalty and its strength. The defaults are `SR.L2Squared()` and `1.0`. Use `SR.L1Approx(epsilon)` for smooth L1 regularization. |
| `tol`, `maxiter` | Convergence tolerance and iteration limit. Defaults are `1e-3` and `100`. |
| `nchunks` | Work chunks, defaulting to `Threads.nthreads()`. |

With the default MM path, `tol` bounds the largest predicted decrease from
an update. L-BFGS uses the infinity norm of the penalized objective's
coefficient gradient, with the dispersion score also checked for Gaussian
and ALD fits. To compare MM and L-BFGS for ALD under the same gradient
criterion and smoothing level, pass the same positive `fixed_smoothing`
to both. The example above keeps MM on its original stopping rule and
smoothing schedule.

### Inference for fitted models

`SR.inference(model)` uses `method=:dml` by default. DML supports shared
coefficients in binary logistic and identity-link asymmetric Laplace (ALD)
mixtures. Use `method=:bootstrap` for parametric
bootstrap intervals, including vertex coefficients and dispersion when present.
Both methods reuse the observations, mesh and spatial penalty in the fitted model.
The original `SR.bootstrap` API remains available.

```julia
pilot = results[2].logistic.model
options = (; optimizer=:lbfgs, update=:joint, preconditioner=:jacobi_mm,
           tol=0.01, maxiter=2000, backtrack=15)
ci = SR.inference(pilot; folds=5, rng=MersenneTwister(5803),
    options, alpha=0.05, ridge=1e-4, keep=true)
display(hcat(ci.full_estimate, ci.beta_N.estimate, ci.beta_N.se, ci.beta_N.lb, ci.beta_N.ub))
display(ci.diagnostics)

# Check projection sensitivity without refitting the five models.
alternative = SR.inference(pilot; method=:dml, folds=ci.fold_ids,
    fold_coefficients=ci.fold_coefficients, ridge=0.1)
```

The DML columns are the full-sample estimate, cross-fitted one-step estimate,
standard error and marginal 95% confidence limits. The projection uses sparse
Cholesky on the summed local Fisher information. Its diagonal shift `ridge`
(default `0.1`) is separate from the spatial penalty `lambda`. Inspect
`imbalance` in each fold for sensitivity to this shift. These intervals assume
independent observations, a fixed mesh and tuning parameters, and negligible
regularization and one-step errors. Repeated measurements at a site may be
dependent, so this example illustrates the API only.

For an ALD model fitted with shared predictors, pass the same smoothing level
and optimizer settings used in the full fit. Varying the number of inference
folds leaves the selected penalty unchanged.

```julia
qfit = results[2].qreg
for k in (5, 10)
    qci = SR.inference(qfit.model; folds=k, rng=MersenneTwister(5803),
        options=(; options..., fixed_smoothing=0.2))
    display(qci.beta_N)
end
```

ALD inference uses exact mixture scores for shared regression coefficients,
projects out vertex coefficients and log scale, and estimates information
by empirical score outer products. This requires a correctly specified ALD
model and negligible smoothing bias. It does not provide DML intervals for
the scale or for the predicted quantile curve.

To switch to bootstrap inference on the same fit, use the same shared
coefficient fields in the column order of `Z`.

```julia
boot = SR.inference(pilot; method=:bootstrap, options, replicates=100,
    undersmooth=0.1, alpha=0.05, rng=MersenneTwister(5803))
display(hcat(boot.beta_N.estimate, boot.beta_N.lb, boot.beta_N.ub))
```
