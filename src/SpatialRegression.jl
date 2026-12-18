module SpatialRegression

using LinearAlgebra
using SparseArrays: sparse
using Statistics
using StaticArrays
using ForwardDiff
using DelaunayTriangulation
using OhMyThreads: @localize, @tasks, @set, tmap, tforeach, ChannelLike
using ChunkSplitters
using MLUtils
using Random: AbstractRNG, default_rng, randperm

import Distributions
import Accessors

# Imports for writing custom chunkable iterators
import Base:
  iterate, length, eltype,
  firstindex, lastindex,
  view, show

import ChunkSplitters: is_chunkable

# Isolate Distributions + GLM code in separate module.
# Any required imports are handled in the module and available here.
include("GLMUtilities.jl")
using .GLMUtilities
import .GLMUtilities: needs_dispersion
include("utilities.jl")

# Export adaptive refinement tools
include("AdaptiveRefinement.jl")
import .AdaptiveRefinement
export AdaptiveRefinement

abstract type AbstractVertexModel end
abstract type AbstractPenalty end
abstract type AbstractSpatialModel end
include("TriangleObs.jl")
include("SpatialVertexModel.jl")
include("VertexGLM.jl")
include("VertexQREG.jl")
include("parameters.jl")
export TriangleObs,
  VertexGLM,
  SpatialVertexModel
export param_dispersion,
  param_vertex_coeff,
  param_shared_coeff,
  param_lambda,
  param_all,
  set_param_dispersion!,
  set_param_vertex_coeff!,
  set_param_shared_coeff!,
  vertex_locations,
  vertex_ids,
  vertex_nobs,
  get_family,
  get_link

include("penalty.jl")
include("CoefficientEvaluation.jl")
include("CoefficientLBFGS.jl")
export L2Squared, L1Approx

include("cv.jl")
include("bootstrap.jl")
include("inference.jl")
export inference
include("plotting.jl")

end
