using JET
using LandscapeConnectivity
using Test

@testset "JET static analysis" begin
    JET.test_package(LandscapeConnectivity; target_modules = (LandscapeConnectivity,), toplevel_logger = nothing)
end
