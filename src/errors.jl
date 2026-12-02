# Typed exception hierarchy: domain errors raise concrete subtypes of
# `ConnectivityError`; invalid arguments raise `ArgumentError`; never call bare `error(...)`.

"""
    ConnectivityError <: Exception

Abstract root exception type for domain errors raised by `LandscapeConnectivity.jl`.
"""
abstract type ConnectivityError <: Exception end

"""
    ResistanceDomainError(field::Symbol, value, message::AbstractString)

Raised when a resistance surface, suitability grid, spatial extent, or coordinate query
violates domain invariants (for example non-positive resistance, non-finite coordinates, or
out-of-bounds cell indices).
"""
struct ResistanceDomainError <: ConnectivityError
    field::Symbol
    value::Any
    message::String
    function ResistanceDomainError(field::Symbol, value, message::AbstractString)
        return new(field, value, String(message))
    end
end

function Base.showerror(io::IO, e::ResistanceDomainError)
    print(io, "ResistanceDomainError(", e.field, "): ", e.message)
    return nothing
end

"""
    GraphTopologyError(message::AbstractString)

Raised when a conductance graph, open resistor network, habitat network, or river DAG
violates topological invariants (for example cyclic river networks, invalid outlet reach,
asymmetric conductance matrices, or mismatched gluing ports).
"""
struct GraphTopologyError <: ConnectivityError
    message::String
    GraphTopologyError(message::AbstractString) = new(String(message))
end

function Base.showerror(io::IO, e::GraphTopologyError)
    print(io, "GraphTopologyError: ", e.message)
    return nothing
end

"""
    MovementModelError(message::AbstractString)

Raised when a step-selection dataset, conditional logistic fit, or movement simulation
violates model invariants (for example strata without exactly one used step, singular Fisher
information, or starting inside an impassable barrier).
"""
struct MovementModelError <: ConnectivityError
    message::String
    MovementModelError(message::AbstractString) = new(String(message))
end

function Base.showerror(io::IO, e::MovementModelError)
    print(io, "MovementModelError: ", e.message)
    return nothing
end

"""
    MissingConnectivityExtensionError(fn::Symbol, pkg::Symbol)

Raised when a weak-dependency extension entry point (`fn`) is called before its optional
companion package (`pkg`) has been loaded via `using`.
"""
struct MissingConnectivityExtensionError <: ConnectivityError
    fn::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, e::MissingConnectivityExtensionError)
    print(
        io, "MissingConnectivityExtensionError: `", e.fn, "` requires optional package `",
        e.pkg, "`; run `using ", e.pkg, "` first."
    )
    return nothing
end
