module Measurements

using Profile
using Dates
import Base.Filesystem: mkpath

export instrument_all, write_snapshot

function _wrap_with_profile(fname::Symbol)
    orig_sym = Symbol("__orig_", fname)
    if !isdefined(Main, orig_sym)
        # Save original
        @eval Main.$(orig_sym) = Main.$(fname)
        # Replace with a wrapper that profiles the call
        @eval Main.$(fname) = function(args...; kwargs...)
            Profile.@profile return Main.$(orig_sym)(args...; kwargs...)
        end
        @info "Instrumented function: $(fname)"
    else
        @info "Already instrumented: $(fname)"
    end
end

function instrument_all()
    mkpath("measurements")
    # Instrument the heavy-hitters only
    for fn in (:inplace_intermediate!, :resolve_pressure!, :correct_velocity!, :init_central_vortex!, :interpolate_to_cell_centers, :compute_vorticity)
        if isdefined(Main, fn)
            _wrap_with_profile(fn)
        else
            @warn "Function $(fn) not found in Main; skipping instrumentation"
        end
    end
    return nothing
end

function write_snapshot(name::AbstractString = "")
    mkpath("measurements")
    ts = Dates.format(now(), "yyyymmdd-HHMMSS")
    fname = joinpath("measurements", "snapshot_$(ts)$(name=="" ? "" : "_$(name)").txt")
    open(fname, "w") do io
        Profile.print(io)
    end
    @info "Wrote profile snapshot to $(fname)"
    return fname
end

end # module
