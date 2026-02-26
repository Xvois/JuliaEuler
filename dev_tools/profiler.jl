using Profile
using Serialization
using Dates
import Base.Filesystem: mkpath

OUTDIR = get(ENV, "MEASURE_DIR", "measurements")
mkpath(OUTDIR)

# Include the main simulation (does not auto-run when included)
include(joinpath(@__DIR__, "..", "main.jl"))

function run_profile(sim_steps::Int=200)
    ts = Dates.format(now(), "yyyymmdd-HHMMSS")
    simfile = joinpath(OUTDIR, "sim_$(ts).h5")
    profile_txt = joinpath(OUTDIR, "profile_$(ts).txt")
    profile_bin = joinpath(OUTDIR, "profile_$(ts).bin")
    flame_svg = joinpath(OUTDIR, "flame_$(ts).svg")

    println("Profiling simulation for $(sim_steps) steps; simulation output: $(simfile)")

    Profile.clear()

    # Run the simulation under sampling profiler
    Profile.@profile begin
        simulate_euler_with_output(fields, infinitesimals, sim_steps; output_dt=output_dt, filename=simfile, precision=Float32, domain=(L=L, N=N))
    end

    # Dump a human-readable profile
    open(profile_txt, "w") do io
        Profile.print(io)
    end
    println("Wrote profile text: $(profile_txt)")

    # Serialize raw profile data for further analysis
    open(profile_bin, "w") do io
        serialize(io, Profile.fetch())
    end
    println("Wrote raw profile: $(profile_bin)")

    # Try to make a flamegraph if FlameGraphs is available
    try
        @eval begin
            using FlameGraphs
            svg = FlameGraphs.flamegraph(Profile.fetch())
            open("$flame_svg", "w") do io
                write(io, svg)
            end
            println("Wrote flamegraph: $(flame_svg)")
        end
    catch e
        @warn "Flamegraph generation failed or FlameGraphs.jl not installed: $(e)"
    end
end

# Main entry so CLI args are parsed in local scope and avoid soft-scope warnings
function main(argv)
    local sim_steps = try parse(Int, get(ENV, "SIM_STEPS", "200")) catch; 200 end
    if length(argv) >= 1
        try sim_steps = parse(Int, argv[1]) catch end
    end
    println("Using sim_steps = ", sim_steps, " (ARGS=", join(argv, ","), ")")
    run_profile(sim_steps)
end

main(ARGS)
