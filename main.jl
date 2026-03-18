"""
Main file for JuliaEuler project
"""

const N = 75 # Grid size number of cells in each dimension
const L = 10.0f0 # Length of the domain
const T = Float64
const dx,dy,dz = T(L/N), T(L/N), T(L/N) # Grid spacing
const dt_init = T(0.001) # Initial time step used as upper bound
const eta = T(0.01) # Numerical viscosity coefficient
const cfl = T(0.45)
const diff_cfl = T(0.25)
const dt_min = T(1e-6)
const dt_max = T(0.01)
const max_dt_growth = T(1.1)


# We use an offset grid for the velocity fields
u = zeros(T, N+1, N, N) # Velocity field in x-direction
v = zeros(T, N, N+1, N) # Velocity field in y-direction
w = zeros(T, N, N, N+1) # Velocity field in z-direction
p = zeros(T, N, N, N)   # Pressure field
p .= 0.0


include("sim.jl")
include("visualise2d.jl")
include("initial_states/central_vortex.jl")
include("initial_states/abc_flow.jl")


# Default initial condition is central vortex; can be overridden with --init
init_name = "central"

function apply_initial_condition!(name::String, u, v, w)
    if name == "central"
        init_central_vortex!(u, v, w; amp=T(2.0), radius=T(0.5), z_radius=T(1.0))
    elseif name == "abc"
        init_abc_flow!(u, v, w, A=T(0.33), B=T(0.66), C=T(1.0))
    else
        error("Unknown initial condition: $(name). Supported: central, abc")
    end
end

apply_initial_condition!(init_name, u, v, w)
damp_boundaries!(u, v, w) # Remove high-frequency noise at boundaries that can cause early instability        


function simulate_euler_with_output(fields, infinitesimals, num_steps; 
                                    output_dt=0.05, filename="simulation.h5", precision::DataType=Float32,
                                    domain=(L=L, N=N))
    u, v, w, p = fields.u, fields.v, fields.w, fields.p
    dx, dy, dz, dt_init, eta, cfl, diff_cfl, dt_min, dt_max, max_dt_growth =
        infinitesimals.dx, infinitesimals.dy, infinitesimals.dz,
        infinitesimals.dt_init, infinitesimals.eta,
        infinitesimals.cfl, infinitesimals.diff_cfl, infinitesimals.dt_min, infinitesimals.dt_max,
        infinitesimals.max_dt_growth
    # Validate precision type HDF5 only supports Float32 and Float64
    if !(precision in [Float32, Float64])
        @warn "HDF5 only supports Float32 and Float64 Using Float32 instead"
        precision = Float32
    end

    h5open(filename, "w") do file
        # Write metadata once at the root
        meta = create_group(file, "metadata")
        meta["L"] = domain.L
        meta["N"] = domain.N
        meta["dx"] = dx
        meta["dy"] = dy
        meta["dz"] = dz
        meta["dtinit"] = dt_init
        meta["cfl"] = cfl
        meta["diffcfl"] = diff_cfl
        meta["dtmin"] = dt_min
        meta["dtmax"] = dt_max
        meta["maxdtgrowth"] = max_dt_growth
        meta["eta"] = eta
        meta["precision"] = string(precision)
        meta["outputdt"] = output_dt

        # Create datasets for each timestep
        t = zero(dt_init)
        dt_prev = dt_init
        next_output_time = output_dt
        for step in 1:num_steps
            dt = compute_dt(u, v, w, dx, dy, dz; cfl=cfl, dt_min=dt_min, dt_max=dt_max,
                            eta=eta, diff_cfl=diff_cfl, dt_prev=dt_prev, max_growth=max_dt_growth)
            t += dt  # Current simulation time
            inplace_intermediate!(u, v, w, dt, dx, dy, dz, eta)
            resolve_pressure!(u, v, w, p, dx, dy, dz, dt)
            correct_velocity!(u, v, w, p, dx, dy, dz, dt)
            dt_prev = dt

            if (any(isnan.(u)) || any(isnan.(v)) || any(isnan.(w)) || any(isnan.(p)))
                @error "NaN detected at step $(step), time $(t). Stopping simulation"
                break
            end
            
            # Write every fixed physical time interval convert to specified precision to save space
            if t + 10 * eps(t) >= next_output_time
                grp = create_group(file, "step$(step)")
                grp["u"] = precision.(u)
                grp["v"] = precision.(v)
                grp["w"] = precision.(w)
                grp["p"] = precision.(p)
                grp["time"] = t
                grp["dt"] = dt
                println("Wrote step $(step)")
                next_output_time += output_dt
            end
        end
    end
end

# Pack fields/infinitesimals so they can be used by downstream scripts
fields = (u=u, v=v, w=w, p=p)
infinitesimals = (dx=dx, dy=dy, dz=dz, dt_init=dt_init, eta=eta, cfl=cfl, diff_cfl=diff_cfl,
                  dt_min=dt_min, dt_max=dt_max, max_dt_growth=max_dt_growth)


sim_steps = 1000
output_dt = 0.05
outfile = "simulation.h5"

# If the environment variable JULIA_MEASURE is set, instrument heavy functions for profiling.
# This will replace selected functions with wrappers that write profiles to disk on each call.
if get(ENV, "JULIA_MEASURE", "0") == "1"
    include("dev_tools/measurements.jl")
    using .Measurements
    Measurements.instrument_all()
end

function print_usage(io=stderr)
    println(io, "Usage:")
    println(io, "  julia main.jl --sim           # run simulation (writes $(outfile))")
    println(io, "  julia main.jl --vis2d         # create an animation from all saved timesteps in $(outfile)")
    println(io, "  julia main.jl --vis3d         # show 3D visualization of $(outfile)")
    println(io)
    println(io, "Options:")
    println(io, "  --help, -h       Show this message")
    println(io, "  --file <path>    Use an alternate HDF5 file (default: $(outfile))")
    println(io, "  --step <n>       For --vis2d, start animation at the nth saved timestep (default 1)")
    println(io, "  --init <name>    Choose initial condition: central (default) or abc")
    println(io, "  --field <name>   For --vis2d, choose scalar field: pressure (default) or velocity")
end

function parse_args(args)
    mode = nothing
    file = outfile
    step = 1
    init_name = "central"
    field_name = "pressure"
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--sim", "--vis2d", "--vis3d")
            if mode !== nothing
                error("Only one of --sim, --vis2d, --vis3d may be specified")
            end
            mode = arg == "--sim" ? :sim : arg == "--vis2d" ? :vis2d : :vis3d
        elseif arg in ("--help", "-h")
            print_usage(stdout)
            exit(0)
        elseif arg == "--file"
            i += 1
            if i > length(args)
                error("--file requires a path argument")
            end
            file = args[i]
        elseif startswith(arg, "--file=")
            file = split(arg, "=", limit=2)[2]
        elseif arg == "--step"
            i += 1
            if i > length(args)
                error("--step requires an integer argument")
            end
            step = parse(Int, args[i])
        elseif startswith(arg, "--step=")
            step = parse(Int, split(arg, "=", limit=2)[2])
        elseif arg == "--init"
            i += 1
            if i > length(args)
                error("--init requires a name argument")
            end
            init_name = args[i]
        elseif startswith(arg, "--init=")
            init_name = split(arg, "=", limit=2)[2]
        elseif arg == "--field"
            i += 1
            if i > length(args)
                error("--field requires a name argument")
            end
            field_name = args[i]
        elseif startswith(arg, "--field=")
            field_name = split(arg, "=", limit=2)[2]
        else
            error("Unrecognized argument: $arg")
        end
        i += 1
    end

    if mode === nothing
        print_usage(stderr)
        exit(1)
    end

    return mode, file, step, init_name, field_name
end

# Run simulation or visualization only when this file is executed as the main program; this prevents automatic
# execution when `main.jl` is included from other scripts (e.g., benchmarking or tests).
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    mode, h5file, step, init_name, field_name = parse_args(ARGS)
    field = Symbol(lowercase(field_name))

    # Ensure the requested initial condition is actually used for simulation runs.
    apply_initial_condition!(lowercase(init_name), u, v, w)

    if mode == :sim
        simulate_euler_with_output(fields, infinitesimals, sim_steps;
                                   output_dt=output_dt, filename=h5file, precision=Float32, domain=(L=L, N=N))
    elseif mode == :vis2d
        steps = list_hdf5_steps(h5file)
        if isempty(steps)
            error("No timesteps found in $(h5file)")
        end
        # Treat --step as a 1-based index into available saved timesteps
        start_index = clamp(step, 1, length(steps))
        println("Animating 2D $(field) from $(h5file) starting at step index $(start_index)/$(length(steps))")
        animate_hdf5_pressure(h5file; start_index=start_index, field=field)
    elseif mode == :vis3d
        println("Visualising 3D from $(h5file)")
        include("visualise3d.jl")
        create_interactive_viewer(h5file)
    end
end
