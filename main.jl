"""
Main file for JuliaEuler project
"""

# Grid size, backend and precision are read from the command line before anything is allocated
function early_option(name::String, default::String)
    for (i, arg) in enumerate(ARGS)
        arg == name && i < length(ARGS) && return ARGS[i+1]
        startswith(arg, name * "=") && return String(split(arg, "=", limit=2)[2])
    end
    return default
end

const N = parse(Int, early_option("--n", "75")) # Grid size number of cells in each dimension
const L = 10.0f0 # Length of the domain
const T = early_option("--precision", "Float64") == "Float32" ? Float32 : Float64
const BACKEND = lowercase(early_option("--backend", "cpu"))

# The GPU path needs CUDA.jl; the solver kernels are the same on both backends
if BACKEND == "gpu"
    using CUDA
    CUDA.functional() || error("--backend gpu was asked for but CUDA is not usable here")
end
to_backend(a) = BACKEND == "gpu" ? CuArray(a) : a
const dx,dy,dz = T(L/N), T(L/N), T(L/N) # Grid spacing
const dt_init = T(0.001) # Initial time step used as upper bound
const eta = T(parse(Float64, early_option("--eta", "0.01"))) # Numerical viscosity coefficient
const PRESSURE_ITERS = parse(Int, early_option("--pressure-iters", "1000"))
const PRESSURE_TOL = parse(Float64, early_option("--pressure-tol", "1e-6"))
# euler: forward Euler with central advection (sim.jl); rk3: three-stage Runge-Kutta with
# third-order upwind advection and, on the GPU, an exact pressure solve (sim_rk3.jl)
const SCHEME = lowercase(early_option("--scheme", "euler"))
SCHEME in ("euler", "rk3") || error("--scheme must be euler or rk3")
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
include("sim_rk3.jl")
BACKEND == "gpu" && include("pressure_dct.jl")
include("initial_states/central_vortex.jl")
include("initial_states/abc_flow.jl")
include("initial_states/taylor_green.jl")
include("initial_states/vortex_rings.jl")


# Default initial condition is central vortex; can be overridden with --init
init_name = "central"

function apply_initial_condition!(name::String, u, v, w)
    if name == "central"
        init_central_vortex!(u, v, w; amp=T(2.0), radius=T(0.5), z_radius=T(1.0))
    elseif name == "abc"
        init_abc_flow!(u, v, w, A=T(0.33), B=T(0.66), C=T(1.0))
    elseif name == "taylorgreen"
        init_taylor_green!(u, v, w; amp=T(1.0))
    elseif name == "rings"
        # two rings on one axis, flying at each other
        init_vortex_rings!(u, v, w, [(centre=(L/2, L/2, 0.32L), normal=(0, 0, 1), radius=1.5, core=0.3, circulation=5.0),
                                     (centre=(L/2, L/2, 0.68L), normal=(0, 0, -1), radius=1.5, core=0.3, circulation=5.0)])
    elseif name == "leapfrog"
        # two rings on one axis, travelling the same way: the one behind shrinks, speeds up and
        # passes through the one in front, then they swap roles
        init_vortex_rings!(u, v, w, [(centre=(L/2, L/2, 0.12L), normal=(0, 0, 1), radius=1.6, core=0.28, circulation=5.0),
                                     (centre=(L/2, L/2, 0.24L), normal=(0, 0, 1), radius=1.6, core=0.28, circulation=5.0)])
    elseif name == "collide"
        # head on, at Re_Γ = Γ/η = 5000 with --eta 0.001: the rings stall, stretch out and their
        # rims break into turbulence (needs --scheme rk3 and a fine grid, 256 or more)
        init_vortex_rings!(u, v, w, [(centre=(L/2, L/2, L/2 - 1.0), normal=(0, 0, 1), radius=0.65, core=0.13, circulation=5.0),
                                     (centre=(L/2, L/2, L/2 + 1.0), normal=(0, 0, -1), radius=0.65, core=0.13, circulation=5.0)];
                           points=512, noise=0.015, seed=11)
    elseif name == "leapfrog_thin"
        # thinner, rougher rings for --scheme rk3 at 256 or more: they pass through each other
        # about twice before the walls, then break up
        init_vortex_rings!(u, v, w, [(centre=(L/2, L/2, 1.6), normal=(0, 0, 1), radius=0.8, core=0.12, circulation=5.0),
                                     (centre=(L/2, L/2, 2.24), normal=(0, 0, 1), radius=0.8, core=0.12, circulation=5.0)];
                           points=512, noise=0.005, seed=5)
    elseif name == "offset"
        # head on, but with the axes a ring radius apart, so one side of each ring meets the other
        init_vortex_rings!(u, v, w, [(centre=(0.45L, L/2, 0.3L), normal=(0, 0, 1), radius=1.3, core=0.3, circulation=5.0),
                                     (centre=(0.55L, L/2, 0.7L), normal=(0, 0, -1), radius=1.3, core=0.3, circulation=5.0)])
    elseif name == "crossed"
        # two rings on paths that cross at an angle, so they touch on one side first
        s = sqrt(0.5)
        init_vortex_rings!(u, v, w, [(centre=(0.32L, L/2, 0.32L), normal=(s, 0, s), radius=1.3, core=0.3, circulation=5.0),
                                     (centre=(0.68L, L/2, 0.32L), normal=(-s, 0, s), radius=1.3, core=0.3, circulation=5.0)])
    else
        error("Unknown initial condition: $(name). Supported: central, abc, taylorgreen, rings, collide, leapfrog, leapfrog_thin, offset, crossed")
    end
    # Remove high-frequency noise at the boundaries that can set off the euler scheme; rk3 needs no sponge
    SCHEME == "euler" && damp_boundaries!(u, v, w)
end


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
            if SCHEME == "rk3"
                rk3_step!(u, v, w, p, dt, dx, eta)
            else
                inplace_intermediate!(u, v, w, dt, dx, dy, dz, eta)
                resolve_pressure!(u, v, w, p, dx, dy, dz, dt, PRESSURE_TOL, PRESSURE_ITERS)
                correct_velocity!(u, v, w, p, dx, dy, dz, dt)
            end
            dt_prev = dt

            if any(isnan, u) || any(isnan, v) || any(isnan, w) || any(isnan, p)
                @error "NaN detected at step $(step), time $(t). Stopping simulation"
                break
            end
            
            # Write every fixed physical time interval convert to specified precision to save space;
            # on the GPU the fields are copied back to the host here and only here
            if t + 10 * eps(t) >= next_output_time
                grp = create_group(file, "step$(step)")
                grp["u"] = Array(precision.(u))
                grp["v"] = Array(precision.(v))
                grp["w"] = Array(precision.(w))
                grp["p"] = Array(precision.(p))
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
    println(io, "  --init <name>    Initial condition: central (default), abc, taylorgreen, rings, collide, leapfrog, leapfrog_thin, offset or crossed")
    println(io, "  --field <name>   For --vis2d, choose scalar field: pressure (default) or velocity")
    println(io, "  --n <cells>      Cells along each side (default 75)")
    println(io, "  --backend <b>    cpu (default, threads) or gpu (CUDA)")
    println(io, "  --precision <p>  Float64 (default) or Float32 for the solver")
    println(io, "  --scheme <s>     euler (default) or rk3 (see sim_rk3.jl)")
    println(io, "  --eta <value>    Viscosity (default 0.01)")
    println(io, "  --steps <n>      Number of time steps (default $(sim_steps))")
    println(io, "  --output-dt <t>  Simulation time between saved snapshots (default $(output_dt))")
end

function parse_args(args)
    mode = nothing
    file = outfile
    step = 1
    init_name = "central"
    field_name = "pressure"
    steps = sim_steps
    out_dt = output_dt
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
        elseif arg in ("--n", "--backend", "--precision", "--eta", "--pressure-iters", "--pressure-tol", "--scheme")
            i += 1 # read before allocation, at the top of this file
        elseif startswith(arg, "--n=") || startswith(arg, "--backend=") || startswith(arg, "--precision=") ||
               startswith(arg, "--eta=") || startswith(arg, "--pressure-iters=") || startswith(arg, "--pressure-tol=") ||
               startswith(arg, "--scheme=")
            # read before allocation, at the top of this file
        elseif arg == "--steps"
            i += 1
            steps = parse(Int, args[i])
        elseif arg == "--output-dt"
            i += 1
            out_dt = parse(Float64, args[i])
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

    return mode, file, step, init_name, field_name, steps, out_dt
end

# Run simulation or visualization only when this file is executed as the main program; this prevents automatic
# execution when `main.jl` is included from other scripts (e.g., benchmarking or tests).
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    mode, h5file, step, init_name, field_name, steps, out_dt = parse_args(ARGS)
    field = Symbol(lowercase(field_name))

    if mode == :sim
        # The initial condition is laid out on the host, then the fields move to the backend
        apply_initial_condition!(lowercase(init_name), u, v, w)
        run_fields = (u=to_backend(u), v=to_backend(v), w=to_backend(w), p=to_backend(p))
        println("$(N)^3 cells, $(T), backend $(BACKEND), scheme $(SCHEME), $(Threads.nthreads()) CPU threads")
        simulate_euler_with_output(run_fields, infinitesimals, steps;
                                   output_dt=out_dt, filename=h5file, precision=Float32, domain=(L=L, N=N))
    elseif mode == :vis2d
        include("visualise2d.jl")
        steps = Base.invokelatest(list_hdf5_steps, h5file)
        if isempty(steps)
            error("No timesteps found in $(h5file)")
        end
        # Treat --step as a 1-based index into available saved timesteps
        start_index = clamp(step, 1, length(steps))
        println("Animating 2D $(field) from $(h5file) starting at step index $(start_index)/$(length(steps))")
        Base.invokelatest(animate_hdf5_pressure, h5file; start_index=start_index, field=field)
    elseif mode == :vis3d
        println("Visualising 3D from $(h5file)")
        include("visualise3d.jl")
        create_interactive_viewer(h5file)
    end
end
