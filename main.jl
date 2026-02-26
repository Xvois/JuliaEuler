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



const vortex_amp = T(2.0)
const vortex_radius = T(0.5)
const vortex_z_radius = T(1.0)

init_central_vortex!(u, v, w; amp=vortex_amp, radius=vortex_radius, z_radius=vortex_z_radius)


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


sim_steps = 10000
output_dt = 0.05
outfile = "simulation.h5"
vis_type = :volume

# If the environment variable JULIA_MEASURE is set, instrument heavy functions for profiling.
# This will replace selected functions with wrappers that write profiles to disk on each call.
if get(ENV, "JULIA_MEASURE", "0") == "1"
    include("dev_tools/measurements.jl")
    using .Measurements
    Measurements.instrument_all()
end

# Run simulation only when this file is executed as the main program; this prevents automatic
# execution when `main.jl` is included from other scripts (e.g., benchmarking or tests).
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    simulate_euler_with_output(fields, infinitesimals, sim_steps; output_dt=output_dt, filename=outfile, precision=Float32, domain=(L=L, N=N))
end


# For interactive 3D volume visualization new method
#create_interactive_viewer(outfile)