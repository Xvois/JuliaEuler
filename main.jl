"""
Main file for JuliaEuler project.
"""

const N = 25 # Grid size (number of cells in each dimension)
const L = 10.0f0 # Length of the domain
const T = Float64
const dx,dy,dz = T(L/N), T(L/N), T(L/N) # Grid spacing
const dt = T(0.002) # Time steps
const eta = T(0.001) # Numerical viscosity coefficient


# We use an offset grid for the velocity fields
u = zeros(T, N+1, N, N) # Velocity field in x-direction
v = zeros(T, N, N+1, N) # Velocity field in y-direction
w = zeros(T, N, N, N+1) # Velocity field in z-direction
p = zeros(T, N, N, N)   # Pressure field
p .= 0.0


include("sim.jl")
include("visualise.jl")
include("initial_states/central_spiral.jl")


# Continuous central velocity forcing with smoothly varying direction
const forcing_amp = T(15.0)     # Forcing amplitude
const omega_theta = T(1.0)      # Angular frequency for theta rotation
const omega_phi = T(0.5)        # Angular frequency for phi rotation
const forcing_radius = T(1)   # Radius of forcing region (in grid cells)


function simulate_euler_with_output(fields, infinitesimals, num_steps; 
                                    output_interval=10, filename="simulation.h5", precision::DataType=Float32,
                                    domain=(L=L, N=N))
    u, v, w, p = fields.u, fields.v, fields.w, fields.p
    dx, dy, dz, dt, eta = infinitesimals.dx, infinitesimals.dy, infinitesimals.dz, infinitesimals.dt, infinitesimals.eta
    # Validate precision type (HDF5 only supports Float32 and Float64)
    if !(precision in [Float32, Float64])
        @warn "HDF5 only supports Float32 and Float64. Using Float32 instead."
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
        meta["dt"] = dt
        meta["eta"] = eta
        meta["forcing_amp"] = forcing_amp
        meta["omega_theta"] = omega_theta
        meta["omega_phi"] = omega_phi
        meta["precision"] = string(precision)
        meta["output_interval"] = output_interval

        # Create datasets for each timestep
        for step in 1:num_steps
            t = step * dt  # Current simulation time
            apply_central_forcing!(u, v, w, T(0); amp=T(forcing_amp), radius=T(forcing_radius))
            inplace_intermediate!(u, v, w, dt, dx, dy, dz, eta)
            resolve_pressure!(u, v, w, p, dx, dy, dz, dt)
            correct_velocity!(u, v, w, p, dx, dy, dz, dt)

            if (any(isnan.(u)) || any(isnan.(v)) || any(isnan.(w)) || any(isnan.(p)))
                @error "NaN detected at step $step, time $t. Stopping simulation."
                break
            end
            
            # Write every output_interval steps, convert to specified precision to save space
            if step % output_interval == 0
                grp = create_group(file, "step_$step")
                grp["u"] = precision.(u)
                grp["v"] = precision.(v)
                grp["w"] = precision.(w)
                grp["p"] = precision.(p)
                grp["time"] = step * dt
                println("Wrote step $step")
            end
        end
    end
end

fields = (u=u, v=v, w=w, p=p)
infinitesimals = (dx=dx, dy=dy, dz=dz, dt=dt, eta=eta)


sim_steps = 1000
output_interval = 10
outfile = "simulation.h5"
vis_type = :slices


simulate_euler_with_output(fields, infinitesimals, sim_steps; output_interval=output_interval, filename=outfile)
animate_hdf5_pressure(outfile, vis_type=vis_type, fps=20)