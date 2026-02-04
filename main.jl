"""
Main file for JuliaEuler project.
"""

const N = 100  # Number of grid points
const L = 10.0 # Length of the domain
const dx,dy,dz = L/N, L/N, L/N # Grid spacing
const dt = 0.01 # Time step


# We use an offset grid for the velocity fields
u = zeros(Float64, N+1, N, N) # Velocity field in x-direction
v = zeros(Float64, N, N+1, N) # Velocity field in y-direction
w = zeros(Float64, N, N, N+1) # Velocity field in z-direction
p = zeros(Float64, N, N, N)   # Pressure field


# Initial condition, a near 2D vortex in the center
for z in 1:N
    for y in 1:N
        for x in 1:N+1
            xc = (x-0.5)*dx - L/2
            yc = (y-0.5)*dy - L/2
            zc = (z-0.5)*dz - L/2
            r2 = xc^2 + yc^2
            u[x,y,z] = -yc * exp(-r2/(L/10)^2) * exp(-zc^2/(L/10)^2)
        end
    end
end 


include("sim.jl")
include("visualise.jl")

function simulate_euler_with_output(fields, infinitesimals, num_steps; 
                                    output_interval=10, filename="simulation.h5", precision::DataType=Float32)
    u, v, w, p = fields.u, fields.v, fields.w, fields.p
    dx, dy, dz, dt = infinitesimals.dx, infinitesimals.dy, infinitesimals.dz, infinitesimals.dt
    # Validate precision type (HDF5 only supports Float32 and Float64)
    if !(precision in [Float32, Float64])
        @warn "HDF5 only supports Float32 and Float64. Using Float32 instead."
        precision = Float32
    end
    
    h5open(filename, "w") do file
        # Create datasets for each timestep
        for step in 1:num_steps
            inplace_intermediate(u, v, w, dt, dx, dy, dz)
            resolve_pressure(u, v, w, p, dx, dy, dz, dt)
            correct_velocity(u, v, w, p, dx, dy, dz, dt)
            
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

const infinitesimals = (dx=dx, dy=dy, dz=dz, dt=dt)
fields = (u=u, v=v, w=w, p=p)
simulate_euler_with_output(fields, infinitesimals, 1000; output_interval=10, filename="simulation.h5")

animate_hdf5_pressure("simulation.h5", viz_type=:scatter, threshold_percentile=90, stride=3, max_points=100_000)