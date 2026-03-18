"""
Interactive 3D volume visualization using GLMakie

This module provides an interactive viewer for exploring 3D fluid simulation data
with support for multiple field types time series playback and user controls
"""

using GLMakie
using HDF5
using Statistics
using LinearAlgebra: norm

# Explicitly import to avoid conflicts with Plots.jl
import GLMakie: contour3d!

include("interpolation.jl")
include("derived_fields.jl")
include("visualise2d.jl")  # Reuse existing HDF5 loading utilities

function load_and_process_timestep(filename::String, step::Int, meta::NamedTuple)
    h5open(filename, "r") do file
        grp = file["step$(step)"]
        u = read(grp["u"])
        v = read(grp["v"])
        w = read(grp["w"])
        p = read(grp["p"])
        time = read(grp["time"])

        # Interpolate to cell centers
        u_cc, v_cc, w_cc = interpolate_to_cell_centers(u, v, w)

        # Compute derived fields
        vel_mag = compute_velocity_magnitude(u_cc, v_cc, w_cc)
        ωx, ωy, ωz = compute_vorticity(u, v, w, meta.dx, meta.dy, meta.dz)
        vort_mag = compute_vorticity_magnitude(ωx, ωy, ωz)

        return (
            p = Float32.(p),
            u_cc = Float32.(u_cc),
            v_cc = Float32.(v_cc),
            w_cc = Float32.(w_cc),
            vel_mag = Float32.(vel_mag),
            vort_mag = Float32.(vort_mag),
            time = Float32(time)
        )
    end
end

"""
    computeglobalrangesfilename steps samplecount50

Compute global color ranges for all fields across time series

"""
function compute_global_ranges(filename::String, steps::Vector{Int}; sample_count=50)
    # Sample steps to avoid loading all data
    sampled_steps = if length(steps) > sample_count
        indices = round.(Int, range(1, length(steps), length=sample_count))
        steps[indices]
    else
        steps
    end

    meta = load_hdf5_metadata(filename)

    p_min, p_max = Inf, -Inf
    vel_min, vel_max = Inf, -Inf
    vort_min, vort_max = Inf, -Inf

    println("Computing global ranges from $(length(sampled_steps)) sampled timesteps")
    for (idx, step) in enumerate(sampled_steps)
        data = load_and_process_timestep(filename, step, meta)
        p_min, p_max = min(p_min, minimum(data.p)), max(p_max, maximum(data.p))
        vel_min, vel_max = min(vel_min, minimum(data.vel_mag)), max(vel_max, maximum(data.vel_mag))
        vort_min, vort_max = min(vort_min, minimum(data.vort_mag)), max(vort_max, maximum(data.vort_mag))

        if idx % 10 == 0
            print("")
        end
    end
    println(" done")

    return (
        pressure = (Float32(p_min), Float32(p_max)),
        velocity = (Float32(vel_min), Float32(vel_max)),
        vorticity = (Float32(vort_min), Float32(vort_max))
    )
end


function create_vector_field(u_cc::AbstractArray{T,3},
                            v_cc::AbstractArray{T,3},
                            w_cc::AbstractArray{T,3},
                            coords, subsample::Int) where T
    N = size(u_cc, 1)
    indices = 1:subsample:N

    points = Point3f[]
    vectors = Vec3f[]

    x_coords, y_coords, z_coords = coords

    for (idx_k, k) in enumerate(indices)
        for (idx_j, j) in enumerate(indices)
            for (idx_i, i) in enumerate(indices)
                x = x_coords[i]
                y = y_coords[j]
                z = z_coords[k]

                push!(points, Point3f(x, y, z))
                push!(vectors, Vec3f(u_cc[i, j, k], v_cc[i, j, k], w_cc[i, j, k]))
            end
        end
    end

    return points, vectors
end


function create_interactive_viewer(filename::String)
    # Load metadata and timesteps
    meta = load_hdf5_metadata(filename)
    steps = list_hdf5_steps(filename)
    coords = cell_center_coords(meta.L, meta.N)

    println("Found $(length(steps)) timesteps")
    println("Grid: N=$(meta.N) (Nx,Ny,Nz), Domain L=$(meta.L)")

    # Compute global color ranges for consistent coloring
    ranges = compute_global_ranges(filename, steps)
    println("Pressure range rangespressure")
    println("Velocity range rangesvelocity")
    println("Vorticity range rangesvorticity")

    # Create figure with simpler layout to avoid GridLayout NaN issues
    fig = Figure(size=(1400, 900))

    # Use Axis3 for proper volumeslices support
    ax = Axis3(fig[1, 1], aspect=:data, perspectiveness=0.5,
               xlabel="X", ylabel="Y", zlabel="Z",
               height=750)

    # Observables for reactive updates
    current_step_idx = Observable(1)
    current_field = Observable(:pressure)
    is_playing = Observable(false)

    # Simple control panel below
    controls = fig[2, 1] = GridLayout()

    Label(controls[1, 1], "Field", width=60, halign=:right)
    field_menu = Menu(controls[1, 2],
                     options=["Pressure" => :pressure,
                             "Velocity Magnitude" => :velocity,
                             "Vorticity Magnitude" => :vorticity,
                             "Velocity Vectors" => :vectors],
                     width=200)
    field_menu.i_selected[] = 1

    on(field_menu.selection) do selection
        # Extract the symbol value from the pair (e.g., "Pressure" => :pressure)
        current_field[] = selection isa Pair ? selection.second : selection
    end

    play_button = Button(controls[1, 3], label=@lift($is_playing ? "Pause" : "Play"), width=100)
    on(play_button.clicks) do _
        is_playing[] = !is_playing[]
    end

    time_label = Label(controls[1, 4], "t  00", width=150, halign=:left)

    # Slider in its own row
    Label(controls[2, 1:4], "Timeline", halign=:left)
    step_slider = Slider(controls[3, 1:4], range=1:length(steps), startvalue=1)
    connect!(current_step_idx, step_slider.value)

    # Load initial data
    println("\nLoading initial timestep")
    data = Observable(load_and_process_timestep(filename, steps[1], meta))

    # Update time display when data changes
    on(data) do d
        time_label.text[] = "t = $(round(d.time, digits=3))"
    end

    # Create visualization based on selected field
    function update_visualization!(d, field)
        empty!(ax)

        # Get coordinate endpoints for volume rendering
        x_range = (coords[1][1], coords[1][end])
        y_range = (coords[2][1], coords[2][end])
        z_range = (coords[3][1], coords[3][end])

        if field == :pressure
            # Show pressure as deviation from mean
            p_mean = mean(d.p)
            p_deviation = d.p .- p_mean
            # Find max absolute deviation for symmetric color range
            max_dev = max(abs(minimum(p_deviation)), abs(maximum(p_deviation)))
             # Normalize to 1 1 range then boost faint deviations with gamma
             p_normalized = p_deviation ./ (max_dev + 1e-10)
             p_normalized = sign.(p_normalized) .* abs.(p_normalized) .^ 0.4
            volume!(ax, x_range, y_range, z_range, p_normalized;
                   colormap=:RdBu, colorrange=(-1, 1),
                 algorithm=:absorption, absorption=2.5)

        elseif field == :velocity
             # Show velocity magnitude as deviation from mean
             vel_mean = mean(d.vel_mag)
             vel_deviation = d.vel_mag .- vel_mean
             max_dev = max(abs(minimum(vel_deviation)), abs(maximum(vel_deviation)))
             vel_normalized = vel_deviation ./ (max_dev + 1e-10)
             vel_normalized = sign.(vel_normalized) .* abs.(vel_normalized) .^ 0.4
             volume!(ax, x_range, y_range, z_range, vel_normalized;
                 colormap=:RdBu, colorrange=(-1, 1),
                 algorithm=:absorption, absorption=2.5)

        elseif field == :vorticity
             # Show vorticity magnitude as deviation from mean
             vort_mean = mean(d.vort_mag)
             vort_deviation = d.vort_mag .- vort_mean
             max_dev = max(abs(minimum(vort_deviation)), abs(maximum(vort_deviation)))
             vort_normalized = vort_deviation ./ (max_dev + 1e-10)
             vort_normalized = sign.(vort_normalized) .* abs.(vort_normalized) .^ 0.4
             volume!(ax, x_range, y_range, z_range, vort_normalized;
                 colormap=:RdBu, colorrange=(-1, 1),
                 algorithm=:absorption, absorption=2.5)

        elseif field == :vectors
            subsample = 5
            points, vectors = create_vector_field(d.u_cc, d.v_cc, d.w_cc, coords, subsample)
            # Compute vector magnitudes for coloring
            vec_mags = [norm(v) for v in vectors]
            # Use arrows3d with proper parameters
            arrows3d!(ax, points, vectors;
                     tipradius=0.1, tiplength=0.2,
                     shaftradius=0.02,
                     tipcolor=vec_mags,
                     colormap=:plasma,
                     colorrange=ranges.velocity)
        end
    end

    # Update visualization when data or field changes
    on(data) do d
        update_visualization!(d, current_field[])
    end

    on(current_field) do field
        update_visualization!(data[], field)
    end

    # Update data when step changes
    on(current_step_idx) do idx
        println("Loading step $(steps[idx]) (index $(idx))")
        data[] = load_and_process_timestep(filename, steps[idx], meta)
    end

    # Initial visualization
    update_visualization!(data[], current_field[])
    time_label.text[] = "t = $(round(data[].time, digits=3))"

    # Animation loop 60 FPS
    @async begin
        while true
            if is_playing[]
                sleep(0.017)  # 60 FPS
                idx = current_step_idx[]
                if idx < length(steps)
                    current_step_idx[] = idx + 1
                else
                    # Restart animation from beginning
                    current_step_idx[] = 1
                    println("Animation restarted")
                end
            else
                sleep(0.017)  # 60 FPS
            end
        end
    end

    println("n Interactive viewer ready")
    println("   Use mouse to rotatezoom")
    println("   Select field type from menu")
    println("   Use slider to scrub through time")
    println("   Click Play to start animation")
    println("nPress CtrlC to close the viewer")

    display(fig)

    # Keep the window open by waiting for the scene
    # This blocks until the window is closed
    try
        wait(fig.scene)
    catch e
        if e isa InterruptException
            println("nViewer closed by user")
        else
            rethrow(e)
        end
    end

    return fig
end
