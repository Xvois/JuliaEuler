"""
File to visualise simulation data for Euler equations.
"""

using Plots
using HDF5
using Statistics
using Random

"""
Load pressure field from HDF5 file at a specific timestep.
Returns the pressure array and metadata (time, step number).
"""
function load_hdf5_pressure(filename::String, step::Int)
    
    h5open(filename, "r") do file
        grp = file["step_$step"]
        p = read(grp["p"])
        time = read(grp["time"])
        return p, time
    end
end

"""
Load all velocity and pressure fields from HDF5 at a specific timestep.
Returns (u, v, w, p, time).
"""
function load_hdf5_state(filename::String, step::Int)
    
    h5open(filename, "r") do file
        grp = file["step_$step"]
        u = read(grp["u"])
        v = read(grp["v"])
        w = read(grp["w"])
        p = read(grp["p"])
        time = read(grp["time"])
        return u, v, w, p, time
    end
end

"""
List all available timesteps in an HDF5 file.
"""
function list_hdf5_steps(filename::String)
    
    h5open(filename, "r") do file
        steps = Int[]
        for key in keys(file)
            if startswith(key, "step_")
                push!(steps, parse(Int, replace(key, "step_" => "")))
            end
        end
        return sort(steps)
    end
end


"""
Plot 2D slices through the 3D pressure field at different positions.
Creates a 2x2 grid showing XY, XZ, YZ slices and a 3D scatter plot.
"""
function visualize_pressure_slices(p::AbstractArray{<:Real,3}; title_prefix="Pressure")
    N = size(p, 1)
    mid = N ÷ 2  # Middle slice
    
    # Create 2x2 subplot layout
    p1 = heatmap(p[:, :, mid], title="$title_prefix - XY plane (z=$mid)", 
                 xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal)
    
    p2 = heatmap(p[:, mid, :], title="$title_prefix - XZ plane (y=$mid)", 
                 xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal)
    
    p3 = heatmap(p[mid, :, :], title="$title_prefix - YZ plane (x=$mid)", 
                 xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal)
    
    # Compute and display statistics
    p_min, p_max = extrema(p)
    p_mean = sum(p) / length(p)
    stats_text = "Min: $(round(p_min, digits=3))\nMax: $(round(p_max, digits=3))\nMean: $(round(p_mean, digits=3))"
    p4 = plot(annotation=(0.5, 0.5, text(stats_text, :center, 12)), 
              framestyle=:none, title="Statistics")
    
    plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 900))
end

"""
Create multiple slices along one axis to see the full 3D structure.
"""
function visualize_pressure_multiplane(p::AbstractArray{<:Real,3}, axis=:z; num_slices=9)
    N = size(p, 1)
    slice_indices = round.(Int, range(2, N-1, length=num_slices))
    
    plots = []
    for idx in slice_indices
        if axis == :z
            plt = heatmap(p[:, :, idx], title="z=$idx", c=:viridis, 
                         xlabel="X", ylabel="Y", colorbar=false, aspect_ratio=:equal)
        elseif axis == :y
            plt = heatmap(p[:, idx, :], title="y=$idx", c=:viridis,
                         xlabel="X", ylabel="Z", colorbar=false, aspect_ratio=:equal)
        elseif axis == :x
            plt = heatmap(p[idx, :, :], title="x=$idx", c=:viridis,
                         xlabel="Y", ylabel="Z", colorbar=false, aspect_ratio=:equal)
        end
        push!(plots, plt)
    end
    
    layout = (3, 3)
    plot(plots..., layout=layout, size=(1200, 1000), 
         plot_title="Pressure field along $axis-axis")
end

"""
3D scatter visualization for high pressure regions.
Use stride/max_points to keep it responsive on large grids.
"""
function visualize_pressure_3d(p::AbstractArray{<:Real,3}; threshold_percentile=90, stride=1,
                               max_points=200_000, markersize=3)
    nx, ny, nz = size(p)
    
    # Find threshold for high pressure regions
    threshold = quantile(vec(p), threshold_percentile / 100)
    
    # Extract coordinates of points above threshold (with optional stride)
    x_coords = Int[]
    y_coords = Int[]
    z_coords = Int[]
    colors = Float64[]
    
    @inbounds for z in 1:stride:nz, y in 1:stride:ny, x in 1:stride:nx
        val = p[x, y, z]
        if val > threshold
            push!(x_coords, x)
            push!(y_coords, y)
            push!(z_coords, z)
            push!(colors, float(val))
        end
    end
    
    # Downsample if too many points
    npts = length(colors)
    if npts > max_points
        idx = randperm(npts)[1:max_points]
        x_coords = x_coords[idx]
        y_coords = y_coords[idx]
        z_coords = z_coords[idx]
        colors = colors[idx]
    end
    
    scatter3d(x_coords, y_coords, z_coords,
              marker_z=colors, markersize=markersize, c=:viridis,
              xlabel="X", ylabel="Y", zlabel="Z",
              title="High Pressure Regions (>$(round(threshold, digits=3)))",
              camera=(45, 30))
end

"""
Animated visualization showing evolution of pressure over time.
Call this within a simulation loop, passing the current step number.
"""
function visualize_pressure_animation(p::AbstractArray{<:Real,3}, step::Int; 
                                     output_dir="output", axis=:z, slice_index=nothing)
    N = size(p, 1)
    slice_idx = isnothing(slice_index) ? N ÷ 2 : slice_index
    
    mkpath(output_dir)
    
    if axis == :z
        plt = heatmap(p[:, :, slice_idx], title="Pressure at step $step (z=$slice_idx)", 
                     xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal, clims=extrema(p))
    elseif axis == :y
        plt = heatmap(p[:, slice_idx, :], title="Pressure at step $step (y=$slice_idx)", 
                     xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=extrema(p))
    elseif axis == :x
        plt = heatmap(p[slice_idx, :, :], title="Pressure at step $step (x=$slice_idx)", 
                     xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=extrema(p))
    end
    
    savefig(plt, joinpath(output_dir, "pressure_$(lpad(step, 6, '0')).png"))
end

"""
Create a volume rendering-style visualization using transparency and multiple slices.
"""
function visualize_pressure_volume(p::AbstractArray{<:Real,3}; num_slices=20, alpha=0.3)
    N = size(p, 1)
    slice_indices = round.(Int, range(1, N, length=num_slices))
    
    plt = plot(legend=false, xlabel="X", ylabel="Y", zlabel="Z",
               title="Pressure Volume Rendering", camera=(45, 30))
    
    for (i, z_idx) in enumerate(slice_indices)
        slice_data = p[:, :, z_idx]
        
        for y in 1:N
            for x in 1:N
                # Only plot if pressure is significant
                if abs(slice_data[x, y]) > 0.01
                    plot!([x], [y], [z_idx], marker=:square, 
                          markersize=2, markercolor=:viridis,
                          marker_z=slice_data[x, y], alpha=alpha)
                end
            end
        end
    end
    
    plt
end

"""
Load and visualize pressure from HDF5 file in one step.
"""
function visualize_from_hdf5(filename::String, step::Int; viz_type=:slices, kwargs...)
    p, time = load_hdf5_pressure(filename, step)
    
    println("Loaded step $step at time $time")
    
    if viz_type == :slices
        visualize_pressure_slices(p; title_prefix="Pressure (t=$time)", kwargs...)
    elseif viz_type == :multiplane
        visualize_pressure_multiplane(p; kwargs...)
    elseif viz_type == :scatter
        visualize_pressure_3d(p; kwargs...)
    elseif viz_type == :volume
        visualize_pressure_volume(p; kwargs...)
    else
        error("Unknown visualization type: $viz_type. Use :slices, :multiplane, :scatter, or :volume")
    end
end

"""
Create an animation from all timesteps in an HDF5 file.
Generates frames and creates a GIF.
viz_type options: :slice (default), :slices, :multiplane, :scatter, :volume
"""
function animate_hdf5_pressure(filename::String; output_file="pressure_animation.gif", 
                               viz_type=:slice, axis=:z, fps=10, kwargs...)
    steps = list_hdf5_steps(filename)
    println("Found $(length(steps)) timesteps")
    
    # Create animation
    anim = @animate for step in steps
        p, time = load_hdf5_pressure(filename, step)
        N = size(p, 1)
        slice_idx = N ÷ 2
        
        if viz_type == :slice
            # Single slice heatmap
            if axis == :z
                heatmap(p[:, :, slice_idx], title="Pressure at t=$(round(time, digits=3)) (z=$slice_idx)", 
                       xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal)
            elseif axis == :y
                heatmap(p[:, slice_idx, :], title="Pressure at t=$(round(time, digits=3)) (y=$slice_idx)", 
                       xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal)
            elseif axis == :x
                heatmap(p[slice_idx, :, :], title="Pressure at t=$(round(time, digits=3)) (x=$slice_idx)", 
                       xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal)
            end
        elseif viz_type == :slices
            # 2x2 grid of slices
            visualize_pressure_slices(p; title_prefix="Pressure (t=$(round(time, digits=3)))")
        elseif viz_type == :multiplane
            # Multiple planes along one axis
            visualize_pressure_multiplane(p, axis; kwargs...)
        elseif viz_type == :scatter
            # 3D scatter plot
            visualize_pressure_3d(p; kwargs...)
        elseif viz_type == :volume
            # Volume rendering
            visualize_pressure_volume(p; kwargs...)
        else
            error("Unknown visualization type: $viz_type. Use :slice, :slices, :multiplane, :scatter, or :volume")
        end
    end
    
    gif(anim, output_file, fps=fps)
    println("Animation saved to $output_file")
end

