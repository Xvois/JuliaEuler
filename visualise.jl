"""
File to visualise simulation data for Euler equations.
"""

using Plots
using HDF5
using Statistics
using Random
using Colors  # used to construct RGBA colors for per-point opacity mapping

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
Load metadata from HDF5 file (L, N, dx, dy, dz, dt, etc.).
Returns a NamedTuple.
"""
function load_hdf5_metadata(filename::String)
    h5open(filename, "r") do file
        if haskey(file, "metadata")
            meta = file["metadata"]
            keys_available = keys(meta)
            return (
                L = haskey(meta, "L") ? read(meta["L"]) : nothing,
                N = haskey(meta, "N") ? read(meta["N"]) : nothing,
                dx = haskey(meta, "dx") ? read(meta["dx"]) : nothing,
                dy = haskey(meta, "dy") ? read(meta["dy"]) : nothing,
                dz = haskey(meta, "dz") ? read(meta["dz"]) : nothing,
                dt = haskey(meta, "dt") ? read(meta["dt"]) : nothing,
                precision = haskey(meta, "precision") ? read(meta["precision"]) : nothing,
                output_interval = haskey(meta, "output_interval") ? read(meta["output_interval"]) : nothing,
            )
        end
        return (L=nothing, N=nothing, dx=nothing, dy=nothing, dz=nothing, dt=nothing, precision=nothing, output_interval=nothing)
    end
end

"""
Compute global color limits (min, max) for pressure stored in an HDF5 file.
Scans timesteps and returns (min, max). To speed up large files, set
`sample_steps > 0` to sample evenly up to that many timesteps.
If `steps_to_use` is provided, only those steps will be considered.
"""
function compute_global_clims(filename::String; sample_steps::Int=0, steps_to_use::Union{Nothing,Vector{Int}}=nothing)
    steps = isnothing(steps_to_use) ? list_hdf5_steps(filename) : steps_to_use
    steps = sort(steps)
    if sample_steps > 0 && length(steps) > sample_steps
        idx = round.(Int, range(1, length(steps), length=sample_steps))
        steps = steps[idx]
    end

    global_min = Inf
    global_max = -Inf
    for s in steps
        p, _ = load_hdf5_pressure(filename, s)
        mn, mx = extrema(p)
        if mn < global_min global_min = mn end
        if mx > global_max global_max = mx end
    end

    return (global_min, global_max)
end

@inline function _physical_coords(n::Int, L::Real)
    dx = L / n
    return range(dx / 2, L - dx / 2, length=n)
end

"""
Apply nonlinear (sign-preserving power law) transformation centered on mean.
Maps deviations from mean using: sign(x) * |x|^power for enhanced contrast.
"""
@inline function _apply_nonlinear_transform(p::AbstractArray{<:Real}, mean_val::Real, power::Real=0.5)
    return mean_val .+ sign.(p .- mean_val) .* abs.(p .- mean_val) .^ power
end

@inline function _axes_limits(nx::Int, ny::Int, nz::Int; L=nothing)
    if L === nothing
        return (xlims=(1, nx), ylims=(1, ny), zlims=(1, nz),
                xcoords=1:nx, ycoords=1:ny, zcoords=1:nz)
    end
    xcoords = _physical_coords(nx, L)
    ycoords = _physical_coords(ny, L)
    zcoords = _physical_coords(nz, L)
    return (xlims=(0, L), ylims=(0, L), zlims=(0, L),
            xcoords=xcoords, ycoords=ycoords, zcoords=zcoords)
end


"""
Plot 2D slices through the 3D pressure field at different positions.
Creates a 2x2 grid showing XY, XZ, YZ slices and a 3D scatter plot.
Set `power < 1` for square-root-like compression of deviations (enhances mid-range).
"""
function visualise_pressure_slices(p::AbstractArray{<:Real,3}; title_prefix="Pressure", L=nothing, clims=nothing, power::Real=0.5)
    nx, ny, nz = size(p)
    axes = _axes_limits(nx, ny, nz; L=L)
    mid = nz ÷ 2  # Middle slice in z
    
    # Compute mean for nonlinear transform
    p_mean = mean(p)
    p_transformed = _apply_nonlinear_transform(p, p_mean, power)
    
    # Use clims on transformed data if provided, otherwise use transformed extrema
    if clims === nothing
        plot_clims = extrema(p_transformed)
    else
        # Transform clims as well for consistency
        clims_transformed = (_apply_nonlinear_transform(fill(clims[1], 1), p_mean, power)[1],
                            _apply_nonlinear_transform(fill(clims[2], 1), p_mean, power)[1])
        plot_clims = clims_transformed
    end
    
    # Create 2x2 subplot layout with transformed data
    p1 = heatmap(axes.xcoords, axes.ycoords, p_transformed[:, :, mid], title="$title_prefix - XY plane (z=$mid)", 
                 xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.xlims, ylims=axes.ylims)
    
    y_mid = ny ÷ 2
    p2 = heatmap(axes.xcoords, axes.zcoords, p_transformed[:, y_mid, :], title="$title_prefix - XZ plane (y=$y_mid)", 
                 xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.xlims, ylims=axes.zlims)
    
    x_mid = nx ÷ 2
    p3 = heatmap(axes.ycoords, axes.zcoords, p_transformed[x_mid, :, :], title="$title_prefix - YZ plane (x=$x_mid)", 
                 xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.ylims, ylims=axes.zlims)
    
    # Compute and display statistics (on original data)
    p_min, p_max = extrema(p)
    stats_text = "Min: $(round(p_min, digits=3))\nMax: $(round(p_max, digits=3))\nMean: $(round(p_mean, digits=3))"
    p4 = plot(annotation=(0.5, 0.5, text(stats_text, :center, 12)), 
              framestyle=:none, title="Statistics")
    
    plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 900))
end


"""
3D scatter visualization for high pressure regions.
Points with lower pressure are more transparent; higher pressure points are more opaque.
Opacity is mapped using nonlinear (power law) transform centered on mean.
Use stride/max_points to keep it responsive on large grids.
Set `power < 1` for enhanced mid-range contrast.
"""
function visualise_pressure_3d(p::AbstractArray{<:Real,3}; threshold_percentile=90, stride=1,
                               max_points=200_000, markersize=3, L=nothing, clims=nothing, power::Real=0.5)
    nx, ny, nz = size(p)
    axes = _axes_limits(nx, ny, nz; L=L)
    
    # Compute mean for nonlinear transform
    p_mean = mean(p)
    p_transformed = _apply_nonlinear_transform(p, p_mean, power)

    # Determine min/max for opacity mapping on transformed data
    if clims === nothing
        min_val, max_val = extrema(p_transformed)
    else
        min_val = _apply_nonlinear_transform(fill(clims[1], 1), p_mean, power)[1]
        max_val = _apply_nonlinear_transform(fill(clims[2], 1), p_mean, power)[1]
    end
    denom = max_val - min_val
    if denom == 0
        denom = 1.0
    end

    # Find threshold for high pressure regions on transformed data
    threshold = quantile(vec(p_transformed), threshold_percentile / 100)

    # Extract coordinates of points above threshold (with optional stride)
    x_coords = Int[]
    y_coords = Int[]
    z_coords = Int[]
    vals = Float64[]

    @inbounds for z in 1:stride:nz, y in 1:stride:ny, x in 1:stride:nx
        val = float(p_transformed[x, y, z])
        if val > threshold
            push!(x_coords, x)
            push!(y_coords, y)
            push!(z_coords, z)
            push!(vals, val)
        end
    end

    # Downsample if too many points
    npts = length(vals)
    if npts > max_points
        idx = randperm(npts)[1:max_points]
        x_coords = x_coords[idx]
        y_coords = y_coords[idx]
        z_coords = z_coords[idx]
        vals = vals[idx]
        npts = length(vals)
    end

    # Guard against empty data (threshold too high)
    if npts == 0
        @warn "No data points above threshold ($threshold_percentile-th percentile = $threshold). Using lower threshold."
        threshold = quantile(vec(p_transformed), 50 / 100)  # Fall back to median

        @inbounds for z in 1:stride:nz, y in 1:stride:ny, x in 1:stride:nx
            val = float(p_transformed[x, y, z])
            if val > threshold
                push!(x_coords, x)
                push!(y_coords, y)
                push!(z_coords, z)
                push!(vals, val)
            end
        end

        npts = length(vals)
        if npts > max_points
            idx = randperm(npts)[1:max_points]
            x_coords = x_coords[idx]
            y_coords = y_coords[idx]
            z_coords = z_coords[idx]
            vals = vals[idx]
        end
    end

    # Build per-point RGBA colors where alpha maps with transformed pressure between min_val..max_val
    alpha_min = 0.05
    alpha_max = 1.0
    colors_rgba = Vector{RGBA{Float64}}(undef, length(vals))
    for i in 1:length(vals)
        n = clamp((vals[i] - min_val) / denom, 0.0, 1.0)
        alpha = alpha_min + (alpha_max - alpha_min) * n
        hue = 0.7 * (1.0 - n)  # map pressure to hue (high pressure -> lower hue)
        rgb = RGB(HSV(hue, 0.9, 0.9))
        colors_rgba[i] = RGBA(rgb.r, rgb.g, rgb.b, alpha)
    end

    x_plot = L === nothing ? x_coords : (axes.xcoords[x_coords])
    y_plot = L === nothing ? y_coords : (axes.ycoords[y_coords])
    z_plot = L === nothing ? z_coords : (axes.zcoords[z_coords])

    # Scatter using per-point RGBA colors (no colorbar since color encodes opacity primarily)
    scatter3d(x_plot, y_plot, z_plot,
              markercolor=colors_rgba, markersize=markersize, markerstrokewidth=0, legend=false,
              xlabel="X", ylabel="Y", zlabel="Z",
              xlims=axes.xlims, ylims=axes.ylims, zlims=axes.zlims,
              title="High Pressure Regions (>$(round(threshold, digits=3)))",
              camera=(45, 30))
end

"""
Animated visualization showing evolution of pressure over time.
Call this within a simulation loop, passing the current step number.
"""
function visualise_pressure_animation(p::AbstractArray{<:Real,3}, step::Int; 
                                     output_dir="output", axis=:z, slice_index=nothing, L=nothing, clims=nothing)
    nx, ny, nz = size(p)
    axes = _axes_limits(nx, ny, nz; L=L)
    slice_idx = isnothing(slice_index) ? nz ÷ 2 : slice_index
    
    mkpath(output_dir)
    
    # Use provided clims, otherwise fall back to the extrema of this frame
    frame_clims = isnothing(clims) ? extrema(p) : clims

    if axis == :z
        plt = heatmap(axes.xcoords, axes.ycoords, p[:, :, slice_idx], title="Pressure at step $step (z=$slice_idx)", 
                 xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal, clims=frame_clims,
                 xlims=axes.xlims, ylims=axes.ylims)
    elseif axis == :y
        plt = heatmap(axes.xcoords, axes.zcoords, p[:, slice_idx, :], title="Pressure at step $step (y=$slice_idx)", 
                 xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=frame_clims,
                 xlims=axes.xlims, ylims=axes.zlims)
    elseif axis == :x
        plt = heatmap(axes.ycoords, axes.zcoords, p[slice_idx, :, :], title="Pressure at step $step (x=$slice_idx)", 
                 xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=frame_clims,
                 xlims=axes.ylims, ylims=axes.zlims)
    end
    
    savefig(plt, joinpath(output_dir, "pressure_$(lpad(step, 6, '0')).png"))
end


"""
Load and visualise pressure from HDF5 file in one step.
Set `power < 1` (default 0.5) for enhanced mid-range color contrast.
"""
function visualise_from_hdf5(filename::String, step::Int; vis_type=:slices, clims=nothing, power::Real=0.5, kwargs...)
    p, time = load_hdf5_pressure(filename, step)
    meta = load_hdf5_metadata(filename)
    L = meta.L

    println("Loaded step $step at time $time")

    if vis_type == :slices
        visualise_pressure_slices(p; title_prefix="Pressure (t=$time)", L=L, clims=clims, power=power, kwargs...)
    elseif vis_type == :scatter
        visualise_pressure_3d(p; L=L, clims=clims, power=power, kwargs...)
    else
        error("Unknown visualization type: $vis_type. Supported types: :slices, :scatter")
    end
end

"""
Create an animation from all timesteps in an HDF5 file.
Generates frames and creates a GIF.
vis_type options: :slices (default), :scatter
Set `power < 1` (default 0.5) for enhanced mid-range color contrast.
"""
function animate_hdf5_pressure(filename::String; output_file="pressure_animation.gif",
                               vis_type=:slices, axis=:z, fps=10, clims=nothing, power::Real=0.75, cut=0, kwargs...)
    steps = list_hdf5_steps(filename)
    println("Found $(length(steps)) steps")

    # Cut off x steps from the end
    if cut > 0
        if cut >= length(steps)
            error("Cannot cut $cut steps from end: only $(length(steps)) steps available")
        end
        steps = steps[1:end-cut]
        println("Using $(length(steps)) steps after cutting $cut from the end")
    end

    meta = load_hdf5_metadata(filename)
    L = meta.L
    # If clims not provided, compute global extrema (sample up to 50 steps for large files)
    # Use only the steps after cut is applied
    if isnothing(clims)
        println("Computing global clims (sampling up to 50 steps to speed up)...")
        clims = compute_global_clims(filename; sample_steps=50, steps_to_use=steps)
        println("Global clims: $clims")
    end

    # Create animation
    anim = @animate for step in steps
        p, time = load_hdf5_pressure(filename, step)


        if vis_type == :slices
            # 2x2 grid of slices
            visualise_pressure_slices(p; title_prefix="Pressure (t=$(round(time, digits=3)))", L=L, clims=clims, power=power)
        elseif vis_type == :scatter
            # 3D scatter plot
            visualise_pressure_3d(p; L=L, clims=clims, power=power, kwargs...)
        else
            error("Unknown visualization type: $vis_type. Supported types: :slices, :scatter")
        end
    end

    gif(anim, output_file, fps=fps)
    println("Animation saved to $output_file")
end

