"""
Minimal visualisation utilities
"""

using Plots
using HDF5
using Statistics

"""
Load pressure field from HDF5 file at a specific timestep
Returns the pressure array and time
"""
function load_hdf5_pressure(filename::String, step::Int)
    h5open(filename, "r") do file
        grp = file["step$(step)"]
        p = read(grp["p"])
        time = read(grp["time"])
        return p, time
    end
end

@inline function _cell_centered_speed(u::AbstractArray{<:Real,3},
                                      v::AbstractArray{<:Real,3},
                                      w::AbstractArray{<:Real,3})
    u_cc = @views 0.5 .* (u[1:end-1, :, :] .+ u[2:end, :, :])
    v_cc = @views 0.5 .* (v[:, 1:end-1, :] .+ v[:, 2:end, :])
    w_cc = @views 0.5 .* (w[:, :, 1:end-1] .+ w[:, :, 2:end])
    return sqrt.(u_cc .^ 2 .+ v_cc .^ 2 .+ w_cc .^ 2)
end

function load_hdf5_scalar(filename::String, step::Int; field::Symbol=:pressure)
    if field == :pressure
        p, time = load_hdf5_pressure(filename, step)
        return p, time, "Pressure"
    elseif field == :velocity
        h5open(filename, "r") do file
            grp = file["step$(step)"]
            u = read(grp["u"])
            v = read(grp["v"])
            w = read(grp["w"])
            time = read(grp["time"])
            return _cell_centered_speed(u, v, w), time, "|u|"
        end
    else
        error("Unsupported field: $(field). Supported fields: pressure, velocity")
    end
end

"""
List all available timesteps in an HDF5 file
"""
function list_hdf5_steps(filename::String)
    h5open(filename, "r") do file
        steps = Int[]
        for key in keys(file)
            if startswith(key, "step")
                push!(steps, parse(Int, replace(key, "step" => "")))
            end
        end
        return sort(steps)
    end
end

"""
Load metadata from HDF5 file (L, N, dx, dy, dz, dt_init, output_dt, etc.)
Returns a NamedTuple
"""
function load_hdf5_metadata(filename::String)
    h5open(filename, "r") do file
        if haskey(file, "metadata")
            meta = file["metadata"]
            return (
                L = haskey(meta, "L") ? read(meta["L"]) : nothing,
                N = haskey(meta, "N") ? read(meta["N"]) : nothing,
                dx = haskey(meta, "dx") ? read(meta["dx"]) : nothing,
                dy = haskey(meta, "dy") ? read(meta["dy"]) : nothing,
                dz = haskey(meta, "dz") ? read(meta["dz"]) : nothing,
                dt_init = haskey(meta, "dtinit") ? read(meta["dtinit"]) : nothing,
                eta = haskey(meta, "eta") ? read(meta["eta"]) : nothing,
                output_dt = haskey(meta, "outputdt") ? read(meta["outputdt"]) : nothing,
                precision = haskey(meta, "precision") ? read(meta["precision"]) : nothing,
            )
        end
        return (L=nothing, N=nothing, dx=nothing, dy=nothing, dz=nothing, dt_init=nothing,
                eta=nothing, output_dt=nothing, precision=nothing)
    end
end

"""
Compute global color limits min max for pressure stored in an HDF5 file
"""
function compute_global_clims(filename::String; sample_steps::Int=50,
                              steps_to_use::Union{Nothing,Vector{Int}}=nothing,
                              field::Symbol=:pressure)
    steps = isnothing(steps_to_use) ? list_hdf5_steps(filename) : steps_to_use
    steps = sort(steps)
    if sample_steps > 0 && length(steps) > sample_steps
        idx = round.(Int, range(1, length(steps), length=sample_steps))
        steps = steps[idx]
    end

    global_min = Inf
    global_max = -Inf
    for s in steps
        scalar, _, _ = load_hdf5_scalar(filename, s; field=field)
        mn, mx = extrema(scalar)
        if mn < global_min global_min = mn end
        if mx > global_max global_max = mx end
    end

    return (global_min, global_max)
end

@inline function _physical_coords(n::Int, L::Real)
    dx = L / n
    return range(dx / 2, L - dx / 2, length=n)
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
Plot 2D slices through the 3D pressure field at different positions
Creates a 1x3 grid showing XY XZ YZ slices
"""
function visualise_pressure_slices(p::AbstractArray{<:Real,3};
                                     title_prefix="Pressure",
                                     L=nothing,
                                     clims=nothing,
                                     plot_size=(1600, 440),
                                     dpi=150,
                                     clean=false)
    nx, ny, nz = size(p)
    axes = _axes_limits(nx, ny, nz; L=L)
    z_mid = nz ÷ 2
    y_mid = ny ÷ 2
    x_mid = nx ÷ 2

    plot_clims = isnothing(clims) ? extrema(p) : clims

    base_opts = (
        c=:viridis,
        aspect_ratio=:equal,
        clims=plot_clims,
        xlims=axes.xlims,
        ylims=axes.ylims,
        xlabel="",
        ylabel="",
        titlefont=font(14),
        tickfont=font(10),
        legend=false,
        grid=false,
        background_color=:white,
        size=plot_size,
        dpi=dpi
    )

    if clean
        base_opts = merge(base_opts, (framestyle=:none, ticks=false))
    else
        base_opts = merge(base_opts, (framestyle=:box,))
    end

    p1 = heatmap(axes.xcoords, axes.ycoords, p[:, :, z_mid];
                 title="$(title_prefix) — XY z=$(z_mid)",
                 xlabel="X", ylabel="Y", base_opts...)

    p2 = heatmap(axes.xcoords, axes.zcoords, p[:, y_mid, :];
                 title="$(title_prefix) — XZ y=$(y_mid)",
                 xlabel="X", ylabel="Z", base_opts...)

    p3 = heatmap(axes.ycoords, axes.zcoords, p[x_mid, :, :];
                 title="$(title_prefix) — YZ x=$(x_mid)",
                 xlabel="Y", ylabel="Z", base_opts...)

    plot(p1, p2, p3, layout=(1, 3), size=plot_size, dpi=dpi)
end

"""
Load and visualise pressure from HDF5 file in one step
"""
function visualise_from_hdf5(filename::String, step::Int; clims=nothing, field::Symbol=:pressure)
    scalar, time, label = load_hdf5_scalar(filename, step; field=field)
    meta = load_hdf5_metadata(filename)
    L = meta.L

    println("Loaded $(label) at step $(step) time=$(time)")
    visualise_pressure_slices(scalar; title_prefix="$(label) t=$(round(time, digits=3))", L=L, clims=clims)
end

"""
Create an animation from all timesteps in an HDF5 file
Generates frames and creates a GIF
"""
function animate_hdf5_pressure(filename::String; output_file="pressureanimation.gif",
                               fps=24, clims=nothing, cut=0, start_index=1, end_index=nothing,
                               plot_size=(1600, 440), dpi=150, clean=true, optimize=true,
                               field::Symbol=:pressure)
    steps = list_hdf5_steps(filename)
    println("Found $(length(steps)) steps")

    if isempty(steps)
        error("No timesteps found in $(filename)")
    end

    start_index = clamp(start_index, 1, length(steps))
    end_index = isnothing(end_index) ? length(steps) : clamp(end_index, start_index, length(steps))
    steps = steps[start_index:end_index]

    if cut > 0
        if cut >= length(steps)
            error("Cannot cut $(cut) steps from end; only $(length(steps)) steps available")
        end
        steps = steps[1:end-cut]
        println("Using $(length(steps)) steps after cutting $(cut) from the end")
    end

    meta = load_hdf5_metadata(filename)
    L = meta.L

    if isnothing(clims)
        println("Computing global clims (sampling up to 50 steps to speed up)")
        clims = compute_global_clims(filename; sample_steps=50, steps_to_use=steps, field=field)
        println("Global clims: $(clims)")
    end

    anim = @animate for step in steps
        scalar, time, label = load_hdf5_scalar(filename, step; field=field)
        visualise_pressure_slices(scalar;
                                  title_prefix="$(label) t=$(round(time, digits=3))",
                                  L=L,
                                  clims=clims,
                                  plot_size=plot_size,
                                  dpi=dpi,
                                  clean=clean)
    end

    gif(anim, output_file, fps=fps)

    if optimize && !isempty(output_file) && Sys.which("gifsicle") !== nothing
        println("Optimizing GIF for web with gifsicle")
        try
            run(`gifsicle -O3 --colors 256 -o $(output_file) $(output_file)`)
        catch e
            @warn "Failed to optimize GIF with gifsicle" error=e
        end
    end

    println("Animation saved to $(output_file)")
end

