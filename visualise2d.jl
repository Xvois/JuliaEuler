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
function compute_global_clims(filename::String; sample_steps::Int=50, steps_to_use::Union{Nothing,Vector{Int}}=nothing)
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
function visualise_pressure_slices(p::AbstractArray{<:Real,3}; title_prefix="Pressure", L=nothing, clims=nothing)
    nx, ny, nz = size(p)
    axes = _axes_limits(nx, ny, nz; L=L)
    z_mid = nz ÷ 2
    y_mid = ny ÷ 2
    x_mid = nx ÷ 2

    plot_clims = isnothing(clims) ? extrema(p) : clims

    p1 = heatmap(axes.xcoords, axes.ycoords, p[:, :, z_mid], title="$(title_prefix) — XY z=$(z_mid)",
                 xlabel="X", ylabel="Y", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.xlims, ylims=axes.ylims)

    p2 = heatmap(axes.xcoords, axes.zcoords, p[:, y_mid, :], title="$(title_prefix) — XZ y=$(y_mid)",
                 xlabel="X", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.xlims, ylims=axes.zlims)

    p3 = heatmap(axes.ycoords, axes.zcoords, p[x_mid, :, :], title="$(title_prefix) — YZ x=$(x_mid)",
                 xlabel="Y", ylabel="Z", c=:viridis, aspect_ratio=:equal, clims=plot_clims,
                 xlims=axes.ylims, ylims=axes.zlims)

    plot(p1, p2, p3, layout=(1, 3), size=(1200, 420))
end

"""
Load and visualise pressure from HDF5 file in one step
"""
function visualise_from_hdf5(filename::String, step::Int; clims=nothing)
    p, time = load_hdf5_pressure(filename, step)
    meta = load_hdf5_metadata(filename)
    L = meta.L

    println("Loaded step $(step) at time $(time)")
    visualise_pressure_slices(p; title_prefix="Pressure t=$(round(time, digits=3))", L=L, clims=clims)
end

"""
Create an animation from all timesteps in an HDF5 file
Generates frames and creates a GIF
"""
function animate_hdf5_pressure(filename::String; output_file="pressureanimationgif",
                               fps=10, clims=nothing, cut=0)
    steps = list_hdf5_steps(filename)
    println("Found $(length(steps)) steps")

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
        clims = compute_global_clims(filename; sample_steps=50, steps_to_use=steps)
        println("Global clims: $(clims)")
    end

    anim = @animate for step in steps
        p, time = load_hdf5_pressure(filename, step)
        visualise_pressure_slices(p; title_prefix="Pressure t=$(round(time, digits=3))", L=L, clims=clims)
    end

    gif(anim, output_file, fps=fps)
    println("Animation saved to $(output_file)")
end

