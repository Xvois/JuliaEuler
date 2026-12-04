"""
Initialize one or more vortex rings from their Biot-Savart velocity.

Each ring is a closed vortex filament of circulation Γ with a smoothed core of radius a (the
Rosenhead-Moore kernel), so the velocity at a point x is

    u(x) = Γ/4π ∮ dl' × (x - x') / (|x - x'|² + a²)^(3/2)

summed over the filament. A ring travels along its `normal`. Positions are measured from the walls,
in [0, L]. A real ring is never perfectly round, and the shape it starts with seeds the
instabilities it develops, so the filament is perturbed in one of two ways:

- `wobble`: the radius carries a small wobble in the azimuthal modes 3 to 8 (the default);
- `noise`: if > 0, the filament is instead displaced radially and along the normal by a random sum
  of modes 2 to 40, with amplitudes falling as 1/sqrt(m) and an rms displacement of `noise` in each
  direction. This seeds the short waves that break colliding rings up.

The sum runs as a KernelAbstractions kernel on the run's backend, so on the GPU it takes seconds
even on large grids.

    rings = [(centre=(x, y, z), normal=(nx, ny, nz), radius=R, core=a, circulation=Γ), ...]
"""
function init_vortex_rings!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3}, rings;
                            points::Int=192, wobble::Real=0.02, noise::Real=0.0, seed::Int=7) where {TF<:AbstractFloat}
    N = size(u, 1) - 1
    h = Float64(Main.L) / N

    # filament segment midpoints, segment vectors, core² and Γ/4π, one row per segment
    rows = NTuple{8,Float64}[]
    state = UInt64(seed)
    rand01() = (state = state * 6364136223846793005 + 1442695040888963407; Float64(state >> 11) / 2.0^53)
    for ring in rings
        n = collect(Float64.(ring.normal)); n ./= sqrt(sum(abs2, n))
        helper = abs(n[1]) < 0.9 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0]
        e1 = helper .- n .* sum(helper .* n); e1 ./= sqrt(sum(abs2, e1))
        e2 = [n[2]*e1[3] - n[3]*e1[2], n[3]*e1[1] - n[1]*e1[3], n[1]*e1[2] - n[2]*e1[1]]  # e1 × e2 = n
        c = collect(Float64.(ring.centre))
        if noise > 0
            ms = 2:40
            ar = [rand01() / sqrt(m) for m in ms]; an = [rand01() / sqrt(m) for m in ms]
            pr = [2π * rand01() for m in ms]; pn = [2π * rand01() for m in ms]
            sr = noise / sqrt(sum(abs2, ar) / 2); sn = noise / sqrt(sum(abs2, an) / 2)
            pos = φ -> begin
                dr = sr * sum(ar[i] * cos(m * φ + pr[i]) for (i, m) in enumerate(ms))
                dn = sn * sum(an[i] * cos(m * φ + pn[i]) for (i, m) in enumerate(ms))
                c .+ (ring.radius + dr) .* (cos(φ) .* e1 .+ sin(φ) .* e2) .+ dn .* n
            end
        else
            modes = [(m, wobble * (0.5 + 0.5 * rand01()), 2π * rand01()) for m in 3:8]
            pos = φ -> begin
                r = ring.radius * (1 + sum(amp * cos(m * φ + ph) for (m, amp, ph) in modes) / length(modes))
                c .+ r .* (cos(φ) .* e1 .+ sin(φ) .* e2)
            end
        end
        P = [pos(2π * (j - 1) / points) for j in 1:points]
        for j in 1:points
            mid = 0.5 .* (P[j] .+ P[mod1(j + 1, points)])
            dl = P[mod1(j + 1, points)] .- P[j]
            push!(rows, (mid..., dl..., Float64(ring.core)^2, Float64(ring.circulation) / (4π)))
        end
    end

    seg = Main.to_backend(TF[r[k] for r in rows, k in 1:8])
    for (F, comp) in ((u, 1), (v, 2), (w, 3))
        G = Main.to_backend(zeros(TF, size(F)))
        biot_savart_kernel!(get_backend(G))(G, seg, TF(h), comp; ndrange=size(G))
        copyto!(F, Array(G))
    end

    enforce_boundary!(u, v, w)
end

# One velocity component on its staggered faces: comp 1 is u on x-faces, 2 is v, 3 is w.
@kernel function biot_savart_kernel!(G, @Const(seg), h, comp::Int)
    i, j, k = @index(Global, NTuple)
    TF = eltype(G)
    half = TF(0.5)
    px = comp == 1 ? (i - 1) * h : (i - half) * h
    py = comp == 2 ? (j - 1) * h : (j - half) * h
    pz = comp == 3 ? (k - 1) * h : (k - half) * h
    acc = zero(TF)
    for q in 1:size(seg, 1)
        @inbounds begin
            qx = px - seg[q, 1]; qy = py - seg[q, 2]; qz = pz - seg[q, 3]
            lx = seg[q, 4]; ly = seg[q, 5]; lz = seg[q, 6]
            r2 = qx * qx + qy * qy + qz * qz + seg[q, 7]
            inv = seg[q, 8] / (r2 * sqrt(r2))
        end
        acc += (comp == 1 ? ly * qz - lz * qy : comp == 2 ? lz * qx - lx * qz : lx * qy - ly * qx) * inv
    end
    @inbounds G[i, j, k] = acc
end
