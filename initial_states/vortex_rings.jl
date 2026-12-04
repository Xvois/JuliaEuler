"""
Initialize one or more vortex rings from their Biot-Savart velocity.

Each ring is a closed vortex filament of circulation Γ with a smoothed core of radius a (the
Rosenhead-Moore kernel), so the velocity at a point x is

    u(x) = Γ/4π ∮ dl' × (x - x') / (|x - x'|² + a²)^(3/2)

summed over the filament. A ring travels along its `normal`. The radius carries a small wobble in
a few azimuthal modes, the seed for the instabilities a real ring develops. Positions are measured
from the walls, in [0, L].

    rings = [(centre=(x, y, z), normal=(nx, ny, nz), radius=R, core=a, circulation=Γ), ...]
"""
function init_vortex_rings!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3}, rings;
                            points::Int=192, wobble::Real=0.02, seed::Int=7) where {TF<:AbstractFloat}
    N = size(u, 1) - 1
    h = Float64(Main.L) / N
    face(i) = (i - 1) * h
    centre(i) = (i - 0.5) * h

    # filament points and segment vectors for every ring
    xs, dls, a2s, gs = Vector{NTuple{3,Float64}}[], Vector{NTuple{3,Float64}}[], Float64[], Float64[]
    state = UInt64(seed)
    rand01() = (state = state * 6364136223846793005 + 1442695040888963407; Float64(state >> 11) / 2.0^53)
    for ring in rings
        n = collect(Float64.(ring.normal)); n ./= sqrt(sum(abs2, n))
        helper = abs(n[1]) < 0.9 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0]
        e1 = helper .- n .* sum(helper .* n); e1 ./= sqrt(sum(abs2, e1))
        e2 = [n[2]*e1[3] - n[3]*e1[2], n[3]*e1[1] - n[1]*e1[3], n[1]*e1[2] - n[2]*e1[1]]  # e1 × e2 = n
        modes = [(m, wobble * (0.5 + 0.5 * rand01()), 2π * rand01()) for m in 3:8]
        c = collect(Float64.(ring.centre))
        pos(φ) = begin
            r = ring.radius * (1 + sum(amp * cos(m * φ + ph) for (m, amp, ph) in modes) / length(modes))
            c .+ r .* (cos(φ) .* e1 .+ sin(φ) .* e2)
        end
        P = [pos(2π * (j - 1) / points) for j in 1:points]
        push!(xs, [Tuple(0.5 .* (P[j] .+ P[mod1(j + 1, points)])) for j in 1:points])  # segment midpoints
        push!(dls, [Tuple(P[mod1(j + 1, points)] .- P[j]) for j in 1:points])
        push!(a2s, Float64(ring.core)^2)
        push!(gs, Float64(ring.circulation))
    end

    function velocity(px, py, pz)
        ux = uy = uz = 0.0
        for r in eachindex(xs)
            a2, s = a2s[r], gs[r] / (4π)
            for j in eachindex(xs[r])
                qx, qy, qz = px - xs[r][j][1], py - xs[r][j][2], pz - xs[r][j][3]
                lx, ly, lz = dls[r][j]
                inv = s / (qx*qx + qy*qy + qz*qz + a2)^1.5
                ux += (ly*qz - lz*qy) * inv
                uy += (lz*qx - lx*qz) * inv
                uz += (lx*qy - ly*qx) * inv
            end
        end
        return ux, uy, uz
    end

    Threads.@threads for z in 1:N+1
        @inbounds for y in 1:N+1, x in 1:N+1
            if x <= N+1 && y <= N && z <= N
                u[x,y,z] = TF(velocity(face(x), centre(y), centre(z))[1])
            end
            if x <= N && y <= N+1 && z <= N
                v[x,y,z] = TF(velocity(centre(x), face(y), centre(z))[2])
            end
            if x <= N && y <= N && z <= N+1
                w[x,y,z] = TF(velocity(centre(x), centre(y), face(z))[3])
            end
        end
    end

    enforce_boundary!(u, v, w)
end
