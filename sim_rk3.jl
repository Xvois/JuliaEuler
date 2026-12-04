# The rk3 scheme (--scheme rk3): third-order upwind advection, three-stage Runge-Kutta in time.
#
# The default scheme in sim.jl steps with forward Euler and second-order central advection. Forward Euler on a centred
# advection term adds a negative diffusion of about |u|^2 dt / 2, so the viscosity eta has to be
# larger than that for the run to stay stable, which caps the Reynolds number. Here the advection
# is the third-order upwind-biased difference (fourth-order central plus a fourth-derivative term
# that only acts near the grid scale), stepped with the three-stage strong-stability-preserving
# Runge-Kutta scheme, and projected once per step. Near the walls, where the five-point stencil
# does not fit, it falls back to the central difference of sim.jl.

# a d f/ds, third-order upwind, from five points f(-2..2)
# (explicit products: `6f0` would read as the literal 6.0f0)
@inline up3(fm2, fm1, fc, fp1, fp2, a, ih12) =
    a * (-fp2 + 8 * fp1 - 8 * fm1 + fm2) * ih12 + abs(a) * (fp2 - 4 * fp1 + 6 * fc - 4 * fm1 + fm2) * ih12
@inline cen2(fm1, fp1, a, ih2) = a * (fp1 - fm1) * ih2

@kernel function rhs_u!(R, @Const(u), @Const(v), @Const(w), ih2, ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= x <= N && 2 <= y <= N-1 && 2 <= z <= N-1
        a = u[x,y,z]
        b = T(0.25) * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
        c = T(0.25) * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
        ax = 3 <= x <= N-1 ? up3(u[x-2,y,z], u[x-1,y,z], a, u[x+1,y,z], u[x+2,y,z], a, ih12) : cen2(u[x-1,y,z], u[x+1,y,z], a, ih2)
        ay = 3 <= y <= N-2 ? up3(u[x,y-2,z], u[x,y-1,z], a, u[x,y+1,z], u[x,y+2,z], b, ih12) : cen2(u[x,y-1,z], u[x,y+1,z], b, ih2)
        az = 3 <= z <= N-2 ? up3(u[x,y,z-2], u[x,y,z-1], a, u[x,y,z+1], u[x,y,z+2], c, ih12) : cen2(u[x,y,z-1], u[x,y,z+1], c, ih2)
        lap = (u[x+1,y,z] + u[x-1,y,z] + u[x,y+1,z] + u[x,y-1,z] + u[x,y,z+1] + u[x,y,z-1] - 6a) * ihh
        R[x,y,z] = -(ax + ay + az) + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

@kernel function rhs_v!(R, @Const(u), @Const(v), @Const(w), ih2, ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N && 2 <= z <= N-1
        a = T(0.25) * (u[x,y-1,z] + u[x+1,y-1,z] + u[x,y,z] + u[x+1,y,z])
        b = v[x,y,z]
        c = T(0.25) * (w[x,y-1,z] + w[x,y-1,z+1] + w[x,y,z] + w[x,y,z+1])
        ax = 3 <= x <= N-2 ? up3(v[x-2,y,z], v[x-1,y,z], b, v[x+1,y,z], v[x+2,y,z], a, ih12) : cen2(v[x-1,y,z], v[x+1,y,z], a, ih2)
        ay = 3 <= y <= N-1 ? up3(v[x,y-2,z], v[x,y-1,z], b, v[x,y+1,z], v[x,y+2,z], b, ih12) : cen2(v[x,y-1,z], v[x,y+1,z], b, ih2)
        az = 3 <= z <= N-2 ? up3(v[x,y,z-2], v[x,y,z-1], b, v[x,y,z+1], v[x,y,z+2], c, ih12) : cen2(v[x,y,z-1], v[x,y,z+1], c, ih2)
        lap = (v[x+1,y,z] + v[x-1,y,z] + v[x,y+1,z] + v[x,y-1,z] + v[x,y,z+1] + v[x,y,z-1] - 6b) * ihh
        R[x,y,z] = -(ax + ay + az) + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

@kernel function rhs_w!(R, @Const(u), @Const(v), @Const(w), ih2, ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N-1 && 2 <= z <= N
        a = T(0.25) * (u[x,y,z-1] + u[x+1,y,z-1] + u[x,y,z] + u[x+1,y,z])
        b = T(0.25) * (v[x,y,z-1] + v[x,y+1,z-1] + v[x,y,z] + v[x,y+1,z])
        c = w[x,y,z]
        ax = 3 <= x <= N-2 ? up3(w[x-2,y,z], w[x-1,y,z], c, w[x+1,y,z], w[x+2,y,z], a, ih12) : cen2(w[x-1,y,z], w[x+1,y,z], a, ih2)
        ay = 3 <= y <= N-2 ? up3(w[x,y-2,z], w[x,y-1,z], c, w[x,y+1,z], w[x,y+2,z], b, ih12) : cen2(w[x,y-1,z], w[x,y+1,z], b, ih2)
        az = 3 <= z <= N-1 ? up3(w[x,y,z-2], w[x,y,z-1], c, w[x,y,z+1], w[x,y,z+2], c, ih12) : cen2(w[x,y,z-1], w[x,y,z+1], c, ih2)
        lap = (w[x+1,y,z] + w[x-1,y,z] + w[x,y+1,z] + w[x,y-1,z] + w[x,y,z+1] + w[x,y,z-1] - 6c) * ihh
        R[x,y,z] = -(ax + ay + az) + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

const RK = Ref{Any}(nothing)

function rhs!(R, U, V, W, h, eta)
    T = eltype(U); N = size(U, 2); be = get_backend(U)
    args = (T(0.5) / h, T(1) / (12h), T(1) / (h * h), eta, N)
    rhs_u!(be)(R[1], U, V, W, args...; ndrange=size(U))
    rhs_v!(be)(R[2], U, V, W, args...; ndrange=size(V))
    rhs_w!(be)(R[3], U, V, W, args...; ndrange=size(W))
end

# Make the velocity divergence-free: the exact cosine-transform solve on the GPU
# (pressure_dct.jl), the Jacobi iteration of sim.jl on the CPU.
function project!(U, V, W, P, dt, h)
    if isdefined(Main, :resolve_pressure_dct!) && !(U isa Array)
        resolve_pressure_dct!(U, V, W, P, h, h, h, dt)
    else
        resolve_pressure!(U, V, W, P, h, h, h, dt, Main.PRESSURE_TOL, Main.PRESSURE_ITERS)
    end
    correct_velocity!(U, V, W, P, h, h, h, dt)
end

# One SSP-RK3 step of advection and diffusion, then one projection.
function rk3_step!(U, V, W, P, dt, h, eta)
    if RK[] === nothing
        RK[] = (R=(similar(U), similar(V), similar(W)), Z=(similar(U), similar(V), similar(W)))
    end
    R, Z = RK[].R, RK[].Z
    F = (U, V, W)
    for c in 1:3; copyto!(Z[c], F[c]); end
    rhs!(R, U, V, W, h, eta)
    for c in 1:3; F[c] .+= dt .* R[c]; end
    enforce_boundary!(U, V, W)
    rhs!(R, U, V, W, h, eta)
    for c in 1:3; F[c] .= 0.75f0 .* Z[c] .+ 0.25f0 .* (F[c] .+ dt .* R[c]); end
    enforce_boundary!(U, V, W)
    rhs!(R, U, V, W, h, eta)
    for c in 1:3; F[c] .= (1f0 / 3) .* Z[c] .+ (2f0 / 3) .* (F[c] .+ dt .* R[c]); end
    enforce_boundary!(U, V, W)
    project!(U, V, W, P, dt, h)
end
