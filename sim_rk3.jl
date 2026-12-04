# The rk3 scheme (--scheme rk3, GPU only): third-order upwind advection, three-stage Runge-Kutta in
# time, an exact pressure solve, and free-slip walls by reflection.
#
# The default scheme in sim.jl steps with forward Euler and second-order central advection. Forward
# Euler on a centred advection term adds a negative diffusion of about |u|^2 dt / 2, so the
# viscosity eta has to be larger than that for the run to stay stable, which caps the Reynolds
# number. Here the advection is the third-order upwind-biased difference (fourth-order central plus
# a fourth-derivative term that only acts near the grid scale), stepped with the three-stage
# strong-stability-preserving Runge-Kutta scheme, and projected once per step.
#
# Walls. sim.jl treats the outermost layer of cells as copies of their neighbours and solves the
# pressure only inside them, which leaves the faces next to that layer uncorrected. Here every cell
# is part of the flow and the walls are the outer faces, u[1] and u[N+1] (likewise v, w). A free-slip
# wall is a mirror: across it the normal velocity changes sign and the tangential velocity and the
# pressure do not. So stencils that reach past a wall read the mirrored value, and the pressure is
# solved over all cells with zero normal gradient (pressure_dct.jl). The Taylor-Green vortex is
# symmetric about exactly these planes, so in this box it is the periodic Taylor-Green flow.

# a d f/ds, third-order upwind, from five points f(-2..2)
# (explicit products: `6f0` would read as the literal 6.0f0)
@inline up3(fm2, fm1, fc, fp1, fp2, a, ih12) =
    a * (-fp2 + 8 * fp1 - 8 * fm1 + fm2) * ih12 + abs(a) * (fp2 - 4 * fp1 + 6 * fc - 4 * fm1 + fm2) * ih12

# Mirror indices. Cells 1..N: the cell past a wall is the cell's own mirror image (even).
@inline rc(j, N) = j < 1 ? 1 - j : (j > N ? 2N + 1 - j : j)
# Faces 1..N+1 with the walls on faces 1 and N+1: index and sign of the mirrored normal velocity (odd).
@inline rf(i, N) = i < 1 ? 2 - i : (i > N + 1 ? 2N + 2 - i : i)
@inline sf(i, N) = (i < 1 || i > N + 1) ? -1 : 1

# u lives on x-faces (N+1, N, N): normal in x, tangential in y and z
@kernel function rhs_u!(R, @Const(u), @Const(v), @Const(w), ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= x <= N
        a = u[x,y,z]
        b = T(0.25) * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
        c = T(0.25) * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
        X(i) = sf(i, N) * u[rf(i, N), y, z]
        Y(j) = u[x, rc(j, N), z]
        Z(k) = u[x, y, rc(k, N)]
        adv = up3(X(x-2), X(x-1), a, X(x+1), X(x+2), a, ih12) +
              up3(Y(y-2), Y(y-1), a, Y(y+1), Y(y+2), b, ih12) +
              up3(Z(z-2), Z(z-1), a, Z(z+1), Z(z+2), c, ih12)
        lap = (X(x+1) + X(x-1) + Y(y+1) + Y(y-1) + Z(z+1) + Z(z-1) - 6a) * ihh
        R[x,y,z] = -adv + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

# v lives on y-faces (N, N+1, N)
@kernel function rhs_v!(R, @Const(u), @Const(v), @Const(w), ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= y <= N
        a = T(0.25) * (u[x,y-1,z] + u[x+1,y-1,z] + u[x,y,z] + u[x+1,y,z])
        b = v[x,y,z]
        c = T(0.25) * (w[x,y-1,z] + w[x,y-1,z+1] + w[x,y,z] + w[x,y,z+1])
        X(i) = v[rc(i, N), y, z]
        Y(j) = sf(j, N) * v[x, rf(j, N), z]
        Z(k) = v[x, y, rc(k, N)]
        adv = up3(X(x-2), X(x-1), b, X(x+1), X(x+2), a, ih12) +
              up3(Y(y-2), Y(y-1), b, Y(y+1), Y(y+2), b, ih12) +
              up3(Z(z-2), Z(z-1), b, Z(z+1), Z(z+2), c, ih12)
        lap = (X(x+1) + X(x-1) + Y(y+1) + Y(y-1) + Z(z+1) + Z(z-1) - 6b) * ihh
        R[x,y,z] = -adv + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

# w lives on z-faces (N, N, N+1)
@kernel function rhs_w!(R, @Const(u), @Const(v), @Const(w), ih12, ihh, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds if 2 <= z <= N
        a = T(0.25) * (u[x,y,z-1] + u[x+1,y,z-1] + u[x,y,z] + u[x+1,y,z])
        b = T(0.25) * (v[x,y,z-1] + v[x,y+1,z-1] + v[x,y,z] + v[x,y+1,z])
        c = w[x,y,z]
        X(i) = w[rc(i, N), y, z]
        Y(j) = w[x, rc(j, N), z]
        Z(k) = sf(k, N) * w[x, y, rf(k, N)]
        adv = up3(X(x-2), X(x-1), c, X(x+1), X(x+2), a, ih12) +
              up3(Y(y-2), Y(y-1), c, Y(y+1), Y(y+2), b, ih12) +
              up3(Z(z-2), Z(z-1), c, Z(z+1), Z(z+2), c, ih12)
        lap = (X(x+1) + X(x-1) + Y(y+1) + Y(y-1) + Z(z+1) + Z(z-1) - 6c) * ihh
        R[x,y,z] = -adv + eta * lap
    else
        R[x,y,z] = zero(T)
    end
end

# Advection of a dye c held at cell centres: dc/dt = -u . grad c, mirrored at the walls. No
# diffusion term; the upwind term smooths the dye at the grid scale.
@kernel function rhs_dye!(R, @Const(c), @Const(u), @Const(v), @Const(w), ih12, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(R)
    @inbounds begin
        a = T(0.5) * (u[x,y,z] + u[x+1,y,z])
        b = T(0.5) * (v[x,y,z] + v[x,y+1,z])
        d = T(0.5) * (w[x,y,z] + w[x,y,z+1])
        f = c[x,y,z]
        X(i) = c[rc(i, N), y, z]
        Y(j) = c[x, rc(j, N), z]
        Z(k) = c[x, y, rc(k, N)]
        R[x,y,z] = -(up3(X(x-2), X(x-1), f, X(x+1), X(x+2), a, ih12) +
                     up3(Y(y-2), Y(y-1), f, Y(y+1), Y(y+2), b, ih12) +
                     up3(Z(z-2), Z(z-1), f, Z(z+1), Z(z+2), d, ih12))
    end
end

# Boussinesq buoyancy from the dye: a dye of +1 is heavy, -1 light, and the vertical momentum gets
# -g c, with c averaged onto the w faces.
@kernel function buoyancy!(Rw, @Const(c), g, N::Int)
    x, y, z = @index(Global, NTuple)
    @inbounds if 2 <= z <= N
        Rw[x,y,z] -= g * eltype(Rw)(0.5) * (c[x,y,z-1] + c[x,y,z])
    end
end

# Velocity divergence over dt, times h^2, in every cell: the right-hand side of the pressure equation
@kernel function divergence_all!(rhs, @Const(u), @Const(v), @Const(w), s)
    x, y, z = @index(Global, NTuple)
    @inbounds rhs[x,y,z] = s * ((u[x+1,y,z] - u[x,y,z]) + (v[x,y+1,z] - v[x,y,z]) + (w[x,y,z+1] - w[x,y,z]))
end

# Subtract dt grad p on every face between two cells; the wall faces stay at zero
@kernel function correct_all!(u, v, w, @Const(p), s)
    x, y, z = @index(Global, NTuple)
    @inbounds begin
        x >= 2 && (u[x,y,z] -= s * (p[x,y,z] - p[x-1,y,z]))
        y >= 2 && (v[x,y,z] -= s * (p[x,y,z] - p[x,y-1,z]))
        z >= 2 && (w[x,y,z] -= s * (p[x,y,z] - p[x,y,z-1]))
    end
end

const RK = Ref{Any}(nothing)
const RK_DYE = Ref{Any}(nothing)

function rhs!(R, U, V, W, h, eta)
    T = eltype(U); N = size(U, 2); be = get_backend(U)
    args = (T(1) / (12h), T(1) / (h * h), eta, N)
    rhs_u!(be)(R[1], U, V, W, args...; ndrange=size(U))
    rhs_v!(be)(R[2], U, V, W, args...; ndrange=size(V))
    rhs_w!(be)(R[3], U, V, W, args...; ndrange=size(W))
end

# Make the velocity divergence-free with the exact cosine-transform solve over all cells.
function project!(U, V, W, P, dt, h)
    T = eltype(U); N = size(P, 1); be = get_backend(P)
    S = dct_solver(N)
    divergence_all!(be)(S.rhs, U, V, W, T(h / dt); ndrange=(N, N, N))
    solve_neumann!(P, S)
    correct_all!(be)(U, V, W, P, T(dt / h); ndrange=(N, N, N))
end

# Zero the wall faces: the only boundary condition the mirrored stencils need set
function walls!(U, V, W)
    U[1, :, :] .= 0; U[end, :, :] .= 0
    V[:, 1, :] .= 0; V[:, end, :] .= 0
    W[:, :, 1] .= 0; W[:, :, end] .= 0
end

# One SSP-RK3 step of advection and diffusion, then one projection. A dye at cell centres, if
# given, is carried along with the same stages; with gravity > 0 it also sets the density.
function rk3_step!(U, V, W, P, dt, h, eta; dye=nothing, gravity=0)
    U isa Array && error("--scheme rk3 runs on the GPU only (--backend gpu)")
    if RK[] === nothing
        RK[] = (R=(similar(U), similar(V), similar(W)), Z=(similar(U), similar(V), similar(W)))
    end
    R, Z = RK[].R, RK[].Z
    F = (U, V, W)
    T = eltype(U); N = size(U, 2)
    walls!(U, V, W)
    if dye !== nothing
        RK_DYE[] === nothing && (RK_DYE[] = (R=similar(dye), Z=similar(dye)))
        Rc, Zc = RK_DYE[].R, RK_DYE[].Z
        dye_rhs!() = rhs_dye!(get_backend(dye))(Rc, dye, U, V, W, T(1) / (12h), N; ndrange=size(dye))
        copyto!(Zc, dye)
    end
    function vel_rhs!()
        rhs!(R, U, V, W, h, eta)
        if dye !== nothing && gravity != 0
            buoyancy!(get_backend(W))(R[3], dye, T(gravity), N; ndrange=size(W))
        end
    end
    for c in 1:3; copyto!(Z[c], F[c]); end
    dye === nothing || dye_rhs!()
    vel_rhs!()
    for c in 1:3; F[c] .+= dt .* R[c]; end
    dye === nothing || (dye .+= dt .* Rc)
    dye === nothing || dye_rhs!()
    vel_rhs!()
    for c in 1:3; F[c] .= 0.75f0 .* Z[c] .+ 0.25f0 .* (F[c] .+ dt .* R[c]); end
    dye === nothing || (dye .= 0.75f0 .* Zc .+ 0.25f0 .* (dye .+ dt .* Rc))
    dye === nothing || dye_rhs!()
    vel_rhs!()
    for c in 1:3; F[c] .= (1f0 / 3) .* Z[c] .+ (2f0 / 3) .* (F[c] .+ dt .* R[c]); end
    dye === nothing || (dye .= (1f0 / 3) .* Zc .+ (2f0 / 3) .* (dye .+ dt .* Rc))
    project!(U, V, W, P, dt, h)
end
