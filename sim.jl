using HDF5
using Statistics: mean
using KernelAbstractions

const BOUNDARY_SPONGE_LAYERS = 4
const BOUNDARY_SPONGE_STRENGTH = 0.05

"""
File to calculate simulation data for incompressible Euler equations

Every update is a KernelAbstractions kernel, so the same code runs on CPU threads when the fields
are Arrays and on the GPU when they are CuArrays. Scratch arrays live in a workspace that is made
once per field size and backend.
"""

const WORKSPACE = Ref{Any}(nothing)

# Scratch arrays shared by the steps: new velocities, the pressure iterate, the right-hand side
# and the per-cell residual. Made with similar(u), so they live where the fields live.
function workspace(u::AbstractArray{T,3}) where {T}
    N = size(u, 2)
    ws = WORKSPACE[]
    if ws === nothing || size(ws.p_new) != (N, N, N) || typeof(ws.un) != typeof(u)
        ws = (un = similar(u, N+1, N, N), vn = similar(u, N, N+1, N), wn = similar(u, N, N, N+1),
              p_new = similar(u, N, N, N), rhs = similar(u, N, N, N), res = similar(u, N, N, N))
        WORKSPACE[] = ws
    end
    return ws
end

"""
Compute a stable timestep based on CFL advection and optional diffusion limits
"""
function compute_dt(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3},
                    dx::T, dy::T, dz::T; cfl::T=T(0.45), dt_min::T=T(1e-6), dt_max::T=T(1.0),
                    eta::T=T(0), diff_cfl::T=T(0.25), dt_prev::T=T(0), max_growth::T=T(1.1)) where {T<:AbstractFloat}
    h = min(dx, dy, dz)
    max_vel = max(maximum(abs, u), maximum(abs, v), maximum(abs, w))
    dt_adv = max_vel == 0 ? dt_max : cfl * h / max_vel
    dt = dt_adv

    if eta > 0
        dt_diff = diff_cfl * h * h / eta
        dt = min(dt, dt_diff)
    end

    if dt_prev > 0
        dt = min(dt, dt_prev * max_growth)
    end

    return clamp(dt, dt_min, dt_max)
end

function enforce_boundary!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}) where {T<:AbstractFloat}
    # Free-slip walls on a staggered grid:
    # - normal component is zero on each domain face
    # - tangential components use zero-normal-gradient (copy nearest interior value)
    z = zero(T)

    # x-normal faces
    u[1,:,:] .= z
    u[end,:,:] .= z
    u[:,1,:] .= @view u[:,2,:]
    u[:,end,:] .= @view u[:,end-1,:]
    u[:,:,1] .= @view u[:,:,2]
    u[:,:,end] .= @view u[:,:,end-1]

    # y-normal faces
    v[1,:,:] .= @view v[2,:,:]
    v[end,:,:] .= @view v[end-1,:,:]
    v[:,1,:] .= z
    v[:,end,:] .= z
    v[:,:,1] .= @view v[:,:,2]
    v[:,:,end] .= @view v[:,:,end-1]

    # z-normal faces
    w[1,:,:] .= @view w[2,:,:]
    w[end,:,:] .= @view w[end-1,:,:]
    w[:,1,:] .= @view w[:,2,:]
    w[:,end,:] .= @view w[:,end-1,:]
    w[:,:,1] .= z
    w[:,:,end] .= z
end

@kernel function sponge_kernel!(a, layers::Int, strength)
    i, j, k = @index(Global, NTuple)
    T = eltype(a)
    sx, sy, sz = size(a)
    d = min(min(i - 1, sx - i), min(min(j - 1, sy - j), min(k - 1, sz - k)))
    if d < layers
        # Linear ramp: strongest damping at the wall, zero at the interior edge of sponge
        ramp = (T(layers) - T(d)) / T(layers)
        @inbounds a[i, j, k] *= max(zero(T), one(T) - strength * ramp)
    end
end

function apply_boundary_sponge!(a::AbstractArray{T,3}; layers::Int=BOUNDARY_SPONGE_LAYERS,
                                strength::T=T(BOUNDARY_SPONGE_STRENGTH)) where {T<:AbstractFloat}
    if layers <= 0 || strength <= zero(T)
        return
    end
    sponge_kernel!(get_backend(a))(a, layers, strength; ndrange=size(a))
end

function damp_boundaries!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3};
                          layers::Int=BOUNDARY_SPONGE_LAYERS,
                          strength::T=T(BOUNDARY_SPONGE_STRENGTH)) where {T<:AbstractFloat}
    apply_boundary_sponge!(u; layers=layers, strength=strength)
    apply_boundary_sponge!(v; layers=layers, strength=strength)
    apply_boundary_sponge!(w; layers=layers, strength=strength)
end

# Advection and viscous diffusion for one component, read from the old fields and written to a
# new array, so every face sees the same time level. Faces outside the updated range are copied.
@kernel function advect_u_kernel!(un, @Const(u), @Const(v), @Const(w), dt, inv_2dx, inv_2dy, inv_2dz,
                                  inv_dx2, inv_dy2, inv_dz2, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(un)
    @inbounds if 2 <= x <= N && 2 <= y <= N-1 && 2 <= z <= N-1
        # Interpolate v and w to the u-face
        v_at_u = T(0.25) * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
        w_at_u = T(0.25) * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
        laplacian_u = (u[x+1,y,z] - 2*u[x,y,z] + u[x-1,y,z]) * inv_dx2 +
                      (u[x,y+1,z] - 2*u[x,y,z] + u[x,y-1,z]) * inv_dy2 +
                      (u[x,y,z+1] - 2*u[x,y,z] + u[x,y,z-1]) * inv_dz2
        un[x,y,z] = u[x,y,z] - dt * (
            u[x,y,z] * (u[x+1,y,z] - u[x-1,y,z]) * inv_2dx +
            v_at_u * (u[x,y+1,z] - u[x,y-1,z]) * inv_2dy +
            w_at_u * (u[x,y,z+1] - u[x,y,z-1]) * inv_2dz -
            eta * laplacian_u)
    else
        un[x,y,z] = u[x,y,z]
    end
end

@kernel function advect_v_kernel!(vn, @Const(u), @Const(v), @Const(w), dt, inv_2dx, inv_2dy, inv_2dz,
                                  inv_dx2, inv_dy2, inv_dz2, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(vn)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N && 2 <= z <= N-1
        u_at_v = T(0.25) * (u[x,y-1,z] + u[x+1,y-1,z] + u[x,y,z] + u[x+1,y,z])
        w_at_v = T(0.25) * (w[x,y-1,z] + w[x,y-1,z+1] + w[x,y,z] + w[x,y,z+1])
        laplacian_v = (v[x+1,y,z] - 2*v[x,y,z] + v[x-1,y,z]) * inv_dx2 +
                      (v[x,y+1,z] - 2*v[x,y,z] + v[x,y-1,z]) * inv_dy2 +
                      (v[x,y,z+1] - 2*v[x,y,z] + v[x,y,z-1]) * inv_dz2
        vn[x,y,z] = v[x,y,z] - dt * (
            u_at_v * (v[x+1,y,z] - v[x-1,y,z]) * inv_2dx +
            v[x,y,z] * (v[x,y+1,z] - v[x,y-1,z]) * inv_2dy +
            w_at_v * (v[x,y,z+1] - v[x,y,z-1]) * inv_2dz -
            eta * laplacian_v)
    else
        vn[x,y,z] = v[x,y,z]
    end
end

@kernel function advect_w_kernel!(wn, @Const(u), @Const(v), @Const(w), dt, inv_2dx, inv_2dy, inv_2dz,
                                  inv_dx2, inv_dy2, inv_dz2, eta, N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(wn)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N-1 && 2 <= z <= N
        u_at_w = T(0.25) * (u[x,y,z-1] + u[x+1,y,z-1] + u[x,y,z] + u[x+1,y,z])
        v_at_w = T(0.25) * (v[x,y,z-1] + v[x,y+1,z-1] + v[x,y,z] + v[x,y+1,z])
        laplacian_w = (w[x+1,y,z] - 2*w[x,y,z] + w[x-1,y,z]) * inv_dx2 +
                      (w[x,y+1,z] - 2*w[x,y,z] + w[x,y-1,z]) * inv_dy2 +
                      (w[x,y,z+1] - 2*w[x,y,z] + w[x,y,z-1]) * inv_dz2
        wn[x,y,z] = w[x,y,z] - dt * (
            u_at_w * (w[x+1,y,z] - w[x-1,y,z]) * inv_2dx +
            v_at_w * (w[x,y+1,z] - w[x,y-1,z]) * inv_2dy +
            w[x,y,z] * (w[x,y,z+1] - w[x,y,z-1]) * inv_2dz -
            eta * laplacian_w)
    else
        wn[x,y,z] = w[x,y,z]
    end
end

"""
Advance the velocity by advection and diffusion only (the intermediate u*), in place.

Each component is computed from the velocities at the start of the step and written to a
scratch array, then copied back.
"""
function inplace_intermediate!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, dt::T, dx::T, dy::T, dz::T, eta::T=T(0)) where {T<:AbstractFloat}
    max_vel = max(maximum(abs, u), maximum(abs, v), maximum(abs, w))
    cfl = dt * max_vel / min(dx, dy, dz)
    if cfl > 0.5
        @warn "CFL condition violated CFL  cfl should be  05"
    end

    N = size(u, 1) - 1 # Number of cells in x-direction; u has N+1 points
    ws = workspace(u)
    backend = get_backend(u)
    args = (dt, T(0.5) / dx, T(0.5) / dy, T(0.5) / dz, T(1) / (dx * dx), T(1) / (dy * dy), T(1) / (dz * dz), eta, N)
    advect_u_kernel!(backend)(ws.un, u, v, w, args...; ndrange=size(u))
    advect_v_kernel!(backend)(ws.vn, u, v, w, args...; ndrange=size(v))
    advect_w_kernel!(backend)(ws.wn, u, v, w, args...; ndrange=size(w))
    copyto!(u, ws.un)
    copyto!(v, ws.vn)
    copyto!(w, ws.wn)

    # Enforce boundary conditions after intermediate step
    enforce_boundary!(u, v, w)
end

@kernel function divergence_rhs_kernel!(rhs, @Const(u), @Const(v), @Const(w), dx, dy, dz, dt, h2, N::Int)
    x, y, z = @index(Global, NTuple)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N-1 && 2 <= z <= N-1
        # Divergence of u* at the cell centre, scaled for the Jacobi update
        div_ustar = (
            (u[x+1,y,z] - u[x,y,z]) / dx +
            (v[x,y+1,z] - v[x,y,z]) / dy +
            (w[x,y,z+1] - w[x,y,z]) / dz
        ) / dt
        rhs[x,y,z] = div_ustar * h2
    else
        rhs[x,y,z] = zero(eltype(rhs))
    end
end

@kernel function jacobi_kernel!(p_new, res, @Const(p), @Const(rhs), N::Int)
    x, y, z = @index(Global, NTuple)
    T = eltype(p_new)
    @inbounds if 2 <= x <= N-1 && 2 <= y <= N-1 && 2 <= z <= N-1
        pn = (p[x+1,y,z] + p[x-1,y,z] +
              p[x,y+1,z] + p[x,y-1,z] +
              p[x,y,z+1] + p[x,y,z-1] -
              rhs[x,y,z]) / T(6)
        p_new[x,y,z] = pn
        res[x,y,z] = abs(pn - p[x,y,z])
    else
        # boundary cells are not part of the solve; Neumann copies set them below
        p_new[x,y,z] = zero(T)
        res[x,y,z] = zero(T)
    end
end

@kernel function neumann_copy_kernel!(p, @Const(p_new), N::Int)
    x, y, z = @index(Global, NTuple)
    @inbounds p[x,y,z] = p_new[clamp(x, 2, N-1), clamp(y, 2, N-1), clamp(z, 2, N-1)]
end

residuals = Float32[]  # Track residuals for convergence monitoring
function resolve_pressure!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, p::AbstractArray{T,3},
                           dx::T, dy::T, dz::T, dt::T, epsilon::Real=1e-6, max_iters::Int=1000) where {T<:AbstractFloat}
    # Jacobi iteration: every cell updated from the previous iterate, so it parallelises fully

    N = size(p, 1) # Assuming p is N x N x N
    ws = workspace(u)
    backend = get_backend(p)
    h2 = dx * dx  # Assuming uniform grid
    divergence_rhs_kernel!(backend)(ws.rhs, u, v, w, dx, dy, dz, dt, h2, N; ndrange=size(p))
    jacobi! = jacobi_kernel!(backend)
    neumann! = neumann_copy_kernel!(backend)

    convergence_target = epsilon
    for iter in 1:max_iters
        jacobi!(ws.p_new, ws.res, p, ws.rhs, N; ndrange=size(p))
        max_residual = maximum(ws.res)

        # Copy pnew back to p with Neumann boundaries dp/dn = 0: every wall cell takes the value of
        # the nearest interior cell, which is what copying the faces one axis at a time gives
        neumann!(p, ws.p_new, N; ndrange=size(p))

        # Fix the pressure mean to zero Neumann BC leaves p determined only up to a constant
        p .-= sum(p) / length(p)

        global residuals
        if iter == 1
            # a few sweeps of a warm start is enough for the projection; do not chase roundoff
            convergence_target = max(epsilon, 1e-3 * max_residual)
        end
        # Check for convergence
        if max_residual < convergence_target
            residuals = Float32[]
            break
        end

        if iter == max_iters
            # Check if residuals are monotonically increasing
            is_monotonic_increase = length(residuals) > 9 && all(residuals[i] <= residuals[i+1] for i in 1:length(residuals)-1)
            if is_monotonic_increase
                @warn "Jacobi iteration is diverging, max residual is increasing monotonically."
                @info "Consider changing initial system parameters Increasing eta, N lowering dt can help convergence"
                residuals = Float32[]
            else
                push!(residuals, max_residual)
            end
        end
    end
end

@kernel function correct_kernel!(u, v, w, @Const(p), dt, dx, dy, dz, N::Int)
    x, y, z = @index(Global, NTuple)
    # u-faces x in 2:N, v-faces y in 2:N, w-faces z in 2:N; the other two indices interior
    @inbounds begin
        if 2 <= x <= N && 2 <= y <= N-1 && 2 <= z <= N-1
            u[x,y,z] -= dt * (p[x,y,z] - p[x-1,y,z]) / dx
        end
        if 2 <= x <= N-1 && 2 <= y <= N && 2 <= z <= N-1
            v[x,y,z] -= dt * (p[x,y,z] - p[x,y-1,z]) / dy
        end
        if 2 <= x <= N-1 && 2 <= y <= N-1 && 2 <= z <= N
            w[x,y,z] -= dt * (p[x,y,z] - p[x,y,z-1]) / dz
        end
    end
end

function correct_velocity!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, p::AbstractArray{T,3}, dx::T, dy::T, dz::T, dt::T) where {T<:AbstractFloat}
    # Usol  ustar  dt  gradp
    N = size(p, 1) # Assuming p is N x N x N
    correct_kernel!(get_backend(p))(u, v, w, p, dt, dx, dy, dz, N; ndrange=(N, N, N))

    # Enforce boundary conditions after velocity correction
    enforce_boundary!(u, v, w)
    # Damp boundary-adjacent ringing that can otherwise amplify into edge bursts.
    damp_boundaries!(u, v, w)
    enforce_boundary!(u, v, w)
end
