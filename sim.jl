using HDF5
using Statistics: mean

const BOUNDARY_SPONGE_LAYERS = 4
const BOUNDARY_SPONGE_STRENGTH = 0.05

"""
File to calculate simulation data for incompressible Euler equations
"""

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
    u[:,1,:] .= u[:,2,:]
    u[:,end,:] .= u[:,end-1,:]
    u[:,:,1] .= u[:,:,2]
    u[:,:,end] .= u[:,:,end-1]

    # y-normal faces
    v[1,:,:] .= v[2,:,:]
    v[end,:,:] .= v[end-1,:,:]
    v[:,1,:] .= z
    v[:,end,:] .= z
    v[:,:,1] .= v[:,:,2]
    v[:,:,end] .= v[:,:,end-1]

    # z-normal faces
    w[1,:,:] .= w[2,:,:]
    w[end,:,:] .= w[end-1,:,:]
    w[:,1,:] .= w[:,2,:]
    w[:,end,:] .= w[:,end-1,:]
    w[:,:,1] .= z
    w[:,:,end] .= z
end

function apply_boundary_sponge!(a::AbstractArray{T,3}; layers::Int=BOUNDARY_SPONGE_LAYERS,
                                strength::T=T(BOUNDARY_SPONGE_STRENGTH)) where {T<:AbstractFloat}
    if layers <= 0 || strength <= zero(T)
        return
    end

    sx, sy, sz = size(a)
    layersT = T(layers)
    @inbounds for k in 1:sz
        dk = min(k - 1, sz - k)
        for j in 1:sy
            dj = min(j - 1, sy - j)
            for i in 1:sx
                di = min(i - 1, sx - i)
                d = min(di, min(dj, dk))
                if d < layers
                    # Linear ramp: strongest damping at the wall, zero at the interior edge of sponge
                    ramp = (layersT - T(d)) / layersT
                    a[i, j, k] *= max(zero(T), one(T) - strength * ramp)
                end
            end
        end
    end
end

function damp_boundaries!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3};
                          layers::Int=BOUNDARY_SPONGE_LAYERS,
                          strength::T=T(BOUNDARY_SPONGE_STRENGTH)) where {T<:AbstractFloat}
    apply_boundary_sponge!(u; layers=layers, strength=strength)
    apply_boundary_sponge!(v; layers=layers, strength=strength)
    apply_boundary_sponge!(w; layers=layers, strength=strength)
end

function inplace_intermediate!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, dt::T, dx::T, dy::T, dz::T, eta::T=T(0)) where {T<:AbstractFloat}
    max_vel = max(maximum(abs, u), maximum(abs, v), maximum(abs, w))
    cfl = dt * max_vel / min(dx, dy, dz)
    if cfl > 0.5
        @warn "CFL condition violated CFL  cfl should be  05"
    end

    N = size(u, 1) - 1 # Number of cells in x-direction; u has N+1 points
    
    # Precompute constant coefficients avoid repeated divisions
    inv_2dx = T(0.5) / dx
    inv_2dy = T(0.5) / dy
    inv_2dz = T(0.5) / dz
    inv_dx2 = T(1) / (dx * dx)
    inv_dy2 = T(1) / (dy * dy)
    inv_dz2 = T(1) / (dz * dz)
    
    # Update u velocity size N1 N N at ufaces
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N
                # Interpolate v and w to uface location
                v_at_u = 0.25 * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
                w_at_u = 0.25 * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
                
                # Viscous diffusion term eta  laplacianu
                laplacian_u = (u[x+1,y,z] - 2*u[x,y,z] + u[x-1,y,z]) * inv_dx2 +
                              (u[x,y+1,z] - 2*u[x,y,z] + u[x,y-1,z]) * inv_dy2 +
                              (u[x,y,z+1] - 2*u[x,y,z] + u[x,y,z-1]) * inv_dz2
                
                u[x,y,z] -= dt * (
                    u[x,y,z] * (u[x+1,y,z] - u[x-1,y,z]) * inv_2dx +
                    v_at_u * (u[x,y+1,z] - u[x,y-1,z]) * inv_2dy +
                    w_at_u * (u[x,y,z+1] - u[x,y,z-1]) * inv_2dz -
                    eta * laplacian_u
                )
            end
        end
    end
    
    # Update v velocity size N N1 N at vfaces
    @inbounds for z in 2:N-1
        for y in 2:N
            @simd ivdep for x in 2:N-1
                # Interpolate u and w to vface location
                u_at_v = 0.25 * (u[x,y-1,z] + u[x+1,y-1,z] + u[x,y,z] + u[x+1,y,z])
                w_at_v = 0.25 * (w[x,y-1,z] + w[x,y-1,z+1] + w[x,y,z] + w[x,y,z+1])
                
                # Viscous diffusion term eta  laplacianv
                laplacian_v = (v[x+1,y,z] - 2*v[x,y,z] + v[x-1,y,z]) * inv_dx2 +
                              (v[x,y+1,z] - 2*v[x,y,z] + v[x,y-1,z]) * inv_dy2 +
                              (v[x,y,z+1] - 2*v[x,y,z] + v[x,y,z-1]) * inv_dz2
                
                v[x,y,z] -= dt * (
                    u_at_v * (v[x+1,y,z] - v[x-1,y,z]) * inv_2dx +
                    v[x,y,z] * (v[x,y+1,z] - v[x,y-1,z]) * inv_2dy +
                    w_at_v * (v[x,y,z+1] - v[x,y,z-1]) * inv_2dz -
                    eta * laplacian_v
                )
            end
        end
    end
    
    # Update w velocity size N N N1 at wfaces
    @inbounds for z in 2:N
        for y in 2:N-1
            @simd ivdep for x in 2:N-1
                # Interpolate u and v to wface location
                u_at_w = 0.25 * (u[x,y,z-1] + u[x+1,y,z-1] + u[x,y,z] + u[x+1,y,z])
                v_at_w = 0.25 * (v[x,y,z-1] + v[x,y+1,z-1] + v[x,y,z] + v[x,y+1,z])
                
                # Viscous diffusion term eta  laplacianw
                laplacian_w = (w[x+1,y,z] - 2*w[x,y,z] + w[x-1,y,z]) * inv_dx2 +
                              (w[x,y+1,z] - 2*w[x,y,z] + w[x,y-1,z]) * inv_dy2 +
                              (w[x,y,z+1] - 2*w[x,y,z] + w[x,y,z-1]) * inv_dz2
                
                w[x,y,z] -= dt * (
                    u_at_w * (w[x+1,y,z] - w[x-1,y,z]) * inv_2dx +
                    v_at_w * (w[x,y+1,z] - w[x,y-1,z]) * inv_2dy +
                    w[x,y,z] * (w[x,y,z+1] - w[x,y,z-1]) * inv_2dz -
                    eta * laplacian_w
                )
            end
        end
    end

    # Enforce boundary conditions after intermediate step
    enforce_boundary!(u, v, w)
end

residuals = Float32[]  # Track residuals for convergence monitoring
function resolve_pressure!(u::Array{Float64,3}, v::Array{Float64,3}, w::Array{Float64,3}, p
    ::Array{Float64,3}, dx::Float64, dy::Float64, dz::Float64, dt::Float64, 
    epsilon::Float64=1e-6, max_iters::Int=1000)
    # We will use a simple Jacobi iteration it is straightforward and has a low memory footprint

    N = size(p, 1) # Assuming p is N x N x N
    p_new = zeros(size(p))
    
    # Precompute coefficients for uniform grid dxdydzh
    h2 = dx * dx  # Assuming uniform grid Modify if nonuniform grid is used
    
    # Preallocate threadlocal max residuals sized for max possible thread IDs
    max_threads = Threads.maxthreadid()
    thread_max_residuals = zeros(max_threads)

    for iter in 1:max_iters
        # Single parallel region compute Jacobi update and local residuals
        @inbounds Threads.@threads for z in 2:N-1
            tid = Threads.threadid()
            local_max = 0.0f0
            
            for y in 2:N-1
                @simd ivdep for x in 2:N-1
                    # Compute divergence of ustar at cell center xyz
                    div_ustar = (
                        (u[x+1,y,z] - u[x,y,z]) / dx +
                        (v[x,y+1,z] - v[x,y,z]) / dy +
                        (w[x,y,z+1] - w[x,y,z]) / dz
                    ) / dt
                    
                    p_new[x,y,z] = (
                        p[x+1,y,z] + p[x-1,y,z] + 
                        p[x,y+1,z] + p[x,y-1,z] + 
                        p[x,y,z+1] + p[x,y,z-1] - 
                        div_ustar * h2
                    ) / 6.0
                    
                    # Track local max residual
                    residual = abs(p_new[x,y,z] - p[x,y,z])
                    local_max = max(local_max, residual)
                end
            end
            
            # Store threadlocal max no lock needed
            thread_max_residuals[tid] = max(thread_max_residuals[tid], local_max)
        end
        
        # Find global max residual sequential but fast
        max_residual = maximum(thread_max_residuals)
        fill!(thread_max_residuals, 0.0)
        
        # Copy pnew back to p for next iteration
        p .= p_new
        
        # Enforce Neumann boundary conditions dpdn0 at boundaries
        p[1,:,:] .= p[2,:,:]
        p[end,:,:] .= p[end-1,:,:]
        p[:,1,:] .= p[:,2,:]
        p[:,end,:] .= p[:,end-1,:]
        p[:,:,1] .= p[:,:,2]
        p[:,:,end] .= p[:,:,end-1]

        # Fix the pressure mean to zero Neumann BC leaves p determined only up to a constant
        p .-= mean(p)

        global residuals
        # Check for convergence
        if max_residual < epsilon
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

function correct_velocity!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, p::AbstractArray{T,3}, dx::T, dy::T, dz::T, dt::T) where {T<:AbstractFloat}
    # Usol  ustar  dt  gradp
    N = size(p, 1) # Assuming p is N x N x N
    
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N
                u[x,y,z] -= dt * (p[x,y,z] - p[x-1,y,z]) / dx
            end
        end
    end
    
    @inbounds for z in 2:N-1
        for y in 2:N
            @simd ivdep for x in 2:N-1
                v[x,y,z] -= dt * (p[x,y,z] - p[x,y-1,z]) / dy
            end
        end
    end
    
    @inbounds for z in 2:N
        for y in 2:N-1
            @simd ivdep for x in 2:N-1
                w[x,y,z] -= dt * (p[x,y,z] - p[x,y,z-1]) / dz
            end
        end
    end

    # Enforce boundary conditions after velocity correction
    enforce_boundary!(u, v, w)
    # Damp boundary-adjacent ringing that can otherwise amplify into edge bursts.
    damp_boundaries!(u, v, w)
    enforce_boundary!(u, v, w)
end

