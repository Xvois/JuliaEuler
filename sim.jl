using HDF5
using Statistics: mean

"""
File to calculate simulation data for incompressible Euler equations.
"""

function enforce_boundary!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}) where {T<:AbstractFloat}
    # Enforce boundary conditions (e.g., no-slip walls: u=v=w=0 at boundaries)
    z = zero(T)
    u[1,:,:] .= z
    u[end,:,:] .= z
    u[:,1,:] .= z
    u[:,end,:] .= z
    u[:,:,1] .= z
    u[:,:,end] .= z

    v[1,:,:] .= z
    v[end,:,:] .= z
    v[:,1,:] .= z
    v[:,end,:] .= z
    v[:,:,1] .= z
    v[:,:,end] .= z

    w[1,:,:] .= z
    w[end,:,:] .= z
    w[:,1,:] .= z
    w[:,end,:] .= z
    w[:,:,1] .= z
    w[:,:,end] .= z
end

function inplace_intermediate!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, dt::T, dx::T, dy::T, dz::T, eta::T=T(0)) where {T<:AbstractFloat}
    max_vel = max(maximum(abs, u), maximum(abs, v), maximum(abs, w))
    cfl = dt * max_vel / min(dx, dy, dz)
    if cfl > 0.5
        @warn "CFL condition violated: CFL = $cfl (should be < 0.5)"
    end

    # ustar = u - dt * (u cdot grad u) + dt * eta * laplacian(u)
    N = size(u, 1) - 1 # Number of cells in x-direction (u has N+1 points)
    
    # Pre-compute constant coefficients (avoid repeated divisions)
    inv_2dx = T(0.5) / dx
    inv_2dy = T(0.5) / dy
    inv_2dz = T(0.5) / dz
    inv_dx2 = T(1) / (dx * dx)
    inv_dy2 = T(1) / (dy * dy)
    inv_dz2 = T(1) / (dz * dz)
    
    # Update u velocity (size: N+1, N, N) at u-faces
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N
                # Interpolate v and w to u-face location
                v_at_u = 0.25 * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
                w_at_u = 0.25 * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
                
                # Viscous diffusion term: eta * laplacian(u)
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
    
    # Update v velocity (size: N, N+1, N) at v-faces
    @inbounds for z in 2:N-1
        for y in 2:N
            @simd ivdep for x in 2:N-1
                # Interpolate u and w to v-face location
                u_at_v = 0.25 * (u[x,y-1,z] + u[x+1,y-1,z] + u[x,y,z] + u[x+1,y,z])
                w_at_v = 0.25 * (w[x,y-1,z] + w[x,y-1,z+1] + w[x,y,z] + w[x,y,z+1])
                
                # Viscous diffusion term: eta * laplacian(v)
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
    
    # Update w velocity (size: N, N, N+1) at w-faces
    @inbounds for z in 2:N
        for y in 2:N-1
            @simd ivdep for x in 2:N-1
                # Interpolate u and v to w-face location
                u_at_w = 0.25 * (u[x,y,z-1] + u[x+1,y,z-1] + u[x,y,z] + u[x+1,y,z])
                v_at_w = 0.25 * (v[x,y,z-1] + v[x,y+1,z-1] + v[x,y,z] + v[x,y+1,z])
                
                # Viscous diffusion term: eta * laplacian(w)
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
    epsilon::Float64=1e-6, max_iters::Int=5000)
    # 1/dt * div(ustar) = Laplacian(p)
    # We will use a simple Jacobi iteration, it is straightforward and has a low memory footprint

    N = size(p, 1) # Assuming p is N x N x N
    p_new = zeros(size(p))
    
    # Precompute coefficients for uniform grid (dx=dy=dz=h)
    h2 = dx * dx  # Assuming uniform grid (Modify, if non-uniform grid is used)
    
    # Pre-allocate thread-local max residuals (sized for max possible thread IDs)
    max_threads = Threads.maxthreadid()
    thread_max_residuals = zeros(max_threads)

    for iter in 1:max_iters
        # Single parallel region: compute Jacobi update and local residuals
        @inbounds Threads.@threads for z in 2:N-1
            tid = Threads.threadid()
            local_max = 0.0f0
            
            for y in 2:N-1
                @simd ivdep for x in 2:N-1
                    # Compute divergence of ustar at cell center (x,y,z)
                    div_ustar = (
                        (u[x+1,y,z] - u[x,y,z]) / dx +
                        (v[x,y+1,z] - v[x,y,z]) / dy +
                        (w[x,y,z+1] - w[x,y,z]) / dz
                    ) / dt
                    
                    # Jacobi update for pressure Poisson equation: ∇²p = div(u*)/dt
                    # For uniform grid: (p_i+1 + p_i-1 + p_j+1 + p_j-1 + p_k+1 + p_k-1 - 6p) / h² = rhs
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
            
            # Store thread-local max (no lock needed)
            thread_max_residuals[tid] = max(thread_max_residuals[tid], local_max)
        end
        
        # Find global max residual (sequential, but fast)
        max_residual = maximum(thread_max_residuals)
        fill!(thread_max_residuals, 0.0)
        
        # Copy p_new back to p for next iteration
        p .= p_new
        
        # Enforce Neumann boundary conditions: dp/dn=0 at boundaries
        p[1,:,:] .= p[2,:,:]
        p[end,:,:] .= p[end-1,:,:]
        p[:,1,:] .= p[:,2,:]
        p[:,end,:] .= p[:,end-1,:]
        p[:,:,1] .= p[:,:,2]
        p[:,:,end] .= p[:,:,end-1]

        # Fix the pressure mean to zero (Neumann BC leaves p determined only up to a constant)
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
                @warn "Jacobi iteration is diverging. Max residual at final iteration: $max_residual"
                @info "Consider changing initial system parameters. Increasing eta & N, lowering dt can help convergence."
                residuals = Float32[]
            else
                push!(residuals, max_residual)
            end
        end
    end
end

function correct_velocity!(u::AbstractArray{T,3}, v::AbstractArray{T,3}, w::AbstractArray{T,3}, p::AbstractArray{T,3}, dx::T, dy::T, dz::T, dt::T) where {T<:AbstractFloat}
    # U_sol = ustar - dt * grad(p)
    N = size(p, 1) # Assuming p is N x N x N
    
    # Correct u velocity at u-faces (size: N+1, N, N)
    # u-faces exist from x=1 to N+1, but boundaries (x=1, x=N+1) stay at zero
    # We correct interior faces from x=2 to N
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N
                u[x,y,z] -= dt * (p[x,y,z] - p[x-1,y,z]) / dx
            end
        end
    end
    
    # Correct v velocity at v-faces (size: N, N+1, N)
    # v-faces exist from y=1 to N+1, but boundaries (y=1, y=N+1) stay at zero
    # We correct interior faces from y=2 to N
    @inbounds for z in 2:N-1
        for y in 2:N
            @simd ivdep for x in 2:N-1
                v[x,y,z] -= dt * (p[x,y,z] - p[x,y-1,z]) / dy
            end
        end
    end
    
    # Correct w velocity at w-faces (size: N, N, N+1)
    # w-faces exist from z=1 to N+1, but boundaries (z=1, z=N+1) stay at zero
    # We correct interior faces from z=2 to N
    @inbounds for z in 2:N
        for y in 2:N-1
            @simd ivdep for x in 2:N-1
                w[x,y,z] -= dt * (p[x,y,z] - p[x,y,z-1]) / dz
            end
        end
    end

    # Enforce boundary conditions after velocity correction
    enforce_boundary!(u, v, w)
end

