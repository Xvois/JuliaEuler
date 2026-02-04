using HDF5

"""
File to calculate simulation data for incompressible Euler equations.
"""

function enforce_boundary(u::Array{Float64,3}, v::Array{Float64,3}, w::Array{Float64,3})
    # Enforce boundary conditions (e.g., no-slip walls: u=v=w=0 at boundaries)
    u[1,:,:] .= 0.0
    u[end,:,:] .= 0.0
    u[:,1,:] .= 0.0
    u[:,end,:] .= 0.0
    u[:,:,1] .= 0.0
    u[:,:,end] .= 0.0

    v[1,:,:] .= 0.0
    v[end,:,:] .= 0.0
    v[:,1,:] .= 0.0
    v[:,end,:] .= 0.0
    v[:,:,1] .= 0.0
    v[:,:,end] .= 0.0

    w[1,:,:] .= 0.0
    w[end,:,:] .= 0.0
    w[:,1,:] .= 0.0
    w[:,end,:] .= 0.0
    w[:,:,1] .= 0.0
    w[:,:,end] .= 0.0  
end

function inplace_intermediate(u::Array{Float64,3}, v::Array{Float64,3}, w::Array{Float64,3}, dt::Float64, dx::Float64, dy::Float64, dz::Float64)
    # ustar = u - dt * (u cdot grad u)
    N = size(u, 1) - 1 # Number of cells in x-direction (u has N+1 points)
    
    # Pre-compute constant coefficients (avoid repeated divisions)
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_2dz = 0.5 / dz
    
    # Update u velocity (size: N+1, N, N) at u-faces
    # Loop ordering: z (outer) -> y -> x (inner) for cache-friendly access
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N
                # Interpolate v and w to u-face location
                v_at_u = 0.25 * (v[x-1,y,z] + v[x-1,y+1,z] + v[x,y,z] + v[x,y+1,z])
                w_at_u = 0.25 * (w[x-1,y,z] + w[x-1,y,z+1] + w[x,y,z] + w[x,y,z+1])
                
                u[x,y,z] -= dt * (
                    u[x,y,z] * (u[x+1,y,z] - u[x-1,y,z]) * inv_2dx +
                    v_at_u * (u[x,y+1,z] - u[x,y-1,z]) * inv_2dy +
                    w_at_u * (u[x,y,z+1] - u[x,y,z-1]) * inv_2dz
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
                
                v[x,y,z] -= dt * (
                    u_at_v * (v[x+1,y,z] - v[x-1,y,z]) * inv_2dx +
                    v[x,y,z] * (v[x,y+1,z] - v[x,y-1,z]) * inv_2dy +
                    w_at_v * (v[x,y,z+1] - v[x,y,z-1]) * inv_2dz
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
                
                w[x,y,z] -= dt * (
                    u_at_w * (w[x+1,y,z] - w[x-1,y,z]) * inv_2dx +
                    v_at_w * (w[x,y+1,z] - w[x,y-1,z]) * inv_2dy +
                    w[x,y,z] * (w[x,y,z+1] - w[x,y,z-1]) * inv_2dz
                )
            end
        end
    end

    # Enforce boundary conditions after intermediate step
    enforce_boundary(u, v, w)
end

function resolve_pressure(u::Array{Float64,3}, v::Array{Float64,3}, w::Array{Float64,3}, p
    ::Array{Float64,3}, dx::Float64, dy::Float64, dz::Float64, dt::Float64, 
    epsilon::Float64=1e-6, max_iters::Int=1000)
    # 1/dt * div(ustar) = Laplacian(p)
    # We will use a simple Jacobi iteration, it is straightforward and has a low memory footprint

    N = size(p, 1) # Assuming p is N x N x N
    p_new = zeros(size(p))

    for iter in 1:max_iters
        max_residual = 0.0
        
        @inbounds for z in 2:N-1
            for y in 2:N-1
                @simd ivdep for x in 2:N-1
                    # Compute divergence of ustar at cell center (x,y,z)
                    div_ustar = (
                        (u[x+1,y,z] - u[x,y,z]) / dx +
                        (v[x,y+1,z] - v[x,y,z]) / dy +
                        (w[x,y,z+1] - w[x,y,z]) / dz
                    ) / dt
                    
                    # Jacobi update for pressure
                    p_new[x,y,z] = (
                        p[x+1,y,z] + p[x-1,y,z] + 
                        p[x,y+1,z] + p[x,y-1,z] + 
                        p[x,y,z+1] + p[x,y,z-1] - 
                        div_ustar * dx * dy * dz
                    ) / 6.0
                    
                    # Compute residual for convergence check
                    residual = abs(p_new[x,y,z] - p[x,y,z])
                    if residual > max_residual
                        max_residual = residual
                    end
                end
            end
        end
        
        # Swap references for next iteration
        p, p_new = p_new, p

        # Check for convergence
        if max_residual < epsilon
            break
        end
        
        
        if iter == max_iters
            println("Pressure solver reached maximum iterations with residual $max_residual")
        end
    end


end

function correct_velocity(u::Array{Float64,3}, v::Array{Float64,3}, w::Array{Float64,3}, p::Array{Float64,3}, dx::Float64, dy::Float64, dz::Float64, dt::Float64)
    # U_sol = ustar - dt * grad(p)
    N = size(p, 1) # Assuming p is N x N x N
    @inbounds for z in 2:N-1
        for y in 2:N-1
            @simd ivdep for x in 2:N-1
                # Correct u velocity at u-face (x,y,z)
                u[x,y,z] -= dt * (p[x,y,z] - p[x-1,y,z]) / dx
                
                # Correct v velocity at v-face (x,y,z)
                v[x,y,z] -= dt * (p[x,y,z] - p[x,y-1,z]) / dy
                
                # Correct w velocity at w-face (x,y,z)
                w[x,y,z] -= dt * (p[x,y,z] - p[x,y,z-1]) / dz
            end
        end
    end

    # Enforce boundary conditions after velocity correction
    enforce_boundary(u, v, w)
end

