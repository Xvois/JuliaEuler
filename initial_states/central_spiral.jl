
"""
Apply divergence-free velocity forcing at the center using a curl formulation.
F = curl(A) where A rotates with time, ensuring div(F) = 0 exactly.
"""
function apply_central_forcing!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3}, 
                                 t::TF; amp::TF=TF(forcing_amp), radius::TF=TF(forcing_radius)) where {TF<:AbstractFloat}
    # Rotating vector potential: A = (A_x, A_y, A_z) with time-varying direction
    theta = omega_theta * t
    phi = omega_phi * t
    
    # Vector potential direction (rotates in space)
    a_x = sin(theta) * cos(phi)
    a_y = sin(theta) * sin(phi)
    a_z = cos(theta)
    
    # Center of domain
    cx, cy, cz = TF(L/2), TF(L/2), TF(L/2)
    
    # Apply curl-based forcing: F = curl(A * gaussian(r))
    # F = ∇ × (A * g(r)) where g(r) = exp(-r²/σ²)
    
    inv_dx = TF(1) / TF(dx)
    inv_dy = TF(1) / TF(dy)
    inv_dz = TF(1) / TF(dz)
    sigma2 = radius^2
    
    # Force on u-faces: u += dt * (curl A)_x = dt * (∂A_z/∂y - ∂A_y/∂z)
    @inbounds for z in 2:N-1
        for y in 2:N-1
            for x in 2:N
                # Position of u-face in physical coordinates
                x_pos = (TF(x) - TF(0.5)) * TF(dx)
                y_pos = TF(y) * TF(dy)
                z_pos = TF(z) * TF(dz)
                
                # Vector potential components at this location
                rx = x_pos - cx
                ry = y_pos - cy
                rz = z_pos - cz
                r2 = rx*rx + ry*ry + rz*rz
                g = exp(-r2 / sigma2)
                
                # A = a * g(r) where a = (a_x, a_y, a_z)
                A_y = a_y * g
                A_z = a_z * g
                
                # Approximate ∂A_z/∂y using centered difference
                y_plus = y_pos + TF(dy)
                y_minus = y_pos - TF(dy)
                ry_plus = y_plus - cy
                ry_minus = y_minus - cy
                r2_plus = rx*rx + ry_plus*ry_plus + rz*rz
                r2_minus = rx*rx + ry_minus*ry_minus + rz*rz
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAz_dy = a_z * (g_plus - g_minus) * inv_dy * TF(0.5)
                
                # ∂A_y/∂z
                z_plus = z_pos + TF(dz)
                z_minus = z_pos - TF(dz)
                rz_plus = z_plus - cz
                rz_minus = z_minus - cz
                r2_plus = rx*rx + ry*ry + rz_plus*rz_plus
                r2_minus = rx*rx + ry*ry + rz_minus*rz_minus
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAy_dz = a_y * (g_plus - g_minus) * inv_dz * TF(0.5)
                
                u[x,y,z] += amp * (dAz_dy - dAy_dz) * dt
            end
        end
    end
    
    # Force on v-faces: v += dt * (curl A)_y = dt * (∂A_x/∂z - ∂A_z/∂x)
    @inbounds for z in 2:N-1
        for y in 2:N
            for x in 2:N-1
                x_pos = TF(x) * TF(dx)
                y_pos = (TF(y) - TF(0.5)) * TF(dy)
                z_pos = TF(z) * TF(dz)
                
                rx = x_pos - cx
                ry = y_pos - cy
                rz = z_pos - cz
                r2 = rx*rx + ry*ry + rz*rz
                
                # ∂A_x/∂z
                z_plus = z_pos + TF(dz)
                z_minus = z_pos - TF(dz)
                rz_plus = z_plus - cz
                rz_minus = z_minus - cz
                r2_plus = rx*rx + ry*ry + rz_plus*rz_plus
                r2_minus = rx*rx + ry*ry + rz_minus*rz_minus
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAx_dz = a_x * (g_plus - g_minus) * inv_dz * TF(0.5)
                
                # ∂A_z/∂x
                x_plus = x_pos + TF(dx)
                x_minus = x_pos - TF(dx)
                rx_plus = x_plus - cx
                rx_minus = x_minus - cx
                r2_plus = rx_plus*rx_plus + ry*ry + rz*rz
                r2_minus = rx_minus*rx_minus + ry*ry + rz*rz
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAz_dx = a_z * (g_plus - g_minus) * inv_dx * TF(0.5)
                
                v[x,y,z] += amp * (dAx_dz - dAz_dx) * dt
            end
        end
    end
    
    # Force on w-faces: w += dt * (curl A)_z = dt * (∂A_y/∂x - ∂A_x/∂y)
    @inbounds for z in 2:N
        for y in 2:N-1
            for x in 2:N-1
                x_pos = TF(x) * TF(dx)
                y_pos = TF(y) * TF(dy)
                z_pos = (TF(z) - TF(0.5)) * TF(dz)
                
                rx = x_pos - cx
                ry = y_pos - cy
                rz = z_pos - cz
                r2 = rx*rx + ry*ry + rz*rz
                
                # ∂A_y/∂x
                x_plus = x_pos + TF(dx)
                x_minus = x_pos - TF(dx)
                rx_plus = x_plus - cx
                rx_minus = x_minus - cx
                r2_plus = rx_plus*rx_plus + ry*ry + rz*rz
                r2_minus = rx_minus*rx_minus + ry*ry + rz*rz
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAy_dx = a_y * (g_plus - g_minus) * inv_dx * TF(0.5)
                
                # ∂A_x/∂y
                y_plus = y_pos + TF(dy)
                y_minus = y_pos - TF(dy)
                ry_plus = y_plus - cy
                ry_minus = y_minus - cy
                r2_plus = rx*rx + ry_plus*ry_plus + rz*rz
                r2_minus = rx*rx + ry_minus*ry_minus + rz*rz
                g_plus = exp(-r2_plus / sigma2)
                g_minus = exp(-r2_minus / sigma2)
                dAx_dy = a_x * (g_plus - g_minus) * inv_dy * TF(0.5)
                
                w[x,y,z] += amp * (dAy_dx - dAx_dy) * dt
            end
        end
    end
end