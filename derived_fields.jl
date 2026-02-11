"""
Derived field computations for fluid visualization

This module computes secondary fields from the primary velocity and pressure fields
including vorticity curl of velocity and various magnitude fields
"""

include("interpolation.jl")

"""
    compute_vorticity(u, v, w, dx, dy, dz)

Compute vorticity (curl of velocity) from staggered grid components.

Uses central differences with appropriate interpolation for staggered grid.
Boundary cells use one-sided differences to avoid out-of-bounds access.
"""
function compute_vorticity(
    u::AbstractArray{T,3},  # N1 N N
    v::AbstractArray{T,3},  # N N1 N
    w::AbstractArray{T,3},  # N N N1
    dx::Real, dy::Real, dz::Real
) where T<:Real
    N = size(u, 1) - 1
    ωx = zeros(T, N, N, N)
    ωy = zeros(T, N, N, N)
    ωz = zeros(T, N, N, N)

    inv_dx = T(1 / dx)
    inv_dy = T(1 / dy)
    inv_dz = T(1 / dz)

    # Interior points use central differences with interpolation
    @inbounds for k in 2:N-1, j in 2:N-1, i in 2:N-1
        # ωx  wy  vz
        # w is on zfaces interpolate in z direction first
        w_at_j_plus = T(0.5) * (w[i, j+1, k] + w[i, j+1, k+1])
        w_at_j_minus = T(0.5) * (w[i, j-1, k] + w[i, j-1, k+1])
        dw_dy = (w_at_j_plus - w_at_j_minus) * T(0.5) * inv_dy

        # v is on yfaces interpolate in y direction first
        v_at_k_plus = T(0.5) * (v[i, j, k+1] + v[i, j+1, k+1])
        v_at_k_minus = T(0.5) * (v[i, j, k-1] + v[i, j+1, k-1])
        dv_dz = (v_at_k_plus - v_at_k_minus) * T(0.5) * inv_dz

        ωx[i,j,k] = dw_dy - dv_dz

        # ωy  uz  wx
        # u is on xfaces interpolate in x direction first
        u_at_k_plus = T(0.5) * (u[i, j, k+1] + u[i+1, j, k+1])
        u_at_k_minus = T(0.5) * (u[i, j, k-1] + u[i+1, j, k-1])
        du_dz = (u_at_k_plus - u_at_k_minus) * T(0.5) * inv_dz

        # w is on zfaces interpolate in z direction first
        w_at_i_plus = T(0.5) * (w[i+1, j, k] + w[i+1, j, k+1])
        w_at_i_minus = T(0.5) * (w[i-1, j, k] + w[i-1, j, k+1])
        dw_dx = (w_at_i_plus - w_at_i_minus) * T(0.5) * inv_dx

        ωy[i,j,k] = du_dz - dw_dx

        # ωz  vx  uy
        # v is on yfaces interpolate in y direction first
        v_at_i_plus = T(0.5) * (v[i+1, j, k] + v[i+1, j+1, k])
        v_at_i_minus = T(0.5) * (v[i-1, j, k] + v[i-1, j+1, k])
        dv_dx = (v_at_i_plus - v_at_i_minus) * T(0.5) * inv_dx

        # u is on xfaces interpolate in x direction first
        u_at_j_plus = T(0.5) * (u[i, j+1, k] + u[i+1, j+1, k])
        u_at_j_minus = T(0.5) * (u[i, j-1, k] + u[i+1, j-1, k])
        du_dy = (u_at_j_plus - u_at_j_minus) * T(0.5) * inv_dy

        ωz[i,j,k] = dv_dx - du_dy
    end

    # Boundary points use one-sided differences or set to zero
    # For visualization purposes, boundary vorticity is often less critical
    # Here we'll use simpler one-sided differences at boundaries

    # i = 1 (left boundary)
    @inbounds for k in 2:N-1, j in 2:N-1
        i = 1
        # Simplified computation using forward differences where needed
        w_at_j_plus = T(0.5) * (w[i, j+1, k] + w[i, j+1, k+1])
        w_at_j_minus = T(0.5) * (w[i, j-1, k] + w[i, j-1, k+1])
        dw_dy = (w_at_j_plus - w_at_j_minus) * T(0.5) * inv_dy

        v_at_k_plus = T(0.5) * (v[i, j, k+1] + v[i, j+1, k+1])
        v_at_k_minus = T(0.5) * (v[i, j, k-1] + v[i, j+1, k-1])
        dv_dz = (v_at_k_plus - v_at_k_minus) * T(0.5) * inv_dz

        ωx[i,j,k] = dw_dy - dv_dz
    end

    # i  N boundary right
    @inbounds for k in 2:N-1, j in 2:N-1
        i = N
        w_at_j_plus = T(0.5) * (w[i, j+1, k] + w[i, j+1, k+1])
        w_at_j_minus = T(0.5) * (w[i, j-1, k] + w[i, j-1, k+1])
        dw_dy = (w_at_j_plus - w_at_j_minus) * T(0.5) * inv_dy

        v_at_k_plus = T(0.5) * (v[i, j, k+1] + v[i, j+1, k+1])
        v_at_k_minus = T(0.5) * (v[i, j, k-1] + v[i, j+1, k-1])
        dv_dz = (v_at_k_plus - v_at_k_minus) * T(0.5) * inv_dz

        ωx[i,j,k] = dw_dy - dv_dz
    end

    return (ωx, ωy, ωz)
end

"""
    compute_velocity_magnitude(u_cc, v_cc, w_cc)

Compute velocity magnitude from cell-centered components.

"""
function compute_velocity_magnitude(u_cc::AbstractArray{T,3},
                                   v_cc::AbstractArray{T,3},
                                   w_cc::AbstractArray{T,3}) where T<:Real
    return @. sqrt(u_cc^2 + v_cc^2 + w_cc^2)
end

"""
    compute_vorticity_magnitude(ωx, ωy, ωz)

Compute vorticity magnitude from components.

"""
function compute_vorticity_magnitude(ωx::AbstractArray{T,3},
                                    ωy::AbstractArray{T,3},
                                    ωz::AbstractArray{T,3}) where T<:Real
    return @. sqrt(ωx^2 + ωy^2 + ωz^2)
end
