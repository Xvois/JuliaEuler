"""
Interpolation utilities for staggered MAC grid

This module provides functions to interpolate velocity components from
face-centered locations on a staggered grid to cell-centered locations,
which is needed for visualization and derived field computations
"""

"""
    interpolate_to_cell_centers(u, v, w)

Interpolate staggered velocity components to cell centers

"""
function interpolate_to_cell_centers(
    u::AbstractArray{T,3},  # N1 N N
    v::AbstractArray{T,3},  # N N1 N
    w::AbstractArray{T,3}   # N N N1
) where T<:Real
    N = size(u, 1) - 1
    u_cc = zeros(T, N, N, N)
    v_cc = zeros(T, N, N, N)
    w_cc = zeros(T, N, N, N)

    # Interpolate u average adjacent xfaces
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        u_cc[i,j,k] = T(0.5) * (u[i,j,k] + u[i+1,j,k])
    end

    # Interpolate v average adjacent yfaces
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        v_cc[i,j,k] = T(0.5) * (v[i,j,k] + v[i,j+1,k])
    end

    # Interpolate w average adjacent zfaces
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        w_cc[i,j,k] = T(0.5) * (w[i,j,k] + w[i,j,k+1])
    end

    return (u_cc, v_cc, w_cc)
end

"""
    cell_center_coords(L, N)

Create physical coordinate arrays for cell centers

"""
function cell_center_coords(L::Real, N::Int)
    dx = L / N
    coords = range(dx/2, L - dx/2, length=N)
    return (coords, coords, coords)
end
