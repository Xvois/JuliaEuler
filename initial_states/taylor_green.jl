"""
Initialize a Taylor-Green vortex on the solver grid.

    u =  A sin(k x) cos(k y) cos(k z)
    v = -A cos(k x) sin(k y) cos(k z)
    w = 0

with k = 2π/L and x, y, z measured from the walls, so the normal velocity is zero on every wall
and the tangential velocity has zero normal gradient there: the free-slip walls fit it exactly.
Sampled on the staggered faces the field is divergence-free to rounding, because the difference
of sin across a cell and the difference of cos across a cell carry the same factor.
It starts as eight large counter-rotating cells and breaks down into small-scale vortices.
"""
function init_taylor_green!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3};
                            amp::TF=TF(1.0)) where {TF<:AbstractFloat}
    L = TF(Main.L)
    k = TF(2π) / L
    N = size(u, 1) - 1
    h = TF(L / N)
    face(i) = TF(i - 1) * h          # wall-relative position of face i
    centre(i) = (TF(i) - TF(0.5)) * h  # wall-relative position of cell centre i

    @inbounds for z in 1:N, y in 1:N, x in 1:N+1
        u[x,y,z] = amp * sin(k*face(x)) * cos(k*centre(y)) * cos(k*centre(z))
    end
    @inbounds for z in 1:N, y in 1:N+1, x in 1:N
        v[x,y,z] = -amp * cos(k*centre(x)) * sin(k*face(y)) * cos(k*centre(z))
    end
    fill!(w, zero(TF))

    enforce_boundary!(u, v, w)
end
