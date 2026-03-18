"""
Initialize an incompressible ABC flow on the solver grid.

The ABC flow is divergence-free analytically:

    u = A sin(k z) + C cos(k y)
    v = B sin(k x) + A cos(k z)
    w = C sin(k y) + B cos(k x)

We evaluate the velocity at the staggered face locations used by the solver,
then apply solver boundary conditions.
"""

function init_abc_flow!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3};
                        A::TF=TF(1.0), B::TF=TF(1.0), C::TF=TF(1.0)) where {TF<:AbstractFloat}
    # Use the global domain size (may differ from TF precision)
    L = TF(Main.L)
    # Wavenumber for single-period domain
    k = 2π / L

    N = size(u, 1) - 1
    # u: x faces at (i-0.5)*dx, y,z at cell centers
    @inbounds for z in 1:N
        zc = TF(z) * TF(dz)
        for y in 1:N
            yc = TF(y) * TF(dy)
            for x in 1:N+1
                xc = (TF(x) - TF(0.5)) * TF(dx)
                u[x,y,z] = A * sin(k*zc) + C * cos(k*yc)
            end
        end
    end

    # v: y faces at (j-0.5)*dy, x,z at cell centers
    @inbounds for z in 1:N
        zc = TF(z) * TF(dz)
        for y in 1:N+1
            yc = (TF(y) - TF(0.5)) * TF(dy)
            for x in 1:N
                xc = TF(x) * TF(dx)
                v[x,y,z] = B * sin(k*xc) + A * cos(k*zc)
            end
        end
    end

    # w: z faces at (k-0.5)*dz, x,y at cell centers
    @inbounds for z in 1:N+1
        zc = (TF(z) - TF(0.5)) * TF(dz)
        for y in 1:N
            yc = TF(y) * TF(dy)
            for x in 1:N
                xc = TF(x) * TF(dx)
                w[x,y,z] = C * sin(k*yc) + B * cos(k*xc)
            end
        end
    end

    enforce_boundary!(u, v, w)
end
