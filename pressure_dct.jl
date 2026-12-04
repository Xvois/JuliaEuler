# Exact pressure solve by cosine transforms on the GPU, used by the rk3 scheme (sim_rk3.jl).
#
# resolve_pressure! in sim.jl solves  sum(6 neighbours) - 6 p = rhs  on the interior cells
# 2..N-1 with Jacobi sweeps, the wall cells copying their nearest interior neighbour (zero normal
# gradient). That operator is diagonalised by the type-II discrete cosine transform along each axis,
# with eigenvalues  -4 sum_d sin^2(pi k_d / 2M),  M = N - 2. So the same equation can be solved
# exactly in one pass: transform the right-hand side, divide, transform back. Each 1D DCT is an
# rfft of the mirrored line, done in slabs with buffers and FFT plans made once.
using CUDA
using CUDA.CUFFT: plan_rfft, plan_irfft
using LinearAlgebra: mul!

struct DCTSolver{A,V,C,E,Y,PF,PI}
    M::Int
    a::A
    b::A
    sv::V                  # 4 sin^2(pi k / 2M), k = 0..M-1
    tw_f::C                # exp(-i pi k / 2M)
    tw_i::C                # exp(+i pi k / 2M)
    slab::Int
    rhs::A                 # N^3 right-hand side, as sim.jl lays it out
    e::E                   # mirrored slab, real (2M, M, slab)
    y::Y                   # its half spectrum (M+1, M, slab)
    pf::PF
    pinv::PI
end

function DCTSolver(N)
    M = N - 2
    slab = cld(M, cld(M, 64))      # about 64 lines deep; the last slab may run past M and is masked
    sv = CuArray(Float32[4 * sin(pi * k / (2M))^2 for k in 0:M-1])
    tw_f = CuArray(ComplexF32.(exp.(-im * pi * (0:M-1) / (2M))))
    tw_i = CuArray(ComplexF32.(exp.(im * pi * (0:M-1) / (2M))))
    a = CUDA.zeros(Float32, M, M, M)
    e = CUDA.zeros(Float32, 2M, M, slab)
    y = CUDA.zeros(ComplexF32, M + 1, M, slab)
    pf = plan_rfft(e, 1)
    pinv = plan_irfft(y, 2M, 1)
    return DCTSolver(M, a, similar(a), sv, tw_f, tw_i, slab, CUDA.zeros(Float32, N, N, N), e, y, pf, pinv)
end

@kernel function mirror!(e, @Const(src), q0::Int, M::Int)
    n, j, k = @index(Global, NTuple)
    q = min(q0 + k, M)
    @inbounds e[n, j, k] = n <= M ? src[n, j, q] : src[2M + 1 - n, j, q]
end

@kernel function take_dct!(dst, @Const(y), @Const(tw), q0::Int)
    n, j, k = @index(Global, NTuple)
    q0 + k <= size(dst, 3) && @inbounds dst[n, j, q0 + k] = 0.5f0 * real(tw[n] * y[n, j, k])
end

@kernel function put_spec!(y, @Const(src), @Const(tw), q0::Int, M::Int)
    n, j, k = @index(Global, NTuple)
    q = min(q0 + k, M)
    @inbounds y[n, j, k] = n <= M ? tw[n] * src[n, j, q] : zero(eltype(y))
end

@kernel function take_line!(dst, @Const(e), q0::Int)
    n, j, k = @index(Global, NTuple)
    q0 + k <= size(dst, 3) && @inbounds dst[n, j, q0 + k] = 2f0 * e[n, j, k]
end

# DCT-II along the first axis: dst[k] = sum_n src[n] cos(pi k (2n+1) / 2M)
function dct1!(dst, src, S::DCTSolver)
    M, be = S.M, CUDABackend()
    for q0 in 0:S.slab:M-1
        mirror!(be)(S.e, src, q0, M; ndrange=size(S.e))
        mul!(S.y, S.pf, S.e)
        take_dct!(be)(dst, S.y, S.tw_f, q0; ndrange=(M, M, S.slab))
    end
    return dst
end

# its inverse: dst[n] = (1/M) (X_0 + 2 sum_k X_k cos(pi k (2n+1) / 2M))
function idct1!(dst, src, S::DCTSolver)
    M, be = S.M, CUDABackend()
    for q0 in 0:S.slab:M-1
        put_spec!(be)(S.y, src, S.tw_i, q0, M; ndrange=size(S.y))
        mul!(S.e, S.pinv, S.y)
        take_line!(be)(dst, S.e, q0; ndrange=(M, M, S.slab))
    end
    return dst
end

@kernel function fill_interior!(p, @Const(b), N::Int)
    x, y, z = @index(Global, NTuple)
    @inbounds p[x, y, z] = b[clamp(x, 2, N - 1) - 1, clamp(y, 2, N - 1) - 1, clamp(z, 2, N - 1) - 1]
end

@kernel function divide_eig!(b, @Const(sv))
    i, j, k = @index(Global, NTuple)   # the eigenvalue sum is symmetric, so axis order does not matter
    @inbounds b[i, j, k] = (i == 1 && j == 1 && k == 1) ? 0f0 : -b[i, j, k] / (sv[i] + sv[j] + sv[k])
end

const DCT = Ref{Any}(nothing)

function resolve_pressure_dct!(u, v, w, p, dx, dy, dz, dt)
    N = size(p, 1)
    (DCT[] === nothing || DCT[].M != N - 2) && (DCT[] = DCTSolver(N))
    S = DCT[]
    be = get_backend(p)
    divergence_rhs_kernel!(be)(S.rhs, u, v, w, dx, dy, dz, dt, dx * dx, N; ndrange=size(p))
    a, b = S.a, S.b
    a .= view(S.rhs, 2:N-1, 2:N-1, 2:N-1)
    dct1!(b, a, S)                                  # (k1, n2, n3)
    permutedims!(a, b, (2, 1, 3)); dct1!(b, a, S)   # (k2, k1, n3)
    permutedims!(a, b, (3, 2, 1)); dct1!(b, a, S)   # (k3, k1, k2)
    divide_eig!(be)(b, S.sv; ndrange=size(b))
    idct1!(a, b, S)                                 # (n3, k1, k2)
    permutedims!(b, a, (2, 3, 1)); idct1!(a, b, S)  # (n1, k2, n3)
    permutedims!(b, a, (2, 1, 3)); idct1!(a, b, S)  # (n2, n1, n3)
    permutedims!(b, a, (2, 1, 3))                   # (n1, n2, n3)
    fill_interior!(be)(p, b, N; ndrange=size(p))
    p .-= sum(p) / length(p)
    return nothing
end
