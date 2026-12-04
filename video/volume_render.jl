# GPU volume renderer for the vorticity of a JuliaEuler run.
#
# Included by render_run.jl, which renders each frame from the live GPU state as the solver runs.
# frames.csv, one row per frame:  frame, t, az, el, dist, tx, ty, tz, fov_deg, lo, hi, density
# lo and hi are the opacity ramp as multiples of the reference vorticity vref (below).
# Each frame is written as 8-bit sRGB, row-major (H, W, 3), to outdir/f_%04d.rgb.
#
# Look: |omega| is drawn as a shaded, semi-opaque volume. Colour is the sign of the azimuthal
# vorticity (which ring the spin came from): amber one way, blue the other, pale where the
# vorticity points neither way round the axis. Lit by one key light with volumetric shadows,
# a fill from below and a rim, over a dark graded background.
using CUDA, Printf, KernelAbstractions

const WARM = (1.00f0, 0.52f0, 0.16f0)
const COOL = (0.10f0, 0.46f0, 1.00f0)
const PALE = (0.93f0, 0.92f0, 0.90f0)

@inline function tri(V, x, y, z)
    nx, ny, nz = size(V)
    x0 = unsafe_trunc(Int32, floor(x)); y0 = unsafe_trunc(Int32, floor(y)); z0 = unsafe_trunc(Int32, floor(z))
    fx = x - x0; fy = y - y0; fz = z - z0
    x0c = clamp(x0, Int32(1), Int32(nx)); x1 = clamp(x0 + Int32(1), Int32(1), Int32(nx))
    y0c = clamp(y0, Int32(1), Int32(ny)); y1 = clamp(y0 + Int32(1), Int32(1), Int32(ny))
    z0c = clamp(z0, Int32(1), Int32(nz)); z1 = clamp(z0 + Int32(1), Int32(1), Int32(nz))
    @inbounds begin
        c00 = V[x0c, y0c, z0c] * (1 - fx) + V[x1, y0c, z0c] * fx
        c10 = V[x0c, y1, z0c] * (1 - fx) + V[x1, y1, z0c] * fx
        c01 = V[x0c, y0c, z1] * (1 - fx) + V[x1, y0c, z1] * fx
        c11 = V[x0c, y1, z1] * (1 - fx) + V[x1, y1, z1] * fx
    end
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz
end

@inline smooth(e0, e1, x) = (t = clamp((x - e0) / (e1 - e0), 0f0, 1f0); t * t * (3 - 2t))

@inline function hash01(a::UInt32)
    a = (a ⊻ UInt32(61)) ⊻ (a >> 16); a *= UInt32(9); a = a ⊻ (a >> 4); a *= UInt32(0x27d4eb2d); a = a ⊻ (a >> 15)
    return Float32(a) / 4.2949673f9
end

# The drawn quantity at a point. kind 0: M itself (|omega|). kind 1: M is a dye c running from -1 to
# +1, and the drawn quantity is the interface 1 - c^2. The square is taken after interpolating, so
# the interface keeps its width wherever it sits between cells; squaring first and interpolating the
# thin peak makes its width change with the position inside a cell, which shows as contour stripes.
@inline function drawn(M, x, y, z, kind)
    v = tri(M, x, y, z)
    return kind == 1 ? 1f0 - min(v * v, 1f0) : v
end

# Transmittance toward the key light from every cell of a coarse grid.
@kernel function shadow_kernel!(S, @Const(M), Lx, Ly, Lz, lo, hi, dens, step, nsteps::Int32, scale, kind::Int32)
    i, j, k = @index(Global, NTuple)
    # coarse cell centre, in fine voxel coordinates
    x = (i - 0.5f0) * scale + 0.5f0; y = (j - 0.5f0) * scale + 0.5f0; z = (k - 0.5f0) * scale + 0.5f0
    nx, ny, nz = size(M)
    tau = 0f0
    for s in 1:nsteps
        x += Lx * step; y += Ly * step; z += Lz * step
        (x < 1 || y < 1 || z < 1 || x > nx || y > ny || z > nz) && break
        tau += dens * smooth(lo, hi, drawn(M, x, y, z, kind)) * step
    end
    @inbounds S[i, j, k] = exp(-tau)
end

@kernel function march_kernel!(img, @Const(M), @Const(C), @Const(S), ex, ey, ez, rx, ry, rz, ux, uy, uz,
                               fx, fy, fz, th, W::Int32, H::Int32, nsamp::Int32, lo, hi, dens,
                               Lx, Ly, Lz, scale, frameno::UInt32, haze, cut, gs, kind::Int32)
    px, py = @index(Global, NTuple)
    nx, ny, nz = size(M)
    asp = Float32(W) / Float32(H)
    sx = (2f0 * (px - 0.5f0) / W - 1f0) * th * asp
    sy = (1f0 - 2f0 * (py - 0.5f0) / H) * th
    dx = fx + sx * rx + sy * ux; dy = fy + sx * ry + sy * uy; dz = fz + sx * rz + sy * uz
    l = sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
    # slab test against the volume [0.5, n+0.5]
    t0 = -1f30; t1 = 1f30
    for (o, d, n) in ((ex, dx, nx), (ey, dy, ny), (ez, dz, nz))
        if abs(d) < 1f-8
            (o < 0.5f0 + cut || o > n + 0.5f0 - cut) && (t0 = 1f30)
        else
            a = (0.5f0 + cut - o) / d; b = (n + 0.5f0 - cut - o) / d
            t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b))
        end
    end
    r = 0f0; g = 0f0; b = 0f0; T = 1f0
    if t1 > t0 && t1 > 0
        t0 = max(t0, 0f0)
        diag = sqrt(Float32(nx * nx + ny * ny + nz * nz))
        ds = diag / nsamp
        # the start offset depends on the pixel only: a new offset every frame makes thin structures
        # flicker when a step is comparable to their thickness
        jit = hash01(UInt32(px) * UInt32(1973) + UInt32(py) * UInt32(9277))
        t = t0 + jit * ds
        # half-vector for the key light, from this ray
        hx = Lx - dx; hy = Ly - dy; hz = Lz - dz; hl = sqrt(hx * hx + hy * hy + hz * hz)
        hx /= hl; hy /= hl; hz /= hl
        while t < t1 && T > 0.004f0
            x = ex + dx * t; y = ey + dy * t; z = ez + dz * t
            cc = tri(M, x, y, z)
            m = kind == 1 ? 1f0 - min(cc * cc, 1f0) : cc
            # solid above lo..hi, plus a faint haze down to lo/3 so the weaker turbulent
            # vorticity around the cores reads as a translucent cloud
            op = smooth(lo, hi, m) + haze * smooth(0.33f0 * lo, lo, m)
            if op > 0.001f0
                a = 1f0 - exp(-dens * op * ds)
                # normal from the gradient of |omega|
                gx = tri(M, x + gs, y, z) - tri(M, x - gs, y, z)
                gy = tri(M, x, y + gs, z) - tri(M, x, y - gs, z)
                gz = tri(M, x, y, z + gs) - tri(M, x, y, z - gs)
                gl = sqrt(gx * gx + gy * gy + gz * gz) + 1f-6
                nxn = -gx / gl; nyn = -gy / gl; nzn = -gz / gl
                if kind == 1
                    # the gradient of c is normal to the interface; a sheet is lit from the side seen
                    if nxn * dx + nyn * dy + nzn * dz > 0
                        nxn = -nxn; nyn = -nyn; nzn = -nzn
                    end
                    q = clamp(3f0 * cc, -1f0, 1f0)
                else
                    q = clamp(tri(C, x, y, z) / max(m, 1f-6), -1f0, 1f0)
                end
                qa = abs(q)^0.8f0
                if q >= 0
                    cr = PALE[1] + (WARM[1] - PALE[1]) * qa; cg = PALE[2] + (WARM[2] - PALE[2]) * qa; cb = PALE[3] + (WARM[3] - PALE[3]) * qa
                else
                    cr = PALE[1] + (COOL[1] - PALE[1]) * qa; cg = PALE[2] + (COOL[2] - PALE[2]) * qa; cb = PALE[3] + (COOL[3] - PALE[3]) * qa
                end
                # brighter where the vorticity is strong: the cores glow a little through the shading
                core = smooth(hi, 3f0 * hi, m)
                sh = tri(S, (x - 0.5f0) / scale + 0.5f0, (y - 0.5f0) / scale + 0.5f0, (z - 0.5f0) / scale + 0.5f0)
                ndl = nxn * Lx + nyn * Ly + nzn * Lz
                diff = max(ndl, 0f0) * sh
                fill = 0.5f0 * max(-nzn * 0.6f0 - ndl * 0.4f0, 0f0)        # cool fill from below
                ndv = abs(nxn * dx + nyn * dy + nzn * dz)
                rim = (1f0 - ndv)^3
                spec = max(nxn * hx + nyn * hy + nzn * hz, 0f0)^36 * sh
                amb = 0.16f0 + 0.10f0 * sh
                lit = amb + 1.05f0 * diff
                sr = cr * (lit + fill * 0.55f0) + 0.55f0 * spec + 0.25f0 * rim * cr + 0.6f0 * core * cr
                sg = cg * (lit + fill * 0.65f0) + 0.55f0 * spec + 0.25f0 * rim * cg + 0.6f0 * core * cg
                sb = cb * (lit + fill * 0.85f0) + 0.55f0 * spec + 0.25f0 * rim * cb + 0.6f0 * core * cb
                r += T * a * sr; g += T * a * sg; b += T * a * sb
                T *= 1f0 - a
            end
            t += ds
        end
    end
    # background: graded charcoal, a little lighter at the top, vignetted
    v = (py - 0.5f0) / H
    cxn = (px - 0.5f0) / W - 0.5f0; cyn = v - 0.45f0
    vig = 1f0 - 0.55f0 * min(1f0, 2.2f0 * (cxn * cxn * 0.8f0 + cyn * cyn))
    br = (0.060f0 - 0.030f0 * v) * vig; bg = (0.068f0 - 0.034f0 * v) * vig; bb = (0.082f0 - 0.040f0 * v) * vig
    r += T * br; g += T * bg; b += T * bb
    @inbounds img[1, px, py] = r
    @inbounds img[2, px, py] = g
    @inbounds img[3, px, py] = b
end

# filmic curve (ACES fit) then sRGB, with a 1/255 dither
@kernel function develop_kernel!(out, @Const(img), exposure, frameno::UInt32)
    c, px, py = @index(Global, NTuple)
    x = img[c, px, py] * exposure
    y = clamp((x * (2.51f0 * x + 0.03f0)) / (x * (2.43f0 * x + 0.59f0) + 0.14f0), 0f0, 1f0)
    s = y <= 0.0031308f0 ? 12.92f0 * y : 1.055f0 * y^(1f0 / 2.4f0) - 0.055f0
    d = hash01(UInt32(px) * UInt32(7919) + UInt32(py) * UInt32(104729) + UInt32(c) * UInt32(31)) - 0.5f0
    @inbounds out[c, px, py] = unsafe_trunc(UInt8, clamp(s * 255f0 + d + 0.5f0, 0f0, 255f0))
end


struct Renderer{A,B,O}
    W::Int32
    H::Int32
    NS::Int32
    SHR::Int
    S::A
    img::B
    out::O
    light::Vector{Float32}
    vref::Base.RefValue{Float64}
    haze::Float32          # opacity of the faint cloud below lo (0.06 by default)
    cut::Float32           # cells cut away at every face of the box, to see inside
    gs::Float32            # half-width of the difference that gives the shading normal, in cells
    kind::Int32            # 0: draw |omega|; 1: draw the interface 1 - c^2 of a dye c (see drawn)
end

function Renderer(W, H, NS, SHR; haze=0.06, cut=0.0, gs=1.0, kind=0)
    light = Float32[-0.45, -0.55, 0.70]; light ./= sqrt(sum(abs2, light))
    Renderer(Int32(W), Int32(H), Int32(NS), SHR, CUDA.zeros(Float32, SHR, SHR, SHR),
             CUDA.zeros(Float32, 3, W, H), CUDA.zeros(UInt8, 3, W, H), light, Ref(0.0), Float32(haze), Float32(cut), Float32(gs), Int32(kind))
end

read_rows(csv) = [[parse(Float64, x) for x in split(strip(l), ',')] for l in eachline(csv)
                  if !isempty(strip(l)) && !startswith(l, "#")]

# Reference vorticity: the |omega|^2-weighted mean of |omega|, so it follows the strong structures
# and not the empty box; smoothed over frames so the exposure does not flicker.
function update_vref!(R::Renderer, M)
    v = Float64(sum(x -> x^3, M) / max(sum(abs2, M), 1f-20))
    R.vref[] = R.vref[] == 0 ? v : 0.9 * R.vref[] + 0.1 * v
    return R.vref[]
end

# One frame of |omega| (M) coloured by the azimuthal vorticity (C), both (N, N, N) on cells of size h.
# M is drawn (see drawn and R.kind), C sets the colour; vsrc is the field that sets the reference
# level (M itself for |omega|; the interface 1 - c^2 when M is a dye).
function render!(R::Renderer, M, C, row, h, outdir; vsrc=M)
    fr = Int(row[1])
    az, el, dist, tx, ty, tz, fov, lof, hif, dens = Float32.(row[3:12])
    vr = Float32(update_vref!(R, vsrc)); lo = lof * vr; hi = hif * vr
    N = size(M, 1)
    toV(x) = Float32(x / h + 0.5)
    tgt = Float32[toV(tx), toV(ty), toV(tz)]
    eye = tgt .+ Float32(dist / h) .* Float32[cosd(el) * cosd(az), cosd(el) * sind(az), sind(el)]
    fw = tgt .- eye; fw ./= sqrt(sum(abs2, fw))
    rt = Float32[fw[2], -fw[1], 0]; rt ./= sqrt(sum(abs2, rt))
    up = Float32[rt[2] * fw[3] - rt[3] * fw[2], rt[3] * fw[1] - rt[1] * fw[3], rt[1] * fw[2] - rt[2] * fw[1]]
    L = R.light; scale = Float32(N / R.SHR); stepS = 1.5f0; be = CUDABackend()
    shadow_kernel!(be)(R.S, M, L[1], L[2], L[3], lo, hi, dens * Float32(h) * 0.8f0, stepS,
                       Int32(ceil(2N / stepS)), scale, R.kind; ndrange=(R.SHR, R.SHR, R.SHR))
    march_kernel!(be)(R.img, M, C, R.S, eye[1], eye[2], eye[3], rt[1], rt[2], rt[3], up[1], up[2], up[3],
                      fw[1], fw[2], fw[3], Float32(tand(fov / 2)), R.W, R.H, R.NS, lo, hi,
                      dens * Float32(h), L[1], L[2], L[3], scale, UInt32(fr), R.haze, R.cut, R.gs, R.kind; ndrange=(R.W, R.H))
    develop_kernel!(be)(R.out, R.img, 1.0f0, UInt32(fr); ndrange=(3, R.W, R.H))
    open(joinpath(outdir, @sprintf("f_%04d.rgb", fr)), "w") do io
        write(io, Array(R.out))
    end
end
