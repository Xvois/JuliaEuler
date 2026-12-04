# Runs a JuliaEuler case on the GPU with the rk3 scheme and renders frames of the vorticity from the
# live state as it goes, landing the time step exactly on each frame's time, so no snapshots are
# written. Each frame is raw 8-bit RGB; a diagnostics row per frame goes to SERIES.
#
#   FRAMES=frames.csv FRAMEDIR=out RES=1920,1080,320,160 SERIES=series.csv \
#     julia --project=. video/render_run.jl --init collide --n 384 --backend gpu --precision Float32 \
#           --scheme rk3 --eta 0.001
#
# frames.csv, one row per frame:  frame, t, az, el, dist, tx, ty, tz, fov_deg, lo, hi, density
# (camera azimuth and elevation in degrees, distance and look-at point in box units, opacity ramp
# lo..hi in multiples of the reference vorticity; see volume_render.jl). RES is width, height,
# samples per ray and the shadow grid size.
#
# COLOUR sets what the two colours mean:
#   theta  the sign of the vorticity going round the box's vertical axis (default; for rings on it)
#   z      the sign of the vertical vorticity, turning one way or the other seen from above
#   interface  draws the dye's interface, 1 - c^2, instead of the vorticity, coloured by c
#   dye    a passive dye, +1 in the fluid that started on one side of a plane and -1 on the other;
#          DYE=x or DYE=z picks the plane's normal, DYE=z:2.2 also its position (default L/2);
#          DYE=rt puts the +1 fluid over the -1 fluid with a rippled interface at z = L/2
# GRAVITY=g makes the dye a density (Boussinesq): +1 heavy, -1 light, vertical force -g c.
# BLUR=s draws the interface (COLOUR=interface) from the dye blurred by s cells (default 0).
# HAZE sets the opacity of the faint cloud below the threshold (default 0.06); CUT, in box units,
# cuts that much off every face of the box so the inside can be seen.
# SLICES=path appends |omega| and the colour field in the plane y = L/2 for every frame.
# TRACK=z moves the look-at point up and down with the vorticity: tz is then an offset from the
# |omega|^2-weighted mean height, smoothed over frames.
include(joinpath(@__DIR__, "..", "main.jl"))   # guarded: defines everything, runs nothing
include(joinpath(@__DIR__, "volume_render.jl"))
using Random

# |omega| and, in wth, the signed quantity that sets the colour (mode 1 theta, 2 z, 3 dye times
# |omega|), at cell centres
@kernel function vort_out!(mag, wth, @Const(u), @Const(v), @Const(w), @Const(dye), h, Lh, n::Int, mode::Int)
    i, j, k = @index(Global, NTuple)
    T = eltype(mag)
    m = zero(T); th = zero(T)
    @inbounds if 2 <= i <= n - 1 && 2 <= j <= n - 1 && 2 <= k <= n - 1
        uc(a, b, c) = T(0.5) * (u[a, b, c] + u[a+1, b, c])
        vc(a, b, c) = T(0.5) * (v[a, b, c] + v[a, b+1, c])
        wc(a, b, c) = T(0.5) * (w[a, b, c] + w[a, b, c+1])
        s = T(0.5) / h
        ox = (wc(i, j+1, k) - wc(i, j-1, k) - vc(i, j, k+1) + vc(i, j, k-1)) * s
        oy = (uc(i, j, k+1) - uc(i, j, k-1) - wc(i+1, j, k) + wc(i-1, j, k)) * s
        oz = (vc(i+1, j, k) - vc(i-1, j, k) - uc(i, j+1, k) + uc(i, j-1, k)) * s
        m = sqrt(ox * ox + oy * oy + oz * oz)
        X = (T(i) - T(0.5)) * h - Lh
        Y = (T(j) - T(0.5)) * h - Lh
        r = sqrt(X * X + Y * Y) + T(1e-6)
        th = mode == 1 ? (-Y * ox + X * oy) / r : mode == 2 ? oz : clamp(dye[i, j, k], -one(T), one(T)) * m
        if mode == 4          # the dye interface instead of the vorticity
            cd = clamp(dye[i, j, k], -one(T), one(T))
            m = one(T) - cd * cd; th = copysign(m, cd)   # each side of the interface takes its fluid's colour
        end
    end
    @inbounds mag[i, j, k] = m
    @inbounds wth[i, j, k] = th
end

# One pass of a Gaussian blur along one axis, mirrored at the walls (weights w, radius length(w)-1)
@kernel function blur1!(dst, @Const(src), @Const(wt), axis::Int)
    i, j, k = @index(Global, NTuple)
    n = size(src, 1); r = length(wt) - 1
    acc = wt[1] * src[i, j, k]
    for q in 1:r
        a = axis == 1 ? (clamp(i - q, 1, n), j, k) : axis == 2 ? (i, clamp(j - q, 1, n), k) : (i, j, clamp(k - q, 1, n))
        b = axis == 1 ? (clamp(i + q, 1, n), j, k) : axis == 2 ? (i, clamp(j + q, 1, n), k) : (i, j, clamp(k + q, 1, n))
        @inbounds acc += wt[q + 1] * (src[a...] + src[b...])
    end
    @inbounds dst[i, j, k] = acc
end

# Gaussian blur of src (sigma in cells) into a, using b as scratch
function blur3!(a, b, src, sigma)
    r = ceil(Int, 3sigma)
    w = [exp(-q^2 / (2sigma^2)) for q in 0:r]; w ./= (w[1] + 2sum(w[2:end]))
    wt = to_backend(eltype(a).(w)); be = get_backend(a)
    blur1!(be)(a, src, wt, 1; ndrange=size(a))
    blur1!(be)(b, a, wt, 2; ndrange=size(a))
    blur1!(be)(a, b, wt, 3; ndrange=size(a))
    return a
end

@kernel function div_kernel!(d, @Const(u), @Const(v), @Const(w), h, n::Int)
    i, j, k = @index(Global, NTuple)
    @inbounds d[i, j, k] = (2 <= i <= n - 1 && 2 <= j <= n - 1 && 2 <= k <= n - 1) ?
        abs((u[i+1, j, k] - u[i, j, k]) + (v[i, j+1, k] - v[i, j, k]) + (w[i, j, k+1] - w[i, j, k])) / h : zero(eltype(d))
end

# Diagnostics of the live state; mag and wth are left holding |omega| and omega_theta.
function measure!(mag, wth, U, V, W, h, be, dye, mode)
    n = size(mag, 1)
    div_kernel!(be)(mag, U, V, W, h, n; ndrange=size(mag))   # mag used as scratch here
    divmax = Float64(maximum(mag))
    vort_out!(be)(mag, wth, U, V, W, dye, h, eltype(mag)(L / 2), n, mode; ndrange=size(mag))
    ke = 0.5 * (sum(abs2, U) + sum(abs2, V) + sum(abs2, W)) * Float64(h)^3
    ens = 0.5 * Float64(sum(abs2, mag)) * Float64(h)^3
    wall = Float64(max(maximum(view(mag, 1:6, :, :)), maximum(view(mag, n-5:n, :, :)),
                       maximum(view(mag, :, 1:6, :)), maximum(view(mag, :, n-5:n, :))))
    prof = Float64.(Array(vec(sum(abs2, mag; dims=(1, 2)))))
    cz = sum(prof .* ((1:n) .- 0.5) .* Float64(h)) / max(sum(prof), 1e-30)
    return (E=ke, Z=ens, divmax=divmax, wmax=Float64(maximum(mag)), wall=wall, cz=cz)
end

function run()
    BACKEND == "gpu" && SCHEME == "rk3" || error("render_run.jl needs --backend gpu --scheme rk3")
    init = early_option("--init", "collide")
    # rayleigh_taylor starts at rest; the dye (DYE=rt, GRAVITY > 0) drives it
    init == "rayleigh_taylor" || apply_initial_condition!(init, u, v, w)
    U, V, W, P = to_backend(u), to_backend(v), to_backend(w), to_backend(p)
    be = get_backend(U)
    # the rendered fields borrow the Runge-Kutta scratch arrays, which are free between steps
    RK[] = (R=(similar(U), similar(V), similar(W)), Z=(similar(U), similar(V), similar(W)))
    mag = reshape(view(vec(RK[].R[1]), 1:N^3), N, N, N)
    wth = reshape(view(vec(RK[].R[2]), 1:N^3), N, N, N)
    smooth_dye = reshape(view(vec(RK[].R[3]), 1:N^3), N, N, N)
    # optional softening of the dye before its interface is drawn, in cells
    blur = parse(Float64, get(ENV, "BLUR", "0"))
    h = T(L / N)
    mode = Dict("theta" => 1, "z" => 2, "dye" => 3, "interface" => 4)[get(ENV, "COLOUR", "theta")]
    dye = nothing
    if mode >= 3
        # DYE = x or z, optionally with the plane's position, e.g. z:2.2 (default the box centre)
        spec = split(get(ENV, "DYE", "x"), ':')
        axis = spec[1]; plane = length(spec) > 1 ? parse(Float64, spec[2]) : L / 2
        if axis == "rt"
            # heavy (+1) over light (-1) at z = L/2, the interface rippled by random wall-fitting
            # modes cos(m pi x / L) cos(n pi y / L), 3 <= m, n <= 12, with an rms height of 0.02
            rng = Random.MersenneTwister(3)
            modes = [(m, n, randn(rng)) for m in 0:12, n in 0:12 if 3 <= hypot(m, n) <= 12]
            xs = ((1:N) .- 0.5) .* (L / N)
            eta_xy = [sum(a * cospi(m * x / L) * cospi(n * y / L) for (m, n, a) in modes) for x in xs, y in xs]
            eta_xy .*= 0.02 / sqrt(sum(abs2, eta_xy) / length(eta_xy))
            width = 3L / N
            c = [tanh((xs[k] - L / 2 - eta_xy[i, j]) / width) for i in 1:N, j in 1:N, k in 1:N]
        else
            c = [tanh((((axis == "x" ? i : k) - 0.5) * L / N - plane) / (2L / N)) for i in 1:N, j in 1:N, k in 1:N]
        end
        dye = to_backend(T.(c))
    end
    gravity = parse(Float64, get(ENV, "GRAVITY", "0"))
    track = get(ENV, "TRACK", "") == "z"
    cz_s = NaN
    rows = read_rows(ENV["FRAMES"])
    fdir = get(ENV, "FRAMEDIR", "frames"); mkpath(fdir)
    rend = Renderer(parse.(Int, split(get(ENV, "RES", "960,540,96,64"), ','))...;
                    haze=parse(Float64, get(ENV, "HAZE", "0.06")), cut=parse(Float64, get(ENV, "CUT", "0")) * N / L,
                    kind=mode == 4 ? 1 : 0)
    series = open(get(ENV, "SERIES", joinpath(fdir, "series.csv")), "w")
    println(series, "t,energy,enstrophy,divmax,wmax,wall,cz")
    println("$(N)^3, $(init), eta $(eta), colour $(mode), $(length(rows)) frames to t = $(rows[end][2])")
    t = 0.0; dt_prev = dt_init; step = 0; ir = 1; t0 = time()
    while ir <= length(rows)
        if t + 1e-9 >= rows[ir][2]
            dsrc = dye === nothing ? P : (mode == 4 && blur > 0 ? blur3!(smooth_dye, mag, dye, blur) : dye)
            d = measure!(mag, wth, U, V, W, h, be, dsrc, mode)
            @printf(series, "%.6f,%.6f,%.6f,%.4g,%.4f,%.4f,%.4f\n", t, d.E, d.Z, d.divmax, d.wmax, d.wall, d.cz)
            row = copy(rows[ir])
            if track
                a = parse(Float64, get(ENV, "TRACK_SMOOTH", "0.08"))
                cz_s = isnan(cz_s) ? d.cz : cz_s + a * (d.cz - cz_s)
                row[8] += cz_s - L / 2
            end
            if mode == 4    # draw the interface from the dye itself (blurred if BLUR > 0); mag sets the level
                render!(rend, dsrc, wth, row, h, fdir; vsrc=mag)
            else
                render!(rend, mag, wth, row, h, fdir)
            end
            if get(ENV, "DUMP_FRAME", "") == string(ir - 1)   # the rendered fields of one frame, for tests
                open(joinpath(fdir, "dump.f32"), "w") do io
                    write(io, Array(mag)); write(io, Array(wth))
                end
            end
            if haskey(ENV, "SLICES")       # |omega| and the colour field in the plane y = L/2, Float32 (N, N) each
                open(ENV["SLICES"], ir == 1 ? "w" : "a") do io
                    write(io, Array(view(mag, :, N ÷ 2, :))); write(io, Array(view(wth, :, N ÷ 2, :)))
                end
            end
            if ir % 30 == 1
                @printf("t=%.3f step %d  E=%.5f  Z=%.2f  |w|max=%.2f  |div|max=%.3g  wall %.2f  frame %d  %.1fs\n",
                        t, step, d.E, d.Z, d.wmax, d.divmax, d.wall, ir, time() - t0)
                flush(stdout)
            end
            ir += 1
            continue
        end
        dt = compute_dt(U, V, W, dx, dy, dz; cfl=cfl, dt_min=dt_min, dt_max=dt_max, eta=eta,
                        diff_cfl=diff_cfl, dt_prev=dt_prev, max_growth=max_dt_growth)
        dt_prev = dt                       # the growth limit follows the stable step, not the clipped one
        dt = T(min(Float64(dt), max(rows[ir][2] - t, 1e-7)))
        rk3_step!(U, V, W, P, dt, h, eta; dye=dye, gravity=gravity)
        t += dt; step += 1
        any(isnan, U) && error("NaN at step $step, t = $t")
    end
    close(series)
    println("done: $(step) steps in $(round(time() - t0, digits=1)) s")
end

run()
