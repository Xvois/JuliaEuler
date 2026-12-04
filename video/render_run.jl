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
include(joinpath(@__DIR__, "..", "main.jl"))   # guarded: defines everything, runs nothing
include(joinpath(@__DIR__, "volume_render.jl"))

# |omega| and the azimuthal vorticity about the box's vertical axis, at cell centres
@kernel function vort_out!(mag, wth, @Const(u), @Const(v), @Const(w), h, Lh, n::Int)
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
        th = (-Y * ox + X * oy) / r
    end
    @inbounds mag[i, j, k] = m
    @inbounds wth[i, j, k] = th
end

@kernel function div_kernel!(d, @Const(u), @Const(v), @Const(w), h, n::Int)
    i, j, k = @index(Global, NTuple)
    @inbounds d[i, j, k] = (2 <= i <= n - 1 && 2 <= j <= n - 1 && 2 <= k <= n - 1) ?
        abs((u[i+1, j, k] - u[i, j, k]) + (v[i, j+1, k] - v[i, j, k]) + (w[i, j, k+1] - w[i, j, k])) / h : zero(eltype(d))
end

# Diagnostics of the live state; mag and wth are left holding |omega| and omega_theta.
function measure!(mag, wth, U, V, W, h, be)
    n = size(mag, 1)
    div_kernel!(be)(mag, U, V, W, h, n; ndrange=size(mag))   # mag used as scratch here
    divmax = Float64(maximum(mag))
    vort_out!(be)(mag, wth, U, V, W, h, eltype(mag)(L / 2), n; ndrange=size(mag))
    ke = 0.5 * (sum(abs2, U) + sum(abs2, V) + sum(abs2, W)) * Float64(h)^3
    ens = 0.5 * Float64(sum(abs2, mag)) * Float64(h)^3
    wall = Float64(max(maximum(view(mag, 1:6, :, :)), maximum(view(mag, n-5:n, :, :)),
                       maximum(view(mag, :, 1:6, :)), maximum(view(mag, :, n-5:n, :))))
    return (E=ke, Z=ens, divmax=divmax, wmax=Float64(maximum(mag)), wall=wall)
end

function run()
    BACKEND == "gpu" && SCHEME == "rk3" || error("render_run.jl needs --backend gpu --scheme rk3")
    init = early_option("--init", "collide")
    apply_initial_condition!(init, u, v, w)
    U, V, W, P = to_backend(u), to_backend(v), to_backend(w), to_backend(p)
    be = get_backend(U)
    # the rendered fields borrow the Runge-Kutta scratch arrays, which are free between steps
    RK[] = (R=(similar(U), similar(V), similar(W)), Z=(similar(U), similar(V), similar(W)))
    mag = reshape(view(vec(RK[].R[1]), 1:N^3), N, N, N)
    wth = reshape(view(vec(RK[].R[2]), 1:N^3), N, N, N)
    h = T(L / N)
    rows = read_rows(ENV["FRAMES"])
    fdir = get(ENV, "FRAMEDIR", "frames"); mkpath(fdir)
    rend = Renderer(parse.(Int, split(get(ENV, "RES", "960,540,96,64"), ','))...)
    series = open(get(ENV, "SERIES", joinpath(fdir, "series.csv")), "w")
    println(series, "t,energy,enstrophy,divmax,wmax,wall")
    println("$(N)^3, $(init), eta $(eta), $(length(rows)) frames to t = $(rows[end][2])")
    t = 0.0; dt_prev = dt_init; step = 0; ir = 1; t0 = time()
    while ir <= length(rows)
        if t + 1e-9 >= rows[ir][2]
            d = measure!(mag, wth, U, V, W, h, be)
            @printf(series, "%.6f,%.6f,%.6f,%.4g,%.4f,%.4f\n", t, d.E, d.Z, d.divmax, d.wmax, d.wall)
            render!(rend, mag, wth, rows[ir], h, fdir)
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
        rk3_step!(U, V, W, P, dt, h, eta)
        t += dt; step += 1
        any(isnan, U) && error("NaN at step $step, t = $t")
    end
    close(series)
    println("done: $(step) steps in $(round(time() - t0, digits=1)) s")
end

run()
