# JuliaEuler

Incompressible Euler solver in Julia, 3D on a staggered grid with a little numerical viscosity so it stays stable.

main.jl sets the grid, the time step and the run. sim.jl holds the solver as KernelAbstractions kernels, so the same code runs on CPU threads or, with `--backend gpu`, on an NVIDIA card through CUDA.jl. initial_states/ holds the cases (central vortex, ABC flow, Taylor-Green, vortex rings), visualise2d.jl and visualise3d.jl the plots, and the snapshots go out through HDF5.

Two time steppers. The default, `--scheme euler`, is forward Euler with central advection and a Jacobi pressure solve. `--scheme rk3` (sim_rk3.jl) is a three-stage Runge-Kutta step with third-order upwind advection; on the GPU its pressure equation is solved exactly by cosine transforms (pressure_dct.jl). Forward Euler with central advection adds a negative diffusion of about |u|^2 dt / 2, so the euler scheme needs a viscosity above that to stay stable; rk3 does not, and can run at much higher Reynolds number.

video/ renders the vorticity on the GPU from the running solution, frame by frame, without writing snapshots. The collision on the project page is

    FRAMES=frames.csv FRAMEDIR=out RES=1920,1080,320,128 julia --project=. video/render_run.jl \
        --init collide --n 384 --backend gpu --precision Float32 --scheme rk3 --eta 0.001

Needs the packages in Project.toml, then for example `julia --project=. -t auto main.jl --sim --init taylorgreen --n 128 --backend gpu --precision Float32`.

With the euler scheme the advection is central differences. When vortex cores crowd together, as when one ring passes through another, it throws up grid-scale wiggles that the viscosity only holds off at moderate speeds. The rk3 scheme's upwind term damps those wiggles, and also takes out energy at the grid scale: in the 384^3 collision it removes about 60% of the energy lost, the viscosity the rest.
