# JuliaEuler

Incompressible Euler solver in Julia, 3D on a staggered grid with a little viscosity so it stays stable.

main.jl sets the grid, the time step and the run. sim.jl holds the solver as KernelAbstractions kernels, so the same code runs on CPU threads or, with `--backend gpu`, on an NVIDIA card through CUDA.jl. initial_states/ holds the cases (central vortex, ABC flow, Taylor-Green, vortex rings), visualise2d.jl and visualise3d.jl the plots, and the snapshots go out through HDF5.

Two time steppers. The default, `--scheme euler`, is forward Euler with central advection and a Jacobi pressure solve. Forward Euler with central advection adds a negative diffusion of about |u|^2 dt / 2, so this scheme needs a viscosity above that to stay stable, and a sponge at the walls. `--scheme rk3` (sim_rk3.jl, GPU only) is a three-stage Runge-Kutta step with third-order upwind advection, an exact pressure solve by cosine transforms (pressure_dct.jl), and free-slip walls done by reflection: every cell is part of the flow, and a stencil that reaches past a wall reads the mirror image. It runs at much higher Reynolds number, and in this box the Taylor-Green vortex is the periodic one, because the walls sit on its symmetry planes. rk3 can also carry a dye, passive or, with gravity, as a density (Boussinesq).

video/ renders on the GPU from the running solution, frame by frame, without writing snapshots. The runs on the project page are

    FRAMES=frames.csv FRAMEDIR=out RES=1920,1080,320,128 julia --project=. video/render_run.jl \
        --init collide --n 384 --backend gpu --precision Float32 --scheme rk3 --eta 0.001
    COLOUR=dye DYE=x ...             --init crossed --n 352 ... --eta 0.001
    COLOUR=interface DYE=rt GRAVITY=1 ... --init rayleigh_taylor --n 352 ... --eta 0.003
    COLOUR=z CUT=0.4 HAZE=0 ...      --init taylorgreen --n 384 ... --eta 0.001

frames.csv holds one row per frame (time, camera, opacity ramp); render_run.jl documents the columns and the other settings.

Needs the packages in Project.toml, then for example `julia --project=. -t auto main.jl --sim --init taylorgreen --n 128 --backend gpu --precision Float32`.

With the euler scheme the advection is central differences. When vortex cores crowd together, as when one ring passes through another, it throws up grid-scale wiggles that the viscosity only holds off at moderate speeds. The rk3 scheme's upwind term damps those wiggles, and also takes energy out at the grid scale; how much is measured for each run on the project page.
