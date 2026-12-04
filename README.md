# JuliaEuler

Incompressible Euler solver in Julia, 3D on a staggered grid with a little numerical viscosity so it stays stable.

main.jl sets the grid, the time step and the run. sim.jl holds the solver as KernelAbstractions kernels, so the same code runs on CPU threads or, with `--backend gpu`, on an NVIDIA card through CUDA.jl. initial_states/ holds the cases (central vortex, ABC flow, Taylor-Green, vortex rings), visualise2d.jl and visualise3d.jl the plots, and the snapshots go out through HDF5.

Needs the packages in Project.toml, then for example `julia --project=. -t auto main.jl --sim --init taylorgreen --n 128 --backend gpu --precision Float32`.

The advection is central differences. When vortex cores crowd together, as when one ring passes through another, it throws up grid-scale wiggles that the viscosity only holds off at moderate speeds.
