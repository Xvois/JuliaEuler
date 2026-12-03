# JuliaEuler

Incompressible Euler solver in Julia, 3D on a staggered grid with a little numerical viscosity so it stays stable.

main.jl sets the grid, the time step and the run. sim.jl holds the solver, initial_states.jl the cases, visualise2d.jl and visualise3d.jl the plots, and the snapshots go out through HDF5.

Needs the packages in Project.toml, then run main.jl.
