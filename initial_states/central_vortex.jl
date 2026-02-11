"""
Initialize a smooth divergence-free central vortex using a Gaussian streamfunction.
u = dψ/dy, v = dψ/dx, w = 0
"""
function init_central_vortex!(u::AbstractArray{TF,3}, v::AbstractArray{TF,3}, w::AbstractArray{TF,3};
							 amp::TF=TF(0.5), radius::TF=TF(L/5), z_radius::TF=TF(L/3),
							 angular_amp::TF=TF(0.15), angular_mode::Int=2, angular_phase::TF=TF(0.3),
							 detail_amp::TF=TF(0.08), detail_scale::TF=TF(0.35), detail_mode::Int=6,
							 detail_phase::TF=TF(-0.2), detail_radial_freq::TF=TF(6)) where {TF<:AbstractFloat}
	N = size(u, 1) - 1
	cx, cy, cz = TF(L/2), TF(L/2), TF(L/2)
	sigma2 = radius * radius
	zsigma2 = z_radius * z_radius
	detail_sigma2 = (radius * detail_scale) * (radius * detail_scale)
	detail_zsigma2 = (z_radius * detail_scale) * (z_radius * detail_scale)
	half = TF(0.5)

	fill!(u, zero(TF))
	fill!(v, zero(TF))
	fill!(w, zero(TF))

	# u faces: x = x + 0.5*dx, y = y, z = z
	@inbounds for z in 1:N
		z_pos = TF(z) * TF(dz)
		rz = z_pos - cz
		rz2_term = (rz * rz) / zsigma2
		for y in 1:N
			y_pos = TF(y) * TF(dy)
			ry = y_pos - cy
			ry2_term = (ry * ry) / sigma2
			for x in 1:N+1
				x_pos = (TF(x) - half) * TF(dx)
				rx = x_pos - cx
				rx2 = rx * rx
				r2_term = rx2 / sigma2 + ry2_term + rz2_term
				r2_term_detail = rx2 / detail_sigma2 + (ry * ry) / detail_sigma2 + (rz * rz) / detail_zsigma2
				theta = atan(ry, rx)
				rxy = sqrt(rx2 + ry * ry)
				modulation = TF(1) + angular_amp * cos(TF(angular_mode) * theta + angular_phase)
				detail = detail_amp * cos(TF(detail_mode) * theta + detail_phase) *
						 cos(detail_radial_freq * rxy / radius) * exp(-half * r2_term_detail)
				psi = amp * exp(-half * r2_term) * (modulation + detail)
				dpsi_dy = -psi * ry / sigma2
				u[x,y,z] = dpsi_dy
			end
		end
	end

	# v faces: x = x, y = y + 0.5*dy, z = z
	@inbounds for z in 1:N
		z_pos = TF(z) * TF(dz)
		rz = z_pos - cz
		rz2_term = (rz * rz) / zsigma2
		for y in 1:N+1
			y_pos = (TF(y) - half) * TF(dy)
			ry = y_pos - cy
			ry2_term = (ry * ry) / sigma2
			for x in 1:N
				x_pos = TF(x) * TF(dx)
				rx = x_pos - cx
				rx2 = rx * rx
				r2_term = rx2 / sigma2 + ry2_term + rz2_term
				r2_term_detail = rx2 / detail_sigma2 + (ry * ry) / detail_sigma2 + (rz * rz) / detail_zsigma2
				theta = atan(ry, rx)
				rxy = sqrt(rx2 + ry * ry)
				modulation = TF(1) + angular_amp * cos(TF(angular_mode) * theta + angular_phase)
				detail = detail_amp * cos(TF(detail_mode) * theta + detail_phase) *
						 cos(detail_radial_freq * rxy / radius) * exp(-half * r2_term_detail)
				psi = amp * exp(-half * r2_term) * (modulation + detail)
				v[x,y,z] = psi * rx / sigma2
			end
		end
	end

	enforce_boundary!(u, v, w)
end
