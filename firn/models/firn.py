# Copyright (C) 2020-2021 by Andrew Hoffman <hoffmaao@uw.edu>
#
# This file is part of icepack.
#
# icepack is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The full text of the license can be found in the file LICENSE in the
# icepack source directory or at <http://www.gnu.org/licenses/>.

from operator import itemgetter
import firedrake
from firedrake import (
    conditional, ge, max_value, grad, exp, log, inner, outer, sym, Identity, tr as trace, sqrt, dx, ds_b, ds_v
)

from firn.models.firn_transport import Continuity
from icepack.optimization import MinimizationProblem, NewtonSolver
from firn.constants import (
    ice_density as ρ_I,
    water_density as ρ_W,
    gravity as g,
    ideal_gas as R,
    act_grain_growth as Eg,
    act_water_ice as Ec,
    clausius_clapeyron as beta,
    creep_coefficient_high as kcHh,
    creep_coefficient_low as kcLw,
    grain_growth_coefficient as kg,
    heat_capacity as cpi,
    melting_temperature as mt,
    year as year
)
from icepack.utilities import (
	eigenvalues,
    add_kwarg_wrapper,
    vertically_integrate,
    depth_average,
    lift3d
)

import sympy
from sympy import legendre as sympy_legendre

def boundary_legendre_weight(q,ζ_value):
    r"""Return the weighted depth average of a function on an extruded mesh"""

    def weight(n, ζ):
        """Compute the normalization factor for Legendre polynomials."""
        norm = sympy.integrate(sympy_legendre(n, ζ) ** 2, (ζ, 0, 1))  # L2 norm squared
        return sympy_legendre(n, ζ) / norm  # Return symbolic expression

    def legendre(n, ζ):
        """Map Legendre polynomial to the domain [0,1]."""
        return sympy_legendre(n, 2 * ζ - 1)

    Q = q.function_space()
    mesh = Q.mesh()
    ζ = firedrake.SpatialCoordinate(mesh)[mesh.geometric_dimension() - 1]

    xdegree_q, zdegree_q = q.ufl_element().degree()

    ζsym = sympy.symbols("ζsym", positive=True)

    full_weight_symbolic = sum(
        [
            legendre(k, ζ_value) * weight(k, ζsym)  # Symbolic expression
            for k in range(zdegree_q)
        ]
    ).doit() 

    weight_function_numeric = sympy.lambdify(ζsym, full_weight_symbolic, "numpy")

    # Compute the weighted depth average
    q_boundary = depth_average(q, weight=weight_function_numeric(ζ))

    return q_boundary

def critical_density_depth(rho, h_f, rho_crit=900.0):
    """
    For each vertical column, return the physical depth where rho = rho_crit.
    Returns a Firedrake Function on the base mesh (horizontal field).
    """
    Q = rho.function_space()
    mesh = Q.mesh()
    base_mesh = mesh._base_mesh

    ndofs = rho.dat.data_ro.size
    # Try to infer zdegree and ncols robustly:
    try:
        # Works for most tensor-product extruded spaces
        zdegree = Q.finat_element.space_dimension()[1]
    except Exception:
        zdegree = Q.ufl_element().degree()[1]

    if ndofs % zdegree != 0:
        raise ValueError(f"Cannot evenly divide ndofs={ndofs} by zdegree={zdegree}")

    ncols = ndofs // zdegree

    # Get GL node locations on [0,1]
    from numpy.polynomial.legendre import leggauss
    _, gl_nodes = leggauss(zdegree)
    zetas = 0.5 * (gl_nodes + 1)  # shift from [-1,1] to [0,1]

    # Reshape rho into (ncols, zdegree)
    rho_vals = rho.dat.data_ro.reshape((ncols, zdegree))
    h_vals = h_f.dat.data_ro  # should be (ncols,)

    depths = np.zeros(ncols)
    for col in range(ncols):
        profile = rho_vals[col]
        h = h_vals[col]
        # Find where profile crosses rho_crit
        idx = np.where(profile >= rho_crit)[0]
        if len(idx) == 0:
            z_star = h  # firn everywhere
        elif idx[0] == 0:
            z_star = 0  # all ice
        else:
            i = idx[0]
            # Linear interpolation in (zeta, rho)
            zeta_hi = zetas[i]
            zeta_lo = zetas[i-1]
            rho_hi = profile[i]
            rho_lo = profile[i-1]
            # Interpolate
            if rho_hi == rho_lo:
                zeta_star = zeta_lo
            else:
                zeta_star = zeta_lo + (rho_crit - rho_lo) * (zeta_hi - zeta_lo) / (rho_hi - rho_lo)
            z_star = zeta_star * h
        depths[col] = z_star

    # Write to a Firedrake Function on the base mesh
    Q2d = firedrake.FunctionSpace(base_mesh, "CG", 1)
    depth_func = firedrake.Function(Q2d)
    depth_func.dat.data[:] = depths
    return depth_func

def dz(f, h_f):
    return -f.dx(2) / h_f

def density2stress(ρ,h_f):
    Q=ρ.function_space()
    mesh=Q.mesh()
    xdegree, zdegree = ρ.ufl_element().degree()
    W = firedrake.FunctionSpace(mesh,family='DG',degree=xdegree,vfamily='GL',vdegree=zdegree+1)
    integrand=firedrake.interpolate(-ρ*g,Q)
    return firedrake.interpolate(vertically_integrate(integrand),W)

def fac(ρ, h_f):
    # firn air content function
    Q=ρ.function_space()
    mesh=Q.mesh()
    xdegree, zdegree = ρ.ufl_element().degree()
    W = firedrake.FunctionSpace(mesh,family='DG',degree=xdegree,vfamily='GL',vdegree=zdegree+1)
    integrand=(firedrake.Constant(ρ_I*year**2/1.0e-6)-ρ)
    return firedrake.interpolate(vertically_integrate(integrand),W)


def HerronLangway(ρ, a, T, ρ_crit=550.0, k1=11.0, k2=575.0, Q1=10.16, Q2=21.4, aHL=1.0, bHL=0.5,**kwargs):
    r""" Herron-Langway densification model
    Need to understand the units of k1 and k2 and make sure
    these are consistent with the model units.
    """

    c = firedrake.conditional(ρ<ρ_crit,k1*exp(-Q1/(R*T))*(a*ρ_I/ρ_W)**aHL,k2*exp(-Q2/(R*T))*(a*ρ_I/ρ_W)**bHL)
    dρdt = firedrake.interpolate(c*((ρ_I * year**2/1.0e-6)-ρ),ρ.function_space())
    return dρdt




class FirnModel:
    r"""Class for modeling depth dependent density profile

    This class solves for the firn density and vertical velocity (additional
    energy density solutions are also in the developmental scope of the model).
    This will allow a thermodynamically consistent derivation of the firn density.
    Alternative models for the densification rate can be supplied via dρdt.
    """

    def __init__(self, dρdt=HerronLangway, n=firedrake.Constant(4.), ε_0=firedrake.Constant(1e-8)):
        self.dρdt=add_kwarg_wrapper(dρdt)
        self.n=n
        self.ε_0=ε_0

    def density_gradient_flux(self, **kwargs):
        r"""Return the density gradient contribution to density residual
        Parameters
        ----------
        h_f : firedrake.Function
            firn thickness
        w_f : firedrake.Function
            firn velocity
        ρ   : firedrake.Function
            firn density
        a   : firdrake.Function
            surface accumulation
        """
        keys = (
            "firn_thickness",
            "firn_velocity",
            "density",
            "accumulation"
        )

        h_f, w, ρ, a = itemgetter(*keys)(kwargs)

        Q = ρ.function_space()

        return w*dz(ρ,h_f)*h_f

    def densification(self, **kwargs):
        r"""Return the densification part of the density residual
        This form solves for the \frac{dρ}{dt} component of the
        density residual, which is often the term varied across different
        firn models.
        Parameters
        ----------
        ε_e : firedrake.Function
            effective stress
        h_f : firedrake.Function
            firn thickness
        w   : firedrake.Function
            compaction velocity
        ρ   : firedrake.Function
            frin density
        T : firdrake.Function
            firn temperature
        a   : firedrake.Function
            surface accumulation
        """

        keys = (
            "effective_stress",
            "firn_thickness",
            "firn_velocity",
            "density",
            "temperature",
            "accumulation"
        )

        ε_e, h_f, w, ρ, T, a= itemgetter(*keys)(kwargs)

        U=w.function_space()

        dρdt = self.dρdt(ρ, a, T, **kwargs)

        r_h = ε_e/(abs(dz(w,h_f)*h_f)+self.ε_0)
        m = 1.0 - 1.0/self.n
        scale = firedrake.project((r_h**2 + 1)**(m/2),U)


        return dρdt*firedrake.conditional(ρ>550,scale*dρdt,dρdt)

    def velocity_gradient_flux(self, **kwargs):
        r"""Return the velocity gradient part of the
        veloctiy residual
        Parameters
        ----------
        h_f : firedrake.Function
            firn thickness
        w_f : firedrake.Function
            firn densification velocity
        ρ   : firedrake.Function
            frin density
        """
        keys = ("firn_thickness",
            "firn_velocity",
            "density"
        )
        h_f, w, ρ = itemgetter(*keys)(kwargs)

        Q = w.function_space()

        return ρ*dz(w,h_f)*h_f

    def densification_velocity(self, **kwargs):
        r"""Return the densification velocity part of
        the density residual
        Parameters
        ----------
        h_f : firedrake.Function
            firn thickness
        w_f : firedrake.Function
            firn densification velocity
        ρ   : firedrake.Function
            frin density
        T_f : firedrake.Function
            firn temperature
        a   : firedrake.Function
            surface accumulation
        """

        keys = (
            "firn_thickness",
            "firn_velocity",
            "density",
            "temperature",
            "accumulation"
        )

        h_f, w, ρ, T, a = itemgetter(*keys)(kwargs)

        dρdt = self.dρdt(ρ, a, T, **kwargs)

        Q = w.function_space()

        return dρdt/h_f

    def density_boundary_conditions(self,**kwargs):
        r"""Return the densification velocity part of
        the density residual
        Parameters
        ----------
        ρ   : firedrake.Function
            frin density
        ρ_s   : firedrake.Function
            surface density
        """
        keys = (
            "density",
            "surface_density",
        )

        ρ, ρ_s = itemgetter(*keys)(kwargs)

        Q = ρ.function_space()

        return (ρ-ρ_s)

    def velocity_boundary_conditions(self,**kwargs):
        r"""Return the densification velocity part of
        the density residual
        Parameters
        ----------
        w : firedrake.Function
            firn densification velocity
        a   : firedrake.Function
            surface accumulation
        """
        keys = (
            "firn_velocity",
            "firn_thickness",
            "surface_density",
            "accumulation"
        )

        w, h_f, ρ_s, a = itemgetter(*keys)(kwargs)

        Q = w.function_space()

        w_s = a*(ρ_I*year**2/1.0e-6)/ρ_s/(h_f)

        return (w-w_s)

    def evolve_thickness(self, ρ, w, h_f, a, dt, ρ_crit=900.0):
        """
        Evolve firn thickness using projected surface/basal density and compaction velocity
        with optional truncation.
        """
        Q=ρ.function_space()
        mesh=Q.mesh()
        ζ = firedrake.SpatialCoordinate(mesh)[mesh.geometric_dimension() - 1]
        xdegree, zdegree = ρ.ufl_element().degree()

        # --- Compute weighted projections at top and bottom

        ρ_s = boundary_legendre_weight(ρ, ζ_value=1)
        ρ_b = boundary_legendre_weight(ρ, ζ_value=0)
        w_b = boundary_legendre_weight(w, ζ_value=0)

        # --- Update firn thickness
        dhf_dt = (ρ_s * a - ρ_b * w_b) / depth_average(ρ)

        h_f_new = h_f + dt * dhf_dt

        # --- Optional truncation based on critical density
        mask = firedrake.conditional(ρ < ρ_crit, 1.0, 0.0)
        return firedrake.max_value(h_f_new * mask + h_f * (1 - mask),critical_density_depth(ρ, h_f, rho_crit=900.0))
