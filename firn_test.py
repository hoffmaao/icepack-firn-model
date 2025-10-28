# Copyright (C) 2020 by Andrew Hoffman <hoffmaao@uw.edu>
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

import firedrake
from firedrake import inner, grad, dx
from icepack.constants import (
    ice_density as ρ_I, gravity as g, glen_flow_law as n
)
from icepack.models.mass_transport import Continuity
from icepack.utilities import add_kwarg_wrapper, get_kwargs_alt



def density(**kwargs):
    r"""Return the density term for the firn action functional

    Density fuction for the firn action functional is

    .. math::
        E(u) = \int_\Omega u\cdot u\; dx

    Parameters
    ----------
    u : firedrake.Function
        ice velocity

    Returns
    -------
    firedrake.Form
    """
    u = kwargs.get('velocity', kwargs.get('u'))
    return .5 * inner(u, u)



def velocity(**kwargs):
    r"""Return the vertical velocity term for the firn action functional

    Density fuction for the firn action functional is

    .. math::
        E(u) = \int_\Omega u\cdot u\; dx

    Parameters
    ----------
    u : firedrake.Function
        ice velocity

    Returns
    -------
    firedrake.Form
    """
    u = kwargs.get('velocity', kwargs.get('u'))
    return .5 * inner(u, u)

class Firn:
    r"""Class for modelling the densificatino of firn
    This class provides functions that solve for the velocity, thickness,
    and density of densifying snow and firn.

    """
    def __init__(self, density=density, velocity=velocity,
                ):
        self.density = add_kwarg_wrapper(density)
        self.velocity = add_kwarg_wrapper(velocity)

    def action(self, **kwargs):
        r"""Return the action functional that gives the shallow ice
        diagnostic model as the Euler-Lagrange equations

        Parameters
        ----------
        velocity : firedrake.Function
        thickness : firedrake.Function
        surface : firedrake.Function
        fluidity : firedrake.Function or firedrake.Constant

        Returns
        -------
        E : firedrake.Form
            the shallow ice action functional

        Other parameters
        ----------------
        **kwargs
            All other keyword arguments will be passed on to the
            'mass', 'gravity' and 'penalty' functionals
        """
        density = self.density(**kwargs) * dx
        velocity = self.velocity(**kwargs) * dx
        return density + velocity

    def scale(self, **kwargs):
        r"""Return the positive, convex part of the action functional

        The positive part of the action functional is used as a dimensional
        scale to determine when to terminate an optimization algorithm.
        """
        return (self.density(**kwargs) + self.velocity(**kwargs)) * dx

    def quadrature_degree(self, **kwargs):
        r"""Return the quadrature degree necessary to integrate the action
        functional accurately"""
        u = kwargs.get('velocity', kwargs.get('u'))
        h = kwargs.get('thickness', kwargs.get('h'))
        s = kwargs.get('surface', kwargs.get('s'))

        degree_u = u.ufl_element().degree()
        degree_h = h.ufl_element().degree()
        degree_s = s.ufl_element().degree()

        return int((n + 1) * degree_h + n * degree_s + degree_u)
