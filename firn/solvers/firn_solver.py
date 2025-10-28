
# Copyright (C) 2021 by Andrew Hoffman <hoffmaao@uw.edu>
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

r"""Solvers for ice physics models"""

import firedrake
from firedrake import dx, inner, Constant, dx, ds_b
from icepack.optimization import MinimizationProblem, NewtonSolver
from icepack.utilities import default_solver_parameters
from icepack.constants import (
    ice_density as ρ_I,
    year as year)


class FirnSolver:
    def __init__(self,model, **kwargs):
        r"""Solves the firn models of snow densification physics
        This class is responsible for efficiently solving the physics
        problem you have chosen. (This is contrast to classes like
        Firn, which is where you choose what that physics problem
        is.) If you want to make your simulation run faster, you can select
        different solvers and options.
        Parameters
        ----------
        model
            The firn model object -- currently just Herron-Langway model.
        dirichlet_ids : list of int, optional
            Numerical IDs of the boundary segments where the ice velocity
            should be fixed
        side_wall_ids : list of int, optional
            Numerical IDs of the boundary segments where the ice velocity
            should have no normal flow
        densification_solver_type : {'icepack', 'petsc'}, optional
            Use hand-written optimization solver ('icepack') or PETSc SNES
            ('petsc'), defaults to 'icepack'
        densification_solver_parameters : dict, optional
            Options for the diagnostic solver; defaults to a Newton line
            search method with direct factorization of the Hessian using
            MUMPS
        Examples
        --------
        Create a firn solver with inflow on boundary segments 1 and 2
        using the default solver configuration.
        >>> model = icepack.models.Firn()
        >>> solver = icepack.solvers.FirnSolver(model, dirichlet_ids=[1, 2])
        Use an iterative linear solver to hopefully accelerate the code.
        >>> opts = {
        ...     'dirichlet_ids': [1, 2],
        ...     'diagnostic_solver_type': 'petsc',
        ...     'diagnostic_solver_parameters': {
        ...         'ksp_type': 'cg',
        ...         'pc_type': 'ilu',
        ...         'pc_factor_fill': 2
        ...     },
        ...     'prognostic_solver_parameters': {
        ...         'ksp_type': 'gmres',
        ...         'pc_type': 'sor'
        ...     }
        ... }
        >>> solver = icepack.solvers.FlowSolver(model, **opts)
        """
        self._model = model
        self._fields = {}

        self._density_solver_parameters = kwargs.get(
            'density_solver_parameters', default_solver_parameters
        )
        self._velocity_solver_parameters = kwargs.get(
            'velocity_solver_parameters', default_solver_parameters
        )

    @property
    def model(self):
        r"""The frin model that this object solves"""
        return self._model

    @property
    def fields(self):
        r"""The dictionary of all fields that are part of the simulation"""
        return self._fields

    def _setup(self, **kwargs):
        # --- Assign/copy all input fields into self._fields dict
        for name, field in kwargs.items():
            if name in self._fields.keys():
                self._fields[name].assign(field)
            else:
                if isinstance(field, firedrake.Constant):
                    self._fields[name] = firedrake.Constant(field)
                elif isinstance(field, firedrake.Function):
                    self._fields[name] = field.copy(deepcopy=True)
                else:
                    raise TypeError('Input fields must be Constant or Function!')

        # --- Create a "density_old" field if it doesn't exist
        ρ = self._fields.get('density', self._fields.get('ρ'))
        if 'density_old' not in self._fields:
            self._fields['density_old'] = ρ.copy(deepcopy=True)

        w = self._fields.get('firn_velocity', self._fields.get('w'))
        if 'firn_velocity_old' not in self._fields:
            self._fields['firn_velocity_old'] = w.copy(deepcopy=True)

        # --- Unpack everything for form assembly
        h_f = self._fields.get('firn_thickness', self._fields.get('h_f'))
        ρ_s = self._fields.get('surface_density', self._fields.get('ρ_s'))
        a = self._fields.get('accumulation', self._fields.get('a'))

        # --- Build the variational form using self._fields['density_old'] (not a .copy)
        ϕ = firedrake.TestFunction(ρ.function_space())
        η = firedrake.TestFunction(w.function_space())
        dt = Constant(1.)

        # Call your model routines (must take all current self._fields)
        ρflux = self.model.density_gradient_flux(**self._fields)
        Δρ = self.model.densification(**self._fields)
        wflux = self.model.velocity_gradient_flux(**self._fields)
        ρvel = self.model.densification_velocity(**self._fields)
        ρsurface = self.model.density_boundary_conditions(**self._fields)
        wsurface = self.model.velocity_boundary_conditions(**self._fields)

        print("ρsurface assemebled:", firedrake.assemble(ρsurface * ϕ * ds_b).dat.data)
        print("ρfluxassembled:", firedrake.assemble(ρflux * ϕ * dx ).dat.data)
        print("Δρ assembled:", firedrake.assemble(-Δρ * ϕ * dx ).dat.data)
        print("rhodiff assembled:", firedrake.assemble((ρ - self._fields['density_old'])/dt * h_f * ϕ * dx).dat.data)

        # --- Use the density_old Function (not a frozen copy)
        dρ_dt = ρflux - Δρ
        F = (ρ - self._fields['density_old'])/dt * h_f * ϕ * dx + dρ_dt * ϕ * dx + ρsurface * ϕ * ds_b
        G = wflux * η * dx + ρvel * η * dx + wsurface * η * ds_b

        # --- Dirichlet BCs as before
        self._ρbcs = firedrake.DirichletBC(ρ.function_space(), ρ_s, 'bottom')
        self._wbcs = firedrake.DirichletBC(w.function_space(), a*(ρ_I*year**2/1.0e-6)/ρ_s/(h_f), 'bottom')

        degree = ρ.ufl_element().degree()
        fc_params = {'quadrature_degree': (3 * degree[0], 2 * degree[1])}

        densityproblem = firedrake.NonlinearVariationalProblem(
            F, ρ, form_compiler_parameters=fc_params, bcs=self._ρbcs
        )
        velocityproblem = firedrake.NonlinearVariationalProblem(
            G, w, form_compiler_parameters=fc_params, bcs=self._wbcs
        )

        self._density_solver = firedrake.NonlinearVariationalSolver(
            densityproblem, solver_parameters=self._density_solver_parameters
        )
        self._velocity_solver = firedrake.LinearVariationalSolver(
            velocityproblem, solver_parameters=self._velocity_solver_parameters
        )

    def solve_density(self, dt, **kwargs):
        if not hasattr(self, '_density_solver'):
            self._setup(**kwargs)
        else:
            for name, field in kwargs.items():
                self.fields[name].assign(field)

        ρ = self.fields.get('density', self.fields.get('ρ'))
        # --- Update density_old for this step
        self.fields['density_old'].assign(ρ)
        self._density_solver.solve()
        # Call your model routines (must take all current self._fields)
        h_f = self._fields.get('firn_thickness', self._fields.get('h_f'))
        ρflux = self.model.density_gradient_flux(**self._fields)
        Δρ = self.model.densification(**self._fields)
        wflux = self.model.velocity_gradient_flux(**self._fields)
        ρvel = self.model.densification_velocity(**self._fields)
        ρsurface = self.model.density_boundary_conditions(**self._fields)
        wsurface = self.model.velocity_boundary_conditions(**self._fields)
        ϕ = firedrake.TestFunction(ρ.function_space())

        print("ρsurface assemebled:", firedrake.assemble(ρsurface * ϕ * ds_b).dat.data)
        print("ρfluxassembled:", firedrake.assemble(ρflux * ϕ * dx ).dat.data)
        print("Δρ assembled:", firedrake.assemble(-Δρ * ϕ * dx ).dat.data)
        print("rhodiff assembled:", firedrake.assemble((ρ - self._fields['density_old'])/dt * h_f * ϕ * dx).dat.data)
        return ρ.copy(deepcopy=True)


    def solve_velocity(self, dt, **kwargs):
        if not hasattr(self, '_velocity_solver'):
            self._setup(**kwargs)
        else:
            for name, field in kwargs.items():
                self.fields[name].assign(field)

        w = self.fields.get('firn_velocity', self.fields.get('w'))
        self.fields['firn_velocity_old'].assign(w)
        self._velocity_solver.solve()
        return w.copy(deepcopy=True)


    def solve_density_advection(self, dt, **kwargs):
        """
        Advect density horizontally using two-stage (RK2) Lax-Wendroff.
        Solves:
          dρ/dt + div(u * ρ) = 0
        Inputs:
          dt -- time step
          density -- density field to update (must be in self._fields)
          horizontal_velocity -- 2D velocity field (must be in self._fields)
        """
        # Assign or update fields
        for name, field in kwargs.items():
            if name in self._fields:
                self._fields[name].assign(field)
            else:
                if isinstance(field, firedrake.Constant):
                    self._fields[name] = firedrake.Constant(field)
                elif isinstance(field, firedrake.Function):
                    self._fields[name] = field.copy(deepcopy=True)
                else:
                    raise TypeError(f"Input {name} must be Constant or Function.")

        Q = self._fields["density"].function_space()
        rho = self._fields["density"]
        rho_old = self._fields.get("density_old", rho.copy(deepcopy=True))
        u_xy = self._fields["horizontal_velocity"]
        q = firedrake.TestFunction(Q)

        # --- Stage 1: Euler predictor step
        rho_stage = firedrake.Function(Q)
        F_stage = ((rho_stage - rho_old) / dt) * q * firedrake.dx \
                  + firedrake.div(u_xy * rho_old) * q * firedrake.dx
        problem_stage = firedrake.NonlinearVariationalProblem(F_stage, rho_stage)
        solver_stage = firedrake.NonlinearVariationalSolver(problem_stage)
        solver_stage.solve()

        # --- Stage 2: Corrector step (average of old and predicted fields)
        rho_new = firedrake.Function(Q)
        F_new = ((rho_new - rho_old) / dt) * q * firedrake.dx \
                + 0.5 * (firedrake.div(u_xy * rho_old) + firedrake.div(u_xy * rho_stage)) * q * firedrake.dx
        problem_new = firedrake.NonlinearVariationalProblem(F_new, rho_new)
        solver_new = firedrake.NonlinearVariationalSolver(problem_new)
        solver_new.solve()

        # Update density field for next step
        self._fields["density_old"].assign(rho_new)
        self._fields["density"].assign(rho_new)

        return rho_new.copy(deepcopy=True)
