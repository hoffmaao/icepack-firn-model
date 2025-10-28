import firedrake
from firedrake import DirichletBC, sym, sqrt, inner, tr, grad
import icepack
import icepack.plot
from icepack import utilities
from icepack.constants import (year as year, ice_density as ρ_I)
import firn
import numpy as np
import matplotlib.pyplot as plt


Lx, Ly = 640e3, 80e3
ny = 3
nx = int(Lx / Ly) * ny
mesh2d = firedrake.RectangleMesh(nx, ny, Lx, Ly)
mesh = firedrake.ExtrudedMesh(mesh2d, layers=1)#layer_height=1/200)


Q = firedrake.FunctionSpace(
    mesh, family='CG', degree=1,
    vfamily='GL', vdegree=7
)
U = firedrake.FunctionSpace(
    mesh, family='CG', degree=1,
    vfamily='R',vdegree=0
)
V = firedrake.VectorFunctionSpace(mesh, "CG", 2)
S = firedrake.TensorFunctionSpace(mesh, "DG", 1)

u_in, u_out = 10, 240
x,y,ζ = firedrake.SpatialCoordinate(mesh)

velocity_x = u_in + (u_out - u_in) * (x / Lx) ** 2
u_0 = firedrake.interpolate(firedrake.as_vector((velocity_x, 0, 0)), V)

def effective_stress(u):
    ε = firedrake.Function(S).project(sym(grad(u_0)))
    return firedrake.Function(Q).project(sqrt(inner(ε, ε) + tr(ε) ** 2))
ε_e = effective_stress(u_0)
h_f=firedrake.interpolate(firedrake.Constant(200.0),U)


def hl_analytic(rhos0, ζ, h, THL, AHL):
    '''
    Model steady-state firn density and age profiles and bubble close-off, uses m w.e. a^-1
    :param rhos0: surface density
    :param h: depth
    :param THL: 
    :param AHL:
    :return age: age vector of firn column with steady-state dynamics
    :return rho: density vector of firn column with steady state dynamics
    '''
    
    R = 8.314
    RHO_I_MGM   = ρ_I*year**2/(1.0e-6)/1000
    RHO_1_MGM   = 0.550

    hSize = np.size(h)
    rhos = rhos0 / 1000.0

    A = AHL * RHO_I_MGM
    k0 = 11.0 * firedrake.exp(-10160 / (R * THL))
    k1 = 575.0 * firedrake.exp(-21400 / (R * THL))

    # depth of critical density, eqn 8 from Herron and Langway
    h0_55 = 1 / (RHO_I_MGM * k0) * (firedrake.ln(RHO_1_MGM / (RHO_I_MGM - RHO_1_MGM)) - firedrake.ln(rhos / (RHO_I_MGM - rhos)))
    Z0 = firedrake.exp(RHO_I_MGM * k0 * ζ * h + firedrake.ln(rhos / (RHO_I_MGM - rhos)))

    Z1 = firedrake.exp(RHO_I_MGM * k1 * (ζ * h - h0_55) / firedrake.sqrt(A) + firedrake.ln(RHO_1_MGM / (RHO_I_MGM - RHO_1_MGM)))
    Z = firedrake.conditional(h*ζ<h0_55,Z0, Z1)
    rho_h = (RHO_I_MGM * Z) / (1 + Z)
    


    # Zone 1 and Zone 2 repsectively
    rho = rho_h * 1000

    return rho


ρ_s = firedrake.Constant(300.)# initial density at the surface
a = firedrake.Constant(.3)
w = firedrake.interpolate(firedrake.Constant(0.0),Q)
Tavg = firedrake.Constant(273.15-15.) # average temperature
ρ_HL= hl_analytic(ρ_s,ζ,h_f,Tavg,a)
ρ = firedrake.interpolate(ρ_HL,Q)

nz=100
xz = np.array([(Lx/2, Ly/2, i) for i in np.arange(0,1.0,1.0/nz)])
density_0= np.array(ρ.at(xz, tolerance=1e-10))



model = firn.models.FirnModel()
opts = {'density_solver_type': 'petsc',
        'density_solver_parameters': {
        'snes_type': 'newtontr',
        'pc_type': 'lu',
        'pc_factor_mat_solver_type': 'mumps'
        },
        'velocity_solver_parameters': {
        "ksp_type": "preonly",       # since it's a direct solve
        "pc_type": "lu",             # use direct solver
        "pc_factor_mat_solver_type": "mumps",  # scalable LU
        }
        }
solver = firn.solvers.FirnSolver(model, **opts)

final_time = 100
dt = 1/12
num_steps = int(final_time / dt)


ρ_0 = ρ.copy(deepcopy=True)
for step in range(num_steps):
    ρ_0 = ρ.copy(deepcopy=True)
    ρ = solver.solve_density(dt,
                            firn_thickness=h_f,
                            density=ρ,
                            firn_velocity=w,
                            accumulation=a,
                            temperature=Tavg,
                            effective_stress = ε_e,
                            surface_density = ρ_s)
    ρ = firedrake.interpolate(
    firedrake.min_value(ρ, firedrake.Constant(ρ_I*year**2/1.0e-6)),
    ρ.function_space())
    w = solver.solve_velocity(dt,
                            firn_thickness=h_f,
                            density=ρ,
                            firn_velocity=w,
                            accumulation=a,
                            temperature=Tavg,
                            surface_density = ρ_s)
    #print("a min/max:", a.dat.data.min(), a.dat.data.max())
    #print("T min/max:", Tavg.dat.data.min(), Tavg.dat.data.max())
    dρdt = firedrake.interpolate((ρ_0-ρ)/dt, Q)
    xz = np.array([(2, 2, i) for i in np.arange(0,1.0,1.0/nz)])
    #delta_density= np.array(dρdt.at(xz, tolerance=1e-10))
    #fig, ax = plt.subplots()
    #ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],delta_density)
    #ax.set_ylabel(r'density change.($kg/m^3$)')
    #ax.set_xlabel(r'depth.($m$)')
    #plt.show()

    #print("dρ/dt min/max:", dρdt.dat.data.min(), dρdt.dat.data.max())
    #h_f = solver.evolve_thickness(dt,
    # 	                    firn_thickness=h_f,
    # 	                    density=ρ,
    #                       firn_velocity=w,
    #                       accumulation=a)
    #print("Step", step, "density min/max:", ρ.dat.data.min(), ρ.dat.data.max())
    ρ = solver.solve_density_advection(dt, density=ρ, density_old=ρ_0, horizontal_velocity=u_0)
    if step%100==0:
        xz = np.array([(Lx/2, Ly/2, i) for i in np.arange(0,1.0,1.0/nz)])
        density= np.array(ρ.at(xz, tolerance=1e-10))
        fig, ax = plt.subplots()
        ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density,color='red')
        ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density_0,color='black')

        ax.set_ylabel(r'density.($kg/m^3$)')
        ax.set_xlabel(r'depth.($m$)')
        plt.savefig(f'figure_{step}.png')




ρ_1 = solver.solve_density(dt,
                           firn_thickness=h_f,
                            density=ρ,
                            firn_velocity=w,
                            accumulation=a,
                            temperature=Tavg,
                            effective_stress = ε_e,
                            surface_density = ρ_s)

dρdt=firedrake.interpolate((ρ_1-ρ)/dt,Q)

integrand=firedrake.interpolate(dρdt/ρ,Q)
w=utilities.vertically_integrate(integrand,h_f)


w=firedrake.interpolate(a*ρ_I*year**2/1.0e-6/ρ_s/(h_f)-w,Q)\

xz = np.array([(Lx/2, Ly/2, i) for i in np.arange(0,1.0,1.0/nz)])
density= np.array(ρ.at(xz, tolerance=1e-10))
integration= np.array(integrand.at(xz, tolerance=1e-10))
density_vel = np.array(w.at(xz, tolerance=1e-10))

fig, ax = plt.subplots()
ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density,color='red')
ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density_0,color='black')

ax.set_ylabel(r'density.($kg/m^3$)')
ax.set_xlabel(r'depth.($m$)')
plt.show()

fig, ax = plt.subplots()
ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density_vel)
ax.set_ylabel(r'density velocity.($kg/m^3$)')
ax.set_xlabel(r'depth.($m$)')
plt.show()


final_time = 40
dt = 1/12
num_steps = int(final_time / dt)


for step in range(num_steps):

    ρ_0 = ρ.copy(deepcopy=True)
    ρ = solver.solve_density(dt,
                            firn_thickness=h_f,
                            density=ρ,
                            firn_velocity=w,
                            accumulation=firedrake.Constant(.6),
                            temperature=Tavg,
                            effective_stress = ε_e,
                            surface_density = ρ_s)
    ρ = firedrake.interpolate(
    firedrake.min_value(ρ, firedrake.Constant(ρ_I*year**2/1.0e-6)),
    ρ.function_space())
    w = solver.solve_velocity(dt,
                            firn_thickness=h_f,
                            density=ρ,
                            firn_velocity=w,
                            accumulation=a,
                            temperature=Tavg,
                            surface_density = ρ_s)

    #ρ = solver.solve_density_advection(dt, density=ρ, density_old=ρ_0, horizontal_velocity=u_0)

    dρdt = firedrake.interpolate((ρ_0-ρ)/dt, Q)
    #delta_density= np.array(dρdt.at(xz, tolerance=1e-10))
    xz = np.array([(Lx/2, Ly/2, i) for i in np.arange(0,1.0,1.0/nz)])
    density= np.array(ρ.at(xz, tolerance=1e-10))
    fig, ax = plt.subplots()
    ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density,color='red')
    ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density_0,color='black')

    ax.set_ylabel(r'density.($kg/m^3$)')
    ax.set_xlabel(r'depth.($m$)')
    plt.show()


xz = np.array([(Lx/2, Ly/2, i) for i in np.arange(0,1.0,1.0/nz)])
density= np.array(ρ.at(xz, tolerance=1e-10))
fig, ax = plt.subplots()
ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density,color='red')
ax.plot(np.linspace(0,1.0,nz)*h_f.dat.data[0],density_0,color='black')

ax.set_ylabel(r'density.($kg/m^3$)')
ax.set_xlabel(r'depth.($m$)')
plt.show()
