"""L(u)=−Δₕu−ω²μεu+iωμσu，周期七点，正时间指数，恒定 μ，实虚两平面。 不求逆，不提供吸收边界或向量耦合。"""
import numpy as np

from .._basic import apply


def _numpy(u, epsilon, sigma, dx, dy, dz, omega, mu):
    lap = sum((2*u-np.roll(u, 1, i)-np.roll(u, -1, i))/(h*h)
              for i, h in enumerate((dx, dy, dz), 1))
    return lap - omega*omega*mu*epsilon*u + omega*mu*sigma*np.stack([-u[1], u[0]])


def fdfd_helmholtz_3d(u, epsilon, sigma, spacing, omega, mu, *, backend=None, implementation='default'):
    return apply('fdfd.fdfd_helmholtz_3d', (u, epsilon, sigma,),
                 ((2,), (), ()), 3, (2,),
                 dict(spacing=spacing, omega=omega, mu=mu), _numpy, backend, implementation)
