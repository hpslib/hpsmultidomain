"""
Gauss-Legendre face route (HPS_Multidomain.interpolate = True).

The route is selected when any mixed second-order coefficient is present. A zero
mixed coefficient (pdo.const(0.0)) forces it for an operator that would
otherwise use drop-corner Chebyshev faces, which lets the two routes be compared
on the same problem.
"""
import numpy as np
import pytest
import torch

from hpsmultidomain import pdo
from hpsmultidomain.built_in_funcs import uu_dir_func_greens
from hpsmultidomain.domain_driver import Domain_Driver
from hpsmultidomain.geom import BoxGeometry
from hpsmultidomain.hps_leaf_disc import HPS_Disc, gauss

torch.set_default_dtype(torch.double)


@pytest.mark.parametrize("q", [3, 7, 12])
def test_gauss_nodes_real(q):
    # numpy.polynomial.legendre.legroots returns complex128 under NumPy 2.5;
    # complex nodes made every interpolation matrix complex.
    x = gauss(q)
    assert x.dtype == np.float64
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(x, np.polynomial.legendre.leggauss(q)[0], atol=1e-15)


@pytest.mark.parametrize("d,p", [(2, 8), (3, 6)])
def test_interp_mats_real(d, p):
    H = HPS_Disc(np.full(d, 0.125), np.full(d, p), np.full(d, p - 1), d)
    for name in ("Interp_mat", "Interp_mat_reverse", "Interp_mat_unique", "zzG"):
        assert getattr(H, name).dtype == np.float64, name


def _solve_error(d, p, n, op):
    """Max-norm relative error of the full solution against the Green's function."""
    center = torch.tensor([-1.1, 1.0, 1.2][:d])
    exact = lambda xx: uu_dir_func_greens(d, xx, 0, center=center)
    box = torch.tensor([[0.0] * d, [1.0] * d])
    dom = Domain_Driver(BoxGeometry(box), op, 0, np.full(d, 1.0 / (2 * n)), p=p, d=d)
    dom.build("reduced_cpu", "superLU", verbose=False)
    dom.build_factorize("superLU", verbose=False)
    sol = dom.solve_dir_full(exact).reshape(int(dom.hps.nboxes), -1)
    ref = exact(dom.XXfull).reshape(int(dom.hps.nboxes), -1)
    Jtot = torch.as_tensor(dom.hps.H.JJ.Jtot)
    err = (sol[:, Jtot] - ref[:, Jtot]).abs().max() / ref[:, Jtot].abs().max()
    return dom, float(err)


@pytest.mark.parametrize("d,p,n,tol", [(2, 8, 4, 1e-8), (3, 8, 2, 1e-6)])
def test_forced_gauss_route(d, p, n, tol):
    zero = pdo.const(0.0)
    if d == 2:
        plain = pdo.PDO_2d(pdo.ones, pdo.ones)
        forced = pdo.PDO_2d(pdo.ones, pdo.ones, c12=zero)
    else:
        plain = pdo.PDO_3d(pdo.ones, pdo.ones, pdo.ones)
        forced = pdo.PDO_3d(pdo.ones, pdo.ones, pdo.ones, c12=zero, c13=zero, c23=zero)

    dom_c, err_c = _solve_error(d, p, n, plain)
    dom_g, err_g = _solve_error(d, p, n, forced)

    assert not dom_c.hps.interpolate and np.all(dom_c.hps.q == p - 2)
    assert dom_g.hps.interpolate and np.all(dom_g.hps.q == p - 1)
    assert err_c < tol
    assert err_g < tol
    # Measured 2026-12-01: Gauss within ~1x (2D) and ~3-7x (3D) of drop-corner.
    assert err_g < 20 * err_c
