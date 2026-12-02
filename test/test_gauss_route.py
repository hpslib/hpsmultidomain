"""
Gauss-Legendre face route (HPS_Multidomain.interpolate = True) and the
boundary_nodes option that selects it.

boundary_nodes='auto' picks Gauss faces when any mixed second-order coefficient
is present (even a zero one), 'gauss' forces them, and 'chebyshev' forces
drop-corner faces. Forcing Gauss faces on an operator that would otherwise use
drop-corner faces lets the two routes be compared on the same problem.
"""
from argparse import Namespace

import numpy as np
import pytest
import torch

from hpsmultidomain import pdo
from hpsmultidomain.argparse_driver import run_from_args
from hpsmultidomain.built_in_funcs import uu_dir_func_greens
from hpsmultidomain.domain_driver import Domain_Driver
from hpsmultidomain.geom import BoxGeometry
from hpsmultidomain.hps_leaf_disc import HPS_Disc, gauss

torch.set_default_dtype(torch.double)


def _laplace(d, mixed=None):
    """-Laplacian; mixed=c adds c12 (and c13, c23 in 3D) equal to the constant c."""
    kw = {}
    if mixed is not None:
        names = ('c12',) if d == 2 else ('c12', 'c13', 'c23')
        kw = {name: pdo.const(mixed) for name in names}
    if d == 2:
        return pdo.PDO_2d(pdo.ones, pdo.ones, **kw)
    return pdo.PDO_3d(pdo.ones, pdo.ones, pdo.ones, **kw)


def _driver(d, p, n, op, **kw):
    box = torch.tensor([[0.0] * d, [1.0] * d])
    return Domain_Driver(BoxGeometry(box), op, kw.pop('kh', 0), np.full(d, 1.0 / (2 * n)), p=p, d=d, **kw)


def _solve_error(dom, d, assembly="reduced_cpu"):
    """Max-norm relative error of the full solution against the Green's function."""
    center = torch.tensor([-1.1, 1.0, 1.2][:d])
    exact = lambda xx: uu_dir_func_greens(d, xx, 0, center=center)
    dom.build(assembly, "superLU", verbose=False)
    dom.build_factorize("superLU", verbose=False)
    sol = dom.solve_dir_full(exact).reshape(int(dom.hps.nboxes), -1)
    ref = exact(dom.XXfull).reshape(int(dom.hps.nboxes), -1)
    Jtot = torch.as_tensor(dom.hps.H.JJ.Jtot)
    err = (sol[:, Jtot] - ref[:, Jtot]).abs().max() / ref[:, Jtot].abs().max()
    return float(err), sol


# ----------------------------------------------------------------------------
# nodes and interpolation matrices
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# route selection
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("mixed,nodes,expect", [
    (None, 'auto', False),       # no mixed terms: drop-corner
    (0.0, 'auto', True),         # a zero mixed term still selects Gauss (the old workaround)
    (None, 'gauss', True),       # forced Gauss
    (None, 'chebyshev', False),  # forced drop-corner, same as auto here
    (0.0, 'gauss', True),
    (None, 'GAUSS', True),       # case-insensitive
])
def test_route_selection(d, mixed, nodes, expect):
    p = 6
    dom = _driver(d, p, 2, _laplace(d, mixed), boundary_nodes=nodes)
    assert dom.hps.interpolate == expect
    assert dom.hps.boundary_nodes == ('gauss' if expect else 'chebyshev')
    assert np.all(dom.hps.q == (p - 1 if expect else p - 2))


@pytest.mark.parametrize("d", [2, 3])
def test_chebyshev_refuses_mixed_terms(d):
    with pytest.raises(ValueError, match="mixed"):
        _driver(d, 6, 2, _laplace(d, mixed=0.0), boundary_nodes='chebyshev')


def test_unknown_boundary_nodes():
    with pytest.raises(ValueError, match="boundary_nodes"):
        _driver(2, 6, 2, _laplace(2), boundary_nodes='legendre')


def test_gauss_refuses_iti():
    dom = _driver(2, 8, 2, pdo.PDO_2d(pdo.ones, pdo.ones, c=pdo.const(-16.0)), kh=4.0,
                  use_iti_maps=True, boundary_nodes='gauss')
    with pytest.raises(NotImplementedError, match="boundary_nodes"):
        dom.build("reduced_cpu", "superLU", verbose=False)


# ----------------------------------------------------------------------------
# accuracy: forced Gauss vs drop-corner on the same problem
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("d,p,n,tol", [(2, 8, 4, 1e-8), (3, 8, 2, 1e-6)])
def test_forced_gauss_route(d, p, n, tol):
    err_c, _ = _solve_error(_driver(d, p, n, _laplace(d), boundary_nodes='chebyshev'), d)
    err_g, _ = _solve_error(_driver(d, p, n, _laplace(d), boundary_nodes='gauss'), d)
    assert err_c < tol
    assert err_g < tol
    # Measured 2026-12-01: Gauss within ~1x (2D) and ~3-7x (3D) of drop-corner.
    assert err_g < 20 * err_c


def test_zero_mixed_term_matches_flag():
    # The zero-coefficient workaround and the flag give the same discretization
    # (the zero term only adds 0 * D12 to each leaf operator).
    err_f, sol_f = _solve_error(_driver(2, 8, 4, _laplace(2), boundary_nodes='gauss'), 2)
    err_z, sol_z = _solve_error(_driver(2, 8, 4, _laplace(2, mixed=0.0)), 2)
    torch.testing.assert_close(sol_f, sol_z, rtol=1e-12, atol=1e-12)


def test_cli_flag():
    args = Namespace(p=6, n=24, d=3, n0=None, n1=None, n2=None, p0=None, p1=None, p2=None,
                     pde='poisson', domain='square', box_xlim=1.0, box_ylim=1.0, box_zlim=1.0,
                     bc='log_dist', ppw=None, nwaves=None, kh=None, delta_t=None, num_timesteps=None,
                     solver='superLU', sparse_assembly='reduced_cpu', pickle=None, store_sol=False,
                     disable_cuda=True, periodic_bc=False, test_components=False, visualize=False,
                     boundary_nodes='gauss')
    results = run_from_args(args)
    assert results["dom"].hps.interpolate
    assert results["info"]['trueres_solve_superLU'] < 5e-5


# ----------------------------------------------------------------------------
# GPU leaf operations (skipped without CUDA)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("d,p,n", [(2, 10, 4), (3, 8, 2)])
def test_gauss_route_gpu_matches_cpu(d, p, n):
    err_cpu, sol_cpu = _solve_error(_driver(d, p, n, _laplace(d), boundary_nodes='gauss'), d)
    err_gpu, sol_gpu = _solve_error(_driver(d, p, n, _laplace(d), boundary_nodes='gauss'), d,
                                    assembly="reduced_gpu")
    torch.testing.assert_close(sol_gpu.cpu(), sol_cpu, rtol=1e-10, atol=1e-10)
