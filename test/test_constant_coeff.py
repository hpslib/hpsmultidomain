"""
Constant-coefficient path (constant_coefficients option).

Every check builds the same problem twice, with the per-leaf path
(constant_coefficients=False) and the constant path (True), and requires the
two to agree to round-off: the assembled sparse matrix, each mode of get_DtNs,
and full solves (body loads, both face routes, Neumann, periodic, ItI).
"""
import numpy as np
import pytest
import torch

from hpsmultidomain import pdo
from hpsmultidomain.domain_driver import Domain_Driver
from hpsmultidomain.geom import BoxGeometry
from hpsmultidomain.hps_multidomain_disc import block_diag_repeat, is_constant_pdo

torch.set_default_dtype(torch.double)
RTOL = 1e-11


def _op(d, c=None, mixed=None, drift=None):
    """-Laplacian, optionally with a constant zeroth-order, mixed or first-order term."""
    kw = {}
    if c is not None:
        kw['c'] = pdo.const(c)
    if mixed is not None:
        for name in (('c12',) if d == 2 else ('c12', 'c13', 'c23')):
            kw[name] = pdo.const(mixed)
    if drift is not None:
        for name in (('c1', 'c2') if d == 2 else ('c1', 'c2', 'c3')):
            kw[name] = pdo.const(drift)
    if d == 2:
        return pdo.PDO_2d(pdo.ones, pdo.ones, **kw)
    return pdo.PDO_3d(pdo.ones, pdo.ones, pdo.ones, **kw)


def _driver(d, p, n, op, kh=0, xlen=1.0, **kw):
    box = torch.tensor([[0.0] * d, [xlen] + [1.0] * (d - 1)])
    a = np.array([xlen] + [1.0] * (d - 1)) / (2 * n)
    return Domain_Driver(BoxGeometry(box), op, kh, a, p=p, d=d, **kw)


def _u(xx):
    """A smooth, non-polynomial test field (Dirichlet data and solution comparison)."""
    s = torch.sin(1.3 * xx[:, 0] + 0.4) * torch.cos(0.7 * xx[:, 1] - 0.2)
    if xx.shape[1] == 3:
        s = s * torch.exp(0.5 * xx[:, 2])
    return s.unsqueeze(-1)


def _f(xx):
    """A body load that differs from leaf to leaf."""
    return (1.0 + xx[:, 0] * xx[:, 1] + torch.cos(3.0 * xx[:, -1])).unsqueeze(-1)


def _rel(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return float((a - b).abs().max() / b.abs().max())


def _both(d, p, n, op, **kw):
    return (_driver(d, p, n, op, constant_coefficients=False, **kw),
            _driver(d, p, n, op, constant_coefficients=True, **kw))


def _solve_both(d, p, n, op, uu_neu=None, ff_body=_f, **kw):
    sols = []
    for dom in _both(d, p, n, op, **kw):
        dom.build("reduced_cpu", "superLU", verbose=False)
        dom.build_factorize("superLU", verbose=False)
        sols.append((dom, dom.solve_dir_full(_u, ff_body, uu_neu=uu_neu)))
    return sols


# ----------------------------------------------------------------------------
# detection and option handling
# ----------------------------------------------------------------------------
def test_default_is_per_leaf():
    assert not _driver(2, 6, 2, _op(2)).hps.constant_coefficients


@pytest.mark.parametrize("d", [2, 3])
def test_auto_detects_constant(d):
    assert _driver(d, 6, 2, _op(d, c=-2.0, drift=0.5), constant_coefficients='auto').hps.constant_coefficients


def test_auto_rejects_variable_coefficient():
    op = pdo.PDO_2d(pdo.ones, pdo.ones, c=lambda xx: 1.0 + xx[:, 0])
    assert not _driver(2, 6, 2, op, constant_coefficients='auto').hps.constant_coefficients
    assert not is_constant_pdo(op, 2, torch.rand(50, 2))


def test_true_raises_on_variable_coefficient():
    op = pdo.PDO_2d(pdo.ones, lambda xx: 1.0 + 0.1 * xx[:, 1])
    with pytest.raises(ValueError, match="not constant"):
        _driver(2, 6, 2, op, constant_coefficients=True)


@pytest.mark.parametrize("bad", ['yes', 0, 1, None])
def test_unknown_option(bad):
    with pytest.raises(ValueError, match="constant_coefficients"):
        _driver(2, 6, 2, _op(2), constant_coefficients=bad)


@pytest.mark.parametrize("val,expect", [('AUTO', True), ('true', True), ('false', False)])
def test_string_options(val, expect):
    assert _driver(2, 6, 2, _op(2), constant_coefficients=val).hps.constant_coefficients == expect


def test_block_diag_repeat():
    import scipy.sparse as sp
    g = torch.Generator().manual_seed(1)
    B = torch.randn(7, 7, generator=g).numpy()
    B[2, :] = 0.0
    B[:, 4] = 0.0                       # rows/columns of structural zeros
    R = block_diag_repeat(B, 5)
    K = sp.kron(sp.identity(5), sp.csr_matrix(B), format='csr')
    assert R.shape == K.shape and R.nnz == K.nnz
    assert abs(R - K).max() == 0
    R.check_format(full_check=True)


# ----------------------------------------------------------------------------
# operator-level agreement
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("d,p,n,nodes", [(2, 8, 4, 'chebyshev'), (2, 8, 4, 'gauss'),
                                         (3, 6, 3, 'chebyshev'), (3, 6, 3, 'gauss')])
def test_get_dtns_modes_agree(d, p, n, nodes):
    old, new = _both(d, p, n, _op(d, c=1.5, drift=0.3), boundary_nodes=nodes)
    hps_o, hps_n = old.hps, new.hps
    dev = torch.device('cpu')
    nb = int(hps_o.nboxes)
    P = int(np.prod(hps_o.p))
    s = hps_o.get_DtNs(dev, 'build').shape[-1]

    # build: the expanded view equals every per-leaf DtN map
    assert _rel(hps_n.get_DtNs(dev, 'build'), hps_o.get_DtNs(dev, 'build')) < RTOL

    # sparse matrix: kron(I, DtN) vs block_diag of per-leaf maps
    A_o, _ = hps_o.sparse_mat(dev)
    A_n, _ = hps_n.sparse_mat(dev)
    assert A_o.shape == A_n.shape
    assert abs(A_o - A_n).max() / abs(A_o).max() < RTOL

    # reduce_body, with a function load and a vector load
    g = torch.Generator().manual_seed(0)
    vec = torch.randn(nb * P, 1, generator=g)
    for kw in (dict(ff_body_func=_f), dict(ff_body_vec=vec), dict(ff_body_func=_f, ff_body_vec=vec)):
        assert _rel(hps_n.get_DtNs(dev, 'reduce_body', **kw), hps_o.get_DtNs(dev, 'reduce_body', **kw)) < RTOL

    # solve: one right-hand side with a body load; three without; with a true solution
    data1 = torch.randn(nb, s, 1, generator=g)
    data3 = torch.randn(nb, s, 3, generator=g)
    utrue = torch.randn(nb, P, 3, generator=g)
    for data, kw in ((data1, dict(ff_body_func=_f)), (data1, dict(ff_body_vec=vec)),
                     (data3, dict()), (data3, dict(uu_true=utrue))):
        out_o = hps_o.get_DtNs(dev, 'solve', data=data, **kw)
        out_n = hps_n.get_DtNs(dev, 'solve', data=data, **kw)
        assert out_n.shape == out_o.shape
        nrhs = data.shape[-1]
        assert _rel(out_n[..., :nrhs], out_o[..., :nrhs]) < RTOL          # solution
        assert (out_n[..., nrhs:] - out_o[..., nrhs:]).abs().max() < 1e-8 * out_o[..., :nrhs].abs().max()  # residual


def test_complex_body_load_promotes():
    old, new = _both(2, 8, 2, _op(2, c=-4.0))
    cf = lambda xx: (_f(xx) * (1 + 0.5j))
    r_o = old.hps.get_DtNs(torch.device('cpu'), 'reduce_body', ff_body_func=cf)
    r_n = new.hps.get_DtNs(torch.device('cpu'), 'reduce_body', ff_body_func=cf)
    assert r_n.dtype == torch.complex128
    assert _rel(r_n, r_o) < RTOL


# ----------------------------------------------------------------------------
# full solves
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("d,p,n,op_kw,nodes", [
    (2, 10, 4, dict(), 'auto'),
    (2, 10, 4, dict(c=-9.0), 'auto'),              # Helmholtz-like
    (2, 10, 4, dict(drift=0.7), 'gauss'),
    (3, 6, 3, dict(c=2.0), 'auto'),
    (3, 6, 2, dict(mixed=0.25), 'auto'),           # genuine mixed terms: Gauss faces
])
def test_solve_agrees(d, p, n, op_kw, nodes):
    (_, s_o), (_, s_n) = _solve_both(d, p, n, _op(d, **op_kw), boundary_nodes=nodes)
    assert _rel(s_n, s_o) < 1e-10


def test_neumann_and_periodic_agree():
    dudn = lambda xx: torch.zeros(xx.shape[0], 1)
    (_, s_o), (_, s_n) = _solve_both(2, 8, 4, _op(2, c=1.0), uu_neu=dudn,
                                     bc_types={'x': 'dirichlet', 'y': 'neumann'})
    assert _rel(s_n, s_o) < 1e-10
    (_, s_o), (_, s_n) = _solve_both(2, 8, 4, _op(2, c=1.0), bc_types={'x': 'periodic'}, xlen=2.0)
    assert _rel(s_n, s_o) < 1e-10


# ----------------------------------------------------------------------------
# ItI: with constant coefficients the maps are computed once per leaf group
# ----------------------------------------------------------------------------
def _iti_both(d, p, n, kh, eta=None):
    doms = _both(d, p, n, _op(d, c=-kh**2), kh=kh, use_iti_maps=True, impedance_eta=eta)
    for dom in doms:
        dom.build("reduced_cpu", "superLU", verbose=False)
    return doms


@pytest.mark.parametrize("d,p,n,ngroups", [(2, 8, 2, 4), (2, 8, 4, 9), (3, 6, 2, 8), (3, 6, 3, 27)])
def test_iti_groups(d, p, n, ngroups):
    _, new = _iti_both(d, p, n, kh=5.0)
    assert len(new.iti_groups) == ngroups          # leaves by which faces touch the boundary
    assert sum(len(g['boxes']) for g in new.iti_groups) == n**d
    for g in new.iti_groups:                       # every leaf refers to its group's arrays
        for b in g['boxes']:
            assert new.iti_leaf_data[b]['dir_M_inv'] is g['maps']['dir_M_inv']


@pytest.mark.parametrize("d,p,n,kh,eta", [(2, 10, 4, 6.0, None), (2, 8, 3, 4.0, 2.5), (3, 6, 3, 5.0, None)])
def test_iti_matrices_agree(d, p, n, kh, eta):
    old, new = _iti_both(d, p, n, kh, eta)
    for name in ("iti_R_dir", "iti_B_dir", "A_CC", "A_CX"):
        A_o, A_n = getattr(old, name), getattr(new, name)
        assert A_o.shape == A_n.shape, name
        assert abs(A_o - A_n).max() <= 1e-12 * max(abs(A_o).max(), 1.0), name
    for b in range(n**d):                          # per-leaf maps, as test_iti_maps reads them
        for key in ("dir_M_inv", "dir_T_cx", "dir_R", "dir_B", "dir_body_map"):
            M_o, M_n = old.iti_leaf_data[b][key], new.iti_leaf_data[b][key]
            assert M_o.shape == M_n.shape
            if M_o.size:
                assert np.abs(M_o - M_n).max() <= 1e-12 * max(np.abs(M_o).max(), 1.0)


@pytest.mark.parametrize("d,p,n,kh", [(2, 10, 4, 6.0), (3, 6, 3, 5.0)])
def test_iti_agrees(d, p, n, kh):
    # full solves with a body load: grouped body flux and boundary reconstruction
    (_, s_o), (_, s_n) = _solve_both(d, p, n, _op(d, c=-kh**2), kh=kh, use_iti_maps=True)
    assert _rel(s_n, s_o) < 1e-10
    (_, s_o), (_, s_n) = _solve_both(d, p, n, _op(d, c=-kh**2), kh=kh, use_iti_maps=True, ff_body=None)
    assert _rel(s_n, s_o) < 1e-10


# ----------------------------------------------------------------------------
# GPU (skipped without CUDA)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("d,p,n,nodes", [(2, 10, 4, 'chebyshev'), (3, 8, 3, 'chebyshev'), (3, 8, 2, 'gauss')])
def test_gpu_constant_matches_cpu_per_leaf(d, p, n, nodes):
    op = _op(d, c=1.0)
    ref = _driver(d, p, n, op, constant_coefficients=False, boundary_nodes=nodes)
    ref.build("reduced_cpu", "superLU", verbose=False)
    ref.build_factorize("superLU", verbose=False)
    s_ref = ref.solve_dir_full(_u, _f)
    gpu = _driver(d, p, n, op, constant_coefficients=True, boundary_nodes=nodes)
    gpu.build("reduced_gpu", "superLU", verbose=False)
    gpu.build_factorize("superLU", verbose=False)
    s_gpu = gpu.solve_dir_full(_u, _f)
    assert _rel(s_gpu.cpu(), s_ref) < 1e-10
