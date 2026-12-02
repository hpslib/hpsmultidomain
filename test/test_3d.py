from argparse import Namespace

from hpsmultidomain.argparse_driver import run_from_args


def make_args(**overrides):
    defaults = dict(
        p=6,
        n=24,
        d=3,
        n0=None,
        n1=None,
        n2=None,
        p0=None,
        p1=None,
        p2=None,
        pde='poisson',
        domain='square',
        box_xlim=1.0,
        box_ylim=1.0,
        box_zlim=1.0,
        bc='log_dist',
        ppw=None,
        nwaves=None,
        kh=None,
        delta_t=None,
        num_timesteps=None,
        solver='superLU',
        sparse_assembly='reduced_cpu',
        pickle=None,
        store_sol=False,
        disable_cuda=True,
        periodic_bc=False,
        test_components=False,
        visualize=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def run_test_case(**overrides):
    return run_from_args(make_args(**overrides))

def test_helm_poisson():
    results = run_test_case(domain='square', pde='poisson', bc='log_dist')
    assert not results["dom"].hps.interpolate  # no mixed terms: drop-corner faces
    assert results["info"]['trueres_solve_superLU'] < 5e-5

def test_interpolation():
    # Nonzero mixed terms (c12 = c13 = c23 = 1/3) with u = 1/r exact select the
    # Gauss-Legendre face route. (test_components, which this test used to pass,
    # is parsed but no longer read by anything, so it never reached this route.)
    results = run_test_case(domain='square', pde='mixed', bc='log_dist')
    assert results["dom"].hps.interpolate
    assert results["info"]['trueres_solve_superLU'] < 5e-5
