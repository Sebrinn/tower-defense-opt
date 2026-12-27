import numpy as np
import pytest

from baselines import random_layout
from eval import evaluate, new_layout
from maps import default_instance, make_instance
from simulated_annealing import simulated_annealing


def _evaluate_full(inst, layout):
    """Referencyjna ocena liczona po wszystkich polach planszy."""
    slowed = np.einsum("ck,ckfp->fp", layout * inst.is_slow, inst.cov) > 0
    raw = np.einsum("ck,ckfp->fp", layout * ~inst.is_slow, inst.A)
    damage = raw * (1 + inst.sigma * slowed)
    killed = np.minimum(damage.sum(axis=1), inst.H)
    return float((inst.w * (inst.H - killed)).sum())


def test_make_instance_defaults_match_default_instance():
    a, b = default_instance(budget=100), make_instance()
    assert a.cells == b.cells and a.paths == b.paths
    assert np.array_equal(a.cov, b.cov) and np.array_equal(a.A, b.A)
    assert np.array_equal(a.H, b.H) and np.array_equal(a.cost, b.cost)


@pytest.mark.parametrize("size", [20, 30, 40])
def test_scaled_paths_stay_on_board(size):
    inst = make_instance(size=size, budget=10 * size)
    for path in inst.paths:
        assert all(0 <= x < size and 0 <= y < size for x, y in path)
        # Kolejne pola ścieżki są sąsiadami (ruch o jedno pole).
        steps = np.abs(np.diff(np.array(path), axis=0)).sum(axis=1)
        assert np.all(steps == 1)
    assert len(inst.cells) < size * size


def test_instance_variants_change_parameters():
    base = make_instance()
    assert np.allclose(make_instance(wave_scale=2.0).H, 2 * base.H)
    assert np.allclose(make_instance(hp_scale=1.5).H, 1.5 * base.H)
    assert np.allclose(make_instance(tower_cost_scale=0.75).cost, 0.75 * base.cost)
    assert make_instance(tower_range_scale=0.75).cov.sum() < base.cov.sum()


@pytest.mark.parametrize("size", [20, 40])
def test_fast_evaluate_matches_full_einsum(size):
    inst = make_instance(size=size, budget=10 * size)
    rng = np.random.default_rng(0)
    layouts = [random_layout(inst, rng) for _ in range(10)] + [new_layout(inst)]
    for layout in layouts:
        assert evaluate(inst, layout)[0] == pytest.approx(_evaluate_full(inst, layout))


def test_simulated_annealing_runs_on_larger_map():
    inst = make_instance(size=30, budget=150)
    layout, info = simulated_annealing(inst, iterations_per_temp=10, seed=0)
    assert info["best_score"] <= info["initial_score"]
    assert float((layout * inst.cost).sum()) <= inst.budget


def test_random_instance_is_reproducible_and_rectangular():
    from maps import make_random_instance

    a = make_random_instance(18, 22, seed=123)
    b = make_random_instance(18, 22, seed=123)
    c = make_random_instance(18, 22, seed=124)

    assert (a.width, a.height) == (18, 22)
    assert a.paths == b.paths
    assert a.paths != c.paths
    assert len(a.cells) < 18 * 22
    for path in a.paths:
        assert all(0 <= x < a.width and 0 <= y < a.height for x, y in path)
        steps = np.abs(np.diff(np.asarray(path), axis=0)).sum(axis=1)
        assert np.all(steps == 1)


def test_random_instance_rejects_too_small_dimensions():
    from maps import make_random_instance
    with pytest.raises(ValueError):
        make_random_instance(4, 20, seed=0)
