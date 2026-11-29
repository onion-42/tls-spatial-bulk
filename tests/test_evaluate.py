import numpy as np

from tls_model import evaluate


def test_binary_metrics_perfect_predictor_with_ci():
    y = np.array([0, 0, 1, 1] * 25)
    p = y * 0.8 + 0.1

    out = evaluate.binary_metrics(y, p, n_boot=200, seed=0)

    assert out["n"] == 100 and out["n_pos"] == 50
    assert out["auroc"] == 1.0 and out["auroc_lo"] == 1.0
    assert np.isclose(out["brier"], 0.01)


def test_bootstrap_by_group_resamples_whole_groups():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 50)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(size=500)

    point, lo, hi = evaluate.bootstrap_ci(evaluate.METRICS["auroc"], y, p, groups=groups, n_boot=200, seed=0)

    assert lo <= point <= hi


def test_three_class_balanced_accuracy():
    y_any = np.array([0, 1, 1, 0])
    y_mature = np.array([np.nan, 0, 1, np.nan])
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]])

    out = evaluate.three_class_balanced_accuracy(y_any, y_mature, probs)

    assert np.isclose(out, (0.5 + 1 + 1) / 3)


def test_section_spearman():
    sections = np.repeat(["a", "b", "c"], 2)
    p = np.array([0.1, 0.1, 0.5, 0.5, 0.9, 0.9])
    fraction = np.array([0.0, 0.0, 0.1, 0.1, 0.3, 0.3])

    assert np.isclose(evaluate.section_spearman(sections, p, fraction), 1.0)


def test_multiclass_metrics_perfect_and_uninformative():
    y3 = np.array([0, 1, 2] * 30)
    perfect = np.full((90, 3), 0.1)
    perfect[np.arange(90), y3] = 0.8
    flat = np.full((90, 3), 1 / 3)

    good = evaluate.multiclass_metrics(y3, perfect, n_boot=50)
    bad = evaluate.multiclass_metrics(y3, flat, n_boot=50)

    assert good["n"] == 90 and good["n_mature"] == 30 and good["n_immature"] == 30 and good["n_none"] == 30
    assert good["balanced_accuracy"] == 1.0 and good["macro_auroc"] == 1.0 and good["auroc_mature_vs_rest"] == 1.0
    assert good["balanced_accuracy_lo"] == 1.0
    assert np.isclose(bad["macro_auroc"], 0.5) and np.isclose(bad["balanced_accuracy"], 1 / 3)
    assert good["confusion"] == "30/0/0 0/30/0 0/0/30"


def test_macro_ovr_auroc_skips_absent_classes():
    y3 = np.array([0, 0, 2, 2])
    probs = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.1, 0.7]])

    assert evaluate.macro_ovr_auroc(y3, probs) == 1.0


# --- the bootstrap gives the same numbers as the original one-metric-at-a-time loop, serial or parallel ---------

def _reference_bootstrap_ci(metric, y, p, groups=None, n_boot=1000, seed=0):
    """Copy of the original implementation (before the shared draws and the parallel path)."""
    y, p = np.asarray(y), np.asarray(p)
    point = float(metric(y, p))
    rng = np.random.default_rng(seed)
    if groups is None:
        members = [np.array([i]) for i in range(len(y))]
    else:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) >= 2:
            stats.append(metric(y[idx], p[idx]))
    if not stats:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def _reference_binary(y, p, groups, n_boot, seed=0):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": len(y), "n_pos": int(y.sum())}
    for name, metric in evaluate.METRICS.items():
        point, lo, hi = _reference_bootstrap_ci(metric, y, p, groups, n_boot, seed)
        out.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
    return out


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k] for k in a)


def _rare_positive_data():
    # few positives in few groups, so a share of the draws holds one class only and must be skipped
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(12), 40)
    y = np.zeros(480, dtype=int)
    y[(groups < 2) & (rng.uniform(size=480) < 0.3)] = 1
    p = np.clip(y * 0.3 + rng.uniform(size=480) * 0.7, 0, 1)
    return y, p, groups


def test_binary_metrics_match_the_original_bootstrap_serial_and_parallel(monkeypatch):
    y, p, groups = _rare_positive_data()
    for jobs in ("1", "2"):
        monkeypatch.setenv("TLS_N_JOBS", jobs)
        monkeypatch.setattr(evaluate, "PARALLEL_MIN_UNITS", 0)
        for g in (None, groups):
            for n_boot in (0, 1, 150):
                assert _same(evaluate.binary_metrics(y, p, g, n_boot=n_boot, seed=7), _reference_binary(y, p, g, n_boot, seed=7))


def test_multiclass_metrics_match_the_original_bootstrap_serial_and_parallel(monkeypatch):
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(8), 30)
    y3 = rng.integers(0, 3, 240)
    probs = rng.dirichlet(np.ones(3), 240)
    expected = {}
    for name, metric in evaluate.MULTICLASS_METRICS.items():
        point, lo, hi = _reference_bootstrap_ci(metric, y3, probs, groups, 120, 0)
        expected.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
    for jobs in ("1", "3"):
        monkeypatch.setenv("TLS_N_JOBS", jobs)
        monkeypatch.setattr(evaluate, "PARALLEL_MIN_UNITS", 0)
        out = evaluate.multiclass_metrics(y3, probs, groups, n_boot=120, seed=0)
        assert _same({k: out[k] for k in expected}, expected)


def test_bootstrap_ci_keeps_its_signature_and_numbers(monkeypatch):
    y, p, groups = _rare_positive_data()
    monkeypatch.setenv("TLS_N_JOBS", "2")
    monkeypatch.setattr(evaluate, "PARALLEL_MIN_UNITS", 0)
    metric = evaluate.METRICS["auprc"]
    assert evaluate.bootstrap_ci(metric, y, p, groups, 200, 1) == _reference_bootstrap_ci(metric, y, p, groups, 200, 1)


def test_n_jobs_reads_the_environment(monkeypatch):
    monkeypatch.delenv("TLS_N_JOBS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert evaluate.n_jobs() == 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert evaluate.n_jobs() == 8
    monkeypatch.setenv("TLS_N_JOBS", "3")
    assert evaluate.n_jobs() == 3
