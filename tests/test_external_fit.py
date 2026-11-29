"""File exchange with a model that lives in its own environment (LightAutoML). No import of that package here."""

import numpy as np
import pandas as pd
import pytest

from tls_model import external_fit, pipeline


def test_fit_input_round_trip_keeps_row_order_and_column_names(tmp_path):
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    path = external_fit.write_fit_input(tmp_path / "in.npz", X, np.array([0.0, 1.0, 1.0, 0.0]),
                                        np.array([0.5, 1.0, 2.0, 0.25]), np.array(["p1", "p1", "p2", "p3"]),
                                        ["gene:A", "gene:B", "sig:C"])

    loaded = np.load(path, allow_pickle=False)

    assert np.array_equal(loaded["X"], X) and loaded["X"].dtype == np.float32
    assert loaded["y"].tolist() == [0, 1, 1, 0] and loaded["w"].tolist() == [0.5, 1.0, 2.0, 0.25]
    assert loaded["groups"].tolist() == ["p1", "p1", "p2", "p3"]
    assert loaded["names"].tolist() == ["gene:A", "gene:B", "sig:C"]


def test_fit_input_refuses_misaligned_rows(tmp_path):
    with pytest.raises(ValueError, match="rows"):
        external_fit.write_fit_input(tmp_path / "in.npz", np.zeros((3, 2), dtype=np.float32), np.zeros(2), np.ones(3),
                                     np.array(["a", "b", "c"]), ["x", "y"])


def test_read_predictions_checks_presence_and_length(tmp_path):
    np.save(tmp_path / "p.npy", np.array([0.1, 0.9]))

    assert external_fit.read_predictions(tmp_path / "p.npy", 2, "the command").tolist() == [0.1, 0.9]
    with pytest.raises(ValueError, match="3 rows expected, 2 found"):
        external_fit.read_predictions(tmp_path / "p.npy", 3, "the command")
    with pytest.raises(FileNotFoundError, match="uv run --script scripts/x.py"):
        external_fit.read_predictions(tmp_path / "absent.npy", 2, "uv run --script scripts/x.py")


def test_command_lists_every_score_matrix_with_its_output(tmp_path):
    cmd = external_fit.command(tmp_path / "s.py", tmp_path / "in.npz", [(tmp_path / "a.npy", tmp_path / "pa.npy")],
                               timeout=300, cpu_limit=4, seed=7)

    assert cmd[:4] == ["uv", "run", "--script", str(tmp_path / "s.py")]
    assert cmd[cmd.index("--score") + 1] == f"{tmp_path / 'a.npy'}={tmp_path / 'pa.npy'}"
    assert cmd[cmd.index("--timeout") + 1] == "300" and cmd[cmd.index("--cpu-limit") + 1] == "4"


def test_fit_groups_run_parallel_to_the_fit_set():
    obs = pd.DataFrame(
        {
            "kind": ["visium"] * 4 + ["bulk"] * 3, "unit": ["spot"] * 4 + ["bulk"] * 3,
            "group": ["s1", "s1", "s2", "s2", "c", "c", "c"], "patient": ["a", "a", "b", "b", "x", "y", "z"],
            "role": ["train"] * 4 + ["distill"] * 3, "split": ["train"] * 7, "label_source": ["pathologist"] * 7,
            "tls_any": [1.0, 0.0, 1.0, 0.0, np.nan, np.nan, np.nan], "tls_mature": [np.nan] * 7,
            "section": ["s1", "s1", "s2", "s2", "", "", ""], "cohort": ["V"] * 4 + ["C"] * 3,
        }
    )
    B = np.arange(14, dtype=np.float32).reshape(7, 2)
    distill = pipeline.distill_rows(obs)
    final = {"any": np.where(distill, 0.5, np.nan)}
    pseudo = pipeline.PseudoLabels(rows=distill, by_fold={}, final=final)

    X_teacher, _, _ = pipeline.fit_set(B, obs, "any", None)
    X_student, _, _ = pipeline.fit_set(B, obs, "any", pseudo)

    assert pipeline.fit_groups(obs, "any", None).tolist() == ["a", "a", "b", "b"]
    groups = pipeline.fit_groups(obs, "any", pseudo)
    assert len(groups) == len(X_student) and len(X_teacher) == 4
    assert groups.tolist() == ["a", "a", "b", "b", "x", "y", "z", "x", "y", "z"]


def test_command_asks_for_out_of_fold_predictions_only_when_a_path_is_given(tmp_path):
    scores = [(tmp_path / "a.npy", tmp_path / "pa.npy")]

    plain = external_fit.command(tmp_path / "s.py", tmp_path / "in.npz", scores, timeout=300, cpu_limit=4, seed=7)
    with_oof = external_fit.command(tmp_path / "s.py", tmp_path / "in.npz", scores, timeout=300, cpu_limit=4, seed=7,
                                    oof=tmp_path / "oof.npy")

    assert "--oof" not in plain
    assert with_oof[with_oof.index("--oof") + 1] == str(tmp_path / "oof.npy")
