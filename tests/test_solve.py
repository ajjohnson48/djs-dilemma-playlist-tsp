"""The command-line runner, using a stand-in solver (the real ones live in their own tests)."""

from pathlib import Path

import pytest

from src import solve
from src.common.result import SolveResult

EXAMPLE = str(Path(__file__).resolve().parent / "test_inputs" / "example4.json")
EXACT_BEST = 71.45610915826052  # C -> A -> B -> D with the exact matrix


def fake_solver(order, cost_value):
    """A solver that ignores the matrix and returns a fixed answer."""
    def solver(cost):
        return SolveResult(order=order, cost=cost_value, operations=12, stats={"note": "fake"})
    return solver


def test_prints_the_playlist_with_transitions(monkeypatch, capsys):
    best = fake_solver([2, 0, 1, 3], EXACT_BEST)
    monkeypatch.setattr(solve, "load_solver", lambda name: (best, False))
    assert solve.main(["--algorithm", "brute-force", "--instance", EXAMPLE]) == 0
    out = capsys.readouterr().out
    positions = [out.index(title) for title in ("Spack Jarrow", "Caribbean Rave", "Tremor", "Louder")]
    assert positions == sorted(positions)  # printed in the order C, A, B, D
    assert "transition  40.625" in out and "Total cost   71.4561" in out and "Operations   12" in out


def test_quiet_prints_one_line(monkeypatch, capsys):
    best = fake_solver([2, 0, 1, 3], EXACT_BEST)
    monkeypatch.setattr(solve, "load_solver", lambda name: (best, False))
    assert solve.main(["--algorithm", "greedy", "--instance", EXAMPLE, "--quiet"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "cost=71.4561" in out[0]


def test_invalid_result_is_rejected(monkeypatch, capsys):
    monkeypatch.setattr(solve, "load_solver", lambda name: (fake_solver([2, 0, 1], 46.7), False))
    assert solve.main(["--algorithm", "genetic", "--instance", EXAMPLE]) == 1
    assert "invalid result" in capsys.readouterr().err


def test_missing_solver_module_is_reported(monkeypatch, capsys):
    monkeypatch.setitem(solve.SOLVERS, "greedy", ("src.baselines.not_written_yet", "greedy", False))
    assert solve.main(["--algorithm", "greedy", "--instance", EXAMPLE]) == 2
    assert "not implemented yet" in capsys.readouterr().err


def test_unknown_algorithm_is_a_usage_error():
    with pytest.raises(SystemExit):
        solve.main(["--algorithm", "simulated-annealing", "--instance", EXAMPLE])

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
