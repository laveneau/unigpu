"""The built-in self-test passes on each detected device."""

import os
import subprocess
import sys

import pytest

from unigpu import selftest


def test_every_check_passes(device):
    lines = []
    results = selftest.run_checks(device, out=lines.append)
    failures = [r for r in results if not r.ok]
    assert not failures, "\n".join(lines)
    assert lines[-1].startswith(f"{len(selftest.CHECKS)}/{len(selftest.CHECKS)}")


def test_failures_are_reported(sim_device):
    def failing_check():
        """A check that fails."""
        raise ValueError("wrong result")

    lines = []
    (result,) = selftest.run_checks(sim_device, [failing_check], out=lines.append)
    assert not result.ok and "wrong result" in result.error
    assert any("FAIL" in line for line in lines)


def test_main_returns_an_exit_code(monkeypatch, capsys):
    assert selftest.main(["sim"]) == 0
    output = capsys.readouterr().out
    assert output.startswith(f"unigpu {selftest.__version__} — Python {sys.version.split()[0]} "
                             f"({sys.platform}, ")
    assert f"NumPy {selftest.np.__version__}" in output and "checks passed" in output
    monkeypatch.setattr(selftest, "CHECKS", (lambda: 1 / 0,))
    monkeypatch.setattr(selftest.run_checks, "__defaults__",
                        (selftest.CHECKS, print))
    assert selftest.main(["sim"]) == 1


def test_main_on_all_devices(capsys, monkeypatch):
    monkeypatch.setattr(selftest, "CHECKS", selftest.CHECKS[:1])
    monkeypatch.setattr(selftest.run_checks, "__defaults__", (selftest.CHECKS, print))
    assert selftest.main(["all"]) == 0
    output = capsys.readouterr().out
    assert output.count("Self-test of") == len(selftest.api.list_devices())


@pytest.mark.parametrize("arguments", [[], ["sim"]])
def test_module_entry_point(arguments):
    result = subprocess.run([sys.executable, "-m", "unigpu.selftest", *arguments],
                            capture_output=True, text=True, timeout=600, check=False,
                            env=dict(os.environ, UNIGPU_DEVICE="sim"))
    assert result.returncode == 0, result.stdout + result.stderr
