"""Colab-only guard for the experiment scripts."""

import pytest

from lumiguard import runtime


def test_guard_exits_outside_colab(monkeypatch, capsys) -> None:
    monkeypatch.setattr(runtime, "in_colab", lambda: False)
    monkeypatch.delenv("LUMIGUARD_ALLOW_LOCAL", raising=False)
    with pytest.raises(SystemExit) as e:
        runtime.require_colab("run_eval")
    assert e.value.code == 2 and "only in Google Colab" in capsys.readouterr().err


def test_guard_passes_in_colab_or_with_override(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "in_colab", lambda: True)
    runtime.require_colab("run_eval")
    monkeypatch.setattr(runtime, "in_colab", lambda: False)
    monkeypatch.setenv("LUMIGUARD_ALLOW_LOCAL", "1")
    runtime.require_colab("run_eval")
