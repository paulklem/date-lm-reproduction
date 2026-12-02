from types import SimpleNamespace

import pytest

from date_lm_project.runtime_checks import (
    RuntimePreflightError,
    cleanup_cuda,
    dependency_preflight,
    memory_preflight,
    prepare_optional_torchao,
)


def test_torchao_absent_needs_no_cleanup_or_restart():
    result = dependency_preflight(
        torch_before="2.14.1+cu130", torch_after="2.14.1+cu130", torchao_version=None
    )
    assert result["status"] == "ready"
    assert result["action"] == "none"


def test_peft_compatible_torchao_is_retained():
    result = dependency_preflight(
        torch_before="2.14.1+cu130", torch_after="2.14.1+cu130", torchao_version="0.4.0"
    )
    assert result["status"] == "ready"
    assert result["action"] == "keep_torchao"


def test_incompatible_torchao_is_removed_and_same_process_continues():
    state = {"torchao": "0.3.1", "torch": "2.14.1+cu130"}
    calls = []

    def uninstall():
        calls.append("uninstall")
        state["torchao"] = None
        return "Successfully uninstalled torchao"

    result = prepare_optional_torchao(
        torch_before=state["torch"],
        torchao_version=state["torchao"],
        uninstall_torchao=uninstall,
        current_torch_version=lambda: state["torch"],
        current_torchao_version=lambda: state["torchao"],
    )
    assert calls == ["uninstall"]
    assert result["status"] == "ready"
    assert result["action"] == "removed_incompatible_torchao_in_current_process"
    assert state["torch"] == "2.14.1+cu130"
    assert state["torchao"] is None


def test_compatible_torchao_and_clean_first_run_dependency_install():
    events = []
    result = prepare_optional_torchao(
        torch_before="2.14.1+cu130",
        torchao_version="0.5.0",
        current_torch_version=lambda: "2.14.1+cu130",
    )
    events.append("preflight-ready")
    assert result["status"] == "ready"
    # The notebook only installs pinned application requirements after preflight.
    events.append("install-application-requirements")
    assert events == ["preflight-ready", "install-application-requirements"]


def test_incompatible_preloaded_torchao_requires_a_real_restart():
    with pytest.raises(RuntimePreflightError, match="already imported"):
        prepare_optional_torchao(
            torch_before="2.14.1+cu130",
            torchao_version="0.3.1",
            torchao_module_loaded=True,
        )


def test_preloaded_transformers_or_peft_requires_restart():
    with pytest.raises(RuntimePreflightError, match="imported before dependency validation"):
        prepare_optional_torchao(
            torch_before="2.14.1+cu130",
            torchao_version=None,
            dependent_modules_preloaded=True,
        )


def test_torch_change_during_cleanup_is_rejected():
    state = {"torch": "2.14.0+cu130", "torchao": None}
    with pytest.raises(RuntimePreflightError, match="Torch changed"):
        prepare_optional_torchao(
            torch_before="2.14.1+cu130",
            torchao_version="0.3.1",
            uninstall_torchao=lambda: "",
            current_torch_version=lambda: state["torch"],
            current_torchao_version=lambda: state["torchao"],
        )


def test_failed_torchao_uninstall_is_rejected_before_peft_import():
    with pytest.raises(RuntimePreflightError, match="remains installed"):
        prepare_optional_torchao(
            torch_before="2.14.1+cu130",
            torchao_version="0.3.1",
            uninstall_torchao=lambda: "uninstall failed",
            current_torch_version=lambda: "2.14.1+cu130",
            current_torchao_version=lambda: "0.3.1",
        )


def test_memory_preflight_uses_measured_need_and_safety_margin():
    passing = memory_preflight(
        {"free_bytes": 3_000_000_000, "total_bytes": 16_000_000_000},
        measured_peak_delta_bytes=1_000_000_000,
    )
    failing = memory_preflight(
        {"free_bytes": 1_000_000_000, "total_bytes": 16_000_000_000},
        measured_peak_delta_bytes=1_000_000_000,
    )
    assert passing["safe"]
    assert not failing["safe"]
    assert failing["required_free_bytes"] == 1_000_000_000 + 800_000_000


def test_cuda_cleanup_uses_mocked_state_without_gpu():
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    result = cleanup_cuda(fake)
    assert result["cuda_available"] is False
    assert "gc_collected" in result


def test_cuda_cleanup_records_mocked_memory_and_releases_cache():
    calls = []
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: calls.append("sync"),
        memory_allocated=lambda: 10,
        memory_reserved=lambda: 20,
        empty_cache=lambda: calls.append("empty"),
        mem_get_info=lambda: (100, 200),
    )
    result = cleanup_cuda(SimpleNamespace(cuda=fake_cuda))
    assert result["free_bytes"] == 100 and result["reserved_bytes"] == 20
    assert calls == ["sync", "empty"]
