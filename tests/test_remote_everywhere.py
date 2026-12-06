"""The configured remote reaches every tool that reads a ComfyUI, not just run/job.

With ``COMFYUI_URL`` / ``COMFYUI_HOST`` set, node discovery, validation and slot
editing get ``--host``/``--port`` (comfy-cli authorizes a non-loopback catalog
fetch for an explicit ``--host``, Comfy-Org/comfy-cli#743), and the verbs with no
host flag — ``system-stats``, ``free``, ``templates check|search`` — get the
target through the child's ``COMFY_LOCAL_URL``. Unconfigured, nothing changes.
"""

from __future__ import annotations

import json

import pytest
from conftest import envelope

from comfy_mcp import server, target

_REMOTE = "http://gpu.example:9001"


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setenv("COMFYUI_URL", _REMOTE)
    monkeypatch.delenv("COMFYUI_HOST", raising=False)
    monkeypatch.delenv("COMFYUI_PORT", raising=False)
    monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)


@pytest.mark.parametrize(
    "args",
    [
        ("validate", "--workflow", "w.json"),
        ("nodes", "search", "KSampler"),
        ("nodes", "show", "KSampler"),
        ("nodes", "types"),
        ("workflow", "slots", "w.json"),
        ("workflow", "set-slot", "w.json", "3.seed=1"),
        ("workflow", "vary", "w.json"),
    ],
)
def test_catalog_readers_get_the_remote_host(remote, args):
    assert target._with_target(args) == (
        *args,
        "--host",
        "gpu.example",
        "--port",
        "9001",
    )


@pytest.mark.parametrize(
    "args",
    [
        ("nodes", "refresh"),
        ("workflow", "notes", "w.json"),
        ("node", "install", "x"),
        ("nodes",),
        ("env",),
    ],
)
def test_hostless_verbs_are_left_alone(remote, args):
    assert target._with_target(args) == args


@pytest.mark.parametrize(
    "args",
    [
        ("system-stats",),
        ("free", "--unload-models"),
        ("templates", "check", "t"),
        ("templates", "search"),
    ],
)
def test_env_routed_verbs_get_comfy_local_url(remote, args):
    assert target._env_target_url(args) == _REMOTE


@pytest.mark.parametrize(
    "args", [("templates", "show", "t"), ("nodes", "search", "x"), ("logs",), ()]
)
def test_other_verbs_get_no_env_url(remote, args):
    assert target._env_target_url(args) is None


def test_unconfigured_install_is_byte_identical(monkeypatch):
    for k in ("COMFYUI_URL", "COMFYUI_HOST", "COMFYUI_PORT", "COMFY_LOCAL_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(target, "_forward_target", lambda: None)
    assert target._with_target(("nodes", "search", "x")) == ("nodes", "search", "x")
    assert target._env_target_url(("system-stats",)) is None


def test_malformed_target_fails_open_for_env_routed_verbs(monkeypatch):
    monkeypatch.setenv("COMFYUI_URL", "https://gpu.example")
    assert target._env_target_url(("system-stats",)) is None


def test_system_stats_spawns_with_remote_comfy_local_url(remote, patched_run):
    calls = patched_run(envelope(data={"system": {}, "devices": []}))
    server.system_stats()
    assert calls[0]["cmd"][4:] == ["system-stats"]
    assert calls[0]["env"]["COMFY_LOCAL_URL"] == _REMOTE
    assert "COMFY_LOCAL_URL" not in server.os.environ


def test_nodes_search_forwards_the_remote(remote, patched_run):
    calls = patched_run(envelope(data={"rows": []}))
    server.nodes(action="search", query="KSampler")
    cmd = calls[0]["cmd"]
    assert cmd[4:6] == ["nodes", "search"]
    assert cmd[-4:] == ["--host", "gpu.example", "--port", "9001"]


def test_validate_workflow_forwards_the_remote(remote, patched_run, tmp_path):
    wf = tmp_path / "w.json"
    wf.write_text(json.dumps({"1": {"class_type": "SaveImage", "inputs": {}}}))
    calls = patched_run(envelope(data={"valid": True, "errors": [], "warnings": []}))
    server.validate_workflow(str(wf))
    cmd = calls[0]["cmd"]
    assert "validate" in cmd
    assert cmd[-4:] == ["--host", "gpu.example", "--port", "9001"]


def test_install_node_refuses_a_remote_target(remote):
    with pytest.raises(server.ComfyCliError, match="install_node is LOCAL-ONLY"):
        target._reject_remote_node_install()


def test_install_node_shared_storage_optin(remote, monkeypatch):
    monkeypatch.setenv(target.REMOTE_SHARED_MODELS_ENV, "1")
    target._reject_remote_node_install()
