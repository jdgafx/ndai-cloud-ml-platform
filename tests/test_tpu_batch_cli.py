import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest


BURST = Path("/home/chris2/.local/bin/ndai-tpu-burst")
_CLI = run_path(str(BURST))
load_batch_manifest = _CLI["load_batch_manifest"]
normalize_bucket = _CLI["normalize_bucket"]


def test_batch_help_exposes_required_arguments():
    result = subprocess.run(
        [sys.executable, str(BURST), "batch", "--help"],
        check=True,
        text=True,
        capture_output=True,
    )
    for option in ("--manifest", "--zone", "--accelerator", "--bucket"):
        assert option in result.stdout
    assert "v5litepod-4" in result.stdout and "v5litepod-1" in result.stdout


def test_manifest_validation_resolves_real_scripts_and_preserves_args(tmp_path):
    script = tmp_path / "real_job.py"
    script.write_text("print('real workload')\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jobs": [{"name": "job_one", "script": "real_job.py", "args": ["--steps", "4"]}]}), encoding="utf-8")

    jobs = load_batch_manifest(manifest)

    assert jobs == [{"name": "job_one", "script": script.resolve(), "args": ["--steps", "4"]}]


@pytest.mark.parametrize("document", [
    {},
    {"jobs": []},
    {"jobs": "not-an-array"},
    {"jobs": [{"script": "missing.py"}]},
    {"jobs": [{"script": "wrong.txt"}]},
    {"jobs": [{"name": "../escape", "script": "job.py"}]},
    {"jobs": [{"name": "duplicate", "script": "job.py"}, {"name": "duplicate", "script": "job.py"}]},
    {"jobs": [{"script": "job.py", "args": ["--ok", 3]}]},
])
def test_invalid_manifests_fail_closed_before_cloud_calls(tmp_path, document):
    (tmp_path / "job.py").write_text("print('job')\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError):
        load_batch_manifest(manifest)


@pytest.mark.parametrize("value", ["test-bucket", "gs://test-bucket/"])
def test_bucket_name_is_normalized(value):
    assert normalize_bucket(value) == "gs://test-bucket"


@pytest.mark.parametrize("value", ["", "gs://", "gs://bucket/path", "BadBucket"])
def test_invalid_bucket_fails_closed(value):
    with pytest.raises(ValueError):
        normalize_bucket(value)
