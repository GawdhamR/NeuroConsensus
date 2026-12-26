from __future__ import annotations

import os
import shutil
import socket
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neuroconsensus.data_sources.acquire import acquisition_root
from neuroconsensus.data_sources.registry import load_registry


def _pennsieve_metadata_probe(dataset_id: str, version: str) -> dict:
    """Read-only connectivity check using urllib's normal configured proxy/TLS path.

    A successful metadata response is not evidence of raw-data acquisition. Do not read
    the response body or emit exception text, which could contain proxy credentials.
    """
    from neuroconsensus.data_sources.pennsieve import metadata_url

    url = metadata_url(dataset_id, version)
    result = {"url": url, "attempted": True, "reachable_by_http": False,
              "status_code": None, "error": None, "timeout_seconds": 5}
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as response:
            status = response.status
            result.update(status_code=status, reachable_by_http=200 <= status < 300)
            if not result["reachable_by_http"]:
                result["error"] = "Metadata endpoint did not return a successful HTTP status"
    except urllib.error.HTTPError as exc:
        result.update(status_code=exc.code, error=f"Metadata endpoint returned HTTP {exc.code}")
        exc.close()
    except (OSError, urllib.error.URLError) as exc:
        result["error"] = f"Metadata connectivity probe failed ({type(exc).__name__})"
    return result


def _dns(host: str) -> dict:
    getent = shutil.which("getent")
    if getent:
        try:
            proc = subprocess.run([getent, "ahosts", host], capture_output=True, text=True, timeout=3, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                addresses = sorted({line.split()[0] for line in proc.stdout.splitlines() if line.split()})
                return {"reachable_by_dns": True, "addresses": addresses[:4], "error": None}
            return {"reachable_by_dns": False, "addresses": [], "error": proc.stderr.strip() or "getent returned no address"}
        except subprocess.TimeoutExpired:
            return {"reachable_by_dns": False, "addresses": [], "error": "DNS probe timed out after 3 seconds"}
    try:
        rows = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        addresses = sorted({row[4][0] for row in rows})
        return {"reachable_by_dns": True, "addresses": addresses[:4], "error": None}
    except OSError as exc:
        return {"reachable_by_dns": False, "addresses": [], "error": f"{type(exc).__name__}: {exc}"}


def realdata_doctor(
    *,
    data_root: Path = Path("data"),
    minimum_free_gb: float = 100.0,
    profile: str = "full",
) -> dict:
    """Diagnose a host against a specific R1 execution boundary.

    Profiles deliberately separate scientific execution from infrastructure acceptance:
    ``pennsieve530`` needs the frozen source (or provider network) and enough disk, but it
    must not be blocked merely because Terraform/PostgreSQL/Docker are absent. ``external``
    adds exact OpenNeuro/NEMAR access. ``full`` additionally requires the deployment and
    clean-container toolchain. This prevents infrastructure prerequisites from obscuring the
    actual blocker for the primary confirmatory science.
    """
    allowed_profiles = {"pennsieve530", "external", "full"}
    if profile not in allowed_profiles:
        raise ValueError(f"profile must be one of {sorted(allowed_profiles)}, got {profile!r}")

    data_root = Path(data_root)
    probe_path = data_root if data_root.exists() else data_root.parent
    while not probe_path.exists() and probe_path != probe_path.parent:
        probe_path = probe_path.parent
    usage = shutil.disk_usage(probe_path)
    free_gb = usage.free / (1024 ** 3)

    binaries = {
        name: shutil.which(name)
        for name in ["git", "git-annex", "datalad", "openneuro", "aws", "docker", "psql", "terraform", "tofu"]
    }
    credentials = {
        "OPENNEURO_API_KEY": bool(os.environ.get("OPENNEURO_API_KEY")),
        "AWS_ACCESS_KEY_ID": bool(os.environ.get("AWS_ACCESS_KEY_ID")),
        "AWS_PROFILE": bool(os.environ.get("AWS_PROFILE")),
        "PENNSIEVE_530_V1_S3_URI": bool(os.environ.get("PENNSIEVE_530_V1_S3_URI")),
        "PENNEPI00014_S3_URI": bool(os.environ.get("PENNEPI00014_S3_URI")),
    }
    dns_hosts = ["api.pennsieve.io", "discover.pennsieve.io", "openneuro.org", "data.nemar.org", "github.com"]
    # Provider DNS checks are independent; run them concurrently so a broken resolver costs one
    # bounded timeout rather than one timeout per provider.
    with ThreadPoolExecutor(max_workers=len(dns_hosts)) as pool:
        dns = dict(zip(dns_hosts, pool.map(_dns, dns_hosts), strict=True))

    registry = load_registry()
    source_state = {}
    for key in ["pennsieve-530", "openneuro-ds004100", "openneuro-ds003029", "openneuro-ds003876"]:
        entry = registry.get(key)
        root = acquisition_root(data_root, key, entry.pinned_version)
        source_state[key] = {
            "pinned_version": entry.pinned_version,
            "manifest_present": (root / "manifest.json").exists(),
            "provenance_present": (root / "provenance.json").exists(),
            "source_directory_present": (root / "source").exists(),
            "root": str(root),
        }

    pennsieve_network = dns["api.pennsieve.io"]["reachable_by_dns"]
    openneuro_network = dns["openneuro.org"]["reachable_by_dns"]
    nemar_network = dns["data.nemar.org"]["reachable_by_dns"]
    scientific_source_ready = source_state["pennsieve-530"]["manifest_present"]
    metadata_probe = {"attempted": False, "reachable_by_http": False}
    if not pennsieve_network and not scientific_source_ready:
        entry = registry.get("pennsieve-530")
        metadata_probe = _pennsieve_metadata_probe(entry.provider_dataset_id, entry.pinned_version)
        pennsieve_network = metadata_probe["reachable_by_http"]

    blockers: list[dict] = []
    if free_gb < minimum_free_gb:
        blockers.append({"code": "INSUFFICIENT_DISK", "detail": f"{free_gb:.1f} GiB free; require >= {minimum_free_gb:.1f} GiB"})

    # Primary science boundary: either the immutable v1 source is already present or the
    # provider must be reachable. If a rehydrated S3 URI is supplied, AWS CLI is additionally
    # required; the ordinary exact ZIP path does not need AWS credentials.
    if not pennsieve_network and not scientific_source_ready:
        blockers.append({"code": "PENNSIEVE_NETWORK_UNAVAILABLE", "detail": dns["api.pennsieve.io"]["error"]})
    if credentials["PENNSIEVE_530_V1_S3_URI"] and not scientific_source_ready:
        if not binaries["aws"]:
            blockers.append({"code": "AWS_CLI_UNAVAILABLE_FOR_REHYDRATED_V1", "detail": "PENNSIEVE_530_V1_S3_URI is present but aws CLI is unavailable"})
        if not (credentials["AWS_ACCESS_KEY_ID"] or credentials["AWS_PROFILE"]):
            blockers.append({"code": "AWS_REQUESTER_PAYS_CREDENTIALS_MISSING", "detail": "rehydrated requester-pays S3 acquisition requires AWS credentials/profile"})

    if profile in {"external", "full"}:
        external_already_mounted = all(
            source_state[key]["manifest_present"]
            for key in ["openneuro-ds004100", "openneuro-ds003029", "openneuro-ds003876"]
        )
        if not external_already_mounted and not openneuro_network and not nemar_network:
            blockers.append({"code": "EXTERNAL_COHORT_NETWORK_UNAVAILABLE", "detail": "neither OpenNeuro nor NEMAR resolves and mandatory external manifests are not all mounted"})

    if profile == "full":
        if not binaries["docker"]:
            blockers.append({"code": "DOCKER_UNAVAILABLE", "detail": "clean-container reproduction and Compose acceptance cannot execute"})
        if not (binaries["terraform"] or binaries["tofu"]):
            blockers.append({"code": "TERRAFORM_UNAVAILABLE", "detail": "AWS IaC apply cannot execute"})
        if not binaries["psql"]:
            blockers.append({"code": "PSQL_UNAVAILABLE", "detail": "native PostgreSQL acceptance client unavailable"})

    return {
        "status": "READY" if not blockers else "BLOCKED",
        "profile": profile,
        "data_root": str(data_root),
        "disk": {"free_gib": round(free_gb, 2), "minimum_free_gib": minimum_free_gb, "passed": free_gb >= minimum_free_gb},
        "dns": dns,
        "pennsieve_metadata_connectivity": metadata_probe,
        "binaries": binaries,
        "credential_presence": credentials,
        "source_state": source_state,
        "blockers": blockers,
        "profile_semantics": {
            "pennsieve530": "primary frozen Pennsieve-530 v1 scientific execution only",
            "external": "primary science plus mandatory external-cohort acquisition/audit access",
            "full": "external profile plus Docker/PostgreSQL/IaC acceptance prerequisites",
        },
        "safety": "Credential values are never emitted. A missing tool/network is not interpreted as dataset failure.",
    }
