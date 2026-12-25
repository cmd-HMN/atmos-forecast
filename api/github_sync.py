from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_REPO = "cmd-HMN/atmos-forecast"
DEFAULT_BRANCH = "main"
REPORT_FILES = ("README.md", "latest_forecast.png")


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def sync_reports_to_github(
    reports_dir: Path,
    commit_message: str = "docs(report): update daily weather report [skip ci]",
    timeout: int = 30,
) -> bool:
    token = (os.getenv("GITHUB_TOKEN") or "").strip()
    if not token:
        logger.info("GITHUB_TOKEN not set; skipping GitHub report sync.")
        return False

    repo = (os.getenv("GITHUB_REPO") or DEFAULT_REPO).strip()
    branch = (os.getenv("GITHUB_BRANCH") or DEFAULT_BRANCH).strip()

    files_to_push = [
        (f"reports/{name}", reports_dir / name)
        for name in REPORT_FILES
        if (reports_dir / name).is_file()
    ]
    if not files_to_push:
        logger.warning("No report files found in %s; skipping GitHub sync.", reports_dir)
        return False

    hdrs = _headers(token)
    ref_resp = requests.get(
        f"{GITHUB_API_BASE}/repos/{repo}/git/ref/heads/{branch}",
        headers=hdrs,
        timeout=timeout,
    )
    ref_resp.raise_for_status()
    head_sha = str(ref_resp.json()["object"]["sha"])

    commit_resp = requests.get(
        f"{GITHUB_API_BASE}/repos/{repo}/git/commits/{head_sha}",
        headers=hdrs,
        timeout=timeout,
    )
    commit_resp.raise_for_status()
    base_tree_sha = str(commit_resp.json()["tree"]["sha"])

    tree_entries: list[dict[str, Any]] = []
    for repo_path, local_path in files_to_push:
        encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
        blob_resp = requests.post(
            f"{GITHUB_API_BASE}/repos/{repo}/git/blobs",
            headers=hdrs,
            json={"content": encoded, "encoding": "base64"},
            timeout=timeout,
        )
        blob_resp.raise_for_status()
        tree_entries.append(
            {
                "path": repo_path,
                "mode": "100644",
                "type": "blob",
                "sha": str(blob_resp.json()["sha"]),
            }
        )

    tree_resp = requests.post(
        f"{GITHUB_API_BASE}/repos/{repo}/git/trees",
        headers=hdrs,
        json={"base_tree": base_tree_sha, "tree": tree_entries},
        timeout=timeout,
    )
    tree_resp.raise_for_status()
    new_tree_sha = str(tree_resp.json()["sha"])

    new_commit_resp = requests.post(
        f"{GITHUB_API_BASE}/repos/{repo}/git/commits",
        headers=hdrs,
        json={
            "message": commit_message,
            "tree": new_tree_sha,
            "parents": [head_sha],
        },
        timeout=timeout,
    )
    new_commit_resp.raise_for_status()
    new_commit_sha = str(new_commit_resp.json()["sha"])

    patch_resp = requests.patch(
        f"{GITHUB_API_BASE}/repos/{repo}/git/refs/heads/{branch}",
        headers=hdrs,
        json={"sha": new_commit_sha},
        timeout=timeout,
    )
    patch_resp.raise_for_status()
    logger.info(
        "Synced %d report file(s) to %s@%s (%s)",
        len(files_to_push),
        repo,
        branch,
        new_commit_sha[:7],
    )
    return True

def _github_repo_branch() -> tuple[str, str]:
    repo = (os.getenv("GITHUB_REPO") or DEFAULT_REPO).strip()
    branch = (os.getenv("GITHUB_BRANCH") or DEFAULT_BRANCH).strip()
    return repo, branch


def _github_headers(accept: str) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = (os.getenv("GITHUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_github_report_text(timeout: int = 12) -> str | None:
    repo, branch = _github_repo_branch()
    try:
        resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{repo}/contents/reports/README.md",
            params={"ref": branch},
            headers=_github_headers("application/vnd.github.raw"),
            timeout=timeout,
        )
    except requests.RequestException:
        return None
    if not resp.ok:
        return None
    text = resp.text.strip()
    return text or None


def fetch_github_report_chart(timeout: int = 12) -> bytes | None:
    repo, branch = _github_repo_branch()
    try:
        resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{repo}/contents/reports/latest_forecast.png",
            params={"ref": branch},
            headers=_github_headers("application/vnd.github.raw"),
            timeout=timeout,
        )
    except requests.RequestException:
        return None
    if not resp.ok or not resp.content:
        return None
    return resp.content
