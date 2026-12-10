from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

from common.eta import ETATracker
from common.logging import log_exception
from data.core.config import PROJECT_ROOT
from data.core.exceptions import DataValidationError

if TYPE_CHECKING:
    import requests

logger = logging.getLogger(__name__)

DEFAULT_HOPS_HOST = "https://eu-west.cloud.hopsworks.ai"
DEFAULT_REMOTE_ROOT = "Resources/dataset"
CHUNK_SIZE = 4 * 1024 * 1024


def _get_hops_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    key = (os.getenv("HOPS") or "").strip()
    if not key:
        raise DataValidationError("Missing HOPS API key in .env or environment")
    return key


def _api_base() -> str:
    host = (os.getenv("HOPS_HOST") or DEFAULT_HOPS_HOST).strip().rstrip("/")
    return f"{host}/hopsworks-api/api"


def _headers() -> dict[str, str]:
    return {"Authorization": f"ApiKey {_get_hops_key()}"}


def _resolve_project_id(session: requests.Session) -> int:
    resp = session.get(f"{_api_base()}/project", timeout=20)
    if not resp.ok:
        raise DataValidationError(
            f"Hopsworks login failed ({resp.status_code}): {resp.text[:200]}"
        )
    projects = resp.json()
    if not projects:
        raise DataValidationError("No Hopsworks projects accessible with HOPS key")
    wanted = (os.getenv("HOPS_PROJECT") or "").strip()
    if wanted:
        for item in projects:
            proj = item.get("project", item)
            if proj.get("name") == wanted:
                return int(proj["id"])
        raise DataValidationError(f"Hopsworks project '{wanted}' not found")
    proj = projects[0].get("project", projects[0])
    return int(proj["id"])


def _ensure_remote_dir(
    session: requests.Session, ds_base: str, remote_dir: str
) -> None:
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    current = parts[0]
    for part in parts[1:]:
        current = f"{current}/{part}"
        resp = session.post(
            f"{ds_base}/{current}",
            params={
                "action": "create",
                "searchable": "true",
                "generateREADME": "false",
                "type": "DATASET",
            },
            timeout=20,
        )
        if resp.status_code not in (200, 201, 400):
            raise DataValidationError(
                f"Failed creating remote dir '{current}' ({resp.status_code}): {resp.text[:200]}"
            )


def _upload_file(
    session: requests.Session, ds_base: str, local_file: Path, remote_dir: str
) -> str:
    remote_path = f"{remote_dir.strip('/')}/{local_file.name}"
    session.delete(f"{ds_base}/{remote_path}", timeout=20)

    size = local_file.stat().st_size
    total_chunks = max(1, math.ceil(size / CHUNK_SIZE))
    ident = f"{size}_{local_file.name.replace('.', '')}"

    with local_file.open("rb") as fh:
        for chunk_num in range(1, total_chunks + 1):
            chunk = fh.read(CHUNK_SIZE)
            form = {
                "flowChunkNumber": str(chunk_num),
                "flowChunkSize": str(CHUNK_SIZE),
                "flowCurrentChunkSize": str(len(chunk)),
                "flowTotalSize": str(size),
                "flowIdentifier": ident,
                "flowFilename": local_file.name,
                "flowRelativePath": local_file.name,
                "flowTotalChunks": str(total_chunks),
            }
            resp = session.post(
                f"{ds_base}/upload/{remote_dir.strip('/')}",
                data=form,
                files={"file": (local_file.name, chunk)},
                timeout=120,
            )
            if not resp.ok:
                raise DataValidationError(
                    f"Failed uploading {local_file} ({resp.status_code}): {resp.text[:200]}"
                )
    logger.info(f"Uploaded {local_file.name} -> {remote_path}")
    return remote_path


def _list_remote_files(
    session: requests.Session, ds_base: str, remote_dir: str
) -> list[str]:
    files: list[str] = []
    offset = 0
    limit = 100
    while True:
        resp = session.get(
            f"{ds_base}/{remote_dir.strip('/')}",
            params={"action": "listing", "offset": offset, "limit": limit},
            timeout=20,
        )
        if resp.status_code == 404 or (
            resp.status_code == 400 and "110018" in resp.text
        ):
            return files
        if not resp.ok:
            raise DataValidationError(
                f"Failed listing '{remote_dir}' ({resp.status_code}): {resp.text[:200]}"
            )
        payload: dict[str, Any] = resp.json()
        items = payload.get("items", [])
        for item in items:
            attrs = item.get("attributes", {})
            name = str(attrs.get("name", ""))
            if not name or name.startswith("."):
                continue
            child = f"{remote_dir.strip('/')}/{name}"
            if attrs.get("dir"):
                files.extend(_list_remote_files(session, ds_base, child))
            else:
                files.append(child)
        if len(items) < limit:
            break
        offset += limit
    return files


def push_dataset(
    subdirs: list[str] | None = None,
    local_dir: Path | None = None,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    use_rich: bool = True,
) -> list[str]:
    base_local = local_dir or (PROJECT_ROOT / "dataset")
    if not base_local.is_dir():
        raise DataValidationError(f"Local dataset directory not found: {base_local}")

    eta = ETATracker(total_steps=2, use_rich=use_rich)
    try:
        with eta:
            with eta.step("Scanning local files & authenticating with Hopsworks..."):
                import requests

                roots = [base_local / s for s in subdirs] if subdirs else [base_local]
                files = [
                    p
                    for r in roots
                    if r.exists()
                    for p in sorted(r.rglob("*"))
                    if p.is_file()
                    and not any(
                        part.startswith(".") for part in p.relative_to(base_local).parts
                    )
                ]
                if not files:
                    logger.warning(f"No files found to push under {base_local}")
                    eta.set_total(1)
                    return []
                eta.set_total(len(files) + 1)
                session = requests.Session()
                session.headers.update(_headers())
                pid = _resolve_project_id(session)
                ds_base = f"{_api_base()}/project/{pid}/dataset"
            with session:
                ensured: set[str] = set()
                uploaded: list[str] = []
                for fpath in files:
                    rel_parent = fpath.relative_to(base_local).parent.as_posix()
                    remote_dir = (
                        remote_root
                        if rel_parent in ("", ".")
                        else f"{remote_root}/{rel_parent}"
                    )
                    with eta.step(f"Uploading {fpath.name}..."):
                        if remote_dir not in ensured:
                            _ensure_remote_dir(session, ds_base, remote_dir)
                            ensured.add(remote_dir)
                        uploaded.append(
                            _upload_file(session, ds_base, fpath, remote_dir)
                        )
        logger.info(
            f"Pushed {len(uploaded)} file(s) to Hopsworks {remote_root} in {eta.format_duration(eta.elapsed_seconds())}"
        )
        return uploaded
    except Exception as exc:
        log_exception(logger, exc, context="Hopsworks push failed")
        raise


def _download_file(
    session: requests.Session,
    ds_base: str,
    remote_file: str,
    dest: Path,
    retries: int = 3,
) -> None:
    url = f"{ds_base}/download/with_auth/{remote_file}"
    last_status = 0
    last_body = ""
    for attempt in range(1, retries + 1):
        resp = session.get(url, params={"type": "DATASET"}, timeout=120, stream=True)
        if resp.ok:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        fh.write(chunk)
            return
        last_status = resp.status_code
        last_body = resp.text[:200]
        if attempt < retries and resp.status_code in (400, 429, 500, 502, 503, 504):
            time.sleep(attempt * 1.5)
            continue
        break
    raise DataValidationError(
        f"Failed downloading '{remote_file}' ({last_status}): {last_body}"
    )


def pull_dataset(
    subdirs: list[str] | None = None,
    local_dir: Path | None = None,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    use_rich: bool = True,
) -> list[Path]:
    base_local = local_dir or (PROJECT_ROOT / "dataset")
    base_local.mkdir(parents=True, exist_ok=True)
    targets = (
        [f"{remote_root.strip('/')}/{s.strip('/')}" for s in subdirs]
        if subdirs
        else [remote_root.strip("/")]
    )

    eta = ETATracker(total_steps=2, use_rich=use_rich)
    try:
        with eta:
            with eta.step("Connecting & listing Hopsworks files..."):
                import requests

                session = requests.Session()
                session.headers.update(_headers())
                pid = _resolve_project_id(session)
                ds_base = f"{_api_base()}/project/{pid}/dataset"
                remote_files: list[str] = []
                for target in targets:
                    remote_files.extend(_list_remote_files(session, ds_base, target))
                if not remote_files:
                    session.close()
                    logger.warning(f"No remote files found under {remote_root}")
                    eta.set_total(1)
                    return []
                eta.set_total(len(remote_files) + 1)
            with session:
                downloaded: list[Path] = []
                prefix = f"{remote_root.strip('/')}/"
                for remote_file in remote_files:
                    rel = (
                        remote_file[len(prefix) :]
                        if remote_file.startswith(prefix)
                        else Path(remote_file).name
                    )
                    dest = base_local / rel
                    with eta.step(f"Downloading {dest.name}..."):
                        _download_file(session, ds_base, remote_file, dest)
                    downloaded.append(dest)
        logger.info(
            f"Downloaded {len(downloaded)} file(s) from Hopsworks into {base_local} in {eta.format_duration(eta.elapsed_seconds())}"
        )
        return downloaded
    except Exception as exc:
        log_exception(logger, exc, context="Hopsworks pull failed")
        raise
