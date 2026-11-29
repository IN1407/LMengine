"""Browse Hugging Face model files and install selected checkpoints safely."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
import time
from urllib.parse import quote, urlsplit
from uuid import uuid4

from huggingface_hub import HfApi, get_token
import requests


_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_SAFE_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.safetensors$", re.IGNORECASE)
_QUANT = re.compile(r"(?:^|[-_.])(IQ\d(?:_[A-Z0-9]+)*|TQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|F(?:16|32)|BF16)(?=[-_.]|$)", re.IGNORECASE)
_SAFE_METADATA = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "preprocessor_config.json", "processor_config.json",
                  "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model",
                  "sentencepiece.bpe.model", "model.safetensors.index.json", "littlebit_config.json"}


class HubError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _safe_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise HubError("Unsafe repository file name")
    parts = PurePosixPath(name).parts
    if name.startswith("/") or PurePosixPath(name).as_posix() != name or any(
            part in ("", ".", "..") or part.startswith(".") for part in parts):
        raise HubError("Unsafe repository file name")
    return name


def _repo_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise HubError("Invalid model repository")
    if any(part in (".", "..") or part.startswith(".") for part in value.split("/")):
        raise HubError("Invalid model repository")
    return value


def _revision(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 200 or any(c in value for c in "\\\x00\r\n"):
        raise HubError("Invalid revision")
    return value


def _quantization(name: str) -> str | None:
    bpw = re.search(r"(?:^|[-_./])(\d+(?:\.\d+)?)bpw(?:[-_./]|$)", name, re.IGNORECASE)
    if bpw:
        return f"{bpw.group(1)}bpw"
    bit = re.search(r"(?:^|[-_./])(\d{1,2})[-_]?bit(?:[-_./]|$)", name, re.IGNORECASE)
    if bit:
        return f"{bit.group(1)}bit"
    match = _QUANT.search(name.upper())
    return match.group(1) if match else None


def _label(name: str, quant: str | None) -> str:
    if quant:
        if quant.endswith("bpw"):
            return f"{name} · {quant[:-3]} bpw"
        bits = re.search(r"\d+", quant)
        return f"{name} · {quant} ({bits.group()}-bit)" if bits else f"{name} · {quant}"
    return name


def _file_entry(name: str, size: int | None, sha256: str | None = None,
                blob_id: str | None = None) -> dict:
    result = {"name": name, "size": size if isinstance(size, int) and size >= 0 else None}
    if isinstance(sha256, str) and re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
        result["sha256"] = sha256.lower()
    elif isinstance(blob_id, str) and re.fullmatch(r"[a-fA-F0-9]{40}", blob_id):
        result["git_blob"] = blob_id.lower()
    return result


@dataclass
class _Job:
    id: str
    repo_id: str
    revision: str
    variant_ids: list[str]
    variants: list[dict]
    status: str = "queued"
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    speed: float = 0.0
    error: str | None = None
    current_file: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    started_at: float = field(default_factory=time.monotonic, repr=False)
    transferred_bytes: int = field(default=0, repr=False)

    def public(self) -> dict:
        return {key: getattr(self, key) for key in ("id", "repo_id", "revision", "variant_ids", "status",
                "downloaded_bytes", "total_bytes", "speed", "error", "current_file")}


class _Cancelled(Exception):
    pass


class HubService:
    """Download only an explicitly chosen, pinned, complete model variant."""

    def __init__(self, models_dir: str | Path, on_complete=None, api=None, session=None):
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.on_complete = on_complete
        self.api = api or HfApi()
        self.session = session or requests.Session()
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False

    def search(self, query: str, format: str = "gguf", limit: int = 20) -> dict:
        if not isinstance(query, str) or len(query) > 200:
            raise HubError("Invalid search query")
        if format not in ("gguf", "safetensors", "mlx", "all"):
            raise HubError("Unknown model format")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 50:
            raise HubError("Invalid search limit")
        query = query.strip()
        if query.startswith("https://"):
            parsed = urlsplit(query)
            if parsed.hostname != "huggingface.co":
                raise HubError("Only Hugging Face model URLs are supported")
            query = "/".join(parsed.path.strip("/").split("/")[:2])
        try:
            direct_repo = _repo_id(query) if query else None
        except HubError:
            direct_repo = None
        if direct_repo:
            model = self.api.model_info(direct_repo)
            return {"models": [{"id": direct_repo, "downloads": getattr(model, "downloads", None),
                                "likes": getattr(model, "likes", None), "tags": list(getattr(model, "tags", None) or []),
                                "gated": bool(getattr(model, "gated", False))}]}
        kwargs = {"limit": limit, "sort": "downloads"}
        if query:
            kwargs["search"] = query
        if format != "all":
            kwargs["filter"] = format
        models = self.api.list_models(**kwargs)
        output = []
        for item in models:
            tags = list(getattr(item, "tags", None) or [])
            output.append({"id": item.id, "downloads": getattr(item, "downloads", None),
                           "likes": getattr(item, "likes", None), "tags": tags,
                           "gated": bool(getattr(item, "gated", False))})
        return {"models": output}

    def repository(self, repo_id: str, revision: str | None = None) -> dict:
        repo_id = _repo_id(repo_id)
        info = self.api.model_info(repo_id, revision=_revision(revision), files_metadata=True)
        sha = getattr(info, "sha", None)
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40,64}", sha):
            raise HubError("The Hub did not provide a pinned model revision", 502)
        files = {}
        for sibling in getattr(info, "siblings", None) or []:
            name = getattr(sibling, "rfilename", None)
            try:
                _safe_name(name)
            except HubError:
                continue
            size = getattr(sibling, "size", None)
            lfs = getattr(sibling, "lfs", None)
            files[name] = _file_entry(name, size, getattr(lfs, "sha256", None), getattr(sibling, "blob_id", None))
        variants = self._variants(repo_id, files)
        for variant in variants:
            variant["installed"] = self._destination(repo_id, sha, variant).exists()
        return {"repo_id": repo_id, "revision": sha, "url": f"https://huggingface.co/{repo_id}",
                "gated": bool(getattr(info, "gated", False)), "variants": variants}

    @staticmethod
    def _variants(repo_id: str, files: dict[str, dict]) -> list[dict]:
        variants = []
        shard_groups: dict[str, list[tuple[int, int, str]]] = {}
        for name in files:
            basename = Path(name).name.lower()
            if not basename.endswith(".gguf") or "mmproj" in basename or basename.startswith("mtp-"):
                continue
            match = _SHARD.match(name)
            if match:
                shard_groups.setdefault(match.group(1), []).append((int(match.group(2)), int(match.group(3)), name))
            else:
                quant = _quantization(name)
                variants.append(HubService._variant("gguf:" + name, Path(name).name, "gguf", quant, [files[name]]))
        for stem, group in sorted(shard_groups.items()):
            group.sort()
            total = group[0][1]
            complete = total > 0 and len(group) == total and all(index == i and count == total for i, (index, count, _) in enumerate(group, 1))
            quant = _quantization(stem)
            variant = HubService._variant("gguf:" + stem, Path(stem).name, "gguf", quant,
                                           [files[name] for _, _, name in group])
            variant["downloadable"] = complete
            if not complete:
                variant["reason"] = "GGUF shard set is incomplete"
            variants.append(variant)
        weight_dirs: dict[str, list[str]] = {}
        for name in files:
            if name.endswith(".safetensors") and not re.search(r"(?:^|[-_/])(adapter|optimizer|optim|training)[-_]", name, re.I):
                weight_dirs.setdefault(str(PurePosixPath(name).parent), []).append(name)
        for folder, weights in sorted(weight_dirs.items()):
            prefix = "" if folder == "." else folder + "/"
            metadata = {}
            if folder != ".":
                for name in files:
                    if "/" not in name and name in _SAFE_METADATA:
                        metadata[name] = files[name] | {"local_name": name}
            for name in files:
                if not name.startswith(prefix):
                    continue
                relative = name[len(prefix):]
                if "/" not in relative and relative in _SAFE_METADATA:
                    metadata[relative] = files[name] | {"local_name": relative}
            groups = []
            split: dict[str, list[tuple[int, int, str]]] = {}
            for name in weights:
                basename = PurePosixPath(name).name
                match = _SAFE_SHARD.match(basename)
                if match:
                    split.setdefault(match.group(1), []).append((int(match.group(2)), int(match.group(3)), name))
                else:
                    groups.append((basename[:-12], [name], True))
            for stem, parts in split.items():
                parts.sort()
                count = parts[0][1]
                complete = count > 0 and len(parts) == count and all(i == n and total == count for i, (n, total, _) in enumerate(parts, 1))
                groups.append((stem, [name for _, _, name in parts], complete))
            for stem, names, complete in groups:
                selected = [files[name] | {"local_name": "model.safetensors" if len(names) == 1 else PurePosixPath(name).name}
                            for name in names]
                selected.extend(value for key, value in metadata.items()
                                if len(names) > 1 or key != "model.safetensors.index.json")
                quant = _quantization(stem) or _quantization(folder) or _quantization(repo_id)
                is_mlx = "mlx" in repo_id.lower() or "mlx" in folder.lower()
                fmt = "mlx" if is_mlx else "safetensors"
                label = (folder + "/" if folder != "." else "") + stem
                ident = "safetensors:" + (folder + "/" if folder != "." else "") + stem
                variant = HubService._variant(ident, label, fmt, quant, selected)
                if not complete or "config.json" not in metadata or (len(names) > 1 and not is_mlx and
                                                                       "model.safetensors.index.json" not in metadata):
                    variant["downloadable"] = False
                    variant["reason"] = ("Checkpoint shards are incomplete" if not complete else
                                         "Checkpoint has no config.json" if "config.json" not in metadata else
                                         "Checkpoint has no shard index")
                variants.append(variant)
        return sorted(variants, key=lambda item: (item["format"], item["label"].lower()))

    @staticmethod
    def _variant(ident: str, label: str, fmt: str, quant: str | None, files: list[dict]) -> dict:
        sizes = [f["size"] for f in files]
        return {"id": ident, "label": _label(label, quant), "format": fmt, "quantization": quant,
                "size": sum(sizes) if all(size is not None for size in sizes) else None,
                "files": files, "downloadable": True}

    def start(self, repo_id: str, revision: str, variant_ids: str | list[str]) -> dict:
        repo_id = _repo_id(repo_id)
        _revision(revision)
        if isinstance(variant_ids, str):
            variant_ids = [variant_ids]
        if not isinstance(variant_ids, list) or not variant_ids or len(variant_ids) > 16 or any(not isinstance(x, str) for x in variant_ids):
            raise HubError("Select a model variant")
        variant_ids = list(dict.fromkeys(variant_ids))
        detail = self.repository(repo_id, revision)
        if detail["revision"] != revision:
            raise HubError("Repository revision has changed; refresh the choices", 409)
        variants = {variant["id"]: variant for variant in detail["variants"]}
        selected = []
        for ident in variant_ids:
            variant = variants.get(ident)
            if variant is None or not variant["downloadable"]:
                raise HubError(f"Unavailable model variant: {ident}")
            selected.append(variant)
        with self._lock:
            if self._closed:
                raise HubError("Download service has stopped", 503)
            for job in self._jobs.values():
                if job.repo_id == repo_id and job.revision == revision and job.status in ("queued", "downloading") and set(job.variant_ids) & set(variant_ids):
                    raise HubError("This model variant is already downloading", 409)
            for variant in selected:
                destination = self._destination(repo_id, revision, variant)
                self._check_parents(destination.parent)
                if destination.is_symlink():
                    raise HubError("Model storage contains a symlink")
                if destination.exists() and not variant["installed"]:
                    raise HubError("The model destination already exists", 409)
            selected = [variant for variant in selected if not variant["installed"]]
            if not selected:
                raise HubError("This model variant is already installed", 409)
            variant_ids = [variant["id"] for variant in selected]
            sizes = [f["size"] for v in selected for f in v["files"]]
            total = sum(size for size in sizes if size is not None)
            known = all(size is not None for size in sizes)
            job = _Job(uuid4().hex, repo_id, revision, variant_ids, selected, total_bytes=total if known else None)
            self._jobs[job.id] = job
            thread = threading.Thread(target=self._run, args=(job,), daemon=True, name=f"hub-{job.id[:8]}")
            self._threads[job.id] = thread
            thread.start()
        return job.public()

    def jobs(self) -> list[dict]:
        with self._lock:
            return [job.public() for job in self._jobs.values()]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "downloading"):
                return False
            job.cancel_event.set()
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            threads = list(self._threads.values())
            for job in self._jobs.values():
                if job.status in ("queued", "downloading"):
                    job.cancel_event.set()
        deadline = time.monotonic() + 2
        for thread in threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        self.session.close()

    def _destination(self, repo_id: str, revision: str, variant: dict) -> Path:
        digest = hashlib.sha256(variant["id"].encode()).hexdigest()[:12]
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", variant["label"]).strip(".-")[:48] or "model"
        return self.models_dir / "hf" / repo_id / revision[:12] / f"{slug}-{digest}"

    def _run(self, job: _Job) -> None:
        try:
            with self._lock:
                job.status = "downloading"
            for variant in job.variants:
                if job.cancel_event.is_set():
                    raise _Cancelled()
                final = self._destination(job.repo_id, job.revision, variant)
                stage = self.models_dir / ".hf-downloads" / job.repo_id / job.revision / hashlib.sha256(variant["id"].encode()).hexdigest()[:16]
                self._check_parents(stage.parent)
                stage.mkdir(parents=True, exist_ok=True)
                self._check_stage(stage)
                for file in variant["files"]:
                    if job.cancel_event.is_set():
                        raise _Cancelled()
                    self._download(job, stage, file)
                if job.cancel_event.is_set():
                    raise _Cancelled()
                manifest = {"repo_id": job.repo_id, "revision": job.revision, "variant_id": variant["id"],
                            "format": variant["format"], "quantization": variant["quantization"],
                            "files": [file["name"] for file in variant["files"]]}
                (stage / ".lmengine-hub.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
                self._check_parents(final.parent)
                if final.exists() or final.is_symlink():
                    raise HubError("This model variant is already installed", 409)
                final.parent.mkdir(parents=True, exist_ok=True)
                self._check_stage(stage)
                os.rename(stage, final)
                if self.on_complete:
                    self.on_complete(final)
            with self._lock:
                job.status = "completed"
                job.current_file = None
                job.speed = 0.0
        except _Cancelled:
            with self._lock:
                job.status = "cancelled"
                job.current_file = None
                job.speed = 0.0
        except Exception as error:
            with self._lock:
                job.status = "error"
                job.error = str(error) if isinstance(error, HubError) else "Download failed; check the connection and retry"
                job.current_file = None
                job.speed = 0.0

    @staticmethod
    def _check_stage(stage: Path) -> None:
        for current in (stage, *stage.rglob("*")):
            if current.is_symlink():
                raise HubError("Download staging contains a symlink")

    def _check_parents(self, path: Path) -> None:
        relative = path.relative_to(self.models_dir)
        current = self.models_dir
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise HubError("Model storage contains a symlink")

    @staticmethod
    def _verify_file(path: Path, file: dict) -> bool:
        expected = file["size"]
        size = path.stat().st_size
        if expected is not None and size != expected:
            return False
        if "sha256" in file:
            digest = hashlib.sha256()
        elif "git_blob" in file:
            digest = hashlib.sha1(f"blob {size}\0".encode())
        else:
            return False
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == file.get("sha256", file.get("git_blob"))

    def _download(self, job: _Job, stage: Path, file: dict) -> None:
        name = _safe_name(file["name"])
        local_name = _safe_name(file.get("local_name", name))
        destination = stage.joinpath(*PurePosixPath(local_name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._check_stage(stage)
        expected = file["size"]
        existing = destination.stat().st_size if destination.exists() else 0
        if existing and not ("sha256" in file or "git_blob" in file):
            destination.unlink()
            existing = 0
        if expected is not None and existing > expected:
            destination.unlink()
            existing = 0
        with self._lock:
            job.current_file = name
            job.downloaded_bytes += existing
        if destination.is_file() and expected is not None and existing == expected:
            if self._verify_file(destination, file):
                return
            destination.unlink()
            with self._lock:
                job.downloaded_bytes -= existing
            existing = 0
        free = shutil.disk_usage(stage).free
        if expected is not None and free < expected - existing + 64 * 1024 * 1024:
            raise HubError("Insufficient free disk space", 507)
        token = get_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        url = "https://huggingface.co/" + quote(job.repo_id, safe="/") + "/resolve/" + quote(job.revision, safe="") + "/" + quote(name, safe="/")
        with self.session.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            if existing and response.status_code != 206:
                existing = 0
                with self._lock:
                    job.downloaded_bytes -= destination.stat().st_size
            mode = "ab" if existing else "wb"
            flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if existing else os.O_TRUNC)
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(destination, flags, 0o600)
            with os.fdopen(fd, mode) as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if job.cancel_event.is_set():
                        raise _Cancelled()
                    if not chunk:
                        continue
                    if expected is not None and output.tell() + len(chunk) > expected:
                        raise HubError(f"Downloaded size exceeds expected size for {name}", 502)
                    if shutil.disk_usage(stage).free < len(chunk) + 1024 * 1024:
                        raise HubError("Insufficient free disk space", 507)
                    output.write(chunk)
                    with self._lock:
                        job.downloaded_bytes += len(chunk)
                        job.transferred_bytes += len(chunk)
                        elapsed = max(time.monotonic() - job.started_at, .001)
                        job.speed = job.transferred_bytes / elapsed
        if expected is not None and destination.stat().st_size != expected:
            raise HubError(f"Downloaded size mismatch for {name}", 502)
        if ("sha256" in file or "git_blob" in file) and not self._verify_file(destination, file):
            bad_size = destination.stat().st_size
            destination.unlink()
            with self._lock:
                job.downloaded_bytes -= bad_size
            raise HubError(f"Downloaded checksum mismatch for {name}", 502)
