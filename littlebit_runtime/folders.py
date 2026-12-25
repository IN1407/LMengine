"""Keep additional library roots in the primary store, never in a source directory."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _valid(root):
    return root.is_absolute() and root != root.parent and ".." not in root.parts


def _overlaps(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


class ModelFolders:
    def __init__(self, primary):
        self.primary = primary
        self.file = primary / ".lmengine-folders.json"
        self.extra = []
        try:
            saved = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = []
        for name in saved if isinstance(saved, list) else []:
            if not isinstance(name, str) or "\0" in name:
                continue
            root = Path(name)
            if _valid(root) and not any(_overlaps(root, other) for other in self.roots):
                self.extra.append(root)

    @property
    def roots(self):
        return [self.primary, *self.extra]

    @property
    def file_manager(self):
        return {"darwin": "Finder", "win32": "File Explorer"}.get(sys.platform, "File Manager")

    def open_primary(self):
        """Open only the configured models directory on the machine running LMengine."""
        if not self.available(self.primary):
            raise ValueError("The primary models folder is unavailable.")
        try:
            if sys.platform == "win32":
                os.startfile(str(self.primary))
            else:
                opener = "/usr/bin/open" if sys.platform == "darwin" else "xdg-open"
                subprocess.run([opener, str(self.primary)], check=True, timeout=10,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Could not open the models folder in {self.file_manager}.") from exc

    def change(self, body):
        if not isinstance(body, dict) or body.get("action") not in ("add", "remove"):
            raise ValueError("Choose add or remove.")
        name = body.get("path")
        if not isinstance(name, str) or not name.strip() or "\0" in name:
            raise ValueError("Enter the full path of a local model folder.")
        try:
            root = Path(name).expanduser()
        except RuntimeError as exc:
            raise ValueError("Cannot resolve this home directory.") from exc
        if not _valid(root):
            raise ValueError("Choose an absolute model folder path below the filesystem root.")
        updated = list(self.extra)
        if body["action"] == "add":
            root = root.resolve(strict=True)
            if not _valid(root) or not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
                raise ValueError("Choose a readable folder, not a file or filesystem root.")
            for other in self.roots:
                if root.is_relative_to(other):
                    return root  # Already indexed. Focus the models in this subfolder.
                if other.is_relative_to(root):
                    raise ValueError("This folder contains an existing library. Choose a separate folder.")
            updated.append(root)
        else:
            if root not in updated:
                root = root.resolve(strict=False)
            if root not in updated:
                raise ValueError("Only an additional model folder can be removed.")
            updated.remove(root)
        self.primary.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.primary, prefix=".folders-", delete=False
        ) as out:
            temp = Path(out.name)
            try:
                json.dump([str(p) for p in updated], out, ensure_ascii=False)
                out.close()
                os.replace(temp, self.file)
            finally:
                temp.unlink(missing_ok=True)
        self.extra = updated
        return root

    @staticmethod
    def available(root):
        try:
            return root.is_dir() and root.resolve(strict=True) == root and os.access(root, os.R_OK | os.X_OK)
        except (OSError, RuntimeError):
            return False

    def scan(self, discover, backend):
        result = discover(self.primary, backend)
        for root in self.extra:
            if not self.available(root):
                continue
            namespace = sha256(os.fsencode(root)).hexdigest()[:16]
            try:
                extra = discover(root, backend, external=True)
            except OSError:
                continue  # A removable disk can disappear mid-scan.
            for ident, model in extra.items():
                kind, suffix = ident.split("/", 1)
                key = f"{kind}/@{namespace}/{root.name if suffix == '.' else suffix}"
                if key not in result:
                    result[key] = replace(model, id=key)
        return result

    def describe(self, library, focus=None):
        def ids(root):
            return [k for k, m in library.items() if m.path.is_relative_to(root)]

        return {
            "file_manager": self.file_manager,
            "folders": [
                {
                    "path": str(r),
                    "primary": r == self.primary,
                    "available": self.available(r),
                    "count": len(ids(r)),
                }
                for r in self.roots
            ],
            "selection": ids(focus) if focus else [],
        }
