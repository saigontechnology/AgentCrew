"""Consent-bound local upload preparation; no browser actions or form submission.

The host supplies a launch-captured canonical project root and a freshly verified
native file control. Only the host's one-time approval may set ``consent=True``.
Keep PreparedUpload alive on the owning page session after file selection: Chrome
may read selected bytes later. Release on confirmed selection/document replacement,
target close or shutdown, not when DOM.setFileInputFiles returns or a visual frame
is invalidated. Remote CDP is deliberately denied.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self


class TransferError(ValueError):
    """A safe, public refusal without server paths or raw protocol errors."""


def _require_local(remote: bool) -> None:
    if remote is not False:
        raise TransferError("Remote browser transfers are not supported")


def _safe_filesystem() -> None:
    if (
        not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
        or os.open not in os.supports_dir_fd
        or os.stat not in os.supports_dir_fd
        or os.unlink not in os.supports_dir_fd
    ):
        raise TransferError("Safe local file isolation is unavailable")


def _open_directory(path: Path) -> int:
    _safe_filesystem()
    if not path.is_absolute() or ".." in path.parts:
        raise TransferError("A canonical absolute directory is required")
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _directory_identity(descriptor: int) -> tuple[int, int]:
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode):
        raise TransferError("Transfer directory identity changed")
    return info.st_dev, info.st_ino


def _open_regular(root: int, parts: tuple[str, ...]) -> int:
    directory = os.dup(root)
    try:
        for part in parts[:-1]:
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            os.close(directory)
            directory = child
        descriptor = os.open(
            parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory,
        )
        try:
            _file_identity(descriptor)
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise
    finally:
        os.close(directory)


@dataclass(frozen=True)
class FileIdentity:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def _file_identity(descriptor: int) -> FileIdentity:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise TransferError("Transfer requires a regular, single-link local file")
    return FileIdentity(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )


def _private_directory(prefix: str) -> tuple[Path, int]:
    _safe_filesystem()
    path = None
    descriptor = None
    try:
        parent = str(Path(tempfile.gettempdir()).resolve(strict=True))
        path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
        descriptor = _open_directory(path)
        os.fchmod(descriptor, 0o700)
        return path, descriptor
    except (OSError, TransferError):
        if descriptor is not None:
            os.close(descriptor)
        if path is not None:
            try:
                path.rmdir()
            except OSError:
                pass
        raise TransferError("Private transfer staging is unavailable") from None


def _remove_private_directory(
    path: Path,
    descriptor: int,
    identity: tuple[int, int],
    preserve: frozenset[str] = frozenset(),
) -> None:
    """Unlink only entries of our pinned directory, never follow a symlink."""
    try:
        if _directory_identity(descriptor) != identity:
            return
        for name in os.listdir(descriptor):
            if name not in preserve:
                try:
                    os.unlink(name, dir_fd=descriptor)
                except IsADirectoryError:
                    if shutil.rmtree.avoids_symlink_attacks:
                        try:
                            shutil.rmtree(name, dir_fd=descriptor)
                        except OSError:
                            pass
                except OSError:
                    pass
        info = path.lstat()
        if (info.st_dev, info.st_ino) == identity:
            try:
                path.rmdir()
            except OSError:
                pass
    except OSError:
        pass


def _relative_parts(value: str) -> tuple[str, ...]:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 4096
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or "\\" in value
        or ":" in value
    ):
        raise TransferError("Use canonical project-relative file paths")
    parts = tuple(value.split("/"))
    if len(parts) > 64 or any(part in {"", ".", ".."} for part in parts):
        raise TransferError("Use canonical project-relative file paths")
    return parts


@dataclass(frozen=True)
class VerifiedFileControl:
    """Caller-attested identity and exact metadata, refreshed before dispatch."""

    target_id: str
    frame_id: str
    document_id: str | int
    backend_node_id: int
    accept: str = ""
    multiple: bool = False
    input_type: str = "file"
    enabled: bool = True
    connected: bool = True

    def validate(self) -> None:
        if (
            not isinstance(self.target_id, str)
            or not self.target_id
            or not isinstance(self.frame_id, str)
            or not self.frame_id
            or type(self.document_id) not in {str, int}
            or self.document_id == ""
            or type(self.backend_node_id) is not int
            or self.backend_node_id <= 0
            or not isinstance(self.accept, str)
            or len(self.accept) > 4096
            or type(self.multiple) is not bool
            or self.input_type != "file"
            or self.enabled is not True
            or self.connected is not True
        ):
            raise TransferError("A verified enabled native file input is required")


@dataclass(frozen=True)
class UploadFile:
    relative_path: str
    size: int
    mime_type: str
    sha256: str
    identity: FileIdentity


@dataclass(frozen=True)
class UploadPlan:
    """Immutable approval summary, bound to a preparer and single stage attempt."""

    control: VerifiedFileControl
    files: tuple[UploadFile, ...]


def _accepts(name: str, mime_type: str, accept: str) -> bool:
    if not accept.strip():
        return True
    matched = False
    for item in accept.split(","):
        token = item.strip().lower()
        if re.fullmatch(r"\.[a-z0-9][a-z0-9._+-]*", token):
            matched |= name.lower().endswith(token)
        elif token in {"audio/*", "video/*", "image/*"}:
            matched |= mime_type.startswith(token[:-1])
        elif re.fullmatch(r"[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+", token):
            matched |= mime_type == token
        else:
            raise TransferError("The file input accept metadata is unsupported")
    return matched


def _read_digest(descriptor: int, limit: int, output: int | None = None) -> str:
    digest = hashlib.sha256()
    size = 0
    while chunk := os.read(descriptor, min(65536, limit - size + 1)):
        size += len(chunk)
        if size > limit:
            raise TransferError("Upload file exceeds the approved size limit")
        digest.update(chunk)
        if output is not None:
            view = memoryview(chunk)
            while view:
                written = os.write(output, view)
                if written <= 0:
                    raise TransferError("Upload staging failed")
                view = view[written:]
    return digest.hexdigest()


class PreparedUpload:
    """Retained immutable-byte staging; call paths_for immediately before selection.

    paths_for rechecks control identity, staged identity and digest. The integration
    must send only those paths to the same verified target/frame's file input and
    must not submit the form. close is explicit and idempotent. A context manager
    is suitable only when its scope includes the complete browser read lifetime.
    """

    def __init__(
        self,
        plan: UploadPlan,
        directories: list[tuple[Path, int, tuple[int, int]]],
        files: list[tuple[Path, str, FileIdentity, str]],
    ) -> None:
        self.plan = plan
        self._directories = directories
        self._files = files
        self._lock = threading.RLock()
        self._closed = False

    def paths_for(
        self, control: VerifiedFileControl, *, remote: bool = False
    ) -> tuple[str, ...]:
        _require_local(remote)
        control.validate()
        with self._lock:
            if self._closed or control != self.plan.control:
                raise TransferError("Upload approval or file control identity changed")
            paths = []
            try:
                for path, name, identity, digest in self._files:
                    directory = _open_directory(path.parent)
                    try:
                        expected = next(
                            item[2]
                            for item in self._directories
                            if item[0] == path.parent
                        )
                        if _directory_identity(directory) != expected:
                            raise TransferError("Upload staging identity changed")
                        descriptor = _open_regular(directory, (name,))
                        try:
                            if _file_identity(descriptor) != identity:
                                raise TransferError("Upload staging identity changed")
                            actual = _read_digest(descriptor, identity.size)
                            if (
                                actual != digest
                                or _file_identity(descriptor) != identity
                            ):
                                raise TransferError("Upload staged bytes changed")
                        finally:
                            os.close(descriptor)
                    finally:
                        os.close(directory)
                    paths.append(str(path))
            except (OSError, StopIteration):
                raise TransferError(
                    "Upload staging is unavailable or changed"
                ) from None
            return tuple(paths)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for path, descriptor, identity in reversed(self._directories):
                _remove_private_directory(path, descriptor, identity)
                os.close(descriptor)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(frozen=True)
class CapturedProjectRoot:
    """Launch identity, never recaptured after a path replacement or refusal."""

    path: Path
    identity: tuple[int, int] | None

    @classmethod
    def capture(cls, path: str | Path) -> Self:
        path = Path(path)
        identity = None
        try:
            descriptor = _open_directory(path)
            try:
                identity = _directory_identity(descriptor)
            finally:
                os.close(descriptor)
        except (OSError, TransferError, NotImplementedError):
            pass
        return cls(path, identity)


class UploadPreparation:
    """Bounded project-only approval plans; never selects or submits anything."""

    def __init__(
        self,
        project_root: str | Path | CapturedProjectRoot,
        *,
        remote: bool = False,
        max_file_bytes: int = 25 * 1024 * 1024,
        max_total_bytes: int = 100 * 1024 * 1024,
        max_files: int = 16,
    ) -> None:
        _require_local(remote)
        for value in (max_file_bytes, max_total_bytes, max_files):
            if type(value) is not int or value < 1:
                raise TransferError("Positive upload limits are required")
        captured = (
            project_root
            if isinstance(project_root, CapturedProjectRoot)
            else CapturedProjectRoot.capture(project_root)
        )
        self.project_root = captured.path
        self._root_identity = captured.identity
        if self._root_identity is None:
            raise TransferError("The captured project root is unavailable")
        try:
            os.close(self._root())
        except OSError:
            raise TransferError("The captured project root is unavailable") from None
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_files = min(max_files, 128)
        self._plans: dict[int, UploadPlan] = {}
        self._lock = threading.Lock()

    def _root(self) -> int:
        descriptor = _open_directory(self.project_root)
        if _directory_identity(descriptor) != self._root_identity:
            os.close(descriptor)
            raise TransferError("The captured project root identity changed")
        return descriptor

    def prepare(
        self, relative_paths: Sequence[str], control: VerifiedFileControl
    ) -> UploadPlan:
        control.validate()
        if (
            not isinstance(relative_paths, (list, tuple))
            or not 1 <= len(relative_paths) <= self.max_files
            or (len(relative_paths) > 1 and not control.multiple)
        ):
            raise TransferError(
                "File count does not match the file input multiple metadata"
            )
        parts = [_relative_parts(value) for value in relative_paths]
        if len(set(parts)) != len(parts):
            raise TransferError("Duplicate upload files are not supported")
        files = []
        total = 0
        try:
            root = self._root()
            try:
                for value, components in zip(relative_paths, parts):
                    mime_type = mimetypes.guess_type(value, strict=True)[0] or ""
                    if not _accepts(components[-1], mime_type, control.accept):
                        raise TransferError(
                            "A file does not match the file input accept metadata"
                        )
                    descriptor = _open_regular(root, components)
                    try:
                        identity = _file_identity(descriptor)
                        total += identity.size
                        if (
                            identity.size > self.max_file_bytes
                            or total > self.max_total_bytes
                        ):
                            raise TransferError(
                                "Upload exceeds the configured size limit"
                            )
                        digest = _read_digest(descriptor, identity.size)
                        if _file_identity(descriptor) != identity:
                            raise TransferError(
                                "Upload file changed during preparation"
                            )
                    finally:
                        os.close(descriptor)
                    files.append(
                        UploadFile(value, identity.size, mime_type, digest, identity)
                    )
            finally:
                os.close(root)
        except OSError:
            raise TransferError(
                "Upload requires unchanged project-local regular files"
            ) from None
        plan = UploadPlan(control, tuple(files))
        with self._lock:
            if len(self._plans) >= 16:
                raise TransferError("Too many pending upload approvals")
            self._plans[id(plan)] = plan
        return plan

    def stage(
        self,
        plan: UploadPlan,
        *,
        consent: bool,
        control: VerifiedFileControl,
    ) -> PreparedUpload:
        """Consume a host approval once; copy only identity- and digest-equal bytes."""
        with self._lock:
            known = self._plans.pop(id(plan), None)
        if (
            not isinstance(plan, UploadPlan)
            or known is not plan
            or consent is not True
            or control != plan.control
        ):
            raise TransferError(
                "One-time host approval for this exact upload is required"
            )
        control.validate()
        directories: list[tuple[Path, int, tuple[int, int]]] = []
        staged: list[tuple[Path, str, FileIdentity, str]] = []
        prepared = PreparedUpload(plan, directories, staged)
        try:
            root = self._root()
            try:
                path, directory = _private_directory("agentcrew-upload-")
                directories.append((path, directory, _directory_identity(directory)))
                for index, file in enumerate(plan.files):
                    name = _relative_parts(file.relative_path)[-1]
                    slot_name = str(index)
                    os.mkdir(slot_name, mode=0o700, dir_fd=directory)
                    slot = os.open(
                        slot_name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=directory,
                    )
                    slot_path = path / slot_name
                    directories.append((slot_path, slot, _directory_identity(slot)))
                    source = _open_regular(root, _relative_parts(file.relative_path))
                    try:
                        if _file_identity(source) != file.identity:
                            raise TransferError(
                                "Upload file identity changed after approval"
                            )
                        output = os.open(
                            name,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=slot,
                        )
                        try:
                            digest = _read_digest(source, file.size, output)
                            if (
                                digest != file.sha256
                                or _file_identity(source) != file.identity
                            ):
                                raise TransferError(
                                    "Upload bytes changed after approval"
                                )
                            os.fchmod(output, 0o400)
                            identity = _file_identity(output)
                        finally:
                            os.close(output)
                        staged.append((slot_path / name, name, identity, digest))
                    finally:
                        os.close(source)
            finally:
                os.close(root)
            prepared.paths_for(control)
            return prepared
        except BaseException as error:
            prepared.close()
            if isinstance(error, OSError):
                raise TransferError(
                    "Upload staging failed or the project file changed"
                ) from None
            raise

    def discard(self, plan: UploadPlan) -> None:
        """Release an unused approval plan without reading or staging any bytes."""
        with self._lock:
            self._plans.pop(id(plan), None)
