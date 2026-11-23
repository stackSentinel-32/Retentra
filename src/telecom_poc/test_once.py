"""Atomic, single-reader freeze and recovery machinery for M5."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterator

POLICY_SHA = "f5228cb21877e6c26e36944bc553d70ef41472ce98bc44038c5dcc1bdf70ee75"
_permit = ContextVar("m5_read_permit", default=None)


def sha(path: Path) -> str:
    """Hash a file without deserializing it."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path: Path, content: bytes, *, replace: bool = False) -> None:
    """Publish fully flushed bytes. First publication cannot replace an existing file."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if replace:
            os.replace(tmp,path)
        else:
            try:
                os.link(tmp,path)
            except FileExistsError:
                if path.read_bytes()!=content:
                    raise RuntimeError(f"Existing artifact differs: {path}")
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """OS-owned lock, released even if the evaluator process is interrupted."""
    with path.open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name=="nt":
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def verify_record(policy: Path, register: Path, *, frozen: bool = False) -> None:
    """Require the pinned literal and exactly one matching register entry of each kind."""
    if not policy.exists() or sha(policy)!=POLICY_SHA or not register.exists():
        raise PermissionError("M4 policy hash or register missing or changed")
    lines=register.read_text("utf8").splitlines()
    for tag in ["PROPOSED_POLICY_SHA256",*(["FROZEN_POLICY_SHA256"] if frozen else [])]:
        if [s for s in lines if s.startswith(tag+":")] != [f"{tag}: {POLICY_SHA}"]:
            raise PermissionError(f"Invalid {tag} entry")


def record_verified_freeze(policy: Path, register: Path) -> None:
    """Publish the verified freeze under the M5 workflow lock following full preflight."""
    verify_record(policy,register)
    old=register.read_bytes()
    if not any(s.startswith("FROZEN_POLICY_SHA256:") for s in old.decode().splitlines()):
        note=f"\n## M5 automated freeze verification\n\nFROZEN_POLICY_SHA256: {POLICY_SHA}\n"
        atomic(register,old+note.encode(),replace=True)
    verify_record(policy,register,frozen=True)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def encoded(obj: dict) -> bytes:
    return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()


@contextmanager
def read_window(manifest: Path, identity: dict) -> Iterator[dict]:
    """Issue one local capability after recording a new or byte-identical recovery."""
    if manifest.exists():
        state=json.loads(manifest.read_bytes())
        if state["status"]!="started" or state["identity"]!=identity:
            raise PermissionError("Completed evaluation or changed recovery identity")
        state["attempts"]+=1
        atomic(manifest,encoded(state),replace=True)
    else:
        state=dict(status="started",started_utc=timestamp(),identity=identity,attempts=1)
        atomic(manifest,encoded(state))
    token=_permit.set((manifest.resolve(),identity))
    try:
        yield state
    finally:
        _permit.reset(token)


def consume_access(cfg: dict) -> None:
    """Called by split immediately before every test read. Direct calls fail closed."""
    manifest=Path(cfg["paths"]["processed_dir"])/"TEST_USED"
    permit=_permit.get()
    if permit is None or permit[0]!=manifest.resolve():
        raise PermissionError("Test access requires the active single-use M5 evaluation")
    _permit.set(None)
    verify_record(Path(cfg["policy"]["file"]),Path("reports/decisions.md"),frozen=True)
    state=json.loads(manifest.read_bytes())
    if state["status"]!="started" or state["identity"]!=permit[1] or permit[1]["policy"]!=POLICY_SHA:
        raise PermissionError("Inactive or mismatched evaluation manifest")
    identity=state["identity"]
    files={"final_model":Path("models/final_model.joblib"), "training_metadata":Path("models/final_model_metadata.json"),
           "calibrator":Path("models/calibrator.joblib")}
    if any(not f.is_file() or sha(f)!=identity.get(k) for k,f in files.items()):
        raise PermissionError("Evaluation artifacts differ from the active manifest")
