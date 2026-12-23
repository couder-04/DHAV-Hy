"""Encrypted Kaggle account pool: secrets/pool.enc (Fernet, key = scrypt(team password)).

Only the encrypted file may be committed. The team password is shared out of band;
set ``XFARM_POOL_PASSWORD`` for unattended workers, otherwise you are prompted.
"""

from __future__ import annotations

import base64
import getpass
import json
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**15, 8, 1


class PoolError(RuntimeError):
    pass


def derive_key(password: str, salt: bytes, n: int = SCRYPT_N, r: int = SCRYPT_R, p: int = SCRYPT_P) -> bytes:
    kdf = Scrypt(salt=salt, length=32, n=n, r=r, p=p)
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def encrypt(data: dict, password: str, n: int = SCRYPT_N) -> bytes:
    salt = os.urandom(16)
    token = Fernet(derive_key(password, salt, n)).encrypt(json.dumps(data).encode("utf-8"))
    env = {"v": 1, "kdf": "scrypt", "n": n, "r": SCRYPT_R, "p": SCRYPT_P,
           "salt": base64.b64encode(salt).decode(), "token": token.decode()}
    return (json.dumps(env, indent=2) + "\n").encode("utf-8")


def decrypt(blob: bytes, password: str) -> dict:
    env = json.loads(blob.decode("utf-8"))
    if env.get("kdf") != "scrypt":
        raise PoolError("unknown pool format")
    key = derive_key(password, base64.b64decode(env["salt"]), env["n"], env["r"], env["p"])
    try:
        return json.loads(Fernet(key).decrypt(env["token"].encode()))
    except InvalidToken:
        raise PoolError("wrong team password (or corrupted pool.enc)") from None


def get_password(confirm: bool = False) -> str:
    pw = os.environ.get("XFARM_POOL_PASSWORD")
    if pw:
        return pw
    pw = getpass.getpass("team pool password: ")
    if confirm and getpass.getpass("repeat: ") != pw:
        raise PoolError("passwords differ")
    # Length is a rule for choosing a new password. An existing pool may already
    # use a shorter one; refusing it here skips decryption entirely.
    if confirm and len(pw) < 10:
        raise PoolError("use a team password of at least 10 characters")
    if not pw:
        raise PoolError("team password is empty")
    return pw


class Pool:
    def __init__(self, path: Path, password: str | None = None):
        self.path = Path(path)
        self._pw = password

    @property
    def password(self) -> str:
        if self._pw is None:
            self._pw = get_password()
        return self._pw

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self) -> dict:
        if not self.exists():
            raise PoolError(f"{self.path} not found; run `xfarm pool init` (admin)")
        return decrypt(self.path.read_bytes(), self.password)

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(encrypt(data, self.password))
        tmp.replace(self.path)

    def init(self, force: bool = False) -> None:
        if self.exists() and not force:
            raise PoolError(f"{self.path} exists (use --force to overwrite)")
        self.save({"accounts": []})

    def accounts(self, enabled_only: bool = True) -> list[dict]:
        acc = self.load().get("accounts", [])
        return [a for a in acc if a.get("enabled", True)] if enabled_only else acc

    def add(self, name: str, username: str, key: str, weekly_gpu_hours: float = 30.0, notes: str = "") -> None:
        if not (name and username and key):
            raise PoolError("name, username and key are required")
        data = self.load()
        accs = [a for a in data.get("accounts", []) if a["name"] != name]
        accs.append({"name": name, "username": username, "key": key,
                     "weekly_gpu_hours": float(weekly_gpu_hours), "enabled": True, "notes": notes})
        data["accounts"] = sorted(accs, key=lambda a: a["name"])
        self.save(data)

    def import_json(self, path: Path) -> int:
        """Merge accounts from a plaintext JSON shaped like secrets/pool.example.json."""
        src = json.loads(Path(path).read_text(encoding="utf-8"))
        n = 0
        for a in src.get("accounts", []):
            if "<FILL_ME" in json.dumps(a) or "EXAMPLE" in a.get("key", ""):
                continue
            self.add(a["name"], a["username"], a["key"], a.get("weekly_gpu_hours", 30.0), a.get("notes", ""))
            n += 1
        return n

    def remove(self, name: str) -> bool:
        data = self.load()
        before = len(data.get("accounts", []))
        data["accounts"] = [a for a in data.get("accounts", []) if a["name"] != name]
        self.save(data)
        return len(data["accounts"]) != before

    def set_enabled(self, name: str, enabled: bool) -> None:
        data = self.load()
        for a in data.get("accounts", []):
            if a["name"] == name:
                a["enabled"] = enabled
        self.save(data)

    def get(self, name: str) -> dict:
        for a in self.accounts(enabled_only=False):
            if a["name"] == name:
                return a
        raise PoolError(f"no account {name!r} in pool")


def mask(s: str) -> str:
    return s[:2] + "***" if s else ""
