# Copyright 2026 Mifsopo. All Rights Reserved.
"""Read pictures through one OpenSSH SFTP v3 subsystem. Only the pipes carry remote file names."""

import atexit
from contextlib import contextmanager, suppress
import io
import json
import os
import posixpath
import re
import stat
import struct
import subprocess
import tempfile
import threading
import time

import mif_childproc as _childproc


_MAX_BYTES = 64 * 1024 * 1024
_TIMEOUT = 30
_KINDS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")
_LOCK = threading.Lock()
_session = None

_INIT, _VERSION, _OPEN, _CLOSE, _READ = 1, 2, 3, 4, 5
_REALPATH, _STAT = 16, 17
_STATUS, _HANDLE, _DATA, _NAME, _ATTRS = 101, 102, 103, 104, 105


def _path(name):
    name = name.replace("\\", "/")
    if re.match(r"^[A-Za-z]:/", name):
        name = "/" + name
    if (not name.startswith("/") or name.startswith("//") or "\0" in name or ".." in name.split("/")
            or ":" in re.sub(r"^/[A-Za-z]:/", "/", name)):
        raise ValueError("Use an absolute picture path under the remote root, without '..' or alternate streams.")
    return posixpath.normpath(name)


def _suffix(name):
    suffix = posixpath.splitext(name)[1].lower()
    if suffix not in _KINDS:
        raise ValueError("Only PNG, JPG, BMP, GIF and WebP pictures can be fetched. Choose one of those files.")
    return suffix


def _settings(filename):
    try:
        with open(filename, encoding="utf-8-sig") as fh:
            cfg = json.loads(fh.read(65537))
        required = {"host", "port", "user", "key", "root"}
        if not isinstance(cfg, dict) or not required <= cfg.keys() <= required | {"localRoot"}:
            raise ValueError
        if any(not isinstance(v, str) or not v.strip() or any(c in v for c in "\0\r\n")
               for k, v in cfg.items() if k != "port"):
            raise ValueError
        if type(cfg["port"]) is not int or not 1 <= cfg["port"] <= 65535:
            raise ValueError
        if not re.fullmatch(r"[A-Za-z0-9_:][A-Za-z0-9_.:%-]*", cfg["host"]):
            raise ValueError
        if cfg["user"].startswith("-") or any(c.isspace() for c in cfg["user"]):
            raise ValueError
        cfg["root"] = _path(cfg["root"])
        cfg["key"] = os.path.expanduser(cfg["key"])
        if "localRoot" in cfg:
            cfg["localRoot"] = os.path.expanduser(cfg["localRoot"])
        return cfg
    except (OSError, ValueError, RecursionError):
        # Neither JSON errors nor SSH diagnostics should quote anything from the key.
        raise ValueError("Check MIF_REMOTE_FILES at %s. Supply host, port (1-65535), user, key file path, "
                         "absolute root and optionally localRoot. Do not supply a password." % filename) from None


def _ssh_command(cfg):
    return ["ssh", "-s", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "IdentitiesOnly=yes",
            "-o", "PreferredAuthentications=publickey", "-o", "ControlPath=none",
            "-p", str(cfg["port"]), "-i", cfg["key"], "-l", cfg["user"], cfg["host"], "sftp"]


def _uint(n):
    return struct.pack(">I", n)


def _string(data):
    return _uint(len(data)) + data


def _number(stream):
    return struct.unpack(">I", stream.read(4))[0]


def _field(stream):
    size = _number(stream)
    data = stream.read(size)
    if len(data) != size:
        raise struct.error
    return data


class _Session:
    def __init__(self, cfg):
        self.cfg = cfg
        self.serial = 0
        self.ready = False
        try:
            self.proc = subprocess.Popen(_ssh_command(cfg), **_childproc.hidden(
                dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)))
        except OSError:
            raise ValueError("Could not start ssh. Install OpenSSH and check that ssh is on PATH.") from None

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            with suppress(OSError):
                pipe.close()

    def _exchange(self, packet):
        try:
            self.proc.stdin.write(_string(packet))
            self.proc.stdin.flush()
            head = self.proc.stdout.read(4)
            if len(head) != 4:
                raise EOFError
            size = struct.unpack(">I", head)[0]
            if not 5 <= size <= 512 * 1024:
                raise struct.error
            body = self.proc.stdout.read(size)
            if len(body) != size:
                raise EOFError
            return io.BytesIO(body)
        except OSError:
            raise EOFError from None

    def _request(self, op, args, expected):
        self.serial = (self.serial + 1) & 0xffffffff
        answer = self._exchange(bytes([op]) + _uint(self.serial) + args)
        kind = answer.read(1)[0]
        if _number(answer) != self.serial:
            raise struct.error
        if kind == _STATUS:
            code = _number(answer)
            if code == 0 and expected == _STATUS:
                return answer
            if code == 1 and op == _READ:
                return None
            if code in (6, 7):
                raise EOFError
            if code == 2:
                raise ValueError("The remote file was not found. Check the editor path and the configured root.")
            if code == 3:
                raise ValueError("SFTP denied access. Check the remote user's read permission on the picture and root.")
            raise ValueError("SFTP returned status %d. Check the remote path and read permissions." % code)
        if kind != expected:
            raise struct.error
        return answer

    def _realpath(self, path):
        answer = self._request(_REALPATH, _string(path.encode("utf-8")), _NAME)
        if _number(answer) != 1:
            raise struct.error
        return _path(_field(answer).decode("utf-8"))

    def _facts(self, root, name):
        path = self._realpath(name)
        if not path.startswith(root.rstrip("/") + "/"):
            raise ValueError("The picture resolves outside the remote root. Choose a file inside that folder.")
        _suffix(path)
        attrs = self._request(_STAT, _string(path.encode("utf-8")), _ATTRS)
        flags = _number(attrs)
        if flags & 9 != 9:
            raise ValueError("SFTP did not give a size and modification time. Check the remote SFTP service.")
        size = struct.unpack(">Q", attrs.read(8))[0]
        if flags & 2:
            attrs.read(8)    # uid and gid precede permissions and times in version 3
        if flags & 4 and not stat.S_ISREG(_number(attrs)):
            raise ValueError("Choose a regular picture file under the remote root.")
        _number(attrs)       # access time changes when we read the file
        modified = _number(attrs)
        if size > _MAX_BYTES:
            raise ValueError("The remote picture exceeds the %d MiB limit. Save a smaller picture." %
                             (_MAX_BYTES // (1024 * 1024)))
        return path, size, modified

    def _read(self, path, size, out):
        # SSH_FXF_READ is the only open flag. An empty attribute set follows it.
        opened = self._request(_OPEN, _string(path.encode("utf-8")) + _uint(1) + _uint(0), _HANDLE)
        handle = _string(_field(opened))
        offset = 0
        try:
            while offset < size:
                count = min(size - offset, 128 * 1024)
                answer = self._request(_READ, handle + struct.pack(">QI", offset, count), _DATA)
                if answer is None:
                    break
                data = _field(answer)
                if not data or len(data) > count:
                    raise struct.error
                out.write(data)
                offset += len(data)
        finally:
            self._request(_CLOSE, handle, _STATUS)
        return offset

    def copy(self, name, folder):
        # Killing the child unblocks both reads and writes on Windows as well as Unix.
        expired = False

        def expire():
            nonlocal expired
            expired = True
            self.proc.kill()

        timer = threading.Timer(_TIMEOUT, expire)
        timer.daemon = True
        timer.start()
        try:
            if not self.ready:
                answer = self._exchange(bytes([_INIT]) + _uint(3))
                if answer.read(1) != bytes([_VERSION]) or _number(answer) != 3:
                    raise struct.error
                self.ready = True
            root = self._realpath(self.cfg["root"])
            for attempt in range(2):
                before = self._facts(root, name)
                path, size, _modified = before
                with tempfile.NamedTemporaryFile(dir=folder, suffix=_suffix(path), delete=False) as out:
                    received = self._read(path, size, out)
                if self._facts(root, name) != before:
                    os.remove(out.name)
                    continue
                if not received or received != size:
                    raise ValueError("The remote picture was empty or incomplete. Wait for the save to finish and retry.")
                return out.name, received
            raise ValueError("The remote picture changed during both reads. Wait for the save to finish and retry.")
        finally:
            timer.cancel()
            timer.join()
            if expired:
                raise TimeoutError("SFTP timed out. Check the SSH port forward and retry the picture.")


def _stop():
    global _session
    if _session is not None:
        _session.stop()
        _session = None


def close():
    with _LOCK:
        _stop()


atexit.register(close)


def _download(cfg, name, folder):
    global _session
    with _LOCK:
        if _session is not None and _session.cfg != cfg:
            _stop()
        for attempt in range(2):
            if _session is None:
                _session = _Session(cfg)
            try:
                return _session.copy(name, folder)
            except EOFError:
                connected = _session.ready
                _stop()
                if attempt or not connected:
                    raise ValueError("SSH could not keep an SFTP connection to %s. Check the port, user and key. "
                                     "For an unknown host, connect once by hand and verify its host key." %
                                     cfg["host"]) from None
            except TimeoutError:
                _stop()
                raise
            except (struct.error, UnicodeError):
                _stop()
                raise ValueError("Invalid SFTP reply. Check that the SSH server provides SFTP version 3.") from None


@contextmanager
def fetch(path):
    """A fresh local file and its transfer facts, valid only inside the caller's with block."""
    filename = os.environ.get("MIF_REMOTE_FILES")
    if not filename:
        raise ValueError("Set MIF_REMOTE_FILES to a remote picture settings file first.")
    cfg = _settings(filename)
    name = _path(path)
    _suffix(name)
    started = time.monotonic()
    try:
        temporary = tempfile.TemporaryDirectory(prefix="mif_picture_", dir=cfg.get("localRoot"))
    except OSError:
        raise ValueError("Cannot create a private picture folder. Check localRoot and its write permissions.") from None
    with temporary as folder:
        try:
            local, size = _download(cfg, name, folder)
        except TimeoutError:
            raise
        except OSError:
            raise ValueError("Cannot save the picture locally. Check free space and localRoot permissions.") from None
        yield local, {"host": cfg["host"], "bytes": size, "seconds": time.monotonic() - started}
