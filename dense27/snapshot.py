"""Optional, private, local checkpoints for repeated questions about one document."""
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
import time
from contextlib import ExitStack

_HEADER = struct.Struct('<8s32sQ32s')
_MAGIC = b'D27DOC01'
_MAX_BYTES = 1 << 30


def _digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b''):
        digest.update(block)
    return digest.digest()


def _model(path):
    path = Path(path).resolve(strict=True)
    s = path.stat()
    # Avoid re-reading 15 GB just to identify a local immutable model.
    return str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _key(args, program, env):
    binaries = []
    for path in (program, program.parent.parent / 'quant/build-lib/libkunlunk200.so'):
        with path.open('rb') as src:
            binaries.append(_digest(src).hex())
    models = [_model(args.model)]
    if args.mtp:
        models.append(_model(env['K200_DENSE_MTP']))
    profile = [args.document_text, args.context, args.batch, args.split, args.prefill_batch,
               binaries, models, env]
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).digest()


class Snapshot(ExitStack):
    """Pass only an already open descriptor. Publish only a complete successful run."""

    def __init__(self, args, program, env):
        super().__init__()
        self.fds = ()
        self.open_s = 0.
        self.path = args.document_cache
        self.args, self.program, self.env = args, program, env

    def __enter__(self):
        if self.path is None:
            return self
        start = time.monotonic()
        self.path = self.path.expanduser()
        self.key = _key(self.args, self.program, self.env)
        try:
            try:
                fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                self.stream = self.enter_context(tempfile.NamedTemporaryFile(
                    dir=self.path.parent, prefix='.d27-', buffering=0))
                self.stream.write(bytes(_HEADER.size))
                fd = self.stream.fileno()
                self.mode = 'write'
            else:
                self.callback(os.close, fd)
                s = os.fstat(fd)
                if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or
                        s.st_nlink != 1 or stat.S_IMODE(s.st_mode) & 0o077):
                    raise ValueError('--document-cache requires a private regular file (0600)')
                if not _HEADER.size < s.st_size <= _MAX_BYTES + _HEADER.size:
                    raise ValueError('invalid document cache size')
                self.stream = self.enter_context(os.fdopen(fd, 'rb', buffering=0, closefd=False))
                header = self.stream.read(_HEADER.size)
                if len(header) != _HEADER.size:
                    raise ValueError('incomplete document cache')
                magic, key, self.size, digest = _HEADER.unpack(header)
                if magic != _MAGIC or key != self.key:
                    raise ValueError('document, model or execution settings changed. Use a new cache path.')
                if self.size != s.st_size - _HEADER.size or _digest(self.stream) != digest:
                    raise ValueError('corrupt document cache')
                self.stream.seek(_HEADER.size)
                self.mode = 'read'
            self.env['K200_D27_FILE_' + ('IN' if self.mode == 'read' else 'OUT')] = str(fd)
            self.fds = (fd,)
            self.open_s = time.monotonic() - start
        except BaseException:
            self.close()
            raise
        return self

    def finish(self, row):
        if not self.fds or row.get('turn') != 1:
            return
        if not row.get('document_cache'):
            if self.mode == 'read' or row.get('fixed_document'):
                raise ValueError('document cache was not processed')
            return
        stream = self.stream
        size = row['document_bytes']
        if (row['document_cache'] != self.mode or not 0 < size <= _MAX_BYTES or
                stream.tell() != size + _HEADER.size or os.fstat(stream.fileno()).st_size != stream.tell()):
            raise ValueError('incomplete document cache transfer')
        start = time.monotonic()
        if self.mode == 'write':
            stream.seek(_HEADER.size)
            digest = _digest(stream)
            stream.seek(0)
            if stream.write(_HEADER.pack(_MAGIC, self.key, size, digest)) != _HEADER.size:
                raise OSError('document cache header write failed')
            os.fsync(stream.fileno())
            # Same directory, no overwrite even if another writer finished first.
            os.link(stream.name, self.path)
            stream.close()
        row['document_open_s'] = self.open_s
        row['document_commit_s'] = time.monotonic() - start
