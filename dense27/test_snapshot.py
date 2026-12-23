"""No card or GGUF needed. Exercise the real inherited file-offset protocol."""
from argparse import Namespace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dense27.snapshot import Snapshot


class DocumentFileTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        self.program = root / 'build/strict'
        library = root / 'quant/build-lib/libkunlunk200.so'
        self.library = library
        self.path = root / '사용자 문서.kv'
        self.model = root / 'model'
        for path in self.model, self.program, library:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'original')
        self.args = Namespace(document_cache=self.path, model=self.model, mtp=0, batch=8,
                              prefill_batch=128, context=2048, split=32,
                              document_text='테스트 내용')
        self.data = '테스트 내용'.encode() * 7

    def cache(self, **env):
        return Snapshot(self.args, self.program, env)

    def transfer(self, file, write):
        mode = 'write' if write else 'read'
        self.assertEqual(file.mode, mode)
        code = 'import os; fd=int(os.environ["K200_D27_FILE_' + ('OUT' if write else 'IN') + '"]); '
        if write:
            code += f'os.write(fd,{self.data!r})'
        else:
            code += f'assert os.read(fd,1024)=={self.data!r}'
        subprocess.run([sys.executable, '-B', '-c', code], env=file.env, pass_fds=file.fds, check=True)
        row = dict(turn=1, document_cache=mode, document_bytes=len(self.data), fixed_document=True)
        file.finish(row)
        for key in 'document_open_s', 'document_commit_s':
            self.assertGreaterEqual(row[key], 0.)

    def publish(self):
        with self.cache() as file:
            self.assertFalse(self.path.exists())
            self.transfer(file, True)
            self.assertTrue(self.path.exists())
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(self.path.stat().st_nlink, 1)

    def test_roundtrip(self):
        self.publish()
        with self.cache() as file:
            self.transfer(file, False)
            file.finish(dict(turn=2))

    def test_not_requested(self):
        self.args.document_cache = None
        self.model.unlink()
        with self.cache() as file:
            self.assertFalse(file.fds)
            self.assertFalse(file.env)
            file.finish(dict(turn=1))

    def test_no_commit_on_failure_or_tiny_input(self):
        with self.assertRaises(RuntimeError), self.cache() as file:
            os.write(file.fds[0], self.data)
            raise RuntimeError('incomplete')
        with self.cache() as file:
            file.finish(dict(turn=1, fixed_document=False))
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.path.parent.glob('.d27-*')))

    def test_refuse_to_clobber(self):
        with self.assertRaises(FileExistsError), self.cache() as file:
            self.path.write_text('created by another process')
            self.transfer(file, True)
        self.assertEqual(self.path.read_text(), 'created by another process')

    def test_reject_invalid_data(self):
        self.publish()
        data = self.path.read_bytes()
        for invalid in (data[:40], data[:-1], data + b'!', b'?' + data[1:], data[:-1] + b'!'):
            self.path.write_bytes(invalid)
            with self.assertRaises(ValueError), self.cache():
                pass
            self.assertEqual(self.path.read_bytes(), invalid)

    def test_reject_stale(self):
        self.publish()
        for key, value in [('document_text', 'changed'), ('batch', 4), ('context', 4096),
                           ('prefill_batch', 64), ('split', 16)]:
            original = getattr(self.args, key)
            setattr(self.args, key, value)
            with self.assertRaises(ValueError), self.cache():
                pass
            setattr(self.args, key, original)
        with self.assertRaises(ValueError), self.cache(D27_SHORT_SUM='1'):
            pass
        for binary in self.program, self.library, self.model:
            binary.write_bytes(b'changed')
            with self.assertRaises(ValueError), self.cache():
                pass
            binary.write_bytes(b'original')

    def test_refuse_public_links_and_fifo(self):
        self.publish()
        self.path.chmod(0o644)
        with self.assertRaises(ValueError), self.cache():
            pass
        self.path.chmod(0o600)
        target = self.path.with_suffix('.alias')
        self.path.rename(target)
        self.path.symlink_to(target)
        with self.assertRaises(OSError), self.cache():
            pass
        self.path.unlink()
        os.link(target, self.path)
        with self.assertRaises(ValueError), self.cache():
            pass
        self.path.unlink()
        os.mkfifo(self.path, 0o600)
        with self.assertRaises(ValueError), self.cache():
            pass

    def test_bad_count(self):
        with self.assertRaises(ValueError), self.cache() as file:
            os.write(file.fds[0], b'partial')
            file.finish(dict(turn=1, document_cache='write', document_bytes=123))
        self.assertFalse(self.path.exists())
