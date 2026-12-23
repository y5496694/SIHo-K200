"""Check help and guarded dispatch in an isolated directory with a stub launcher."""
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class TextCLI(unittest.TestCase):
    def setUp(self):
        base=tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.root=Path(base.name)
        self.command=self.root/'k200ctl'
        shutil.copy2(ROOT/'k200ctl',self.command)
        for name in ('dense27','qwen4_runner'):
            (self.root/name).symlink_to(ROOT/name,target_is_directory=True)
        stub=self.root/'run'
        stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit 73\n')
        stub.chmod(0o700)

    def dispatch(self,mode,*args):
        return subprocess.run([self.command,'solo',mode,*args],text=True,capture_output=True)

    def test_help_without_lock(self):
        for mode,keyword in (('27b','--document-cache'),('serve27','--reuse-chat'),('chat','--no-dual-rows')):
            for flag in ('-h','--help'):
                with self.subTest(mode=mode,flag=flag):
                    p=self.dispatch(mode,flag)
                    self.assertEqual(p.returncode,0,p.stderr)
                    self.assertIn(keyword,p.stdout)

    def test_real_requests_keep_guard(self):
        for mode in ('27b','serve27','chat'):
            for args in ((),('--','--help'),('--help','--context','4096'),('도움말',)):
                with self.subTest(mode=mode,args=args):
                    p=self.dispatch(mode,*args)
                    self.assertEqual(p.returncode,73,p.stderr)
                    lines=p.stdout.splitlines()
                    self.assertEqual(lines[:2],['--','python'])
                    self.assertEqual(lines[3:],list(args))

    def test_unsupported_modes(self):
        for mode,flag in [('27b','--cpu-test'),('27b','--cpu-test=true'),('chat','--replay')]:
            self.assertEqual(self.dispatch(mode,flag).returncode,2)


if __name__=='__main__':
    unittest.main()
