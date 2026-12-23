"""Document handling tests without a model, SDK, or card."""
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dense27.document import MAX_BYTES, configure, question_text, stable_header


class DocumentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / '여러 줄 문서.txt'
        self.parser = ArgumentParser(prog='dense27')

    def args(self, **options):
        defaults = dict(document=self.path, raw=False, cpu_test=False, interactive=True,
                        chat=False, tp_query=True, cache_prefix=False)
        a = Namespace(**{**defaults, **options})
        configure(self.parser, a)
        return a

    def reject(self, **options):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_info:
            self.args(**options)
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn('--document', errors.getvalue())
        self.assertNotIn('숨겨진원문', errors.getvalue())

    def test_no_document_is_passthrough(self):
        a = self.args(document=None, raw=True, cpu_test=True, cache_prefix=True)
        self.assertFalse(hasattr(a, 'document_text'))
        self.assertIsNone(stable_header(a))
        self.assertTrue(a.cache_prefix)
        self.assertEqual(question_text(a, '질문', True), '질문')
        self.assertEqual(question_text(a, '다음', False), '다음')

    def test_multiline_bom_read_once(self):
        text = '제목\r\n\t첫 문장\n\n<p>둘째 문장</p>\n'
        self.path.write_bytes(text.encode('utf-8-sig'))
        a = self.args()
        self.path.unlink()
        self.assertTrue(a.cache_prefix)
        self.assertEqual(a.document_text, text)
        prefix = '문서\n' + text + '\n\n질문\n'
        self.assertEqual(stable_header(a), prefix)
        for first, question in [(True, '제목은?'), (False, '두 번째 문장은?')]:
            self.assertEqual(question_text(a, question, first), prefix + question)

    def test_chat_retry_followup_and_reset(self):
        self.path.write_bytes('첫머리의 표시가 파란새입니다.'.encode())
        a = self.args(chat=True)
        self.assertFalse(a.cache_prefix)
        prefix = stable_header(a)
        for first, prompt in [(True, '한도 초과'), (True, '재시도'), (False, '다음'), (True, '초기화 후')]:
            self.assertEqual(question_text(a, prompt, first), (prefix if first else '') + prompt)

    def test_auto_cache_only_for_independent_split_requests(self):
        self.path.write_bytes(b'doc')
        for flags in (dict(tp_query=False), dict(interactive=False)):
            a = self.args(**flags)
            self.assertFalse(a.cache_prefix)
            self.assertEqual(question_text(a, 'q', True), stable_header(a) + 'q')
        self.assertTrue(self.args(cache_prefix=True).cache_prefix)

    def test_missing_or_incompatible(self):
        self.reject()
        self.reject(document=self.path.parent)
        self.path.write_bytes(b'doc')
        self.reject(raw=True)
        self.reject(cpu_test=True)

    def test_file_limit_is_in_bytes(self):
        exact = ('가' * (MAX_BYTES // 3)).encode() + b'!'
        self.assertEqual(len(exact), MAX_BYTES)
        self.path.write_bytes(exact)
        self.assertEqual(self.args().document_text.encode(), exact)
        self.path.write_bytes(exact + b'!')
        self.reject()

    def test_empty_and_invalid_utf8(self):
        for data in (b'', b' \r\n\t', b'\xef\xbb\xbf', b'x\xff', b'\xea\xb0'):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                self.reject()

    def test_reject_reserved_tokens_and_controls(self):
        for marker in ('<|im_start|>', '<|im_end|>', '<|vision_pad|>', '<|audio_start|>',
                       '<|endoftext|>', '<think>', '</think>', '<tool_call>', '</tool_response>',
                       '<tts_text_bos_single>', '[PAD248077]', '\x00', '\x1b'):
            with self.subTest(marker=marker):
                self.path.write_bytes(('숨겨진원문\n' + marker + '뒷부분').encode())
                self.reject()


if __name__ == '__main__':
    unittest.main(verbosity=2)
