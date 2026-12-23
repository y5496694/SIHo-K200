"""Read one local UTF-8 file and compose the user text before ChatML rendering."""
import re


MAX_BYTES = 1 << 20
# The tokenizer recognizes these even inside a user message. Keep ordinary
# markup and whitespace, but do not let a file inject a control token.
_RESERVED = re.compile(
    r'<\|[a-zA-Z0-9_]+\|>|</?(?:think|tool_call|tool_response|tts_pad|tts_text_bos(?:_single)?|tts_text_eod)>'
    r'|\[PAD[0-9]+\]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]'
)


def configure(parser, a):
    if a.document is None:
        return
    if a.raw or a.cpu_test:
        parser.error('--document는 --raw 또는 --cpu-test와 함께 사용할 수 없습니다.')
    try:
        path = a.document.expanduser()
        if not path.is_file():
            parser.error('--document에는 읽을 수 있는 일반 파일을 지정하세요.')
        with path.open('rb') as source:
            raw = source.read(MAX_BYTES + 1)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f'--document 파일을 읽을 수 없습니다. {exc}')
    if len(raw) > MAX_BYTES:
        parser.error('--document 파일 크기는 최대 1 MiB입니다.')
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        parser.error('--document에는 UTF-8 텍스트 파일을 지정하세요.')
    if not text.strip():
        parser.error('--document 문서가 비어 있습니다.')
    if _RESERVED.search(text):
        parser.error('--document에 제어 문자 또는 모델 예약 토큰이 들어 있습니다.')
    a.document_text = text
    if a.interactive and not a.chat and a.tp_query:
        a.cache_prefix = True


def stable_header(a):
    """Return the exact text before the variable question, without ChatML."""
    text = getattr(a, 'document_text', None)
    return None if text is None else f'문서\n{text}\n\n질문\n'


def question_text(a, question, first):
    """The caller updates first only after an accepted turn or a chat reset."""
    if a.chat and not first:
        return question
    header = stable_header(a)
    return question if header is None else header + question
