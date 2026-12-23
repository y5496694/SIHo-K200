"""Reproducible 8k attention retrieval, overflow, reset and document tests."""
from argparse import ArgumentParser
from pathlib import Path

def text(n=327):
    rows=['비품 창고의 출입 표시는 파란새입니다. 아래는 독서실에 관한 별도 기록입니다.']
    for i in range(1,n+1):
        rows.append(f'제{i}열 책장에는 도서 {80+i}권과 빈 공책 {20+i}권이 있습니다.')
        if i==n//2:
            rows.append('오늘 서고를 여는 비밀번호는 61934입니다.')
    rows.append('우편함의 색상은 초록색입니다.')
    return ' '.join(rows)

FIRST='위에서 비품 창고의 출입 표시는 무엇인가요? 표시 이름만 답하세요.'
RETRIEVE=[
    (FIRST,'파란새'),
    ('서고 비밀번호는? 숫자만 답하세요.','61934'),
    ('우편함의 색상은? 색상만 답하세요.','초록색'),
    ('첫 번째 비품 창고의 출입 표시를 다시 답하세요. 이름만 쓰세요.','파란새'),
]
RESET=('13+29의 답을 숫자로만 적으세요.','42')
OVERFLOW='이 질문은 문맥 한도를 넘기는 경우를 검사합니다. '*75


def conversation(n=327):
    yield text(n)+' '+FIRST
    yield OVERFLOW
    for question,_ in RETRIEVE[1:]:
        yield question
    yield '/reset'
    yield RESET[0]


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--document',type=Path,help='Write a new UTF-8 document and print only its questions.')
    cli.add_argument('--count',type=int,default=327)
    args=cli.parse_args()
    if args.document is not None:
        with args.document.open('x',encoding='utf-8') as f:
            f.write(text(args.count))
        for question,_ in RETRIEVE:
            print(question)
        print(FIRST)
    else:
        for line in conversation(args.count):
            print(line)


if __name__=='__main__':
    main()
