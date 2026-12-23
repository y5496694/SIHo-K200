"""Deterministic UTF-8 document and independent questions for --document."""
from argparse import ArgumentParser


def document(count=140):
    return '\n'.join([
        '비품 창고의 출입 표시는 파란새입니다.',
        '다음은 출입 표시와 무관한 독서실 기록입니다.',
        *(f'제{i}열 책장에는 도서 {80+i}권과 빈 공책 {20+i}권이 있습니다.' for i in range(1,count+1)),
        '사서가 매일 확인하는 우편함의 색상은 초록색입니다.',
    ])


def questions():
    # Two distinct long suffixes defeat a fixed 32-token tail heuristic.
    return [
        '중간에 나오는 책장 수와 도서의 권수는 무시하세요. 위 문서에서 비품 창고의 출입 표시는 무엇인가요? 표시 이름만 답하세요.',
        '비품에 대해서는 묻지 않습니다. 우편함의 색상은 무엇인가요? 색상 이름만 답하세요.',
        '비품 창고 출입 표시의 이름을 다시 한 번 적으세요. 다른 내용은 쓰지 마세요.',
    ]


def varying_questions():
    """Extend the question across several 128-row boundaries, then shrink it."""
    entry,mail,again=questions()
    guide=('이 질문은 독서실 출입 기록을 검토하는 사서가 남긴 것입니다. '
           '질문에 필요한 답은 반드시 문서에 실제로 적힌 단어나 숫자에서 찾으세요. '
           '그 밖의 설명, 근거가 되는 문장이나 단위는 답에 넣지 마세요. '
           '중간의 책장 목록은 물건의 색상이나 출입 표시를 알려 주는 자료가 아닙니다. ')
    rows=' '.join(f'제{i}열은 제외합니다.' for i in range(1,29))
    return [(entry,'파란새'),(guide+mail,'초록색'),(guide+rows+' '+again,'파란새'),
            (mail,'초록색'),(entry,'파란새')]


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--document',action='store_true')
    p.add_argument('--rows',type=int,default=140)
    a=p.parse_args()
    if a.document:
        print(document(a.rows))
    else:
        print(*questions(),sep='\n')
