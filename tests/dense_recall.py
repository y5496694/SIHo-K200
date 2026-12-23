"""Six independent Korean retrieval checks with early, middle and late evidence."""
import json
from pathlib import Path
from argparse import ArgumentParser

# The target and distractors change every time. Record the entire response,
# including refusals or truncation, and score the unedited model text.
CASES = [
    ('앞', 0, '민들레', '남쪽', '화분', '보라색'),
    ('중간', 1, '도토리', '서쪽', '의자', '하늘색'),
    ('끝', 2, '해바라기', '동쪽', '가방', '분홍색'),
    ('앞', 0, '산수유', '북쪽', '모자', '노란색'),
    ('중간', 1, '은방울꽃', '남쪽', '신발', '빨간색'),
    ('끝', 2, '진달래', '서쪽', '지갑', '초록색'),
]


def prompts():
    for idx,(_,location,name,direction,thing,color) in enumerate(CASES):
        rows = [
            f'{n}일 오후에는 방문객 {80+(n*17+idx)%73}명이 {1+(n+idx)%8}층에서 안내를 받았습니다.'
            for n in range(1, 57 if idx<3 else 81)
        ]
        if idx<3:
            target=f'{direction} 출입구에 있는 회의실의 새 이름은 {name}입니다.'
            question=f'{direction} 출입구에 있는 회의실의 새 이름은 무엇인가요? 새 이름만 쓰세요.'
        else:
            target=f'분실물 보관소에 맡긴 {thing}의 색상은 {color}입니다.'
            question=f'분실물 보관소에 맡긴 {thing}의 색상은 무엇인가요? 색상 이름만 쓰세요.'
        rows.insert(location*len(rows)//2,target)
        yield ' '.join(['안내소 기록을 읽고 마지막 질문에 짧게 답하세요.',
                       '안내 데스크의 표지판은 파란색이고 동아리 이름은 나팔꽃입니다.',
                       *rows,'대기실에는 주황색 국화 그림이 걸려 있습니다.',question])


def score(rows):
    if len(rows)!=len(CASES):
        raise ValueError('incomplete retrieval suite')
    results=[]
    for i,(row,(position,_,name,_,_,color)) in enumerate(zip(rows,CASES)):
        expected=name if i<3 else color
        answer=row['answer'].strip()
        results.append(dict(position=position,prompt_tokens=row['prompt_tokens'],expected=expected,
                            answer=answer,exact=answer==expected,contains=expected in answer,
                            prefill_s=row['prefill_s']))
    return results


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--score',type=Path)
    args=parser.parse_args()
    if args.score:
        with args.score.open(encoding='utf-8') as source:
            print(json.dumps(score(list(map(json.loads,source))),ensure_ascii=False))
    else:
        print(*prompts(),sep='\n')
