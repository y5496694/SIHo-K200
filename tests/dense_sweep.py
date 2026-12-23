"""Korean, mixed-script and structured retrieval with controlled token lengths."""
from argparse import ArgumentParser
from pathlib import Path
import json

# Split near a KV time-pair, 8-row block, 64-row tail, full block or context end.
LENGTHS = (513, 767, 1024, 1279, 1537, 1919, 2049, 2432, 2945, 3456, 3903, 4079)
POSITIONS = (0, 1, 2, 3)
ROOMS = ('민들레','해바라기','도토리','참나무','산수유','은방울꽃','달맞이꽃','무궁화')
COLORS = ('하늘색','연두색','노란색','파란색','빨간색','분홍색','보라색','초록색')
DISTRICTS = ('중앙','바다','동쪽','서쪽','북쪽','남쪽','공원','언덕')
STAMPS = ('ALPHA','BRAVO','CLOUD','MAPLE','TIGER','LEMON','OCEAN','WIND')
# (number of full log records, extra decimal tokens) for the local Qwen tokenizer.
PADDING = (
    ((18, 4), (23, 13), (30, 4), (55, 21), (59, 15), (62, 10), (62, 24), (109, 0), (116, 5), (114, 6), (120, 23), (181, 17)),
    ((14, 16), (22, 1), (44, 7), (49, 4), (49, 12), (58, 18), (91, 16), (96, 0), (97, 0), (107, 1), (173, 21), (160, 10)),
    ((14, 0), (32, 8), (38, 20), (40, 19), (46, 17), (85, 15), (80, 10), (79, 21), (91, 5), (154, 8), (153, 14), (135, 18)),
    ((20, 13), (28, 8), (31, 28), (38, 9), (68, 0), (75, 4), (66, 15), (74, 24), (131, 14), (136, 0), (129, 19), (126, 7)),
)

def case(group,idx,count,tail):
    seed=group*len(LENGTHS)+idx
    source=(idx+group)%4
    name=(idx*3+group)%8
    depot=DISTRICTS[(group*2+idx)%8]+' 자료실'
    if source==0:
        field,answer='임시 별명',ROOMS[name]
    elif source==1:
        field,answer='예약 번호',str(10000+seed*839)
    elif source==2:
        field,answer='열쇠 색상',COLORS[name]
    else:
        field,answer='영문 코드',STAMPS[name]
    records=[]
    for i in range(count):
        district=DISTRICTS[(i+seed)%8]
        size=(i*13+seed*17)%570+160
        if source==0:
            row=f'{i+1}일 오전 {district} 지점에는 방문객 {size}명이 도착해 순번표를 받았습니다.'
        elif source==1:
            row=f'[log-{i:03}] branch={district}, visitors={size}, books={size+17}, returned={size//3}.'
        elif source==2:
            row=f'기록 {i+1}번. {district} 지점의 청소 담당자는 의자 {size}개와 책상 {size//2}개를 확인했다.'
        else:
            row=json.dumps(dict(id=i,site=district,stock=size,issued=size%67),ensure_ascii=False,separators=(',',':'))
        records.append(row)
    records.insert((group*count+1)//3,f'특별 공지에 따르면 {depot}의 {field}은(는) {answer}입니다.')
    text=' '.join(['다음은 도서관 기록입니다. 마지막 질문에 답해 주세요.',*records,
                   '기록 관리용 일련번호 '+('9'*(tail+1))+'.',
                   f'특별 공지에 나온 {depot}의 {field}은(는) 무엇인가요? 값만 정확하게 적으세요.'])
    return text,answer

def examples(group):
    for i,(count,tail) in enumerate(PADDING[group]):
        yield case(group,i,count,tail)

def score(group,rows):
    if len(rows)!=len(LENGTHS):
        raise ValueError('incomplete document sweep')
    results=[]
    for i,(r,(_,expected)) in enumerate(zip(rows,examples(group))):
        if r['prompt_tokens']!=LENGTHS[i] or not r['state_reset'] or r.get('cached_tokens',0):
            raise ValueError(f'expected independent {LENGTHS[i]} tokens, got {r["prompt_tokens"]}')
        answer=r['answer'].strip()
        results.append(dict(expected=expected,answer=answer,exact=answer==expected,
                            contains=expected in answer,prefill_s=r['prefill_s']))
    return results

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('group',type=int,choices=POSITIONS)
    p.add_argument('--score',type=Path)
    opt=p.parse_args()
    if opt.score:
        with opt.score.open(encoding='utf-8') as source:
            print(json.dumps(score(opt.group,list(map(json.loads,source))),ensure_ascii=False))
    else:
        for prompt,_ in examples(opt.group):
            print(prompt)
