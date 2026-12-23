"""Greedy copy, light editing and free generation tasks for 27B draft validation."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

def cases():
    events=['예약','반납','대여','점검','출고','정리','입고']
    colors=['연두','자주','검정','하양','은색']
    ko=' '.join(f'{i}번 창구는 {colors[i%5]} 표지의 {events[i%7]} 자료를 확인한다.' for i in range(1,16))
    yield 'korean','다음 문장을 한 글자도 바꾸지 말고 그대로 다시 써 주세요. 설명이나 인용 부호를 추가하지 마세요. 원문: '+ko,ko
    records=';'.join(f'{i},R-{i*17:03d},{events[i%7]},{i*2+21}' for i in range(1,22))
    yield 'csv','다음 세미콜론 구분 데이터를 정확히 복사하세요. 줄바꿈, 코드 블록, 설명 없이 데이터만 출력하세요: '+records,records
    xml=''.join(f'<entry id="{i}" qty="{3*i+71}" tag="E{i%6}"/>' for i in range(1,18))
    yield 'xml','입력 XML에서 tag 속성 이름만 label로 바꾸세요. 값과 나머지 글자는 그대로 두세요. 코드 블록이나 설명 없이 한 줄로만 답하세요. '+xml,xml.replace('tag=','label=')
    commands=' '.join(f'assert read_value({i}) == {i**2};' for i in range(4,29))
    yield 'code','다음 코드를 그대로 다시 출력하세요. 줄바꿈이나 설명, 마크다운 없는 한 줄 그대로 출력하세요. '+commands,commands
    data=[dict(index=i,code=f'M{i:03d}',count=i*7+6)for i in range(1,17)]
    doc=json.dumps(data,separators=(',',':'))
    yield 'json','다음 JSON 배열을 그대로 복사하세요. 공백을 추가하지 말고 설명이나 마크다운 없이 배열만 출력하세요. '+doc,doc
    yield 'arithmetic','13+29의 답을 숫자로만 적으세요.','42'
    yield 'free','기차역에서 잃어버린 수첩을 찾는 두 친구 이야기를 300자 이상으로 한국어로 쓰세요. 본문만 출력하세요.',None
    yield 'table','1부터 30까지 각 숫자와 제곱, 세제곱을 한 줄에 하나씩 CSV로 출력하세요. 머리글이나 설명은 쓰지 마세요.','\n'.join(f'{i},{i*i},{i**3}' for i in range(1,31))


def score(key,answer,expected):
    if expected is None:
        return None,None
    out=answer.strip()
    exact=out==expected
    logical=exact
    if key=='json':
        try:
            logical=json.loads(out)==json.loads(expected)
        except ValueError:
            pass
    if key=='table':
        logical=list(csv.reader(out.splitlines(),skipinitialspace=True))==list(csv.reader(expected.splitlines()))
    return exact,logical


def report(path):
    with path.open(encoding='utf-8') as source:
        rows=[json.loads(line) for line in source if line.strip()]
    tests=list(cases())
    if len(rows)!=len(tests):
        raise ValueError('missing cases')
    for r,(key,_,expected) in zip(rows,tests):
        exact,ok=score(key,r['answer'],expected)
        yield dict(key=key,exact=exact,correct=ok,output=r['output_tokens'],
                   decode_s=r['post_first_s'],tps=r['post_first_tps'],first_s=r['prefill_s'],
                   proposed=r.get('lookup_proposed',0),hits=r.get('lookup_accepted',0),
                   verify=r['verify_calls'],drafts=r['draft_steps'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--results',type=Path,nargs='+')
    args=p.parse_args()
    if args.results:
        for path in args.results:
            print(json.dumps(dict(test=path.name,rows=list(report(path)))))
    else:
        for _,q,_ in cases():
            assert '\n' not in q
            print(q)
