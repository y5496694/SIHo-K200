"""Independent Korean long-form tasks, with no prefix cache across requests."""
from argparse import ArgumentParser

# Each level uses the same eight tasks. Vary the subject and label for each
# record so replies cannot be carried over by the interactive worker.
COUNTS=(20,80,160)
SUBJECTS=('작은 도서관','산책로 안내소','마을 회관','숲속 학교','동네 정원','산악 박물관','과학 체험관','어린이 극장')
LABELS=('모래시계','푸른달','유리병','등대','초록나무','단풍잎','우산','노란별')
TASKS=(
    '자료를 처음 접하는 독자에게 관찰 내용을 자세히 소개하는 소식지를 작성하세요. 주요 지점과 방문객 수의 변화를 예로 드세요.',
    '각 기록에 들어간 날짜와 방문객 수를 읽는 파이썬 함수를 작성하세요. 누락값 처리와 단위 테스트를 포함하세요.',
    '자료에 등장하는 기념품을 단서로 삼아 비밀을 찾아가는 두 친구의 모험을 대화가 포함된 동화로 써 주세요.',
    '기록의 처음 열흘을 날짜 순서대로 CSV로 바꾸세요. 날짜,방문객,기념품수 세 열을 헤더와 함께 적고 이어서 두 수치의 의미를 자세히 설명하세요.',
    '기록 담당자를 위한 데이터 품질 점검표를 만들어 주세요. 잘못된 수치를 발견했을 때의 절차와 사례를 함께 적으세요.',
    '해당 장소를 소개하는 한국어 여행 에세이를 써 주세요. 기념품 이름을 첫 문단에 넣고 계절의 변화를 담으세요.',
    '자료에서 숫자를 어떻게 시각화하면 좋을지 세 가지 방식을 설명하고 각 방식의 장점과 한계를 비교하세요.',
    '지역 주민들에게 공개하는 월간 운영 회의의 발표 대본을 자연스러운 한국어로 작성하세요. 마지막에 예상 질문과 답변도 넣으세요.',
)

def prompts(level):
    n=COUNTS[level]
    for i,task in enumerate(TASKS):
        site=SUBJECTS[(i+level)%len(SUBJECTS)]
        prize=LABELS[(i*3+level)%len(LABELS)]
        lines=[f'{site} 운영 일지입니다. 올해의 기념품 이름은 {prize}입니다.']
        for day in range(1,n+1):
            visitors=87+(15*day+i*29+level*47)%203
            issued=12+(7*day+i*13+level*5)%64
            lines.append(f'{day}일에는 방문객 {visitors}명이 와서 기념품 {issued}개를 받았습니다.')
        lines.append(task+' 설명은 생략하지 말고 충분한 분량으로 써 주세요.')
        yield ' '.join(lines)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('level',type=int,choices=range(len(COUNTS)))
    print(*prompts(cli.parse_args().level),sep='\n')
