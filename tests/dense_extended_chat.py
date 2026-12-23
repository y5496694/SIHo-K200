"""Long Korean chat turns followed by a short recall question.

python3 -B tests/dense_extended_chat.py | taskset -c 3 ./k200ctl solo 27b --chat --context 4096 --tokens 768 --json
"""

MESSAGES=(
    '이 대화에서 등대의 이름은 노란별입니다. 그 이름을 기억하세요. '
    '바다에 안개가 짙게 낀 어느 날, 등대에서 낡은 항해 일지를 발견한 두 친구의 모험을 '
    '한국어 동화로 2천 자 이상 써 주세요. 두 사람 사이의 대화와 일지에 남은 단서가 드러나도록 '
    '첫 장면부터 본문만 적으세요.',
    '방금 쓴 동화의 다음 장면부터 자연스럽게 이어가 주세요. 두 친구가 일지의 지도를 따라 '
    '바닷길을 건너고 안개 속에서 오래된 배의 종소리가 들리는 이유를 알아내는 이야기로 '
    '2천 자 이상 써 주세요. 요약을 생략하고 본문만 적으세요.',
    '처음 정한 등대의 이름이 무엇인가요? 이름 세 글자만 답하세요.',
)

if __name__=='__main__':
    print(*MESSAGES,sep='\n')
