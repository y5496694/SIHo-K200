"""Fixed independent requests for comparing decode speed and output tokens."""
from dense_long_prompt import prompt

if __name__ == '__main__':
    for _ in range(3):
        print('무지개의 일곱 색을 순서대로 나열하고, 무지개가 생기는 이유를 쉽게 설명해 줘.')
    print('서울에서 부산까지 기차로 가는 짧은 여행을 그린 한국어 시를 두 줄로 써 줘.')
    print('13+29의 답을 숫자로만 적으세요.')
    print(prompt().replace('표시 이름만 답하세요.', '그 표시를 주인공으로 짧은 이야기를 써 주세요.'))
