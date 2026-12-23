"""A long Korean recall, a rejected request, a follow-up, then a clean chat."""
from dense_long_prompt import prompt

if __name__ == '__main__':
    print(prompt(167))
    print('이 문장은 문맥 한도를 넘기기 위한 입력입니다. '*32)
    print('그 표시가 뭐였죠? 이름만 적어 줘.')
    print('/reset')
    print('13+29의 답을 숫자로만 적으세요.')
