"""Repeat a long Korean recall and continue generation at a long position."""
from dense_long_prompt import prompt

if __name__=='__main__':
    for _ in range(2):
        print(prompt(80))
    print(prompt(80).replace('표시 이름만 답하세요.', '그 표시를 주인공으로 짧은 이야기를 써 주세요.'))
    print('13+29의 답을 숫자로만 적으세요.')
