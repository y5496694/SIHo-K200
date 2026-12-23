"""Independent requests with repeated, edited and unrelated document prefixes."""
from dense_long_prompt import prompt

if __name__ == '__main__':
    story = prompt().replace('표시 이름만 답하세요.', '그 표시를 주인공으로 짧은 이야기를 써 주세요.')
    print(story)
    print(story)
    print(prompt())
    changed = prompt(7).replace('파란새', '초록별')
    print(changed)
    print(changed)
    print(prompt(7))
    print('13+29의 답을 숫자로만 적으세요.')
