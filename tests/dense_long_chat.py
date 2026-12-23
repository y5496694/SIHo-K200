"""Long, stateful Korean conversation, including one rejected input and a reset."""
if __package__:
    from .dense_long_prompt import prompt
else:
    from dense_long_prompt import prompt


def arithmetic():
    for i in range(24):
        a,b=17+(i*13)%50,8+(i*7)%19
        yield f'{a}+{b}의 답을 숫자로만 적으세요.',str(a+b)


def messages():
    yield prompt(101),'파란새'
    yield from arithmetic()
    yield '첫 질문에 나온 비품 창고의 출입 표시 이름만 다시 적으세요.','파란새'
    yield '다음 문장은 길이 검사를 위한 반복입니다. '*128,None
    yield '그 출입 표시의 이름만 다시 적으세요.','파란새'
    yield '/reset',None
    yield '새로 정한 비품 창고의 출입 표시는 노란별입니다. 이 이름만 적으세요.','노란별'
    yield '방금 정한 표시의 이름만 다시 말해 주세요.','노란별'


if __name__=='__main__':
    print(*(text for text,_ in messages()),sep='\n')
