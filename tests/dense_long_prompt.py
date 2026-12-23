"""A deterministic retrieval prompt longer than the previous 512-token context."""
def prompt(rows_count=28):
    header = '비품 창고의 출입 표시는 파란새입니다. 다음은 독서실에 관한 별도 기록입니다. '
    rows = [f'제{i}열 책장에는 도서 {80+i}권과 빈 공책 {20+i}권이 있습니다. ' for i in range(1, rows_count+1)]
    return header+''.join(rows)+'위에서 비품 창고의 출입 표시는 무엇인가요? 표시 이름만 답하세요.'


if __name__=='__main__':
    print(prompt())
