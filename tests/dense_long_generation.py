"""Long answers near the end of the context. Supply the same --document file."""
STORY=('이 문서에 나오는 비품 창고의 출입 표시를 주인공으로 장편 동화의 첫 장을 써 주세요. '
       '작은 독서실에서 벌어진 사건을 중심으로 등장인물의 행동과 대화를 포함해 '
       '700자 이상으로 길게 쓰세요. 줄거리 설명 없이 본문부터 시작하세요.')
TABLE=('문서에서 제1열부터 제30열까지의 책장 기록을 차례대로 옮겨 주세요. '
       '각 줄에는 열 번호, 도서 수, 빈 공책 수를 쉼표로 구분해 숫자만 출력하세요. '
       '열 이름과 설명은 쓰지 마세요.')
RECALL='비품 창고의 출입 표시가 무엇인가요? 이름만 쓰세요.'


def table_scores(answer):
    """Keep the original literal criterion separate from CSV cell equality."""
    import csv
    expected=[[str(i),str(80+i),str(20+i)] for i in range(1,31)]
    text=answer.strip()
    literal='\n'.join(','.join(row) for row in expected)
    try:
        parsed=list(csv.reader(text.splitlines(),skipinitialspace=True,strict=True))
    except csv.Error:
        parsed=[]
    return dict(table_exact=text==literal,table_csv_match=parsed==expected)


if __name__=='__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--table',action='store_true',help='Repeat the table, then check recall')
    if parser.parse_args().table:
        print(TABLE,TABLE,RECALL,sep='\n')
    else:
        print(STORY,TABLE,STORY,RECALL,sep='\n')
