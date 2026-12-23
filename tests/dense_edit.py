"""One edit after a long exact match and a second independent turn."""
def cases():
    line=' '.join(f'{i}번 창구는 {w} 서류를 확인한다.' for i,w in enumerate(
        '수리 출고 예약 구매 예금 분실 대여 반납 점검 접수 외출 복사 등록 판매'.split(),1))
    yield '원문에서 단어 "분실"을 "보관"으로 한 번만 바꾸고 나머지 모든 글자는 그대로 출력하세요. 설명 없이 한 줄로만 답하세요. 원문: '+line,line.replace('분실','보관')
    data=';'.join(f'{i},R-{i*17:03d},E{i%3},{i*2+21}' for i in range(1,16))
    yield '다음 자료에서 R-119만 R-900으로 바꾸세요. 나머지는 그대로 복사하세요. 줄바꿈이나 코드 블록, 설명 없이 데이터만 출력하세요. '+data,data.replace('R-119','R-900')
    yield '13+29의 답을 숫자로만 적으세요.','42'

if __name__=='__main__':
    for q,_ in cases():
        print(q)
