"""
대회 점수 함수,내가 평가하기 위해 사용하는 것으로 공모전에 제출 하지 않을 것
"""
import re
from src.normalize import is_hangul_name   # 수정: normalize.py 안의 실제 함수 이름과 맞추기



def top_k_weighted_accuracy(train_id_array,train_name_array,catalog_id_array,top_k_index,_print):
    """0.7 × 한글 정확도 + 0.3 × 영문 정확도로 계산
    입력으로 top n개의 입력을 받는다,top N에 들어가지 못한 vessel_name도 출력한다 
    돌려주는 값: (가중 점수, 한글 정확도, 영문 정확도)"""
    #정확도 평가  정답 마스크 행렬 만들기 
    han=[]
    eng=[]
    left_idx =[]

    for i in range(len(train_id_array)):
        id = train_id_array[i]
        id_array = catalog_id_array[top_k_index[i]]
        flag =False

        for t in train_name_array[i]:
            if is_hangul_name(t):
                flag = True
                break
        if flag:
            han.append(int(id in list(id_array)))
        else:
            eng.append(int(id in list(id_array)))
        if _print:
            if not (id in list(id_array)) :
                left_idx.append(i)
    k_acc = sum(han) / len(han) if han else 0.0
    e_acc = sum(eng) / len(eng) if eng else 0.0

    # 반환값: float (가중 평균 점수)
    ws_acc = k_acc * 0.7 + e_acc * 0.3
    return ws_acc,left_idx
    