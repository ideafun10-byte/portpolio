"""
모듈 ① 정규화 + 한글 발음 키
"""

from os import name
import unicodedata
import re
from hangulpy import Romanizer

    
#제 → (삭제), 호 → (삭제),NO ->(삭제)
_VESSEL_WORD_MAP = {
    # 1. 알파벳 약어(Abbreviation) 한글 독음
    "케이엠티씨": "KMTC",
    "에스에이치": "SH",
    "디에이티": "DAT",
    "에스브이": "SV",
    "제트와이": "ZY",
    "씨와이": "CY",
    "와이씨": "YC",
    "시앤시": "CC",
    "씨에스": "CS",
    "엠에스": "MS",
    "지알": "GR",
    "에스": "S",

    # 2. 숫자 / 접두사 / 접미사
    "투": "2",
    "no": "",
    "ho": ""}


#이름을 정규화 후 리스트로 반환
def normalize_name(value: object) -> list[str]:
    if not isinstance(value, str):          # 문자열이 아니면(빈 칸 NaN 등) 빈 문자열
        return []
    value = re.sub(r"호$", "", value.strip())
    value = re.sub(r"제(?=\d+)", "", value)
    value1 = unicodedata.normalize("NFKC", value).lower()   # 글자 통일 + 대문자
    value2 = "".join(ch for ch in value1 if ch.isalnum() or ch == " ")  # 글자·숫자,공백만 남기고 이어붙이기
    value_list = [i.strip() for i in re.findall(r"\d+|[a-z]+|[가-힣]+",value2)]

    for i in range(len(value_list)-1,-1,-1 ): #역순으로 삭제 
        if (value_list[i] in _VESSEL_WORD_MAP):
            if _VESSEL_WORD_MAP.get(value_list[i]) is "":
                del value_list[i]
            else:
                value_list[i] = _VESSEL_WORD_MAP.get(value_list[i]) #preprocess_word에 속하는 리스트 원소는 삭제하기 

    for i,v in enumerate(value_list):
        if is_hangul_name(v):
            value_list[i] = ko_phon(v)
        else:
            value_list[i] = eng_phon(v)
    return value_list




_ROMANIZER =  Romanizer("revised", mode="general")  # 현행 표기



def _fold(s) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("'", "").replace("’", "") 
    for a, b in _FOLD:
        s = s.replace(a, b)
    return s


#한글 표기와 영문 철자 사이에서 일관되게 대응되지 않는 소리 구분 삭제
_FOLD = (("eo", "o"), ("eu", "u"), ("ch", "c"), ("j", "c"),
         ("g", "k"), ("d", "t"), ("b", "p"))

#한국 단어를 로마자 발음 표기로 바꾸며,정규화를 진행한 단어만 들어온다 (리스트가 들어오지 않는다)
def ko_phon(word) -> str :
    return _fold(_ROMANIZER.romanize(word).replace("eu", ""))



#영어 단어를 로마자 발음 표기로 바꾸며,정규화를 진행한 단어만 들어온다 
def eng_phon(word) -> str:
    return _fold(word)


def is_hangul_name(value: object) -> bool:
    """vessel_name이 한글인지 영어인지 확인하기 """
    return isinstance(value, str) and any("가" <= char <= "힣" for char in value)

def normalize_nums_to_str(text):
    nums = re.findall(r"\d+", text)
    if not nums:
        return ""  # 누락 표시
    # 앞자리 0 제거(int) -> 정렬(sorted) -> '_'로 연결
    # 예: ['02', '10'] -> ['2', '10'] -> "2_10"
    unique_sorted = sorted(set(str(int(n)) for n in nums))
    return "_".join(unique_sorted)

if __name__ == "__main__":
    print(normalize_name("제 7 하나"))
    print(normalize_name("NO.7 HANA"))
    print(normalize_name("제2 오션파이오니어"))
    