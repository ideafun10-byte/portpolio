"""
모듈 ② 후보군 산출

q_keys:기록 키 리스트
cat_keys:카탈로그 키 리스트
k:뽑을 갯수 
"""

from rapidfuzz import process, fuzz
import numpy as np
