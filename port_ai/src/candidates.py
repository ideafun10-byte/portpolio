from rapidfuzz import process, fuzz
import numpy as np
from src import config as cf
"""
모듈 ② 후보군 산출

"""

def extract_top_k1(matrix):
    """무게 유사도에서도 똑같은 패턴을 리팩토링 
    점수 행렬을 받아 행마자 가장 점수가 큰 k개를 뽑아 정렬해 (행수,k)의 매트릭스 반환 
    """
    top_indices = np.argpartition(-matrix,cf.TOP_K,axis =1)[:,:cf.TOP_K] #가장 유사도 큰 40개의 행의 인덱스 뽑기/shape(BATCH_N,40)
    top_scores = np.take_along_axis(matrix, top_indices, axis=1) #각 행마다 top_40의 점수 뽑기

    sort_order = np.argsort(-top_scores,axis =1) #뽑은 인덱스를 점수값이 큰 순서대로 정렬하기
    
    top_indices =  np.take_along_axis(top_indices, sort_order, axis=1)  #인덱스를 점수기준 내림차순
    top_scores = np.take_along_axis(top_scores, sort_order, axis=1) #점수를 점수기준 내림차순

    return top_indices,top_scores

def extract_top_k2(train_df,catalog_df,matrix,start,end):
    """무게 유사도에서도 똑같은 패턴을 리팩토링 
    점수 행렬을 받아 행마자 가장 점수가 큰 k개를 뽑아 정렬해 (행수,k)의 매트릭스 반환 
    """
    gap = cf.GAP
    cat_weight_rows = catalog_df["cat_gross_tonnage"]
    mask_matrix_f = np.tile(cat_weight_rows,(end-start,1))
    print(mask_matrix_f.shape)
    
    
    train_w_rows = np.array(train_df.loc[start:end-1,"international_gross_tonnage"])  
    train_w_rows = train_w_rows.reshape(-1,1)
    mask_matrix = abs(mask_matrix_f - train_w_rows)  <= gap * train_w_rows
    
    
    score_matrix = np.where(~mask_matrix,0,matrix)
    return extract_top_k1(score_matrix)