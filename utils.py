import itertools
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable
import scipy.sparse as sp

# Calculate accuracy of prediction result and its corresponding label
# output: tensor, labels: tensor
def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels.reshape(-1)).double()
    correct = correct.sum()
    return correct / len(labels)

def generate_relation(df, theta, n):
    """通过描述性统计（确保从0开始计数），根据阈值获得前驱后继图、相似图"""
    
    records = dict()
    for index, row in df.iterrows():
        student_id = row["student_id"]
        if student_id not in records.keys():
            records[student_id] = [[0]*n for t in range(0, 2)]  # incorrect/correct
        score = row["score"]
        concept_ids = eval(row["concept_id"])
        for concept in concept_ids:
            records[student_id][score][concept] += 1

    sim_up, sim_down, pre_up, pre_down = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for student_id in records.keys():
        for i in range(0,n):
            for j in range(0,n):
                if i == j:
                    continue
                s00 = records[student_id][0][i] * records[student_id][0][j]
                s01 = records[student_id][0][i] * records[student_id][1][j]
                s10 = records[student_id][1][i] * records[student_id][0][j]
                s11 = records[student_id][1][i] * records[student_id][1][j]
                
                sim_up[i,j] += (s00 + s11)
                sim_down[i,j] += (s00 + s01 + s10 + s11)
                pre_up[i,j] += (s10)
                pre_down[i,j] += (s01 + s10)
    
    sim_down[sim_down <= 0.0] = 1.0
    pre_down[pre_down <= 0.0] = 1.0

    sim = sim_up / sim_down
    pre = pre_up / pre_down
    S = np.where(sim < theta, 0.0, 1.0).astype(int)
    P = np.where(pre < theta, 0.0, 1.0).astype(int)

    return S, P

def generate_graph(X,value=0):
    """基于邻接矩阵生成符合PyG要求的数据结构"""
    """X numpy模式"""
    
    n = X.shape[0]
    A = X.tolist()
    edge_index = [[],[]]
    for i in range(0,n):
        for j in range(0,n):
            if A[i][j] == 1:
                edge_index[0].append(i)
                edge_index[1].append(j)

    
    edge_index = np.array(edge_index)

    edge_type = [value] * edge_index.shape[1]
    edge_type = np.array(edge_type)

    return edge_index, edge_type
