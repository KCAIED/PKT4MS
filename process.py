import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from utils import generate_relation, generate_graph

class KTDataset(Dataset):
    def __init__(self, students, features, answers, difficulty, first_actions, final_answers, 
                 attempt_counts, hint_counts, all_times, iterations):
        super(KTDataset, self).__init__()
        self.students = students              # 记录学生ID
        self.features = features              # 所包含的知识点
        self.answers = answers                # 回答结果
        self.difficulty = difficulty          # 难度等级
        self.first_actions = first_actions    # 首次行为
        self.final_answers = final_answers    # 最终回答结果
        self.attempt_counts = attempt_counts  # 尝试答题次数
        self.hint_counts = hint_counts        # 请求提示次数
        self.all_times = all_times            # 花费时间
        self.iterations = iterations          # 间隔上一次时间

    def __getitem__(self, index):
        return self.students[index], self.features[index], self.answers[index], self.difficulty[index],\
            self.first_actions[index], self.final_answers[index], self.attempt_counts[index], self.hint_counts[index], \
            self.all_times[index], self.iterations[index]

    def __len__(self):
        return len(self.answers)


def pad_collate(batch):
    (students, features, answers, difficultys, first_actions, final_answers, attempt_counts, hint_counts, all_times, iterations) = zip(*batch)
    students = [torch.LongTensor(stu) for stu in students]
    features = [torch.LongTensor(feat) for feat in features]
    answers = [torch.FloatTensor(ans) for ans in answers]
    # difficulty 可能为分档整数或样本不足时的 difficulty_level/2（浮点），统一用 FloatTensor
    difficultys = [torch.LongTensor(diff) for diff in difficultys]
    first_actions = [torch.FloatTensor(first_ac) for first_ac in first_actions]
    final_answers = [torch.FloatTensor(final_ans) for final_ans in final_answers]
    attempt_counts = [torch.LongTensor(at) for at in attempt_counts]
    hint_counts = [torch.LongTensor(ht) for ht in hint_counts]
    all_times = [torch.FloatTensor(alt) for alt in all_times]
    iterations = [torch.FloatTensor(it) for it in iterations]

    student_pad = pad_sequence(students, batch_first=True, padding_value=-1)
    feature_pad = pad_sequence(features, batch_first=True, padding_value=-1)
    answer_pad = pad_sequence(answers, batch_first=True, padding_value=-1)
    difficulty_pad = pad_sequence(difficultys, batch_first=True, padding_value=-1)
    first_action_pad = pad_sequence(first_actions, batch_first=True, padding_value=-1)
    final_answer_pad = pad_sequence(final_answers, batch_first=True, padding_value=-1)
    attempt_count_pad = pad_sequence(attempt_counts, batch_first=True, padding_value=-1)
    hint_count_pad = pad_sequence(hint_counts, batch_first=True, padding_value=-1)
    all_time_pad = pad_sequence(all_times, batch_first=True, padding_value=-1)
    iteration_pad = pad_sequence(iterations, batch_first=True, padding_value=-1)

    return student_pad, feature_pad, answer_pad, difficulty_pad, first_action_pad, final_answer_pad, attempt_count_pad, hint_count_pad, \
        all_time_pad, iteration_pad

"""
# 加一个对多知识点进行分解处理的函数
def split_concept(row):
    concept_id = row['concept_id'].split('&')
    for i in range(0,len(concept_id)):
        concept_id[i] = int(concept_id[i])
    

    order_id = [row['order_id']] * len(concept_id)
    student_id = [row['student_id']] * len(concept_id)
    exercise_id = [row['exercise_id']] * len(concept_id)
    difficulty = [row['difficulty']] * len(concept_id)
    time = [row['time']] * len(concept_id)
    time_diff = [row['time_diff']] + [0.0] * (len(concept_id)-1)
    correct = [row['correct']] * len(concept_id)

    return pd.DataFrame({'order_id': order_id, 
                         'student_id': student_id,
                         'exercise_id': exercise_id, 
                         'concept_id': concept_id,
                         'difficulty': difficulty, 
                         'time': time,
                         'time_diff': time_diff, 
                         'correct': correct})
"""

def my_load_dataset(file_path, batch_size, theta, train_ratio=0.8, val_ratio=0.2, difficulty_level=50,
                    shuffle=True, use_cuda=True, device='cpu'):
    r"""
    Parameters:
        file_path: input file path of knowledge tracing data
        exercise_file_path: input file path of exercise data
        theta: How to generate graph
        batch_size: the size of a student batch
        shuffle: whether to shuffle the dataset or not
        use_cuda: whether to use GPU to accelerate training speed
        difficulty_level: 将全表每题正确率所在 [0,1] 区间均分为该档数，得到难度整数档 [0, difficulty_level)；
            全表答题次数少于 5 的题目难度记为 difficulty_level/2。
    Return:
        concept_num: the number of all concepts(or questions)
        train_data_loader: data loader of the training dataset
        valid_data_loader: data loader of the validation dataset
        test_data_loader: data loader of the test dataset
    """
    # 创建MinMaxScaler对象
    dataset_file_path = 'data.csv'
    graph_file_path = 'edge_index.npy'
    whole_file_path = os.path.join('data', file_path)
    dataset_path = os.path.join(whole_file_path, dataset_file_path)
    graph_path = os.path.join(whole_file_path, graph_file_path)
    df = pd.read_csv(dataset_path)
    record_num = df.shape[0]
    print('record_num: ', record_num)

    df['score'] = df['score'].astype(int)

    # 难度：在剔除短序列学生之前，基于全表 question_id 统计每题正确率（score 均值），
    # 将 [0,1] 均分为 difficulty_level 档得到 [0, difficulty_level) 的整数档；答题总次数 <5 的题固定为 difficulty_level/2。
    _agg = df.groupby('question_id')['score'].agg(['count', 'mean'])
    qid_to_difficulty = {}
    for qid, row in _agg.iterrows():
        cnt = int(row['count'])
        mean_score = float(row['mean'])
        if cnt < 5:
            qid_to_difficulty[qid] = difficulty_level // 2
        else:
            qid_to_difficulty[qid] = float(min(int(mean_score * difficulty_level), difficulty_level - 1))
    _default_diff = difficulty_level // 2
    
    # 分不同的数据源进行处理
    if file_path == "ASSIST09":
        concept_num = 123
        max_concept = 4
        max_attempt_count = 20
        max_hint_count = 7
        base_all_time = 60*1000    # 以分钟计，最大值 3*60*60*1000
        all_time_num = 3*60
        base_iteration = 10000        #以10000计 最大值 3500000
        iteration_num = 350
    elif file_path == "ASSIST12":
        concept_num = 265
        max_concept = 1
        max_attempt_count = 20
        max_hint_count = 10
        base_all_time = 60*1000    # 以分钟计，最大值 3*60*60*1000
        all_time_num = 3*60
        base_iteration = 60*60*1000    # 以小时计，最大值14*24*60*60*1000
        iteration_num = 14*24
    elif file_path == "ASSIST17":
        concept_num = 102
        max_concept = 3
        max_attempt_count = 20
        max_hint_count = 24
        base_all_time = 60*1000    # 以分钟计，最大值 3*60*60*1000
        all_time_num = 3*60
        base_iteration = 60*60*1000    # 以小时计，最大值14*24*60*60*1000
        iteration_num = 14*24
    elif file_path == "Algebra05":
        concept_num = 107
        max_concept = 4
        max_attempt_count = 20
        max_hint_count = 24
        base_all_time = 60*1000    # 以分钟计，最大值 3*60*60*1000
        all_time_num = 3*60
        base_iteration = 60*60*1000    # 以小时计，最大值14*24*60*60*1000
        iteration_num = 14*24


    # Data Process
    # df.drop(df[df['concept_id'] == '#N/A'].index)
    df = df.groupby('student_id').filter(lambda q: len(q) > 1).copy()    # 只取长度大于1（这样用KT才有意义）

    # 按需构建图信息
    if os.path.exists(graph_path):
        edge_index = np.load(graph_path)
    else:
        # 图结构数据不存在时才构建（节省时间，先只构建前驱后继）
        _, P = generate_relation(df, theta, concept_num)
        edge_index, _ = generate_graph(P)
        np.save(graph_path, edge_index)


    student_list = []
    feature_list = []
    answer_list = []
    difficulty_list = []
    first_action_list = []
    final_answer_list = []
    attempt_count_list = []
    hint_count_list = []
    all_time_list = []
    iteration_list = []
    seq_len_list = []

    def get_data(series):
        student_list.append(series['student_id'].tolist())
        # concept_id 有一个特殊填充机制
        processed_concepts = []
        for tup in series['concept_id']:
            # 将元组转换为列表
            lst = list(eval(tup))
            # 填充列表到max_concept长度
            padded = lst + [concept_num] * (max_concept - len(lst))
            # print(padded)
            processed_concepts.append(padded)
        feature_list.append(processed_concepts)
        answer_list.append(series['score'].astype('float').tolist())
        # 与每条学习记录对齐的习题难度（由全局 question_id 正确率分档得到）
        difficulty_list.append(
            [qid_to_difficulty.get(q, _default_diff) for q in series['question_id'].tolist()]
        )
        first_action_list.append(series['first_action'].tolist())
        final_answer_list.append(series['final_answer'].tolist())
        attempt_count_list.append(series['attempt_count'].tolist())
        hint_count_list.append(series['hint_count'].tolist())
        all_time_list.append(series['all_time'].tolist())
        iteration_list.append(series['iteration'].tolist())
        seq_len_list.append(series['score'].shape[0])


    df.groupby('student_id').apply(get_data)
    max_seq_len = np.max(seq_len_list)
    mean_seq_len = np.mean(seq_len_list)
    print('max_seq_len: ', max_seq_len)
    print('mean_seq_len: ', mean_seq_len)
    
    student_num = len(seq_len_list)
    print('student num: ', student_num)
    
    # 确定是从0开始编码，因此取最大值+1即可
    # exercise_num = df['question_id'].max() + 1
    # print('exercise_num: ', exercise_num)
    print('concept_num: ', concept_num)
    #print(df.head())
    # print('feature_dim:', feature_dim, 'res_len*question_dim:', res_len*question_dim)
    # assert feature_dim == res_len * question_dim
    
    #print(len(student_list), len(student_list[0]))
    #print(len(question_list), len(question_list[0]))
    data_size = len(seq_len_list)

    # print(len(feature_list))
    # print(len(feature_list[0]))
    
    kt_dataset = KTDataset(student_list, feature_list, answer_list, difficulty_list, first_action_list, final_answer_list,
                           attempt_count_list, hint_count_list, all_time_list, iteration_list)
    train_size = int(train_ratio * data_size)
    val_size = data_size - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(kt_dataset, [train_size, val_size])
    print('train_size: ', train_size, 'val_size: ', val_size)

    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)
    valid_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate)
    test_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate)

    return student_num, concept_num, max_concept, max_attempt_count, max_hint_count, \
        base_all_time, all_time_num, base_iteration, iteration_num, \
            train_data_loader, valid_data_loader, test_data_loader, edge_index
