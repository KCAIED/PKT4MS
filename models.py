# coding: utf-8
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.autograd import Variable
from layers import PosLinear
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_dense_adj


class ZPDKT(nn.Module):

    def __init__(self, concept_num, max_concept, hidden_dim, graph, head, difficulty_level,
                 overlap, overlap_num, interval, interval_num, attempt_count, hint_count, dropout=0.2, bias=True, has_cuda=False):
        super(ZPDKT, self).__init__()
        self.concept_num = concept_num
        self.max_concept = max_concept    # 单个习题包含的最多知识点
        self.hidden_dim = hidden_dim

        self.difficulty_level = difficulty_level    # 难度等级
        self.overlap = overlap    # 做题时长基准值
        self.overlap_num = overlap_num    # 做题时长种类数量
        self.interval = interval  # 间隔时长基准值
        self.interval_num = interval_num  # 间隔时长种类数量
        self.attempt_count = attempt_count    # 最多尝试次数
        self.hint_count = hint_count    # 最多请求提示次数

        self.dropout = dropout
        self.bias = bias
        self.has_cuda = has_cuda
        self.head = head

        # 直接进行知识表征
        self.concept = nn.Embedding(self.concept_num+1, self.hidden_dim)
        """
        self.graph = torch.from_numpy(graph).long()    # 符合PyG形式的数据（主要就是edge_index）
        self.conv1 = GATConv(self.concept_num+1, self.hidden_dim, heads=self.head, 
                             concat=True, dropout=self.dropout)
        self.conv2 = GATConv(self.hidden_dim * self.head, self.hidden_dim, heads=self.head, 
                             concat=False, dropout=self.dropout)
        """
        # 难度等级
        self.difficulty = nn.Embedding(self.difficulty_level+1, self.hidden_dim)
        # 回答向量
        self.answer = nn.Embedding(2+1, self.hidden_dim)
        # 单次提示支架向量
        self.hint_r = nn.Parameter(torch.randn(self.hidden_dim))
        # 尝试次数向量
        self.attempt = nn.Embedding(self.attempt_count+1, self.hidden_dim)
        # 请求提示次数向量
        self.hint = nn.Embedding(self.hint_count+1, self.hidden_dim)
        # 持续时间表示向量
        self.overlap_emb = nn.Embedding(self.overlap_num+1, self.hidden_dim)
        # 间隔时间表示向量
        self.interval_emb = nn.Embedding(self.interval_num+1, self.hidden_dim)
        
        # 1-鉴于上一次的各隐向量遗忘门（相比遗忘曲线）
        self.fg_gate = nn.Linear(self.hidden_dim*2, self.hidden_dim, bias=self.bias)
        # 2-提取与当前习题知识点相关的认知状态
        self.re = PosLinear(self.hidden_dim*3, self.hidden_dim, bias=self.bias)
        # 2.1-决定首次行为是否开始
        self.fc0 = PosLinear(self.hidden_dim, 1, bias=self.bias)

        # 3-基于知识点、难度等级、答题结果、用时、答题次数、当前知识状态可能形成的学习收获（可以是强化/迷思）
        self.lg = nn.Linear(self.hidden_dim * 7, self.hidden_dim, bias=self.bias)
        # 3-1 学习收获的门控（基于当前认知状态+支架向量辅助+学习收获 可以是强化/迷思）
        self.lg_gate = nn.Linear(self.hidden_dim * 7, self.hidden_dim, bias=self.bias)

        # 基于认知状态预测答题结果（含各环节）
        self.fc1 = PosLinear(self.hidden_dim, 1, bias=self.bias)
        # 知识状态状态导出

        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        


    def forward(self, features, difficultys, answers, first_actions, final_answers, 
                attempt_counts, hint_counts, all_times, iterations, ht=None):
        r"""
        Shape:
            features: [batch_size, seq_len, max_concept]
            difficultys: [batch_size, seq_len]
            answers: [batch_size, seq_len]
            ht: [batch_size, hidden_dim]
            pred_res: [batch_size, seq_len - 1]
        Return:
            pred_res: the correct probability of questions answered at the next timestamp
        """

        batch_size, seq_len = answers.shape

        
        # 对每一组数据，通常情况下需要进行状态初始化
        if ht == None:
            ht = Variable(torch.zeros((batch_size, self.hidden_dim), device=answers.device))

        action_list = []  # 获得完整预测序列（首次行为）
        pred_list = []    # 获得完整预测序列（首次答题）
        res_true_list = []
        res_false_list = []
        # 先获取基于图的知识点表示
        """
        edge_index = self.graph.to(answers.device)
        # input the graph data
        X = torch.arange(start=0, end=self.concept_num+1, step=1).long().to(answers.device)
        X = F.one_hot(X, self.concept_num+1).float()
        X = self.conv1(X, edge_index)    
        # [concept_num+1, head*hidden_dim]
        X = F.relu(X)
        X = self.conv2(X, edge_index)
        X = self.tanh(X)
        # [concept_num+1, hidden_dim]
        """
        for i in range(seq_len):
            # print(i)
            
            ft = features[:, i]  # [batch_size, max_concept]
            dt = difficultys[:, i]  # [batch_size]
            at = answers[:, i]  # [batch_size]
            fct = first_actions[:, i]  # [batch_size]
            fat = final_answers[:, i]  # [batch_size]
            fact = attempt_counts[:, i]  # [batch_size]
            hit = hint_counts[:, i]  # [batch_size]
            tt = all_times[:, i]  # [batch_size]
            it = iterations[:, i]  # [batch_size]
            
            r1, r2, r3_true, r3_false = fct.clone(), at.clone(), fat.clone(), fat.clone()

            qt_mask = torch.ne(at, -1)   # [batch_size], next_dt != -1
            ft_mask = torch.ne(ft[qt_mask], self.concept_num)    # [mask_num, max_concept]
            mask_num, _ = ft_mask.shape
            
            # Step-1 相比上一步的遗忘
            # 理论的遗忘值   [mask_num, hidden_dim]
            ht_forget_gate = torch.concat((ht[qt_mask], self.interval_emb((it[qt_mask] / self.interval).long())), dim=-1)
            ht_forget_gate = self.sigmoid(self.fg_gate(ht_forget_gate))
            # 遗忘门控（基于当前的知识状态）   [mask_num, hidden_dim]
            tmp_ht = (1.0-ht_forget_gate) * ht[qt_mask]    # [mask_num, hidden_dim]
            
            # Step-2 对当前知识点提取到的认知状态
            # 获取当前习题难度表征
            hdt = self.difficulty(dt[qt_mask])
            # 获取当前知识点向量（取平均）
            xt = self.concept(ft[qt_mask])    # [mask_num, max_concept, hidden_dim]
            ft_mask = ft_mask.unsqueeze(-1).repeat(1,1,self.hidden_dim)    # [mask_num, max_concept, hidden_dim]
            xt = torch.where(ft_mask, xt, torch.nan).nanmean(dim=1)    # [mask_num, hidden_dim]
            # 学生当前状态与知识点相互提取
            rt = torch.concat((tmp_ht, xt, hdt), dim=-1)       # [mask_num, hidden_dim*3]
            gt = self.re(rt)
            rt = self.tanh(gt)    # 当前学生的认知状态    # [mask_num, hidden_dim]

            # 相关预测
            # Step-3.1 基于初始的认知状态，首次行为是否打算做题或直接请求提示
            res_1 = self.sigmoid(self.fc0(rt))[:,0]    # [mask_num]
            # Step-3.2 基于初始的认知状态，是否能够做对该题
            res_2 = self.sigmoid(self.fc1(rt))[:,0]    # [mask_num]
            # Step-3.3 如果结合支架帮助，能否最终正确回答习题
            assist_true = hit[qt_mask].unsqueeze(-1).repeat(1,self.hidden_dim) * self.hint_r.repeat(mask_num, 1)
            extra_rt_true = self.tanh(gt + torch.abs(assist_true)) # [mask_num, hidden_dim]
            res_3_true = self.sigmoid(self.fc1(extra_rt_true))[:,0]    # [mask_num]

            assist_false = torch.clamp((hit[qt_mask].unsqueeze(-1).repeat(1,self.hidden_dim) - 1.0), min=0.0) * self.hint_r.repeat(mask_num, 1)
            extra_rt_false = self.tanh(gt + torch.abs(assist_false)) # [mask_num, hidden_dim]
            res_3_false = self.sigmoid(self.fc1(extra_rt_false))[:,0]    # [mask_num]
            
            # Step-4 学习习得情况
            at_emb = self.answer(at[qt_mask].long())    # [mask_num, hidden_dim]
            fact_emb = self.attempt(fact[qt_mask].long())    # [mask_num, hidden_dim]
            hit_emb = self.hint(hit[qt_mask].long())    # [mask_num, hidden_dim]
            lg = torch.concat((xt, hdt, at_emb, fact_emb, hit_emb, tmp_ht, 
                               self.overlap_emb((tt[qt_mask] / self.overlap).long())), dim=-1)    # [mask_num, hidden_dim*7]
            # [mask_num, hidden_dim]
            origin_lg = self.tanh(self.lg(lg))
            lg_gate = self.sigmoid(self.lg_gate(lg))    # [mask_num, hidden_dim]
            tmp_ht = tmp_ht + lg_gate * origin_lg    # [mask_num, hidden_dim]

            
            # 最终更新学生个人状态
            ht[qt_mask] = tmp_ht
            
            # 获取三套预测结果
            r1[qt_mask] = res_1
            r2[qt_mask] = res_2
            r3_true[qt_mask] = res_3_true
            r3_false[qt_mask] = res_3_false
            res_true_list.append(r3_true)
            res_false_list.append(r3_false)
            action_list.append(r1)
            pred_list.append(r2)


        if len(pred_list) > 1:
            # 实际使用时需排除第一项（因为没确定过知识状态）
            action_res = torch.stack(action_list, dim=1)  # [batch_size, seq_len]
            pred_res = torch.stack(pred_list, dim=1)  # [batch_size, seq_len]
            final_res_true = torch.stack(res_true_list, dim=1)  # [batch_size, seq_len]
            final_res_false = torch.stack(res_false_list, dim=1)  # [batch_size, seq_len]
            final_res = torch.stack((final_res_true, final_res_false), dim=0)
        else:
            action_res = None
            pred_res = None
            final_res = None
        
        # state_res = torch.stack(res_list, dim=1)    # [batch_size, seq_len, hidden_dim]
        
        return pred_res, action_res, final_res

