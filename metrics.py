import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from utils import accuracy

# 计算一个KT模型的 loss AUC ACC (有可能额外的知识图谱差值损失函数)
class ZPDKTLoss(nn.Module):

    def __init__(self, k1=0.0, k2=0.0):
        super(ZPDKTLoss, self).__init__()
        self.k1 = k1
        self.k2 = k2


    def forward(self, answers, first_actions, final_answers, pred_res, action_res, final_res):
        r"""
        Parameters:
            answers: the real results(0 or 1) of questions answered at the timestamp

        Shape:
            实际预测的时候排除第一步
            answers: [batch_size, seq_len]

        Return:
        """
        # print(pred_answers.shape)
        # print(real_answers.shape)
        
        batch_size = answers.shape[0]
        real_answers = answers[:, 1:]  # timestamp=1 ~ T
        pred_answers = pred_res[:, 1:]
        # real_answers shape: [batch_size, seq_len - 1]
        # Here we can directly use nn.BCELoss, but this loss doesn't have ignore_index function
        answer_mask = torch.ne(real_answers, -1)   # [batch_size, seq_len - 1] 
        pred_one, pred_zero = pred_answers, 1.0 - pred_answers  # [batch_size, seq_len - 1]

        if torch.isnan(pred_answers[answer_mask]).any() or torch.isinf(pred_answers[answer_mask]).any():
            print("Warning: NaN or Inf detected in pred_answers")
            print(pred_answers[answer_mask])
        if (pred_answers[answer_mask] < 0).any() or (pred_answers[answer_mask] > 1).any():
            print(f"Warning: pred_answers out of range: min={pred_answers[answer_mask].min()}, max={pred_answers[answer_mask].max()}")
            print(pred_answers[answer_mask])

        if torch.isnan(real_answers[answer_mask]).any() or torch.isinf(real_answers[answer_mask]).any():
            print("Warning: NaN or Inf detected in real_answers")
            print(real_answers[answer_mask])
        if (real_answers[answer_mask] < 0).any() or (real_answers[answer_mask] > 1).any():
            print(f"Warning: real_answers out of range: min={real_answers[answer_mask].min()}, max={real_answers[answer_mask].max()}")
            print(real_answers[answer_mask])

        # calculate auc and accuracy metrics
        try:
            y_true = real_answers[answer_mask].cpu().detach().numpy()
            y_pred = pred_one[answer_mask].cpu().detach().numpy()
            auc = roc_auc_score(y_true, y_pred)  # may raise ValueError
            output = torch.cat((pred_zero[answer_mask].reshape(-1, 1), pred_one[answer_mask].reshape(-1, 1)), dim=1)
            label = real_answers[answer_mask].reshape(-1, 1)
            acc = accuracy(output, label)
            acc = float(acc.cpu().detach().numpy())
        except ValueError as e:
            auc, acc = -1, -1

        loss_func = nn.BCELoss()  # ignore masked values in real_answers
        # print(pred_answers[answer_mask].shape)
        # print(pred_answers[answer_mask])
        # print(real_answers[answer_mask].shape)
        # print(real_answers[answer_mask])
        """
        condition = (pred_answers[answer_mask] < 0) | (pred_answers[answer_mask] > 1)
        result = condition.any().item()  # 转换为Python布尔值
        print(result)
        condition = (real_answers[answer_mask] < 0) | (real_answers[answer_mask] > 1)
        result = condition.any().item()  # 转换为Python布尔值
        print(result)
        """
        loss = loss_func(pred_answers[answer_mask], real_answers[answer_mask])


        action_mask = torch.ne(first_actions[:, 1:][answer_mask], -1)
        final_answer_mask = torch.ne(final_answers[:, 1:][answer_mask], -1)

        final_answers_false = final_answers.clone()
        final_answers_false = final_answers_false.fill_(0)
        final_answers_false[(final_answers != -1) & (answers == 1)] = 1    # 如果一开始就回答正确，则无论怎样最终正确

        if torch.isnan(action_res[:, 1:][answer_mask][action_mask]).any() or torch.isinf(action_res[:, 1:][answer_mask][action_mask]).any():
            print("Warning: NaN or Inf detected in final_res")
        if (action_res[:, 1:][answer_mask][action_mask] < 0).any() or (action_res[:, 1:][answer_mask][action_mask] > 1).any():
            print(f"Warning: final_res out of range: min={action_res[:, 1:][answer_mask][action_mask].min()}, max={action_res[:, 1:][answer_mask][action_mask].max()}")
        
        if torch.isnan(first_actions[:, 1:][answer_mask][action_mask]).any() or torch.isinf(first_actions[:, 1:][answer_mask][action_mask]).any():
            print("Warning: NaN or Inf detected in first_actions")
        if (first_actions[:, 1:][answer_mask][action_mask] < 0).any() or (first_actions[:, 1:][answer_mask][action_mask] > 1).any():
            print(f"Warning: first_actions out of range: min={first_actions[:, 1:][answer_mask][action_mask].min()}, max={first_actions[:, 1:][answer_mask][action_mask].max()}")
        
        """
        if torch.isnan(action_res).any() or torch.isinf(action_res).any():
            print("Warning: NaN or Inf detected in action_res")
        if (action_res < 0).any() or (action_res > 1).any():
            print(f"Warning: action_res out of range: min={action_res.min()}, max={action_res.max()}")
        
        if torch.isnan(final_res).any() or torch.isinf(final_res).any():
            print("Warning: NaN or Inf detected in final_res")
        if (final_res < 0).any() or (final_res > 1).any():
            print(f"Warning: final_res out of range: min={final_res.min()}, max={final_res.max()}")
        """

        if action_mask.any():
            """
            condition = (action_res[:, 1:][answer_mask][action_mask] < 0) | (action_res[:, 1:][answer_mask][action_mask] > 1)
            result = condition.any().item()  # 转换为Python布尔值
            print(result)
            condition = (first_actions[:, 1:][answer_mask][action_mask] < 0) | (first_actions[:, 1:][answer_mask][action_mask] > 1)
            result = condition.any().item()  # 转换为Python布尔值
            print(result)
            """
            loss_1 = loss_func(action_res[:, 1:][answer_mask][action_mask], 
                               1.0 - first_actions[:, 1:][answer_mask][action_mask])    # 在数据中0表示正常答题，1表示请求提示
        else:
            loss_1 = torch.tensor(0.0, requires_grad=True)

        if final_answer_mask.any():
            """
            condition = (final_res[:, 1:][answer_mask][final_answer_mask] < 0) | (final_res[:, 1:][answer_mask][final_answer_mask] > 1)
            result = condition.any().item()  # 转换为Python布尔值
            print(result)
            condition = (final_answers[:, 1:][answer_mask][final_answer_mask] < 0) | (final_answers[:, 1:][answer_mask][final_answer_mask] > 1)
            result = condition.any().item()  # 转换为Python布尔值
            print(result)
            """

            loss_2 = loss_func(final_res[0][:, 1:][answer_mask][final_answer_mask], 
                               final_answers[:, 1:][answer_mask][final_answer_mask]) + \
                     loss_func(final_res[1][:, 1:][answer_mask][final_answer_mask], 
                               final_answers_false[:, 1:][answer_mask][final_answer_mask])
        else:
            loss_2 = torch.tensor(0.0, requires_grad=True)

        loss += self.k1 * loss_1 + self.k2 * loss_2

        
        return loss, auc, acc

