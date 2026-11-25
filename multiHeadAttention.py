import torch
import torch.nn.functional as F

torch.manual_seed(0)

batch   = 1
seq_len = 4
d_model = 8
head    = 2
d_k     = d_model // head          
# 多头注意力机制

x = torch.randn(batch, seq_len, d_model)     # (1, 4, 8)
# 先投影，再切分
W_q = torch.randn(d_model, d_model)   # (8,8) ← 注意不是 (8,4)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)
W_o = torch.randn(d_model, d_model)   # 输出融合矩阵（单头没有它）
# 投影 + 切分
Q = torch.matmul(x, W_q).view(batch, seq_len, head, d_k)  # (1, 4, 2, 4)
K = torch.matmul(x, W_k).view(batch, seq_len, head, d_k)  # (1, 4, 2, 4)
V = torch.matmul(x, W_v).view(batch, seq_len, head, d_k)  # (1, 4, 2, 4)
Q = Q.transpose(1, 2)  # (1, 2, 4, 4)
K = K.transpose(1, 2)  # (1, 2, 4, 4)
V = V.transpose(1, 2)  # (1, 2, 4, 4)

# 计算注意力分数
scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)  # (1, 2, 4, 4)

mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
mask = mask.unsqueeze(0).unsqueeze(0)   # (1, 1, 4, 4)
scores = scores.masked_fill(mask, float('-inf'))
# 计算注意力权重
attention_weights = F.softmax(scores, dim=-1)  # (1, 2, 4, 4)

# 拼接 + 融合
output = torch.matmul(attention_weights, V)    # (batch, head, seq_len, d_k)
output = output.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
output = torch.matmul(output, W_o)             # (batch, seq_len, d_model)



print("x      ", x.shape)          # (1, 4, 8)
print("Q      ", Q.shape)          # (1, 2, 4, 4)
print("scores ", scores.shape)     # (1, 2, 4, 4)
print("attn   ", attention_weights.shape)       # (1, 2, 4, 4)
print("out    ", output.shape)        # (1, 2, 4, 4)

print("每行和:", attention_weights.sum(dim=-1))   # 应该全是 1.0（或 1.0000）

# ② 两个头应该学到不同模式
print("head0:\n", attention_weights[0, 0])
print("head1:\n", attention_weights[0, 1])
