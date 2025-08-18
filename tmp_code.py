import torch
import torch.nn.functional as F



# 复杂度太高，不值当
def attention(query, key, value, mask=None):
    """
    query: [bs, num_queries, C]
    key: [bs, C, H, W]
    value: [bs, C, H, W]
    """
    bs, num_queries, C = query.shape
    bs, C, H, W = key.shape
    query = query.reshape(bs, num_queries, C, 1, 1)
    key = key.reshape(bs, 1, C, H, W)
    value = value.reshape(bs, 1, C, H, W)
    logits = query * key   # [bs, num_queris, C, H, W]
    gate = F.sigmoid(logits)
    out = gate * value
    out = out.reshape(-1, C, H, W)
    out = F.adaptive_avg_pool2d(out, 1)
    out = out.reshape(bs, num_queries, C)

    return out