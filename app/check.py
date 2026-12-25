import torch
from server import hub, CAT_ALLOWED_COLS
print('feat_cols:', hub.attr_to_idx)
print('idx_to_attr keys:', list(hub.idx_to_attr.keys())[:5])
