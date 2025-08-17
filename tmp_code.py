import torch
from mmengine.config import Config
from mmdet.registry import MODELS
from mmengine.registry import init_default_scope


cfg = Config.fromfile("configs/sod_detr/sod_detr_l_500e_coco.py")
init_default_scope(cfg.get('default_scope', 'mmdet'))
model = MODELS.build(cfg.model)
x = torch.rand(6, 3, 640, 640)
cls_score, bbox_pred = model(x)
print(cls_score.shape, bbox_pred.shape)