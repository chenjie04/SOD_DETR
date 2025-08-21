from typing import Dict, Tuple, List, Sequence, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.registry import MODELS
from mmengine.model import BaseModule, ModuleList
from mmdet.models.layers import SinePositionalEncoding
from mmdet.models.utils import unpack_gt_instances, multi_apply
from mmdet.models.task_modules.prior_generators import MlvlPointGenerator
from mmdet.structures.det_data_sample import InstanceData
from mmdet.utils import (
    OptMultiConfig,
    ConfigType,
    OptConfigType,
    InstanceList,
    reduce_mean,
)
from mmdet.structures import SampleList
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention

INF = 1e8
StrideType = Union[Sequence[int], Sequence[Tuple[int, int]]]

def _sigmoid(x):
    y = torch.clamp(x.sigmoid_(), min=1e-4, max=1 - 1e-4)
    return y


@MODELS.register_module()
class SODDetrHead(BaseModule):
    """SO(2)DETR head.

    Args:
        num_classes (int): Number of classes.
        in_channels (int): Number of channels in the input feature map.
        num_queries (int): Number of queries.

    """

    def __init__(
        self,
        num_classes: int = 80,
        in_channels: int = 256,
        num_queries: int = 100,
        num_query_patterns: int = 3,
        strides: StrideType = (8),
        positional_encoding: ConfigType = dict(num_feats=128, normalize=True),
        center_sampling: bool = False,
        center_sample_radius: float = 1.5,
        loss_centerness: ConfigType = dict(
            type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0
        ),
        encoder_cfg: ConfigType = dict(
            num_layers=6,
            layer_cfg=dict(
                self_attn_cfg=dict(embed_dims=256, num_heads=8),
                ffn_cfg=dict(embed_dims=256, num_fcs=2, feedforward_channels=2048),
                norm_cfg=dict(type="LN"),
            ),
        ),
        decode_head: ConfigType = dict(
            type="DETRHead",
            num_classes=80,
            embed_dims=256,
            loss_cls=dict(
                type="CrossEntropyLoss",
                bg_cls_weight=0.1,
                use_sigmoid=False,
                loss_weight=1.0,
                class_weight=1.0,
            ),
            loss_bbox=dict(type="L1Loss", loss_weight=5.0),
            loss_iou=dict(type="GIoULoss", loss_weight=2.0),
        ),
        train_cfg: ConfigType = dict(
            assigner=dict(
                type="HungarianAssigner",
                match_costs=[
                    dict(type="ClassificationCost", weight=1.0),
                    dict(type="BBoxL1Cost", weight=5.0, box_format="xywh"),
                    dict(type="IoUCost", iou_mode="giou", weight=2.0),
                ],
            )
        ),
        test_cfg: ConfigType = dict(max_per_img=100),
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(init_cfg)
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_queries = num_queries
        self.num_patterns = num_query_patterns
        self.patterns = nn.Embedding(self.num_patterns, in_channels)
        self.positional_encoding = positional_encoding
        self.encoder_cfg = encoder_cfg
        self.center_sampling = center_sampling
        self.center_sample_radius = center_sample_radius

        self.positional_encoding = SinePositionalEncoding(**self.positional_encoding)

        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
        self.loss_centerness = MODELS.build(loss_centerness)
        self.prior_generator = MlvlPointGenerator(strides)
        self.strides = strides

        self.encoder = SODDETREncoder(**self.encoder_cfg)

        decode_head["train_cfg"] = train_cfg
        decode_head["test_cfg"] = test_cfg
        self.decode_head = MODELS.build(decode_head)

    def pre_encoder(self, feat: torch.Tensor, batch_data_samples: SampleList):
        ori_feat = feat
        ori_feat_with_pos = feat
        # 给feat加上位置编码
        batch_size, feat_dim, _, _ = feat.shape
        # construct binary masks which for the transformer.
        assert batch_data_samples is not None
        batch_input_shape = batch_data_samples[0].batch_input_shape
        input_img_h, input_img_w = batch_input_shape
        img_shape_list = [sample.img_shape for sample in batch_data_samples]
        same_shape_flag = all(
            [s[0] == input_img_h and s[1] == input_img_w for s in img_shape_list]
        )
        if torch.onnx.is_in_onnx_export() or same_shape_flag:
            masks = None
            # [batch_size, embed_dim, h, w]
            pos_embed = self.positional_encoding(masks, input=feat)
        else:
            masks = feat.new_ones((batch_size, input_img_h, input_img_w))
            for img_id in range(batch_size):
                img_h, img_w = img_shape_list[img_id]
                masks[img_id, :img_h, :img_w] = 0
            # NOTE following the official DETR repo, non-zero values represent
            # ignored positions, while zero values mean valid positions.

            masks = (
                F.interpolate(masks.unsqueeze(1), size=feat.shape[-2:])
                .to(torch.bool)
                .squeeze(1)
            )

            # 用于计算是否是目标中心位置，所以可能把padding去掉更好
            ori_feat = ori_feat.masked_fill_(masks, float("-inf"))

            # [batch_size, embed_dim, h, w]
            pos_embed = self.positional_encoding(masks)

            # 用于提取中心位置的特征作为解码的Queries，所以可能加上位置编码更好
            ori_feat_with_pos = ori_feat + pos_embed

        # use `view` instead of `flatten` for dynamically exporting to ONNX
        # [bs, c, h, w] -> [bs, h*w, c]
        feat = feat.view(batch_size, feat_dim, -1).permute(0, 2, 1)
        pos_embed = pos_embed.view(batch_size, feat_dim, -1).permute(0, 2, 1)
        # [bs, h, w] -> [bs, h*w]
        if masks is not None:
            masks = masks.view(batch_size, -1)

        # prepare transformer_inputs_dict
        encoder_inputs_dict = dict(feat=feat, feat_mask=masks, feat_pos=pos_embed)

        # 生成初始queries (bs, num_queries, dim)
        centerness_map = self.centerness(ori_feat)  # (bs, 1, h, w)
        pred_heatmap = _sigmoid(centerness_map)
        queries = []
        for i in range(batch_size):
            heatmap_flat = pred_heatmap[i].view(-1)
            topk_values, topk_indices = torch.topk(heatmap_flat, k=self.num_queries)
            feat_i = ori_feat_with_pos[i].unsqueeze(0).view(feat_dim, -1)
            queries_i = feat_i[:, topk_indices].permute(1, 0)  # (num_queries, C)
            queries.append(queries_i)
        queries = torch.stack(queries)  # (bs, num_queries, C)

        # 添加patterns，即一个位置预测多个目标
        patterns = (
            self.patterns.weight.reshape(1, self.num_patterns, 1, feat_dim)
            .repeat(batch_size, 1, self.num_queries, 1)
            .reshape(batch_size, self.num_patterns * self.num_queries, feat_dim)
        )
        queries = (
            queries.reshape(batch_size, self.num_queries, 1, feat_dim)
            .repeat(1, 1, self.num_patterns, 1)
            .reshape(batch_size, self.num_queries * self.num_patterns, feat_dim)
        )
        queries = queries + patterns

        encoder_inputs_dict["queries"] = queries

        return encoder_inputs_dict, centerness_map

    def forward(self, feats: Tuple[torch.Tensor], batch_data_samples: SampleList):
        feat = feats[0]
        encoder_inputs_dict, centerness_map = self.pre_encoder(feat, batch_data_samples)
        encoder_outputs = self.encoder(encoder_inputs_dict)
        encoder_outputs = encoder_outputs.unsqueeze(0)
        layers_cls_scores, layers_bbox_preds = self.decode_head(encoder_outputs)
        # print(f"layers_cls_scores: {layers_cls_scores.shape}")
        # print(f"layers_bbox_preds: {layers_bbox_preds.shape}")
        return layers_cls_scores, layers_bbox_preds

    def loss(self, feats: Tuple[torch.Tensor], batch_data_samples: SampleList) -> dict:
        feat = feats[0]
        encoder_inputs_dict, centerness_map = self.pre_encoder(feat, batch_data_samples)
        encoder_outputs = self.encoder(encoder_inputs_dict)
        encoder_outputs = encoder_outputs.unsqueeze(0)
        # print(f"encoder_outputs: {encoder_outputs.shape}")
        losses = self.decode_head.loss(encoder_outputs, batch_data_samples)

        loss_centerness = self.compute_centerness_loss(centerness_map, batch_data_samples)

        losses.update(dict(loss_centerness=loss_centerness))
        return losses

    def compute_centerness_loss(
        self, centerness_map: Tensor, batch_data_samples: SampleList
    ):
        # 计算centerness loss
        unpacked_gt = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore, batch_img_metas) = unpacked_gt
        featmap_size = [centerness_map.size()[-2:]]
        points = self.prior_generator.grid_priors(
            featmap_sizes=featmap_size, dtype=centerness_map.dtype, device=centerness_map.device
        )
        #
        labels, bbox_targets = self.get_targets(points, batch_gt_instances)
        labels = torch.cat(labels)
        bbox_targets = torch.cat(bbox_targets)

        # FG cat_id: [0, num_classes -1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0) & (labels < bg_class_ind)).nonzero().reshape(-1)
        pos_bbox_targets = bbox_targets[pos_inds]
        pos_centerness_targets = self.centerness_target(pos_bbox_targets)

        flatten_centerness = centerness_map.reshape(-1)
        pos_centerness = flatten_centerness[pos_inds]
        num_pos = torch.tensor(
            len(pos_inds), dtype=torch.float, device=centerness_map.device
        )
        num_pos = max(reduce_mean(num_pos), 1.0)

        if len(pos_inds) > 0:
            loss_centerness = self.loss_centerness(
                pos_centerness, pos_centerness_targets, avg_factor=num_pos
            )
        else:
            loss_centerness = pos_centerness.sum() * 0

        return loss_centerness

    def loss_and_predict(
        self,
        feat: Tensor,
        batch_data_samples: SampleList,
    ) -> Tuple[dict, InstanceList]:
        encoder_inputs_dict, centerness_map = self.pre_encoder(feat, batch_data_samples)
        encoder_outputs = self.encoder(encoder_inputs_dict)
        losses, predictions = self.decode_head.loss_and_predict(
            encoder_outputs, batch_data_samples
        )

        loss_centerness = self.compute_centerness_loss(centerness_map)
        losses.update(dict(loss_centerness=loss_centerness))

        return losses, predictions

    def predict(
        self, feats: Tensor, batch_data_samples: SampleList, rescale: bool = True
    ) -> InstanceList:
        feat = feats[0]
        encoder_inputs_dict, centerness_map = self.pre_encoder(feat, batch_data_samples)
        encoder_outputs = self.encoder(encoder_inputs_dict)
        encoder_outputs = encoder_outputs.unsqueeze(0)
        predictions = self.decode_head.predict(
            encoder_outputs, batch_data_samples, rescale
        )

        return predictions
    
    def get_targets(
            self, points: List[Tensor], batch_gt_instances: InstanceList
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """Compute regression, classification and centerness targets for points
        in multiple images.

        Args:
            points (list[Tensor]): Points of each fpn level, each has shape
                (num_points, 2).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.

        Returns:
            tuple: Targets of each level.

            - concat_lvl_labels (list[Tensor]): Labels of each level.
            - concat_lvl_bbox_targets (list[Tensor]): BBox targets of each \
            level.
        """
    
        num_levels = len(points) # 我这里应该是1
        
        concat_points = torch.cat(points, dim=0)

        # the number of points per img, per lvl
        num_points = [center.size(0) for center in points]

        # get labels and bbox_targets of each image
        labels_list, bbox_targets_list = multi_apply(
            self._get_targets_single,
            batch_gt_instances,
            points=concat_points,
            num_points_per_lvl=num_points)

        # split to per img, per level
        labels_list = [labels.split(num_points, 0) for labels in labels_list]
        bbox_targets_list = [
            bbox_targets.split(num_points, 0)
            for bbox_targets in bbox_targets_list
        ]

        # concat per level image
        concat_lvl_labels = []
        concat_lvl_bbox_targets = []
        for i in range(num_levels):
            concat_lvl_labels.append(
                torch.cat([labels[i] for labels in labels_list]))
            bbox_targets = torch.cat(
                [bbox_targets[i] for bbox_targets in bbox_targets_list])
            concat_lvl_bbox_targets.append(bbox_targets)
        return concat_lvl_labels, concat_lvl_bbox_targets

    def _get_targets_single(
            self, gt_instances: InstanceData, points: Tensor,
            num_points_per_lvl: List[int]) -> Tuple[Tensor, Tensor]:
        """Compute regression and classification targets for a single image."""
        num_points = points.size(0)
        num_gts = len(gt_instances)
        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels

        if num_gts == 0:
            return gt_labels.new_full((num_points,), self.num_classes), \
                   gt_bboxes.new_zeros((num_points, 4))

        areas = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) * (
            gt_bboxes[:, 3] - gt_bboxes[:, 1])
        # TODO: figure out why these two are different
        # areas = areas[None].expand(num_points, num_gts)
        areas = areas[None].repeat(num_points, 1)
        gt_bboxes = gt_bboxes[None].expand(num_points, num_gts, 4)
        xs, ys = points[:, 0], points[:, 1]
        xs = xs[:, None].expand(num_points, num_gts)
        ys = ys[:, None].expand(num_points, num_gts)

        left = xs - gt_bboxes[..., 0]
        right = gt_bboxes[..., 2] - xs
        top = ys - gt_bboxes[..., 1]
        bottom = gt_bboxes[..., 3] - ys
        bbox_targets = torch.stack((left, top, right, bottom), -1)

        if self.center_sampling:
            # condition1: inside a `center bbox`
            radius = self.center_sample_radius
            center_xs = (gt_bboxes[..., 0] + gt_bboxes[..., 2]) / 2
            center_ys = (gt_bboxes[..., 1] + gt_bboxes[..., 3]) / 2
            center_gts = torch.zeros_like(gt_bboxes)
            stride = center_xs.new_zeros(center_xs.shape)

            # project the points on current lvl back to the `original` sizes
            lvl_begin = 0
            for lvl_idx, num_points_lvl in enumerate(num_points_per_lvl):
                lvl_end = lvl_begin + num_points_lvl
                stride[lvl_begin:lvl_end] = self.strides[lvl_idx] * radius
                lvl_begin = lvl_end

            x_mins = center_xs - stride
            y_mins = center_ys - stride
            x_maxs = center_xs + stride
            y_maxs = center_ys + stride
            center_gts[..., 0] = torch.where(x_mins > gt_bboxes[..., 0],
                                             x_mins, gt_bboxes[..., 0])
            center_gts[..., 1] = torch.where(y_mins > gt_bboxes[..., 1],
                                             y_mins, gt_bboxes[..., 1])
            center_gts[..., 2] = torch.where(x_maxs > gt_bboxes[..., 2],
                                             gt_bboxes[..., 2], x_maxs)
            center_gts[..., 3] = torch.where(y_maxs > gt_bboxes[..., 3],
                                             gt_bboxes[..., 3], y_maxs)

            cb_dist_left = xs - center_gts[..., 0]
            cb_dist_right = center_gts[..., 2] - xs
            cb_dist_top = ys - center_gts[..., 1]
            cb_dist_bottom = center_gts[..., 3] - ys
            center_bbox = torch.stack(
                (cb_dist_left, cb_dist_top, cb_dist_right, cb_dist_bottom), -1)
            inside_gt_bbox_mask = center_bbox.min(-1)[0] > 0
        else:
            # condition1: inside a gt bbox
            inside_gt_bbox_mask = bbox_targets.min(-1)[0] > 0

        # if there are still more than one objects for a location,
        # we choose the one with minimal area
        areas[inside_gt_bbox_mask == 0] = INF
        min_area, min_area_inds = areas.min(dim=1)

        labels = gt_labels[min_area_inds]
        labels[min_area == INF] = self.num_classes  # set as BG
        bbox_targets = bbox_targets[range(num_points), min_area_inds]

        return labels, bbox_targets

    def centerness_target(self, pos_bbox_targets: Tensor) -> Tensor:
        """Compute centerness targets.

        Args:
            pos_bbox_targets (Tensor): BBox targets of positive bboxes in shape
                (num_pos, 4)

        Returns:
            Tensor: Centerness target.
        """
        # only calculate pos centerness targets, otherwise there may be nan
        left_right = pos_bbox_targets[:, [0, 2]]
        top_bottom = pos_bbox_targets[:, [1, 3]]
        if len(left_right) == 0:
            centerness_targets = left_right[..., 0]
        else:
            centerness_targets = (
                left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]
            ) * (top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0])
        return torch.sqrt(centerness_targets)


class SODDETREncoder(BaseModule):
    def __init__(
        self,
        num_layers: int,
        layer_cfg=dict(  # DetrTransformerEncoderLayer
            self_attn_cfg=dict(  # MultiheadAttention
                embed_dims=256, num_heads=8, dropout=0.1, batch_first=True
            ),
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type="ReLU", inplace=True),
            ),
        ),
        init_cfg: OptConfigType = None,
    ) -> None:
        super().__init__(init_cfg)
        self.num_layers = num_layers

        self.init_encoder_layer = SODDetrTransformerEncoderLayer(**layer_cfg)

        if self.num_layers > 1:
            self.layers = nn.ModuleList()
            for _ in range(self.num_layers - 1):
                self.layers.append(SODDetrTransformerEncoderLayer(**layer_cfg))

    def forward(self, encoder_inputs_dict: Dict):
        query = self.init_encoder_layer(
            query=encoder_inputs_dict["queries"],
            key=encoder_inputs_dict["feat"],
            value=encoder_inputs_dict["feat"],
            query_pos=None,
            key_pos=encoder_inputs_dict["feat_pos"],
            key_padding_mask=encoder_inputs_dict["feat_mask"],
        )
        if self.num_layers > 1:
            for i in range(self.num_layers - 1):
                query = self.layers[i](
                    query=query,
                    key=encoder_inputs_dict["feat"],
                    value=encoder_inputs_dict["feat"],
                    query_pos=None,
                    key_pos=encoder_inputs_dict["feat_pos"],
                    key_padding_mask=encoder_inputs_dict["feat_mask"],
                )

        return query


class SODDetrTransformerEncoderLayer(BaseModule):
    """Implements encoder layer in DETR transformer.

    Args:
        self_attn_cfg (:obj:`ConfigDict` or dict, optional): Config for self
            attention.
        ffn_cfg (:obj:`ConfigDict` or dict, optional): Config for FFN.
        norm_cfg (:obj:`ConfigDict` or dict, optional): Config for
            normalization layers. All the layers will share the same
            config. Defaults to `LN`.
        init_cfg (:obj:`ConfigDict` or dict, optional): Config to control
            the initialization. Defaults to None.
    """

    def __init__(
        self,
        self_attn_cfg: OptConfigType = dict(embed_dims=256, num_heads=8, dropout=0.0),
        ffn_cfg: OptConfigType = dict(
            embed_dims=256,
            feedforward_channels=1024,
            num_fcs=2,
            ffn_drop=0.0,
            act_cfg=dict(type="ReLU", inplace=True),
        ),
        norm_cfg: OptConfigType = dict(type="LN"),
        init_cfg: OptConfigType = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.self_attn_cfg = self_attn_cfg
        if "batch_first" not in self.self_attn_cfg:
            self.self_attn_cfg["batch_first"] = True
        else:
            assert (
                self.self_attn_cfg["batch_first"] is True
            ), "First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag."

        self.ffn_cfg = ffn_cfg
        self.norm_cfg = norm_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self-attention, FFN, and normalization."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1] for _ in range(2)
        ]
        self.norms = ModuleList(norms_list)

    def forward(
        self,
        query: Tensor,
        query_pos: Tensor,
        key: Tensor,
        value: Tensor,
        key_pos: Tensor,
        key_padding_mask: Tensor,
        **kwargs
    ) -> Tensor:
        """Forward function of an encoder layer.

        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            query_pos (Tensor): The positional encoding for query, with
                the same shape as `query`.
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor. has shape (bs, num_queries).
        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """
        query = self.self_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            key_padding_mask=key_padding_mask,
            **kwargs
        )
        query = self.norms[0](query)
        query = self.ffn(query)
        query = self.norms[1](query)

        return query
