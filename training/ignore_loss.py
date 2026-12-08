"""Classification loss that leaves alone detections on places we cannot label either way.

The tower database holds only objects of 30 m and more, so shorter look-alikes (a small tank, an ordinary
light pole) have no box. Trained as background they teach the model to doubt the labelled obstacles that look
the same: on 2026-11-24 the model retrained that way found 56% of the 30-39 m obstacles, the earlier model 73%.
The user's decision that day: an alert on a real structure under 30 m is not a false alarm.

With this loss an unmatched query gets no "background" penalty when its predicted box sits on
  - one of the image's ignore regions (unlabelled look-alikes, classes we do not train on), or
  - the inside of a labelled substation (its steel is already part of an obstacle zone; scoring treats it so).
Matched queries, the box losses and every other query are exactly as in Transformers' Deformable DETR loss.
The image itself is left intact (the earlier approach blacked the regions out).

Targets carry two extra entries, both [n, 4] centre-format boxes in 0..1 like `boxes`:
`ignore_boxes` and `zone_boxes` (see train.batch).
"""
import torch
from torch.nn import functional as F
from transformers.loss.loss_deformable_detr import DeformableDetrHungarianMatcher, DeformableDetrImageLoss
from transformers.loss.loss_for_object_detection import _set_aux_loss


def corners(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], -1)


def spared(pred, regions, zones):
    """Which predicted boxes sit on an ignore region or inside a substation zone. pred [Q, 4] -> bool [Q].

    Ignore region: the prediction's centre is inside the region grown by 25% and the prediction is at most 3x
    the region's size, or at least half of the prediction lies inside the region.
    Substation zone: the centre is inside the zone and the prediction is no larger than the zone."""
    out = torch.zeros(len(pred), dtype=torch.bool, device=pred.device)
    p = corners(pred); cx, cy = pred[:, None, 0], pred[:, None, 1]
    area = (pred[:, 2] * pred[:, 3]).clamp(min=1e-12)[:, None]
    if len(regions):
        r = corners(regions)[None]; gx, gy = .25 * regions[None, :, 2], .25 * regions[None, :, 3]
        centre = (cx >= r[..., 0] - gx) & (cx <= r[..., 2] + gx) & (cy >= r[..., 1] - gy) & (cy <= r[..., 3] + gy)
        similar = pred[:, 2:].max(-1).values[:, None] <= 3 * regions[:, 2:].max(-1).values[None]
        iw = (torch.minimum(p[:, None, 2], r[..., 2]) - torch.maximum(p[:, None, 0], r[..., 0])).clamp(min=0)
        ih = (torch.minimum(p[:, None, 3], r[..., 3]) - torch.maximum(p[:, None, 1], r[..., 1])).clamp(min=0)
        out |= ((centre & similar) | (iw * ih / area >= .5)).any(1)
    if len(zones):
        z = corners(zones)[None]
        centre = (cx >= z[..., 0]) & (cx <= z[..., 2]) & (cy >= z[..., 1]) & (cy <= z[..., 3])
        out |= (centre & (area <= (zones[:, 2] * zones[:, 3])[None])).any(1)
    return out


class SparingLoss(DeformableDetrImageLoss):
    def loss_labels(self, outputs, targets, indices, num_boxes):
        logits = outputs['logits']
        idx = self._get_source_permutation_idx(indices)
        classes = torch.full(logits.shape[:2], self.num_classes, dtype=torch.int64, device=logits.device)
        classes[idx] = torch.cat([t['class_labels'][J] for t, (_, J) in zip(targets, indices)])
        onehot = torch.zeros([logits.shape[0], logits.shape[1], logits.shape[2] + 1], dtype=logits.dtype, device=logits.device)
        onehot.scatter_(2, classes.unsqueeze(-1), 1)
        onehot = onehot[:, :, :-1]
        # Same binary focal loss as transformers' sigmoid_focal_loss (gamma 2), kept per element.
        prob = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, onehot, reduction='none')
        loss = loss * (1 - (prob * onehot + (1 - prob) * (1 - onehot))) ** 2
        if self.focal_alpha >= 0: loss = (self.focal_alpha * onehot + (1 - self.focal_alpha) * (1 - onehot)) * loss
        keep = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
        with torch.no_grad():
            for b, t in enumerate(targets):
                regions, zones = t.get('ignore_boxes'), t.get('zone_boxes')
                if (regions is not None and len(regions)) or (zones is not None and len(zones)):
                    empty = outputs['pred_boxes'].new_zeros((0, 4))
                    keep[b] = ~spared(outputs['pred_boxes'][b].detach(), regions if regions is not None else empty, zones if zones is not None else empty)
            keep[idx] = True   # a query matched to a label always learns
            spared_per_image = (~keep).sum().to(logits.dtype) / max(1, logits.shape[0])
        return {'loss_ce': (loss * keep.unsqueeze(-1)).sum() / num_boxes, 'spared_queries': spared_per_image}


def sparing_loss(logits, labels, device, pred_boxes, config, outputs_class=None, outputs_coord=None, **kwargs):
    """Drop-in for transformers' DeformableDetrForObjectDetectionLoss: `model.loss_function = sparing_loss`."""
    matcher = DeformableDetrHungarianMatcher(class_cost=config.class_cost, bbox_cost=config.bbox_cost, giou_cost=config.giou_cost)
    criterion = SparingLoss(matcher=matcher, num_classes=config.num_labels, focal_alpha=config.focal_alpha,
                            losses=['labels', 'boxes', 'cardinality'])
    criterion.to(device)
    outputs = {'logits': logits, 'pred_boxes': pred_boxes}
    auxiliary_outputs = None
    if config.auxiliary_loss:
        auxiliary_outputs = _set_aux_loss(outputs_class, outputs_coord)
        outputs['auxiliary_outputs'] = auxiliary_outputs
    loss_dict = criterion(outputs, labels)
    weights = {'loss_ce': 1, 'loss_bbox': config.bbox_loss_coefficient, 'loss_giou': config.giou_loss_coefficient}
    if config.auxiliary_loss:
        weights.update({f'{k}_{i}': v for i in range(config.decoder_layers - 1) for k, v in list(weights.items())})
    loss = sum(loss_dict[k] * weights[k] for k in loss_dict if k in weights)
    return loss, loss_dict, auxiliary_outputs
