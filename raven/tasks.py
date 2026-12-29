"""Task definitions shared by labels, training and evaluation.

* `PolarGrid` -- the radar-centred polar BEV grid on which both tasks live.
* Targets -- `encode_detections` (PIXOR-style heatmap + offsets) and
  `freespace_mask` (free space up to the first obstacle along each azimuth).
* Losses -- focal + smooth-L1 for detection and Jaccard for segmentation,
  summed over the supervised chirp prefixes (paper Sec. 3.3.1 and 4).
* Decoding and metrics -- `decode_detections`, `DetectionMeter`,
  `SegmentationMeter`.

Encoding, loss terms and the detection scores follow the RADIal protocol [1]
that the paper adopts; the departures are listed in the docstrings and the
README.

[1] Rebut et al., "Raw High-Definition Radar for Multi-Task Learning", CVPR
    2022 (https://github.com/valeoai/RADIal).
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class PolarGrid:
    """Radar-centred polar BEV grid.

    Maps are indexed ``[range, azimuth]``: row 0 is nearest to the radar and
    column 0 is at ``-azimuth_fov / 2``. Azimuth is positive to the left
    (``atan2(y, x)`` in the forward-left-up frame). The detection and
    segmentation maps cover the same area at their own resolutions.

    Attributes:
        range_max: the grid covers ranges ``[0, range_max)`` in metres.
        azimuth_fov: full angular width in degrees, centred on boresight.
        det_shape: detection map ``(range bins, azimuth bins)``.
        seg_shape: segmentation map ``(range bins, azimuth bins)``.
        det_radius: half-size ``(range, azimuth)`` in detection cells of the
            patch of positives around each object in the detection target
            (RADIal: 1 x 1). A wider azimuth patch matches the target to a
            radar with coarse angular resolution (ours, a Tartan* variant).
    """

    range_max: float
    azimuth_fov: float
    det_shape: tuple[int, int]
    seg_shape: tuple[int, int]
    det_radius: tuple[int, int] = (1, 1)

    def __post_init__(self) -> None:
        if self.det_shape[1] != self.seg_shape[1]:
            raise ValueError("detection and segmentation maps must share their azimuth bins")
        if min(self.det_radius) < 1:
            raise ValueError("det_radius must be at least one cell on each axis")

    @classmethod
    def from_dict(cls, values: dict) -> "PolarGrid":
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    def cell(self, shape: tuple[int, int]) -> tuple[float, float]:
        """Cell size ``(metres, degrees)`` of a map with this shape."""
        return self.range_max / shape[0], self.azimuth_fov / shape[1]

    def centers(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Cell-centre ranges ``(rows,)`` in metres and azimuths ``(cols,)`` in degrees."""
        d_range, d_azimuth = self.cell(shape)
        ranges = (np.arange(shape[0]) + 0.5) * d_range
        azimuths = (np.arange(shape[1]) + 0.5) * d_azimuth - self.azimuth_fov / 2
        return ranges.astype(np.float32), azimuths.astype(np.float32)

    def contains(self, ranges: np.ndarray, azimuths: np.ndarray) -> np.ndarray:
        """Whether polar points (metres, degrees) fall on the grid."""
        half = self.azimuth_fov / 2
        return (ranges >= 0) & (ranges < self.range_max) & (azimuths >= -half) & (azimuths < half)


def polar_to_xy(ranges: np.ndarray, azimuths: np.ndarray) -> np.ndarray:
    """Polar (metres, degrees) to Cartesian ``(..., 2)`` as (forward, left)."""
    theta = np.radians(azimuths)
    return np.stack([ranges * np.cos(theta), ranges * np.sin(theta)], axis=-1)


# ---------------------------------------------------------------------- targets


def encode_detections(objects: np.ndarray, grid: PolarGrid) -> np.ndarray:
    """Detection target map from object centres.

    As in RADIal, the cells within ``grid.det_radius`` of the cell containing
    an object are positives, each regressing the offset from its own centre to
    the object. Offsets are expressed in units of ``det_radius`` cells, which
    keeps them within about +-1.5 without the dataset statistics RADIal uses
    for normalisation (with RADIal's 1 x 1 radius, the unit is one cell).
    Where the patches of two objects overlap, a cell is assigned to the closer
    object.

    Args:
        objects: object centres ``(n, 2)`` as (range in metres, azimuth in
            degrees); objects off the grid are ignored.
        grid: the BEV grid.

    Returns:
        ``(3, H', W')`` float32: positive mask, range offset, azimuth offset.
    """
    rows, cols = grid.det_shape
    d_range, d_azimuth = grid.cell(grid.det_shape)
    r_range, r_azimuth = grid.det_radius
    target = np.zeros((3, rows, cols), dtype=np.float32)
    nearest = np.full((rows, cols), np.inf, dtype=np.float32)
    objects = np.asarray(objects, dtype=np.float32).reshape(-1, 2)
    for rng, azimuth in objects[grid.contains(objects[:, 0], objects[:, 1])]:
        # Continuous cell coordinates; cell (i, j) has its centre at (i + .5, j + .5).
        u, v = rng / d_range, (azimuth + grid.azimuth_fov / 2) / d_azimuth
        i0, j0 = int(u), int(v)
        for i in range(max(i0 - r_range, 0), min(i0 + r_range + 1, rows)):
            for j in range(max(j0 - r_azimuth, 0), min(j0 + r_azimuth + 1, cols)):
                offset = ((u - (i + 0.5)) / r_range, (v - (j + 0.5)) / r_azimuth)
                distance = offset[0] ** 2 + offset[1] ** 2
                if distance < nearest[i, j]:
                    nearest[i, j] = distance
                    target[:, i, j] = (1.0, *offset)
    return target


def freespace_mask(boundary: Tensor, grid: PolarGrid) -> Tensor:
    """Segmentation target from the free-space boundary.

    A cell is free when its centre is nearer than the first obstacle along
    its azimuth.

    Args:
        boundary: range of the first obstacle for each azimuth bin in metres,
            ``(batch, W)``; ``>= range_max`` where there is none.
        grid: the BEV grid.

    Returns:
        ``(batch, 1, H'', W'')`` float mask.
    """
    ranges = torch.as_tensor(grid.centers(grid.seg_shape)[0], device=boundary.device)
    return (ranges[None, :, None] < boundary[:, None, :]).unsqueeze(1).to(torch.float32)


# ---------------------------------------------------------------------- losses


def focal_loss(logit: Tensor, target: Tensor, gamma: float = 2.0) -> Tensor:
    """Element-wise binary focal loss ``-(1 - p_t)^gamma log(p_t)`` (RADIal form, no alpha)."""
    log_pt = -F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return -((1.0 - log_pt.exp()) ** gamma) * log_pt


def detection_loss(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Classification and regression terms of the detection loss.

    Args:
        pred: ``(batch, 3, H', W')`` logit and offsets.
        target: ``(batch, 3, H', W')`` from `encode_detections`.

    Returns:
        The focal loss summed over each map and averaged over the batch, and
        the smooth-L1 loss over the positive cells divided by their number.
    """
    positive = target[:, :1]
    classification = focal_loss(pred[:, 0], target[:, 0]).sum(dim=(1, 2)).mean()
    regression = F.smooth_l1_loss(pred[:, 1:] * positive, target[:, 1:], reduction="sum")
    return classification, regression / positive.sum().clamp(min=1.0)


def jaccard_loss(logit: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    """Soft Jaccard (IoU) loss, computed per map and averaged over the batch."""
    prob = torch.sigmoid(logit)
    intersection = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return (1.0 - (intersection + eps) / (union + eps)).mean()


def raven_loss(
    outputs: dict[int, dict[str, Tensor]],
    det_target: Tensor,
    seg_target: Tensor,
    weights: tuple[float, float, float] = (1.0, 100.0, 100.0),
) -> tuple[Tensor, dict[str, float]]:
    """Multi-prefix deep-supervision objective (paper Sec. 3.3.1).

    Every prefix is supervised against the same targets::

        L = sum_L [ l_det(Det^(L), Det*) + l_seg(Seg^(L), Seg*) ]

    Args:
        outputs: model outputs per prefix length, from `Raven.forward`.
        det_target: ``(batch, 3, H', W')``.
        seg_target: ``(batch, 1, H'', W'')``.
        weights: weights of the classification, regression and segmentation
            terms.

    Returns:
        The scalar loss and its per-prefix components for logging.
    """
    total = det_target.new_zeros(())
    log = {}
    for length, maps in outputs.items():
        classification, regression = detection_loss(maps["det"], det_target)
        segmentation = jaccard_loss(maps["seg"], seg_target)
        total = (
            total
            + weights[0] * classification
            + weights[1] * regression
            + weights[2] * segmentation
        )
        log[f"cls/{length}"] = classification.item()
        log[f"reg/{length}"] = regression.item()
        log[f"seg/{length}"] = segmentation.item()
    log["total"] = total.item()
    return total, log


# ---------------------------------------------------------------------- decoding


@torch.no_grad()
def decode_detections(
    det: Tensor,
    grid: PolarGrid,
    min_score: float = 0.05,
    nms_distance: float = 0.5,
    max_detections: int = 64,
) -> list[np.ndarray]:
    """Turn detection maps into object lists.

    Local maxima of the score map (3x3 neighbourhood) are moved by their
    regressed offsets (in units of ``grid.det_radius`` cells, see
    `encode_detections`); a greedy pass then removes any detection within
    `nms_distance` of a higher-scoring one.

    Args:
        det: ``(batch, 3, H', W')`` logit and offsets.
        grid: the BEV grid.
        min_score: detections scoring below this are discarded.
        nms_distance: suppression radius in metres (Cartesian).
        max_detections: keep at most this many peaks per frame.

    Returns:
        Per frame, ``(n, 3)`` float32 rows of (range in metres, azimuth in
        degrees, score), in descending score order.
    """
    d_range, d_azimuth = grid.cell(grid.det_shape)
    r_range, r_azimuth = grid.det_radius
    score = torch.sigmoid(det[:, 0])
    peak = (score == F.max_pool2d(score[:, None], 3, stride=1, padding=1)[:, 0]) & (
        score >= min_score
    )
    results = []
    for b in range(det.shape[0]):
        rows, cols = torch.nonzero(peak[b], as_tuple=True)
        order = torch.argsort(score[b, rows, cols], descending=True)[:max_detections]
        rows, cols = rows[order], cols[order]
        found = torch.stack(
            [
                (rows + 0.5 + r_range * det[b, 1, rows, cols]) * d_range,
                (cols + 0.5 + r_azimuth * det[b, 2, rows, cols]) * d_azimuth - grid.azimuth_fov / 2,
                score[b, rows, cols],
            ],
            dim=1,
        )
        found = found.cpu().numpy().astype(np.float32)
        xy = polar_to_xy(found[:, 0], found[:, 1])
        apart = np.linalg.norm(xy[:, None] - xy[None], axis=-1) > nms_distance
        keep = np.ones(len(found), dtype=bool)
        for i in range(len(found)):  # descending score: survivors suppress what follows
            if keep[i]:
                keep[i + 1 :] &= apart[i, i + 1 :]
        results.append(found[keep])
    return results


# ---------------------------------------------------------------------- metrics


class SegmentationMeter:
    """Free-space IoU.

    ``miou`` is the mean of the per-frame IoU, the quantity RADIal reports;
    ``iou_global`` pools intersections and unions over all frames.
    """

    def __init__(self) -> None:
        self.frame_iou: list[float] = []
        self.intersection = 0.0
        self.union = 0.0

    @torch.no_grad()
    def update(self, logit: Tensor, target: Tensor) -> None:
        """Add a batch of logits and binary targets, ``(batch, 1, H'', W'')``."""
        pred = logit > 0
        target = target > 0.5
        intersection = (pred & target).sum(dim=(1, 2, 3)).double()
        union = (pred | target).sum(dim=(1, 2, 3)).double()
        self.intersection += intersection.sum().item()
        self.union += union.sum().item()
        # A frame with nothing free and nothing predicted has no defined IoU.
        self.frame_iou += (intersection[union > 0] / union[union > 0]).tolist()

    def compute(self) -> dict[str, float]:
        return {
            "miou": float(np.mean(self.frame_iou)) if self.frame_iou else float("nan"),
            "iou_global": self.intersection / self.union if self.union else float("nan"),
        }


class DetectionMeter:
    """Detection scores in the RADIal protocol.

    For each confidence threshold in `thresholds`, the detections scoring at
    least that much are matched to the ground truth, giving a precision and a
    recall. Then, as in RADIal::

        mAP = mean precision,  mAR = mean recall,  F1 = 2 mAP mAR / (mAP + mAR)

    and the range / azimuth errors are the mean absolute errors of the
    matched detections, averaged over the thresholds.

    Two departures from RADIal's implementation, which was built around
    car-sized boxes:

    * a detection matches a ground-truth object if their centres are within
      `match_distance` metres, instead of an IoU test on fixed 1.8 m x 4 m
      boxes;
    * matching is one-to-one (highest score first, nearest free object), so a
      second detection of the same object is a false positive, whereas RADIal
      counts it as another true positive.

    ``ap`` additionally reports the area under the precision-recall curve.

    Args:
        match_distance: matching radius in metres (Cartesian).
        thresholds: confidence thresholds (RADIal: 0.1, 0.2, ..., 0.9).
    """

    def __init__(
        self,
        match_distance: float = 1.0,
        thresholds: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> None:
        self.match_distance = match_distance
        self.thresholds = thresholds
        self.n_objects = 0
        self.scores: list[np.ndarray] = []
        self.matched: list[np.ndarray] = []
        self.errors: list[np.ndarray] = []

    def update(self, detections: np.ndarray, objects: np.ndarray) -> None:
        """Add one frame.

        Args:
            detections: ``(n, 3)`` (range, azimuth, score), descending score.
            objects: ground-truth centres ``(m, 2)`` (range, azimuth).
        """
        objects = np.asarray(objects, dtype=np.float32).reshape(-1, 2)
        det_xy = polar_to_xy(detections[:, 0], detections[:, 1])
        obj_xy = polar_to_xy(objects[:, 0], objects[:, 1])
        free = np.ones(len(objects), dtype=bool)
        matched = np.zeros(len(detections), dtype=bool)
        errors = np.zeros((len(detections), 2), dtype=np.float32)
        # Greedy in score order: the outcome for a detection does not depend
        # on lower-scoring ones, so one pass serves every threshold.
        for i in range(len(detections)):
            if not free.any():
                break
            distance = np.where(free, np.linalg.norm(obj_xy - det_xy[i], axis=1), np.inf)
            j = int(distance.argmin())
            if distance[j] <= self.match_distance:
                free[j] = False
                matched[i] = True
                errors[i] = np.abs(detections[i, :2] - objects[j])
        self.n_objects += len(objects)
        self.scores.append(detections[:, 2])
        self.matched.append(matched)
        self.errors.append(errors)

    def compute(self) -> dict[str, float | list[float]]:
        scores = np.concatenate(self.scores) if self.scores else np.zeros(0, np.float32)
        matched = np.concatenate(self.matched) if self.matched else np.zeros(0, bool)
        errors = np.concatenate(self.errors) if self.errors else np.zeros((0, 2), np.float32)

        precision, recall, range_error, azimuth_error = [], [], [], []
        for threshold in self.thresholds:
            kept = scores >= threshold
            tp = int((matched & kept).sum())
            precision.append(tp / kept.sum() if tp else 0.0)
            recall.append(tp / self.n_objects if tp else 0.0)
            if tp:
                range_error.append(errors[matched & kept, 0].mean())
                azimuth_error.append(errors[matched & kept, 1].mean())
        m_ap, m_ar = float(np.mean(precision)), float(np.mean(recall))

        # Area under the precision-recall curve (all-point interpolation).
        order = np.argsort(-scores, kind="stable")
        tp_curve = np.cumsum(matched[order])
        curve_precision = tp_curve / np.maximum(np.arange(1, len(order) + 1), 1)
        curve_recall = tp_curve / max(self.n_objects, 1)
        envelope = np.maximum.accumulate(curve_precision[::-1])[::-1]
        ap = float(np.sum(np.diff(np.concatenate([[0.0], curve_recall])) * envelope))

        return {
            "mAP": m_ap,
            "mAR": m_ar,
            "F1": 2 * m_ap * m_ar / (m_ap + m_ar) if m_ap + m_ar else 0.0,
            "range_error_m": float(np.mean(range_error)) if range_error else float("nan"),
            "azimuth_error_deg": float(np.mean(azimuth_error)) if azimuth_error else float("nan"),
            "ap": ap,
            "n_objects": self.n_objects,
            "precision": [float(p) for p in precision],
            "recall": [float(r) for r in recall],
        }
