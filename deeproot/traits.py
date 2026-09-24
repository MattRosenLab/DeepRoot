"""Root traits adapted from the authors' root_thickness_flush_angle_v3.1.py.

Top-down greedy skeleton paths are geometric estimates, not botanical root orders.
See docs/TRAITS.md for definitions, defaults, and refinements to the supplied script.
"""
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class Settings:
    no_lcc: bool = False
    min_branch_length: float = 5.0
    dominant_min_fraction: float = 0.25
    dominant_min_length: float = 8.0
    top_axis: int = 2
    top_is_high: bool = False
    flush_angle_local_length: float = 10.0
    assume_mm: bool = False

    def validate(self):
        for name in ("min_branch_length", "dominant_min_fraction", "dominant_min_length"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"--{name.replace('_', '-')} must be nonnegative and finite")
        if self.dominant_min_fraction > 1:
            raise ValueError("--dominant-min-fraction must be between 0 and 1")
        if not np.isfinite(self.flush_angle_local_length) or self.flush_angle_local_length <= 0:
            raise ValueError("--flush-angle-local-length must be positive and finite")
        if self.top_axis not in (0, 1, 2):
            raise ValueError("--top-axis must be 0, 1, or 2")


def add_arguments(parser):
    group = parser.add_argument_group("root traits (lengths in mm)")
    group.add_argument("--no-lcc", action="store_true", help="Analyze all mask components; default keeps the largest 6-connected component and fills holes")
    group.add_argument("--min-branch-length", type=float, default=5.0)
    group.add_argument("--dominant-min-fraction", type=float, default=0.25)
    group.add_argument("--dominant-min-length", type=float, default=8.0)
    group.add_argument("--top-axis", type=int, choices=[0, 1, 2], default=2, help="Growth axis in the input image's voxel coordinates (default: 2)")
    group.add_argument("--top-is-high", action="store_true", help="Root top is at high indices along --top-axis; default is low indices")
    group.add_argument("--flush-angle-local-length", type=float, default=10.0)
    group.add_argument("--assume-mm", action="store_true", help="Treat unknown NIfTI spatial units as mm (known units are always converted)")


def settings_from_args(args):
    settings = Settings(**{k: getattr(args, k, v) for k, v in asdict(Settings()).items()})
    settings.validate()
    return settings


def geometry(image, assume_mm=False):
    if len(image.shape) != 3:
        raise ValueError("Root traits require a 3D image")
    unit = image.header.get_xyzt_units()[0]
    if unit == "unknown" and not assume_mm:
        raise ValueError("NIfTI spatial units are unknown; set the header units or explicitly use --assume-mm")
    factor = {"mm": 1., "meter": 1000., "micron": .001, "unknown": 1.}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported NIfTI spatial unit: {unit}")
    matrix = np.asarray(image.affine[:3, :3], dtype=float) * factor
    spacing = np.linalg.norm(matrix, axis=0)
    if not np.isfinite(image.affine).all() or np.any(spacing <= 0):
        raise ValueError("Invalid spatial affine for root traits")
    axes = matrix / spacing
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
        raise ValueError("Root traits require orthogonal voxel axes; resample a sheared image first")
    return matrix, spacing, unit == "unknown"


def growth_direction(image, settings):
    matrix, _, _ = geometry(image, settings.assume_mm)
    direction = matrix[:, settings.top_axis].copy()
    direction /= np.linalg.norm(direction)
    return -direction if settings.top_is_high else direction


def growth_axis(matrix, direction):
    """Map the original image's physical growth direction to a reoriented SR grid."""
    axes = matrix / np.linalg.norm(matrix, axis=0)
    projections = axes.T @ direction
    axis = int(np.argmax(np.abs(projections)))
    if not np.isclose(abs(projections[axis]), 1., atol=1e-5):
        raise ValueError("Growth direction is not aligned with a mask voxel axis")
    return axis, bool(projections[axis] > 0)


def extract_paths(skeleton, spacing, top_axis=2, top_is_low=True, min_branch_length=5.):
    """Preserve the supplied greedy tracing rule without repeated full-volume scans."""
    coords = np.argwhere(skeleton)
    labels = np.zeros(skeleton.shape, dtype=np.uint32)
    lengths, types = {}, {}
    if not len(coords):
        return labels, lengths, types
    depths = coords[:, top_axis] * (1 if top_is_low else -1)
    # argwhere is lexicographic; stable sorting preserves the original tie rule.
    order = np.argsort(-depths, kind="stable")
    remaining = skeleton.astype(bool).copy()
    for index in order:
        current = tuple(coords[index])
        if not remaining[current]:
            continue
        path = []
        connected = False
        while True:
            path.append(current)
            remaining[current] = False
            lo = np.maximum(0, np.asarray(current) - 1)
            hi = np.minimum(skeleton.shape, np.asarray(current) + 2)
            window = tuple(slice(a, b) for a, b in zip(lo, hi))
            if np.any(labels[window]):
                connected = True
                break
            neighbors = np.argwhere(remaining[window]) + lo
            if not len(neighbors):
                break
            neighbor_depth = neighbors[:, top_axis] * (1 if top_is_low else -1)
            current = tuple(neighbors[int(np.argmin(neighbor_depth))])
        if len(path) < 2:
            continue
        points = np.asarray(path)
        length = float(np.linalg.norm(np.diff(points, axis=0) * spacing, axis=1).sum())
        if lengths and length < min_branch_length:
            continue
        branch_id = len(lengths) + 1
        labels[tuple(points.T)] = branch_id
        lengths[branch_id] = length
        types[branch_id] = "lateral" if connected and branch_id > 1 else "dominant"
    return labels, lengths, types


def filter_dominant(labels, lengths, types, settings):
    dominant = [bid for bid in lengths if types[bid] == "dominant"]
    if len(dominant) <= 1:
        return labels, lengths, types
    longest = max(dominant, key=lengths.get)
    threshold = max(settings.dominant_min_length,
                    settings.dominant_min_fraction * lengths[longest])
    removed = {bid for bid in dominant if bid != longest and lengths[bid] < threshold}
    if removed:
        labels[np.isin(labels, list(removed))] = 0
    return (labels, {k: v for k, v in lengths.items() if k not in removed},
            {k: v for k, v in types.items() if k not in removed})


def assign_voxels(labels, mask, spacing):
    if not np.any(labels):
        return np.zeros(mask.shape, dtype=np.uint32)
    indices = ndimage.distance_transform_edt(labels == 0, sampling=spacing,
                                           return_distances=False, return_indices=True)
    return labels[tuple(indices)] * mask


def flush_angle(coords, matrix, direction, local_length):
    if len(coords) < 2:
        return np.nan
    points = coords @ matrix.T
    origin = points[int(np.argmin(points @ direction))]
    distances = np.linalg.norm(points - origin, axis=1)
    local = points[distances <= local_length]
    if len(local) < 3:
        local = points[np.argsort(distances, kind="stable")[:min(5, len(points))]]
    _, singular, vectors = np.linalg.svd(local - local.mean(axis=0), full_matrices=False)
    # No unique principal direction: leave the angle undefined rather than inventing one.
    if singular[0] <= 1e-12 or np.isclose(singular[0], singular[1], rtol=1e-7):
        return np.nan
    branch = vectors[0]
    outward = local[int(np.argmax(np.linalg.norm(local - origin, axis=1)))] - origin
    if np.dot(branch, outward) < 0:
        branch = -branch
    return float(np.degrees(np.arccos(np.clip(branch @ direction, -1., 1.))))


CASE_COLUMNS = [
    "case_id", "segmentation", "mask_file", "status", "input_voxel_count",
    "analyzed_voxel_count", "num_components", "mask_volume_mm3", "whole_tree_volume_mm3",
    "unassigned_volume_mm3", "num_branches", "num_branches_raw", "num_removed_by_dominant_filter",
    "total_branch_length_mm", "mean_branch_length_mm", "mean_branch_thickness_mm",
    "median_branch_thickness_mm", "mean_flush_angle_deg", "median_flush_angle_deg",
    "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "mask_top_axis", "mask_top_is_high",
    "units_assumed_mm",
]
BRANCH_COLUMNS = [
    "case_id", "segmentation", "branch_id", "branch_type", "branch_length_mm",
    "branch_mean_thickness_mm", "branch_median_thickness_mm", "branch_flush_angle_deg",
    "skeleton_voxel_count", "branch_volume_mm3",
]


def analyze_file(path, case_id, segmentation, settings, direction=None, mask_file=None):
    settings.validate()
    image = nib.load(path)
    matrix, spacing, assumed = geometry(image, settings.assume_mm)
    direction = growth_direction(image, settings) if direction is None else direction
    axis, is_low = growth_axis(matrix, direction)
    values = np.asanyarray(image.dataobj)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"Traits require a finite binary mask (0=background, 1=root): {path}")
    mask = values.astype(bool)
    del values
    voxel_volume = float(np.prod(spacing))  # Geometry validation has excluded shear.
    components, count = ndimage.label(mask)  # 6-connectivity, as in the supplied script.
    summary = dict.fromkeys(CASE_COLUMNS, np.nan)
    summary.update(case_id=case_id, segmentation=segmentation,
                   mask_file=str(mask_file or path), status="empty_mask",
                   input_voxel_count=int(mask.sum()), num_components=int(count),
                   mask_volume_mm3=float(mask.sum() * voxel_volume),
                   num_branches=0, num_branches_raw=0, num_removed_by_dominant_filter=0,
                   total_branch_length_mm=0., mask_top_axis=axis, mask_top_is_high=not is_low,
                   spacing_x_mm=spacing[0], spacing_y_mm=spacing[1], spacing_z_mm=spacing[2],
                   units_assumed_mm=assumed)
    if count and not settings.no_lcc:
        counts = np.bincount(components.ravel())
        counts[0] = 0
        mask = ndimage.binary_fill_holes(components == int(np.argmax(counts)))
    del components
    summary["analyzed_voxel_count"] = int(mask.sum())
    summary["whole_tree_volume_mm3"] = float(mask.sum() * voxel_volume)
    summary["unassigned_volume_mm3"] = summary["whole_tree_volume_mm3"]
    if not np.any(mask):
        return summary, []
    # Crop to the foreground bounds and pad with background for correct border EDT.
    bounds = ndimage.find_objects(mask.astype(np.uint8))[0]
    mask = np.pad(mask[bounds], 1)
    skel = skeletonize(mask, method="lee")
    labels, lengths, types = extract_paths(skel, spacing, axis, is_low, settings.min_branch_length)
    summary["num_branches_raw"] = len(lengths)
    labels, lengths, types = filter_dominant(labels, lengths, types, settings)
    summary["num_removed_by_dominant_filter"] = summary["num_branches_raw"] - len(lengths)
    if not lengths:
        summary["status"] = "no_retained_branches"
        return summary, []
    parsed = assign_voxels(labels, mask, spacing)
    volumes = np.bincount(parsed.ravel())
    summary["unassigned_volume_mm3"] = float(np.count_nonzero(mask & (parsed == 0)) * voxel_volume)
    del parsed
    distances = ndimage.distance_transform_edt(mask, sampling=spacing)
    coords = np.argwhere(labels)
    ids = labels[tuple(coords.T)]
    rows = []
    for bid, length in lengths.items():
        points = coords[ids == bid]
        diameters = 2. * distances[tuple(points.T)]
        rows.append(dict(case_id=case_id, segmentation=segmentation, branch_id=bid,
                         branch_type=types[bid], branch_length_mm=length,
                         branch_mean_thickness_mm=float(diameters.mean()),
                         branch_median_thickness_mm=float(np.median(diameters)),
                         branch_flush_angle_deg=flush_angle(points, matrix, direction, settings.flush_angle_local_length),
                         skeleton_voxel_count=len(points), branch_volume_mm3=float(volumes[bid] * voxel_volume)))
    summary.update(status="ok", num_branches=len(rows), total_branch_length_mm=sum(lengths.values()))
    for destination, source, reducer in (
        ("mean_branch_length_mm", "branch_length_mm", np.mean),
        ("mean_branch_thickness_mm", "branch_mean_thickness_mm", np.mean),
        ("median_branch_thickness_mm", "branch_median_thickness_mm", np.median),
        ("mean_flush_angle_deg", "branch_flush_angle_deg", np.mean),
        ("median_flush_angle_deg", "branch_flush_angle_deg", np.median),
    ):
        numbers = [r[source] for r in rows if np.isfinite(r[source])]
        summary[destination] = float(reducer(numbers)) if numbers else np.nan
    return summary, rows


def csv_paths(output):
    return [Path(output) / "statistics" / name for name in ("case_level_metrics.csv", "branch_level_metrics.csv")]


def write_statistics(output, cases, branches):
    for path, columns, rows in zip(csv_paths(output), (CASE_COLUMNS, BRANCH_COLUMNS), (cases, branches)):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".csv.tmp")
        try:
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                                     for k, v in row.items()})
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
