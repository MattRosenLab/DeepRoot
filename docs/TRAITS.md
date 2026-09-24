# Root traits

The full pipeline writes two tables in `statistics/`:

- `case_level_metrics.csv`: two rows per input image, with `segmentation=raw`
  and `segmentation=sr` identifying the two masks.
- `branch_level_metrics.csv`: one row per retained skeleton path, identified by
  `case_id`, `segmentation`, and `branch_id`. IDs are local to each mask and do
  not identify corresponding branches between raw and SR predictions.

Lengths and thicknesses are in **mm**, volumes in **mm³**, and angles in degrees.
Known NIfTI units are converted to mm. Unknown spatial units require the explicit
`--assume-mm` option. Rotated, flipped, and anisotropic orthogonal grids are
supported. Sheared grids must first be resampled to orthogonal voxels.

## Definitions

| Field | Definition |
|---|---|
| `mask_volume_mm3` | All foreground voxels in the unmodified segmentation, multiplied by physical voxel volume. |
| `whole_tree_volume_mm3` | Foreground volume after the trait-only component and hole-filling step. |
| `num_branches` | Number of retained greedy skeleton paths after both length filters. |
| `total_branch_length_mm` | Sum of retained path lengths, using physical distances between successive voxel centers. |
| `branch_mean_thickness_mm` / `branch_median_thickness_mm` | Mean/median of twice the Euclidean distance to background at that branch's skeleton voxels. This is a voxel-based diameter estimate. |
| `branch_flush_angle_deg` | Angle between the local principal direction of the branch and the selected downward growth direction: 0° follows growth, 90° is perpendicular, 180° opposes growth. |
| `branch_volume_mm3` | Analyzed foreground volume assigned to the nearest retained skeleton branch using physical distance. |
| `unassigned_volume_mm3` | Analyzed foreground volume with no retained branch assignment. |

The case-level mean thickness is the **unweighted mean of branch mean thicknesses**.
The case-level median thickness is the **median of branch median thicknesses**.
Angle summaries are unweighted over branches with a defined angle. These preserve
the supplied script's aggregation convention; they are not voxel-weighted summaries.

Empty masks retain a CSV row with `status=empty_mask` and zero volumes/counts.
Masks without a retained path have `status=no_retained_branches`. Undefined means
and angles are blank cells. Branch CSVs always include headers, even with no rows.

## Method and defaults

1. Keep the largest **6-connected** foreground component and fill enclosed holes
   for trait analysis. `--no-lcc` keeps all original foreground components and
   disables hole filling. The saved segmentation masks are never modified.
2. Compute a Lee 3D skeleton. Starting from the deepest unassigned voxel, greedily
   trace 26-connected neighbors toward lower depth until reaching an assigned
   path or a local base. This is a heuristic path decomposition, not a globally
   optimal longest-path solver or a biological root-order classifier.
3. Keep the first traced path. Discard subsequent paths shorter than
   `--min-branch-length 5` mm, including disconnected fragments. A path needs at
   least two skeleton voxels. Paths joining an assigned path are called `lateral`;
   others are called `dominant`. Path length excludes the final gap to a previously
   assigned parent voxel, matching the supplied script.
4. If multiple dominant paths remain, keep the longest and remove others shorter
   than `max(--dominant-min-length 8, --dominant-min-fraction 0.25 × longest)` mm.
5. Assign analyzed root voxels to the nearest retained path. Pruned fragments can
   contribute volume to a retained branch, including across disconnected components.
6. For each branch, fit an SVD direction to skeleton coordinates within a
   `--flush-angle-local-length 10` mm radius of its shallowest voxel. If fewer
   than three points are in that radius, use up to the five nearest branch points.
   Orient the principal direction outward from the shallowest voxel. A non-unique
   principal direction gives a blank angle.

Branch counts, thicknesses, and angles depend on resolution, mask quality,
skeletonization, and filtering. Treat them as geometric estimates. They have
not been validated against botanical ground truth.

## Growth direction

The default follows the supplied script: the top is at **low indices along voxel
axis 2**. Set `--top-axis 0`, `1`, or `2` for another input-image axis, and use
`--top-is-high` when the root top is at high indices. These choices apply to each
original input image in a folder; use separate runs if specimens need different
axis settings.

For the full pipeline, the growth direction is converted to a physical direction
from the original input affine and carried into both masks. SR axis reordering
or flipping therefore does not silently change the angle reference. The CSV
records the corresponding `mask_top_axis` and `mask_top_is_high` for each mask.

## Analyze existing masks

No neural-network weights or Docker installation are needed for this command:

```bash
deeproot traits --input path/to/binary_masks --output outputs/traits \
  --segmentation-name raw --top-axis 2
```

Input masks must be 3D NIfTI files containing only **0 and 1**. The input folder
is read non-recursively. Standalone `traits` interprets the axis in each supplied
mask's voxel grid; when separately analyzing reoriented SR masks, use that grid's
corresponding axis and top side. Use a new output directory or `--overwrite`.

## Source and refinements

Adapted from the authors' `root_thickness_flush_angle_v3.1.py` (SHA-256
`1e83b5a97756aef42e3f20f822bba773d56e55102555a644ce70fc759fe28e9e`).
The supplied original is preserved locally outside the public inference package.

The integration removes the commented duplicate program and the unbounded process
pool, processes masks sequentially, and writes CSVs without intermediate label maps.
It retains the tracing and filtering defaults while fixing first-slice path loss,
using physical spacing for nearest-branch assignment, padding the mask for border
distance measurements, using 32-bit path labels, checking spatial units, and
preserving the physical growth direction across SR reorientation. A stable sorted
list replaces repeated full-volume depth scans. Consequently, corrected traits
can differ from the original script's output. Model inference is unchanged.
