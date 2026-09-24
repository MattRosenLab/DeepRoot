"""SR with the original interpolation and intensity convention."""
import itertools
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from deeproot.sr_network import SRmodel
from deeproot.spatial import align_volume_to_ref, myzoom_torch
from deeproot.models import load_weights


def load_model(directory, device):
    artifact = load_weights(Path(directory) / "sr.pth")
    model = SRmodel(**artifact["architecture"])
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.to(device).eval()


def receptive_field_radius(model):
    # Longest path: head + two convolutions per block + body tail + output tail.
    # This architecture contains only stride-one convolutions and pointwise ops.
    return sum(layer.kernel_size[0] // 2 for layer in model.modules()
               if isinstance(layer, torch.nn.Conv3d))


@torch.inference_mode()
def predict_tiled(model, volume, device, tile_size=96):
    """Retain tile cores with a full receptive-field halo, including true boundaries.

    The volume and output stay on CPU. Only one tile is transferred to the device.
    A zero tile size requests the original full-volume forward pass.
    """
    if tile_size < 0:
        raise ValueError("tile size must be nonnegative")
    if tile_size == 0:
        return model(volume[None, None].to(device))[0, 0].cpu()
    halo = receptive_field_radius(model)
    shape = volume.shape
    result = torch.empty_like(volume, device="cpu")
    starts = list(itertools.product(*(range(0, n, tile_size) for n in shape)))
    for number, start in enumerate(starts, 1):
        end = tuple(min(s + tile_size, n) for s, n in zip(start, shape))
        lo = tuple(max(0, s - halo) for s in start)
        hi = tuple(min(n, e + halo) for e, n in zip(end, shape))
        read = tuple(slice(l, h) for l, h in zip(lo, hi))
        core = tuple(slice(s - l, e - l) for s, e, l in zip(start, end, lo))
        write = tuple(slice(s, e) for s, e in zip(start, end))
        print(f"SR tile {number}/{len(starts)}", flush=True)
        pred = model(volume[read][None, None].contiguous().to(device))[0, 0]
        result[write] = pred[core].cpu()
    return result


def robust_scale(volume, quantile):
    x = torch.nan_to_num(volume.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0)
    # NumPy handles >2**24 elements, beyond torch.quantile's supported input size.
    # Float32 quantile matches the original torch quantile interpolation convention.
    scale = max(float(np.quantile(x.numpy(), quantile)), 1e-8)
    return x / scale, scale


def resampled_affine(affine, factors):
    result = affine.copy()
    result[:3, :3] /= factors[None, :]
    result[:3, 3] -= result[:3, :3] @ (0.5 * (factors - 1))
    return result


def save_image(data, affine, source, output):
    header = source.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(data, affine, header)
    image.set_sform(affine, code=int(source.header["sform_code"]) or 1)
    # A sheared affine cannot be represented exactly by a qform.
    image.set_qform(affine, code=int(source.header["qform_code"]))
    nib.save(image, output)


def run_file(input_path, output_path, model, device, target_res=1.0,
             quantile=0.999, tile_size=96, clip_output=False, upscaled_path=None):
    if not np.isfinite(target_res) or target_res <= 0:
        raise ValueError("target resolution must be positive and finite")
    if not np.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError("normalization quantile must be in (0, 1]")
    source = nib.load(input_path)
    data = source.get_fdata(dtype=np.float32)
    if data.ndim not in (3, 4):
        raise ValueError(f"Expected a 3D or 4D NIfTI image: {input_path}")
    data, affine = align_volume_to_ref(data, source.affine, aff_ref=np.eye(4),
                                      return_aff=True, n_dims=3)
    factors = nib.affines.voxel_sizes(affine) / target_res
    new_shape = np.round(np.array(data.shape[:3]) * factors).astype(int)
    if np.any(new_shape < 1):
        raise ValueError("Target resolution would produce an empty spatial axis")
    if np.any(factors < 0.999):
        print("Warning: target resolution downsamples at least one axis", flush=True)
    output_affine = resampled_affine(affine, factors)
    frames = data[..., None] if data.ndim == 3 else data
    predictions = np.empty((*new_shape, frames.shape[-1]), dtype=np.float32)
    interpolated = np.empty_like(predictions) if upscaled_path else None
    for frame in range(frames.shape[-1]):
        print(f"SR frame {frame + 1}/{frames.shape[-1]}: {data.shape[:3]} -> {tuple(new_shape)}", flush=True)
        normalized, scale = robust_scale(torch.from_numpy(frames[..., frame].copy()), quantile)
        # CPU resampling avoids MPS-only operators and retains the original coordinate grid.
        upscaled = myzoom_torch(normalized, factors, device="cpu")
        pred = predict_tiled(model, upscaled, device, tile_size) * scale
        if clip_output:
            pred.clamp_min_(0)
        if not torch.isfinite(pred).all():
            raise RuntimeError("Super-resolution produced non-finite intensities")
        predictions[..., frame] = pred.numpy()
        if interpolated is not None:
            interpolated[..., frame] = upscaled.numpy() * scale
    if data.ndim == 3:
        predictions = predictions[..., 0]
        if interpolated is not None:
            interpolated = interpolated[..., 0]
    save_image(predictions, output_affine, source, output_path)
    if interpolated is not None:
        save_image(interpolated, output_affine, source, upscaled_path)
