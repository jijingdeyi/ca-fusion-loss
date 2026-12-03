from PIL import Image
import os
import argparse
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn

from torch.utils.data import DataLoader

from metafusion_net import FusionNet, _weights_init
from Ufuser import Ufuser
from config import TEST_PATH
from dataset import Hinet_Dataset, val_transform
from rgb2ycbcr import RGB2YCrCb, YCrCb2RGB


warnings.filterwarnings('ignore')


def infer_backbone(state: dict) -> str:
    keys = list(state.keys())
    if any(k.startswith("V_en_") or k.startswith("I_en_") for k in keys):
        return "ufuser"
    return "metafusion"


def load_metafusion(state: dict, device: torch.device) -> torch.nn.Module:
    class MetaFusionInferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = FusionNet(block_num=3, feature_out=False)
            self.fusion.apply(_weights_init)

        def forward(self, ir: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
            x = torch.cat([ir, vi, torch.abs(ir - vi), torch.max(ir, vi)], dim=1)
            _, weights = self.fusion(x)  # [B,2,H,W]
            weights = torch.softmax(weights, dim=1)
            fused = weights[:, 0:1, :, :] * ir + weights[:, 1:2, :, :] * vi
            return fused.clamp(0.0, 1.0)

    model = MetaFusionInferModel().to(device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        if any(k.startswith("fusion.") for k in state.keys()):
            trimmed = {k[len("fusion."):]: v for k, v in state.items() if k.startswith("fusion.")}
            model.fusion.load_state_dict(trimmed, strict=True)
        else:
            model.fusion.load_state_dict(state, strict=True)
    return model


def load_model(checkpoint_path: str, device: torch.device, backbone: str = "auto") -> torch.nn.Module:
    state = torch.load(checkpoint_path, map_location=device)
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint type: {type(state)}")
    if backbone == "auto":
        backbone = infer_backbone(state)
    print(f"Using backbone: {backbone}")

    if backbone == "ufuser":
        model = Ufuser().to(device)
        model.load_state_dict(state, strict=True)
    elif backbone == "metafusion":
        model = load_metafusion(state, device)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    model.eval()
    return model


def _ensure_vis_rgb(image_vis: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel visible image to 3 channels for RGB2YCrCb."""
    if image_vis.dim() != 4:
        raise ValueError(f"image_vis must be [B,C,H,W], got shape={tuple(image_vis.shape)}")
    c = image_vis.size(1)
    if c == 1:
        return image_vis.expand(-1, 3, -1, -1).contiguous()
    if c == 3:
        return image_vis
    raise ValueError(f"visible image must have 1 or 3 channels, got C={c}")


def _align_ir_vis_spatial(image_ir: torch.Tensor, image_vis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly resize the visible image when its height or width differs from infrared."""
    _, _, hi, wi = image_ir.shape
    _, _, hv, wv = image_vis.shape
    if (hi, wi) == (hv, wv):
        return image_ir, image_vis
    image_vis = F.interpolate(
        image_vis, size=(hi, wi), mode="bilinear", align_corners=False
    )
    return image_ir, image_vis


def _pad_hw_to_multiple(x: torch.Tensor, mult: int = 8) -> tuple[torch.Tensor, int, int]:
    """Pad H and W up to a multiple of `mult`. Returns (padded, original H, original W)."""
    _, _, h, w = x.shape
    pad_h = (-h) % mult
    pad_w = (-w) % mult
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    # F.pad order is (left, right, top, bottom), i.e. W then H.
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def fuse_batch(model, image_ir, image_vis, device: torch.device, ufuser_call="named"):
    """Fuse one batch. Input is visible Y plus infrared; chroma is copied from visible.

    Grayscale visible images, small IR/VIS size mismatches, and sizes that are
    not multiples of 8 are handled here. `ufuser_call="named"` calls
    `model(IR, VIS_Y)` (paper tables). `ufuser_call="paper"` swaps the arguments.
    """
    image_vis = image_vis.to(device)
    image_ir = image_ir.to(device)

    image_vis = _ensure_vis_rgb(image_vis)
    image_ir, image_vis = _align_ir_vis_spatial(image_ir, image_vis)

    # RGB -> YCrCb
    image_vis_ycrcb = RGB2YCrCb(image_vis)
    image_vis_y = image_vis_ycrcb[:, 0:1, :, :]

    image_ir, h0, w0 = _pad_hw_to_multiple(image_ir, 8)
    image_vis_y, _, _ = _pad_hw_to_multiple(image_vis_y, 8)
    image_vis_ycrcb, _, _ = _pad_hw_to_multiple(image_vis_ycrcb, 8)

    with torch.no_grad():
        use_paper = ufuser_call == "paper" and isinstance(model, Ufuser)
        if use_paper:
            fused_y = model(image_vis_y, image_ir)
        else:
            fused_y = model(image_ir, image_vis_y)
        fused_y = fused_y[:, :, :h0, :w0]
        fused_y_clamped = fused_y.clamp(0, 1)

        cr = image_vis_ycrcb[:, 1:2, :h0, :w0]
        cb = image_vis_ycrcb[:, 2:3, :h0, :w0]
        fused_ycrcb = torch.cat([fused_y_clamped, cr, cb], dim=1)  # [B,3,h0,w0]
        fused_rgb = YCrCb2RGB(fused_ycrcb).clamp(0, 1)

    return fused_rgb


def save_tensor_as_image(tensor: torch.Tensor, save_path: str):
    """Save a [3,H,W] tensor in [0, 1] as an 8-bit PNG."""
    tensor = tensor.detach().cpu().clamp(0, 1)
    np_img = tensor.numpy()
    np_img = (np_img * 255.0).round().astype(np.uint8)  # [3,H,W]
    np_img = np.transpose(np_img, (1, 2, 0))            # [H,W,3]
    img = Image.fromarray(np_img)
    img.save(save_path)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint_path = args.checkpoint

    print(f'Loading model from: {checkpoint_path}')
    print(f'ufuser_call={args.ufuser_call}')
    model = load_model(checkpoint_path, device, backbone=args.backbone)

    os.makedirs(args.outdir, mode=0o777, exist_ok=True)

    loader = DataLoader(
        Hinet_Dataset(transforms_=val_transform, data_path=args.data_path),
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )
    total = len(loader)
    if total == 0:
        raise FileNotFoundError(f"No ir/vi pairs under {args.data_path}")
    ir_files = loader.dataset.files1

    print(f'Start fusion: {total} pairs from {args.data_path}')
    start_time = time.time()

    for idx, (image_ir, image_vis) in enumerate(loader):
        fused_rgb = fuse_batch(
            model, image_ir, image_vis, device, ufuser_call=args.ufuser_call
        )  # [1,3,H,W]
        fused_img = fused_rgb[0]  # [3,H,W]

        # Save under the infrared filename when the loader exposes it.
        if ir_files is not None and idx < len(ir_files):
            ir_path = ir_files[idx]
            basename = os.path.basename(ir_path)
        else:
            basename = f"{idx:06d}.png"
        save_path = os.path.join(args.outdir, basename)

        save_tensor_as_image(fused_img, save_path)

        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            print(f'[{idx+1}/{total}] saved: {save_path}')

    elapsed = time.time() - start_time
    print(f'Fusion finished! Total time: {elapsed:.2f}s')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outdir",
        default="results/MSRS/ours",
        type=str,
        help="Directory for fused images.",
    )
    parser.add_argument(
        "--data-path",
        default=TEST_PATH,
        type=str,
        help="Folder that contains ir/ and vi/ with matching filenames.",
    )
    parser.add_argument(
        "--checkpoint",
        default="model/ours-best.pth",
        type=str,
        help="Checkpoint path. Released weights are in model/.",
    )
    parser.add_argument(
        "--backbone",
        default="auto",
        choices=["auto", "ufuser", "metafusion"],
        help="auto: infer from checkpoint keys",
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument(
        "--ufuser-call",
        dest="ufuser_call",
        type=str,
        default="named",
        choices=["named", "paper"],
        help="named: model(IR, VIS_Y), used by the released weights. paper: model(VIS_Y, IR).",
    )

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)


