import argparse
import json
import torch.nn as nn

from dataset import trainloader, valloader, TRAIN_PATH
import datetime
import time
import logging
import os
import glob
from logger import setup_logger
from loss_v3 import fusion_loss_mef
import torch
from torch.utils.tensorboard import SummaryWriter
import warnings
from rgb2ycbcr import RGB2YCrCb, YCrCb2RGB
import random

from metric import (
    VIF_function,
    Qabf_function,
    MI_function,
    SCD_function,
    SSIM_function,
)
from metafusion_net import FusionNet, _weights_init
from reconet import Fuser
from Ufuser import Ufuser


import numpy as np
from PIL import Image

warnings.filterwarnings('ignore')

# Fixed TensorBoard previews from the training folder. The split does not affect them.
PREVIEW_IMAGE_IDS = {"00917N", "01185N", "01154N", "00326D", "00328D"}
W_INT = 20.0
EMA_DECAY = 0.999


class ModelEMA:
    """Exponential moving average of a state dict. Protocol U reports this copy."""

    def __init__(self, model, decay=EMA_DECAY):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        decay = self.decay
        with torch.no_grad():
            for key, value in model.state_dict().items():
                if torch.is_floating_point(value):
                    self.shadow[key].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
                else:
                    self.shadow[key].copy_(value)

def seed_everything(seed=3407):
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_preview_tensor(image_vis, image_ir, fused_y, image_vis_ycrcb=None,
                        Mbloom=None, Mhalo=None):
    """
    Create preview tensor with RGB images: [VIS | IR | FUSED_RGB]
    
    Args:
        image_vis: RGB visible image [B, 3, H, W]
        image_ir: IR image [B, 1, H, W]
        fused_y: Fused Y channel [B, 1, H, W]
        image_vis_ycrcb: Optional YCrCb visible image [B, 3, H, W]
    """
    vis = image_vis[0].detach().cpu().clamp(0, 1)  # [3, H, W]
    ir = image_ir[0].detach().cpu().clamp(0, 1)    # [1, H, W]
    
    # Repeat a one-channel infrared image so it can sit beside RGB panels.
    if ir.shape[0] == 1:
        ir = ir.repeat(3, 1, 1)
    
    # Convert fused Y to RGB using original CrCb channels
    if image_vis_ycrcb is not None:
        fused_ycrcb = torch.cat([
            fused_y[0:1].detach().cpu().clamp(0, 1),
            image_vis_ycrcb[0:1, 1:2].detach().cpu(),  # Cr
            image_vis_ycrcb[0:1, 2:3].detach().cpu()   # Cb
        ], dim=1)
        fused_rgb = YCrCb2RGB(fused_ycrcb).squeeze(0).clamp(0, 1)
    else:
        # Fallback: convert grayscale to RGB
        fused_rgb = fused_y[0].detach().cpu().clamp(0, 1)
        if fused_rgb.shape[0] == 1:
            fused_rgb = fused_rgb.repeat(3, 1, 1)

    # Copy a one-channel mask to three channels for the preview strip.
    def mask_to_rgb(mask):
        # mask: [B,1,H,W]
        m = mask[0].detach().cpu().clamp(0, 1)  # [1, H, W]
        if m.shape[0] == 1:
            m = m.repeat(3, 1, 1)               # [3, H, W]
        return m

    if (Mbloom is not None) and (Mhalo is not None):
        # IR | VIS | washout mask | halo mask | fused RGB
        preview = torch.cat(
            [ir, vis, mask_to_rgb(Mbloom), mask_to_rgb(Mhalo), fused_rgb], dim=2
        )
    else:
        preview = torch.cat([vis, ir, fused_rgb], dim=2)

    return preview


def build_fixed_previews_from_train_path(train_path, preview_ids):
    """Load the fixed preview pairs from the training folder."""
    samples = []
    for sample_id in sorted(preview_ids):
        ir_candidates = sorted(glob.glob(os.path.join(train_path, "ir", f"{sample_id}.*")))
        vi_candidates = sorted(glob.glob(os.path.join(train_path, "vi", f"{sample_id}.*")))
        if not ir_candidates or not vi_candidates:
            continue
        ir_path, vi_path = ir_candidates[0], vi_candidates[0]
        image_ir = np.array(Image.open(ir_path).convert('L')).astype(np.float32) / 255.0
        image_vi = np.array(Image.open(vi_path).convert('RGB')).astype(np.float32) / 255.0
        ir_tensor = torch.from_numpy(image_ir).unsqueeze(0)                  # [1,H,W]
        vi_tensor = torch.from_numpy(image_vi).permute(2, 0, 1).contiguous() # [3,H,W]
        samples.append((sample_id, ir_tensor, vi_tensor))
    return samples


def build_train_model(backbone="ufuser"):
    """Build a backbone. U-fuser is the paper default. ReCoNet and MetaFusion use the same loss.

    MetaFusion uses the fused-image head: the last 1x1 convolution has one output channel.
    """
    if backbone == "ufuser":
        return Ufuser()

    if backbone == "reconet":
        class ReCoNetTrain(nn.Module):
            def __init__(self):
                super().__init__()
                self.fuser = Fuser()

            def forward(self, ir: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
                return self.fuser(torch.cat([ir, vi], dim=1))

        return ReCoNetTrain()

    if backbone != "metafusion":
        raise ValueError(f"Unknown backbone: {backbone}")

    class MetaFusionImage(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = FusionNet(block_num=3, feature_out=False)
            self.fusion.block2[10] = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0)
            self.fusion.apply(_weights_init)

        def forward(self, ir: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
            x = torch.cat([ir, vi, torch.abs(ir - vi), torch.max(ir, vi)], dim=1)
            _features, fused = self.fusion(x)
            return fused

    return MetaFusionImage()


def net_trainable_params(train_model, backbone):
    if backbone == "metafusion":
        # MetaConv2d weights are exposed via fusion.params(), not model.parameters().
        return list(train_model.fusion.params())
    return list(train_model.parameters())


def forward_fused_y(model, image_ir, image_vis_y):
    """Fuse infrared and visible luminance. Every released weight uses this argument order."""
    return model(image_ir, image_vis_y).clamp(0.0, 1.0)


def snapshot_loss_hparams(train_loss):
    return {
        "q_bright": float(train_loss.q_bright),
        "delta": float(train_loss.delta),
        "w_l1": float(train_loss.w_l1),
        "w_grad": float(train_loss.w_grad),
        "lambda_halo": float(train_loss.lambda_halo),
        "lambda_washout": float(train_loss.lambda_washout),
    }


def train(logger, exp_name=None, tb_root='./logs/tensorboard', tb_image_every=1,
          backbone="ufuser", protocol="q", lambda_halo=1.0, lambda_washout=0.5,
          q_bright=0.90, epochs=200):

    lr_start = 5e-4
    model_path = './model'
    model_path = os.path.join(model_path)
    os.makedirs(model_path, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_model = build_train_model(backbone)
    train_model.to(device)
    train_model.train()

    train_loss = fusion_loss_mef(
        lambda_halo=lambda_halo, lambda_washout=lambda_washout, q_bright=q_bright
    )
    train_loss.to(device)
    net_params = net_trainable_params(train_model, backbone)

    optimizer = torch.optim.Adam(net_params, lr=lr_start)
    # Protocol Q selects the checkpoint with validation Qabf and steps a plateau schedule.
    # Protocol U runs a fixed cosine for `epochs` and keeps the last weights plus an EMA.
    if protocol == "q":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.75, patience=2, min_lr=1e-6
        )
        ema = None
    elif protocol == "u":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
        ema = ModelEMA(train_model, decay=EMA_DECAY)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    epoch = epochs

    st = glob_st = time.time()
    val_best_score = 0.0
    patience_max = 20
    patience = 0
    
    # One id for the log file, TensorBoard directory, and checkpoint names.
    if exp_name is None:
        exp_id = time.strftime("%Y%m%d-%H%M%S")
    else:
        exp_id = exp_name
    best_model_path = None
    tb_log_dir = os.path.join(os.path.abspath(tb_root), exp_id)
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)
    logger.info(f'Train start! Experiment: {exp_id}')
    logger.info("protocol=%s, backbone=%s, epochs=%s, train_batch=%s",
                protocol, backbone, epoch, getattr(trainloader, "batch_size", None))
    logger.info("Forward is model(IR, VIS_Y).")
    selection = "validation Qabf, plateau LR, early stop" if protocol == "q" else "cosine LR, last epoch and EMA, validation is not used"
    logger.info(
        "loss_v3: max-intensity and max-gradient, no SSIM, fixed regional weights. "
        "w_l1=%.2f, w_grad=%.2f, lambda_halo=%.3f, lambda_washout=%.3f, "
        "q_bright=%.2f, delta=%.3f. Selection: %s.",
        train_loss.w_l1,
        train_loss.w_grad,
        train_loss.lambda_halo,
        train_loss.lambda_washout,
        train_loss.q_bright,
        train_loss.delta,
        selection,
    )
    cov = max(1.0 - train_loss.q_bright, 1e-6)
    logger.info(
        "Per-pixel pull vs intensity on candidate pixels is about "
        "halo=%.2fx, washout=%.2fx  (lambda / (w_l1 * (1-q)), q=%.2f).",
        train_loss.lambda_halo / (train_loss.w_l1 * cov),
        train_loss.lambda_washout / (train_loss.w_l1 * cov),
        train_loss.q_bright,
    )

    fixed_preview_samples = build_fixed_previews_from_train_path(TRAIN_PATH, PREVIEW_IMAGE_IDS)
    found_ids = {sid for sid, _, _ in fixed_preview_samples}
    missing_ids = PREVIEW_IMAGE_IDS - found_ids
    logger.info(f"Fixed TRAIN_PATH previews found: {sorted(found_ids)}")
    if missing_ids:
        logger.info(f"Fixed TRAIN_PATH previews missing: {sorted(missing_ids)}")

    try:
        for epo in range(epoch):
            current_lr = optimizer.param_groups[0]['lr']
            
            epoch_losses = []
            epoch_loss_dict = {
                'loss_grad': [],
                'loss_l1': [],
                'loss_reg': [],
                'mask_cov': [],
            }
            
            for it, (image_ir, image_vis) in enumerate(trainloader):
                
                train_model.train()

                image_vis = image_vis.to(device)
                image_ir = image_ir.to(device)
                image_vis_ycrcb = RGB2YCrCb(image_vis)

                logits = forward_fused_y(
                    train_model,
                    image_ir,
                    image_vis_ycrcb[:, 0:1, :, :],
                )

                if it == 0:
                    with torch.no_grad():
                        fused_min = logits.min().item()
                        fused_max = logits.max().item()
                        fused_mean = logits.mean().item()
                        ir_mean = image_ir.mean().item()
                        vis_mean = image_vis_ycrcb[:, 0:1, :, :].mean().item()
                    writer.add_scalar('train/fused_min', fused_min, epo + 1)
                    writer.add_scalar('train/fused_max', fused_max, epo + 1)
                    writer.add_scalar('train/fused_mean', fused_mean, epo + 1)
                    writer.add_scalar('train/ir_mean', ir_mean, epo + 1)
                    writer.add_scalar('train/vis_mean', vis_mean, epo + 1)
                    if fused_max < 1e-3:
                        logger.warning(
                            f"Epoch {epo+1}: fused output near zero (min={fused_min:.4g}, "
                            f"max={fused_max:.4g}, mean={fused_mean:.4g})"
                        )
                
                optimizer.zero_grad()

                loss_total, loss_grad, loss_l1, loss_reg, mask_cov = train_loss(
                    image_ir, image_vis_ycrcb[:, 0:1, :, :], logits
                )
                loss = loss_total
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"Loss is NaN or Inf at epoch {epo}, iter {it}, skipping...")
                    continue
                
                # Accumulate this iteration for the epoch mean.
                epoch_losses.append(loss.item())
                epoch_loss_dict['loss_grad'].append(float(loss_grad.detach().cpu()))
                epoch_loss_dict['loss_l1'].append(float(loss_l1.detach().cpu()))
                epoch_loss_dict['loss_reg'].append(float(loss_reg.detach().cpu()))
                epoch_loss_dict['mask_cov'].append(float(mask_cov.detach().cpu()))
                
                loss.backward()
                
                # Clip gradients. The paper uses a maximum norm of 1.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    net_params,
                    max_norm=1.0,
                )
                
                optimizer.step()
                if ema is not None:
                    ema.update(train_model)
                
                ed = time.time()
                t_intv, glob_t_intv = ed - st, ed - glob_st
                now_it = len(trainloader) * epo + it + 1
                eta = int((len(trainloader) * epoch - now_it)
                          * (glob_t_intv / (now_it)))
                eta = str(datetime.timedelta(seconds=eta))
                
                # Log every 50 iterations.
                if now_it % 50 == 0:
                    logger.info(f"Epoch {epo+1}/{epoch}, Iter {it+1}/{len(trainloader)}, "
                              f"loss: {loss.item():.4f}, eta: {eta}")
                st = ed
            
            # Epoch training loss.
            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
            avg_loss_dict = {key: sum(vals) / len(vals) if vals else 0.0 
                            for key, vals in epoch_loss_dict.items()}
            logger.info(f"Epoch {epo+1}/{epoch} - Train Loss: {avg_epoch_loss:.4f} "
                        f"(l1: {avg_loss_dict['loss_l1']:.4f}, "
                        f"grad: {avg_loss_dict['loss_grad']:.4f}, "
                        f"reg: {avg_loss_dict['loss_reg']:.4f}, "
                        f"mask_cov: {avg_loss_dict['mask_cov']:.4f}, "
                        f"LR: {current_lr:.6f})")

            writer.add_scalar('train/loss', avg_epoch_loss, epo + 1)
            writer.add_scalar('train/loss_grad', avg_loss_dict['loss_grad'], epo + 1)
            writer.add_scalar('train/loss_l1', avg_loss_dict['loss_l1'], epo + 1)
            writer.add_scalar('train/loss_reg', avg_loss_dict['loss_reg'], epo + 1)
            writer.add_scalar('train/mask_cov', avg_loss_dict['mask_cov'], epo + 1)
            writer.add_scalar('train/lr', current_lr, epo + 1)
            writer.add_scalar('train/grad_norm', float(grad_norm), epo + 1)

            # Validation metrics are recorded for both protocols.
            # Protocol Q uses Qabf for the learning rate, the best checkpoint, and early stopping.
            # Protocol U does not.
            train_model.eval()
            total_mi = 0.0
            total_qabf = 0.0
            total_scd = 0.0
            total_vif = 0.0
            total_ssim = 0.0
            val_count = 0
            
            with torch.no_grad():
                for it, (image_ir, image_vis) in enumerate(valloader):
                    image_vis = image_vis.to(device)
                    image_ir = image_ir.to(device)
                    image_vis_ycrcb = RGB2YCrCb(image_vis)
                    image_vis_y = image_vis_ycrcb[:, 0:1, :, :]

                    fused = forward_fused_y(train_model, image_ir, image_vis_y)
                    fused_clamped = fused.clamp(0, 1)

                    if tb_image_every > 0 and (epo % tb_image_every == 0) and it < 3:
                        preview = make_preview_tensor(
                            image_vis, image_ir, fused_clamped, image_vis_ycrcb,
                            Mbloom=train_loss.get_M_washout_mask(image_ir, image_vis_y),
                            Mhalo=train_loss.get_M_halo_mask_union(image_ir, image_vis_y),
                        )
                        writer.add_image(f'val/preview_{it}', preview, epo + 1)
                        
                        if it == 0:
                            writer.add_scalar('val/fused_min', fused.min().item(), epo + 1)
                            writer.add_scalar('val/fused_max', fused.max().item(), epo + 1)
                            writer.add_scalar('val/fused_mean', fused.mean().item(), epo + 1)
                    
                    image_ir_np = (image_ir.squeeze().cpu().numpy() * 255.0).astype(np.float32)
                    image_vis_y_np = (image_vis_y.squeeze().cpu().numpy() * 255.0).astype(np.float32)
                    fused_np = (fused_clamped.squeeze().cpu().numpy() * 255.0).astype(np.float32)
                    
                    mi = MI_function(image_ir_np, image_vis_y_np, fused_np)
                    qabf = Qabf_function(image_ir_np, image_vis_y_np, fused_np)
                    scd = SCD_function(image_ir_np, image_vis_y_np, fused_np)
                    vif = VIF_function(image_ir_np, image_vis_y_np, fused_np)
                    ssim_val = SSIM_function(image_ir_np, image_vis_y_np, fused_np)

                    total_mi += mi
                    total_qabf += qabf
                    total_scd += scd
                    total_vif += vif
                    total_ssim += ssim_val
                    val_count += 1

            # Five validation scores are logged. Only protocol Q uses Qabf.
            avg_mi = total_mi / val_count
            avg_qabf = total_qabf / val_count
            avg_scd = total_scd / val_count
            avg_vif = total_vif / val_count
            avg_ssim = total_ssim / val_count
            val_score = float(avg_qabf)

            logger.info(
                f"Epoch {epo + 1} val raw metrics — "
                f"mi={avg_mi:.6f}, qabf={avg_qabf:.6f}, scd={avg_scd:.6f}, "
                f"vif={avg_vif:.6f}, ssim={avg_ssim:.6f}"
            )
            logger.info(
                f"Epoch {epo + 1} val_score (Qabf)={val_score:.6f}"
            )

            writer.add_scalar('val/mi', avg_mi, epo + 1)
            writer.add_scalar('val/qabf', avg_qabf, epo + 1)
            writer.add_scalar('val/scd', avg_scd, epo + 1)
            writer.add_scalar('val/vif', avg_vif, epo + 1)
            writer.add_scalar('val/ssim', avg_ssim, epo + 1)
            writer.add_scalar('val/score', val_score, epo + 1)

            # The same preview pairs every epoch, taken from the training folder.
            if tb_image_every > 0 and (epo % tb_image_every == 0):
                train_model.eval()
                with torch.no_grad():
                    for sample_id, ir_cpu, vis_cpu in fixed_preview_samples:
                        image_ir = ir_cpu.unsqueeze(0).to(device)
                        image_vis = vis_cpu.unsqueeze(0).to(device)
                        image_vis_ycrcb = RGB2YCrCb(image_vis)
                        image_vis_y = image_vis_ycrcb[:, 0:1, :, :]
                        fused = forward_fused_y(train_model, image_ir, image_vis_y)
                        preview = make_preview_tensor(
                            image_vis, image_ir, fused, image_vis_ycrcb,
                            Mbloom=train_loss.get_M_washout_mask(image_ir, image_vis_y),
                            Mhalo=train_loss.get_M_halo_mask_union(image_ir, image_vis_y),
                        )
                        writer.add_image(f'fixed_preview/{sample_id}', preview, epo + 1)

            if protocol == "u":
                scheduler.step()
                continue

            scheduler.step(val_score)
            if val_score > val_best_score:
                old_score = val_best_score
                val_best_score = val_score
                best_model_name = f'{exp_id}-{val_best_score:.6f}-best.pth'
                new_best_model_path = os.path.join(model_path, best_model_name)
                torch.save(train_model.state_dict(), new_best_model_path)
                if best_model_path is not None and best_model_path != new_best_model_path and os.path.exists(best_model_path):
                    os.remove(best_model_path)
                best_model_path = new_best_model_path
                hparams = snapshot_loss_hparams(train_loss)
                hparams.update({
                    "protocol": protocol,
                    "epoch": epo + 1,
                    "val_score": float(val_best_score),
                    "val_mi": float(avg_mi),
                    "val_qabf": float(avg_qabf),
                    "val_vif": float(avg_vif),
                    "model": best_model_name,
                })
                hparams_json_path = os.path.join(model_path, f"{exp_id}-best-hparams.json")
                with open(hparams_json_path, "w") as f:
                    json.dump(hparams, f, indent=2)
                logger.info("Best model updated: {} (score: {:.4f} -> {:.4f})".format(
                    best_model_name, old_score, val_best_score))
                patience = 0
            else:
                patience += 1
                logger.info(f"Val Qabf not improved. Patience: {patience}/{patience_max}")
                if patience >= patience_max:
                    logger.info("Early stopping triggered at epoch {}".format(epo + 1))
                    break
    finally:
        writer.close()
        hparams = snapshot_loss_hparams(train_loss)
        hparams["protocol"] = protocol
        last_model_path = os.path.join(model_path, f"{exp_id}-last.pth")
        torch.save(train_model.state_dict(), last_model_path)
        with open(os.path.join(model_path, f"{exp_id}-last-hparams.json"), "w") as f:
            json.dump(hparams, f, indent=2)
        logger.info("Saved last-epoch model: %s", last_model_path)
        if ema is not None:
            ema_path = os.path.join(model_path, f"{exp_id}-ema.pth")
            torch.save(ema.shadow, ema_path)
            logger.info("Saved EMA model: %s", ema_path)


def resolve_regional_weights(protocol, q_bright, lambda_halo, lambda_washout, pull):
    """Paper defaults: Ours_Q is (1, 0.5); Ours_U is unit pull, (2, 2) at q=0.90.

    An explicit weight is kept. --pull sets both weights to pull * 20 * (1 - q).
    """
    if pull is not None:
        weight = float(pull) * W_INT * (1.0 - q_bright)
        return weight, weight
    if protocol == "u":
        unit = W_INT * (1.0 - q_bright)
        return (unit if lambda_halo is None else lambda_halo,
                unit if lambda_washout is None else lambda_washout)
    return (1.0 if lambda_halo is None else lambda_halo,
            0.5 if lambda_washout is None else lambda_washout)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train with protocol Q (Qabf selection) or protocol U (unit-pull cosine)."
    )
    parser.add_argument("--protocol", choices=["q", "u"], default="q",
                        help="q: plateau LR and best validation Qabf. u: cosine, last epoch, and EMA.")
    parser.add_argument("--backbone", type=str, default="ufuser",
                        choices=["ufuser", "reconet", "metafusion"])
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--tag", type=str, default="",
                        help="Optional run-name suffix.")
    parser.add_argument("--lambda_halo", type=float, default=None,
                        help="Halo weight. Default is 1 for protocol Q and the unit-pull value for protocol U.")
    parser.add_argument("--lambda_washout", "--lambda_bloom", dest="lambda_washout",
                        type=float, default=None,
                        help="Washout weight. --lambda_bloom is the old flag name.")
    parser.add_argument("--pull", type=float, default=None,
                        help="Set both regional weights to pull * 20 * (1 - q). Protocol U uses pull=1.")
    parser.add_argument("--q-bright", dest="q_bright", type=float, default=0.90,
                        help="Intensity quantile for the halo and washout masks.")
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    seed_everything(2026)
    lambda_halo, lambda_washout = resolve_regional_weights(
        args.protocol, args.q_bright, args.lambda_halo, args.lambda_washout, args.pull
    )

    logpath = './logs'
    stamp = time.strftime("%Y%m%d-%H%M%S")
    auto_tag = [f"protocol-{args.protocol}"]
    if args.backbone != "ufuser":
        auto_tag.append(args.backbone)
    auto_tag.append(
        f"h{str(lambda_halo).replace('.', 'p')}-w{str(lambda_washout).replace('.', 'p')}"
    )
    if abs(args.q_bright - 0.90) > 1e-8:
        auto_tag.append(f"q{str(args.q_bright).replace('.', 'p')}")
    run_id = f"{stamp}-{args.tag}" if args.tag else f"{stamp}-{'-'.join(auto_tag)}"
    logger = logging.getLogger()
    setup_logger(logpath, run_id=run_id)
    train(
        logger,
        exp_name=run_id,
        tb_root=os.path.join(logpath, 'tensorboard'),
        tb_image_every=1,
        backbone=args.backbone,
        protocol=args.protocol,
        lambda_halo=lambda_halo,
        lambda_washout=lambda_washout,
        q_bright=args.q_bright,
        epochs=args.epochs,
    )
    logger.info("Train finish!")





