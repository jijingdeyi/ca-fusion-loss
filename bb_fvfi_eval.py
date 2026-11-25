import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor

from config import ROOT, EVAL_DATASETS
from dataset import Hinet_Dataset, val_transform
from loss_v3 import fusion_loss_mef
from metric import MI_function, Qabf_function, SCD_function, VIF_function, SSIM_function
from rgb2ycbcr import RGB2YCrCb
from test_robust import fuse_batch, load_model, _ensure_vis_rgb, _align_ir_vis_spatial

def to_u8(t):
    return (t.detach().cpu().clamp(0,1).numpy()*255.0).astype(np.float32)

def y_from_rgb_pil(im):
    # im RGB uint8 -> Y in [0,1] torch Bx1xHxW
    t = to_tensor(im.convert('RGB')).unsqueeze(0)
    return RGB2YCrCb(t)[:,0:1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--mode', choices=['ckpt','official'], required=True)
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--official_name', default='')  # reconet or metafusion under sota
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--datasets', nargs='*', default=None)
    args = ap.parse_args()
    import os
    # respect externally set CUDA_VISIBLE_DEVICES (multi-GPU launch)
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss = fusion_loss_mef(q_bright=0.90, delta=0.0)
    model = None
    if args.mode == 'ckpt':
        model = load_model(str(ROOT/args.checkpoint), device, backbone='auto').eval()

    want = set(args.datasets) if args.datasets else None
    out = {'tag': args.tag, 'mode': args.mode, 'checkpoint': args.checkpoint,
           'official_name': args.official_name, 'datasets': {}}
    t0 = time.time()
    for ds_name, ds_path in EVAL_DATASETS:
        if want is not None and ds_name not in want:
            continue
        ds_path = Path(ds_path)
        loader = DataLoader(
            Hinet_Dataset(transforms_=val_transform, data_path=str(ds_path)),
            batch_size=1, shuffle=False, num_workers=0, drop_last=False,
        )
        ir_files = loader.dataset.files1
        official_dir = Path('/data/ykx/sota') / ds_name / args.official_name if args.mode=='official' else None
        # RoadScene/LLVIP subset naming: sota may use same stems
        totals = {k:0.0 for k in ('mi','qabf','scd','vif','ssim')}
        acc = {'absFVIS_halo':0.0,'absFIR_wash':0.0,'n_h':0,'n_w':0,'cov_h':0.0,'cov_w':0.0}
        n=0; missing=0
        with torch.no_grad():
            for idx,(image_ir,image_vis) in enumerate(loader):
                stem = Path(ir_files[idx]).stem
                image_vis_d = _ensure_vis_rgb(image_vis.to(device))
                image_ir_d, image_vis_d = _align_ir_vis_spatial(image_ir.to(device), image_vis_d)
                vis_y = RGB2YCrCb(image_vis_d)[:,0:1]
                if args.mode == 'ckpt':
                    fused_rgb = fuse_batch(model, image_ir, image_vis, device)
                    fused_y = RGB2YCrCb(fused_rgb)[:,0:1]
                else:
                    # try png/jpg
                    fp = None
                    for ext in ('.png','.jpg','.jpeg','.bmp'):
                        cand = official_dir / f'{stem}{ext}'
                        if cand.is_file():
                            fp = cand; break
                    if fp is None:
                        missing += 1
                        continue
                    fim = Image.open(fp)
                    # luminance: if gray use as Y; if rgb convert
                    if fim.mode == 'L':
                        fused_y = to_tensor(fim).unsqueeze(0).to(device)
                    else:
                        fused_y = y_from_rgb_pil(fim).to(device)
                    # align spatial to ir
                    if fused_y.shape[-2:] != image_ir_d.shape[-2:]:
                        fused_y = torch.nn.functional.interpolate(fused_y, size=image_ir_d.shape[-2:], mode='bilinear', align_corners=False)

                m_h = loss.get_M_halo_mask_union(image_ir_d, vis_y)[0,0].cpu().numpy() > 0.5
                m_w = loss.get_M_bloom_mask_union(image_ir_d, vis_y)[0,0].cpu().numpy() > 0.5
                f = fused_y[0,0].detach().cpu().numpy()
                ir = image_ir_d[0,0].detach().cpu().numpy()
                v = vis_y[0,0].detach().cpu().numpy()
                # globals on u8
                ir8, v8, f8 = (ir*255).astype(np.float32), (v*255).astype(np.float32), (np.clip(f,0,1)*255).astype(np.float32)
                totals['mi'] += MI_function(ir8,v8,f8)
                totals['qabf'] += Qabf_function(ir8,v8,f8)
                totals['scd'] += SCD_function(ir8,v8,f8)
                totals['vif'] += VIF_function(ir8,v8,f8)
                totals['ssim'] += SSIM_function(ir8,v8,f8)
                acc['cov_h'] += float(m_h.mean()); acc['cov_w'] += float(m_w.mean())
                if m_h.any():
                    acc['absFVIS_halo'] += float(np.abs(f-v)[m_h].mean()); acc['n_h'] += 1
                if m_w.any():
                    acc['absFIR_wash'] += float(np.abs(f-ir)[m_w].mean()); acc['n_w'] += 1
                n += 1
                if n % 50 == 0:
                    print(f'[{ds_name} {n}] {stem}', flush=True)
        if n==0:
            print(f'SKIP {ds_name} n=0 missing={missing}', flush=True)
            continue
        row = {k: totals[k]/n for k in totals}
        row.update({
            'n': n, 'missing': missing,
            'cov_halo': acc['cov_h']/n, 'cov_wash': acc['cov_w']/n,
            'absFVIS_halo': acc['absFVIS_halo']/max(acc['n_h'],1),
            'absFIR_wash': acc['absFIR_wash']/max(acc['n_w'],1),
            'n_halo': acc['n_h'], 'n_wash': acc['n_w'],
        })
        out['datasets'][ds_name] = row
        print(f"== {args.tag} {ds_name} n={n} MI={row['mi']:.3f} Q={row['qabf']:.3f} SCD={row['scd']:.3f} VIF={row['vif']:.3f} SSIM={row['ssim']:.3f} |F-V|_h={row['absFVIS_halo']:.4f} |F-I|_w={row['absFIR_wash']:.4f}", flush=True)
    out['seconds'] = time.time()-t0
    path = ROOT/'results'/'backbone_tables'/f'{args.tag}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print('wrote', path, 'in', out['seconds'], flush=True)

if __name__ == '__main__':
    main()
