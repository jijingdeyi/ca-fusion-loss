# Halo- and Washout-Aware Unsupervised IR–VIS Fusion

Code for **Rethinking Unsupervised Fusion Objectives: Mitigating Degradation Bias in Infrared-Visible Image Fusion**.

The loss is `loss_v3.py`. It keeps the usual global terms, L1 to \(\max(I, V)\) and L1 on the Sobel max-gradient, and adds two regional L1 corrections:

- **Halo:** where the visible image is bright and stronger than infrared, pull the fusion toward infrared.
- **Washout:** where infrared is bright and stronger than visible, pull the fusion toward visible.

Released weights are U-fuser trained on MSRS under protocol Q. The default is \(\lambda_h=1\), \(\lambda_w=0.5\), \(q=0.90\) (`model/ours-best.pth`). If you use this code, please cite the paper; see [CITATION.cff](CITATION.cff).

## Setup

```bash
conda create -n ivif-loss python=3.10
conda activate ivif-loss
pip install -r requirements.txt
cp .env.example .env
```

Edit `IVIF_DATA_ROOT` in `.env`. `config.py` reads that file. You can also export the variable in the shell.

## Data

Images are not included. Point `IVIF_DATA_ROOT` at MSRS ([download](https://github.com/Linfeng-Tang/MSRS)):

```
$IVIF_DATA_ROOT/MSRS/train/{ir,vi}    # training
$IVIF_DATA_ROOT/MSRS/test/{ir,vi}     # the folder used in the fuse example
```

Each `ir/` and `vi/` pair must use the same filenames.

## Weights

| File | \(\lambda_h\) | \(\lambda_w\) | What it is |
|---|---|---|---|
| `model/base.pth` | 0 | 0 | Intensity and gradient only |
| `model/halo-only.pth` | 1 | 0 | Halo term only |
| `model/washout-only.pth` | 0 | 0.5 | Washout term only |
| `model/ours-best.pth` | 1 | 0.5 | Both terms, the default |

All four use \(q=0.90\).

## Train

`train.py` implements the two recipes in the paper. Both use Adam at \(5\times 10^{-4}\), batch size 4, crop size 480, gradient clipping at 1.0, and seed 2026. The quantile is \(q=0.90\). The forward call is `model(IR, VIS_Y)`.

**Protocol Q** uses a plateau learning rate (factor 0.75, patience 2, minimum \(10^{-6}\)). The checkpoint and early stopping (patience 20) follow held-out validation Q\(_{abf}\). Ours\(_Q\) is \((\lambda_h,\lambda_w)=(1,0.5)\). Base\(_Q\) sets both weights to 0.

```bash
python train.py --protocol q --gpu 0
python train.py --protocol q --lambda_halo 0 --lambda_washout 0 --gpu 0
```

**Protocol U** uses a cosine schedule from \(5\times 10^{-4}\) to \(10^{-6}\) for 200 epochs. It saves the last epoch and an EMA with decay 0.999. Validation is logged and is not used for the learning rate, the checkpoint, or early stopping. With no weights given, both coefficients follow the unit-pull rule \(\lambda_h=\lambda_w=20\times(1-q)\), which is \((2,2)\) at \(q=0.90\). Base\(_U\) sets both weights to 0. `--pull 1` is the same unit-pull pair.

```bash
python train.py --protocol u --gpu 0
python train.py --protocol u --lambda_halo 0 --lambda_washout 0 --gpu 0
```

`--backbone` is `ufuser` (default), `reconet`, or `metafusion`. MetaFusion uses the fused-image head. Checkpoints are written to `model/`. `--lambda_bloom` is accepted as an alias of `--lambda_washout`.

## Fuse a folder

```bash
python fuse.py \
  --checkpoint model/ours-best.pth \
  --data-path $IVIF_DATA_ROOT/MSRS/test \
  --outdir results/MSRS/ours \
  --gpu 0
```

`--data-path` must contain `ir/` and `vi/`. Swap `--checkpoint` to any file in the table above.

## License

MIT. See [LICENSE](LICENSE). U-fuser follows the EMMA architecture; MetaFusion follows its original paper.
