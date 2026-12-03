# Halo- and Washout-Aware Unsupervised IR–VIS Fusion

Code for **Rethinking Unsupervised Fusion Objectives: Mitigating Degradation Bias in Infrared-Visible Image Fusion**.

The loss is `loss_v3.py`. It keeps the usual global terms, L1 to \(\max(I, V)\) and L1 on the Sobel max-gradient, and adds two regional L1 corrections:

- **Halo:** where the visible image is bright and stronger than infrared, pull the fusion toward infrared.
- **Washout:** where infrared is bright and stronger than visible, pull the fusion toward visible.

Released weights are U-fuser trained on MSRS. The default is \(\lambda_h=1\), \(\lambda_w=0.5\), \(q=0.90\) (`model/ours-best.pth`). If you use this code, please cite the paper; see [CITATION.cff](CITATION.cff).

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

```bash
python train_robust.py --gpu 0
```

That is the default setting (`--lambda_halo 1.0 --lambda_bloom 0.5 --q-bright 0.90`). `--lambda_bloom` is the washout weight. The best checkpoint is chosen by validation Q\(_{abf}\) and written to `model/`.

Crop size is 480, batch size is 4, and the seed is 2026. `--backbone metafusion` trains the optional MetaFusion backbone instead of U-fuser.

## Fuse a folder

```bash
python test_robust.py \
  --checkpoint model/ours-best.pth \
  --data-path $IVIF_DATA_ROOT/MSRS/test \
  --outdir results/MSRS/ours \
  --gpu 0
```

`--data-path` must contain `ir/` and `vi/`. Swap `--checkpoint` to any file in the table above.

## License

MIT. See [LICENSE](LICENSE). U-fuser follows the EMMA architecture; MetaFusion follows its original paper.
