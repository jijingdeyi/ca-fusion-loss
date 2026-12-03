Released U-fuser weights from protocol Q. All use q = 0.90.

| File | lambda_halo | lambda_washout |
|---|---|---|
| `base.pth` | 0 | 0 |
| `halo-only.pth` | 1 | 0 |
| `washout-only.pth` | 0 | 0.5 |
| `ours-best.pth` | 1 | 0.5 |

```bash
python fuse.py --checkpoint model/ours-best.pth --data-path /path/to/MSRS/test --outdir results/MSRS/ours
```
