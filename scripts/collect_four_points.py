"""Collect four-point metrics into one CSV/JSON summary."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANT = ["MSRS", "LLVIP", "RoadScene", "FMB", "M3FD", "OpIVF"]
METS = ["mi", "qabf", "scd", "vif", "ssim"]

# (backbone, point, metrics_tag)
ROWS = [
    ("ufuser", "old_base", "abl-h0-w0"),
    ("ufuser", "old_ours", "grid-h1-w0p5"),
    ("ufuser", "new_base", "ufuser-200-base"),
    ("ufuser", "new_ours", "ufuser-200-pull1"),
    ("reconet", "old_base", "bb-reconet-base"),
    ("reconet", "old_ours", "bb-reconet-ours"),
    ("reconet", "new_base", "bb-reconet-base-loss-last"),
    ("reconet", "new_ours", "bb-reconet-pull1-last"),
    ("metafusion", "old_base", "bb-metafusion-img-qabf-base"),
    ("metafusion", "old_ours", "bb-metafusion-img-qabf-ours"),
    ("metafusion", "new_base", "mf-img-base"),
    ("metafusion", "new_ours", "mf-img-pull1"),
]


def main():
    out_rows = []
    print(f"{'bb':10} {'point':10} {'set':10} " + " ".join(f"{m:>7}" for m in METS) + "  status")
    for bb, point, tag in ROWS:
        path = ROOT / "results" / tag / "metrics.json"
        if not path.is_file():
            print(f"{bb:10} {point:10} {'-':10} missing metrics.json ({tag})")
            out_rows.append({"backbone": bb, "point": point, "tag": tag, "status": "missing"})
            continue
        data = json.loads(path.read_text())
        ds = data.get("datasets", {})
        miss = [s for s in WANT if s not in ds]
        status = "ok" if not miss else f"partial miss={miss}"
        for s in WANT:
            if s not in ds:
                continue
            m = ds[s]
            print(
                f"{bb:10} {point:10} {s:10} "
                + " ".join(f"{m[k]:7.3f}" for k in METS)
                + f"  {status if s == WANT[0] else ''}"
            )
            out_rows.append(
                {
                    "backbone": bb,
                    "point": point,
                    "tag": tag,
                    "dataset": s,
                    **{k: m[k] for k in METS},
                    "status": status,
                }
            )
        if miss and not any(s in ds for s in WANT):
            pass
    out_dir = ROOT / "results" / "four_points"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out_rows, indent=2))
    # csv
    import csv

    fields = ["backbone", "point", "tag", "dataset", *METS, "status"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            if "dataset" in r:
                w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nWrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
