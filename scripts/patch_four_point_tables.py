"""Rebuild main fusion / detect / backbone tables with four working points."""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "supp" / "paper.tex"
SUMMARY = ROOT / "results" / "four_points" / "summary.csv"

RED = r"\textcolor{red}{\textbf{"
BLUE = r"\textcolor{blue}{\underline{"
END = "}}"


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def decorate(values: dict[str, list[float]], keys: list[str], nd: int = 3) -> dict[str, list[str]]:
    """values[name] = list of metric floats; return decorated strings."""
    n_met = len(keys)
    ranks = [[] for _ in range(n_met)]
    for name, vals in values.items():
        for i, v in enumerate(vals):
            ranks[i].append((v, name))
    best = {}
    second = {}
    for i in range(n_met):
        ordered = sorted(ranks[i], key=lambda t: t[0], reverse=True)
        best[i] = ordered[0][1]
        second[i] = ordered[1][1] if len(ordered) > 1 else None

    out = {}
    for name, vals in values.items():
        cells = []
        for i, v in enumerate(vals):
            s = fmt(v, nd)
            if name == best[i]:
                s = f"{RED}{s}{END}"
            elif name == second[i]:
                s = f"{BLUE}{s}{END}"
            cells.append(s)
        out[name] = cells
    return out


def load_four(backbone: str) -> dict[str, dict[str, float]]:
    """point -> dataset -> metrics"""
    data = {p: {} for p in ("old_base", "old_ours", "new_base", "new_ours")}
    with open(SUMMARY) as f:
        for r in csv.DictReader(f):
            if r["backbone"] != backbone:
                continue
            if "dataset" not in r or not r.get("dataset"):
                continue
            data[r["point"]][r["dataset"]] = {
                k: float(r[k]) for k in ("mi", "qabf", "scd", "vif", "ssim")
            }
    return data


FOUR_LABELS = {
    "old_base": r"Base$_{\mathrm{old}}$",
    "old_ours": r"Ours$_{\mathrm{old}}$",
    "new_base": r"Base$_{\mathrm{new}}$",
    "new_ours": r"Ours$_{\mathrm{new}}$",
}


def strip_color(cell: str) -> str:
    cell = re.sub(r"\\textcolor\{red\}\{\\textbf\{([^}]*)\}\}", r"\1", cell)
    cell = re.sub(r"\\textcolor\{blue\}\{\\underline\{([^}]*)\}\}", r"\1", cell)
    return cell.strip()


def parse_sota_block(block: str) -> dict[str, list[float]]:
    """Parse Method & v & v & ... rows until Base/Ours."""
    vals = {}
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("%") or "toprule" in line or "midrule" in line:
            continue
        if line.startswith(r"\bottomrule") or line.startswith(r"\end{tabular}"):
            break
        if "Method" in line or "textbf{Method}" in line:
            continue
        m = re.match(r"^(?:\\rowcolor\{gray!25\}\s*)?([A-Za-z0-9$\\_\{\}\.\-]+)\s*&(.+)\\\\", line)
        if not m:
            continue
        name = m.group(1).strip()
        if name in ("Base", "Ours") or name.startswith("Base$") or name.startswith("Ours$"):
            continue
        cells = [strip_color(c) for c in m.group(2).split("&")]
        try:
            vals[name] = [float(c) for c in cells]
        except ValueError:
            continue
    return vals


def rebuild_main_table(tex: str, label: str, dataset: str, four: dict) -> str:
    pat = (
        r"(\\begin\{table\}\[!t\].*?\\label\{"
        + re.escape(label)
        + r"\}.*?\\midrule\n)(.*?)(\\bottomrule)"
    )
    m = re.search(pat, tex, flags=re.S)
    if not m:
        raise RuntimeError(f"table {label} not found")
    head, body, tail = m.group(1), m.group(2), m.group(3)
    sota = parse_sota_block(body)
    # add four points
    order = ["old_base", "old_ours", "new_base", "new_ours"]
    for p in order:
        met = four[p][dataset]
        sota[FOUR_LABELS[p]] = [met["mi"], met["qabf"], met["scd"], met["vif"], met["ssim"]]
    # preserve original method order then four
    method_order = []
    for line in body.splitlines():
        mm = re.match(r"^(?:\\rowcolor\{gray!25\}\s*)?([A-Za-z0-9$\\_\{\}\.\-]+)\s*&", line.strip())
        if not mm:
            continue
        name = mm.group(1).strip()
        if name in ("Base", "Ours") or name.startswith("Base$") or name.startswith("Ours$"):
            continue
        if name not in method_order and name in sota:
            method_order.append(name)
    for p in order:
        method_order.append(FOUR_LABELS[p])

    deco = decorate({n: sota[n] for n in method_order}, ["mi", "qabf", "scd", "vif", "ssim"])
    lines = []
    for n in method_order:
        prefix = r"\rowcolor{gray!25}" + "\n\t" if n == "EMMA" else "\t"
        lines.append(prefix + n + " & " + " & ".join(deco[n]) + r" \\")
    new_body = "\n".join(lines) + "\n\t"
    # caption update in surrounding table - handled separately
    return tex[: m.start()] + head + new_body + tail + tex[m.end() :]


def rebuild_detect_table(tex: str) -> str:
    label = "tab:msrs_detect"
    pat = (
        r"(\\begin\{table\}\[!t\].*?\\label\{"
        + re.escape(label)
        + r"\}.*?\\midrule\n)(.*?)(\\bottomrule)"
    )
    m = re.search(pat, tex, flags=re.S)
    if not m:
        raise RuntimeError("detect table not found")
    head, body, tail = m.group(1), m.group(2), m.group(3)
    sota = parse_sota_block(body)
    four = {
        FOUR_LABELS["old_base"]: [0.964, 0.845, 0.919, 0.664],
        FOUR_LABELS["old_ours"]: [0.930, 0.859, 0.922, 0.673],
        FOUR_LABELS["new_base"]: [0.935, 0.856, 0.912, 0.657],
        FOUR_LABELS["new_ours"]: [0.938, 0.776, 0.862, 0.583],
    }
    sota.update(four)
    method_order = []
    for line in body.splitlines():
        mm = re.match(r"^(?:\\rowcolor\{gray!25\}\s*)?([A-Za-z0-9$\\_\{\}\.\-]+)\s*&", line.strip())
        if not mm:
            continue
        name = mm.group(1).strip()
        if name in ("Base", "Ours") or name.startswith("Base$") or name.startswith("Ours$"):
            continue
        if name not in method_order and name in sota:
            method_order.append(name)
    method_order.extend(four.keys())
    deco = decorate({n: sota[n] for n in method_order}, ["p", "r", "m50", "m95"])
    lines = []
    for n in method_order:
        prefix = r"\rowcolor{gray!25}" + "\n\t" if n == "EMMA" else "\t"
        lines.append(prefix + n + " & " + " & ".join(deco[n]) + r" \\")
    new_body = "\n".join(lines) + "\n\t"
    return tex[: m.start()] + head + new_body + tail + tex[m.end() :]


def bb_rows(backbone: str, dataset: str, four: dict, official: list[float]) -> str:
    order = ["old_base", "old_ours", "new_base", "new_ours"]
    names = {
        "old_base": "Base$_{\\mathrm{old}}$",
        "old_ours": "Ours$_{\\mathrm{old}}$",
        "new_base": "Base$_{\\mathrm{new}}$",
        "new_ours": "Ours$_{\\mathrm{new}}$",
    }
    lines = [f"\t{backbone} & Official & " + " & ".join(fmt(x) for x in official) + r" \\"]
    for p in order:
        met = four[p][dataset]
        vals = [met["mi"], met["qabf"], met["scd"], met["vif"], met["ssim"]]
        lines.append(f"\t{backbone} & {names[p]} & " + " & ".join(fmt(x) for x in vals) + r" \\")
    return "\n".join(lines)


def rebuild_backbone_tables(tex: str, reconet: dict, metafusion: dict) -> str:
    # Official numbers from existing tables
    official = {
        "MSRS": {
            "ReCoNet": [1.704, 0.403, 1.251, 0.491, 0.416],
            "MetaFusion": [1.161, 0.479, 1.486, 0.728, 0.646],
        },
        "LLVIP": {
            "ReCoNet": [1.44, 0.381, 1.375, 0.549, 0.482],
            "MetaFusion": [1.151, 0.479, 1.351, 0.851, 0.603],
        },
        "RoadScene": {
            "ReCoNet": [2.312, 0.373, 1.555, 0.543, 0.723],
            "MetaFusion": [1.649, 0.347, 1.559, 0.544, 0.576],
        },
        "FMB": {
            "ReCoNet": [2.244, 0.552, 1.599, 0.649, 0.745],
            "MetaFusion": [1.771, 0.462, 1.633, 0.853, 0.665],
        },
        "M3FD": {
            "ReCoNet": [2.096, 0.487, 1.56, 0.588, 0.707],
            "MetaFusion": [1.631, 0.413, 1.686, 0.846, 0.615],
        },
        "OpIVF": {
            "ReCoNet": [1.979, 0.378, 1.688, 0.596, 0.739],
            "MetaFusion": [1.481, 0.308, 1.63, 0.694, 0.598],
        },
    }
    mapping = {
        "tab:bb_msrs": "MSRS",
        "tab:bb_llvip": "LLVIP",
        "tab:bb_roadscene": "RoadScene",
        "tab:bb_fmb": "FMB",
        "tab:bb_m3fd": "M3FD",
        "tab:bb_opivf": "OpIVF",
    }
    for label, ds in mapping.items():
        pat = (
            r"(\\label\{"
            + re.escape(label)
            + r"\}.*?\\midrule\n)(.*?)(\\bottomrule)"
        )
        m = re.search(pat, tex, flags=re.S)
        if not m:
            raise RuntimeError(label)
        body = (
            bb_rows("ReCoNet", ds, reconet, official[ds]["ReCoNet"])
            + "\n\t\\midrule\n"
            + bb_rows("MetaFusion", ds, metafusion, official[ds]["MetaFusion"])
            + "\n\t"
        )
        tex = tex[: m.start(2)] + body + tex[m.end(2) :]
    return tex


def update_captions(tex: str) -> str:
    caps = {
        r"\\caption\{Quantitative comparison on the MSRS dataset\. Base: matched U-fuser with \$\\lambda_\{h\}=\\lambda_\{w\}=0\$\. Ours: unit-pull \$\(\\lambda_\{h\},\\lambda_\{w\}\)=\(2,2\)\$\.\}":
        r"\\caption{Quantitative comparison on the MSRS dataset. "
        r"Base$_{\\mathrm{old}}$/Ours$_{\\mathrm{old}}$: Q$_{abf}$-selected ($\\lambda=0$ vs.\\ $(1,0.5)$). "
        r"Base$_{\\mathrm{new}}$/Ours$_{\\mathrm{new}}$: loss/last unit-pull ($\\lambda=0$ vs.\\ $(2,2)$).}",
        r"\\caption\{YOLOv5 detection on MSRS fused images \(80 images, 193 instances\)\. Base / Ours: matched U-fuser under Q\$\_\{abf\}\$ selection \(\$\\lambda_\{h\}=\\lambda_\{w\}=0\$ vs\.\\\ \$\(1,0\.5\)\$\)\.\}":
        r"\\caption{YOLOv5 detection on MSRS fused images (80 images, 193 instances). "
        r"Four matched U-fuser recipes: Base/Ours under Q$_{abf}$ selection and under loss/last unit-pull.}",
        r"\\caption\{Matched-protocol results on MSRS\. Official: released weights\. Base: \$\\lambda_\{h\}=\\lambda_\{w\}=0\$\. Proposed: unit-pull \$\(\\lambda_\{h\},\\lambda_\{w\}\)=\(2,2\)\$\.\}":
        r"\\caption{Four-recipe results on MSRS. Official: released weights. "
        r"Old: Q$_{abf}$ selection ($\\lambda=0$ / $(1,0.5)$). New: loss/last ($\\lambda=0$ / $(2,2)$).}",
    }
    # simpler caption replacements by label-proximate search
    tex = tex.replace(
        "Quantitative comparison on the MSRS dataset. Base: matched U-fuser with $\\lambda_{h}=\\lambda_{w}=0$. Ours: unit-pull $(\\lambda_{h},\\lambda_{w})=(2,2)$.",
        "Quantitative comparison on the MSRS dataset. "
        "Base$_{\\mathrm{old}}$/Ours$_{\\mathrm{old}}$: Q$_{abf}$-selected ($\\lambda=0$ vs.\\ $(1,0.5)$). "
        "Base$_{\\mathrm{new}}$/Ours$_{\\mathrm{new}}$: loss/last unit-pull ($\\lambda=0$ vs.\\ $(2,2)$).",
    )
    for ds_label in (
        "Quantitative comparison on the LLVIP dataset.",
        "Quantitative comparison on the FMB dataset.",
        "Quantitative comparison on the M3FD dataset.",
        "Quantitative comparison on the RoadScene dataset.",
        "Quantitative comparison on the OpIVF dataset.",
    ):
        tex = tex.replace(
            ds_label,
            ds_label
            + " Four U-fuser recipes follow Table~\\ref{tab:msrs_quantitative}.",
        )
    tex = tex.replace(
        "YOLOv5 detection on MSRS fused images (80 images, 193 instances). Base / Ours: matched U-fuser under Q$_{abf}$ selection ($\\lambda_{h}=\\lambda_{w}=0$ vs.\\ $(1,0.5)$).",
        "YOLOv5 detection on MSRS fused images (80 images, 193 instances). "
        "Four matched U-fuser recipes: Base/Ours under Q$_{abf}$ selection and under loss/last unit-pull.",
    )
    tex = tex.replace(
        "Matched-protocol results on MSRS. Official: released weights. Base: $\\lambda_{h}=\\lambda_{w}=0$. Proposed: unit-pull $(\\lambda_{h},\\lambda_{w})=(2,2)$.",
        "Four-recipe results on MSRS. Official: released weights. "
        "Old: Q$_{abf}$ ($\\lambda=0$ / $(1,0.5)$). New: loss/last ($\\lambda=0$ / $(2,2)$).",
    )
    for lab in (
        "Matched-protocol transfer on LLVIP (40 pairs).",
        "Matched-protocol transfer on RoadScene (40 pairs).",
        "Matched-protocol transfer on FMB.",
        "Matched-protocol transfer on M3FD.",
        "Matched-protocol transfer on OpIVF.",
    ):
        tex = tex.replace(lab, lab + " Settings follow Table~\\ref{tab:bb_msrs}.")
    return tex


def main():
    tex = TEX.read_text()
    uf = load_four("ufuser")
    rc = load_four("reconet")
    mf = load_four("metafusion")
    for label, ds in [
        ("tab:msrs_quantitative", "MSRS"),
        ("tab:llvip_quantitative", "LLVIP"),
        ("tab:fmb_quantitative", "FMB"),
        ("tab:m3fd_quantitative", "M3FD"),
        ("tab:roadscene_quantitative", "RoadScene"),
        ("tab:opivf_quantitative", "OpIVF"),
    ]:
        tex = rebuild_main_table(tex, label, ds, uf)
        print("patched", label)
    tex = rebuild_detect_table(tex)
    print("patched detect")
    tex = rebuild_backbone_tables(tex, rc, mf)
    print("patched backbone")
    tex = update_captions(tex)
    TEX.write_text(tex)
    print("wrote", TEX)


if __name__ == "__main__":
    main()
