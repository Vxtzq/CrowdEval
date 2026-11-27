#!/usr/bin/env python3
import json
import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import to_rgb
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
# ONLY the two hard tasks
TASKS = ["gsm8k", "gpqa_main_zeroshot"]
TASK_TITLES = {
    "gsm8k": ("GSM8K", "Grade School Math"),
    "gpqa_main_zeroshot": ("GPQA", "Graduate-Level Q&A")
}

OUTPUT_PATH = "results/hard_benchmarks_vs_qwen.png"

# Approximate Base-Model scores for Qwen
QWEN_BASELINES = {
    "Qwen2.5-0.5B": {
        "gsm8k": 0.112, "gpqa_main_zeroshot": 0.210
    },
    "Qwen3-0.6B": {
        "gsm8k": 0.330, "gpqa_main_zeroshot": 0.240
    },
    "Qwen3.5-0.8B": {
        "gsm8k": 0.450, "gpqa_main_zeroshot": 0.280
    }
}

LOGOS = {
    "crowd-v1.5": "assets/logos/crowd.png",
    "Qwen2.5-0.5B": "assets/logos/qwen25.png",
    "Qwen3-0.6B": "assets/logos/qwen3.png",
    "Qwen3.5-0.8B": "assets/logos/qwen35.png",
}

COLORS = {
    "crowd-v1.5": "#D1D5DB",      # Gray 300
    "Qwen3.5-0.8B": "#8B5CF6",  # Violet 500
    "Qwen3-0.6B": "#A78BFA",    # Violet 400
    "Qwen2.5-0.5B": "#C4B5FD"   # Violet 300
}

# ---- Bar rounding ---------------------------------------------------------
ROUNDING_FRAC = 0.20      # corner radius as fraction of bar width
BEZIER_K = 0.5522847498307936  # cubic approximation of a quarter circle
# --------------------------------------------------------------------------

# ---- Logo geometry tunables ----------------------------------------------
LOGO_TARGET_AXES_FRAC = 0.095
LOGO_WIDTH_CAP_BARS = 0.85
LOGO_HALO_PAD = 0.18
LOGO_CROP_PAD = 0.04
LOGO_SCALE_OVERRIDES = {"crowd-v1.5": 1.10}
# --------------------------------------------------------------------------

_BAR_ENTRIES = []
_LOGO_ENTRIES = []

def get_primary_metric(metrics: dict) -> float:
    # Prioritize exact_match for GSM8K, then acc for GPQA
    for k in ["exact_match,flexible-extract", "exact_match,strict-match", "acc,none", "acc_norm,none"]:
        if k in metrics: return metrics[k]
    return 0.0

def _crop_to_content(img, alpha_thresh=0.05, white_thresh=0.97,
                     pad_ratio=LOGO_CROP_PAD):
    if img is None:
        return img
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return img
    if img.ndim == 3 and img.shape[2] == 4:
        mask = img[..., 3] > alpha_thresh
    elif img.ndim == 3:
        mask = np.any(img[..., :3] < white_thresh, axis=2)
    else:
        mask = img > alpha_thresh
    if not mask.any():
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    pad_r = max(1, int((r1 - r0) * pad_ratio))
    pad_c = max(1, int((c1 - c0) * pad_ratio))
    r0 = max(0, r0 - pad_r); r1 = min(h, r1 + pad_r)
    c0 = max(0, c0 - pad_c); c1 = min(w, c1 + pad_c)
    if (r1 - r0) < 4 or (c1 - c0) < 4:
        return img
    return img[r0:r1, c0:c1]

def _load_logo(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return plt.imread(str(p))
    except Exception:
        return None

def _rounded_top_path(ax, x_pos, height, width):
    x0 = x_pos - width / 2.0
    x1 = x_pos + width / 2.0

    r_x = width * ROUNDING_FRAC
    r_y = r_x * 25.0  # fallback

    try:
        bbox = ax.get_window_extent()
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        if bbox.width > 1 and bbox.height > 1 and x_range > 0 and y_range > 0:
            # Keep the corner perfectly circular in screen space
            r_y = r_x * (y_range / x_range) * (bbox.width / bbox.height)
    except Exception:
        pass

    r_x = max(0.0, min(r_x, width * 0.45))
    r_y = max(0.0, min(r_y, height * 0.45))

    if r_x <= 1e-9 or r_y <= 1e-9:
        verts = [(x0, 0), (x0, height), (x1, height), (x1, 0), (x0, 0)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO,
                 MplPath.LINETO, MplPath.CLOSEPOLY]
        return MplPath(verts, codes)

    kx = r_x * BEZIER_K
    ky = r_y * BEZIER_K

    verts = [
        (x0, 0),
        (x0, height - r_y),
        (x0, height - r_y + ky),
        (x0 + r_x - kx, height),
        (x0 + r_x, height),
        (x1 - r_x, height),
        (x1 - r_x + kx, height),
        (x1, height - r_y + ky),
        (x1, height - r_y),
        (x1, 0),
        (x0, 0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    return MplPath(verts, codes)

def draw_gradient_bar(ax, x_pos, height, width, color_hex):
    if height <= 0:
        return

    path = _rounded_top_path(ax, x_pos, height, width)
    patch = patches.PathPatch(path, facecolor="none", edgecolor="none")
    ax.add_patch(patch)

    rgb = to_rgb(color_hex)
    gradient = np.zeros((100, 1, 4))
    gradient[:, :, :3] = rgb
    gradient[:, :, 3] = np.linspace(0.55, 1.0, 100).reshape(-1, 1)

    im = ax.imshow(
        gradient,
        extent=(x_pos - width / 2, x_pos + width / 2, 0, height),
        aspect="auto",
        zorder=3,
        origin="lower",
        interpolation="bilinear",
    )
    im.set_clip_path(patch)

    _BAR_ENTRIES.append({
        "ax": ax, "x_pos": x_pos, "height": height, "width": width,
        "patch": patch, "im": im,
    })

def draw_bar(ax, x_pos, height, color, value, model_name=None, logo_path=None):
    width = 0.6
    draw_gradient_bar(ax, x_pos, height, width, color)

    # Value Text
    ax.text(x_pos, height + 2, f"{value:.1f}", ha='center', va='bottom', 
            fontsize=12, fontweight='bold', color='#111111', zorder=4)
    
    if height >= 15 and logo_path:
        img = _load_logo(logo_path)
        if img is not None:
            img = _crop_to_content(img)
            imagebox = OffsetImage(img, zoom=0.1)
            ab = AnnotationBbox(
                imagebox, (x_pos, height),
                xybox=(0, 0),
                boxcoords="offset points",
                box_alignment=(0.5, 0.5),
                frameon=True,
                bboxprops=dict(
                    boxstyle=f"round,pad={LOGO_HALO_PAD},rounding_size=0.2",
                    facecolor="white", edgecolor="white", alpha=1.0,
                ),
                zorder=5,
            )
            ax.add_artist(ab)
            _LOGO_ENTRIES.append({
                "ab": ab, "ax": ax, "model_name": model_name,
                "x_pos": x_pos, "height": height, "width": width,
                "img_w": img.shape[1], "img_h": img.shape[0],
                "last_zoom": None, "last_offset": None,
            })

def _update_bar_geometry():
    for e in _BAR_ENTRIES:
        new_path = _rounded_top_path(e["ax"], e["x_pos"], e["height"], e["width"])
        e["patch"].set_path(new_path)
        e["im"].set_clip_path(e["patch"])

def _update_logo_geometry(fig):
    dpi = fig.dpi
    px_per_pt = dpi / 72.0

    for e in _LOGO_ENTRIES:
        ax = e["ax"]
        try:
            bbox = ax.get_window_extent()
        except Exception:
            e["_allowed_zoom"] = None
            continue
        if bbox.width <= 1 or bbox.height <= 1:
            e["_allowed_zoom"] = None
            continue

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        if x_range <= 0 or y_range <= 0:
            e["_allowed_zoom"] = None
            continue

        axes_h_pt = bbox.height / px_per_pt
        bar_w_pt = (bbox.width * (e["width"] / x_range)) / px_per_pt
        bar_h_pt = (bbox.height * (e["height"] / y_range)) / px_per_pt

        e["_bar_w_pt"] = bar_w_pt
        e["_bar_h_pt"] = bar_h_pt

        target_h_pt = axes_h_pt * LOGO_TARGET_AXES_FRAC
        target_h_pt *= LOGO_SCALE_OVERRIDES.get(e.get("model_name"), 1.0)

        img_h, img_w = e["img_h"], e["img_w"]
        zoom = target_h_pt / img_h

        max_w_pt = bar_w_pt * LOGO_WIDTH_CAP_BARS
        if img_w * zoom > max_w_pt:
            zoom = max_w_pt / img_w

        denom = img_h - img_w / 2.0
        if denom > 1e-6:
            max_zoom_fit = (bar_h_pt - bar_w_pt / 2.0) / denom
            if max_zoom_fit < zoom:
                zoom = max(max_zoom_fit, 0.005)

        zoom = max(0.005, zoom)
        for _ in range(8):
            logo_w_pt = img_w * zoom
            logo_h_pt = img_h * zoom
            side_margin_pt = max(0.0, (bar_w_pt - logo_w_pt) / 2.0)
            if logo_h_pt + side_margin_pt <= bar_h_pt:
                break
            zoom *= 0.94
        zoom = max(0.005, zoom)

        e["_allowed_zoom"] = zoom

    model_zoom = {}
    for e in _LOGO_ENTRIES:
        z = e.get("_allowed_zoom")
        if z is None:
            continue
        m = e.get("model_name")
        if m not in model_zoom or z < model_zoom[m]:
            model_zoom[m] = z

    changed = False
    for e in _LOGO_ENTRIES:
        z_allowed = e.get("_allowed_zoom")
        if z_allowed is None:
            continue
        zoom = model_zoom.get(e.get("model_name"), z_allowed)

        bar_w_pt = e["_bar_w_pt"]
        img_h, img_w = e["img_h"], e["img_w"]
        logo_w_pt = img_w * zoom
        logo_h_pt = img_h * zoom
        side_margin_pt = max(0.0, (bar_w_pt - logo_w_pt) / 2.0)
        y_offset = -(side_margin_pt + logo_h_pt / 2.0)

        if (e["last_zoom"] is None
                or abs(zoom - e["last_zoom"]) > 1e-4
                or abs(y_offset - e["last_offset"]) > 0.1):
            e["ab"].offsetbox.set_zoom(zoom)
            e["ab"].xybox = (0, y_offset)
            e["ab"].stale = True
            e["last_zoom"] = zoom
            e["last_offset"] = y_offset
            changed = True

    return changed

def main():
    _BAR_ENTRIES.clear()
    _LOGO_ENTRIES.clear()

    # Load hard JSON results
    hard_json_files = glob.glob("results/hard_json/*.json")
    if not hard_json_files:
        print("Error: No hard JSON files found in results/hard_json/. Run eval_hard.py first.")
        return
    
    latest_hard = max(hard_json_files, key=lambda f: Path(f).stat().st_mtime)
    with open(latest_hard, "r") as f:
        res_hard = json.load(f)
            
    crowd_key = "crowd-v1.5"
    data = []
    
    for task in TASKS:
        if task in res_hard.get("results", {}):
            score = get_primary_metric(res_hard["results"][task]) * 100
            data.append({"Model": crowd_key, "Task": task, "Score": score})
        else:
            data.append({"Model": crowd_key, "Task": task, "Score": 0.0})
            
        for qwen_name, qwen_scores in QWEN_BASELINES.items():
            score = qwen_scores.get(task, 0.0) * 100
            data.append({"Model": qwen_name, "Task": task, "Score": score})
            
    df = pd.DataFrame(data)
    
    # Create a 1x2 Grid (wide, so the bars are nice and big)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor='white')
    
    plt.rcParams['font.sans-serif'] = "Arial"
    models_order = ["crowd-v1.5", "Qwen3.5-0.8B", "Qwen3-0.6B", "Qwen2.5-0.5B"]
    
    # Lock layout first
    plt.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18, wspace=0.15)

    for i, task in enumerate(TASKS):
        ax = axes[i]
        task_df = df[df["Task"] == task].set_index("Model").reindex(models_order).reset_index()
        ax.set_facecolor("white")
        
        for j, row in task_df.iterrows():
            draw_bar(ax, j, row["Score"], COLORS.get(row["Model"], "#CCCCCC"), 
                     row["Score"], model_name=row["Model"], logo_path=LOGOS.get(row["Model"]))

        # Titles
        title, subtitle = TASK_TITLES.get(task, (task.upper(), ""))
        ax.text(0, 1.15, title, transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='left', color='#111111')
        ax.text(0, 1.05, subtitle, transform=ax.transAxes, fontsize=12, fontweight='normal', va='bottom', ha='left', color='#666666')
        
        # Y-Axis styling
        ax.set_ylim(0, 115)
        ax.set_xlim(-0.8, 3.8)
        ax.set_xticks([])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis='y', colors='#A0A0A0', length=0, labelsize=11)
        
        # Faint grid lines
        ax.grid(axis='y', color='#F3F4F6', linestyle='-', linewidth=2, zorder=0)
        
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Legend
    legend_patches = [
        patches.Patch(color=COLORS["crowd-v1.5"], label="crowd-v1.5"),
        patches.Patch(color=COLORS["Qwen3.5-0.8B"], label="Qwen3.5-0.8B"),
        patches.Patch(color=COLORS["Qwen3-0.6B"], label="Qwen3-0.6B"),
        patches.Patch(color=COLORS["Qwen2.5-0.5B"], label="Qwen2.5-0.5B"),
    ]
    
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, 
               bbox_to_anchor=(0.5, 0.03), frameon=False, fontsize=14, 
               handlelength=1.5, handleheight=1.5)

    Path("results").mkdir(exist_ok=True)
    
    def _on_figure_draw(_evt):
        _update_bar_geometry()
        if _update_logo_geometry(fig):
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("draw_event", _on_figure_draw)

    fig.canvas.draw()
    _update_bar_geometry()
    _update_logo_geometry(fig)
    fig.canvas.draw()
    _update_bar_geometry()
    _update_logo_geometry(fig)

    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight', pad_inches=0.4, facecolor='white')
    plt.show()
    
    print(f"✅ Hard benchmarks grid saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
