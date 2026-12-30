"""Generate publication-quality visualization figures from detect_staff.py outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from detect_staff import build_median_background, make_badge_template


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "sample.mp4"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def load_detections():
    rows = []
    with (OUT / "detections.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_frames(indices):
    wanted = set(indices)
    cap = cv2.VideoCapture(str(VIDEO))
    imgs = {}
    i = 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i in wanted:
            imgs[i] = fr
        i += 1
    cap.release()
    return imgs


def get_comb_profile(gray, cx, cy, ang, tw=15, th=7):
    M = cv2.getRotationMatrix2D((cx, cy), -ang, 1.0)
    cw, ch = tw + 16, th + 14
    M[0, 2] += cw / 2.0 - cx
    M[1, 2] += ch / 2.0 - cy
    patch = cv2.warpAffine(gray, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inner = patch[7:7 + th, 8:8 + tw].astype(np.float32)
    mid = inner[max(1, int(0.28 * th)):max(3, int(0.84 * th)), :]
    prof = mid.mean(axis=0)
    xs = np.linspace(-1, 1, tw)
    slope = float(np.dot(xs, prof - prof.mean()) / (np.dot(xs, xs) + 1e-6))
    prof_dt = prof - (prof.mean() + slope * xs)
    return prof_dt / (prof_dt.std() + 1e-6)


def make_fig1_badge_and_comb(rows):
    key_frames = [471, 508, 863, 1160, 753]  # 753 is false striped shirt from earlier check
    imgs = load_frames(key_frames)
    by_f = {int(r["frame"]): r for r in rows}

    fig = plt.figure(figsize=(11.5, 4.0), dpi=220)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.65], height_ratios=[1, 1], hspace=0.45, wspace=0.58)

    # Column 0: Synthetic templates (0 deg and 180 deg)
    ax0 = fig.add_subplot(gs[0, 0])
    tpl0 = make_badge_template(15, 7, 0.0, blur_sigma=0.35)
    ax0.imshow(tpl0, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax0.set_title("Synthetic Template\n(0° upright)", fontsize=8.5, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[1, 0])
    tpl180 = make_badge_template(15, 7, 180.0, blur_sigma=0.35)
    ax1.imshow(tpl180, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax1.set_title("Synthetic Template\n(180° inverted)", fontsize=8.5, fontweight="bold")
    ax1.set_xticks([]); ax1.set_yticks([])

    # Columns 1-3: Real zoomed tag detections across white & black shirts
    samples = [
        (0, 1, 471, "F471 • White (down)"),
        (1, 1, 508, "F508 • White (up)"),
        (0, 2, 863, "F863 • Black (down)"),
        (1, 2, 1160, "F1160 • Black (up)"),
    ]
    for rr, cc, fi, label in samples:
        ax = fig.add_subplot(gs[rr, cc])
        rec = by_f[fi]
        tx, ty = int(round(float(rec["tag_x"]))), int(round(float(rec["tag_y"])))
        crop = cv2.cvtColor(imgs[fi][max(0, ty - 22):ty + 22, max(0, tx - 32):tx + 32], cv2.COLOR_BGR2RGB)
        ax.imshow(crop, interpolation="nearest")
        rect = mpatches.Rectangle((32 - 9, 22 - 5), 18, 10, fill=False, edgecolor="#00ff66", linewidth=1.6)
        ax.add_patch(rect)
        ax.set_title(f"{label}\ncomb={float(rec['tag_comb']):.2f}", fontsize=8, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    # Column 3: Badge vs Hard Negative (striped shirt rejected by 4-way isolation)
    ax_tp = fig.add_subplot(gs[0, 3])
    r978 = by_f[1160]
    tx, ty = int(round(float(r978["tag_x"]))), int(round(float(r978["tag_y"])))
    c_tp = cv2.cvtColor(imgs[1160][ty - 18:ty + 18, tx - 26:tx + 26], cv2.COLOR_BGR2RGB)
    ax_tp.imshow(c_tp, interpolation="nearest")
    ax_tp.add_patch(mpatches.Rectangle((26 - 9, 18 - 5), 18, 10, fill=False, edgecolor="#00ff66", linewidth=1.5))
    ax_tp.set_title("PASS: 4-Way Isolated\n(iso_lr=2.49 med)", fontsize=8, color="#0a7a2e", fontweight="bold")
    ax_tp.set_xticks([]); ax_tp.set_yticks([])

    ax_fp = fig.add_subplot(gs[1, 3])
    c_fp = cv2.cvtColor(imgs[753][597 - 18:597 + 18, 278 - 26:278 + 26], cv2.COLOR_BGR2RGB)
    ax_fp.imshow(c_fp, interpolation="nearest")
    ax_fp.add_patch(mpatches.Rectangle((26 - 9, 18 - 5), 18, 10, fill=False, edgecolor="#ff3333", linewidth=1.5))
    ax_fp.set_title("REJECT: Striped Shirt\n(iso_lr=0.80 med)", fontsize=7.6, color="#b31b1b", fontweight="bold")
    ax_fp.set_xticks([]); ax_fp.set_yticks([])

    # Column 4 (spanning both rows): 1D detrended comb profile
    ax_c = fig.add_subplot(gs[:, 4])
    u = np.linspace(0, 1, 15)
    ref = np.cos(6.0 * np.pi * u)
    ref = (ref - ref.mean()) / ref.std()

    g471 = cv2.cvtColor(imgs[471], cv2.COLOR_BGR2GRAY).astype(np.float32)
    p471 = get_comb_profile(g471, float(by_f[471]["tag_x"]), float(by_f[471]["tag_y"]), float(by_f[471]["tag_angle"]))
    g1160 = cv2.cvtColor(imgs[1160], cv2.COLOR_BGR2GRAY).astype(np.float32)
    p1160 = get_comb_profile(g1160, float(by_f[1160]["tag_x"]), float(by_f[1160]["tag_y"]), float(by_f[1160]["tag_angle"]))

    x_px = np.arange(15)
    ax_c.plot(x_px, ref, "--", color="#333333", linewidth=1.6, label=r"Ref $\cos(6\pi u)$")
    ax_c.plot(x_px, p471, "-o", color="#1f77b4", markersize=3.5, linewidth=1.8, label=f"F471 White ({float(by_f[471]['tag_comb']):.2f})")
    ax_c.plot(x_px, p1160, "-s", color="#2ca02c", markersize=3.5, linewidth=1.8, label=f"F1160 Black ({float(by_f[1160]['tag_comb']):.2f})")
    ax_c.axhline(0, color="#aaaaaa", linewidth=0.7)
    ax_c.set_title("1D Detrended Comb Profile\n(4 bright bars / 3 dark slots)", fontsize=8.5, fontweight="bold")
    ax_c.set_xlabel("Canonical badge column (px)", fontsize=8)
    ax_c.set_ylabel("Z-score", fontsize=8)
    ax_c.set_ylim(-2.2, 2.2)
    ax_c.grid(alpha=0.25)
    ax_c.legend(fontsize=7.3, loc="lower right", frameon=True)

    fig.suptitle("Shirt-Color-Invariant & Rotation-Invariant Badge Representation ('Ш' Glyph)", fontsize=10.5, fontweight="bold", y=1.01)
    fig.savefig(OUT / "fig1_badge_and_comb.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig2_trajectory_and_timeline(rows, summary):
    bg, _ = build_median_background(VIDEO, max_samples=30)
    bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)

    pres_rows = [r for r in rows if r["staff_present"] == "1"]
    pf = np.array([int(r["frame"]) for r in pres_rows])
    px = np.array([float(r["staff_x"]) for r in pres_rows])
    py = np.array([float(r["staff_y"]) for r in pres_rows])

    tag_rows = [r for r in rows if r["tag_visible"] == "1"]
    tf = np.array([int(r["frame"]) for r in tag_rows])
    tx = np.array([float(r["tag_x"]) for r in tag_rows])
    ty = np.array([float(r["tag_y"]) for r in tag_rows])
    tc = np.array([float(r["tag_comb"]) for r in tag_rows])

    fig = plt.figure(figsize=(11.8, 4.35), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.44)

    # Left: Trajectory overlaid on overhead office view
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(bg_rgb, alpha=0.82)
    sc = ax1.scatter(px, py, c=pf, cmap="turbo", s=10, alpha=0.75, edgecolors="none", label="Tracked (x, y)")
    ax1.scatter(tx, ty, marker="*", s=55, c="#ff00ff", edgecolors="white", linewidths=0.35, zorder=5, label=f"Tag visible (n={len(tf)})")
    # Mark entry & outfit change area
    ax1.annotate("Desk start\n(F218)", xy=(px[0], py[0]), xytext=(28, 330),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.3),
                 fontsize=7.3, color="yellow", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65))
    ax1.annotate("Corridor\nwalking passes", xy=(530, 180), xytext=(650, 95),
                 arrowprops=dict(arrowstyle="->", color="cyan", lw=1.2),
                 fontsize=7.3, color="cyan", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65))
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
    cbar.set_label("Frame index", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)
    ax1.set_title("Staff Trajectory & Tag Locations (Task 2)", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("X coordinate (px)", fontsize=8)
    ax1.set_ylabel("Y coordinate (px)", fontsize=8)
    ax1.set_xlim(0, 960); ax1.set_ylim(720, 0)
    ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.82)

    # Right: Timeline (Staff presence + Tag hits + Visual GT + Y-position trace)
    gs_r = gs[0, 1].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.38)
    ax2 = fig.add_subplot(gs_r[0, 0])
    total = summary["total_frames"]

    # Shade video phases
    ax2.axvspan(218, 545, color="#d6eaf8", alpha=0.45, label="White shirt (walking)")
    ax2.axvspan(545, 787, color="#f9e79f", alpha=0.45, label="Outfit change (standing)")
    ax2.axvspan(787, 1256, color="#e8daef", alpha=0.45, label="Black top (walking)")
    for fl in summary["flicker_frames_skipped"]:
        ax2.axvline(fl, color="#ff4444", linewidth=1.1, alpha=0.6)

    # GT bar
    ax2.broken_barh([(218, 1256 - 218)], (2.15, 0.55), facecolors="#444444", alpha=0.75)
    # Predicted presence bar
    pred_segs = [(s, e - s + 1) for s, e in summary["staff_present_ranges"]]
    ax2.broken_barh(pred_segs, (1.30, 0.55), facecolors="#2ecc71", edgecolor="#1e8449", linewidth=0.5)
    # Direct tag hits bar
    for fi, cval in zip(tf, tc):
        ax2.plot([fi, fi], [0.45, 0.95], color="#9b59b6", linewidth=1.4, alpha=0.9)

    ax2.set_yticks([0.7, 1.57, 2.42])
    ax2.set_yticklabels([f"Direct tag\nhits ({len(tf)})", f"Detected\nstaff ({len(pf)})", "Visual GT\n(1,039)"], fontsize=7.5, fontweight="bold")
    ax2.set_xlim(0, total)
    ax2.set_ylim(0.15, 3.0)
    ax2.set_title("Timeline (Walk-Only: Prec=100%, Rec=91.4%, F1=95.5%)", fontsize=9.0, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.6, ncol=3, framealpha=0.88)

    # Bottom right: Y-coordinate over time showing repeated corridor passes
    ax3 = fig.add_subplot(gs_r[1, 0])
    ax3.plot(pf, py, ".", color="#1f77b4", markersize=2.0, alpha=0.65, label="Staff Y centroid")
    ax3.scatter(tf, ty, s=16, c="#ff00ff", zorder=4, label="Tag Y (visible)")
    ax3.invert_yaxis()
    ax3.set_xlim(0, total)
    ax3.set_ylim(720, 0)
    ax3.set_xlabel("Frame index (25 FPS • 53.6 s total)", fontsize=8)
    ax3.set_ylabel("Corridor Y (px)", fontsize=8)
    ax3.set_title("Oscillating Corridor Passes & Temporary Nadir/Away Occlusions", fontsize=8.8, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper right", fontsize=7.0, framealpha=0.85)
    ax3.annotate("Flicker\nF1300-03", xy=(1301, 680), xytext=(1160, 560),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
                 fontsize=6.8, color="#c0392b", fontweight="bold")

    fig.savefig(OUT / "fig2_trajectory_and_timeline.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig3_sample_detections(rows):
    by_f = {int(r["frame"]): r for r in rows}
    pick = [344, 384, 429, 508, 815, 863, 978, 1239]
    imgs = load_frames(pick)

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.2), dpi=220)
    for ax, fi in zip(axes.flat, pick):
        fr = imgs[fi].copy()
        r = by_f[fi]
        x1, y1, x2, y2 = int(r["bbox_x1"]), int(r["bbox_y1"]), int(r["bbox_x2"]), int(r["bbox_y2"])
        sx, sy = int(round(float(r["staff_x"]))), int(round(float(r["staff_y"])))
        tx, ty = int(round(float(r["tag_x"]))), int(round(float(r["tag_y"])))
        # Crop padded view around person so detail is crystal clear
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = 115
        vx1, vx2 = max(0, cx - half), min(960, cx + half)
        vy1, vy2 = max(0, cy - half), min(720, cy + half)
        cv2.rectangle(fr, (x1, y1), (x2, y2), (0, 255, 100), 2)
        cv2.circle(fr, (sx, sy), 5, (0, 255, 100), -1)
        cv2.rectangle(fr, (tx - 11, ty - 6), (tx + 11, ty + 6), (255, 0, 255), 2)
        crop = cv2.cvtColor(fr[vy1:vy2, vx1:vx2], cv2.COLOR_BGR2RGB)
        ax.imshow(crop)
        shirt = "White" if fi < 600 else "Black"
        ax.set_title(f"F{fi} ({fi/25:.1f}s) • {shirt}\n({sx},{sy}) comb={float(r['tag_comb']):.2f}", fontsize=8.0, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Sample Verified Staff Detections Across Both Shirt Colors & Walking Directions (61/61 Tag Precision)", fontsize=10.2, fontweight="bold", y=1.01)
    fig.savefig(OUT / "fig3_sample_detections.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    rows = load_detections()
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    make_fig1_badge_and_comb(rows)
    make_fig2_trajectory_and_timeline(rows, summary)
    make_fig3_sample_detections(rows)
    print("Generated fig1, fig2, fig3 in", OUT)


if __name__ == "__main__":
    main()
