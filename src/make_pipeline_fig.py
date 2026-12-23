"""Pipeline diagram with the three evidence-level cross-check paths
overlaid: E1 radar range cross-check, E2 blind leader audit, E3+E5
timing and continuity audit."""
import matplotlib
matplotlib.use('Agg')
import config
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'serif'})

fig, ax = plt.subplots(figsize=(7.4, 5.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 85); ax.axis('off')

H = 20; W = 22
xs  = [1, 27, 53, 79]
# three-column layout for the middle evidence-level row, centred under
# the top/bot four-column pipeline rows
xs_mid = [8, 40, 72]
top = 60; mid = 30; bot = 2

def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                 boxstyle='round,pad=0.3,rounding_size=1.2',
                                 fc=fc, ec='#333333', lw=1.0))
    ax.text(x + w / 2, y + h - 3.2, title, ha='center', va='center',
            fontsize=8, fontweight='bold')
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 8.2 - 3.6 * i, l, ha='center',
                va='center', fontsize=6.2)

def arrow(x1, y1, x2, y2, color='#333333', ls='-', lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                  arrowstyle='-|>', mutation_scale=9,
                                  lw=lw, color=color, linestyle=ls))

# Main pipeline row (top): 1 recordings -> 2 detect -> 3 range -> 4 scenes
box(xs[0], top, W, H, '1. Recordings',
    ['514 ROS 2 bags, 221 km', 'camera 24 Hz, LiDAR 10 Hz',
     'GNSS 50 Hz, IMU 100 Hz', 'radar object lists'], '#eef3fb')
box(xs[1], top, W, H, '2. Detect, track',
    ['YOLO26m (COCO)', 'ByteTrack identities',
     'lead: widest ROI box', 'car, bus, or truck'], '#eef3fb')
box(xs[2], top, W, H, '3. LiDAR range',
    ['project points to image', 'inner box, ground removed',
     'nearest depth cluster', 'scan nearest in time'], '#eef3fb')
box(xs[3], top, W, H, '4. Scenes, 10 Hz',
    ['split: gaps, track jump,', 'low speed, under 15 s',
     'smoothed range derivative', 'v_rel, v_lead, a_ego'], '#eef3fb')

# Downstream row (bot): 7 release <- 6 benchmark
box(xs[3], bot, W, H, '7. Release',
    ['scene CSVs, manifests', 'window arrays',
     'raw ROS 2 bags, code', ''], '#eaf6ec')
box(xs[2], bot, W, H, '6. Benchmark (E6)',
    ['5-fold recording-level CV', 'closed-loop 14 s rollout',
     'IDM + LSTM/TF/PINN', 'paired RMSE CIs'], '#eaf6ec')

# Cross-check row (middle) — three evidence levels, 3-column layout
box(xs_mid[0], mid, W, H, 'E1  Radar cross-check',
    ['front long-range radar,', 'offset-corrected residual,',
     '154,575 common frames,', 'R0/R1/R2/R3 regimes'], '#fdf1e3')
box(xs_mid[1], mid, W, H, 'E2  Blind leader audit',
    ['80 random frames,', '64 recordings,',
     'conditional precision,', 'paired McNemar test'], '#fdf1e3')
box(xs_mid[2], mid, W, H, 'E3+E5  Timing/continuity',
    ['per-session timestamps,', 'camera-LiDAR dt audit,',
     'frame-retention funnel,', 'kinematic consistency'], '#fdf1e3')

# Main-pipeline horizontal arrows
for i in range(3):
    arrow(xs[i] + W + 0.8, top + H / 2, xs[i + 1] - 0.8, top + H / 2)
# Scenes -> Release -> Benchmark
arrow(xs[3] + W / 2, top - 0.8, xs[3] + W / 2, bot + H + 0.8)
arrow(xs[3] - 0.8, bot + H / 2, xs[2] + W + 0.8, bot + H / 2)

# Evidence-level cross-check arrows (dashed, coloured) — each from a
# main-pipeline step down to its evidence-level box
arrow(xs[2] + W / 2, top - 0.8, xs_mid[0] + W / 2, mid + H + 0.8,
      color='#b07040', ls='--', lw=0.9)  # E1: LiDAR range -> radar cross-check
arrow(xs[1] + W / 2, top - 0.8, xs_mid[1] + W / 2, mid + H + 0.8,
      color='#b07040', ls='--', lw=0.9)  # E2: Detect/track -> blind audit
arrow(xs[3] + W / 2, top - 0.8, xs_mid[2] + W / 2, mid + H + 0.8,
      color='#b07040', ls='--', lw=0.9)  # E3+E5: Scenes -> timing/continuity

# Section labels placed to the LEFT of each row so they don't collide
# with the boxes or arrows.
ax.text(50, mid + H + 3.0,
        'Measurement and evaluation framework (Sec. V)',
        fontsize=8.0, color='#b07040', style='italic', ha='center',
        va='bottom', fontweight='bold')
ax.text(65, bot + H + 3.0,
        'Downstream utility (Sec. VII)',
        fontsize=8.0, color='#1e5f2a', style='italic', ha='center',
        va='bottom', fontweight='bold')

plt.savefig(config.FIG + 'fig1_pipeline.png', dpi=300, bbox_inches='tight')
print('wrote fig1_pipeline.png')
