"""Render the README architecture with matplotlib; no model/GPU is loaded."""
from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


def draw(output: Path, preview: Path | None = None) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "vla-jepa-elevator"})
    fig, ax = plt.subplots(figsize=(19, 12))
    fig.patch.set_facecolor("#f5f7fb")
    ax.set(xlim=(0, 19), ylim=(0, 12))
    ax.axis("off")
    ink = "#172b4d"
    blue = "#e4efff"
    green = "#dff2e7"
    orange = "#fff0d8"

    def box(x, y, w, h, title, detail, color=blue):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12",
            facecolor=color, edgecolor="#91a3bb", linewidth=1.1, zorder=3))
        ax.text(x + w / 2, y + h * .70, title, ha="center", va="center",
                fontsize=11.5, fontweight="bold", color=ink, zorder=4)
        ax.text(x + w / 2, y + h * .31, detail, ha="center", va="center",
                fontsize=10, color=ink, linespacing=1.35, zorder=4)

    def arrow(points, color="#536a88", dashed=False):
        path = PlotPath(points, [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=14,
                                    color=color, linewidth=1.6,
                                    linestyle="--" if dashed else "-", zorder=2))

    def label(x, y, text, color=ink):
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color=color,
                bbox={"facecolor": "#f5f7fb", "edgecolor": "none", "pad": 1}, zorder=5)

    ax.text(.5, 11.5, "VLA-JEPA  |  Elevator-button policy", fontsize=23,
            fontweight="bold", color=ink)
    ax.text(.5, 10.95, "JOINT SPACE  /  STATE-AWARE PHASE  /  TRAINED RTC", fontsize=12,
            color="#55718d")
    ax.text(.5, 10.55, "Policy path: training + inference", fontsize=11, fontweight="bold", color=ink)

    box(.5, 9, 3, 1.3, "Current observation", "global + wrist RGB\n384 letterbox + prompt")
    box(4.1, 9, 3.2, 1.3, "Qwen3-VL-2B", "Trainable\nSeparate query tokens")
    box(8.3, 9, 3.2, 1.3, "Action context", "Embodied-action tokens\n+ raw subtask hidden")
    box(12.5, 8.85, 2.8, 1.6, "Flow Matching DiT", "State + action context\n4 integration steps")
    box(16, 8.85, 2.5, 1.6, "Joint trajectory", "H16 x 5 joints\nJ1-J4, J6; J5 = 0")
    arrow([(3.57, 9.65), (4.03, 9.65)])
    arrow([(7.37, 9.65), (8.23, 9.65)])
    arrow([(11.57, 9.65), (12.43, 9.65)])
    arrow([(15.37, 9.65), (15.93, 9.65)])

    box(.5, 6.2, 3, 1.3, "Current joint state", "5 active joints\nNormalized radians")
    box(4.1, 6.2, 3.2, 1.3, "Shared state encoder", "One encoding\nUsed by DiT + phase head")
    box(8.3, 6.2, 3.2, 1.3, "Phase MLP", "[subtask hidden, state]\n512 hidden -> 3 classes")
    box(12.5, 6.2, 2.8, 1.3, "Phase probabilities", "One vector per chunk\nNot a label per action")
    box(16, 6.2, 2.5, 1.3, "Noise + RTC prefix", "Known K = 0..5\nClamped each FM step", orange)
    arrow([(3.57, 6.85), (4.03, 6.85)])
    arrow([(7.37, 6.85), (8.23, 6.85)])
    arrow([(11.57, 6.85), (12.43, 6.85)])
    arrow([(5.7, 7.57), (5.7, 8.25), (13.1, 8.25), (13.1, 8.78)])
    label(10.8, 8.25, "shared state features")
    arrow([(6.6, 8.93), (6.6, 7.85), (9.9, 7.85), (9.9, 7.57)])
    label(8.6, 7.85, "subtask hidden")
    arrow([(17.25, 7.57), (17.25, 8.15), (14.6, 8.15), (14.6, 8.78)])

    ax.plot([.5, 18.5], [5.7, 5.7], color="#b7c5d8", linestyle="--", linewidth=1.2)
    ax.text(.5, 5.25, "Auxiliary world-model path: TRAINING ONLY", fontsize=12,
            fontweight="bold", color="#286047")
    box(.5, 3.2, 3, 1.2, "Context video", "First temporal block\nBoth camera views", green)
    box(4.1, 3.2, 3.2, 1.2, "V-JEPA 2.1 encoder", "Frozen / context-only\nNo teacher-future leakage", green)
    box(8.3, 3.2, 3.2, 1.2, "Latent predictor", "Trainable / corrected RoPE\nQwen action tokens + context", green)
    box(.5, 1.25, 3, 1.2, "Teacher video", "Context + future frames\nBoth camera views", green)
    box(4.1, 1.25, 3.2, 1.2, "Same frozen encoder", "Full-clip teacher pass\nFuture target: stop-gradient", green)
    box(12.5, 2.4, 6, 1.5, "World-model loss", "Predicted future latent vs. teacher future latent\nInvalid video positions masked", green)
    arrow([(3.57, 3.8), (4.03, 3.8)])
    arrow([(7.37, 3.8), (8.23, 3.8)])
    arrow([(3.57, 1.85), (4.03, 1.85)])
    arrow([(11.57, 3.8), (12.43, 3.45)])
    arrow([(7.37, 1.85), (15.5, 1.85), (15.5, 2.33)])
    arrow([(7.37, 9.2), (7.8, 9.2), (7.8, 4.75), (9.9, 4.75), (9.9, 4.47)],
          color="#408361", dashed=True)
    label(10.35, 4.8, "Separate Qwen action-token hidden states", "#286047")
    ax.text(.5, .48,
            "Training objective: RA-BC weighted FM suffix loss + 0.1 phase CE + 0.1 world-model loss",
            fontsize=12, fontweight="bold", color=ink)
    ax.text(.5, .10,
            "Template example: H16, offsets 1:3:46; repeat-last action targets count toward loss; no extra training anchors.",
            fontsize=10, color="#55718d")
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None})
    if output.suffix.lower() == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    if preview:
        fig.savefig(preview, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "assets/vla_jepa_elevator_architecture.svg")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    draw(args.output, args.preview)
