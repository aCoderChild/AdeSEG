"""Plot the two sequence-level Dice metrics from the thesis evidence file."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


THESIS = Path(__file__).resolve().parents[2]
METHODS = (
    ("medsam2_video", "MedSAM2 video", "#0072B2", "o", -0.20),
    ("medsam2_framewise_yolo", "Frame-wise MedSAM2", "#009E73", "^", 0.0),
    ("historical_yolo_recovery", "Proposed", "#D55E00", "s", 0.20),
)


def main():
    evidence = json.loads((THESIS / "data/polypgen_sequence_results.json").read_text())
    sequences = evidence["per_sequence"]
    sequence_ids = sorted(sequences, key=lambda name: int(name.removeprefix("seq")))
    positions = list(range(len(sequence_ids)))

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 1, figsize=(7.1, 3.9), sharex=True, layout="constrained")
    for axis, (metric, label) in zip(
        axes, (("dice", "Dice (%)"), ("present_frame_dice", "Present-frame Dice (%)"))
    ):
        for method, method_label, color, marker, offset in METHODS:
            values = [100 * sequences[name]["methods"][method][metric] for name in sequence_ids]
            axis.scatter(
                [position + offset for position in positions],
                values,
                color=color,
                marker=marker,
                s=14,
                label=method_label,
                zorder=3,
            )
        axis.set(ylabel=label, ylim=(-4, 104), yticks=[0, 25, 50, 75, 100])
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)

    axes[-1].set(xticks=positions, xlabel="PolypGen sequence")
    axes[-1].set_xticklabels([name.removeprefix("seq") for name in sequence_ids])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    figure.savefig(THESIS / "figures/polypgen_sequence_dice.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
