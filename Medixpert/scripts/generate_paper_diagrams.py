import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _rounded_box(ax, x, y, w, h, text, fc="#f4f7fb", ec="#365f8f", fontsize=10):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def generate_workflow(path):
    fig, ax = plt.subplots(figsize=(14, 4), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = [
        (0.02, 0.30, 0.17, 0.4, "Fundus\nImage Input"),
        (0.22, 0.30, 0.17, 0.4, "Quality Check\n+ Resize/Normalize"),
        (0.42, 0.30, 0.17, 0.4, "Binary Classifier\n(Diabetic vs\nNon-Diabetic)"),
        (0.62, 0.30, 0.17, 0.4, "5-Class Severity\nClassifier\n(If Diabetic)"),
        (0.82, 0.30, 0.16, 0.4, "Confidence +\nClinical\nRecommendation"),
    ]

    for n in nodes:
        _rounded_box(ax, *n)

    for i in range(len(nodes) - 1):
        x1 = nodes[i][0] + nodes[i][2]
        y1 = nodes[i][1] + nodes[i][3] / 2
        x2 = nodes[i + 1][0]
        y2 = nodes[i + 1][1] + nodes[i + 1][3] / 2
        arrow = FancyArrowPatch((x1 + 0.005, y1), (x2 - 0.005, y2), arrowstyle="-|>", mutation_scale=18, linewidth=1.4, color="#264653")
        ax.add_patch(arrow)

    ax.text(0.5, 0.93, "Medixpert Diabetic Retinopathy Workflow", ha="center", va="center", fontsize=14, weight="bold")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_model_chart(path):
    labels = ["ResNet50", "EfficientNet-B0", "Binary Head"]
    accuracy = [91.3, 89.0, 95.0]
    complexity = [23.5, 4.0, 0.3]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax1 = plt.subplots(figsize=(9, 5), dpi=220)
    bars1 = ax1.bar(x - w / 2, accuracy, w, label="Accuracy (%)", color="#2a9d8f")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + w / 2, complexity, w, label="Params (Millions)", color="#e76f51")
    ax2.set_ylabel("Parameters (Millions)")
    ax2.set_ylim(0, 26)

    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", fontsize=9)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", fontsize=9)

    ax1.set_title("Model Methodology Comparison: Accuracy vs Complexity", fontsize=12, weight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_architecture(path):
    fig, ax = plt.subplots(figsize=(12, 5), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blocks = [
        (0.03, 0.32, 0.16, 0.36, "Input\n224x224 RGB", "#e3f2fd"),
        (0.23, 0.32, 0.20, 0.36, "ResNet50 Backbone\n(Pretrained)", "#e8f5e9"),
        (0.47, 0.32, 0.14, 0.36, "Global Avg\nPooling", "#fff8e1"),
        (0.65, 0.32, 0.14, 0.36, "FC Layer\n(2048->5)", "#fce4ec"),
        (0.83, 0.32, 0.14, 0.36, "Softmax\nProbabilities", "#ede7f6"),
    ]

    for x, y, w, h, t, fc in blocks:
        _rounded_box(ax, x, y, w, h, t, fc=fc, ec="#355070", fontsize=10)

    for i in range(len(blocks) - 1):
        x1 = blocks[i][0] + blocks[i][2]
        y1 = blocks[i][1] + blocks[i][3] / 2
        x2 = blocks[i + 1][0]
        y2 = blocks[i + 1][1] + blocks[i + 1][3] / 2
        arr = FancyArrowPatch((x1 + 0.01, y1), (x2 - 0.01, y2), arrowstyle="-|>", mutation_scale=20, linewidth=1.6, color="#1d3557")
        ax.add_patch(arr)

    ax.text(0.33, 0.18, "Phase 1: Freeze Backbone", ha="center", fontsize=10, color="#1d3557")
    ax.text(0.70, 0.18, "Phase 2: Full Fine-Tuning", ha="center", fontsize=10, color="#1d3557")
    ax.text(0.5, 0.92, "ResNet50-Based Medixpert DR Classification Architecture", ha="center", fontsize=14, weight="bold")

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    generate_workflow("workflow_diagram.png")
    generate_model_chart("model_comparison_chart.png")
    generate_architecture("architecture_diagram.png")
    print("Generated: workflow_diagram.png, model_comparison_chart.png, architecture_diagram.png")


if __name__ == "__main__":
    main()
