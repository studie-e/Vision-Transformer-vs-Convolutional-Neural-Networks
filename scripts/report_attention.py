"""Rebuild CIFAR-10 Figures 3 and 4 from locked test scores and paired validation samples."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.datasets import CIFAR10

from src.checkpoint import load_checkpoint
from src.data import make_eval_transform
from src.models import resnet, vit


def select_examples(rows):
    """Choose the two lowest and highest recall classes, then the lowest index per outcome."""
    grouped = {i: [] for i in range(10)}
    for row in rows:
        grouped[row["label"]].append(row)
    if any(len(group) != 500 for group in grouped.values()):
        raise ValueError("Expected 500 validation examples per class")
    ranked = sorted(grouped, key=lambda i: (sum(r["vit"] == i for r in grouped[i]), i))
    return [min((r for r in grouped[i] if (r["vit"] == i) == correct),
                key=lambda r: r["index"])
            for i in ranked[:2] + ranked[-2:] for correct in (True, False)]


def rollout(weights):
    """Compose row-normalized attention plus the residual path, from input to output."""
    identity = torch.eye(weights[0].shape[-1], device=weights[0].device, dtype=weights[0].dtype)
    joint = identity
    for layer in weights:
        attention = layer.mean(dim=1) + identity
        joint = (attention / attention.sum(-1, keepdim=True)) @ joint
    return joint


def grad_cam(model, images):
    """Use each predicted logit and the last residual stage, before global pooling."""
    features = model.stages(model.stem(images))
    logits = model.head(model.pool(features).flatten(1))
    scores = logits.gather(1, logits.argmax(1, keepdim=True))
    gradient, = torch.autograd.grad(scores.sum(), features)
    alpha = gradient.mean((2, 3), keepdim=True)
    heat = (features.detach() * alpha).sum(1).relu()
    return logits.detach(), heat


def load_model(meta, module):
    path = Path(meta["checkpoint_path"].replace(chr(92), "/"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from the paired run: {path}")
    config = json.loads(path.with_name("metadata.json").read_text("utf8"))["config"]
    model = module.build_model(config)
    model.load_state_dict(load_checkpoint(path)["model"])
    return model.eval()


def paired_maps():
    paired = Path("results/baseline/paired")
    meta = json.loads((paired / "d50_s42_provenance.json").read_text("utf8"))
    manifest = Path("results/splits/split_seed2026_manifest.json")
    val_ids = json.loads(manifest.read_text("utf8"))["val_indices"]
    with (paired / "d50_s42_errors.csv").open(encoding="utf8") as stream:
        rows = [{k: int(r[k]) for k in ("label", "index", "vit", "resnet")} for r in csv.DictReader(stream)]
    if sorted(val_ids) != sorted(r["index"] for r in rows):
        raise ValueError("Validation IDs differ from the stored run")
    for key in ("vit", "resnet"):
        m = meta[key]
        if (m["split"], m["ratio"], m["split_seed"], m["train_seed"]) != ("val", "0.50", 2026, 42):
            raise ValueError("Wrong split, ratio or seeds")
        if sum(r["label"] == r[key] for r in rows) != m["correct"]:
            raise ValueError("Accuracy differs from the stored run")
    selected = select_examples(rows)
    data = CIFAR10("data", train=True, download=False)
    samples = [data[row["index"]] for row in selected]
    images = torch.stack([make_eval_transform()(image) for image, _ in samples])
    transformer = load_model(meta["vit"], vit)
    with torch.no_grad():
        logits = transformer(images)
        weights = transformer.get_attention_weights()
        cls = weights[-1][:, :, 0, 1:].mean(1).reshape(-1, 8, 8)
        flow = rollout(weights)[:, 0, 1:].reshape(-1, 8, 8)
    cnn_logits, cam = grad_cam(load_model(meta["resnet"], resnet), images)
    if [y for _, y in samples] != [r["label"] for r in selected]:
        raise ValueError("Ground truth differs from the stored evaluation")
    for key, outputs in (("vit", logits), ("resnet", cnn_logits)):
        if outputs.argmax(1).tolist() != [r[key] for r in selected]:
            raise ValueError(f"{key} predictions differ from the stored evaluation")
    print("Verified (index, label, ViT, ResNet):",
          [(r["index"], r["label"], r["vit"], r["resnet"]) for r in selected])
    return samples, selected, (cls, flow, cam)


def plot_attention(output):
    samples, selected, maps = paired_maps()
    labels = ["Máy bay", "Ô tô", "Chim", "Mèo", "Hươu", "Chó", "Ếch", "Ngựa", "Tàu", "Xe tải"]
    fig = plt.figure(figsize=(3.24, 4.18))
    centers = [.082, .233, .384, .535, .682, .801, .929]
    for x, title in zip(centers, ("Ảnh", "CLS", "Rollout", "CAM", "Thật", "ViT", "ResNet")):
        fig.text(x, .968, title, ha="center", va="center", weight="bold", fontsize=7.2)
    for i, ((image, _), row) in enumerate(zip(samples, selected)):
        y = .881 - i * .113 - .008 * (i // 2)
        for j, values in enumerate((image, *(heat[i] for heat in maps))):
            ax = fig.add_axes([centers[j] - .071, y - .055, .142, .110])
            if j:
                vmax = float(values.max())
                if not torch.isfinite(values).all() or vmax <= 0:
                    raise ValueError("Empty or invalid heatmap")
                ax.imshow(values.numpy(), cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            else:
                ax.imshow(image, interpolation="nearest")
            ax.axis("off")
        for x, key in zip(centers[4:], ("label", "vit", "resnet")):
            wrong = row[key] != row["label"]
            fig.text(x, y, labels[row[key]], fontsize=7.7, ha="center", va="center",
                     color="#952a18" if wrong else "#151515", weight="bold" if wrong else "normal")
        if i in (1, 3, 5):
            fig.add_artist(plt.Line2D([.01, .99], [y-.0605]*2, color=".6", lw=.5))
    fig.savefig(output / "attention.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def plot_test(output):
    with Path("results/final_test/summary.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(3.24, 1.76))
    fig.subplots_adjust(left=.14, bottom=.16, top=.83, right=.97)
    for model, label, marker, color in (("resnet", "ResNet", "o", "#15558a"), ("vit", "ViT", "s", "#a3380b")):
        series = sorted((r for r in rows if r["model"] == f"src.models.{model}:build_model"),
                        key=lambda r: float(r["ratio"]))
        if [float(r["ratio"]) for r in series] != [.1, .5, 1.] or any(
                r["split"] != "test" or int(r["n_seeds"]) != 3 for r in series):
            raise ValueError("Expected three test means, each over three seeds")
        ax.errorbar([0, 1, 2], [100*float(r["mean_accuracy"]) for r in series],
                    yerr=[100*float(r["std_accuracy"]) for r in series],
                    color=color, marker=marker, ms=4, lw=1.4, capsize=3, label=label)
    ax.set_xticks([0, 1, 2], ["10%", "50%", "100%"])
    ax.set(xlim=(-.2, 2.2), ylim=(45, 95), ylabel="Độ chính xác (%)")
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=.4, color=".82")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .965), frameon=False, ncol=2, borderaxespad=0)
    fig.savefig(output / "scaling.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5})
    output = Path("reports/figures")
    output.mkdir(exist_ok=True, parents=True)
    plot_attention(output)
    plot_test(output)


if __name__ == "__main__":
    main()
