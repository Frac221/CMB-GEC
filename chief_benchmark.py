"""CHIEF versus ResNet-50 + TOAD on identical SVS regions and patient pairs."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys

import openslide
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision import transforms

from toad_binary import DATA, selected
from toad_patch_benchmark import evaluate, load_bags


def models(repo):
    weights = repo / "model_weight"
    files = [weights / name for name in (
        "CHIEF_CTransPath.pth", "CHIEF_pretraining.pth", "Text_emdding.pth")]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Нужны официальные файлы CHIEF: " + ", ".join(missing))
    sys.path.insert(0, str(repo))
    from models.CHIEF import CHIEF
    from models.ctran import ctranspath

    # Официальный конструктор ищет Text_emdding.pth относительно корня репозитория.
    previous = Path.cwd()
    try:
        os.chdir(repo)
        aggregator = CHIEF(size_arg="small", dropout=True, n_classes=2)
    finally:
        os.chdir(previous)
    encoder = ctranspath()
    encoder.head = torch.nn.Identity()
    encoder.load_state_dict(torch.load(files[0], map_location="cpu", weights_only=True)["model"])
    aggregator.load_state_dict(torch.load(files[1], map_location="cpu", weights_only=True))
    hashes = {}
    for file in files:
        with file.open("rb") as stream:
            hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return encoder.eval(), aggregator.eval(), hashes


def embed_slides(refs, args, encoder, aggregator):
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    encoder.to(args.device)
    aggregator.to(args.device)
    bags = {}
    with torch.inference_mode():
        for sid, ref in refs.items():
            chunks = []
            with openslide.OpenSlide(str(args.slides / (sid + ".svs"))) as slide:
                for start in range(0, len(ref["coords"]), args.batch):
                    coords = ref["coords"][start:start + args.batch]
                    patches = [
                        transform(slide.read_region(xy, 0, ref["patch_level0"]).convert("RGB")
                                  .resize((256, 256), Image.Resampling.BILINEAR))
                        for xy in coords
                    ]
                    chunks.append(encoder(torch.stack(patches).to(args.device)))
            features = torch.cat(chunks)
            if features.shape != (len(ref["coords"]), 768) or not features.isfinite().all():
                raise ValueError(f"Некорректные признаки CTransPath: {sid}")
            # Эквивалент официального WSI_feature. Он вычисляется до прибавления
            # признаков органа. Диагноз и орган забора в модель не передаются.
            attention, _ = aggregator.attention_net(features)
            vector = attention.T.softmax(dim=1) @ features
            if vector.shape != (1, 768) or not vector.isfinite().all():
                raise ValueError(f"Некорректный вектор CHIEF: {sid}")
            bags[sid] = vector.cpu()
            print(f"{sid}: {len(features)} патчей", flush=True)
    return bags


def train_linear(rows, bags, _args):
    # В каждом разбиении учим только бинарную линейную голову на пяти пациентах.
    patient_size = Counter(row["patient_id"] for row in rows)
    classifier = LogisticRegression(C=1.0, max_iter=1000)
    classifier.fit(
        torch.cat([bags[row["slide_id"]] for row in rows]).numpy(),
        [int(row["label"]) for row in rows],
        sample_weight=[1 / patient_size[row["patient_id"]] for row in rows],
    )
    return lambda bag: torch.tensor(classifier.decision_function(bag.cpu().numpy())[0])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chief-repo", type=Path, default=Path("CHIEF"))
    cli.add_argument("--out", type=Path, default=Path("chief_results"))
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    if args.batch < 1:
        cli.error("--batch должен быть положительным")
    torch.set_num_threads(4)
    args.csv = DATA / "TCIA Biobank Pathology Portal.csv"
    args.manifest = Path("review.csv")
    args.slides = DATA / "PKG - Biobank_CMB-GEC_v7" / "CMB-GEC"
    args.seed, args.epochs, args.lr = 42, 20, .0003
    rows = selected(args)
    _, refs, _ = load_bags(Path("features"), rows, 256)
    by_label = [sorted({r["patient_id"] for r in rows if r["label"] == label})
                for label in ("1", "0")]
    if min(map(len, by_label)) < 2 or set(by_label[0]) & set(by_label[1]):
        raise ValueError("Нужны согласованные метки и хотя бы два пациента каждого класса")
    pairs = list(product(*by_label))
    baseline = json.loads(Path("encoder_results/ResNet-50.json").read_text())
    actual_counts = {sid: len(ref["coords"]) for sid, ref in refs.items()}
    if (pairs != [(p["positive"], p["negative"]) for p in baseline["pairs"]]
            or actual_counts != baseline["patches_by_slide"]):
        raise ValueError("Протокол текущих данных отличается от результата ResNet-50")
    encoder, aggregator, hashes = models(args.chief_repo.resolve())
    args.out.mkdir(exist_ok=False, parents=True)
    bags = embed_slides(refs, args, encoder, aggregator)
    chief = evaluate(rows, bags, pairs, args, trainer=train_linear)
    chief["patches_by_slide"] = actual_counts
    report = dict(weights_sha256=hashes, CHIEF=chief, resnet_TOAD=baseline)
    (args.out / "paired_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (args.out / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pipeline", "slides", "patches", "pairs", "credits", "pairwise_auc"])
        for name, result in [("ResNet-50 + BinaryTOAD", baseline), ("CHIEF + logistic regression", chief)]:
            writer.writerow([name, len(rows), sum(actual_counts.values()), len(pairs),
                             result["credits"], result["pairwise_auc"]])


if __name__ == "__main__":
    main()
