"""Сравнение покрытия SVS для бинарного TOAD. Запуск из папки со скриптом."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import openslide
import torch
from PIL import Image, ImageDraw

from toad_binary import DATA, extract, fit, selected


def load_bags(folder, rows, limit):
    features, metadata, encoders = {}, {}, set()
    for row in rows:
        sid = row["slide_id"]
        data = torch.load(folder / f"{sid}.pt", map_location="cpu", weights_only=True)
        bag = data["features"]
        if (data["slide"] != sid or data["tile_limit"] != limit or bag.ndim != 2
                or bag.shape[1] != 1024 or not 0 < len(bag) <= limit
                or len(data["coords"]) != len(bag) or not bag.isfinite().all()):
            raise ValueError(f"Некорректные признаки в {folder}: {sid}")
        features[sid] = bag
        metadata[sid] = data
        encoders.add(data["encoder"])
    if len(encoders) != 1:
        raise ValueError(f"В {folder} смешаны энкодеры")
    return features, metadata, encoders.pop()


def preview(path, arms, target, sample_count):
    # На обзоре рисуем все позиции, а под ним показываем выборку реальных патчей.
    # Цветные контуры отображают покрытие и не являются разметкой опухоли.
    with openslide.OpenSlide(str(path)) as slide:
        width, height = slide.dimensions
        overview = slide.get_thumbnail((720, 420)).convert("RGB")
        card = Image.new("RGB", (768, len(arms) * (450 + 110*((sample_count+7)//8))), "white")
        draw = ImageDraw.Draw(card)
        top = 0
        for name, data in arms.items():
            dx, dy = data["patch_level0"]
            coords = data["coords"]
            marked = overview.copy()
            pen = ImageDraw.Draw(marked)
            sx, sy = marked.width / width, marked.height / height
            for x, y in coords:
                pen.rectangle((x*sx, y*sy, (x+dx)*sx, (y+dy)*sy), outline="#008d8d")
            draw.text((8, top+5), f"{path.stem} | {name} | {len(coords)} patches", fill="black")
            card.paste(marked, (8, top+24))
            count = min(sample_count, len(coords))
            for i in range(count):
                x, y = coords[i*len(coords)//count]
                patch = slide.read_region((x, y), 0, (dx, dy)).convert("RGB")
                patch.thumbnail((90, 90))
                left = 8+95*(i%8)
                y_screen = top+450+110*(i//8)
                card.paste(patch, (left, y_screen))
                draw.text((left, y_screen+90), f"{x},{y}", fill="black")
            top += 450 + 110*((sample_count+7)//8)
        card.save(target)


def evaluate(rows, bags, pairs, args, trainer=fit, test_rows=None):
    comparisons = []
    test_rows = rows if test_rows is None else test_rows
    for pos, neg in pairs:
        held = {pos, neg}
        train = [row for row in rows if row["patient_id"] not in held]
        model = trainer(train, bags, args)
        scores = {pid: {} for pid in held}
        with torch.inference_mode():
            for row in test_rows:
                pid, sid = row["patient_id"], row["slide_id"]
                if pid in held:
                    scores[pid][sid] = model(bags[sid].to(args.device)).sigmoid().item()
        positive = mean(scores[pos].values())
        negative = mean(scores[neg].values())
        credit = 1 if positive > negative else (0 if positive < negative else .5)
        comparisons.append(dict(positive=pos, negative=neg, positive_score=positive,
                                negative_score=negative, credit=credit, slides=scores,
                                train_patients=sorted({row["patient_id"] for row in train})))
    credits = sum(pair["credit"] for pair in comparisons)
    return dict(pairs=comparisons, credits=credits, pairwise_auc=credits/len(pairs),
                patches_by_slide={sid: len(bag) for sid, bag in bags.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract-b", "preview", "compare"])
    for name, default in {
        "csv": DATA/"TCIA Biobank Pathology Portal.csv",
        "slides": DATA/"PKG - Biobank_CMB-GEC_v7"/"CMB-GEC",
        "manifest": "review.csv", "features-a": "features", "features-b": "features_1024",
        "encoder": Path("weights/resnet50-0676ba61.pth"), "out": "patch_benchmark",
    }.items():
        parser.add_argument("--"+name, type=Path, default=default)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--preview-count", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.preview_count < 1 or not 0 < args.lr < float("inf"):
        parser.error("Проверьте epochs, preview-count и lr")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = selected(args)
    if args.mode == "extract-b":
        if args.features_a.resolve() == args.features_b.resolve():
            parser.error("Укажите отдельную папку признаков B")
        args.features, args.tiles = args.features_b, 1024
        return extract(args, rows)
    a, meta_a, encoder_a = load_bags(args.features_a, rows, 256)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "preview":
        # Обзоры A доступны сразу. Когда B готов, добавляем его в те же листы.
        meta_b = None
        if args.features_b.exists():
            _, meta_b, encoder_b = load_bags(args.features_b, rows, 1024)
            if encoder_a != encoder_b:
                raise ValueError("A и B должны использовать одинаковые веса ResNet-50")
        for row in rows:
            sid = row["slide_id"]
            arms = {"A": meta_a[sid]}
            if meta_b is not None:
                arms["B"] = meta_b[sid]
            preview(args.slides/(sid+".svs"), arms, args.out/(sid+".png"), args.preview_count)
        return
    b, meta_b, encoder_b = load_bags(args.features_b, rows, 1024)
    if encoder_a != encoder_b or any(
        meta_a[sid]["patch_level0"] != meta_b[sid]["patch_level0"] for sid in a
    ):
        raise ValueError("A и B должны использовать одинаковые веса и масштаб")
    patient_labels = {}
    for row in rows:
        pid, label = row["patient_id"], row["label"]
        if patient_labels.setdefault(pid, label) != label:
            raise ValueError(f"Несогласованные метки пациента {pid}")
    positives = sorted(pid for pid, label in patient_labels.items() if label == "1")
    negatives = sorted(pid for pid, label in patient_labels.items() if label == "0")
    if min(len(positives), len(negatives)) < 2:
        raise ValueError("Для парного разбиения нужны хотя бы два пациента каждого класса")
    # Оба пациента в каждой паре оцениваются одной моделью.
    pairs = list(product(positives, negatives))
    result_a = evaluate(rows, a, pairs, args)
    result_b = evaluate(rows, b, pairs, args)
    report = dict(A=result_a, B=result_b, delta=result_b["pairwise_auc"]-result_a["pairwise_auc"],
                  pair_count=len(pairs), patients_by_class={"0":len(negatives),"1":len(positives)},
                  constant_baseline=.5, seed=args.seed, epochs=args.epochs, lr=args.lr,
                  encoder=encoder_a)
    with (args.out/"paired_comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"A: {result_a['credits']}/{len(pairs)} | B: {result_b['credits']}/{len(pairs)}")


if __name__ == "__main__":
    main()


