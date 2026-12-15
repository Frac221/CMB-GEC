"""CHIEF: влияние добавления вероятных первичных срезов на проверку по метастазам."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import openslide
import torch

from chief_benchmark import embed_slides, models, train_linear
from toad_binary import DATA, read_csv, selected
from toad_patch_benchmark import evaluate, load_bags


PRIMARY_SITES = {
    "Esophageal Carcinoma": {"ESOPHAGUS", "ESOPHAGUS, LOWER THIRD"},
    "Gastric Carcinoma": {"STOMACH"},
    "Adenocarcinoma of the Gastroesophageal Junction": {
        "GASTROESOPHAGEAL JUNCTION", "STOMACH"},
}


def primary_candidates(args, metastases):
    metadata = {r["pub_subspec_id"]: r for r in read_csv(args.csv)}
    held_ids = {row["slide_id"] for row in metastases}
    candidates = []
    for row in read_csv(args.manifest):
        sid = row["slide_id"]
        source = metadata[sid]
        primary = source["Primary_Diagnosis"]
        if (sid not in held_ids and row["confirmed"] == "pending"
                and source["Tumor_Segment_Acceptable"] == "Y"
                and source["Source_Site"] in PRIMARY_SITES.get(primary, set())
                and "metastatic" not in source["Pathology_Diagnosis"].casefold()):
            assert row["label"] == str(int(primary == "Esophageal Carcinoma"))
            candidates.append(row)
    return candidates


def reference_for(path):
    # Повторяем сетку A: участок 128 мкм, маска ткани и максимум 256 позиций.
    with openslide.OpenSlide(str(path)) as slide:
        width, height = slide.dimensions
        dx, dy = [max(1, round(128 / float(slide.properties["openslide.mpp-" + axis])))
                  for axis in ("x", "y")]
        image = np.asarray(slide.get_thumbnail((1024, 1024)).convert("RGB"), dtype=int)
        mask = (np.ptp(image, axis=2) > 18) & (image.mean(2) < 225)
        coords = [(x, y) for y in range(0, height-dy+1, dy) for x in range(0, width-dx+1, dx)
                  if mask[int((y+dy/2)*mask.shape[0]/height),
                          int((x+dx/2)*mask.shape[1]/width)]]
    if not coords:
        raise ValueError(f"Маска не нашла ткани: {path}")
    indexes = np.linspace(0, len(coords)-1, min(256, len(coords)), dtype=int)
    return dict(coords=[coords[i] for i in indexes], patch_level0=(dx, dy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("chief_primary_experiment"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    args.csv = DATA / "TCIA Biobank Pathology Portal.csv"
    args.manifest = Path("review.csv")
    args.slides = DATA / "PKG - Biobank_CMB-GEC_v7" / "CMB-GEC"
    torch.set_num_threads(4)
    metastases = selected(args)
    _, refs, _ = load_bags(Path("features"), metastases, 256)
    primary = primary_candidates(args, metastases)
    if not primary:
        raise ValueError("Нет дополнительных слайдов")
    for row in primary:
        sid = row["slide_id"]
        refs[sid] = reference_for(args.slides / (sid + ".svs"))
    historical = json.loads(Path("chief_results/paired_comparison.json").read_text())
    baseline = historical["CHIEF"]
    pairs = [(p["positive"], p["negative"]) for p in baseline["pairs"]]
    classes = {r["patient_id"]: r["label"] for r in metastases}
    assert set(pairs) == {(p, n) for p in classes for n in classes
                          if classes[p] == "1" and classes[n] == "0"}
    for row in primary:
        assert classes.get(row["patient_id"], row["label"]) == row["label"]
    encoder, aggregator, hashes = models(Path("CHIEF").resolve())
    assert hashes == historical["weights_sha256"], "Отличаются веса CHIEF"
    args.out.mkdir(exist_ok=False, parents=True)
    bags = {}
    # Вектор каждого слайда вычисляем один раз и переиспользуем во всех разбиениях.
    for sid, ref in refs.items():
        bags.update(embed_slides({sid: ref}, args, encoder, aggregator))
    results = {}
    for name, rows in (("metastases_only", metastases), ("with_primary_candidates", metastases + primary)):
        report = evaluate(rows, bags, pairs, args, trainer=train_linear, test_rows=metastases)
        for fold in report["pairs"]:
            test = {fold["positive"], fold["negative"]}
            train = [row for row in rows if row["patient_id"] not in test]
            assert not test.intersection(fold["train_patients"])
            assert set(fold["train_patients"]) == {row["patient_id"] for row in train}
            assert {sid for slides in fold["slides"].values() for sid in slides} == {
                row["slide_id"] for row in metastases if row["patient_id"] in test}
            fold["train_slides"] = [row["slide_id"] for row in train]
        results[name] = report
    original = results["metastases_only"]
    for current, previous in zip(original["pairs"], baseline["pairs"], strict=True):
        assert current["credit"] == previous["credit"]
        for key in ("positive_score", "negative_score"):
            assert abs(current[key] - previous[key]) < 0.0001, (key, current[key], previous[key])
    with (args.out / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["training", "pairs", "credits", "pairwise_auc", "training_patients_min",
                         "training_patients_max", "training_slides_min", "training_slides_max"])
        for name, report in results.items():
            patients = [len(f["train_patients"]) for f in report["pairs"]]
            slides = [len(f["train_slides"]) for f in report["pairs"]]
            writer.writerow([name, len(pairs), report["credits"], report["pairwise_auc"],
                             min(patients), max(patients), min(slides), max(slides)])
    (args.out / "details.json").write_text(json.dumps(dict(
        results=results, primary_candidates=primary, weights_sha256=hashes,
        patches_by_slide={sid: len(ref["coords"]) for sid, ref in refs.items()},
    ), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

