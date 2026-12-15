"""Сравнение CHIEF, TOAD и среднего их баллов на сохранённых парах."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from chief_primary_experiment import reference_for
from toad_binary import DATA, extract, selected
from toad_patch_benchmark import evaluate, load_bags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("chief_toad_ensemble"))
    parser.add_argument("--extract-dir", type=Path, default=Path("features_primary"))
    parser.add_argument("--encoder", type=Path, default=Path("weights/resnet50-0676ba61.pth"))
    args = parser.parse_args()
    args.csv = DATA / "TCIA Biobank Pathology Portal.csv"
    args.manifest = Path("review.csv")
    args.slides = DATA / "PKG - Biobank_CMB-GEC_v7" / "CMB-GEC"
    args.device, args.tiles, args.seed, args.epochs, args.lr = "cpu", 256, 42, 20, .0003
    args.features = args.extract_dir
    torch.set_num_threads(4)
    if args.features.resolve() == Path("features").resolve():
        parser.error("--extract-dir must differ from the original features folder")
    chief = json.loads(Path("chief_primary_experiment/details.json").read_text(encoding="utf-8"))
    test_rows = selected(args)
    primary = chief["primary_candidates"]
    bags, refs, encoder_id = load_bags(Path("features"), test_rows, 256)
    # Берём тот же список дополнительных слайдов CHIEF и повторяем сетку патчей.
    args.out.mkdir(exist_ok=False, parents=True)
    pending = [row for row in primary if not (args.features / (row["slide_id"]+".pt")).is_file()]
    if pending:
        extract(args, pending)
    extra_bags, extra_refs, extra_encoder = load_bags(args.features, primary, 256)
    if encoder_id != extra_encoder:
        raise ValueError("Разные веса ResNet-50")
    for sid, ref in extra_refs.items():
        expected = reference_for(args.slides / (sid+".svs"))
        if any(ref[key] != expected[key] for key in ("coords", "patch_level0")):
            raise ValueError(f"Отличаются координаты CHIEF: {sid}")
    refs.update(extra_refs)
    bags.update(extra_bags)
    if {sid: len(ref["coords"]) for sid, ref in refs.items()} != chief["patches_by_slide"]:
        raise ValueError("Отличается число патчей")
    historic = json.loads(Path("chief_results/paired_comparison.json").read_text())["resnet_TOAD"]
    pairs = [(r["positive"], r["negative"]) for r in historic["pairs"]]
    results = {}
    summary = []
    for mode, rows in (("metastases_only", test_rows), ("with_primary_candidates", test_rows+primary)):
        toad = evaluate(rows, bags, pairs, args, test_rows=test_rows)
        chief_run = chief["results"][mode]
        ensemble = []
        for left, right in zip(toad["pairs"], chief_run["pairs"], strict=True):
            pos, neg = left["positive"], left["negative"]
            expected_train = sorted({row["patient_id"] for row in rows
                                     if row["patient_id"] not in (pos,neg)})
            assert (pos,neg) == (right["positive"],right["negative"])
            assert expected_train == left["train_patients"] == right["train_patients"]
            assert not ({pos,neg} & set(expected_train))
            assert all(set(left["slides"][pid]) == set(right["slides"][pid]) for pid in (pos,neg))
            if mode == "metastases_only":
                old = historic["pairs"][len(ensemble)]
                assert left["credit"] == old["credit"]
                assert all(abs(left[k]-old[k]) < 0.0001 for k in ("positive_score","negative_score"))
            # Равные веса заданы заранее и не подбираются по тестовым парам.
            positive = mean((left["positive_score"],right["positive_score"]))
            negative = mean((left["negative_score"],right["negative_score"]))
            credit = 1 if positive>negative else 0 if positive<negative else .5
            ensemble.append(dict(positive=pos,negative=neg,positive_score=positive,
                                 negative_score=negative,credit=credit))
        credit = sum(fold["credit"] for fold in ensemble)
        combined = dict(pairs=ensemble,credits=credit,pairwise_auc=credit/len(pairs))
        results[mode] = {"TOAD":toad,"CHIEF":chief_run,"Ensemble":combined}
        for name, result in results[mode].items():
            summary.append([mode,name,len(pairs),result["credits"],result["pairwise_auc"],
                            len(expected_train)])
    with (args.out/"comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["training","model","pairs","credits","pairwise_auc","training_patients"])
        writer.writerows(summary)
    (args.out/"details.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
