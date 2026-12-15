"""Ансамбль BinaryTOAD и CHIEF. Python 3.10+, только стандартная библиотека.

Из папки outputs:
    python ensemble_50_50.py
    python ensemble_50_50.py --input chief_toad_ensemble/details.json --save repeat.json

Вход: результаты уже обученных моделей по каждой тестовой паре. Скрипт
воспроизводит этап объединения из chief_toad_ensemble.py без чтения SVS,
обучения и обращения к Qwen. Секция Ensemble во входном файле необязательна:
если она есть, сверяем с ней вычисления, но не используем её для прогноза.
Выходной JSON содержит коды пациентов. Существующий файл не перезаписываем.
"""
import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean

DEFAULT = Path(__file__).resolve().parent / "chief_toad_ensemble" / "details.json"
MODES = {"metastases_only": "Только метастазы",
         "with_primary_candidates": "С вероятными первичными срезами"}


def require(ok, message):
    # Не используем assert для проверки данных: его можно отключить ключом -O.
    if not ok:
        raise ValueError(message)


def score(x):
    require(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1,
            "Ожидается конечное число от 0 до 1")
    return x


def credit(positive, negative):
    # Сравниваем без округления. Порог классификации 0,5 здесь не применяется.
    return 1 if positive > negative else 0 if positive < negative else 0.5


def indexed(rows):
    # Порядок записей разных моделей может отличаться.
    result = {}
    for row in rows:
        key = row["positive"], row["negative"]
        require(key[0] != key[1] and key not in result, f"Ошибка пары {key}")
        result[key] = row
    require(result, "Нет тестовых пар")
    return result


def patient_score(row, patient, field):
    # Сначала усредняем оценки слайдов ОДНОГО пациента внутри одной модели.
    values = row["slides"][patient]
    require(values, "Нет слайдов пациента")
    value = mean(score(v) for v in values.values())
    require(math.isclose(value, score(row[field]), abs_tol=1e-12, rel_tol=0),
            "Баллы пациента и его слайдов не согласуются")
    return value


def combine(left, right):
    """Объединить два набора пар одного режима обучения."""
    a, b = indexed(left["pairs"]), indexed(right["pairs"])
    require(a.keys() == b.keys(), "У моделей разные тестовые пары")
    pos, neg = {p for p, n in a}, {n for p, n in a}
    require(pos.isdisjoint(neg) and set(product(pos, neg)) == set(a),
            "Нужны все пары двух непересекающихся классов")
    pairs = []
    for key, x in a.items():
        y = b[key]
        train = set(x["train_patients"])
        require(train and train == set(y["train_patients"]) and train.isdisjoint(key),
                f"Разное обучение или утечка в паре {key}")
        require(set(x["slides"]) == set(y["slides"]) == set(key),
                "Не совпадают тестовые пациенты")
        pair = dict(positive=key[0], negative=key[1])
        for patient, field in zip(key, ("positive_score", "negative_score")):
            require(x["slides"][patient].keys() == y["slides"][patient].keys(),
                    "Не совпадают тестовые слайды")
            # Заранее заданные веса 50/50. Не оптимизируем их на тесте.
            # Усредняются непрерывные баллы пациента, а не AUC или классы.
            pair[field] = mean((patient_score(x, patient, field),
                                patient_score(y, patient, field)))
        pair["credit"] = credit(pair["positive_score"], pair["negative_score"])
        pairs.append(pair)
    total = sum(p["credit"] for p in pairs)
    return dict(pairs=pairs, credits=total, pairwise_auc=total / len(pairs))


def verify(result, saved):
    # Проверяем каждую оценку и каждый зачёт, а не только итоговую метрику.
    a, b = indexed(result["pairs"]), indexed(saved["pairs"])
    require(a.keys() == b.keys(), "В эталоне другой состав пар")
    for key, row in a.items():
        for field in ("positive_score", "negative_score", "credit"):
            require(math.isclose(row[field], b[key][field], abs_tol=1e-12, rel_tol=0),
                    f"Расхождение с эталоном: {key}, {field}")
    for field in ("credits", "pairwise_auc"):
        require(math.isclose(result[field], saved[field], abs_tol=1e-12, rel_tol=0),
                f"Расхождение по {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--save", type=Path, help="Новый файл для результатов ансамбля")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    output = {}
    reference = None
    for mode, name in MODES.items():
        block = data[mode]
        result = combine(block["TOAD"], block["CHIEF"])
        keys = set(indexed(result["pairs"]))
        require(reference is None or keys == reference, "В режимах разные тестовые пары")
        reference = keys
        status = "без эталона"
        if "Ensemble" in block:
            verify(result, block["Ensemble"])
            status = "совпадает с эталоном"
        output[mode] = result
        print(f"{name}: {result['credits']:g}/{len(keys)}, "
              f"парная AUC {result['pairwise_auc']:.6f}, {status}")
    if args.save:
        with args.save.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
