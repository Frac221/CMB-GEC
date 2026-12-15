"""Проверяемый отчёт CHIEF/TOAD. Python 3.10+, стандартная библиотека."""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

MODES = {"metastases_only": "Только метастазы",
         "with_primary_candidates": "С добавлением вероятных первичных срезов"}
MODELS = ("TOAD", "CHIEF", "Ensemble")
NO_DATA = "В сохранённых результатах нет достаточных данных для такого вывода."


def check(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(folder):
    # Все численные утверждения вычисляем из результатов каждой пары.
    with (folder / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    data = json.loads((folder / "details.json").read_text(encoding="utf-8-sig"))
    cards = {}
    counts = {}
    scores = {}
    expected = None
    for line, row in enumerate(table, 2):
        mode, model = row["training"], row["model"]
        key = (mode, model)
        check(mode in MODES and model in MODELS and key not in counts, "Неожиданная строка CSV")
        obj = data[mode][model]
        pairs = obj["pairs"]
        won = 0
        records = {}
        for i, p in enumerate(pairs):
            ids = p["positive"], p["negative"]
            a, b = p["positive_score"], p["negative_score"]
            check(all(math.isfinite(x) and 0 <= x <= 1 for x in (a,b)), "Некорректный балл")
            c = 1 if a>b else 0 if a<b else 0.5
            check(ids not in records and ids[0]!=ids[1] and c==p["credit"], "Ошибка пары")
            records[ids] = (a,b,c)
            won += c
            cards[f"{mode}.{model}.{i}"] = (
                f"{MODES[mode]}, {model}. Пациент класса 1 {ids[0]} получил {a:.5f}, "
                f"пациент класса 0 {ids[1]} получил {b:.5f}. Зачёт пары: {c}. "
                f"[details.json#/{mode}/{model}/pairs/{i}]")
        n = len(records)
        check(n and (expected is None or expected==set(records)), "Состав пар различается")
        expected = set(records)
        auc = won/n
        check(n==int(row["pairs"]) and won==float(row["credits"])==obj["credits"]
              and all(math.isclose(auc,x) for x in (float(row["pairwise_auc"]),obj["pairwise_auc"])),
              f"CSV и JSON расходятся в строке {line}")
        counts[key] = (won,n,line)
        scores[key] = records
        cards[f"{mode}.{model}"] = (
            f"{MODES[mode]}, {model}: {won:g}/{n} баллов за ранжирование пар, "
            f"парная AUC {auc:.3f}. [comparison.csv, строка {line}]")
    check(len(counts)==6, "Отсутствуют строки для одного из режимов или моделей")
    for mode in MODES:
        for ids, (a,b,_) in scores[mode,"Ensemble"].items():
            for j, value in enumerate((a,b)):
                avg = sum(scores[mode,m][ids][j] for m in ("TOAD","CHIEF"))/2
                check(math.isclose(value,avg,abs_tol=1e-12), "Ошибка среднего ансамбля")
        t,c,e = (counts[mode,m] for m in MODELS)
        cards[mode+".contrast"] = (
            f"{MODES[mode]}. Разница по сумме баллов CHIEF минус TOAD: {c[0]-t[0]:+g}; "
            f"ансамбль минус CHIEF: {e[0]-c[0]:+g}. "
            f"[comparison.csv, строки {t[2]}, {c[2]}, {e[2]}]")
    for model in MODELS:
        before,after = (counts[m,model] for m in MODES)
        cards[model+".change"] = (
            f"{model}: добавление вероятных первичных срезов изменило результат "
            f"с {before[0]:g}/{before[1]} до {after[0]:g}/{after[1]}. "
            f"[comparison.csv, строки {before[2]}, {after[2]}]")
    cards["metric"] = (f"Пара засчитывается, когда балл пациента класса 1 выше балла "
                       f"пациента класса 0. Проверены {len(expected)} пар, "
                       f"составленных из {len(set(x for pair in expected for x in pair))} пациентов. "
                       "[details.json#/metastases_only/TOAD/pairs]")
    cards["averaging"] = ("Для обеих групп обучения балл ансамбля равен среднему двух "
                          "пациентских баллов TOAD и CHIEF с весами 50/50. "
                          "[details.json#/metastases_only/Ensemble/pairs/0; "
                          "details.json#/with_primary_candidates/Ensemble/pairs/0]")
    return cards


def request_json(url, payload=None):
    headers = {"Content-Type":"application/json"}
    if os.getenv("QWEN_API_KEY"):
        headers["Authorization"] = "Bearer "+os.environ["QWEN_API_KEY"]
    body = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url,data=body,headers=headers),timeout=600) as response:
        return json.load(response)


def explain(args, cards):
    # Qwen выбирает только подтверждённые фразы. Его свободный текст не выводим.
    url = args.url.rstrip("/")
    available = [r["id"] for r in request_json(url+"/models")["data"]]
    model = args.model
    if not model:
        matches = [m for m in available if re.search(r"qwen.*27b",m,re.I)]
        check(len(matches)==1, "Укажите точный --model для Qwen-27B из списка сервера")
        model = matches[0]
    check(model in available and re.search(r"qwen.*27b",model,re.I),
          "Сервер не объявил указанный идентификатор Qwen-27B")
    prompt = ("Выбери факты, прямо отвечающие на вопрос. Если их недостаточно для ответа "
              "на весь вопрос, верни [] (в частности, для диагноза, внешней точности или "
              "морфологической причины ошибки). Ответ — только JSON-массив ключей. "
              "Для общего сравнения выбери contrast обоих режимов, change и metric. "
              "Для вопроса о конкретной паре выбирай её записи. Максимум 12 ключей.")
    # В короткий контекст включаем сводку и только запрошенные пары.
    ids = set(re.findall(r"MSB-\d+", args.question.upper()))
    facts = {k:v for k,v in cards.items() if not k.split(".")[-1].isdigit()}
    if ids:
        pairs = {k:v for k,v in cards.items() if k.split(".")[-1].isdigit()
                 and ids.issubset(set(re.findall(r"MSB-\d+", v)))}
        if not pairs:
            return [NO_DATA]
        facts = pairs
    messages = [dict(role="system",content=prompt),
                dict(role="user",content=json.dumps(dict(facts=facts,question=args.question),
                                                    ensure_ascii=False))]
    if url in ("http://127.0.0.1:11434/v1","http://localhost:11434/v1"):
        schema = {"type":"array","maxItems":12,"items":{"type":"string","enum":list(facts)}}
        reply = request_json(url[:-3]+"/api/chat",dict(model=model,stream=False,think=False,
            options={"temperature":0},messages=messages,format=schema))
        keys = json.loads(reply["message"]["content"])
    else:
        reply = request_json(url+"/chat/completions",dict(model=model,temperature=0,messages=messages))
        keys = json.loads(reply["choices"][0]["message"]["content"])
    check(isinstance(keys,list) and len(keys)<=12 and all(isinstance(k,str) and k in facts for k in keys),
          "Qwen вернул неподтверждённую ссылку")
    return [cards[k] for k in dict.fromkeys(keys)] or [NO_DATA]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question",nargs="?",default="Сравни TOAD, CHIEF и ансамбль в обоих режимах.")
    cli.add_argument("--results",type=Path,default=Path(__file__).parent/"chief_toad_ensemble")
    cli.add_argument("--url",default=os.getenv("QWEN_BASE_URL","http://127.0.0.1:11434/v1"))
    cli.add_argument("--model",default=os.getenv("QWEN_MODEL"))
    cli.add_argument("--audit",action="store_true",help="Проверить и показать сводку без вызова Qwen")
    args = cli.parse_args()
    try:
        cards = evidence(args.results)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        sys.exit(f"{NO_DATA} Ошибка проверки файлов: {exc}")
    if args.audit:
        lines = [text for key,text in cards.items() if not key.split(".")[-1].isdigit()]
    else:
        try:
            lines = explain(args,cards)
        except HTTPError as exc:
            sys.exit(f"Сервер отклонил запрос (HTTP {exc.code}): {exc.read(500).decode(errors='replace')}")
        except (URLError,TimeoutError,OSError) as exc:
            sys.exit(f"Сервис Qwen недоступен: {exc}. Для проверки файлов используйте --audit.")
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            sys.exit(f"Проверенный ответ Qwen не получен: {exc}")
    print("\n".join(lines))


if __name__=="__main__":
    main()
