# CMB-GEC. Состав проекта

В корне находятся отчёт в Word и PDF, исходник main.tex для Overleaf и файлы, на которые ссылается отчёт. PDF получен из Word. Все указанные пути отсчитываются от этой папки. В данных и журналах есть коды пациентов. Не загружайте папку целиком в Overleaf. Для сборки отчёта достаточно одного main.tex.

## Источники и результаты по разделам отчёта

| Раздел | Что открыть |
|---|---|
| 1. Итоги | [Сравнение моделей](chief_toad_ensemble/comparison.csv), [зачёты пар](chief_toad_ensemble/details.json), [проверка Qwen](holdout_summary.csv) |
| 2. Данные | [Выгрузка TCIA](data/TCIA%20Biobank%20Pathology%20Portal.csv), [реестр](review.csv), [аудит](toad_audit.jsonl). Все 32 SVS лежат в data/PKG - Biobank_CMB-GEC_v7/CMB-GEC. |
| 2. Дополнительные срезы | [Отбор](chief_primary_experiment.py), [сводка](chief_primary_experiment/comparison.csv), [состав обучения](chief_primary_experiment/details.json) |
| 3. Патчи и признаки | [TOAD](toad_binary.py), [сравнение сеток](toad_patch_benchmark.py), [результаты A и B](patch_benchmark/paired_comparison.json), [энкодеры](encoder_results/comparison.csv) |
| 3. Сравнение с CHIEF | [Обработка слайдов](chief_benchmark.py), [таблица](chief_results/comparison.csv), [детали](chief_results/paired_comparison.json) |
| 4. Проверка и ансамбль | [Проверка с исключением одного пациента](patient_validation.json), [полный эксперимент](chief_toad_ensemble.py), [отдельный расчёт 50/50](ensemble_50_50.py) |
| 5. Qwen | [Инструкция](QWEN_V2.md), [первый прогон](bench100.html), [сравнение версий](comparison_v2.csv), [план новых вопросов](holdout_plan.json), [все ответы](holdout_results.csv), [интерактивный отчёт](holdout.html) |

## Быстрая проверка

Запускайте команды из этой папки с Python 3.12. Для этих команд дополнительные библиотеки, повторное обучение и подключение к Ollama не требуются.

```powershell
python -B -X utf8 ensemble_50_50.py
python -B -X utf8 qwen_results_v2.py --audit
python -B -X utf8 test_qwen_v2.py
python -B -X utf8 -c "from holdout_grade import generate,summary; print(list(summary(generate())))"
```

Эталон ансамбля — 11/12 и 12/12. На новых вопросах ассистент прошёл 83 проверки из 100. Для новых запросов нужен установленный отдельно Ollama с qwen3.6:27b. Версия модели и контрольные суммы записаны в планах. Для воспроизведения исторических проверок сохранены обе версии ассистента, журналы и исходные имена файлов.

## Полные эксперименты

- Для анализа SVS установите зависимости в отдельной среде командой `python -m pip install -r requirements.txt`. Список отражает версии, использованные в проекте. Окружение Python и установщики не входят в комплект.
- В features и features_1024 лежат признаки для основной и расширенной сеток. В features_primary — признаки дополнительных срезов. В patch_benchmark есть изображения сравнения и отдельные обзоры сетки A в preview_A. В weights находится ResNet-50, в toad_binary.pt — обученный классификатор. Для CHIEF сохранены три использованные группы весов, код модели и утилита инициализации из [репозитория CHIEF](https://github.com/hms-dbmi/CHIEF/tree/1abed334e674ad2b6ee0430d1ce7d0b566420bb4) и файл CHIEF/LICENSE.
- Для отдельного эксперимента encoder_benchmark.py нужна другая среда с timm==1.0.31 и huggingface_hub==2.6.0 вместо старого timm для CHIEF. Веса UNI2-h и Virchow2 недоступны, что отражено в таблице энкодеров. Они не использовались для ансамбля.
- Изменены только пути к данным, признакам и весам в скриптах обработки изображений и команды в инструкции. Для повторных экспериментов выбирайте новые каталоги и имена выходных файлов. Сценарии, которые используют фиксированные имена журналов, запускайте на отдельной копии. Не меняйте исходные файлы проверок, от них зависят контрольные суммы.
- SHA256SUMS.txt содержит контрольные суммы файлов на момент подготовки папки. При переносе копируйте структуру целиком.
