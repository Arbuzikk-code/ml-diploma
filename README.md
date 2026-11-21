# Классификация сетевого трафика методами машинного обучения (ВКР)

Классификатор записей NetFlow «норма / атака» (бинарная задача) и «тип атаки» (многоклассовая задача) на датасете NF-CSE-CIC-IDS2018-v2 с проверкой обобщающей способности на NF-UNSW-NB15-v2. Сравниваются шесть алгоритмов: Logistic Regression, Decision Tree, Random Forest, LightGBM, Linear SVM, MLP.

## Структура

| Файл | Содержание |
|---|---|
| `01_eda_preprocessing.ipynb` | Разделы 1–4: план работы, постановка задачи, разведочный анализ (EDA), сравнение с NF-UNSW-NB15-v2, предобработка и групповое разбиение train / validation / test (70 / 15 / 15). Выход — `data/processed/*.parquet`. |
| `02_binary.ipynb` | Разделы 5–6: базовая модель, выбор реализации бустинга, шесть алгоритмов, подбор гиперпараметров, балансировка, анализ ошибок и класса Infilteration, итоговый замер на test (6.8), обоснованность метрик (6.8.1), политика порога (6.8.2). Выход — реестр финальных моделей `models/final_registry.json`. |
| `03_multiclass.ipynb` | Раздел 7: многоклассовая задача на объединённой схеме классов (7.1.1), подбор и балансировка, итоговый замер на test (7.6), сравнение бинарной и многоклассовой постановок, единый замер времени (7.8.2), каскад (7.8.3), leave-one-attack-out (7.8.4). |
| `04_interpretation_transfer.ipynb` | Разделы 8–9: какие атаки находит каждый алгоритм, уверенность модели, важность признаков и SHAP (8.3), перенос на NF-UNSW-NB15-v2, набор признаков без отпечатка ОС, Isolation Forest (9.4). |
| `05_cascade_conclusions.ipynb` | Разделы 10–11: выбор архитектуры классификатора (двухуровневая система или одиночная модель) по validation, итоговая проверка на test, конфигурация системы для сервиса (`models/system/`), выводы и чек-лист корректности. |
| `archive/traffic_classifier_monolith.ipynb` | Исходный единый ноутбук до разделения на пять этапов; не запускается и не поддерживается. |

Модули:

| Модуль | Назначение |
|---|---|
| `config.py` | Пути, `RANDOM_STATE`, цвета, `save_table` / `save_figure`. |
| `preprocessing.py` | Единый формат столбцов обоих датасетов, удаляемые признаки, исправление разметки, свёртка повторов (столбец `n`), разбиение, наборы признаков (`select_features`), исключённые классы, `prepare_features` — подготовка признаков для модели (одна для ноутбуков и сервиса). |
| `training.py` | Реестр шести алгоритмов, пространства поиска, случайный поиск гиперпараметров, балансировка. |
| `evaluation.py` | `Evaluator` и `MulticlassEvaluator`: метрики по строкам и по потокам, таблицы, графики, бутстреп, пороги по FPR, замер времени. |
| `cache.py` | Кеш обученных моделей, предсказаний и тяжёлых таблиц (`models/`, `results/tables/`). |
| `cascade.py` | Двухуровневая система «обнаружение → тип атаки» (раздел 10): решающие правила, метрики с меткой «тип не определён», устойчивость порога, сохранение конфигурации (`models/system/manifest.json`) и `predict(frame)` для сервиса. |
| `common.py` | Общие объекты ноутбуков 02–05: загрузка данных, вариант B без Infilteration, реестр финальных моделей, данные многоклассовой задачи, сводка времени выполнения. |
| `run_pipeline.py` | Headless-запуск конвейера `01 → 05` без Jupyter: `--recompute`, `--from`, `--only`, `--timeout`, `--dry-run`; печатает время этапов, останавливается на первой ошибке и возвращает код 1. |

Результаты: таблицы — `results/tables/*.csv`, рисунки — `results/figures/*.png`.

**Единицы подсчёта.** После свёртки повторов строка выборки — уникальный вектор признаков с меткой, поток — исходная запись NetFlow; столбец `n` — число потоков в строке. Метрики приводятся по строкам (основная единица сравнения алгоритмов) и по потокам (вес `n`, ближе к нагрузке на SOC).

## Данные

Исходные файлы в git не входят (каталог `data/` в `.gitignore`). Источник — Parquet-копии NetFlow-датасетов University of Queensland (NF-v2) на Kaggle. Перед запуском положить в `data/raw/`:

- `NF-CSE-CIC-IDS2018-V2.parquet` — основной датасет;
- `NF-UNSW-NB15-V2.parquet` — датасет для проверки обобщения.

Ноутбук 01 создаёт `data/processed/*.parquet`; ноутбуки 02–05 читают только их.

## Зависимости

Python 3.11.18. Точные версии библиотек — `requirements.txt`, conda-окружение с теми же версиями — `environment.yml`:

```bash
pip install -r requirements.txt
# или
conda env create -f environment.yml && conda activate ml-diploma
```

Версии в `requirements.txt` совпадают с таблицей «Окружение» ниже и с `versions` в `models/system/manifest.json`: при другой версии scikit-learn или LightGBM ответы моделей могут отличаться. Зависимости сервиса (`FastAPI`, `uvicorn`, `pydantic`, `pytest`, `httpx`, `psutil`) — отдельный файл `service/requirements-service.txt`.

## Порядок запуска

Весь конвейер запускается одной командой без Jupyter:

```bash
python run_pipeline.py              # 01 → 05, флаг RECOMPUTE как в ноутбуках (обычно False — из кеша)
python run_pipeline.py --recompute  # полный пересчёт: RECOMPUTE = True на время прогона
python run_pipeline.py --from 03    # начиная с третьего этапа
python run_pipeline.py --only 05    # один этап
python run_pipeline.py --dry-run    # показать план, ничего не запускать
```

Скрипт выполняет ноутбуки по порядку (`nbconvert --execute --inplace`), печатает время каждого этапа и общий итог, останавливается на первой же ошибке и возвращает код 1; успешный прогон — код 0. Выходы ноутбуков сохраняются в сами файлы.

Ноутбуки запускаются из корня репозитория строго по порядку: `01 → 02 → 03 → 04 → 05`. Ноутбуки не делят состояние в памяти: каждый следующий читает файлы предыдущих (`data/processed/`, `models/`, `results/tables/`).

Первая ячейка каждого ноутбука задаёт флаг `RECOMPUTE`:

- `RECOMPUTE = False` (по умолчанию) — обученные модели, предсказания, замеры времени и тяжёлые таблицы берутся из кеша (`models/`, `results/tables/`); прогон занимает минуты, числа совпадают с текстом.
- `RECOMPUTE = True` — всё считается заново и кеш перезаписывается; замеры времени при этом изменятся.

Каталог `models/` (кеш) в git не входит; без него первый запуск с `RECOMPUTE = False` обучит недостающие модели. Конфигурация выбранной системы — `models/system/manifest.json` и копии её моделей; их создаёт раздел 10.8 ноутбука 05, а `cascade.predict(frame)` читает только эти файлы.

## Сервис классификатора

Пакет `service/nids_service` — программная реализация системы, выбранной в разделе 10 (кандидат C1): уровень 1 — бинарный LightGBM (оценка атаки s₁ и порог τ₁), уровень 2 — Random Forest, обученный только на атаках (тип и порог уверенности τ₃). Модели не переобучаются: сервис читает `models/system/manifest.json` и файлы моделей, а логику не дублирует — подготовка признаков `preprocessing.prepare_features`, решающее правило `cascade.predict` (модули корня репозитория).

Установка (Python 3.11.18; версии библиотек — как в `manifest["versions"]`):

```bash
pip install -r service/requirements-service.txt
```

Нужен каталог `models/system/` (`manifest.json`, `level1.joblib`, `level2.joblib`): его создаёт раздел 10.8 ноутбука 05.

### Структура пакета

| Файл | Содержание |
|---|---|
| `service/nids_service/model.py` | загрузка manifest и моделей один раз на процесс, сравнение версий библиотек с manifest (несовпадение sklearn / lightgbm — предупреждение в лог), сводка модели |
| `service/nids_service/schema.py` | схема входа: обязательные признаки, сквозные поля, проверки записей по отдельности |
| `service/nids_service/core.py` | `classify` — ответ на пачку записей, `calibrate` — новый τ₁ по норме целевой сети |
| `service/nids_service/cli.py` | `python -m nids_service {classify, calibrate, info}` |
| `service/nids_service/api.py` | FastAPI: `POST /classify`, `GET /health`, `GET /model` |
| `service/tests/` | испытания (pytest): эквивалентность разделу 10, предобработка, некорректный вход, API, детерминизм, калибровка, CLI |
| `service/benchmarks/perf.py` | пропускная способность и задержка → `results/tables/service_perf.csv` |

### Формат входа

Записи NetFlow-v2 с именами столбцов как в NF-CSE-CIC-IDS2018-v2. Обязательны 25 признаков `manifest["features"]`; любые другие столбцы допускаются и на ответ не влияют. Сквозные поля возвращаются без изменений: `IPV4_SRC_ADDR`, `L4_SRC_PORT`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `flow_id` и любые столбцы из параметра `passthrough`.

```json
{"PROTOCOL": 6, "L7_PROTO": 7, "IN_BYTES": 3601, "IN_PKTS": 6, "...": "остальные признаки manifest[\"features\"]",
 "IPV4_SRC_ADDR": "192.168.1.0", "flow_id": "f0"}
```

Ошибки входа:

- нет обязательного признака — ошибка всей пачки (422 в API, код возврата 2 в CLI);
- пропуск (NaN), не число, бесконечность, отрицательное значение, нецелое значение в целом поле, выход за диапазон типа — запись получает `verdict = "ошибка входных данных"` и причину в `error`, остальные записи обрабатываются.

### Формат выхода

| Столбец | Содержание |
|---|---|
| `verdict` | `норма` / `атака` / `ошибка входных данных` |
| `attack_type` | тип атаки или `null` (у нормы и при «тип не определён») |
| `type_status` | `норма` / `тип определён` / `тип не определён` |
| `score_l1` | оценка атаки уровня 1, s₁(x) — вероятность атаки для бинарной модели |
| `confidence_l2` | наибольшая вероятность типа, p₂; у нормы — `null` |
| `alpha` | уровень FPR, по которому взят порог τ₁ |
| `model_version` | дата создания manifest и первые 12 знаков SHA-1 его файла |
| `error` | причина ошибки входа или `null` |

Пример ответа (реальный вывод на строке test):

```json
{"flow_id": "f0", "IPV4_SRC_ADDR": "192.168.1.0", "verdict": "атака", "attack_type": "SSH-Bruteforce",
 "type_status": "тип определён", "score_l1": 0.9998389, "confidence_l2": 1.0, "alpha": 0.001,
 "model_version": "2026-11-21T02:39:25#4fed0776d3ed", "error": null}
```

### Командная строка

```bash
python -m nids_service classify flows.parquet -o verdicts.jsonl --batch-size 100000
python -m nids_service classify flows.csv -o verdicts.parquet --alpha 0.0001
python -m nids_service calibrate benign.parquet --alpha 0.001 --weight-col n -o manifest.calibrated.json
python -m nids_service info
```

Команды запускаются из каталога `service/`; из корня репозитория — с `PYTHONPATH=service`. Вход — csv, parquet или jsonl, выход — jsonl, csv или parquet; файлы читаются и пишутся пачками (`--batch-size`, по умолчанию 100 000 записей). `info` печатает сводку конфигурации: архитектуру, признаки, классы, α, τ₁, τ₃, версии.

### HTTP API

```bash
cd service && uvicorn nids_service.api:app --host 127.0.0.1 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model
curl -s -X POST http://127.0.0.1:8000/classify -H 'Content-Type: application/json' \
  -d '{"records": [{"PROTOCOL": 6, "L7_PROTO": 7, "IN_BYTES": 3601, "...": "остальные признаки"}], "alpha": 0.001}'
```

```python
import httpx, pandas as pd

frame = pd.read_parquet('flows.parquet').head(1000)
answer = httpx.post('http://127.0.0.1:8000/classify', json={'records': frame.to_dict(orient='records')}, timeout=60).json()
print(answer['n_errors'], pd.DataFrame(answer['results']).head())
```

Ответ `POST /classify`: `{"results": [...], "model_version": ..., "alpha": 0.001, "n_errors": 0}`. Порядок записей сохраняется. Ограничение пачки — переменная окружения `NIDS_MAX_RECORDS` (по умолчанию 100 000), путь к manifest — `NIDS_MANIFEST`. Ошибки входа — 422 с перечнем проблем: `{"detail": {"error": ..., "problems": [...]}}`.

### Калибровка порога

τ₁ из manifest получен по норме validation исходного датасета. На другой сети FPR будет другим (раздел 6.8.2), поэтому порог калибруется по её норме: `calibrate` берёт оценки s₁ записей нормы целевой сети, применяет `evaluation.threshold_at_fpr` (по потокам, если задан `--weight-col`, иначе по записям), пишет **копию** manifest с новым τ₁, α, датой и числом записей нормы. Исходный manifest не перезаписывается; полученный файл передаётся в `classify --manifest PATH` и в `NIDS_MANIFEST`.

### Ограничения

- Классифицируется **один поток** (запись NetFlow-v2): контекста соединения, полезной нагрузки и последовательности пакетов нет.
- Порог исходной сети не переносится на другую сеть без калибровки: FPR по потокам может отличаться в разы (раздел 6.8.2).
- Перенос между датасетами ограничен: recall на NF-UNSW-NB15-v2 падает, у классов без аналога — особенно (раздел 9).
- Класс `Infilteration` в обучении не участвовал, поэтому система относит такие потоки к норме (раздел 6.7).

### Схема компонентов

```mermaid
flowchart LR
  IN["Записи NetFlow-v2<br/>csv / parquet / jsonl / JSON"] --> CLI["cli.py<br/>classify · calibrate · info"]
  IN --> API["api.py<br/>POST /classify · GET /health · GET /model"]
  CLI --> CORE["core.classify"]
  API --> CORE
  CORE --> SCHEMA["schema.py<br/>обязательные признаки, сквозные поля,<br/>проверки записей"]
  SCHEMA --> PREP["preprocessing.prepare_features<br/>типы · l7_family · clean_columns · model_frame"]
  PREP --> CASCADE["cascade.predict"]
  MAN["models/system/manifest.json<br/>classes · features · tau1 · tau3"] --> CASCADE
  MAN --> SCHEMA
  CASCADE --> L1["level1.joblib<br/>LightGBM: s1(x)"]
  CASCADE --> L2["level2.joblib<br/>RandomForest: p2(k|x)"]
  L1 --> OUT["verdict · attack_type · type_status<br/>score_l1 · confidence_l2"]
  L2 --> OUT
  OUT --> RESULT["core.py → ответ пачки"]
  CAL["core.calibrate<br/>threshold_at_fpr по норме сети"] --> MAN2["manifest.calibrated.json"]
  MAN2 --> CASCADE
```

### Испытания

```bash
python -m pytest service/tests -q         # 42 испытания
python service/benchmarks/perf.py         # пропускная способность → results/tables/service_perf.csv
```

Пропускная способность (7 повторов, медиана, пачка 100 000 записей): 118 тыс. записей/с при всех потоках и 26 тыс. при одном потоке; `POST /classify` — 0,7 с на 10 000 записей; пиковая память процесса 462 МБ. Окружение замера (процессор, ОЗУ, версии) записано в тот же файл. Испытания эквивалентности используют `models/system/reference_test.parquet` (ответы раздела 10.5); без него эти два испытания пропускаются.

## Окружение

Conda-окружение `ml-diploma`, Python 3.11.18. Версии библиотек, на которых получены результаты:

| Пакет | Версия |
|---|---|
| pandas | 2.3.3 |
| numpy | 2.3.5 |
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 |
| xgboost | 3.2.0 |
| imbalanced-learn | 0.14.2 |
| scipy | 1.17.1 |
| pyarrow | 26.0.0 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| threadpoolctl | 3.7.0 |
| joblib | 1.6.0 |

Замеры времени получены на Intel Core i5-10400 (6 ядер, 12 логических потоков).
