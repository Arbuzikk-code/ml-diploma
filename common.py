"""Общие объекты ноутбуков 02–05: загрузка готовых данных, конфигурация финальных моделей, реестр, сводка времени.

Ноутбуки не делятся состоянием в памяти: связь только через файлы (data/processed/*.parquet, models/, results/tables/*.csv).
Всё, что раньше жило в переменных одного большого ноутбука и нужно нескольким ноутбукам, определено здесь.
"""
import ast
import json
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import preprocessing as prep
import training
from cache import ModelCache, data_fingerprint
from config import PROCESSED_DIR, RANDOM_STATE, REGISTRY_FILE, TABLES_DIR, save_table
from evaluation import Evaluator


# ---------------------------------------------------------------------------
# Данные (результат ноутбука 01)
# ---------------------------------------------------------------------------
def load_processed():
    """train / val / test (основной набор), *_full (все 32 признака), unsw (основной набор) и unsw_full."""
    names = ['train', 'val', 'test', 'train_full', 'val_full', 'test_full', 'unsw', 'unsw_full']
    data = {name: pd.read_parquet(PROCESSED_DIR / f'{name}.parquet') for name in names}
    data['df_unsw'] = data.pop('unsw_full')
    return data


def make_feature_sets(frame):
    """Наборы признаков раздела 4.3. frame — любая таблица с теми же столбцами (например, train_full): нужны только имена."""
    return {
        'основной': prep.select_features(frame),
        '+ L4_DST_PORT': prep.select_features(frame, with_port=True),
        '+ TTL': prep.select_features(frame, with_ttl=True),
        '+ окно TCP': prep.select_features(frame, with_port=False, with_ttl=False, with_window=True),
        '+ порт + TTL + окно TCP': prep.select_features(frame, with_port=True, with_ttl=True, with_window=True),
    }


# ---------------------------------------------------------------------------
# Вариант B (раздел 6.7): обучение без исключённых классов
# ---------------------------------------------------------------------------
def build_variant_B(train, val, X_train, X_val, features):
    """Данные варианта B: готовые части без prep.EXCLUDED_CLASSES; линейный препроцессор заново на отфильтрованном train (дёшево)."""
    keep_train, keep_val = (prep.main_mask(part).to_numpy() for part in (train, val))
    train_B, val_B = (part.loc[keep].reset_index(drop=True) for part, keep in zip((train, val), (keep_train, keep_val)))
    train_B = prep.refresh_conflict(train_B, features)          # конфликт только с исключённым классом больше не конфликт
    y_train_B, y_val_B = train_B['Label'].to_numpy(), val_B['Label'].to_numpy()
    X_train_B, X_val_B = (X.loc[keep].reset_index(drop=True) for X, keep in zip((X_train, X_val), (keep_train, keep_val)))
    linear_pre_B = prep.make_linear_preprocessor(features)
    DATA_B = {'tree': (X_train_B, X_val_B), 'linear': (linear_pre_B.fit_transform(X_train_B), linear_pre_B.transform(X_val_B))}
    return SimpleNamespace(keep_train=keep_train, keep_val=keep_val, train_B=train_B, val_B=val_B, y_train_B=y_train_B,
                           y_val_B=y_val_B, X_train_B=X_train_B, X_val_B=X_val_B, linear_pre_B=linear_pre_B, DATA_B=DATA_B)


def build_test_B(test, features, linear_pre_B):
    """Данные test без исключённых классов (раздел 6.8) и их представление для линейных моделей."""
    X_test = prep.model_frame(test, features)
    keep_test = prep.main_mask(test).to_numpy()
    test_B = test.loc[keep_test].reset_index(drop=True)
    X_test_B = X_test.loc[keep_test].reset_index(drop=True)
    return SimpleNamespace(X_test=X_test, keep_test=keep_test, test_B=test_B, y_test_B=test_B['Label'].to_numpy(), X_test_B=X_test_B,
                           TEST_DATA={'tree': X_test_B, 'linear': linear_pre_B.transform(X_test_B)})


def choose_final_balance(specs, balance_names, final_runs):
    """Балансировка финальной конфигурации — та, что выбрана в 6.4 (для остальных алгоритмов её не было)."""
    return {name: next((option for (model_name, option), run in balance_names.items()
                        if model_name == name and run == final_runs[name]), 'нет') for name in specs}


def make_fit_final(specs, best_params, final_balance, cache):
    """fit_final(name, X_fit, y_fit) -> (модель, время обучения): финальная конфигурация алгоритма из 6.5 на заданном train.

    Обученная модель кешируется (ключ: алгоритм, параметры, балансировка, отпечаток X_fit и y_fit); при попадании в кеш
    время обучения берётся из models/*.json, а не из загрузки модели."""
    def fit_final(name, X_fit, y_fit):
        spec, params, option = specs[name], best_params[name], final_balance[name]

        def make_and_fit():
            if option == 'веса классов':
                return spec.make(**params, class_weight='balanced').fit(X_fit, y_fit)
            if option == 'undersampling':
                rows = training.undersample_rows(y_fit, ratio=1.0, random_state=RANDOM_STATE)
                return spec.make(**params).fit(training.take(X_fit, rows), y_fit[rows])
            if option == 'SMOTE':
                X_smote, y_smote = training.smote(X_fit, y_fit, ratio=1.0, random_state=RANDOM_STATE)
                return spec.make(**params).fit(X_smote, y_smote)
            return spec.make(**params).fit(X_fit, y_fit)

        key = {'kind': 'fit_final', 'name': name, 'params': repr(sorted(params.items(), key=lambda kv: kv[0])), 'balance': option,
               'random_state': RANDOM_STATE, 'data': data_fingerprint(X_fit, y_fit)}
        return cache.fit(key, make_and_fit, name=f'{name} {option}')
    return fit_final


def info_B(balance):
    return {'Признаки': 'основной', 'Балансировка': balance, 'Обучение на': 'train без Infilteration'}


# ---------------------------------------------------------------------------
# Реестр финальных моделей (models/final_registry.json)
# ---------------------------------------------------------------------------
def write_registry(specs, best_params, final_balance, final_runs_B, final_models_B, cache, ev_B, path=REGISTRY_FILE):
    """Для каждого алгоритма: файл модели варианта B, имя прогона, тип данных, балансировка, параметры, время обучения."""
    registry = {}
    for name, spec in specs.items():
        entry = cache.entry_for(final_models_B[name])
        registry[name] = {'model_file': str(entry.model_path).replace('\\', '/'), 'run': final_runs_B[name], 'data': spec.data,
                          'balance': final_balance[name], 'params': repr(best_params[name]),
                          'fit_seconds': ev_B.results[final_runs_B[name]].record['Обучение, с']}
    Path(path).write_text(json.dumps(registry, ensure_ascii=False, indent=1), encoding='utf-8')
    return registry


def read_registry(path=REGISTRY_FILE):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class LazyModels(Mapping):
    """Словарь «алгоритм → финальная модель»: файл читается при первом обращении (гигабайтный Random Forest — только если нужен)."""

    def __init__(self, registry, cache):
        self._registry, self._cache, self._loaded = registry, cache, {}

    def __getitem__(self, name):
        if name not in self._loaded:
            import joblib
            model = joblib.load(self._registry[name]['model_file'])
            model._cache_stem = Path(self._registry[name]['model_file']).stem
            self._loaded[name] = model
        return self._loaded[name]

    def __iter__(self):
        return iter(self._registry)

    def __len__(self):
        return len(self._registry)


def load_binary_state(cache):
    """Состояние бинарной задачи для ноутбуков 03–05: данные варианта B, финальные модели из реестра, предсказания на validation и test.

    Предсказания и замеры времени берутся из кеша моделей (те же числа, что в 02_binary.ipynb), модели грузятся лениво."""
    registry = read_registry()
    P = load_processed()
    specs = training.model_specs(RANDOM_STATE)
    features = make_feature_sets(P['train_full'])['основной']
    X_train, X_val = (prep.model_frame(P[name], features) for name in ('train', 'val'))
    B = build_variant_B(P['train'], P['val'], X_train, X_val, features)
    T = build_test_B(P['test'], features, B.linear_pre_B)

    best_params = {name: ast.literal_eval(entry['params']) for name, entry in registry.items()}
    final_balance = {name: entry['balance'] for name, entry in registry.items()}
    final_runs_B = {name: entry['run'] for name, entry in registry.items()}
    final_models_B = LazyModels(registry, cache)

    ev_B = Evaluator(B.X_train_B, B.y_train_B, B.X_val_B, B.y_val_B, attack_val=B.val_B['Attack'], cache=cache,
                     weights=B.val_B['n'])
    ev_test = Evaluator(B.X_train_B, B.y_train_B, T.X_test_B, T.y_test_B, attack_val=T.test_B['Attack'], split_name='test', cache=cache,
                        weights=T.test_B['n'])
    for name, spec in specs.items():
        run, seconds = final_runs_B[name], registry[name]['fit_seconds']
        ev_B.score(_LazyScoreModel(final_models_B, name), run, X_val=B.DATA_B[spec.data][1], train_time=seconds,
                   **info_B(final_balance[name]), Выборка='validation без Infilteration')
        ev_test.score(_LazyScoreModel(final_models_B, name), run, X_val=T.TEST_DATA[spec.data], train_time=seconds,
                      **info_B(final_balance[name]), Выборка='test без Infilteration')
    return SimpleNamespace(registry=registry, P=P, specs=specs, features=features, X_train=X_train, X_val=X_val, B=B, T=T,
                           best_params=best_params, final_balance=final_balance, final_runs_B=final_runs_B,
                           final_models_B=final_models_B, ev_B=ev_B, ev_test=ev_test)


class _LazyScoreModel:
    """Обёртка над ленивой моделью для Evaluator.score: предсказания из кеша, настоящая модель — только при промахе."""

    def __init__(self, models, name):
        self._models, self._name = models, name
        self._cache_stem = Path(models._registry[name]['model_file']).stem

    def __getattr__(self, attr):
        return getattr(self._models[self._name], attr)

    def __repr__(self):
        return repr(self._models[self._name])


# ---------------------------------------------------------------------------
# Сводка времени (хуки IPython стоят в первой ячейке каждого ноутбука)
# ---------------------------------------------------------------------------
def format_duration(seconds):
    seconds = round(seconds)
    if seconds < 60:
        return f'{seconds} с'
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f'{minutes} мин {seconds:02d} с'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} ч {minutes:02d} мин'


def runtime_report(notebook_file, cell_times, nb_start, top_cells=15):
    """Сводка времени ноутбука: самые долгие ячейки и время по разделам; таблица разделов — results/tables/runtime_<имя>.csv."""
    from IPython.display import display
    notebook_file = Path(notebook_file)
    cell_place, section, number = {}, 'до раздела 3', 0
    for cell in json.loads(notebook_file.read_text(encoding='utf-8'))['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            headers = [line.lstrip('#').strip() for line in source.splitlines() if line.startswith('#')]
            section = headers[0] if headers else section
        elif cell['cell_type'] == 'code':
            number += 1
            cell_place.setdefault(source.strip(), (number, section))

    def caption(source):
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        return (lines[0] if lines else '')[:70]

    if not cell_times:          # в ноутбуке нет других ячеек кода (например, 05 пока без вычислений)
        by_section = pd.DataFrame(columns=['Секунд', 'Ячеек', 'Время', 'Доля, %'])
        save_table(by_section, f'runtime_{notebook_file.stem}')
        print(f'{notebook_file.name}: вычислений нет, выполнен за {format_duration(time.perf_counter() - nb_start)}')
        return by_section
    runtime = pd.DataFrame(cell_times)          # текущая ячейка ещё не записана: её хук срабатывает после
    place = runtime['source'].str.strip().map(lambda s: cell_place.get(s, ('?', '?')))
    runtime['Ячейка №'] = place.str[0]
    runtime['Раздел'] = place.str[1]
    runtime['Начало ячейки'] = runtime['source'].map(caption)
    runtime['Время'] = runtime['seconds'].map(format_duration)
    runtime['Доля, %'] = runtime['seconds'] / runtime['seconds'].sum() * 100

    total = time.perf_counter() - nb_start
    print(f'{notebook_file.name}: выполнен за {format_duration(total)} '
          f'(вычисления в ячейках — {format_duration(runtime["seconds"].sum())}, ячеек: {len(runtime)}, '
          f'с ошибкой: {(~runtime["ok"]).sum()})')
    slowest = runtime.nlargest(top_cells, 'seconds')
    print(f'\n{top_cells} самых долгих ячеек:')
    display(slowest[['Ячейка №', 'Раздел', 'Начало ячейки', 'Время', 'Доля, %']].reset_index(drop=True)
            .style.format({'Доля, %': '{:.1f}'}).bar(subset='Доля, %', color='#eb6834', vmin=0))

    by_section = (runtime.groupby('Раздел', sort=False)['seconds'].agg(['sum', 'size'])
                  .rename(columns={'sum': 'Секунд', 'size': 'Ячеек'}).sort_values('Секунд', ascending=False))
    by_section['Время'] = by_section['Секунд'].map(format_duration)
    by_section['Доля, %'] = by_section['Секунд'] / by_section['Секунд'].sum() * 100
    save_table(by_section, f'runtime_{notebook_file.stem}')
    print('\nВремя по разделам:')
    display(by_section[['Время', 'Ячеек', 'Доля, %']].style.format({'Доля, %': '{:.1f}'}).bar(subset='Доля, %', color='#2a78d6', vmin=0))
    return by_section


# ---------------------------------------------------------------------------
# Многоклассовая задача (раздел 7, ноутбук 03)
# ---------------------------------------------------------------------------
def collapse_merged(part, features, mapping):
    """Переименование классов mapping и свёртка повторов по паре «вектор (features) + новый класс» с суммированием n.

    Строки, ставшие повторами после объединения (вектор, общий для HOIC и Web attack), сливаются в одну — первую по порядку;
    порядок остальных строк не меняется. Возвращает (часть, число свёрнутых строк)."""
    if not mapping:
        return part, 0
    out = part.copy()
    out['Attack'] = out['Attack'].astype(str).map(lambda a: mapping.get(a, a))
    key = pd.Series(prep.row_hash(out, features)).astype(str) + '|' + out['Attack'].to_numpy()
    out['n'] = out['n'].groupby(key.to_numpy()).transform('sum').to_numpy()
    keep = ~key.duplicated(keep='first').to_numpy()
    collapsed = int((~keep).sum())
    out = out.loc[keep].reset_index(drop=True)
    assert out['n'].sum() == part['n'].sum()                     # потоки при свёртке не теряются
    return out, collapsed


def map_rows(src, dst, features):
    """Для каждой строки dst — позиция строки src с тем же вектором признаков (features). Ответ модели зависит только от вектора,
    поэтому предсказания, посчитанные на src, переносятся на dst без повторного вызова модели."""
    src_hash, dst_hash = (pd.Series(prep.row_hash(frame, list(features))).astype(str) for frame in (src, dst))
    first = pd.Series(np.arange(len(src_hash)), index=src_hash.to_numpy())
    first = first[~first.index.duplicated(keep='first')]
    idx = first.reindex(dst_hash.to_numpy()).to_numpy()
    assert not np.isnan(idx.astype('float64')).any(), 'есть строки dst без вектора в src'
    return idx.astype('int64')


def load_multiclass_data(sets=('A',), scheme='объединённая'):
    """Данные многоклассовой задачи: те же части data/processed, строки только классов задачи (prep.multiclass_mask).

    scheme — схема классов (prep.MULTICLASS_SCHEMES): «объединённая» (основная, 7.1.1) — HOIC и Web attack сведены в
    Web attacks (HTTP), повторы «вектор + новый класс» свёрнуты внутри каждой части с суммированием n (разбиение не меняется);
    «исходная» — HOIC и Web attack раздельно, FTP-21 failed исключён (анализ 7.1).
    y — коды классов (индексы в списке классов схемы), w — число потоков в строке (n). Для каждого набора признаков
    ('A' — основной, 27 признаков; 'B' — без отпечатка ОС, 25) — таблицы признаков, маски разделимых строк (вектор в части
    встречается только в одном классе; считается внутри многоклассового подмножества части) и линейное представление
    (препроцессор обучается только на train; test преобразуется отдельно — transform_linear)."""
    P = load_processed()
    cfg = prep.MULTICLASS_SCHEMES[scheme]
    feature_sets = {'A': make_feature_sets(P['train_full'])['основной'], 'B': prep.select_features(P['train_full'], without=prep.OS_FINGERPRINT)}
    parts, collapsed = {}, {}
    for name in ('train', 'val', 'test'):
        part = P[name][prep.multiclass_mask(P[name], scheme)].reset_index(drop=True)
        parts[name], collapsed[name] = collapse_merged(part, feature_sets['A'], cfg['merge'])
    prep.assert_multiclass_classes(parts['train'], cfg['classes'])
    index = {c: i for i, c in enumerate(cfg['classes'])}
    y = {name: part['Attack'].astype(str).map(index).to_numpy(dtype='int64') for name, part in parts.items()}
    w = {name: part['n'].to_numpy('float64') for name, part in parts.items()}
    views = {}
    for key in sets:
        cols = feature_sets[key]
        X = {name: prep.model_frame(part, cols) for name, part in parts.items()}
        separable = {name: ~prep.refresh_conflict(part, cols)['conflict'].to_numpy() for name, part in parts.items()}
        pre = prep.make_linear_preprocessor(cols)
        linear = {'train': pre.fit_transform(X['train']), 'val': pre.transform(X['val'])}
        views[key] = SimpleNamespace(features=cols, X=X, separable=separable, linear_pre=pre, X_linear=linear)
    return SimpleNamespace(P=P, parts=parts, y=y, w=w, views=views, classes=list(cfg['classes']), scheme=scheme, collapsed=collapsed)
