"""Предобработка NF-CSE-CIC-IDS2018-v2 по выводам EDA.

Порядок шагов (важен, см. раздел 4 ноутбука):
    1. clean_columns   — удалить лишние признаки;
    2. merge_classes   — объединить неразличимые по NetFlow классы;
    3. deduplicate     — оставить один вектор на пару «признаки + класс»;
    4. split_data      — стратифицированное разбиение train / val / test;
    5. make_linear_preprocessor — log1p, one-hot, StandardScaler (fit только на train).

Те же функции применяются к NF-UNSW-NB15-v2 (scaler при этом берётся из обучения на CSE-CIC-2018).
"""
import numpy as np
import pandas as pd
from pandas.util import hash_array
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGETS = ['Label', 'Attack']
SERVICE_COLUMNS = ['n', 'conflict']          # добавляются дедупликацией, в признаки не входят

# ---------------------------------------------------------------------------
# 1. Удаляемые признаки (причины подтверждены в разделе 3.3 ноутбука)
# ---------------------------------------------------------------------------
DROP_REASONS = {
    'FTP_COMMAND_RET_CODE':       'константа (0 во всех строках)',
    'L4_SRC_PORT':                'идентификатор: случайный эфемерный порт',
    'DNS_QUERY_ID':               'идентификатор: случайный номер DNS-запроса',
    'MAX_IP_PKT_LEN':             'копия LONGEST_FLOW_PKT (совпадение 100 %)',
    'ICMP_TYPE':                  'заполнен у 14 % TCP-потоков, доля зависит от класса — артефакт',
    'ICMP_IPV4_TYPE':             'равен ICMP_TYPE // 256, тот же артефакт',
    'SRC_TO_DST_SECOND_BYTES':    'в 92 % равен IN_BYTES, у потоков > 1 с ошибка счётчика (до 6,6e304)',
    'DST_TO_SRC_SECOND_BYTES':    'в 95 % равен OUT_BYTES, у потоков > 1 с ошибка счётчика (до 3,1e73)',
    'FLOW_DURATION_MILLISECONDS': 'переполнение 32-битного счётчика у всех ненулевых значений; '
                                  'после восстановления дублирует DURATION_IN и DURATION_OUT',
}


def clean_columns(df):
    """Удаляет лишние признаки (и IP-адреса, если они есть). Меняет df на месте."""
    df.drop(columns=[c for c in [*DROP_REASONS] if c in df.columns], inplace=True)
    return df


# ---------------------------------------------------------------------------
# 2. Объединение классов
# ---------------------------------------------------------------------------
CLASS_MERGE = {
    # короткие HTTP-потоки на порт 80, полезная нагрузка в NetFlow не попадает
    'Brute Force -Web': 'Web attack',
    'Brute Force -XSS': 'Web attack',
    'SQL Injection': 'Web attack',
    # неудачные TCP-подключения к порту 21, различаются только числом попыток
    'FTP-BruteForce': 'FTP-21 failed',
    'DoS attacks-SlowHTTPTest': 'FTP-21 failed',
}
# В многоклассовой задаче не участвуют (мало уникальных векторов), в бинарной остаются
MULTICLASS_EXCLUDE = ['FTP-21 failed']


def merge_classes(df, mapping=CLASS_MERGE):
    """Переименовывает/объединяет классы Attack. Label не меняется. Меняет df на месте."""
    attack = df['Attack'].astype('category')
    merged = [mapping.get(c, c) for c in attack.cat.categories]
    categories = list(dict.fromkeys(merged))
    remap = np.array([categories.index(c) for c in merged], dtype='int16')
    df['Attack'] = pd.Categorical.from_codes(remap[attack.cat.codes.to_numpy()], categories=categories)
    return df


def multiclass_mask(df):
    """Строки, которые участвуют в многоклассовой задаче."""
    return ~df['Attack'].isin(MULTICLASS_EXCLUDE)


# ---------------------------------------------------------------------------
# 3. Дедупликация
# ---------------------------------------------------------------------------
def feature_columns(df):
    return [c for c in df.columns if c not in TARGETS + SERVICE_COLUMNS]


def row_hash(frame, columns):
    """64-битный хэш строки по выбранным столбцам (df.duplicated() по всем столбцам требует гигабайты памяти)."""
    hashes = np.zeros(len(frame), dtype=np.uint64)
    for column in columns:
        hashes = hashes * np.uint64(1_000_003) + hash_array(frame[column].to_numpy(), categorize=False)
    return hashes


def deduplicate(df):
    """Оставляет одну строку на пару «вектор признаков + Attack».

    Добавляет столбцы:
      n        — сколько исходных строк свёрнуто в эту (для sample_weight; если n уже есть, суммируется);
      conflict — тот же вектор встречается и в другом классе (по NetFlow классы неотличимы).
    Повторный вызов безопасен: нужен после merge_classes, чтобы свернуть векторы объединённых классов.
    """
    keys = pd.DataFrame({
        'h': row_hash(df, feature_columns(df)),
        'a': df['Attack'].cat.codes.to_numpy(),
        'w': df['n'].to_numpy() if 'n' in df.columns else np.ones(len(df), dtype='int64'),
    })
    keys['n'] = keys.groupby(['h', 'a'])['w'].transform('sum')
    keep = ~keys.duplicated(['h', 'a']).to_numpy()

    out = df.loc[keep].drop(columns=[c for c in SERVICE_COLUMNS if c in df.columns]).copy()
    kept = keys.loc[keep]
    out['n'] = kept['n'].to_numpy().astype('int32')
    out['conflict'] = kept.duplicated('h', keep=False).to_numpy()
    return out.reset_index(drop=True)


def preprocess(df):
    """Шаги 1–3 целиком: для нового датасета (например, NF-UNSW-NB15-v2)."""
    df = clean_columns(df)
    df = merge_classes(df)
    return deduplicate(df)


# ---------------------------------------------------------------------------
# 4. Разбиение
# ---------------------------------------------------------------------------
def split_data(df, random_state=RANDOM_STATE):
    """Стратифицированное разбиение по Attack: train / val / test = 70 / 15 / 15."""
    positions = np.arange(len(df))
    y = df['Attack'].cat.codes.to_numpy()
    train, rest = train_test_split(positions, test_size=0.30, stratify=y, random_state=random_state)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=random_state)
    return tuple(df.iloc[np.sort(p)].reset_index(drop=True) for p in (train, val, test))


# ---------------------------------------------------------------------------
# 5. Наборы признаков и преобразования
# ---------------------------------------------------------------------------
# Признаки, чувствительные к особенностям стенда (см. выводы): в основной набор не входят,
# проверяются отдельным экспериментом.
STAND_SPECIFIC = {
    'L4_DST_PORT': 'почти однозначно задаёт класс (Bot — 8080, SSH — 22, FTP — 21)',
    'MIN_TTL': 'ноль = «не записано» (только потоки из 1 пакета), значения — отпечаток машин стенда',
    'MAX_TTL': 'значения TTL — отпечаток атакующих машин стенда',
}
# Группы для моделей, чувствительных к масштабу (LR, Linear SVM, MLP)
LOG_FEATURES = [
    'IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS',
    'RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS', 'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS',
    'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES',
    'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES',
    'DURATION_IN', 'DURATION_OUT',
    'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'DNS_TTL_ANSWER',
]
SCALE_ONLY_FEATURES = [
    'MIN_TTL', 'MAX_TTL', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT',
    'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN',
]
ONE_HOT_FEATURES = ['PROTOCOL', 'L7_PROTO', 'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
                    'DNS_QUERY_TYPE', 'L4_DST_PORT']


def select_features(df, with_port=False, with_ttl=False):
    """Список признаков модели. Основной набор — без L4_DST_PORT, MIN_TTL и MAX_TTL."""
    excluded = set(STAND_SPECIFIC)
    if with_port:
        excluded.discard('L4_DST_PORT')
    if with_ttl:
        excluded -= {'MIN_TTL', 'MAX_TTL'}
    return [c for c in feature_columns(df) if c not in excluded]


def model_frame(df, features):
    """Матрица признаков для моделей: L7_PROTO округляется до 3 знаков (неточность float32)."""
    X = df[features].copy()
    if 'L7_PROTO' in X.columns:
        X['L7_PROTO'] = X['L7_PROTO'].astype('float64').round(3)
    return X


def make_linear_preprocessor(features, min_frequency=0.001):
    """log1p + StandardScaler, one-hot частых значений («прочее» для редких). Вызывать fit только на train."""
    log_scale = Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                          ('scale', StandardScaler())])
    parts = [
        ('log', log_scale, [c for c in LOG_FEATURES if c in features]),
        ('scale', StandardScaler(), [c for c in SCALE_ONLY_FEATURES if c in features]),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=min_frequency,
                                 sparse_output=True), [c for c in ONE_HOT_FEATURES if c in features]),
    ]
    return ColumnTransformer([p for p in parts if p[2]], sparse_threshold=1.0)
