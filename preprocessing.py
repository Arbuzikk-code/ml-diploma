"""Предобработка NF-CSE-CIC-IDS2018-v2 по выводам EDA.

Порядок шагов (важен, см. раздел 4 ноутбука):
    0. unify_schema    — привести типы столбцов к общему для обоих датасетов формату;
    1. clean_columns   — удалить лишние признаки;
    1б. fix_udp_loic_labels — исправить разметку: UDP-потоки с меткой LOIC-HTTP относятся к LOIC-UDP (до дедупликации);
    2. merge_classes   — объединить неразличимые по NetFlow классы;
    3. deduplicate     — оставить один вектор на пару «признаки + класс»;
    4. split_data      — групповое разбиение train / val / test: одинаковые векторы основного набора
                         признаков целиком попадают в одну часть; затем deduplicate(part, features)
                         сворачивает повторы внутри каждой части уже по признакам модели;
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
# 0. Единый формат столбцов
# ---------------------------------------------------------------------------
# В исходных файлах типы различаются у 17 столбцов (раздел 3.12): например, PROTOCOL — int8 в CSE-CIC-2018
# и int16 в UNSW-NB15 (там есть коды до 255), FTP_COMMAND_RET_CODE — int8 и float32.
# Берём тип, в который без потерь помещаются значения обоих датасетов.
FEATURE_DTYPES = {
    'L4_SRC_PORT': 'int32', 'L4_DST_PORT': 'int32', 'PROTOCOL': 'int16', 'L7_PROTO': 'float32',
    'IN_BYTES': 'int32', 'IN_PKTS': 'int32', 'OUT_BYTES': 'int32', 'OUT_PKTS': 'int32',
    'TCP_FLAGS': 'int16', 'CLIENT_TCP_FLAGS': 'int16', 'SERVER_TCP_FLAGS': 'int16',
    'FLOW_DURATION_MILLISECONDS': 'int32', 'DURATION_IN': 'int32', 'DURATION_OUT': 'int32',
    'MIN_TTL': 'int16', 'MAX_TTL': 'int16',
    'LONGEST_FLOW_PKT': 'int32', 'SHORTEST_FLOW_PKT': 'int16', 'MIN_IP_PKT_LEN': 'int16', 'MAX_IP_PKT_LEN': 'int32',
    'SRC_TO_DST_SECOND_BYTES': 'float64', 'DST_TO_SRC_SECOND_BYTES': 'float64',
    'RETRANSMITTED_IN_BYTES': 'int32', 'RETRANSMITTED_IN_PKTS': 'int16',
    'RETRANSMITTED_OUT_BYTES': 'int32', 'RETRANSMITTED_OUT_PKTS': 'int16',
    'SRC_TO_DST_AVG_THROUGHPUT': 'int64', 'DST_TO_SRC_AVG_THROUGHPUT': 'int64',
    'NUM_PKTS_UP_TO_128_BYTES': 'int32', 'NUM_PKTS_128_TO_256_BYTES': 'int16', 'NUM_PKTS_256_TO_512_BYTES': 'int16',
    'NUM_PKTS_512_TO_1024_BYTES': 'int16', 'NUM_PKTS_1024_TO_1514_BYTES': 'int32',
    'TCP_WIN_MAX_IN': 'int32', 'TCP_WIN_MAX_OUT': 'int32',
    'ICMP_TYPE': 'int32', 'ICMP_IPV4_TYPE': 'int16', 'DNS_QUERY_ID': 'int32', 'DNS_QUERY_TYPE': 'int32',
    'DNS_TTL_ANSWER': 'int64', 'FTP_COMMAND_RET_CODE': 'int16',
    'Label': 'int8',
}


def unify_schema(df):
    """Приводит столбцы к FEATURE_DTYPES, Attack — к category. Меняет df на месте.

    Падает, если значение не помещается в новый тип или у float-столбца есть дробная часть
    при переводе в целый тип: молча терять данные нельзя.
    """
    unknown = [c for c in df.columns if c not in FEATURE_DTYPES and c not in TARGETS + SERVICE_COLUMNS + IP_COLUMNS]
    if unknown:
        raise ValueError(f'Нет типа в FEATURE_DTYPES: {unknown}')
    for column, dtype in FEATURE_DTYPES.items():
        if column not in df.columns or df[column].dtype == dtype:
            continue
        df[column] = cast_column(df[column].to_numpy(), dtype, column)
    if df['Attack'].dtype != 'category':
        df['Attack'] = df['Attack'].astype('category')
    return df


def cast_column(values, dtype, column):
    """Приведение столбца к типу схемы без потерь (как в unify_schema): ошибка, если значение вне диапазона целого типа
    или у значения есть дробная часть."""
    values = np.asarray(values)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if len(values) and (values.min() < info.min or values.max() > info.max):
            raise ValueError(f'{column}: значения вне диапазона {dtype}')
        if np.issubdtype(values.dtype, np.floating) and not np.array_equal(values, np.round(values)):
            raise ValueError(f'{column}: дробные значения нельзя перевести в {dtype}')
    return values.astype(dtype)


# ---------------------------------------------------------------------------
# 1. Удаляемые признаки (причины подтверждены в разделе 3.3 ноутбука)
# ---------------------------------------------------------------------------
DROP_REASONS = {
    'FTP_COMMAND_RET_CODE':       'константа (0 во всех строках)',
    'L4_SRC_PORT':                'идентификатор: случайный эфемерный порт',
    'DNS_QUERY_ID':               'идентификатор: случайный номер DNS-запроса',
    'MAX_IP_PKT_LEN':             'копия LONGEST_FLOW_PKT (совпадение 100 %)',
    'ICMP_TYPE':                  'у TCP-потоков (14 % в CSE-CIC-2018, 92 % в UNSW-NB15) равен 256 · младший байт '
                                  'RETRANSMITTED_IN_BYTES — ошибка экспортёра',
    'ICMP_IPV4_TYPE':             'равен ICMP_TYPE // 256, тот же артефакт',
    'SRC_TO_DST_SECOND_BYTES':    'в 92 % равен IN_BYTES, у потоков > 1 с ошибка счётчика (до 6,6e304)',
    'DST_TO_SRC_SECOND_BYTES':    'в 95 % равен OUT_BYTES, у потоков > 1 с ошибка счётчика (до 3,1e73)',
    'FLOW_DURATION_MILLISECONDS': 'переполнение 32-битного счётчика у всех ненулевых значений; '
                                  'после восстановления дублирует DURATION_IN и DURATION_OUT',
}
# В полных версиях NetFlow-датасетов есть IP-адреса: это идентификаторы машин стенда, в признаки их брать нельзя
IP_COLUMNS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']


def clean_columns(df):
    """Удаляет лишние признаки и IP-адреса, если они есть. Меняет df на месте."""
    df.drop(columns=[c for c in [*DROP_REASONS, *IP_COLUMNS] if c in df.columns], inplace=True)
    return df


# ---------------------------------------------------------------------------
# 1б. Исправление разметки
# ---------------------------------------------------------------------------
def fix_udp_loic_labels(df):
    """UDP-потоки (PROTOCOL = 17) с меткой DDoS attacks-LOIC-HTTP переразмечаются в DDOS attack-LOIC-UDP.

    HTTP работает поверх TCP, а эти потоки — однонаправленный UDP-флуд без ответа (OUT_PKTS = 0, L7_PROTO не
    определён или 178), по профилю совпадающий с LOIC-UDP (раздел 3.3 ноутбука). В LOIC-HTTP остаётся только TCP.
    Label не меняется: оба класса — атаки. Шаг выполняется до дедупликации, иначе одинаковые векторы получили бы
    разные метки и стали ложными противоречиями. Меняет df на месте, возвращает число переразмеченных строк.
    """
    if 'DDoS attacks-LOIC-HTTP' not in df['Attack'].cat.categories:
        return 0
    if 'DDOS attack-LOIC-UDP' not in df['Attack'].cat.categories:
        df['Attack'] = df['Attack'].cat.add_categories('DDOS attack-LOIC-UDP')
    mask = (df['Attack'] == 'DDoS attacks-LOIC-HTTP') & (df['PROTOCOL'] == 17)
    df.loc[mask, 'Attack'] = 'DDOS attack-LOIC-UDP'
    return int(mask.sum())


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
# Классы, исключённые из обучения и основной оценки целиком (решение разделов 6.6–6.7): разметка Infilteration
# в CSE-CIC-2018 не отражает содержание потока, независимого критерия для её исправления нет. Метки не меняются и
# строки не чистятся по признакам: класс убирается из train / val / test готового разбиения (main_mask),
# чтобы сравнение «с классом» и «без него» шло на тех же строках. Одно место для флага: разделы 7–10 берут его отсюда.
EXCLUDED_CLASSES = ['Infilteration']
# В многоклассовой задаче не участвуют только классы, исключённые из обеих задач (правило схемы классов, п. 2: 7.1.1, ноутбук 03).
# FTP-21 failed участвует: его векторы не совпадают ни с одним другим классом (правило, п. 3), бинарная модель на нём обучена.
MULTICLASS_EXCLUDE = [*EXCLUDED_CLASSES]

# Объединение классов только для многоклассовой задачи (правило схемы классов, п. 1: больше половины строк класса атаки имеют
# вектор, встречающийся в другом классе атаки). 86,5 % строк Web attack имеют вектор, общий с HOIC (7.1, ноутбук 03): по признакам
# NetFlow без содержимого HTTP-запросов HTTP-флуд HOIC и атаки на веб-приложение (перебор паролей, XSS, SQL-инъекции) неразличимы.
# Не в CLASS_MERGE: CLASS_MERGE применяется до свёртки и разбиения, и его изменение поменяло бы разбиение (стратификация по Attack)
# и все бинарные результаты. Здесь — переименование после multiclass_mask и свёртка повторов внутри части (common.load_multiclass_data).
MULTICLASS_MERGE = {'DDOS attack-HOIC': 'Web attacks (HTTP)', 'Web attack': 'Web attacks (HTTP)'}


def merge_classes(df, mapping=CLASS_MERGE):
    """Переименовывает/объединяет классы Attack. Label не меняется. Меняет df на месте."""
    attack = df['Attack'].astype('category')
    merged = [mapping.get(c, c) for c in attack.cat.categories]
    categories = list(dict.fromkeys(merged))
    remap = np.array([categories.index(c) for c in merged], dtype='int16')
    df['Attack'] = pd.Categorical.from_codes(remap[attack.cat.codes.to_numpy()], categories=categories)
    return df


def multiclass_mask(df, scheme='объединённая'):
    """Строки, которые участвуют в многоклассовой задаче (scheme — ключ MULTICLASS_SCHEMES)."""
    return ~df['Attack'].isin(MULTICLASS_SCHEMES[scheme]['exclude'])


def main_mask(df, excluded=None):
    """Строки основной постановки: без классов из EXCLUDED_CLASSES (бинарная задача, разделы 6.7–10)."""
    return ~df['Attack'].isin(EXCLUDED_CLASSES if excluded is None else excluded)


def refresh_conflict(df, features):
    """Пересчитывает столбец conflict после удаления классов: вектор, остававшийся в конфликте только с исключённым
    классом, конфликтным больше не считается. Строки не сворачиваются: пара «вектор + Attack» остаётся прежней."""
    out = df.copy()
    out['conflict'] = pd.Series(row_hash(out, features)).duplicated(keep=False).to_numpy()
    return out


# Общие категории атак для кросс-датасетной проверки (раздел 9). Названия классов в датасетах не совпадают;
# в общую категорию сведены только классы с похожим механизмом атаки, остальные остаются уникальными.
# Это не схема классов многоклассовой задачи (MULTICLASS_SCHEMES): HOIC и веб-атаки здесь в разных категориях (DoS и Exploit).
ATTACK_CATEGORY = {
    # NF-CSE-CIC-IDS2018-v2 (исходные названия и названия после merge_classes)
    'Benign': 'Benign',
    'Brute Force -Web': 'Exploit', 'Brute Force -XSS': 'Exploit', 'SQL Injection': 'Exploit',
    'FTP-BruteForce': 'Brute force', 'DoS attacks-SlowHTTPTest': 'Brute force',
    'DoS attacks-Hulk': 'DoS', 'DoS attacks-GoldenEye': 'DoS', 'DoS attacks-Slowloris': 'DoS',
    'DDOS attack-HOIC': 'DoS', 'DDoS attacks-LOIC-HTTP': 'DoS', 'DDOS attack-LOIC-UDP': 'DoS',
    'Bot': 'Bot / Backdoor',
    'Web attack': 'Exploit',
    'SSH-Bruteforce': 'Brute force', 'FTP-21 failed': 'Brute force',
    'Infilteration': 'Infiltration',
    # NF-UNSW-NB15-v2
    'DoS': 'DoS',
    'Backdoor': 'Bot / Backdoor',
    'Exploits': 'Exploit',
    'Reconnaissance': 'Reconnaissance', 'Analysis': 'Reconnaissance',
    'Fuzzers': 'Fuzzers', 'Generic': 'Generic', 'Shellcode': 'Shellcode', 'Worms': 'Worms',
}


def attack_category(df):
    """Общая категория атаки (Series category) по ATTACK_CATEGORY."""
    unknown = set(df['Attack'].unique()) - set(ATTACK_CATEGORY)
    if unknown:
        raise ValueError(f'Нет категории для классов: {sorted(unknown)}')
    return df['Attack'].map(ATTACK_CATEGORY).astype('category')


# ---------------------------------------------------------------------------
# 3. Дедупликация
# ---------------------------------------------------------------------------
def feature_columns(df):
    return [c for c in df.columns if c not in TARGETS + SERVICE_COLUMNS]


def l7_family(l7):
    """Семейство прикладного протокола: без сервиса после точки, разновидности HTTP → HTTP. Метка не используется.
    L7_PROTO = «основной протокол.приложение» (например, 5.126): целая часть — протокол nDPI, дробная — сервис
    поверх него. HTTP_Connect (130) и HTTP_Proxy (131) считаются HTTP (7)."""
    master = pd.Series(np.floor(np.asarray(l7, dtype='float64')).astype('int16'), index=l7.index)
    return master.replace({130: 7, 131: 7}).astype('int16')


# Округление, которое model_frame применяет к признакам: хэш считается по тем же значениям, что видит модель
ROUND_DECIMALS = {'L7_PROTO': 3}          # неточность float32


def row_hash(frame, columns):
    """64-битный хэш строки по выбранным столбцам (df.duplicated() по всем столбцам требует гигабайты памяти).

    Значения округляются так же, как в model_frame, поэтому одинаковые для модели векторы получают один хэш.
    """
    hashes = np.zeros(len(frame), dtype=np.uint64)
    for column in columns:
        values = frame[column].to_numpy()
        if column in ROUND_DECIMALS:
            values = values.astype('float64').round(ROUND_DECIMALS[column])
        hashes = hashes * np.uint64(1_000_003) + hash_array(values, categorize=False)
    return hashes


def deduplicate(df, features=None):
    """Оставляет одну строку на пару «вектор признаков + Attack».

    features — по каким признакам сравнивать векторы (по умолчанию все признаки df). Если задан,
    в результате остаются только эти признаки, Label, Attack и служебные столбцы: остальные признаки
    внутри свёрнутой группы могут различаться, и значение первой строки ничего бы не значило.

    Добавляет столбцы:
      n        — сколько исходных строк свёрнуто в эту (для sample_weight; если n уже есть, суммируется);
      conflict — тот же вектор встречается и в другом классе (по NetFlow классы неотличимы).
    Повторный вызов безопасен: нужен после merge_classes, чтобы свернуть векторы объединённых классов,
    и после split_data, чтобы свернуть повторы внутри части по признакам конкретного набора.
    """
    features = feature_columns(df) if features is None else list(features)
    keys = pd.DataFrame({
        'h': row_hash(df, features),
        'a': df['Attack'].cat.codes.to_numpy(),
        'w': df['n'].to_numpy() if 'n' in df.columns else np.ones(len(df), dtype='int64'),
    })
    keys['n'] = keys.groupby(['h', 'a'])['w'].transform('sum')
    keep = ~keys.duplicated(['h', 'a']).to_numpy()

    out = df.loc[keep, features + [c for c in TARGETS if c in df.columns]].copy()
    kept = keys.loc[keep]
    out['n'] = kept['n'].to_numpy().astype('int32')
    out['conflict'] = kept.duplicated('h', keep=False).to_numpy()
    return out.reset_index(drop=True)


def conflict_summary(df):
    """Противоречивые векторы в результате deduplicate.

    После свёртки строка — это пара «вектор + Attack», поэтому вектор, встречающийся в k классах,
    занимает k строк. Здесь считаются именно уникальные векторы; строки приведены отдельно.
    """
    conflict = df.loc[df['conflict'], ['Label']]
    conflict['h'] = row_hash(df.loc[df['conflict']], feature_columns(df))
    labels = conflict.groupby('h')['Label'].nunique()
    vectors = len(df) - len(conflict) + len(labels)
    return pd.Series({
        'Уникальных векторов': vectors,
        'Векторов в нескольких классах Attack': len(labels),
        'Векторов и в норме, и в атаке': int((labels > 1).sum()),
        'Строк с векторами из нескольких классов': len(conflict),
        'Доля векторов в нескольких классах, %': round(len(labels) / vectors * 100, 4),
    }, dtype=object)          # object: счётчики остаются целыми, а не float


def preprocess(df, features=None):
    """Шаги 0–3 целиком: для нового датасета (например, NF-UNSW-NB15-v2).
    features — свернуть повторы сразу по набору признаков модели (см. deduplicate)."""
    df = unify_schema(df)
    df = clean_columns(df)
    fix_udp_loic_labels(df)
    df = merge_classes(df)
    return deduplicate(df, features)


# ---------------------------------------------------------------------------
# 4. Разбиение
# ---------------------------------------------------------------------------
def _stratum(codes, min_groups):
    """Классы, у которых меньше min_groups групп, объединяются в один (-1): иначе стратификация невозможна."""
    values, counts = np.unique(codes, return_counts=True)
    codes = np.where(np.isin(codes, values[counts < min_groups]), -1, codes)
    if (codes == -1).sum() == 1:               # одна редкая группа — отдаём её самому частому классу
        codes[codes == -1] = values[counts.argmax()]
    return codes


def split_data(df, group_by, val_size=0.15, test_size=0.15, min_groups=10, random_state=RANDOM_STATE):
    """Групповое разбиение train / val / test = 70 / 15 / 15 (по числу групп).

    Группа — все строки с одинаковым вектором по признакам group_by, в том числе с разными Attack.
    Группа целиком попадает в одну часть, поэтому один и тот же вектор не может оказаться и в train,
    и в val / test. Группировать нужно по самому узкому набору признаков, на котором учатся модели:
    строки, совпадающие в более широком наборе (например, + L4_DST_PORT), совпадают и в узком,
    значит одно разбиение годится для всех наборов.

    Стратификация — по Attack группы (класс строки с наибольшим n). Строки внутри частей не сворачиваются:
    это делает deduplicate(part, features) для конкретного набора признаков.
    """
    h = row_hash(df, group_by)
    order = np.argsort(-df['n'].to_numpy(), kind='stable') if 'n' in df.columns else np.arange(len(df))
    groups = pd.DataFrame({'h': h[order], 'a': df['Attack'].cat.codes.to_numpy()[order]}).drop_duplicates('h')
    keys, strata = groups['h'].to_numpy(), groups['a'].to_numpy()

    positions = np.arange(len(keys))
    train, rest = train_test_split(positions, test_size=val_size + test_size,
                                   stratify=_stratum(strata, min_groups), random_state=random_state)
    val, test = train_test_split(rest, test_size=test_size / (val_size + test_size),
                                 stratify=_stratum(strata[rest], min_groups), random_state=random_state)
    group_part = np.zeros(len(keys), dtype='int8')
    group_part[val], group_part[test] = 1, 2

    sorter = np.argsort(keys)
    row_part = group_part[sorter[np.searchsorted(keys, h, sorter=sorter)]]
    return tuple(df.iloc[np.flatnonzero(row_part == k)].reset_index(drop=True) for k in range(3))


# ---------------------------------------------------------------------------
# 5. Наборы признаков и преобразования
# ---------------------------------------------------------------------------
# Признаки, чувствительные к особенностям стенда (см. выводы): в основной набор не входят,
# проверяются отдельным экспериментом.
STAND_SPECIFIC = {
    'L4_DST_PORT': 'почти однозначно задаёт класс (Bot — 8080, SSH — 22, FTP — 21)',
    'MIN_TTL': 'ноль = «не записано» (только потоки из 1 пакета), значения — отпечаток машин стенда',
    'MAX_TTL': 'значения TTL — отпечаток атакующих машин стенда',
    'TCP_WIN_MAX_IN': 'окно TCP задаёт ОС атакующей машины стенда (HOIC — 65 535, Hulk / GoldenEye / SSH — 26 883)',
    'TCP_WIN_MAX_OUT': 'окно TCP задаёт ОС сервера-жертвы стенда: 26 883 у 98–100 % потоков атак, у нормы значения разные',
}
# Артефакты, найденные при переносе на NF-UNSW-NB15-v2 (раздел 9). В STAND_SPECIFIC они намеренно не входят:
# основной набор (27 признаков) и разделы 4–8 остаются прежними; в разделе 9 признаки убираются через select_features(without=...)
OS_FINGERPRINT = {
    'MIN_IP_PKT_LEN': 'отпечаток стека TCP/IP ОС: 40 байт (IP 20 + TCP 20) у машин без опции TCP timestamps (Windows, IXIA), '
                      '52 байта (+12 байт опции) у Linux; на двух стендах направление связи с атакой обратное (раздел 9.2)',
    'SHORTEST_FLOW_PKT': 'то же самое: длина самого короткого пакета потока определяется опциями TCP стека ОС (раздел 9.2)',
}
CAPTURE_ARTIFACTS_UNSW = {
    'RETRANSMITTED_IN_BYTES': 'в UNSW-NB15 повторные передачи есть у 99,7 % TCP-потоков длиннее 2 пакетов (и у нормы, и у атак): '
                              'вероятно, дублирование пакетов при захвате (раздел 9.2)',
    'RETRANSMITTED_IN_PKTS': 'тот же артефакт захвата',
    'RETRANSMITTED_OUT_BYTES': 'тот же артефакт захвата',
    'RETRANSMITTED_OUT_PKTS': 'тот же артефакт захвата',
}
TTL_FEATURES = ['MIN_TTL', 'MAX_TTL']
WINDOW_FEATURES = ['TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT']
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


def select_features(df, with_port=False, with_ttl=False, with_window=False, without=()):
    """Список признаков модели. Основной набор — без L4_DST_PORT, TTL (MIN_TTL, MAX_TTL) и окна TCP
    (TCP_WIN_MAX_IN, TCP_WIN_MAX_OUT). without — признаки, которые нужно убрать дополнительно
    (например, OS_FINGERPRINT); по умолчанию ничего не меняется."""
    excluded = set(STAND_SPECIFIC) | set(without)
    if with_port:
        excluded.discard('L4_DST_PORT')
    if with_ttl:
        excluded -= set(TTL_FEATURES)
    if with_window:
        excluded -= set(WINDOW_FEATURES)
    return [c for c in feature_columns(df) if c not in excluded]


def model_frame(df, features):
    """Матрица признаков для моделей: L7_PROTO округляется до 3 знаков (неточность float32)."""
    X = df[features].copy()
    if 'L7_PROTO' in X.columns:
        X['L7_PROTO'] = X['L7_PROTO'].astype('float64').round(ROUND_DECIMALS['L7_PROTO'])
    return X


PREPARE_STEPS = [
    'проверка наличия признаков manifest["features"] (ошибка, если признака нет)',
    'preprocessing.cast_column: приведение признаков к типам FEATURE_DTYPES без потерь, как unify_schema (ошибка при выходе за '
    'диапазон целого типа и дробных значениях в целом поле)',
    'preprocessing.l7_family: L7_PROTO → семейство протокола (5.126 → 5; HTTP_Connect 130 и HTTP_Proxy 131 → HTTP 7)',
    'preprocessing.clean_columns: удаление идентификаторов, IP-адресов и испорченных признаков (DROP_REASONS)',
    'preprocessing.model_frame: порядок признаков manifest["features"], L7_PROTO округляется до 3 знаков',
]


def prepare_features(frame, features):
    """Подготовка признаков для модели — те же шаги, что в ноутбуке 01 (раздел 4) для обучающих данных (PREPARE_STEPS):
    проверка наличия признаков → приведение типов (cast_column) → l7_family → clean_columns → model_frame.

    Берутся только столбцы features (лишние столбцы и их порядок на ответ не влияют). Операции идемпотентны: для уже
    обработанных данных (data/processed) результат совпадает с model_frame(frame, features)."""
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise KeyError(f'нет признаков {missing}')
    df = pd.DataFrame({c: cast_column(frame[c].to_numpy(), FEATURE_DTYPES[c], c) if c in FEATURE_DTYPES else frame[c].to_numpy()
                       for c in features}, index=frame.index)
    if 'L7_PROTO' in df.columns:
        df['L7_PROTO'] = l7_family(df['L7_PROTO'])
    clean_columns(df)
    return model_frame(df, features)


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


# ---------------------------------------------------------------------------
# Многоклассовая задача (раздел 7)
# ---------------------------------------------------------------------------
# Классы задачи: Benign первым, далее по убыванию числа потоков (сумма n) в train. Порядок задан явно, чтобы код,
# матрицы и таблицы не зависели от порядка категорий в файле; assert_multiclass_classes сверяет список с данными.
# Две схемы классов: «исходная» — HOIC и Web attack раздельно, FTP-21 failed исключён (так задача была поставлена до 7.1.1;
# на ней выполнен анализ предела разделимости 7.1); «объединённая» — по правилу схемы классов (7.1.1), основная с 7.2.
# Схема многоклассовой задачи и категории переноса ATTACK_CATEGORY (раздел 9) — разные отображения: в ATTACK_CATEGORY HOIC и
# веб-атаки остаются в разных категориях (DoS и Exploit) по механизму атаки, кросс-датасетная многоклассовая проверка не проводится.
MULTICLASS_SCHEMES = {
    'исходная': {
        'exclude': ['FTP-21 failed', *EXCLUDED_CLASSES], 'merge': {},
        'classes': ['Benign', 'DDOS attack-HOIC', 'DoS attacks-Hulk', 'DDoS attacks-LOIC-HTTP', 'SSH-Bruteforce', 'Bot',
                    'DoS attacks-GoldenEye', 'DDOS attack-LOIC-UDP', 'DoS attacks-Slowloris', 'Web attack']},
    'объединённая': {
        'exclude': MULTICLASS_EXCLUDE, 'merge': MULTICLASS_MERGE,
        'classes': ['Benign', 'Web attacks (HTTP)', 'DoS attacks-Hulk', 'DDoS attacks-LOIC-HTTP', 'SSH-Bruteforce', 'Bot',
                    'FTP-21 failed', 'DoS attacks-GoldenEye', 'DDOS attack-LOIC-UDP', 'DoS attacks-Slowloris']},
}
MULTICLASS_CLASSES = MULTICLASS_SCHEMES['объединённая']['classes']
MULTICLASS_SHORT = {'Benign': 'Benign', 'Web attacks (HTTP)': 'Web (HTTP)', 'DoS attacks-Hulk': 'Hulk', 'DDoS attacks-LOIC-HTTP': 'LOIC-HTTP',
                    'SSH-Bruteforce': 'SSH-BF', 'Bot': 'Bot', 'FTP-21 failed': 'FTP-21', 'DoS attacks-GoldenEye': 'GoldenEye',
                    'DDOS attack-LOIC-UDP': 'LOIC-UDP', 'DoS attacks-Slowloris': 'Slowloris',
                    # классы исходной схемы (7.1 и сравнение «до / после»)
                    'DDOS attack-HOIC': 'HOIC', 'Web attack': 'Web attack'}


def assert_multiclass_classes(df, classes=None):
    """Классы df (после multiclass_mask) — ровно classes (по умолчанию MULTICLASS_CLASSES): Benign первым, далее по убыванию потоков."""
    classes = MULTICLASS_CLASSES if classes is None else classes
    present = df.groupby(df['Attack'].astype(str))['n'].sum().sort_values(ascending=False)
    assert set(present.index) == set(classes), set(present.index) ^ set(classes)
    assert list(present.index) == classes, list(present.index)


def class_ceiling(df, features, weight=None, classes=None):
    """Предел разделимости классов по признакам и оценка при отнесении спорных векторов к большинству.

    Строка df — пара «вектор + Attack» (после deduplicate), поэтому вектор, общий для k классов, занимает k строк.
    weight=None — вес строки 1 (по строкам), weight='n' — число потоков (по потокам).

    «Recall (предел)» — максимум при ничьих: строка класса считается найденной, если вес её класса на векторе не меньше
    веса любого другого класса (ничья достаётся самому классу). Выше этого значения Recall класса не поднимется ни у какой модели,
    видящей только эти признаки. По потокам предел информативен (веса потоков различаются). По строкам вес каждой строки 1,
    ничья на любом общем векторе, и предел тривиален (1,0): для строк смотрите оценку по большинству.

    «Recall / Precision / F1 (оценка по большинству)» — оценка при отнесении спорных векторов к большинству: «идеальный»
    классификатор относит вектор к классу с наибольшим весом, ничья — в пользу класса с большим суммарным весом в df, затем по
    алфавиту. Это не предел: модель может угадать часть ничьих и превзойти оценку (F1 Web attack по строкам). Recall = вес класса
    на отнесённых к нему векторах / вес класса; Precision = то же / вес всех строк на отнесённых к классу векторах.

    Возвращает таблицу «класс → метрики»: вес класса, предел Recall, оценки по большинству, доля веса в векторах, общих с другими
    классами, главный соперник (класс с наибольшим весом на общих векторах) и вес соперника на них.
    """
    features = list(features)
    w = np.ones(len(df)) if weight is None else df[weight].to_numpy('float64')
    cells = pd.DataFrame({'h': row_hash(df, features), 'a': df['Attack'].astype(str).to_numpy(), 'w': w})
    cells = cells.groupby(['h', 'a'], sort=False, as_index=False)['w'].sum()
    class_weight = cells.groupby('a')['w'].sum()
    cells['total'] = cells['a'].map(class_weight)
    ranked = cells.sort_values(['h', 'w', 'total', 'a'], ascending=[True, False, False, True])
    winner = ranked.drop_duplicates('h').set_index('h')['a']
    cells['winner'] = cells['h'].map(winner)
    cells['shared'] = cells.groupby('h')['a'].transform('size') > 1
    cells['tied_top'] = cells['w'] >= cells.groupby('h')['w'].transform('max')          # вес класса не меньше веса любого другого на этом векторе

    shared = cells[cells['shared']]
    pairs = shared.merge(shared[['h', 'a', 'w']], on='h', suffixes=('', '_other'))
    pairs = pairs[pairs['a'] != pairs['a_other']].groupby(['a', 'a_other'])['w_other'].sum()
    rows = {}
    order = MULTICLASS_CLASSES if classes is None else classes          # порядок строк таблицы: классы схемы, затем остальные
    for cls in [c for c in order if c in class_weight.index] + [c for c in class_weight.index if c not in order]:
        total = class_weight[cls]
        hit = cells.loc[(cells['a'] == cls) & (cells['winner'] == cls), 'w'].sum()
        assigned = cells.loc[cells['winner'] == cls, 'w'].sum()
        recall, precision = hit / total, hit / assigned
        in_shared = cells.loc[(cells['a'] == cls) & cells['shared'], 'w'].sum()
        rivals = pairs[cls] if cls in pairs.index.get_level_values(0) else pd.Series(dtype='float64')
        tied = cells.loc[(cells['a'] == cls) & cells['tied_top'], 'w'].sum() / total
        rows[cls] = {'Строк' if weight is None else 'Потоков': total, 'Recall (предел)': tied,
                     'Recall (оценка по большинству)': recall, 'Precision (оценка по большинству)': precision,
                     'F1 (оценка по большинству)': 2 * recall * precision / (recall + precision) if recall + precision else 0.0,
                     'Доля в общих векторах, %': in_shared / total * 100,
                     'Главный соперник': rivals.idxmax() if len(rivals) else '—',
                     'Вес соперника на общих векторах': rivals.max() if len(rivals) else 0.0}
    return pd.DataFrame(rows).T.infer_objects().rename_axis('Класс')
