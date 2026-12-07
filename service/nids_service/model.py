"""Загрузка конфигурации системы (manifest.json) и моделей — один раз на процесс; проверка версий библиотек; сводка модели."""
import hashlib
import importlib
import json
import logging
import platform
from dataclasses import dataclass
from pathlib import Path

import cascade

log = logging.getLogger('nids_service')
DEFAULT_MANIFEST = cascade.REPO_ROOT / 'models' / 'system' / 'manifest.json'
CRITICAL_LIBRARIES = ('sklearn', 'lightgbm')          # несовпадение версии может изменить ответы моделей
_MODELS = {}


@dataclass
class LoadedModel:
    path: Path                 # абсолютный путь к manifest
    manifest: dict
    models: dict               # роль → обученная модель (level1, level2 или single)
    version: str               # «дата создания manifest # первые 12 знаков SHA-1 файла manifest»
    version_mismatch: dict     # библиотека → (версия в manifest, установленная версия)


def installed_versions(names):
    out = {}
    for name in names:
        if name == 'python':
            out[name] = platform.python_version()
            continue
        try:
            out[name] = importlib.import_module(name).__version__
        except ImportError:
            out[name] = None
    return out


def check_versions(manifest):
    """Сравнивает версии из manifest['versions'] с установленными; несовпадение sklearn и lightgbm — предупреждение в лог."""
    expected = manifest.get('versions', {})
    installed = installed_versions(expected)
    mismatch = {name: (version, installed[name]) for name, version in expected.items() if installed[name] != version}
    for name, (want, have) in mismatch.items():
        (log.warning if name in CRITICAL_LIBRARIES else log.info)(
            'версия %s: в manifest %s, установлена %s', name, want, have)
    return mismatch


def load_model(manifest_path=None):
    """manifest и модели (кешируются по пути manifest; модели читает cascade._load — тот же загрузчик, что у cascade.predict)."""
    path = Path(manifest_path or DEFAULT_MANIFEST).resolve()
    if path not in _MODELS:
        if not path.exists():
            raise FileNotFoundError(f'нет файла конфигурации {path}')
        manifest, models = cascade._load(path)
        digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        _MODELS[path] = LoadedModel(path, manifest, models, f"{manifest.get('created', '?')}#{digest}", check_versions(manifest))
        log.info('модель загружена: %s (%s)', path, _MODELS[path].version)
    return _MODELS[path]


def model_summary(manifest_path=None):
    """Сводка конфигурации для /model и `info`: архитектура, признаки, классы, α, τ1, τ2, версии."""
    m = load_model(manifest_path)
    man = m.manifest
    return {'model_version': m.version, 'manifest': str(m.path), 'architecture': man['architecture'], 'candidate': man.get('candidate'),
            'description': man.get('description'), 'features': man['features'], 'classes': man['classes'],
            'level2_classes': man.get('level2_classes'), 'unknown_label': man['unknown_label'],
            'alpha_main': man['alpha_main'], 'alpha_strict': man.get('alpha_strict'),
            'tau1': man['thresholds']['tau1'], 'tau2': man['thresholds']['tau2'], 'threshold_unit': man['thresholds'].get('unit'),
            'preprocessing': man.get('preprocessing'), 'calibration': man.get('calibration'),
            'versions': man.get('versions'), 'installed_versions': installed_versions(man.get('versions', {})),
            'version_mismatch': {k: list(v) for k, v in m.version_mismatch.items()},
            'models': {role: {k: v for k, v in entry.items() if k in ('algorithm', 'params', 'balance', 'file')}
                       for role, entry in man['models'].items()}}


def read_manifest(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
