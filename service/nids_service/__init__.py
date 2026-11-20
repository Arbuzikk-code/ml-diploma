"""Сервис классификатора сетевого трафика (раздел 10 ВКР): двухуровневая система из models/system/manifest.json.

Пакет не копирует логику: подготовка признаков — preprocessing.prepare_features, решающее правило — cascade.predict
(модули корня репозитория). Публичный интерфейс:

    from nids_service import classify, calibrate, load_model, model_summary
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]          # service/nids_service → корень репозитория
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .core import ERROR_VERDICT, calibrate, classify          # noqa: E402
from .model import DEFAULT_MANIFEST, load_model, model_summary          # noqa: E402
from .schema import PASSTHROUGH, InputSchemaError          # noqa: E402

__all__ = ['classify', 'calibrate', 'load_model', 'model_summary', 'InputSchemaError', 'PASSTHROUGH', 'ERROR_VERDICT',
           'DEFAULT_MANIFEST', 'REPO_ROOT']
