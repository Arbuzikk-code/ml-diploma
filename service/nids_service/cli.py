"""Командная строка: python -m nids_service {classify, calibrate, info}.

    python -m nids_service classify flows.parquet -o verdicts.jsonl [--alpha 0.001] [--manifest PATH] [--batch-size 100000]
    python -m nids_service calibrate benign.parquet --alpha 0.001 -o manifest.calibrated.json [--weight-col n]
    python -m nids_service info [--manifest PATH]

Вход — csv, parquet или jsonl; выход classify — jsonl, csv или parquet. Большие файлы читаются и пишутся пачками.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from .core import ERROR_VERDICT, calibrate, classify
from .model import model_summary
from .schema import InputSchemaError

TEXT_COLUMNS = ['verdict', 'attack_type', 'type_status', 'model_version', 'error']


def read_batches(path, batch_size):
    """Записи файла пачками по batch_size (DataFrame)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            yield batch.to_pandas()
    elif suffix == '.csv':
        yield from pd.read_csv(path, chunksize=batch_size)
    elif suffix in ('.jsonl', '.json'):
        yield from pd.read_json(path, lines=True, chunksize=batch_size)
    else:
        raise SystemExit(f'неизвестный формат входа {suffix}: нужен csv, parquet или jsonl')


class BatchWriter:
    """Запись ответа пачками: jsonl и csv — дописыванием, parquet — через ParquetWriter с общей схемой."""

    def __init__(self, path):
        self.path, self.suffix, self._writer, self._schema, self.rows = Path(path), Path(path).suffix.lower(), None, None, 0
        if self.suffix not in ('.jsonl', '.csv', '.parquet'):
            raise SystemExit(f'неизвестный формат выхода {self.suffix}: нужен jsonl, csv или parquet')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

    def write(self, frame):
        frame = frame.astype({c: 'string' for c in TEXT_COLUMNS if c in frame.columns})
        if self.suffix == '.jsonl':
            with open(self.path, 'a', encoding='utf-8') as f:
                frame.to_json(f, orient='records', lines=True, force_ascii=False)
        elif self.suffix == '.csv':
            frame.to_csv(self.path, mode='a', header=self.rows == 0, index=False, encoding='utf-8')
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if self._writer is None:
                self._schema = table.schema
                self._writer = pq.ParquetWriter(self.path, self._schema)
            self._writer.write_table(table.cast(self._schema))
        self.rows += len(frame)

    def close(self):
        if self._writer is not None:
            self._writer.close()


def cmd_classify(args):
    writer = BatchWriter(args.output)
    started, n_errors, counts = time.perf_counter(), 0, {}
    try:
        for batch in read_batches(args.input, args.batch_size):
            result = classify(batch, alpha=args.alpha, manifest_path=args.manifest, passthrough=args.passthrough)
            writer.write(result)
            n_errors += int((result['verdict'] == ERROR_VERDICT).sum())
            for key, value in result.groupby(['verdict', 'type_status'], dropna=False).size().items():
                counts[' / '.join('—' if pd.isna(k) else str(k) for k in key)] = counts.get(' / '.join('—' if pd.isna(k) else str(k) for k in key), 0) + int(value)
    finally:
        writer.close()
    seconds = time.perf_counter() - started
    print(json.dumps({'output': str(args.output), 'records': writer.rows, 'errors': n_errors, 'seconds': round(seconds, 3),
                      'records_per_second': round(writer.rows / seconds, 1) if seconds else None, 'answers': counts},
                     ensure_ascii=False, indent=1))


def cmd_calibrate(args):
    frame = pd.concat(list(read_batches(args.input, args.batch_size)), ignore_index=True)
    print(json.dumps(calibrate(frame, args.alpha, weight_col=args.weight_col, manifest_path=args.manifest, out_path=args.output),
                     ensure_ascii=False, indent=1))


def cmd_info(args):
    print(json.dumps(model_summary(args.manifest), ensure_ascii=False, indent=1))


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m nids_service', description='Классификатор сетевых потоков NetFlow-v2 (раздел 10 ВКР)')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('classify', help='классифицировать записи файла')
    p.add_argument('input')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--alpha', type=float, default=None, help='уровень FPR порога τ1 (по умолчанию — основной из manifest)')
    p.add_argument('--manifest', default=None)
    p.add_argument('--batch-size', type=int, default=100_000)
    p.add_argument('--passthrough', nargs='*', default=None, help='дополнительные сквозные столбцы')
    p.set_defaults(func=cmd_classify)
    p = sub.add_parser('calibrate', help='порог τ1 по норме целевой сети → копия manifest')
    p.add_argument('input')
    p.add_argument('--alpha', type=float, required=True)
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--weight-col', default=None, help='столбец числа потоков, если записи свёрнуты')
    p.add_argument('--manifest', default=None)
    p.add_argument('--batch-size', type=int, default=100_000)
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser('info', help='сводка конфигурации модели')
    p.add_argument('--manifest', default=None)
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except InputSchemaError as error:
        print(json.dumps({'error': 'ошибка входных данных', 'problems': error.problems}, ensure_ascii=False, indent=1), file=sys.stderr)
        return 2
    return 0
