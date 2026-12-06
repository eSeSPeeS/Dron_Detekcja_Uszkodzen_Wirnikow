import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from imu_ml_features import STATISTIC_NAMES


ROOT = Path(__file__).parent
TORCH_RUNS = (
    (
        'epochs=40, batch-size=64, learning-rate=0.001, patience=5, device=auto',
        [
            '--epochs', '40',
            '--batch-size', '64',
            '--learning-rate', '0.001',
            '--patience', '5',
            '--device', 'auto',
        ],
    ),
    (
        'epochs=40, batch-size=64, learning-rate=0.0005, patience=5, device=auto',
        [
            '--epochs', '40',
            '--batch-size', '64',
            '--learning-rate', '0.0005',
            '--patience', '5',
            '--device', 'auto',
        ],
    ),
)
EXPERIMENTS = (
    ('1D CNN', 'train_imu_cnn.py', 'signal', TORCH_RUNS),
    ('ResNet1D', 'train_imu_resnet.py', 'signal', TORCH_RUNS),
    (
        'Random Forest',
        'train_imu_random_forest.py',
        'statistical',
        (
            ('n-estimators=200, seed=42', ['--n-estimators', '200', '--seed', '42']),
            ('n-estimators=500, seed=42', ['--n-estimators', '500', '--seed', '42']),
        ),
    ),
    (
        'Logistic regression',
        'train_imu_logistic_regression.py',
        'statistical',
        (
            ('max-iter=500, seed=42', ['--max-iter', '500', '--seed', '42']),
            ('max-iter=2000, seed=42', ['--max-iter', '2000', '--seed', '42']),
        ),
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Uruchamia krótką serię eksperymentów dla modeli IMU.'
    )
    parser.add_argument('--data', type=Path, default=ROOT / 'imu_windows.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'WYNIKI.txt')
    return parser.parse_args()


def extract_metric(output, split_name):
    match = re.search(
        rf'^{split_name}:.*?accuracy=([0-9.]+),\s*macro-F1=([0-9.]+)\s*$',
        output,
        re.MULTILINE,
    )
    if not match:
        raise RuntimeError(f'Nie udało się odczytać metryk: {split_name}.')
    return match.group(1), match.group(2)


def extract_test_time(output):
    match = re.search(
        r'^Czas (?:klasyfikacji zbioru testowego|testowania)[^\r\n]*?:\s*'
        r'([0-9]+(?:\.[0-9]+)?)\s*s',
        output,
        re.MULTILINE,
    )
    if not match:
        raise RuntimeError('Nie udało się odczytać czasu testowania.')
    return match.group(1)


def extract_confusion_matrix(output):
    match = re.search(
        r'^Macierz pomy[^\r\n]*:\s*(\[\[.*?\]\])',
        output,
        re.MULTILINE | re.DOTALL,
    )
    if not match:
        raise RuntimeError('Nie udało się odczytać macierzy pomyłek.')
    return match.group(1).strip()


def run_experiment(
    label,
    script_name,
    input_kind,
    parameter_text,
    parameter_args,
    data_path,
    metadata,
    checkpoint_dir,
    run_number,
):
    script_path = ROOT / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f'Nie znaleziono skryptu modelu: {script_path}')

    checkpoint_path = checkpoint_dir / f'model_{run_number}.pt'
    command = [
        sys.executable,
        str(script_path),
        '--data',
        str(data_path),
        '--output',
        str(checkpoint_path),
        *parameter_args,
    ]
    environment = os.environ.copy()
    environment['PYTHONIOENCODING'] = 'utf-8'
    environment['PYTHONUNBUFFERED'] = '1'

    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding='utf-8',
        errors='replace',
        env=environment,
        check=False,
    )
    execution_duration = time.perf_counter() - start
    if completed.returncode != 0:
        output_tail = '\n'.join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(
            f'{label} zakończył się błędem (kod {completed.returncode}).\n'
            f'{output_tail}'
        )

    validation_accuracy, validation_f1 = extract_metric(
        completed.stdout, 'Walidacja'
    )
    test_accuracy, test_f1 = extract_metric(completed.stdout, 'Test')
    test_duration = extract_test_time(completed.stdout)
    confusion_matrix = extract_confusion_matrix(completed.stdout)

    if input_kind == 'statistical':
        feature_description = (
            f'cechy statystyczne: '
            f'{metadata["feature_count"] * len(STATISTIC_NAMES)}'
        )
    else:
        feature_description = f'cechy wejściowe: {metadata["feature_count"]}'

    matrix_lines = '\n'.join(
        f'  {line}' for line in confusion_matrix.splitlines()
    )
    return '\n'.join(
        (
            f'=== {label} — próba {run_number} ===',
            f'Parametry: {parameter_text}',
            f'Okno: {metadata["window_size"]} próbek; '
            f'{feature_description}; klasy: {metadata["class_count"]}',
            f'Walidacja: accuracy={validation_accuracy}, macro-F1={validation_f1}',
            f'Test: accuracy={test_accuracy}, macro-F1={test_f1}',
            f'Czas testowania: {test_duration} s',
            f'Czas wykonania (trening + ewaluacja): {execution_duration:.2f} s',
            'Macierz pomyłek:',
            matrix_lines,
        )
    )


def main():
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(
            f'Nie znaleziono przygotowanego zbioru: {args.data}. '
            'Najpierw uruchom prepare_imu_data.py.'
        )

    with np.load(args.data, allow_pickle=False) as data:
        metadata = {
            'window_size': int(data['window_size']),
            'feature_count': len(data['feature_names']),
            'class_count': len(data['class_names']),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('', encoding='utf-8')
    total_runs = sum(len(runs) for _, _, _, runs in EXPERIMENTS)
    run_number = 0

    with tempfile.TemporaryDirectory(prefix='imu-experiments-') as temporary_dir:
        checkpoint_dir = Path(temporary_dir)
        for label, script_name, input_kind, runs in EXPERIMENTS:
            for parameter_text, parameter_args in runs:
                run_number += 1
                print(f'[{run_number}/{total_runs}] {label}: {parameter_text}')
                result = run_experiment(
                    label,
                    script_name,
                    input_kind,
                    parameter_text,
                    parameter_args,
                    args.data,
                    metadata,
                    checkpoint_dir,
                    run_number,
                )
                with args.output.open('a', encoding='utf-8') as report:
                    report.write(result + '\n\n')

    print(f'Zapisano wyniki {total_runs} uruchomień do: {args.output}')


if __name__ == '__main__':
    main()
