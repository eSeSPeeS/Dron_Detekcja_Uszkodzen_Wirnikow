import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent
DEFAULT_INPUT_DIR = ROOT / 'Raw_data_decoded'
DEFAULT_OUTPUT = ROOT / 'imu_windows.npz'

SENSORS = ('A', 'B', 'C', 'D')
AXES = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')
FEATURE_COLUMNS = tuple(
    f'{sensor}_{axis}' for sensor in SENSORS for axis in AXES
)
CLASS_NAMES = ('0000', '0001', '0010', '0200', '0201', '0210', '2000', '2001', '2010')
CLASS_TO_INDEX = {class_name: index for index, class_name in enumerate(CLASS_NAMES)}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Przygotowuje okna czasowe IMU oraz podział train/validation/test.'
    )
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--window-size', type=int, default=10)
    parser.add_argument(
        '--stride',
        type=int,
        default=None,
        help='Odstęp między oknami; domyślnie równy window-size (okna bez nakładania).',
    )
    parser.add_argument('--train-ratio', type=float, default=0.70)
    parser.add_argument('--validation-ratio', type=float, default=0.15)
    parser.add_argument(
        '--gap-windows',
        type=int,
        default=10,
        help='Liczba długości okna pomijanych między sąsiednimi zbiorami.',
    )
    return parser.parse_args()


def window_region(samples, start, end, window_size, stride):
    starts = range(start, end - window_size + 1, stride)
    windows = [samples[index:index + window_size] for index in starts]
    if not windows:
        return np.empty((0, window_size, samples.shape[1]), dtype=np.int16)
    return np.stack(windows).astype(np.int16, copy=False)


def main():
    args = parse_args()
    stride = args.stride if args.stride is not None else args.window_size
    if args.window_size <= 0 or stride <= 0:
        raise ValueError('window-size i stride muszą być większe od zera.')
    if args.gap_windows < 0:
        raise ValueError('gap-windows nie może być ujemne.')
    if not 0 < args.train_ratio < 1:
        raise ValueError('train-ratio musi być z przedziału (0, 1).')
    if not 0 < args.validation_ratio < 1:
        raise ValueError('validation-ratio musi być z przedziału (0, 1).')
    if args.train_ratio + args.validation_ratio >= 1:
        raise ValueError('Suma train-ratio i validation-ratio musi być mniejsza od 1.')
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f'Nie znaleziono katalogu z danymi: {args.input_dir}')

    input_files = sorted(args.input_dir.glob('Solo_IMU_*_decoded.csv'))
    files_by_class = {}
    for file_path in input_files:
        match = re.search(r'_(\d{4})_decoded$', file_path.stem)
        if match and match.group(1) in CLASS_TO_INDEX:
            files_by_class[match.group(1)] = file_path

    missing_classes = sorted(set(CLASS_NAMES) - set(files_by_class))
    if missing_classes:
        raise FileNotFoundError(
            'Brakuje plików IMU dla konfiguracji: ' + ', '.join(missing_classes)
        )

    splits = {name: {'x': [], 'y': []} for name in ('train', 'validation', 'test')}
    gap_samples = args.gap_windows * args.window_size

    for class_name in CLASS_NAMES:
        file_path = files_by_class[class_name]
        frame = pd.read_csv(file_path, usecols=FEATURE_COLUMNS)
        samples = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.int16)
        sample_count = len(samples)
        train_end = int(sample_count * args.train_ratio)
        validation_end = int(
            sample_count * (args.train_ratio + args.validation_ratio)
        )
        validation_start = train_end + gap_samples
        test_start = validation_end + gap_samples

        regions = {
            'train': (0, train_end),
            'validation': (validation_start, validation_end),
            'test': (test_start, sample_count),
        }
        for split_name, (start, end) in regions.items():
            windows = window_region(
                samples, start, end, args.window_size, stride
            )
            if not len(windows):
                raise ValueError(
                    f'Za mało danych dla zbioru {split_name} w pliku {file_path.name}. '
                    'Zmień rozmiar okna lub proporcje podziału.'
                )
            splits[split_name]['x'].append(windows)
            splits[split_name]['y'].append(
                np.full(len(windows), CLASS_TO_INDEX[class_name], dtype=np.int64)
            )

        print(
            f'{file_path.name}: '
            + ', '.join(
                f'{name}={len(splits[name]["x"][-1])}'
                for name in ('train', 'validation', 'test')
            )
            + ' okien'
        )

    arrays = {}
    for split_name, split in splits.items():
        arrays[f'X_{split_name}'] = np.concatenate(split['x'], axis=0)
        arrays[f'y_{split_name}'] = np.concatenate(split['y'], axis=0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **arrays,
        class_names=np.asarray(CLASS_NAMES),
        feature_names=np.asarray(FEATURE_COLUMNS),
        window_size=np.asarray(args.window_size, dtype=np.int64),
        stride=np.asarray(stride, dtype=np.int64),
        gap_windows=np.asarray(args.gap_windows, dtype=np.int64),
    )
    print(f'Zapisano przygotowane dane do: {args.output}')
    print(
        'Liczba okien: '
        + ', '.join(
            f'{name}={len(arrays[f"y_{name}"])}'
            for name in ('train', 'validation', 'test')
        )
    )
    warnings.warn(
        'Podział jest chronologiczny wewnątrz każdego lotu, a nie między niezależnymi '
        'lotami. Ponieważ dostępny jest tylko jeden lot na konfigurację, wynik testowy '
        'jest wstępny i nie mierzy wiarygodnie generalizacji na nowe loty.',
        stacklevel=1,
    )


if __name__ == '__main__':
    main()
