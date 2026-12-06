import time
from pathlib import Path

import numpy as np


STATISTIC_NAMES = (
    'mean',
    'std',
    'min',
    'max',
    'rms',
    'range',
    'mean_abs_diff',
)


def load_window_data(data_path):
    with np.load(data_path, allow_pickle=False) as data:
        splits = {
            split: (data[f'X_{split}'], data[f'y_{split}'])
            for split in ('train', 'validation', 'test')
        }
        class_names = data['class_names'].astype(str).tolist()
        feature_names = data['feature_names'].astype(str).tolist()
        window_size = int(data['window_size'])

    expected_shape = (window_size, len(feature_names))
    for split_name, (windows, labels) in splits.items():
        if windows.ndim != 3 or windows.shape[1:] != expected_shape:
            raise ValueError(
                f'Dane w zbiorze {split_name} mają nieoczekiwany kształt.'
            )
        if labels.ndim != 1 or len(windows) != len(labels):
            raise ValueError(
                f'Liczba próbek i etykiet w zbiorze {split_name} jest niezgodna.'
            )
        if not len(labels):
            raise ValueError(f'Zbiór {split_name} nie może być pusty.')
        if np.any(labels < 0) or np.any(labels >= len(class_names)):
            raise ValueError(
                f'Etykiety w zbiorze {split_name} zawierają nieznaną klasę.'
            )
    return splits, class_names, feature_names, window_size


def extract_statistical_features(windows, channel_names):
    if windows.ndim != 3:
        raise ValueError('Okna muszą mieć kształt (próbki, czas, cechy).')
    if windows.shape[2] != len(channel_names):
        raise ValueError('Liczba nazw cech nie zgadza się z danymi.')

    values = windows.astype(np.float64, copy=False)
    differences = np.diff(values, axis=1)
    mean_abs_diff = (
        np.mean(np.abs(differences), axis=1)
        if values.shape[1] > 1
        else np.zeros((len(values), values.shape[2]), dtype=np.float64)
    )
    features_by_channel = np.stack(
        (
            np.mean(values, axis=1),
            np.std(values, axis=1),
            np.min(values, axis=1),
            np.max(values, axis=1),
            np.sqrt(np.mean(np.square(values), axis=1)),
            np.ptp(values, axis=1),
            mean_abs_diff,
        ),
        axis=2,
    )
    feature_names = [
        f'{channel}_{statistic}'
        for channel in channel_names
        for statistic in STATISTIC_NAMES
    ]
    return features_by_channel.reshape(len(values), -1), feature_names


def timed_test_prediction(model, windows, channel_names):
    start = time.perf_counter()
    features, _ = extract_statistical_features(windows, channel_names)
    predictions = model.predict(features)
    return predictions, time.perf_counter() - start


def print_test_time(duration, window_count):
    print(
        f'Czas testowania ({window_count} okien; ekstrakcja cech + predykcja): '
        f'{duration:.3f} s; {duration / window_count * 1000:.3f} ms/okno; '
        f'{window_count / duration:.1f} okien/s'
    )


def print_metrics(title, targets, predictions, class_names, detailed=False):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    print(
        f'{title}: accuracy={accuracy_score(targets, predictions):.4f}, '
        f'macro-F1={f1_score(targets, predictions, average="macro", zero_division=0):.4f}'
    )
    if detailed:
        print('Raport dla klas:')
        print(
            classification_report(
                targets,
                predictions,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
            )
        )
        print('Macierz pomyłek (wiersze = klasa rzeczywista, kolumny = predykcja):')
        print(
            confusion_matrix(
                targets, predictions, labels=np.arange(len(class_names))
            )
        )


def save_model(output_path, model, model_type, class_names, channel_names,
               statistical_feature_names, window_size):
    import joblib

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            'model': model,
            'model_type': model_type,
            'class_names': class_names,
            'channel_names': channel_names,
            'statistical_feature_names': statistical_feature_names,
            'window_size': window_size,
        },
        output_path,
    )
    print(f'Zapisano model do: {output_path}')
