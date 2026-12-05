import argparse
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from imu_ml_features import (
    extract_statistical_features,
    load_window_data,
    print_metrics,
    print_test_time,
    save_model,
    timed_test_prediction,
)


ROOT = Path(__file__).parent


def parse_args():
    parser = argparse.ArgumentParser(
        description='Trenuje Random Forest do klasyfikacji konfiguracji uszkodzeń IMU.'
    )
    parser.add_argument('--data', type=Path, default=ROOT / 'imu_windows.npz')
    parser.add_argument(
        '--output', type=Path, default=ROOT / 'imu_random_forest.joblib'
    )
    parser.add_argument('--n-estimators', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n_estimators <= 0:
        raise ValueError('n-estimators musi być większe od zera.')
    if not args.data.is_file():
        raise FileNotFoundError(
            f'Nie znaleziono przygotowanego zbioru: {args.data}. '
            'Najpierw uruchom prepare_imu_data.py.'
        )

    splits, class_names, channel_names, window_size = load_window_data(args.data)
    features = {}
    statistical_feature_names = None
    targets = {}
    for split_name in ('train', 'validation'):
        windows, labels = splits[split_name]
        features[split_name], current_names = extract_statistical_features(
            windows, channel_names
        )
        if statistical_feature_names is None:
            statistical_feature_names = current_names
        elif statistical_feature_names != current_names:
            raise RuntimeError('Nazwy cech różnią się między podziałami danych.')
        targets[split_name] = labels

    print(
        f'Okno: {window_size} próbek; cechy statystyczne: '
        f'{len(statistical_feature_names)}; klasy: {len(class_names)}'
    )
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(features['train'], targets['train'])
    print_metrics(
        'Walidacja',
        targets['validation'],
        model.predict(features['validation']),
        class_names,
    )
    test_windows, test_targets = splits['test']
    test_predictions, test_duration = timed_test_prediction(
        model, test_windows, channel_names
    )
    print_metrics(
        'Test',
        test_targets,
        test_predictions,
        class_names,
        detailed=True,
    )
    print_test_time(test_duration, len(test_targets))
    save_model(
        args.output,
        model,
        'random_forest',
        class_names,
        channel_names,
        statistical_feature_names,
        window_size,
    )
    print(
        'Uwaga: test obejmuje inne fragmenty tych samych lotów co trening, '
        'a nie niezależne loty. Wynik jest wstępny.'
    )


if __name__ == '__main__':
    main()
