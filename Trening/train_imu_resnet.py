import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).parent

def parse_args():
    parser = argparse.ArgumentParser(
        description='Trenuje ResNet1D do klasyfikacji konfiguracji uszkodzeń IMU.'
    )
    parser.add_argument('--data', type=Path, default=ROOT / 'imu_windows.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'imu_resnet.pt')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
        help='Domyślnie użyje CUDA, jeśli jest dostępne, w przeciwnym razie CPU.',
    )
    return parser.parse_args()


class ResidualBlock1D(nn.Module):
    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(output_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            output_channels,
            output_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(output_channels)
        self.shortcut = (
            nn.Identity()
            if input_channels == output_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(output_channels),
            )
        )

    def forward(self, inputs):
        residual = self.shortcut(inputs)
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu(outputs + residual)


class IMUResNet1D(nn.Module):
    def __init__(self, feature_count, class_count):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(feature_count, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.residual_blocks = nn.Sequential(
            ResidualBlock1D(32, 32),
            ResidualBlock1D(32, 64, stride=2),
            ResidualBlock1D(64, 128, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, class_count),
        )

    def forward(self, inputs):
        return self.classifier(self.residual_blocks(self.stem(inputs)))


def make_loader(features, labels, batch_size, shuffle, device):
    inputs = torch.from_numpy(features.astype(np.float32, copy=False)).permute(0, 2, 1)
    targets = torch.from_numpy(labels.astype(np.int64, copy=False))
    return DataLoader(
        TensorDataset(inputs.contiguous(), targets),
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=device.type == 'cuda',
    )


def evaluate(model, loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            total_loss += loss_function(logits, labels).item() * len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    return (
        total_loss / len(targets),
        np.asarray(targets),
        np.asarray(predictions),
    )


def main():
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        raise ValueError('epochs, batch-size i patience muszą być większe od zera.')
    if args.learning_rate <= 0:
        raise ValueError('learning-rate musi być większy od zera.')
    if not args.data.is_file():
        raise FileNotFoundError(
            f'Nie znaleziono przygotowanego zbioru: {args.data}. '
            'Najpierw uruchom prepare_imu_data.py.'
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Wybrano CUDA, ale PyTorch nie wykrywa dostępnego GPU.')
    device_name = (
        'cuda'
        if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    device = torch.device(device_name)

    with np.load(args.data, allow_pickle=False) as data:
        train_x = data['X_train']
        train_y = data['y_train']
        validation_x = data['X_validation']
        validation_y = data['y_validation']
        test_x = data['X_test']
        test_y = data['y_test']
        class_names = data['class_names'].astype(str).tolist()
        feature_names = data['feature_names'].astype(str).tolist()
        window_size = int(data['window_size'])

    expected_shape = (window_size, len(feature_names))
    if train_x.ndim != 3 or train_x.shape[1:] != expected_shape:
        raise ValueError('Dane treningowe mają nieoczekiwany kształt.')
    for split_name, features, labels in (
        ('walidacyjny', validation_x, validation_y),
        ('testowy', test_x, test_y),
    ):
        if features.ndim != 3 or features.shape[1:] != expected_shape:
            raise ValueError(f'Dane {split_name} mają nieoczekiwany kształt.')
        if len(features) != len(labels):
            raise ValueError(f'Liczba próbek i etykiet w zbiorze {split_name} jest różna.')
    if len(train_x) != len(train_y):
        raise ValueError('Liczba próbek i etykiet w zbiorze treningowym jest różna.')
    if not len(train_y) or not len(validation_y) or not len(test_y):
        raise ValueError('Zbiory treningowy, walidacyjny i testowy nie mogą być puste.')
    for split_name, labels in (
        ('treningowym', train_y),
        ('walidacyjnym', validation_y),
        ('testowym', test_y),
    ):
        if np.any(labels < 0) or np.any(labels >= len(class_names)):
            raise ValueError(f'Etykiety w zbiorze {split_name} zawierają nieznaną klasę.')

    mean = train_x.astype(np.float64).mean(axis=(0, 1)).astype(np.float32)
    standard_deviation = train_x.astype(np.float64).std(axis=(0, 1)).astype(np.float32)
    standard_deviation[standard_deviation < 1e-6] = 1.0

    def normalize(features):
        normalized = (features.astype(np.float32) - mean) / standard_deviation
        return np.ascontiguousarray(normalized)

    train_loader = make_loader(
        normalize(train_x), train_y, args.batch_size, True, device
    )
    validation_loader = make_loader(
        normalize(validation_x), validation_y, args.batch_size, False, device
    )
    test_loader = make_loader(
        normalize(test_x), test_y, args.batch_size, False, device
    )

    model = IMUResNet1D(len(feature_names), len(class_names)).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_validation_loss = float('inf')
    best_state = None
    epochs_without_improvement = 0

    print(
        f'Urządzenie: {device}; wejście: '
        f'(batch, {window_size}, {len(feature_names)}); klasy: {len(class_names)}'
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += len(labels)

        validation_loss, validation_targets, validation_predictions = evaluate(
            model, validation_loader, loss_function, device
        )
        validation_accuracy = accuracy_score(
            validation_targets, validation_predictions
        )
        print(
            f'Epoka {epoch:02d}/{args.epochs}: '
            f'train_loss={total_loss / total_examples:.4f}, '
            f'train_acc={total_correct / total_examples:.4f}, '
            f'val_loss={validation_loss:.4f}, val_acc={validation_accuracy:.4f}'
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print('Zatrzymano trening: brak poprawy wyniku walidacyjnego.')
                break

    if best_state is None:
        raise RuntimeError('Nie udało się wyznaczyć najlepszego modelu.')
    model.load_state_dict(best_state)
    _, validation_targets, validation_predictions = evaluate(
        model, validation_loader, loss_function, device
    )
    print(
        f'Walidacja: accuracy={accuracy_score(validation_targets, validation_predictions):.4f}, '
        f'macro-F1={f1_score(validation_targets, validation_predictions, average="macro", zero_division=0):.4f}'
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_type': 'imu_resnet1d',
            'model_state_dict': best_state,
            'feature_count': len(feature_names),
            'class_names': class_names,
            'feature_names': feature_names,
            'window_size': window_size,
            'mean': mean,
            'standard_deviation': standard_deviation,
        },
        args.output,
    )
    print(f'Zapisano najlepszy model do: {args.output}')

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    classification_start = time.perf_counter()
    test_loss, test_targets, test_predictions = evaluate(
        model, test_loader, loss_function, device
    )
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    classification_duration = time.perf_counter() - classification_start
    labels = np.arange(len(class_names))
    print(
        f'Test: loss={test_loss:.4f}, '
        f'accuracy={accuracy_score(test_targets, test_predictions):.4f}, '
        f'macro-F1={f1_score(test_targets, test_predictions, average="macro", zero_division=0):.4f}'
    )
    print(
        f'Czas klasyfikacji zbioru testowego ({len(test_targets)} okien): '
        f'{classification_duration:.3f} s; '
        f'średnio {classification_duration / len(test_targets) * 1000:.3f} ms/okno; '
        f'{len(test_targets) / classification_duration:.1f} okien/s'
    )
    print('Raport dla klas:')
    print(
        classification_report(
            test_targets,
            test_predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
        )
    )
    print('Macierz pomyłek (wiersze = klasa rzeczywista, kolumny = predykcja):')
    print(confusion_matrix(test_targets, test_predictions, labels=labels))
    print(
        'Uwaga: test obejmuje inne fragmenty tych samych lotów co trening, '
        'a nie niezależne loty. Wynik jest wstępny.'
    )


if __name__ == '__main__':
    main()
