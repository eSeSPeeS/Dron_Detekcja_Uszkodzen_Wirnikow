"""Eksport wytrenowanych modeli IMU do plikow naglowkowych C dla ESP32.

Skrypt NIE trenuje niczego - czyta pliki zapisane przez istniejace skrypty treningowe:
    imu_cnn.pt                      (train_imu_cnn.py)
    imu_resnet.pt                   (train_imu_resnet.py)
    imu_logistic_regression.joblib  (train_imu_logistic_regression.py)
    imu_random_forest.joblib        (train_imu_random_forest.py)
i zapisuje do folderu esp32_infer/ :
    cnn_weights.h, resnet_weights.h, logreg_weights.h, forest_weights.h   - wagi/parametry
    test_data.h                     - kilka prawdziwych okien + wyniki referencyjne z PC
Kod C (esp32_models.h, esp32_infer.ino, host_test.c) lezy juz w tym folderze.

Uzycie (z folderu projektu, obok skryptow train_*.py):
    python export_esp32.py                      # wszystkie modele, ktorych pliki istnieja
    python export_esp32.py --model cnn          # tylko CNN
    python export_esp32.py --model rf --rf-trees 40
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

BN_EPS = 1e-5  # domyslne epsilon nn.BatchNorm1d (skrypty treningowe go nie zmieniaja)


def parse_args():
    p = argparse.ArgumentParser(description='Eksport modeli IMU do C (ESP32).')
    p.add_argument('--model', choices=('all', 'cnn', 'resnet', 'logreg', 'rf'), default='all')
    p.add_argument('--data', type=Path, default=ROOT / 'imu_windows.npz')
    p.add_argument('--out', type=Path, default=ROOT / 'esp32_infer')
    p.add_argument('--cnn', type=Path, default=ROOT / 'imu_cnn.pt')
    p.add_argument('--resnet', type=Path, default=ROOT / 'imu_resnet.pt')
    p.add_argument('--logreg', type=Path, default=ROOT / 'imu_logistic_regression.joblib')
    p.add_argument('--rf', type=Path, default=ROOT / 'imu_random_forest.joblib')
    p.add_argument('--rf-trees', type=int, default=30,
                   help='ile drzew lasu wyeksportowac (pelny las ~5 MB nie miesci sie w ESP32)')
    p.add_argument('--test-per-class', type=int, default=3,
                   help='ile okien testowych na klase trafia do test_data.h')
    return p.parse_args()


# ----------------------------------------------------------------------------------------
# Pomocnicze: zapis tablic C
# ----------------------------------------------------------------------------------------
def c_float(v):
    s = f'{float(v):.9g}'          # 9 cyfr znaczacych = dokladny round-trip float32
    if not any(ch in s for ch in '.eEn'):
        s += '.0'                  # "3" -> "3.0", inaczej "3f" nie jest poprawnym literalem C
    return s + 'f'


def c_array(ctype, name, values, as_float=False, per_line=12, row=None):
    """Tablica C. Z `row` (liczba elementow wiersza) powstaje tablica 2D [n/row][row]."""
    flat = np.asarray(values).ravel()
    if as_float:
        flat = flat.astype(np.float32)
        if not np.all(np.isfinite(flat)):
            raise ValueError(f'{name}: tablica zawiera NaN/Inf')
        items = [c_float(v) for v in flat]
    else:
        items = [str(int(v)) for v in flat]
    if row:
        rows = ['{' + ','.join(items[i:i + row]) + '}' for i in range(0, len(items), row)]
        return f'static const {ctype} {name}[{len(rows)}][{row}] = {{\n' + ',\n'.join(rows) + '\n};\n'
    lines = [','.join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return f'static const {ctype} {name}[{flat.size}] = {{\n' + ',\n'.join(lines) + '\n};\n'


def fold_bn(conv, bn):
    """Sklada Conv1d + BatchNorm1d (tryb eval) w jeden Conv1d z biasem. Liczone w float64."""
    W = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = (conv.bias.detach().cpu().numpy().astype(np.float64)
         if conv.bias is not None else np.zeros(W.shape[0]))
    g = bn.weight.detach().cpu().numpy().astype(np.float64)
    be = bn.bias.detach().cpu().numpy().astype(np.float64)
    m = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    v = bn.running_var.detach().cpu().numpy().astype(np.float64)
    k = g / np.sqrt(v + bn.eps)
    return (W * k[:, None, None]).astype(np.float32), ((b - m) * k + be).astype(np.float32)


def load_windows(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def pick_test_windows(data, per_class):
    """Po `per_class` okien testowych z kazdej klasy, rozlozonych rownomiernie po zbiorze testowym."""
    X, y = data['X_test'], data['y_test']
    idx = []
    for cls in np.unique(y):
        pos = np.where(y == cls)[0]
        take = np.linspace(0, len(pos) - 1, per_class).round().astype(int)
        idx.extend(pos[take].tolist())
    idx = np.array(idx)
    return X[idx], y[idx]


def header_common(data):
    win, nf = int(data['window_size']), len(data['feature_names'])
    return (f'#define IMU_WIN {win}\n#define IMU_NF {nf}\n'
            f'#define IMU_NCLS {len(data["class_names"])}\n')


# ----------------------------------------------------------------------------------------
# Modele PyTorch: wczytanie + logity referencyjne
# ----------------------------------------------------------------------------------------
def load_torch_model(path, builder):
    import torch
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = builder(ckpt['feature_count'], len(ckpt['class_names']))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, np.asarray(ckpt['mean'], np.float32), np.asarray(ckpt['standard_deviation'], np.float32)


def torch_logits(model, mean, std, windows):
    import torch
    x = ((windows.astype(np.float32) - mean) / std).astype(np.float32)
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1)))).numpy()


# ----------------------------------------------------------------------------------------
# CNN
# ----------------------------------------------------------------------------------------
def export_cnn(args, data, test_x):
    from torch import nn
    from train_imu_cnn import IMUCNN
    model, mean, std = load_torch_model(args.cnn, IMUCNN)

    mods = list(model.features)
    convs = [(mods[i], mods[i + 1]) for i, m in enumerate(mods) if isinstance(m, nn.Conv1d)]
    pools = [m for m in mods if isinstance(m, nn.MaxPool1d)]
    lin = [m for m in model.classifier if isinstance(m, nn.Linear)][0]
    if len(convs) != 3 or len(pools) != 2 or not isinstance(mods[3], nn.MaxPool1d) \
            or not isinstance(mods[7], nn.MaxPool1d):
        raise RuntimeError('Architektura CNN rozni sie od oczekiwanej (3x Conv+BN, MaxPool po 1. i 2.).')
    for conv, _ in convs:
        assert conv.stride == (1,) and conv.padding == (conv.kernel_size[0] // 2,)

    folded = [fold_bn(c, b) for c, b in convs]
    win = int(data['window_size'])
    L1, L2, L3 = win, win // 2, win // 4
    h = '// Wygenerowane przez export_esp32.py z ' + args.cnn.name + ' (BatchNorm zlozony w Conv).\n'
    h += '#pragma once\n#define HAVE_CNN 1\n' + header_common(data)
    for i, (conv, _) in enumerate(convs, 1):
        h += f'#define CNN_C{i} {conv.out_channels}\n#define CNN_K{i} {conv.kernel_size[0]}\n'
    h += f'#define CNN_L1 {L1}\n#define CNN_L2 {L2}\n#define CNN_L3 {L3}\n'
    h += c_array('float', 'CNN_MEAN', mean, True) + c_array('float', 'CNN_STD', std, True)
    for i, (W, b) in enumerate(folded, 1):
        h += c_array('float', f'CNN_W{i}', W, True) + c_array('float', f'CNN_B{i}', b, True)
    h += c_array('float', 'CNN_WF', lin.weight.detach().numpy(), True)
    h += c_array('float', 'CNN_BF', lin.bias.detach().numpy(), True)
    (args.out / 'cnn_weights.h').write_text(h)
    nparam = sum(W.size + b.size for W, b in folded) + lin.weight.numel() + lin.bias.numel()
    print(f'  CNN: {nparam} parametrow (~{nparam * 4 / 1024:.0f} KB flash)')
    return torch_logits(model, mean, std, test_x)


# ----------------------------------------------------------------------------------------
# ResNet1D
# ----------------------------------------------------------------------------------------
def export_resnet(args, data, test_x):
    from torch import nn
    from train_imu_resnet import IMUResNet1D
    model, mean, std = load_torch_model(args.resnet, IMUResNet1D)

    blocks = list(model.residual_blocks)
    if len(blocks) != 3:
        raise RuntimeError('Eksporter zaklada 3 bloki rezydualne.')
    stem_conv, stem_bn = model.stem[0], model.stem[1]
    fc = [m for m in model.classifier if isinstance(m, nn.Linear)][0]

    win = int(data['window_size'])
    nf = len(data['feature_names'])
    h = '// Wygenerowane przez export_esp32.py z ' + args.resnet.name + ' (BatchNorm zlozony w Conv).\n'
    h += '#pragma once\n#define HAVE_RESNET 1\n' + header_common(data)
    W, b = fold_bn(stem_conv, stem_bn)
    h += f'#define RN_STEM_C {stem_conv.out_channels}\n#define RN_STEM_K {stem_conv.kernel_size[0]}\n'
    max_buf = max(nf * win, stem_conv.out_channels * win)
    body = c_array('float', 'RN_MEAN', mean, True) + c_array('float', 'RN_STD', std, True)
    body += c_array('float', 'RN_STEM_W', W, True) + c_array('float', 'RN_STEM_B', b, True)
    nparam = W.size + b.size
    length = win
    for i, blk in enumerate(blocks, 1):
        for conv in (blk.conv1, blk.conv2):
            assert conv.kernel_size == (3,) and conv.padding == (1,)
        s = blk.conv1.stride[0]
        ci, co = blk.conv1.in_channels, blk.conv1.out_channels
        lo = (length + 2 - 3) // s + 1
        h += (f'#define RN_B{i}_CI {ci}\n#define RN_B{i}_CO {co}\n#define RN_B{i}_S {s}\n'
              f'#define RN_B{i}_LI {length}\n#define RN_B{i}_LO {lo}\n')
        max_buf = max(max_buf, co * lo)
        W1, B1 = fold_bn(blk.conv1, blk.bn1)
        W2, B2 = fold_bn(blk.conv2, blk.bn2)
        body += c_array('float', f'RN_B{i}_W1', W1, True) + c_array('float', f'RN_B{i}_B1', B1, True)
        body += c_array('float', f'RN_B{i}_W2', W2, True) + c_array('float', f'RN_B{i}_B2', B2, True)
        nparam += W1.size + B1.size + W2.size + B2.size
        if isinstance(blk.shortcut, nn.Identity):
            h += f'#define RN_B{i}_WS ((const float *)0)\n#define RN_B{i}_BS ((const float *)0)\n'
        else:
            sc_conv, sc_bn = blk.shortcut[0], blk.shortcut[1]
            assert sc_conv.kernel_size == (1,) and sc_conv.padding == (0,) and sc_conv.stride[0] == s
            WS, BS = fold_bn(sc_conv, sc_bn)
            body += c_array('float', f'RN_B{i}_WS', WS, True) + c_array('float', f'RN_B{i}_BS', BS, True)
            nparam += WS.size + BS.size
        length = lo
    h += f'#define RN_MAXBUF {max_buf}\n' + body
    h += c_array('float', 'RN_FC_W', fc.weight.detach().numpy(), True)
    h += c_array('float', 'RN_FC_B', fc.bias.detach().numpy(), True)
    nparam += fc.weight.numel() + fc.bias.numel()
    (args.out / 'resnet_weights.h').write_text(h)
    print(f'  ResNet1D: {nparam} parametrow (~{nparam * 4 / 1024:.0f} KB flash)')
    return torch_logits(model, mean, std, test_x)


# ----------------------------------------------------------------------------------------
# Cechy statystyczne (te same co w treningu)
# ----------------------------------------------------------------------------------------
def stat_features(windows, data):
    from imu_ml_features import extract_statistical_features
    return extract_statistical_features(windows, data['feature_names'].astype(str).tolist())[0]


# ----------------------------------------------------------------------------------------
# Regresja logistyczna
# ----------------------------------------------------------------------------------------
def export_logreg(args, data, test_x):
    import joblib
    pipe = joblib.load(args.logreg)['model']
    scaler, clf = pipe[0], pipe[-1]
    n_cls = len(data['class_names'])
    if not np.array_equal(clf.classes_, np.arange(n_cls)) or clf.coef_.shape[0] != n_cls:
        raise RuntimeError('Oczekiwano klas 0..N-1 i osobnego wiersza wag dla kazdej klasy.')
    h = '// Wygenerowane przez export_esp32.py z ' + args.logreg.name + '\n#pragma once\n#define HAVE_LOGREG 1\n'
    h += header_common(data)
    h += c_array('float', 'LR_MEAN', scaler.mean_, True) + c_array('float', 'LR_SCALE', scaler.scale_, True)
    h += c_array('float', 'LR_W', clf.coef_, True) + c_array('float', 'LR_B', clf.intercept_, True)
    (args.out / 'logreg_weights.h').write_text(h)
    print(f'  LogReg: {clf.coef_.size + clf.intercept_.size + 2 * scaler.mean_.size} parametrow')
    return pipe.decision_function(stat_features(test_x, data)).astype(np.float32)


# ----------------------------------------------------------------------------------------
# Random Forest
# ----------------------------------------------------------------------------------------
def export_forest(args, data, test_x):
    import joblib
    full = joblib.load(args.rf)['model']
    n_trees = min(args.rf_trees, len(full.estimators_))
    rf = copy.copy(full)                       # poddzbior pierwszych K drzew = mniejszy las
    rf.estimators_ = full.estimators_[:n_trees]
    rf.n_estimators = n_trees
    n_cls = len(data['class_names'])
    n_feat = full.n_features_in_
    assert n_feat < 255 and np.array_equal(full.classes_, np.arange(n_cls))

    feat, thr, right, roots = [], [], [], []
    for est in rf.estimators_:
        t = est.tree_
        base = len(feat)
        roots.append(base)
        if t.node_count >= 65536:
            raise RuntimeError('Drzewo ma >= 65536 wezlow - nie miesci sie w uint16.')
        for i in range(t.node_count):
            if t.children_left[i] == -1:                      # lisc: klasa wiekszosciowa
                feat.append(255)
                thr.append(0.0)
                right.append(int(np.argmax(t.value[i, 0])))
            else:
                if t.children_left[i] != i + 1:
                    raise RuntimeError('Drzewo nie jest w ukladzie DFS.')
                # sklearn porownuje cechy float32 z progiem float64: "x <= prog".
                # Dla x w float32 rownowazne jest "x <= najwiekszy float32 <= prog".
                t32 = np.float32(t.threshold[i])
                if float(t32) > t.threshold[i]:
                    t32 = np.nextafter(t32, np.float32(-np.inf))
                feat.append(int(t.feature[i]))
                thr.append(float(t32))
                right.append(int(t.children_right[i]) - i)
    n_nodes = len(feat)
    h = '// Wygenerowane przez export_esp32.py z ' + args.rf.name + f' (pierwsze {n_trees} drzew)\n'
    h += '#pragma once\n#define HAVE_FOREST 1\n#include <stdint.h>\n' + header_common(data)
    h += f'#define RF_NTREES {n_trees}\n#define RF_NNODES {n_nodes}\n'
    h += c_array('uint32_t', 'RF_ROOT', roots) + c_array('uint8_t', 'RF_FEAT', feat, per_line=32)
    h += c_array('float', 'RF_THR', thr, True) + c_array('uint16_t', 'RF_RIGHT', right, per_line=24)
    (args.out / 'forest_weights.h').write_text(h)
    kb = n_nodes * 7 / 1024
    print(f'  RandomForest: {n_trees} drzew, {n_nodes} wezlow (~{kb:.0f} KB flash)')
    if kb > 1500:
        print(f'  UWAGA: {kb:.0f} KB to duzo - uzyj schematu partycji "Huge APP" albo zmniejsz --rf-trees.')

    # Kontrola kodowania: ten sam algorytm co w C, ale w numpy, na calym zbiorze testowym
    Xf = stat_features(data['X_test'], data).astype(np.float32)
    flat_feat, flat_thr, flat_right = np.array(feat), np.array(thr, np.float32), np.array(right)
    pred_exported = _forest_numpy(Xf, roots, flat_feat, flat_thr, flat_right, n_cls)
    pred_sklearn = rf.predict(Xf)
    print(f'  RF: zgodnosc wyeksportowanych drzew z sklearn na zbiorze testowym: '
          f'{(pred_exported == pred_sklearn).mean() * 100:.3f} %  '
          f'(accuracy sklearn: {(pred_sklearn == data["y_test"]).mean():.4f}, '
          f'wyeksportowany: {(pred_exported == data["y_test"]).mean():.4f})')
    votes = _forest_votes(stat_features(test_x, data).astype(np.float32), roots,
                          flat_feat, flat_thr, flat_right, n_cls)
    return votes.astype(np.float32)


def _forest_votes(X, roots, feat, thr, right, n_cls):
    votes = np.zeros((len(X), n_cls), np.int32)
    for r in range(len(X)):
        for root in roots:
            n = root
            while feat[n] != 255:
                n = n + 1 if X[r, feat[n]] <= thr[n] else n + right[n]
            votes[r, right[n]] += 1
    return votes


def _forest_numpy(X, roots, feat, thr, right, n_cls):
    return _forest_votes(X, roots, feat, thr, right, n_cls).argmax(axis=1)


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
def main():
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f'Brak {args.data} - najpierw uruchom prepare_imu_data.py.')
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_windows(args.data)
    test_x, test_y = pick_test_windows(data, args.test_per_class)

    jobs = {
        'cnn': (args.cnn, export_cnn, 'REF_CNN'),
        'resnet': (args.resnet, export_resnet, 'REF_RESNET'),
        'logreg': (args.logreg, export_logreg, 'REF_LOGREG'),
        'rf': (args.rf, export_forest, 'REF_FOREST'),
    }
    selected = list(jobs) if args.model == 'all' else [args.model]
    macros = {'cnn': 'HAVE_CNN', 'resnet': 'HAVE_RESNET', 'logreg': 'HAVE_LOGREG', 'rf': 'HAVE_FOREST'}
    refs = {}
    for name in selected:
        path, fn, ref_name = jobs[name]
        if not path.is_file():
            if args.model == 'all':
                print(f'[pomijam {name}] brak pliku {path.name}')
                continue
            raise FileNotFoundError(path)
        print(f'[{name}] {path.name}')
        refs[name] = fn(args, data, test_x)

    if not refs:
        raise SystemExit('Nic nie wyeksportowano.')
    n_test, win, nf = test_x.shape
    n_cls = len(data['class_names'])
    t = '// Okna testowe (surowe int16) i wyniki referencyjne policzone na PC. Generuje export_esp32.py.\n'
    t += '#pragma once\n#include <stdint.h>\n'
    t += f'#define NTEST {n_test}\n'
    t += c_array('int16_t', 'TEST_X', test_x, row=win * nf)
    t += c_array('uint8_t', 'TEST_Y', test_y, per_line=32)
    for name, logits in refs.items():
        t += f'#ifdef {macros[name]}\n' + c_array('float', jobs[name][2], logits, True, row=n_cls)
        t += '#endif\n'
    (args.out / 'test_data.h').write_text(t)
    print(f'\nZapisano do {args.out}/ : ' + ', '.join(sorted(p.name for p in args.out.glob('*.h'))))


if __name__ == '__main__':
    main()