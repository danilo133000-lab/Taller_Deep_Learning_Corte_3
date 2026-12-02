"""Experimento piloto reproducible: BoW frente a TF-IDF con MLP V1."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from numpy_nn.network import MLP
from numpy_nn.losses import cross_entropy
from numpy_nn.preprocessing import TextVectorizer

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('hardware', 'software', 'redes')


def load_data(path):
    splits = {s: ([], []) for s in ('train', 'validation', 'test')}
    seen = set()
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            text = row['text'].strip()
            key = text.casefold()
            if not text or key in seen:
                raise ValueError(f'Texto vacío o duplicado: {text}')
            seen.add(key)
            texts, labels = splits[row['split']]
            texts.append(text)
            labels.append(LABELS.index(row['label']))
    return {s: (x, np.array(y, dtype=np.int64)) for s, (x, y) in splits.items()}


def metrics(y, pred):
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(len(LABELS)), where=cm.sum(axis=0)!=0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(len(LABELS)), where=cm.sum(axis=1)!=0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(len(LABELS)), where=(precision+recall)!=0)
    return {'accuracy': float(np.mean(y == pred)), 'f1_macro': float(f1.mean()), 'confusion_matrix': cm.tolist()}


def train_candidate(data, mode, epochs=300, seed=42, hidden=32, lr=0.1):
    train_texts, y = data['train']
    val_texts, yv = data['validation']
    vectorizer = TextVectorizer(mode)
    X = vectorizer.fit_transform(train_texts)
    Xv = vectorizer.transform(val_texts)
    model = MLP(X.shape[1], hidden, len(LABELS), seed=seed)
    history = []
    for step in range(0, epochs+1, 1):
        if step == 0 or step % 25 == 0 or step == epochs:
            tl = float(cross_entropy(model.forward(X), y))
            vl = float(cross_entropy(model.forward(Xv), yv))
            if not np.isfinite([tl, vl]).all():
                raise FloatingPointError('Pérdida no finita')
            history.append({'epoch': step, 'train_loss': tl, 'validation_loss': vl})
        if step < epochs:
            # SGD V1 no tiene estado entre llamadas; un paso por época.
            model.fit(X, y, epochs=1, learning_rate=lr)
    validation = metrics(yv, model.predict(Xv))
    report = {'mode': mode, 'vocabulary_size': X.shape[1], 'history': history, 'validation': validation}
    return model, vectorizer, report


def run(path, out, epochs=300):
    if epochs < 1:
        raise ValueError('epochs debe ser positivo')
    data = load_data(path)
    out.mkdir(parents=True, exist_ok=True)
    candidates = [train_candidate(data, mode, epochs) for mode in ('bow', 'tfidf')]
    for _, _, report in candidates:
        print(f"\n{report['mode'].upper()} | vocabulario: {report['vocabulary_size']}")
        for h in report['history']:
            print(f"Época {h['epoch']:3d} | train loss {h['train_loss']:.6f} | val loss {h['validation_loss']:.6f}")
        print('Validación:', report['validation'])
        with (out / f"history_{report['mode']}.csv").open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch','train_loss','validation_loss'])
            writer.writeheader(); writer.writerows(report['history'])
    # Selección exclusivamente con validación: F1, accuracy y menor pérdida.
    model, vectorizer, best = max(candidates, key=lambda c: (c[2]['validation']['f1_macro'], c[2]['validation']['accuracy'], -c[2]['history'][-1]['validation_loss']))
    texts, y = data['test']
    X = vectorizer.transform(texts)
    pred = model.predict(X)
    test = metrics(y, pred)
    test['loss'] = float(cross_entropy(model.forward(X), y))
    test['unknown_only'] = int(np.count_nonzero(~X.any(axis=1)))
    majority = np.bincount(data['train'][1], minlength=len(LABELS)).argmax()
    result = {'dataset': str(path), 'sizes': {s: len(x) for s,(x,y) in data.items()}, 'labels': LABELS, 'seed': 42, 'epochs': epochs, 'hidden': 32, 'learning_rate': .1, 'candidates': [c[2] for c in candidates], 'selected': best['mode'], 'test': test, 'majority_baseline_accuracy': float(np.mean(y == majority))}
    print('\nSeleccionado por validación:', best['mode'])
    print('Prueba independiente:', test)
    print('Baseline mayoritaria:', result['majority_baseline_accuracy'])
    for text, real, predicted in zip(texts, y, pred):
        print(f'{LABELS[real]} -> {LABELS[predicted]} | {text}')
    (out/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=ROOT/'datasets/pilot/soporte_textos.csv')
    parser.add_argument('--out', type=Path, default=ROOT/'results/text_v2')
    parser.add_argument('--epochs', type=int, default=300)
    args = parser.parse_args()
    run(args.dataset, args.out, args.epochs)
