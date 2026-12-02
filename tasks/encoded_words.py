"""Clasificación de infinitivos e inferencia del último carácter en NumPy."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from numpy_nn.network import MLP
from numpy_nn.losses import cross_entropy
from numpy_nn.word_encoding import WordEncoder

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'classification': ('ar','er','ir'), 'completion': ('n','d','e')}
SPLITS = ('train','validation','test')


def load_data(path):
    data = {task: {s: ([],[]) for s in SPLITS} for task in LABELS}
    seen = set()
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            task, split, word, label = (row[k] for k in ('task','split','word','label'))
            word = word.strip().lower()
            key = (task,word)
            if key in seen or not word or not word.endswith(label):
                raise ValueError(f'Palabra duplicada o etiqueta inconsistente: {word}')
            seen.add(key)
            words, ys = data[task][split]
            words.append(word)
            ys.append(LABELS[task].index(label))
    for task, splits in data.items():
        for split, (words, ys) in splits.items():
            if set(ys) != set(range(len(LABELS[task]))):
                raise ValueError(f'Clases incompletas: {task}/{split}')
            splits[split] = (words,np.array(ys,dtype=np.int64))
    return data


def metrics(y, pred):
    cm = np.zeros((3,3), dtype=np.int64)
    np.add.at(cm, (y,pred), 1)
    tp = cm.diagonal()
    denom = cm.sum(axis=0)+cm.sum(axis=1)
    f1 = np.divide(2*tp,denom,out=np.zeros(3),where=denom!=0)
    return {'accuracy':float(np.mean(y==pred)), 'f1_macro':float(f1.mean()), 'confusion_matrix':cm.tolist()}


def validate_split_encodings(task, splits, encoder):
    seen = set()
    for split, (words, _) in splits.items():
        encoded = {tuple(encoder.encode(input_word(task,w))) for w in words}
        if seen & encoded or len(encoded) != len(words):
            raise ValueError(f'Codificaciones duplicadas: {task}/{split}')
        seen.update(encoded)


def input_word(task, word):
    return word[:-1]+'?' if task == 'completion' else word


def features(task, words, encoder):
    return encoder.transform([input_word(task,w) for w in words])


def train_task(task, data, width=10, epochs=300, seed=42, hidden=32, lr=.1):
    if epochs < 1:
        raise ValueError('epochs debe ser positivo')
    encoder = WordEncoder(width)
    words, y = data['train']; vw, yv = data['validation']
    X = features(task, words, encoder); Xv = features(task, vw, encoder)
    model = MLP(X.shape[1],hidden,len(LABELS[task]),seed=seed)
    history = []
    for step in range(epochs+1):
        if step % 25 == 0 or step == epochs:
            tl = float(cross_entropy(model.forward(X),y))
            vl = float(cross_entropy(model.forward(Xv),yv))
            if not np.isfinite([tl,vl]).all():
                raise FloatingPointError('Pérdida no finita')
            history.append({'epoch':step,'train_loss':tl,'validation_loss':vl})
        if step < epochs:
            model.fit(X,y,epochs=1,learning_rate=lr)
    return model,encoder,history,metrics(yv,model.predict(Xv))


def run(path, out, epochs=300):
    data = load_data(path); out.mkdir(parents=True,exist_ok=True)
    report = {'dataset':str(path),'epochs':epochs,'seed':42,'hidden':32,'learning_rate':.1,'tasks':{}}
    for task, splits in data.items():
        validate_split_encodings(task,splits,WordEncoder())
        model, enc, history, val = train_task(task,splits,epochs=epochs)
        words,y = splits['test']; X = features(task,words,enc); pred = model.predict(X)
        test = metrics(y,pred); test['loss'] = float(cross_entropy(model.forward(X),y))
        majority = int(np.argmax(np.bincount(splits['train'][1],minlength=3)))
        rows=[]
        print(f'\n{task.upper()} | entradas: {X.shape[1]} | clases: {LABELS[task]}')
        for h in history:
            print(f"Época {h['epoch']:3d} | train loss {h['train_loss']:.6f} | val loss {h['validation_loss']:.6f}")
        print('Validación:',val); print('Prueba independiente:',test)
        print('Baseline mayoritaria:',float(np.mean(y==majority)))
        for word,real,predicted in zip(words,y,pred):
            text=input_word(task,word); label=LABELS[task][predicted]
            row={'input':text,'indices':enc.encode(text).tolist(),'expected':LABELS[task][real],'predicted':label}
            if task=='completion': row['completed']=text[:-1]+label
            rows.append(row); print(row)
        report['tasks'][task]={'labels':LABELS[task],'width':enc.width,'alphabet':enc.symbols,'n_inputs':X.shape[1],'sizes':{s:len(v[0]) for s,v in splits.items()},'history':history,'validation':val,'test':test,'majority_baseline_accuracy':float(np.mean(y==majority)),'predictions':rows}
        with (out/f'history_{task}.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['epoch','train_loss','validation_loss']); writer.writeheader(); writer.writerows(history)
    (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets/pilot/palabras_codificadas.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'results/words_v3')
    parser.add_argument('--epochs',type=int,default=300)
    args=parser.parse_args(); run(args.dataset,args.out,args.epochs)
