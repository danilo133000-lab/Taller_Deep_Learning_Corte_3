"""Small public smoke tests, NOT the final held-out pass@k benchmark."""
import csv
from pathlib import Path
from numpy_nn.word_encoding import WordEncoder

ROOT = Path(__file__).resolve().parents[1]

def text_case(name, mode, groups):
    train, y, test, yt = [], [], [], []
    for k, (tr, te) in enumerate(groups):
        train += tr; y += [k]*len(tr); test += te; yt += [k]*len(te)
    return dict(id=name, kind='text', representation=mode, classes=len(groups),
                train=train, labels=y, test=test, expected=yt, min_accuracy=.75, seed=42)

def word_case(task):
    labels = ['ar','er','ir'] if task == 'classification' else ['n','d','e']
    enc = WordEncoder()
    with (ROOT/'datasets/pilot/palabras_codificadas.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    def split(part):
        r = [x for x in rows if x['task']==task and x['split']==part]
        words = [x['word'] if task=='classification' or x['word'].endswith('?') else x['word'][:-1]+'?' for x in r]
        return [enc.encode(w).tolist() for w in words], [labels.index(x['label']) for x in r]
    tr,y=split('train'); te,yt=split('test')
    return dict(id='words_'+task, kind='encoded', representation='onehot', alphabet_size=35,
                classes=3, train=tr, labels=y, test=te, expected=yt, min_accuracy=.75, seed=42)

def all_cases():
    return [text_case('sentiment_binary','incidence',[
        (['excelente servicio amable','excelente producto útil','buena atención excelente','servicio amable y bueno'], ['excelente atención','producto amable y útil']),
        (['pésimo servicio malo','pésimo producto roto','mala atención pésima','producto malo y roto'], ['pésimo producto','servicio malo y pésimo'])]),
    text_case('support_three','bow',[
        (['memoria ram dañada','disco físico roto','fuente de poder dañada','ram física con fallas'],['ram dañada','disco físico con fallas']),
        (['excel aplicación error','windows actualización fallida','programa licencia vencida','excel programa no inicia'],['excel licencia error','windows programa actualización']),
        (['dhcp dirección ip','router conexión red','dns servidor red','ip router conflicto'],['dhcp conflicto ip','router conexión dns'])]),
    text_case('news_four','tfidf',[
        (['equipo fútbol partido','torneo fútbol gol','jugador gol partido','equipo torneo deportivo'],['torneo partido fútbol','jugador gol equipo']),
        (['mercado inflación precios','banco economía tasas','inflación economía mercado','banco tasas precios'],['inflación precios mercado','economía banco tasas']),
        (['ciencia laboratorio experimento','investigación científica laboratorio','experimento ciencia resultados','investigación ciencia estudio'],['ciencia experimento estudio','laboratorio investigación científica']),
        (['museo arte exposición','teatro cultura festival','arte cultura museo','festival teatro exposición'],['museo exposición arte','festival cultura teatro'])]),
    word_case('classification'),word_case('completion')]
