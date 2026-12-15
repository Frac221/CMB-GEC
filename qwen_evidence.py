"""Проверка исходных файлов и вычисление фактов для второй версии."""
from pathlib import Path
import csv,json,hashlib
from qwen_results import evidence,check,MODES,MODELS

BASE=Path(__file__).resolve().parent/'chief_toad_ensemble'
M0,M1=MODES
LABEL={'TOAD':'TOAD','CHIEF':'CHIEF','Ensemble':'ансамбль'}

class Evidence:
    def __init__(self,folder=BASE):
        paths=[folder/'comparison.csv',folder/'details.json']
        def hashes():
            return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.hashes=hashes()
        # Первая версия проверяет все баллы, AUC, наборы пар и среднее ансамбля.
        self.cards=evidence(folder)
        with paths[0].open(encoding='utf-8-sig',newline='') as f:
            table=list(csv.DictReader(f))
        data=json.loads(paths[1].read_text(encoding='utf-8-sig'))
        check(self.hashes==hashes(),'Файлы изменились во время проверки')
        self.rows={}
        self.pairs={}
        self.people=set()
        train={}
        for line,r in enumerate(table,2):
            mode,model=r['training'],r['model']
            key=mode+'.'+model
            n=int(r['training_patients'])
            check(n>0 and train.setdefault(mode,n)==n,'Разные размеры обучения в одном режиме')
            self.rows[key]=(float(r['credits']),int(r['pairs']),n,line)
            self.cards[key+'.train']=(f'{MODES[mode]}, {LABEL[model]}. В каждом разбиении в обучающей группе {n} чел. '
                                      f'[comparison.csv, строка {line}, training_patients]')
            for i,p in enumerate(data[mode][model]['pairs']):
                ids=frozenset((p['positive'],p['negative']))
                self.people.update(ids)
                self.pairs[key,ids]=(key+'.'+str(i),p['credit'])
                if model!='Ensemble':
                    group=p['train_patients']
                    check(isinstance(group,list) and len(group)==len(set(group))==n and ids.isdisjoint(group),
                          f'Неверный состав обучения {key}, пара {i}')
        # Проверяем совпадение обучающих групп у обоих компонентов ансамбля.
        for mode in MODES:
            groups=[]
            for model in MODELS[:2]:
                groups.append({(p['positive'],p['negative']):set(p['train_patients'])
                               for p in data[mode][model]['pairs']})
            check(groups[0]==groups[1],'Различаются обучающие группы TOAD и CHIEF')
            vals={m:self.score(mode,m) for m in MODELS}
            leaders=', '.join(LABEL[m] for m,x in vals.items() if x==max(vals.values()))
            lines=', '.join(str(self.rows[mode+'.'+m][3]) for m in MODELS)
            d=vals['Ensemble']-vals['CHIEF']
            text=('У ансамбля и CHIEF равный результат.' if d==0 else
                  f'Ансамбль {"выше" if d>0 else "ниже"} CHIEF на {abs(d):g} балла.')
            self.cards[mode+'.leaders']=(f'{MODES[mode]}. Первое место по сумме баллов — {leaders}. '
                 f'{text} [comparison.csv, строки {lines}]')
            # Вывод и исходные значения всегда приходят вместе, в том числе при ничьей.
            results=', '.join(f'{LABEL[m]} {vals[m]:g}/{self.rows[mode+"."+m][1]} '
                              f'(AUC {vals[m]/self.rows[mode+"."+m][1]:.3f})' for m in MODELS)
            self.cards[mode+'.summary']=(f'{MODES[mode]}. Первое место — {leaders}. {results}. '
                f'{text} Разница CHIEF и TOAD по баллам {vals["CHIEF"]-vals["TOAD"]:+g}. '
                f'[comparison.csv, строки {lines}]')
        gains={m:self.score(M1,m)-self.score(M0,m) for m in MODELS}
        winners=', '.join(LABEL[m] for m,d in gains.items() if d==max(gains.values()))
        details=', '.join(f'{LABEL[m]} {d:+g}' for m,d in gains.items())
        self.cards['gains']=(f'Изменение суммы баллов после добавления срезов — {details}. '
                             f'{"Наибольший прирост" if max(gains.values())>0 else "Лучшее изменение"} — {winners}. '
                             '[comparison.csv, строки 2–7]')
        self.cards['metric']=self.cards['metric'].replace('Проверены','При равенстве начисляется полбалла. Проверены')

    def score(self,mode,model):
        return self.rows[mode+'.'+model][0]
