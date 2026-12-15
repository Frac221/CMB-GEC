"""Проверяемый ассистент по экспериментам TOAD, CHIEF и ансамбля. Python 3.10+."""
import argparse,os,re,sys
from pathlib import Path
from qwen_topics import classify,TOPICS
from qwen_evidence import BASE,Evidence,M0,M1,LABEL
from qwen_results import check,MODES,MODELS,NO_DATA

EXTERNAL='В этих файлах нет результатов независимой внешней проверки. Внешнюю точность оценить нельзя.'
CLARIFY='Уточните, пожалуйста, какую модель, режим обучения или пару пациентов вы имеете в виду?'
PAIR_HELP='Уточните оба идентификатора MSB для одной тестовой пары и нужную модель.'
UNKNOWN='Для этой части вопроса в проверенных записях недостаточно данных.'
EXT=r'внешн|независим|другой больниц|другой клиник'
UNAVAILABLE=(r'морфолог|причин|почему|объясняют|диагноз|лечени|возраст|сколько лет|мутаци|терапи|'
             r'выживаем|прогноз|карт[аеуы] внимания|видеокарт|видеопамят|стоимост|минут|часов|'
             r'virchow|uni2|подобранн|чувствительност|специфичност|доверительн|точност|больниц|клиник|'
             r'precision|recall|f1\b|p-value|статистическ|достоверност|порог|время обуч|пола пациента')
MODEL_PAT={'TOAD':r'\btoad\b','CHIEF':r'\bchief\b','Ensemble':r'ансамбл|ensemble'}
def models_in(q):
    return sorted([m for m,p in MODEL_PAT.items() if re.search(p,q)],
                  key=lambda m:re.search(MODEL_PAT[m],q).start())

def modes_in(q):
    only=bool(re.search(r'без (?:добавления )?(?:вероятных )?первич|только (?:на |по |с )?метастаз|одних метастаз|metastases_only|на метастазах(?! и первич| с добавлением| и вероятн)',q))
    extra=bool(re.search(r'первич|with_primary',re.sub(r'без (?:добавления )?(?:вероятных )?первич\w*','',q)))
    if only==extra or re.search('обоих режим|обоих вариант|каждом режиме',q):
        return list(MODES)
    return [M0 if only else M1]

def clauses(q):
    # Не разрываем перечисление моделей и два кода одной пары.
    parts=re.split(r'[;?!\n]+|\.\s+|,\s*(?:а|но)\s+|\s+и\s+(?=(?:како|кака|каки|сколько|укажи|назови|есть ли|что |почему|кто |(?:его |ее |их )?(?:точност|внешн|чувствител|специфич|возраст|стоимост|прогноз|время|веса |число обуч|размер обуч|доверительн|морфолог|причин|внутрен|парн\w* auc)))',q)
    result=[]
    for p in parts:
        p=p.strip(' ,.')
        if not p: continue
        # Уточнение формата ответа относится к предыдущему предложению.
        if result and re.match(r'(перечисли|укажи|назови|сравни) (?:всех|оба|обе|все три)',p):
            result[-1]+=' '+p
        else:result.append(p)
    return result

def contradiction(q,topic,db,mode,models,credit=None):
    """Опровергаем только распознанный тезис. Само слово «верно» ошибки не доказывает."""
    def find(p): return re.search(p,q)
    if find(r'\bне\b') and not find(r'не изменил'): return False
    if find(r'как измен|сколько|каков|какая|кто |выше ли|превзошел ли|больше чем|менее|более|примерно|около|не ниже|хотя бы'):return False
    if topic=='metric':
        if find(r'балл класса 0 выше.*(?:то )?пара засчитыва'): return True
        x=find(r'(\d+)\s+(?:разн\w* |уникальн\w* )?пациент')
        if x: return int(x[1])!=len(db.people)
        x=find(r'(\d+)\s+пар\b')
        return bool(x and int(x[1])!=next(iter(db.rows.values()))[1])
    if topic=='weights':
        return any(float(x.replace(',','.'))!=50 for x in re.findall(r'(\d+(?:[.,]\d+)?)\s*%',q))
    if topic=='pair':
        return bool(credit!=1 and find(r'\b(?:верно|правильно)\s+упорядоч'))
    if topic=='compare' and len(models)==2:
        diff=db.score(mode,models[0])-db.score(mode,models[1])
        if find(r'уступил|проиграл|хуже'): return diff>=0
        if find(r'равны|одинаков|ничья'): return diff!=0
        if find(r'превзош|опередил|лучше|выше'):
            x=find(r'на (\d+|два|три|один) балл')
            return diff<=0 or bool(x and diff!=number(x[1]))
        return False
    if len(models)!=1:return False
    m=models[0]
    w,n,t,_=db.rows[mode+'.'+m]
    if topic=='train':
        x=find(r'(\d+)\s+(?:обучающ\w+ )?(?:пациент|чел)')
        return bool(x and int(x[1])!=t)
    if topic=='change':
        d=db.score(M1,m)-db.score(M0,m)
        if find('не изменил'):return d!=0
        if find('потерял|снизил|ухудш|уменьш'):return d>=0
        if find('улучш|вырос|повысил'):return d<=0
    if topic!='score':return False
    x=find(r'auc\s*(?:равн\w*|составил\w*|[=:])?\s*(\d+(?:[.,]\d+)?)\s*(%)?')
    if x:
        s=x[1].replace(',','.')
        places=len(s.split('.')[1]) if '.' in s else 0
        value=w/n*(100 if x[2] else 1)
        return float(s)!=(round(value,places) if places else value)
    x=find(r'(?:потерял\w*|ошиб\w* в)\s+(\d+|одну|две|три)\s+пар')
    if x:return n-w!=number(x[1])
    x=find(r'(?<![.,\d])(\d+)\s*(?:из|/)\s*(\d+)')
    if x:return (int(x[1]),int(x[2]))!=(w,n)
    x=find(r'(?<!из )\b(\d+)\s+балл')
    return bool(x and int(x[1])!=w)

def number(s):
    return int(s) if s.isdigit() else {'один':1,'одну':1,'две':2,'два':2,'три':3}[s]

def validate_coverage(needs,chosen,db):
    """Проверяем каждую требуемую комбинацию темы, режима и модели до печати."""
    for topic,modes,models in needs:
        if topic=='change':
            required=[m+'.change' for m in models]
            if len(models)>1:required.append('gains')
        elif topic=='compare':
            required=[mode+'.summary' for mode in modes]
        elif topic in ('train','score'):
            required=[mode+'.'+m+('.train' if topic=='train' else '') for m in models for mode in modes]
        else:required=[topic]
        for key in required:
            check(key in chosen and key in db.cards and
                  re.search(r'\[(comparison\.csv, строк[аи] |details\.json#/)',db.cards[key]),
                  'Неполный ответ или нет источника для '+key)

def answer(question,tags,db):
    # План для каждой части. Вывод разрешён только по ключам из проверенного хранилища.
    check(tags and all(t in TOPICS for t in tags),'Некорректные темы')
    q=question.lower().replace('ё','е')
    parts=clauses(q)
    if not parts:return [CLARIFY]
    chosen=[]
    needs=[]
    previous=[]
    prior_modes=list(MODES)
    def use(*keys):
        for key in keys:
            check(key in db.cards and '[' in db.cards[key],'Не найден источник '+key)
            if key not in chosen: chosen.append(key)
    def notice(text):
        if text not in chosen:chosen.append(text)
    for part in parts:
        def has(pattern):return bool(re.search(pattern,part))
        names=models_in(part)
        modes=modes_in(part)
        if not names and len(parts)>1 and not has('всех модел|лидир|лидер|все три'):
            names=previous or models_in(q)
        if len(parts)>1 and modes==list(MODES) and not has('обоих|каждом'):
            modes=prior_modes if previous else modes_in(q)
        previous,prior_modes=names,modes
        ids=frozenset(re.findall(r'MSB-\d+',part.upper()))
        external=has(EXT)
        mixed=external and has(r'\bи\b|также|плюс') and has('внутрен|балл|на метастаз|первичн')
        if external:
            notice(EXTERNAL)
            if not mixed:continue
        if has(UNAVAILABLE) and not mixed:
            notice(UNKNOWN if len(parts)>1 else NO_DATA)
            continue
        if has(r'у нее\b|\bон\b|со второй\b|тот же пациент') and not names and not ids:
            notice(CLARIFY)
            continue
        if ids and not has('балл|пару|пары|пара|зач|упорядоч|оценк|результат|score|ранжир|сравни') and 'pair' not in tags:
            notice(NO_DATA)
            continue
        if ids or has(r'этой паре|того пациент|данной паре') or ('pair' in tags and len(parts)==1 and has('балл пациент|этой пар')):
            if len(ids)!=2:
                notice(PAIR_HELP if len(ids)<2 else 'Уточните одну пару для каждого вопроса.')
                continue
            for mode in modes:
                for m in names or MODELS:
                    found=db.pairs.get((mode+'.'+m,ids))
                    if not found:notice(NO_DATA);continue
                    key,credit=found
                    needs.append((key,[],[]))
                    if contradiction(part,'pair',db,mode,[m],credit): notice(f'{MODES[mode]}, {LABEL[m]}. Утверждение о правильном порядке не подтверждается.')
                    use(key)
            continue
        # Явные признаки страхуют от пропуска темы классификатором.
        tasks=[]
        # При конфликте с классификатором явная метрика имеет приоритет.
        if has(r'\bвес|усредн|как.*сформирован|доля.*ансамбл'):tasks.append('weights')
        if has(r'(пациент|человек|чел\.|размер|выборк).*(обуч|тренир)|(?:обуч|тренир).*(пациент|человек|выборк)|обучающ.*набор') and not has('тестов'):tasks.append('train')
        if has(r'правил|засчитыва|тестов.*пациент|пациент.*тестов|пар провер|проверено.*пар|сколько.*пар.*режиме') and not has('упорядоч'):tasks.append('metric')
        if has('изменил|прирост|прибавк|потерял балл|ухудш|улучшил|вырос|снизил|динамик') and not has('auc'):tasks.append('change')
        if not tasks and (len(names)>1 or has('лидир|лидер|больше всего|побед|сравни|лучшая модель|всех трех|кто лучш|кто перв')):tasks.append('compare')
        if not tasks and has('auc') and has('измен|вырос|прирост|сниз'):
            modes=list(MODES)
        if not tasks and has(r'auc|балл|упорядоч|набрал|получил[аи]?\b|потерял|результат|ранжир|\d+\s*(?:из|/)\s*\d+') and (names or len(modes)==1 or has('auc')):tasks.append('score')
        if tasks and 'score' not in tasks and not set(tasks)&{'compare','change'} and has(r'auc|сумм\w* балл|сколько балл'):tasks.append('score')
        if not tasks and len(parts)>1 and 'missing' in tags:
            notice(UNKNOWN)
            continue
        if not tasks:
            tasks=[t for t in tags if t in ('metric','weights','train','compare','score','change')]
        if not tasks:
            if 'external' in tags and len(parts)==1:notice(EXTERNAL)
            elif 'clarify' in tags or has(r'у нее|у него|второй|\bон\b'): notice(CLARIFY)
            else:notice(NO_DATA if len(parts)==1 else UNKNOWN)
            continue
        for topic in tasks:
            if topic in ('weights','metric'):
                if contradiction(part,topic,db,M0,names):notice('Утверждение неверно.')
                key='averaging' if topic=='weights' else 'metric'
                needs.append((key,[],[]))
                use(key)
                continue
            if topic=='change':
                needs.append((topic,modes,names or MODELS))
                if contradiction(part,topic,db,M0,names):notice('Утверждение об изменении результата неверно.')
                for m in names or MODELS:use(m+'.change')
                if len(names)!=1:use('gains')
                continue
            if topic=='score' and not names and len(modes)>1 and not has('auc|все|модел'):
                notice(CLARIFY);continue
            needs.append((topic,modes,names or MODELS))
            for mode in modes:
                if contradiction(part,topic,db,mode,names):
                    notice(MODES[mode]+'. Утверждение неверно.')
                if topic=='compare':
                    use(mode+'.summary')
                else:
                    for m in names or MODELS:
                        use(mode+'.'+m+('.train' if topic=='train' else ''))
    # Отдельный контроль полноты для смешанных запросов и доступности источников.
    if re.search(EXT,q) or 'external' in tags:notice(EXTERNAL)
    if 'missing' in tags and re.search(r'\bи\b|также|плюс|[;?].+\w',q) and not any(k in chosen for k in (EXTERNAL,NO_DATA,UNKNOWN,CLARIFY,PAIR_HELP)):
        notice(UNKNOWN)
    validate_coverage(needs,chosen,db)
    return [db.cards.get(k,k) for k in chosen] or [CLARIFY]

def explain(args,db):
    return answer(args.question,classify(args),db)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('question',nargs='?',default='Сравни TOAD, CHIEF и ансамбль в обоих режимах.')
    cli.add_argument('--results',type=Path,default=BASE)
    cli.add_argument('--model',default=os.getenv('QWEN_MODEL'))
    cli.add_argument('--url',default=os.getenv('QWEN_BASE_URL','http://127.0.0.1:11434/v1'))
    cli.add_argument('--audit',action='store_true',help='Проверить источники без Qwen')
    args=cli.parse_args()
    try:
        db=Evidence(args.results)
        lines=[v for k,v in db.cards.items() if not k.split('.')[-1].isdigit()] if args.audit else explain(args,db)
    except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as e:
        sys.exit(f'Проверенный ответ не получен. {e}')
    print('\n'.join(lines))

if __name__=='__main__':main()
