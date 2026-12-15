"""Определение тем вопроса. В модель не передаются таблицы или коды пациентов."""
import json,re
import qwen_results as v1

TOPICS = dict(
    score='баллы и парная AUC', train='число пациентов обучения',
    metric='правило зачёта, размер теста', weights='веса ансамбля',
    compare='сравнение моделей, лидеры', change='динамика между режимами',
    pair='баллы или зачёт конкретной пары', external='внешняя проверка',
    missing='другая тема, данных нет', clarify='непонятно, о чём спрашивают')
PROMPT = ('Выдели темы всех частей вопроса про TOAD, CHIEF и ансамбль. '
          'Даже у неверных утверждений укажи тему. Не проверяй числа. '
          'Для смешанного запроса перечисли и доступные, и недоступные темы. '
          'Ответ только JSON-массив ключей. '+json.dumps(TOPICS,ensure_ascii=False))

def classify(args):
    url=args.url.rstrip('/')
    available=[r['id'] for r in v1.request_json(url+'/models')['data']]
    matches=[m for m in available if re.search('qwen.*27b',m,re.I) and (not args.model or args.model==m)]
    v1.check(len(matches)==1,'Укажите доступную модель Qwen-27B через --model')
    question=re.sub(r'MSB-\d+', 'ID', args.question,flags=re.I)
    messages=[dict(role='system',content=PROMPT),dict(role='user',content=question)]
    body=dict(model=matches[0],stream=False,messages=messages)
    if url in ('http://127.0.0.1:11434/v1','http://localhost:11434/v1'):
        schema=dict(type='array',minItems=1,maxItems=len(TOPICS),items=dict(type='string',enum=list(TOPICS)))
        reply=v1.request_json(url[:-3]+'/api/chat',dict(body,think=False,format=schema,options={'temperature':0}))
        raw=reply['message']['content']
    else:
        reply=v1.request_json(url+'/chat/completions',dict(body,temperature=0))
        raw=reply['choices'][0]['message']['content']
    tags=json.loads(raw)
    v1.check(isinstance(tags,list) and 0<len(tags)<=len(TOPICS) and
             all(isinstance(t,str) and t in TOPICS for t in tags),'Недопустимый ответ классификатора')
    return tags
