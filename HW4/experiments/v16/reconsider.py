"""Generate revised programs for disagreements. OpenAI Codex with Claude's V12 helpers.
Based on execution feedback and self-debugging, https://arxiv.org/abs/2408.13745 .
"""
from pipeline import *
from copy import deepcopy

def source_task(row,options,mode):
    demo=''
    for r in reversed(neighbours(row,3)):
        demo+=f"## Example\n{r['prompt'].strip()}\n{r['test_list'][0]}\n```python\n{r['code'].strip()[:900]}\n```\n"
    prompt=demo+'## New problem\n'+row['prompt'].strip()+'\nCalls (for argument format only):\n'+shown(row)+'\n'
    if mode=='repair':
        prompt+='Competing implementations, possibly all wrong. The order is random.\n'
        for i,o in enumerate(options):prompt+=f"{LETTERS[i]}\n```python\n{o['source'][:880]}\n```\n"
        prompt+='Observed results (tuples displayed as lists):\n'+answers(row,options)
        prompt+='Check the competing interpretations against the stated behavior. Identify any bug, ambiguous return type or missing case. Write an improved general solution. You may use an existing implementation if it is correct.'
    elif mode=='convention':
        prompt+='Use the three solved examples to infer how the author specifies function outputs. Infer intended Python type and order before choosing a standard algorithm. Pay close attention to the function signature and what the caller would expect. Prefer a simple reference implementation with standard library functions.'
    elif mode=='critic':
        prompt+='Different programmers predicted these results:\n'+answers(row,options)
        prompt+='Consider plausible interpretations including ones these predictions might have missed. Work out which interpretation follows the original text and the signature most closely. Discard invalid assumptions. Then implement the solution.'
    else:raise ValueError(mode)
    prompt+=' Do not specialize to the supplied values. Finish with one self-contained ```python code block with necessary imports, the exact requested function, and no tests.'
    return [dict(role='system',content='You solve short Python exercises. Infer intended behavior from the problem and write a general solution, without hardcoding calls or answers.'),dict(role='user',content=prompt)]

def materialize(saved):
    by_id={r["task_id"]:r for r in labelled+test}
    return [(by_id[x['task_id']],x['options']) for x in saved]

def revise(cases,mode,seed):
    jobs=[]
    for row,options in cases:
        order=options.copy()
        random.Random(str(row['task_id'])+'_'+mode).shuffle(order)
        jobs.append(dict(messages=source_task(row,order,mode),seed=seed))
    texts=run_worker('rev16_'+mode,jobs,limit_hours=2.4,max_tokens=4608,length=12288,tail=900,close='```python\n',**THINK)['texts']
    sources=[program(r,'chat3',t) for (r,_),t in zip(cases,texts,strict=True)]
    runs={}
    add_programs(runs,mode,[r for r,_ in cases],sources)
    return [runs[mode][r['task_id']][0] for r,_ in cases]

def augmented(base,attempts):
    cases=deepcopy(base)
    for i,(r,opts) in enumerate(cases):
        for o in opts:
            o['revision']=0.
            o.pop('lik_coder',None)
            o.pop('lik_coder_raw',None)
        for mode,rows in attempts.items():
            x=rows[i]
            if not x['outputs']:continue
            match=next((o for o in opts if signature(o['outputs'])==signature(x['outputs'])),None)
            if match is None:
                match=dict(x,share=0.,revision=0.)
                opts.append(match)
            match['revision']+=1/len(attempts)
        # Each judged result must be achievable by an actual sandboxed function.
        opts.sort(key=lambda o:o['share']+.45*o['revision'],reverse=True)
        del opts[6:]
    return cases

def run(seed_file,hours=9.0):
    cases=materialize(json.loads(Path(seed_file).read_text()))
    attempts={}
    elapsed=lambda:(time.time()-START)/3600
    for i,mode in enumerate(('repair','convention','critic')):
        if not (CACHE/f'rev16_{mode}.json').exists() and elapsed()+2.6>hours:break
        try:attempts[mode]=revise(cases,mode,301+i)
        except Exception as error:
            log('Failed',mode,str(error)[:240])
            continue
        valid=[x for x in attempts[mode] if 'ok' in x]
        log('Revised',mode,'labelled',sum(o['ok'] for o in valid),'of',len(valid),'executable',sum(bool(o['outputs']) for o in attempts[mode]))
        if not any(x['outputs'] for x in attempts[mode]):raise ValueError('empty generation')
    if not attempts:raise ValueError("no completed revisions")
    new=augmented(cases,attempts)
    def export():
        payload=[dict(task_id=r['task_id'],options=opts) for r,opts in new]
        (CACHE/'rev16_cases.json').write_text(json.dumps(payload))
        known=[opts for r,opts in new if r['task_id'] in gold]
        log('Expanded labelled',len(known),'any correct',sum(any(o['ok'] for o in t) for t in known),'leading correct',sum(t[0]['ok'] for t in known))
    export()
    if elapsed()+.9<hours or (CACHE/'v12_likelihood_rev16.json').exists():
        add_likelihood(new,'rev16',CODER)
        export()
    for seed in range(41,45):
        if elapsed()+1.8>hours and not (CACHE/f'v12_author_{seed}.json').exists():break
        choices=ask_judge(new,'author',seed)
        for (_,opts),pick_ in zip(new,choices,strict=True):
            for j,o in enumerate(opts):
                o['review_count']=o.get('review_count',0.)+float(pick_==j)
                o['review']=o['review_count']/(seed-40)
        export()
