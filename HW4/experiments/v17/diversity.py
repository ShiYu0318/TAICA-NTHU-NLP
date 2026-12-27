"""Diversify the three approved checkpoints using direct generation and test-first prompting.
Original experiment implemented by Codex, using Claude's V12 execution library.
"""
from pipeline import *
from copy import deepcopy
def messages17(r,style):
    desc,sig=split_prompt(r)
    if style=='doc':
        def header(x):
            d,s=split_prompt(x)
            return f"# {d}\n{s}\n"
        examples="".join("# "+split_prompt(e)[0]+"\n"+e["code"].strip()+"\n"+e["test_list"][0]+"\n\n" for e in reversed(neighbours(r,4)))
        return dict(raw=examples+header(r).rstrip(),stop=['\nassert','\n# ','\n\n\n','```'])
    if style=='assert':
        sysmsg="Solve the programming exercise as its author intended. Infer the simplest appropriate Python output type. Write a representative unit test as an assert first. Then implement the general function. Finish with the complete function inside a single fenced Python block. Do not hardcode any values."
        context=[]
        for e in reversed(neighbours(r,3)):
            context.extend([dict(role="user",content=e['prompt'].strip()),dict(role="assistant",content=e['test_list'][0]+"\n```python\n"+e['code'].strip()+"\n```")])
        user=r['prompt'].strip()+"\nArgument examples for input type and shape:\n"+shown(r)
        return dict(messages=[dict(role='system',content=sysmsg),*context,dict(role='user',content=user)])
    if style=='short':
        sysmsg="You are a competitive Python programmer. Write concise, idiomatic Python using the standard library. Match the original specification, including exact return type, order, and formatting. Output only the code in one fenced Python block, no examples or tests."
        return dict(messages=[dict(role="system",content=sysmsg),dict(role="user",content=r['prompt'].strip()+"\nExample call signatures:\n"+shown(r))])
    if style=='reference':
        s=''
        for e in reversed(neighbours(r,5)):
            s+='Problem: '+split_prompt(e)[0]+'\nSolution:\n'+e['code'].strip()+'\n\n'
        return dict(raw=s+'Problem: '+desc+'\nSolution:\n'+sig,stop=['\nProblem:','\nassert','\n\n\n','```'])
    raise KeyError(style)

def draw17(rows,stages,mode,ckpt,styles,n):
    jobs=[dict(messages17(r,s),n=n,seed=901+a) for a,s in enumerate(styles) for r in rows]
    results=run_worker("direct17_"+mode,jobs,model=ckpt,vision=(ckpt==QWEN),mode="sample",temp=.65,template=dict(enable_thinking=False),max_tokens=560,length=4608,limit_hours=2.7)["texts"]
    assert len(results)==len(jobs)
    for a,style in enumerate(styles):
        subset=results[len(rows)*a:len(rows)*(a+1)]
        sources=[];tasks=[]
        for r,ts in zip(rows,subset,strict=True):
            for t in ts:
                fmt="file" if style in ("doc","reference") else "chat3"
                sources.append(program(r,fmt,t));tasks.append(r)
        k=mode+'_'+style
        add_programs(stages,k,tasks,sources)
        log('Stage',k,'labelled sample score',round(float(np.mean([x["ok"] for rr in labelled for x in stages[k][rr['task_id']]])),3))

def decisions(stages):
    w={name:log_odds(name,stages) for name in stages}
    out={}
    for r in labelled+test:
        k=r['task_id']
        totals=Counter();rep={};families={}
        for key,table in stages.items():
            fam=key.split('_')[0]
            for item in table[k]:
                if not item['outputs']:continue
                sig=signature(item['outputs'])
                rep.setdefault(sig,item)
                totals[sig]+=w[key]/len(table[k])
                families.setdefault(sig,Counter())[fam]+=w[key]/len(table[k])
        out[k]=[dict(rep[s],fast=value/sum(w.values()),families=dict(families[s])) for s,value in totals.most_common(6)]
    return out

def merge17(old,extra):
    by={signature(o['outputs']):dict(o,fast=0.) for o in old}
    for o in extra:
        item=by.setdefault(signature(o['outputs']),dict(o,share=0.,judge=0.,lik_coder=-1.))
        item['fast']=o['fast']
    return sorted(by.values(),key=lambda o:o['share']+o['fast']+.35*o['judge'],reverse=True)[:6]

def driver(seedfile,hours=10.3,restore=False):
    initial={r['task_id']:r['options'] for r in json.loads(Path(seedfile).read_text())}
    stages={}
    elapsed=lambda:(time.time()-START)/3600
    def enough(name,h):return (CACHE/(name+'.json')).exists() or (not restore and elapsed()+h<hours)
    for name,model,styles,n in [('nine',QWEN,['assert','short'],4),('eight',QWEN3,['short','assert'],4),('code',CODER,['doc','reference','assert'],5)]:
        if not enough('direct17_'+name,2.8):continue
        try:draw17(labelled+test,stages,name,model,styles,n)
        except Exception as e:
            if restore:raise
            log('Failed generation',name,str(e)[:250]); continue
        d=decisions(stages)
        log('Fast vote on labelled',sum(bool(t:=d[r['task_id']]) and t[0]['ok'] for r in labelled))
    assert stages
    extra=decisions(stages)
    (CACHE/'direct17_candidates.json').write_text(json.dumps(extra))
    pool=[(r,merge17(initial[r['task_id']],extra[r['task_id']])) for r in labelled+test if r['task_id'] in initial]
    def save():
        known=[t for r,t in pool if r['task_id'] in gold]
        log('Coverage',sum(any(o['ok'] for o in t) for t in known),'of',len(known))
        (CACHE/'direct17_cases.json').write_text(json.dumps([dict(task_id=r['task_id'],options=t) for r,t in pool]))
    save()
    if enough('v12_likelihood_direct17',1.):
        try:add_likelihood(pool,'direct17',CODER)
        except Exception as e:
            if restore:raise
            log('LL failure',str(e)[:240])
        save()
    for seed in (51,52,53,54):
        if not enough('v12_wording_'+str(seed),2.1):break
        try:picks=ask_judge(pool,'wording',seed)
        except Exception as e:
            if restore:raise
            log('judge failure',str(e)[:200]);break
        for (_,opts),chosen in zip(pool,picks,strict=True):
            for i,o in enumerate(opts):
                o['count17']=o.get('count17',0)+int(i==chosen)
                o['judge17']=o['count17']/(seed-50)
        save()
