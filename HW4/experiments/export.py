# %%
def canonical(v):
    # Bool is separate from numbers. The scorer treats 1 and 1.0 as equal.
    if isinstance(v,bool): return ("bool",v)
    if isinstance(v,list): return tuple(map(canonical,v))
    if isinstance(v,dict): return ("dict",tuple((k,canonical(v[k])) for k in sorted(v)))
    return v

def combine(rows,*runs):
    chosen, conflicts, failed = {}, [], []
    for r in rows:
        key = r["task_id"]
        options = [run[key]["outputs"] for run in runs if key in run and run[key]["outputs"]]
        if not options:
            failed.append(key)
            chosen[key] = []
            continue
        votes = Counter(map(canonical,options))
        if len(votes)>1: conflicts.append(key)
        chosen[key] = max(options,key=lambda v:votes[canonical(v)])
    print("Conflicts",len(conflicts),"unresolved execution failures",len(failed))
    return chosen,conflicts,failed

def publish(predictions,filename="submission.csv"):
    path = Path(filename)
    tmp = path.with_suffix(".csv.tmp")
    assert set(predictions)==set(ids)
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task_id","outputs"])
        for key in ids:
            vals = predictions[key]
            assert isinstance(vals,list) and len(vals)==len(lookup[key]["inputs"]),key
            writer.writerow([key,json.dumps(vals,allow_nan=False,ensure_ascii=True)])
    with tmp.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["task_id"] for r in rows]==ids
    assert all(canonical(json.loads(r["outputs"]))==canonical(predictions[r["task_id"]]) for r in rows)
    tmp.replace(path)
    print(path,len(rows),"tasks",sum(len(v) for v in predictions.values()),"calls")
