exec(open("experiments/solver.py").read())
exec(open("experiments/main_run.py").read().split("large_zero =")[0])
primary = json.loads((CACHE/"primary.json").read_text())
for r in test:
    item=primary[r["task_id"]]
    if not item["outputs"]: item["outputs"]=collect_outputs(r,item["source"])
(CACHE/"primary_checked.json").write_text(json.dumps(primary))
exec(open("experiments/export.py").read())
exec(open("experiments/final_run.py").read())
