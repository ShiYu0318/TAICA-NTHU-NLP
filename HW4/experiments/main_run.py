# %%
def run_dev(name,**settings):
    sources = generate(dev,**settings)
    passed = [passes(r,s) for r,s in zip(dev,sources,strict=True)]
    (CACHE/(name+".json")).write_text(json.dumps(dict(passed=passed,sources=sources)))
    print(name,sum(passed),len(dev),flush=True)
    return passed

def run_test(name,rows,**settings):
    sources = generate(rows,**settings)
    results = {}
    for row,src in zip(rows,sources,strict=True):
        outputs = collect_outputs(row,src)
        results[row['task_id']] = dict(source=src,outputs=outputs)
    (CACHE/(name+".json")).write_text(json.dumps(results,indent=2))
    print(name,len(rows),"failed",sum(not v["outputs"] for v in results.values()),flush=True)
    return results

large_zero = run_dev("large_zero")
primary = run_test("primary",test)
