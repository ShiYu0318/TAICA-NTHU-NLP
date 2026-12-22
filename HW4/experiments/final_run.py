# A failing candidate provides a counterexample without revealing expected outputs.
def debug_request(row,src):
    payload = json.dumps([src,row["entry_point"],row["inputs"]])
    result = run_in_sandbox(["-c",ANSWER_RUNNER,payload],deadline_s=2.0,
                            fuel=1_000_000_000,memory_bytes=256*1024**2,output_bytes=512*1024)
    err = result.stderr
    if isinstance(err,bytes): err = err.decode(errors="replace")
    problem = row["prompt"]+"\nAn earlier solution failed:\n"+src[:1600]+"\nDiagnostic:\n"+str(err or result.trapped or 'No valid output')[-420:]
    return dict(row,prompt=problem+"\nRewrite the whole function from scratch. Use a short, direct algorithm. Avoid comments. Handle all shown edge cases.")

def repair(rows,initial):
    attempts = [initial]
    predictions,_,failures = combine(rows,initial)
    for j,temp in enumerate([0.,.45,.7,.25]):
        if not failures: break
        failed = [debug_request(lookup[k],attempts[-1][k]["source"]) for k in failures]
        attempt = run_test("repair"+str(j),failed,temp=temp,seed=400+j,batch=4,
                           hint="Prefer elementary Python, exact integer arithmetic and simple iteration. Check zero lengths and nested data.")
        attempts.append(attempt)
        predictions,_,failures = combine(rows,*attempts)
    return {r['task_id']:next((a[r['task_id']] for a in attempts if r['task_id'] in a and a[r['task_id']]['outputs']),initial[r['task_id']]) for r in rows}

baseline = repair(test,primary)
(CACHE/"baseline.json").write_text(json.dumps(baseline))
predictions, conflicts, failures = combine(test,baseline)
publish(predictions)
