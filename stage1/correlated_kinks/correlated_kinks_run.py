"""Production run for R2.4: T = 0 breakup field of kink lines with correlated signs (models of correlated_kinks_pilot.py).
ell = 20, W = 8, q = 0.8; indep / alt / stack4 / stack4alt; L = 128, 256, 512 with 1000 / 1000 / 300 realizations.
One jsonl line per realization, resumable. Same seeds as the pilot, so its realizations are a subset.
Run: nice -n 10 ~/.venvs/rfim/bin/python correlated_kinks_run.py WORKERS   (append 'test' for a short timing test)"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from correlated_kinks_pilot import one
MODELS = ("indep", "alt", "stack4", "stack4alt")
SIZES = {128: 1000, 256: 1000, 512: 300}
if __name__ == "__main__":
    test = "test" in sys.argv
    if test: SIZES = {128: 200, 512: 2}
    path = os.path.join(HERE, "correlated_kinks_test.jsonl" if test else "correlated_kinks_run.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            try: d = json.loads(l); done.add((d["model"], d["L"], d["k"]))
            except ValueError: pass
    todo = [(m, L, 20, k) for L in SIZES for k in range(SIZES[L]) for m in MODELS if (m, L, k) not in done]
    t0 = time.time(); print(len(done), "done,", len(todo), "to do", flush=True)
    with open(path, "a") as f, ProcessPoolExecutor(int(sys.argv[1])) as ex:
        futs = {ex.submit(one, a): a for a in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            m, L, ell, k = futs[fu]; _, _, _, lam, net, cpu = fu.result()
            f.write(json.dumps(dict(model=m, L=L, ell=ell, k=k, h=lam, net=net, cpu=cpu)) + "\n"); f.flush()
            if i % 200 == 0: print(i, f"{time.time()-t0:.0f} s", flush=True)
    print(f"FINISHED {time.time()-t0:.0f} s", flush=True)
