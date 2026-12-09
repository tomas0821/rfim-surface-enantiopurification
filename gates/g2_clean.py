"""Gate G2: clean-model re-baseline (plan §4).

Parts (one task = one independent run; results stream to results/g2.jsonl, one line per task; re-running skips
finished tasks):
  onsager : <|m|> and E per spin at L = 128 vs the exact m0(T) and u(T)          (cold start)
  binder  : Binder cumulant U4(T) at L = 16, 32, 64 around T_c                    (hot start)
  ees     : ee_s(ee_g) at L = 100 (the Entropy 2022 lattice) and L = 128, for three readings of Dutta & Gellman's
            Hamiltonian (Entropy 24, 565 (2022), Eq. 4), and a T/J scan under the project convention:
              A  project convention: J = DDE/2, h = T artanh(ee_g)           -> T/J = 3.31 at 460 K, DDE = 2.31 kJ/mol
              C  J = DDE/2 but h = RT ln(P_D/P_L) = 2 T artanh(ee_g)          (Eq. 6's J with Eq. 4's field)
              B  Eq. 4 read literally: J = DDE, h = 2 T artanh(ee_g)          -> T/J = 1.656
Usage: python3 g2_clean.py [part ...]   (default: all)
"""
import json
import os
import zlib
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import numpy as np  # noqa: E402
from mc_square import Model, run  # noqa: E402

OUT = os.path.join(HERE, "results", "g2.jsonl")
BASE_SEED = 20261207

# Fig. 2A of Entropy 2022, extracted from the PDF's vector markers (axis calibration residual < 0.015 pt)
EEG_EXPT = [-0.3558, -0.1625, 0.0519, 0.1386, 0.2191, 0.3447, 0.6237, 0.6320]
TJ_PAPER = 3.31            # k_B T / J at 460 K with J = DDE/2 = 1.155 kJ/mol
TJ_SCAN = [2.30, 2.40, 2.50, 2.60, 2.70, 2.80, 2.90, 3.00, 3.10, 3.20, 3.31, 3.45]


def tasks():
    t = []
    for T in (1.0, 1.5, 1.8, 2.0, 2.1, 2.2, 2.25, 2.5, 3.31):
        for k in range(4):
            t.append(dict(part="onsager", L=128, T=T, seed=k, n_eq=4000, n_meas=20000, every=2, start="up"))
    for L, nmeas in ((64, 300000), (32, 200000), (16, 200000)):
        for T in (2.22, 2.24, 2.26, 2.27, 2.28, 2.30, 2.32):
            for k in range(6):
                t.append(dict(part="binder", L=L, T=T, seed=k, n_eq=20000, n_meas=nmeas, every=2, start="hot"))
    for conv, TJ in (("A", TJ_PAPER), ("C", TJ_PAPER), ("B", 3.31 / 2.0)):
        for eeg in EEG_EXPT + [0.0]:
            for k in range(8):
                t.append(dict(part="ees", conv=conv, L=100, T=TJ, eeg=eeg, seed=k, n_eq=3000, n_meas=20000, every=1))
    for eeg in EEG_EXPT:  # finite-size check of the headline convention
        for k in range(4):
            t.append(dict(part="ees", conv="A", L=128, T=TJ_PAPER, eeg=eeg, seed=k, n_eq=3000, n_meas=20000, every=1))
    for TJ in TJ_SCAN:
        if TJ == TJ_PAPER:
            continue
        for eeg in EEG_EXPT:
            for k in range(4):
                t.append(dict(part="ees", conv="A", L=100, T=TJ, eeg=eeg, seed=k, n_eq=3000, n_meas=20000, every=1))
    for i, d in enumerate(t):
        d["id"] = f'{d["part"]}|{d["L"]}|{d["T"]}|{d["seed"]}|{d.get("conv", "")}|{d.get("eeg", "")}'
    return t


def field(conv, T, eeg):
    if conv == "A":
        return T * np.arctanh(eeg)
    return 2.0 * T * np.arctanh(eeg)  # B and C


def work(d):
    ss = np.random.SeedSequence(BASE_SEED, spawn_key=(zlib.crc32(d["id"].encode()),))
    rng = np.random.default_rng(ss)
    t0 = time.time()
    if d["part"] == "ees":
        h = field(d["conv"], d["T"], d["eeg"])
        M = Model(d["L"], J=1.0, h=h)
        start = "up" if h > 0 else ("down" if h < 0 else "hot")
        r = run(M, d["T"], d["n_eq"], d["n_meas"], rng, start=start, every=d["every"])
    else:
        M = Model(d["L"], J=1.0)
        r = run(M, d["T"], d["n_eq"], d["n_meas"], rng, start=d["start"], every=d["every"])
    r.pop("final")
    out = dict(d)
    out.update({k: float(v) for k, v in r.items()})
    out["wall_s"] = time.time() - t0
    return out


def main(parts):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [d for d in tasks() if d["part"] in parts and d["id"] not in done]
    # longest first for load balance
    todo.sort(key=lambda d: -(d["L"] ** 2) * (d["n_eq"] + d["n_meas"]))
    print(f"{len(todo)} tasks to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with Pool(12) as pool, open(OUT, "a") as f:
        for i, r in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["onsager", "binder", "ees"])
