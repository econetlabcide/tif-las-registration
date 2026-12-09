#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Which transformation model would the model selection rule choose for other tolerance factors tau?

The pipeline prints, for every run, the validation RMSE of the four global models. The rule is: the simplest model whose
RMSE is not larger than tau times the lowest RMSE (translation < rigid < similarity < affine). This script reads those
lines from existing logs (no pipeline run is needed) and reports the model chosen for several values of tau.

Usage (cmd, one line; folders are searched recursively for log.txt)
  python scripts\\tau_from_logs.py "<results\\sweeps\\pre\\fine_gsd\\gsd0.09\\log.txt>" "<results\\sweeps\\recov>" --taus 1,1.05,1.1,1.25,1.5
"""
import argparse
import os
import re

ORDER = ["traslacion", "rigido", "similitud", "afin"]
LINE = re.compile(r"^\s*(traslacion|rigido|similitud|afin)\s+(\d)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+"
                  r"(-?[\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)


def read_models(path):
    """{model: validation RMSE (m)} of the FIRST model table of the log (the one before the CPD comparison)."""
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    out = {}
    for m in LINE.finditer(txt):
        out.setdefault(m.group(1), float(m.group(7)))
    return out


def choose(rmse, tau):
    models = [k for k in ORDER if k in rmse]
    best = min(rmse[k] for k in models)
    for k in models:
        if rmse[k] <= best * tau:
            return k
    return min(models, key=lambda k: rmse[k])


def find_logs(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                if "log.txt" in files:
                    yield os.path.join(root, "log.txt")
        elif os.path.isfile(p):
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="log files or folders")
    ap.add_argument("--taus", default="1,1.05,1.1,1.25,1.5")
    a = ap.parse_args(argv)
    taus = [float(t) for t in a.taus.split(",")]
    print("log;" + ";".join(f"rmse_{k}" for k in ORDER) + ";" + ";".join(f"tau{t:g}" for t in taus))
    for path in sorted(find_logs(a.paths)):
        rmse = read_models(path)
        if not rmse:
            continue
        print(path + ";" + ";".join(f"{rmse[k]:.4f}" if k in rmse else "" for k in ORDER) + ";"
              + ";".join(choose(rmse, t) for t in taus))


if __name__ == "__main__":
    main()
