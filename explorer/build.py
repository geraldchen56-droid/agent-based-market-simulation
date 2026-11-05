import json, os
"""Fill explorer/template.html with explorer/sweep.json and the real S&P moments."""
import subprocess
from pathlib import Path
S = str(Path(__file__).resolve().parent)
R = str(Path(__file__).resolve().parents[1])
d = json.load(open(f"{S}/sweep.json"))
real = json.load(open(f"{R}/results/real_moments.json"))
T = ["volatility", "excess_kurtosis", "ac_r_1", "ac_abs_1", "ac_abs_5", "ac_abs_10", "ac_abs_20"]

def obj(c):
    m = c["m"]
    if any(m[k] is None for k in T):
        return 1e9
    o = sum(((m[k] - real["moments"][k]) / real["se"][k]) ** 2 for k in T)
    u = m["undefined_mid_fraction"]
    if u > 0.02:
        o += 1000 * ((u - 0.02) / 0.02) ** 2
    return o

best = min(d["cells"], key=obj)
print("best", best["gf"], best["gc"], best["lm"], best["sn"], round(obj(best), 1),
      {k: best["m"][k] for k in T + ["undefined_mid_fraction"]})
html = open(f"{S}/template.html").read()
html = (html.replace("__DATA__", json.dumps(d, separators=(",", ":")))
            .replace("__REAL__", json.dumps({"moments": real["moments"], "se": real["se"]}))
            .replace("__BEST__", f'{best["gf"]},{best["gc"]},{best["lm"]},{best["sn"]}')
            .replace("__COMMIT__", subprocess.check_output(["git", "-C", R, "rev-parse", "--short", "HEAD"], text=True).strip()))
open(f"{S}/index.html", "w").write(html)
print("bytes", len(html))
