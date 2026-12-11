"""Supplementary check reported in the note to Table 2 of the preprint: the permutation (shuffle)
p-value for the main masked 2000-2026 test with 3,000 permutations under three further seeds."""
import numpy as np
src = open("analysis_main.py").read().split("\n")
exec("\n".join(src[:src.index(next(l for l in src if l.startswith("A0, A1, B1")))]))
m = mask_covid(monthly(sl(dP, "2000-01-01", "2026-09-30").dropna())); obs = band_stat(m.values)[0]
for seed in (11, 12, 13):
    rng = np.random.default_rng(seed)
    nl = null_shuffle(dP, "2000-01-01", "2026-09-30", True, n=3000)
    print(f"seed {seed}: observed S = {obs:.3f}, p = {pval(nl, obs):.4f}")
