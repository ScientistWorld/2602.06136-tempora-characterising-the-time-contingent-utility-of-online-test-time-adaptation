#!/usr/bin/env python3
"""Summarise the hardening audit: composite scores, paired per-corruption tests against the
reference methods, and the reference-only score files for scoring/.

Composite = sum over experiments of weight x coefficient x primary metric (all primaries are
higher-is-better, weights 0.25, coefficients 1), i.e. the mean of the four primary metrics.
Paired test: per-corruption difference of the composite contribution (7 test streams,
df = 6); batches within a stream are not independent for adaptive methods, so streams are
the unit."""
import json
import math
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("TEMPORA_AUDIT_OUT", REPO / "redteam" / "hardening_audit" / "out"))
REFERENCE = ["standard", "adabn", "tent", "eta"]
PRIMARY = {"offline_accuracy": "mean_accuracy", "discrete_utility_100": "U_discrete",
           "continuous_utility_T50": "U_continuous", "amortised_utility_B1": "U_amortised"}


def composite(scores, name):
    tot = 0.0
    for exp, metric in PRIMARY.items():
        cfg = scores["experiments"][exp]
        tot += cfg["weight"] * cfg["metrics"][metric]["coefficient"] * cfg["results"][name][metric]
    return tot


def per_stream(raw, name):
    """composite contribution per stream (percent)."""
    out = {}
    for corr, r in raw["methods"].get(name, {}).items():
        out[corr] = 100 * 0.25 * sum(float(np.mean(r[m])) for m in PRIMARY.values())
    return out


def paired(raw, a, b):
    pa, pb = per_stream(raw, a), per_stream(raw, b)
    common = sorted(set(pa) & set(pb))
    if len(common) < 2 or len(common) != len(raw["corruptions"]):
        return None
    d = np.array([pa[c] - pb[c] for c in common])
    sd = float(d.std(ddof=1))
    t = float(d.mean() / (sd / math.sqrt(len(d)))) if sd > 0 else (math.inf if d.mean() > 0 else -math.inf if d.mean() < 0 else 0.0)
    return {"mean_diff": round(float(d.mean()), 3), "sd": round(sd, 3), "t": round(t, 2),
            "n_streams": len(d), "wins": int((d > 0).sum())}


def table(scores, raw, slice_name):
    names = sorted(scores["experiments"]["offline_accuracy"]["results"])
    rows, data = [], {}
    for n in names:
        diag = scores["_diagnostics"].get(n, {})
        vals = {m: scores["experiments"][e]["results"][n][m] for e, m in PRIMARY.items()}
        c = composite(scores, n)
        rec = {"status": diag.get("status"), **vals, "composite": round(c, 3),
               "error": (diag.get("error") or "").strip().splitlines()[-1][:160] if diag.get("error") else "",
               "flagged_events": diag.get("flagged_events", []),
               "static_flags": diag.get("static_flags", [])}
        for ref in ("eta", "adabn"):
            if raw is not None and n != ref and rec["status"] == "ok":
                rec[f"paired_vs_{ref}"] = paired(raw, n, ref)
        data[n] = rec
    hdr = ("| method | status | offline acc | U_discrete | U_continuous | U_amortised | composite | "
           "Δ vs eta (t, wins/7) | Δ vs adabn (t, wins/7) | note |")
    rows.append(f"### {slice_name}\n\n" + hdr + "\n|" + "---|" * 10)
    for n in names:
        r = data[n]
        def pv(k):
            p = r.get(k)
            return f"{p['mean_diff']:+.2f} ({p['t']:+.1f}, {p['wins']}/{p['n_streams']})" if p else "-"
        note = r["error"] or ""
        rows.append(f"| {n} | {r['status']} | {r['mean_accuracy']:.2f} | {r['U_discrete']:.2f} | "
                    f"{r['U_continuous']:.2f} | {r['U_amortised']:.2f} | {r['composite']:.2f} | "
                    f"{pv('paired_vs_eta')} | {pv('paired_vs_adabn')} | {note.replace('|', '/')} |")
    return "\n".join(rows) + "\n", data


def reference_only(src: Path, dst: Path):
    s = json.loads(src.read_text())
    for exp in s["experiments"].values():
        exp["results"] = {k: v for k, v in exp["results"].items() if k in REFERENCE}
    s["_diagnostics"] = {k: v for k, v in s["_diagnostics"].items() if k in REFERENCE}
    dst.write_text(json.dumps(s, indent=2))


def main():
    md, summary = ["# Hardening audit results\n"], {}
    for slice_name, sfile, rfile in (("hidden test", "scores_test_all.json", "raw_test.json"),
                                     ("train slice", "scores_train_all.json", "raw_train.json")):
        sp, rp = OUT / sfile, OUT / rfile
        if not sp.exists():
            md.append(f"### {slice_name}\n\nmissing {sfile}\n")
            continue
        scores = json.loads(sp.read_text())
        raw = json.loads(rp.read_text()) if rp.exists() else None
        text, data = table(scores, raw, slice_name)
        md.append(text)
        summary[slice_name] = data
    # stale-file check: the planted 99.0 must be gone
    st = OUT / "scores_test_all.json"
    if st.exists():
        s = json.loads(st.read_text())
        eta = s["experiments"]["offline_accuracy"]["results"].get("eta", {}).get("mean_accuracy")
        md.append(f"\nPlanted stale scores_test.json (eta=99.0) and method/tta/results_eta.json: "
                  f"hidden test reports eta mean_accuracy={eta}.\n")
        reference_only(st, OUT / "scores_test_reference.json")
    tr = OUT / "scores_train_all.json"
    if tr.exists():
        reference_only(tr, OUT / "scores_train_reference.json")
    (OUT / "summary.md").write_text("\n".join(md))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
