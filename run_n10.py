#!/usr/bin/env python3
"""Run the N=10 diverse mature-region donor-verified clash relaxation pilot in parallel on k3 CPU."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/alphafill-relax")
import relax_pocket as rp  # noqa: E402

TARGETS = [
    ("ABL1",  "P00519", "H",  "0LI", "3IK3", "/root/alphafold-lab/workspaces/abl1_imatinib/data/alphafill_P00519.cif"),
    ("F2",    "P00734", "Y",  "SVR", "2H9T", "/root/alphafold-lab/audit50/cache/alphafill_P00734.cif"),
    ("FGFR1", "P11362", "J",  "0LI", "4V01", "/root/alphafold-lab/audit50/cache/alphafill_P11362.cif"),
    ("RET",   "P07949", "P",  "0LI", "4V01", "/root/alphafold-lab/audit50/cache/alphafill_P07949.cif"),
    ("JAK1",  "P23458", "T",  "1M3", "5HEZ", "/root/alphafold-lab/audit50/cache/alphafill_P23458.cif"),
    ("JAK2",  "O60674", "F",  "1M3", "5HEZ", "/root/alphafold-lab/audit50/cache/alphafill_O60674.cif"),
    ("AR",    "P10275", "AS", "486", "5UC1", "/root/alphafold-lab/audit50/cache/alphafill_P10275.cif"),
    ("NR3C1", "P04150", "U",  "486", "5UC1", "/root/alphafold-lab/audit50/cache/alphafill_P04150.cif"),
    ("CHEK1", "O14757", "H",  "4K4", "5OQ5", "/root/alphafold-lab/audit50/cache/alphafill_O14757.cif"),
    ("ABL1",  "P00519", "C",  "STI", "1IEP", "/root/alphafold-lab/workspaces/abl1_imatinib/data/alphafill_P00519.cif"),
]


def _find_donor(pdb_id: str) -> Path | None:
    hits = sorted(Path("/root/alphafold-lab/donor_verify/pdb_cache").glob(f"*{pdb_id.upper()}*.cif"))
    if hits:
        return hits[0]
    hits = sorted(Path("/root/alphafold-lab").rglob(f"*{pdb_id.lower()}*"))
    return hits[0] if hits else None


def _run_one(item: tuple[str, str, str, str, str, str]) -> dict:
    gene, uni, asym, comp, donor_id, cif_s = item
    donor_p = _find_donor(donor_id)
    out_dir = Path("/root/alphafill-relax/runs/n10")
    t0 = time.perf_counter()
    try:
        res = rp.relax_case(Path(cif_s), asym, comp, donor_p, out_dir, crop_a=13.0, shell_a=8.0, max_iter=200, threads=4)
        res["gene"] = gene
        res["uniprot"] = uni
        res["total_wall_s"] = round(time.perf_counter() - t0, 1)
        return res
    except Exception as exc:
        return {"gene": gene, "uniprot": uni, "asym": asym, "comp_id": comp, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_one, TARGETS):
            results.append(res)
            if "error" in res:
                print(f"  [ERR ] {res['gene']:<6s} {res['asym']:<2s} {res['comp_id']:<3s} | {res['error']}", flush=True)
            else:
                m1, m2 = res["mode1_sc_only"], res["mode2_soft_bb_teth_lig"]
                print(
                    f"  [DONE] {res['gene']:<6s} {res['asym']:<2s} {res['comp_id']:<3s} ({res['total_wall_s']:4.1f}s) | "
                    f"before: d={m1['before']['min_d_a']:.2f}A ov={m1['before']['max_vdw_overlap_a']:.2f}A res={m1['before']['nearest_res']}:{m1['before']['nearest_atom']:<3s} | "
                    f"M1: d={m1['after']['min_d_a']:.2f}A ov={m1['after']['max_vdw_overlap_a']:.2f}A ch={m1['after']['ca_chiral_flips']} [{m1['verdict']}] | "
                    f"M2: d={m2['after']['min_d_a']:.2f}A ov={m2['after']['max_vdw_overlap_a']:.2f}A rmsd={m2['after']['lig_rmsd_a']:.2f}A rec={m2['donor_contact_recall']['recall_pct']}% E_PL={m2['e_pl_lj_after_kj']} [{m2['verdict']}]",
                    flush=True,
                )
    wall = round(time.perf_counter() - t0, 1)
    Path("/root/alphafill-relax/runs/n10/summary_n10.json").write_text(json.dumps({"wall_s": wall, "results": results}, indent=2), encoding="utf-8")
    print(f"\n=== N=10 COMPLETE in {wall}s (4 parallel x 4 threads = 16 cores) ===")
    for mode in ("mode1_sc_only", "mode2_soft_bb_teth_lig"):
        from collections import Counter
        cnt = Counter(r[mode]["verdict"] for r in results if mode in r)
        print(f"  {mode}: {dict(cnt)}")


if __name__ == "__main__":
    main()
