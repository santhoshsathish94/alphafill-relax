# alphafill-relax

Head-to-head benchmark comparing **AlphaFill rigid transplants**, **OpenMM CPU local pocket relaxation (`AMBER14SB + GBn2`)**, and **Boltz-2 GPU induced-fit co-folding** against original X-ray donor PDBs on 10 severe mature-region AlphaFill clashes (companion repo to [`alphafill-qc`](https://github.com/santhoshsathish94/alphafill-qc)).

## Key Result

- **Side-chain-only OpenMM relaxation (frozen backbone):** **`0 / 10`** fixed (every severe clash hits backbone atoms directly or flips `Cα` chirality).
- **Soft-backbone OpenMM relaxation (`k3` CPU, `176s`):** **`6 / 10`** locally relaxable (`E_PL = -152 to -303 kJ/mol`, still pinched at `0.70–0.85 Å` Bondi overlap) vs **`4 / 10`** hard backbone-blocked.
- **`Boltz-2` GPU co-folding (`1× RTX 3090`, `91.1s/complex`, `~$0.0051/complex` @ `$0.20/hr`):**
  - **`9 / 10`** placed cleanly into the true orthosteric active site with **`0` clashes `<1.2 Å`, `0` atoms `ov > 0.5 Å`, `82.4–100.0%` donor contact recall, and `iptm = 0.960–0.994`**.
  - Flipped **`ABL1` `DFG PHE382`** from **`5.793 Å → 0.444 Å`** (`13×` closer to donor `3IK3`).
  - Caught that **`5HEZ`** has two `1M3` copies per chain — **`A:1203` (crystal-packing dimer artifact transplanted by AlphaFill)** vs **`A:1204` (real orthosteric ATP hinge pocket recovered by `Boltz-2`)**.
  - Full 4-way table & caveats (incl. PDB training-cutoff note): see [`BOLTZ_N10_RESULTS.md`](BOLTZ_N10_RESULTS.md).

## Contents

- `relax_pocket.py` — deterministic OpenMM `AMBER14SB + GBn2` softcore → exact 12-6 LJ local pocket relaxer with Bondi overlap, `Cα` chirality, and donor contact recall gates.
- `run_n10.py` — parallel `N = 10` pilot runner (`k3` CPU).
- `summary_n10.json` — full Mode-1 / Mode-2 OpenMM results.
- `boltz_inputs/` — domain-cropped `Boltz-2` YAML inputs (`boltz_inputs_jakfix/` holds canonical UniProt kinase domain crops for `JAK1`/`JAK2`).
- `boltz_n10/`, `boltz_jakfix/` — predicted `Boltz-2` `mmCIF` models + confidence JSONs.
- `boltz_n10_scorecard.json`, `BOLTZ_N10_RESULTS.md` — full 4-way comparison table & notes.

## Reproducibility

```bash
# OpenMM pilot (requires openmm, pdbfixer, rdkit, gemmi, numpy, scipy)
python3 run_n10.py

# Boltz-2 pilot (requires boltz[cuda] on >=24 GB GPU)
boltz predict boltz_inputs --use_msa_server --use_potentials --no_kernels --diffusion_samples 1 --output_format mmcif
```
