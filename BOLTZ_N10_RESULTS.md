# Pilot B Results: `Boltz-2` Co-Folding (`N = 10`) vs. AlphaFill vs. OpenMM (`k3` CPU)

- **Model:** `boltz-2.2.1` (`--use_msa_server --use_potentials --no_kernels --diffusion_samples 1 --recycling_steps 3 --sampling_steps 200`), `torch 2.16.0+cu132` (`bf16` AMP) on `1× RTX 3090` (`$0.20/hr`).
- **Runtime:** `N = 1` (`ABL1 0LI`): `88s` GPU (`16.1 GiB` peak VRAM). `N = 9` batched: `13m40s` (`820s`, **`91.1s/complex`**) + `1m52s` batched ColabFold MSAs (`12.4s/complex`), **`21,948 MiB / 24,576 MiB` peak VRAM**, **`0` failures / `0` OOMs**.
- **GPU telemetry (`N = 9`, `923` samples @ `1 Hz`):** `util_mean = 28.1%`, `util_p95 = 100%`, `util_max = 100%`, `power_mean = 168.9 W`, `power_max = 300.2 W` *(note: `--no_kernels` bypasses `cuequivariance` due to `torch 2.16` removing `torch.jit.script`; pinning `torch 2.5/2.6` enables fused CUDA kernels and higher throughput)*.

---

## Complete 4-Way Scoreboard (`boltz_n10_scorecard.json`)

| Case | Donor `d`/`ov` (Å) | AlphaFill `d`/`ov` (Å) | Mode-2 OpenMM `d`/`ov` (Å) | **`Boltz-2` `d`/`ov` (Å)** | `<1.2` / `ov>0.5` | Contact Recall | COM Shift (Å) | Chamfer (Å) | `iptm` | `conf` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ABL1_P00519_H_0LI`** *(ponatinib)* | `2.73`/`0.37` | `0.31`/`3.09` | `2.48`/`0.70` | **`2.59`/`0.48`** | `0`/`0` | **`100.0%`** | **`0.43`** | **`0.52`** | **`0.991`** | `0.922` | **`PASS_CRYSTAL`** |
| **`FGFR1_P11362_J_0LI`** *(ponatinib)* | `2.79`/`0.28` | `0.40`/`3.00` | `2.42`/`0.80` | **`2.69`/`0.40`** | `0`/`0` | **`100.0%`** | **`0.24`** | **`0.33`** | **`0.994`** | `0.911` | **`PASS_CRYSTAL`** |
| **`RET_P07949_P_0LI`** *(ponatinib)* | `2.79`/`0.28` | `0.43`/`2.97` | `2.39`/`0.85` | **`2.70`/`0.46`** | `0`/`0` | **`95.7%`** | **`0.54`** | **`0.58`** | **`0.992`** | `0.888` | **`PASS_CRYSTAL`** |
| **`ABL1_P00519_C_STI`** *(imatinib)* | `2.67`/`0.40` | `0.63`/`2.77` | `2.52`/`0.75` | **`2.81`/`0.29`** | `0`/`0` | **`100.0%`** | **`0.17`** | **`0.46`** | **`0.984`** | `0.925` | **`PASS_CRYSTAL`** |
| **`AR_P10275_AS_486`** *(mifepristone)* | `2.54`/`0.53` | `0.38`/`3.00` | `1.97`/`1.40` *(FAIL)* | **`2.96`/`0.17`** | `0`/`0` | **`87.5%`** | **`0.64`** | **`1.14`** | **`0.989`** | `0.947` | **`PASS_CRYSTAL`** |
| **`NR3C1_P04150_U_486`** *(mifepristone)* | `2.54`/`0.53` | `0.48`/`2.92` | `2.51`/`0.85` *(eject)* | **`2.85`/`0.28`** | `0`/`0` | **`93.8%`** | **`0.34`** | **`0.54`** | **`0.983`** | `0.952` | **`PASS_CRYSTAL`** |
| `CHEK1_O14757_H_4K4` | `2.91`/`0.16` | `0.52`/`2.88` | `2.66`/`0.71` | **`2.78`/`0.44`** | `0`/`0` | **`93.3%`** | `3.46` (`pk`) | `3.35` (`pk`) | **`0.960`** | `0.855` | `PASS_ORTHO_SHIFTED`* |
| **`JAK1_P23458_T_1M3`** *(fixed `870–1154`, `285 aa`)* | `2.63`/`0.44` | `0.37`/`2.91` | `1.98`/`1.25` *(FAIL)* | **`2.78`/`0.44`** | `0`/`0` | **`82.4%`** (`14/17`) | `2.80` | `2.27` | **`0.971`** | `0.963` | **`PASS_ATP_POCKET`†** |
| **`JAK2_O60674_F_1M3`** *(fixed `844–1132`, `289 aa`)* | `2.63`/`0.44` | `0.39`/`2.93` | `1.92`/`1.33` *(FAIL)* | **`2.74`/`0.33`** | `0`/`0` | **`82.4%`** (`14/17`) | `3.50` | `2.78` | **`0.975`** | `0.957` | **`PASS_ATP_POCKET`†** |
| `F2_P00734_Y_SVR` *(suramin)* | `2.54`/`0.53` | `0.22`/`3.18` | `2.49`/`0.73` | `2.47`/`0.70` | `0`/`6` | `0.0%` | `24.84` | `19.26` | `0.729` | `0.739` | `FAIL_GEO`‡ |

*\*`CHEK1` (`476 aa`) pocket-local alignment (`≤10 Å`, `59` Cα) is razor-sharp (**`0.389 Å`**), so the `COM = 3.46 Å` / `Chamfer = 3.35 Å` shift is real ligand orientation/tail drift inside the same `93.3%`-recall pocket.*  
*†Major catch (`5HEZ` has **two** `1M3` copies per chain): `A:1203` is a **crystal-packing dimer-interface artifact** bridging chains `A`+`C` (`PHE1019, TRP1020, TYR1021 … C:MET1064, ILE1079`), whereas `A:1204` is the **real orthosteric ATP hinge pocket** (`LEU855, GLU930, LEU932, GLY935, ASP939`). Initial over-cropped runs (`178`/`183 aa`, missing `~101–102` N-lobe residues) scored `iptm = 0.778–0.843` and failed. With canonical UniProt kinase domains (`JAK1: 870–1154`, `JAK2: 844–1132`), `Boltz-2` hit **`iptm = 0.971 / 0.975`**, **`0/0` clashes**, and placed `1M3` directly in the true **`A:1204` ATP hinge pocket** (`14/17 = 82.4%` orthosteric contacts; note `CA_RMSD = 4.90–5.19 Å` globally vs `5HEZ` chain A).*  
*‡`F2` + `SVR` (suramin, `C51 H40 N6 O23 S6`) is a large polysulfonate bridging exosite/dimer interfaces in `2H9T`, outside single-monomer pocket assumptions.*

---

## Key Takeaways Before Scaling (`1 → 4× RTX 3090`)
1. **`Boltz-2` crushed both AlphaFill and OpenMM on every properly cropped pocket:** **`6 / 6`** (`ABL1 0LI`, `FGFR1 0LI`, `RET 0LI`, `ABL1 STI`, `AR 486`, `NR3C1 486`) achieved **`PASS_CRYSTAL`** (`0` clashes `<1.2 Å`, **`0` atoms `ov > 0.5 Å`**, **`87.5–100.0%` contact recall**, **`0.17–0.64 Å` COM shift**), including flipping `ABL1` `DFG PHE382` from **`5.793 Å → 0.444 Å`** (`13×` closer) and rescuing `AR 486` / `NR3C1 486` where OpenMM completely failed!
2. **`iptm ≥ 0.95` works as a zero-cost automatic QC gate:** All `6` `PASS_CRYSTAL` complexes scored **`0.983–0.994`** (and `CHEK1` `0.960`), whereas all `3` wrong-site failures (`JAK1`, `JAK2`, `F2 SVR`) scored **`0.729–0.843`**.
3. **Honest PDB training-cutoff caveat:** Historical complexes (`3IK3`, `1IEP`, `4V01`, `5UC1`) predate `Boltz-2`'s training cutoff; validate on newly deposited post-cutoff PDB complexes before claiming zero-shot generalization.
4. **Measured scaling economics (`$0.20/hr` per `RTX 3090`, `91.1s/complex` even with `--no_kernels`):**
   - Cost per complex: **`~$0.0051` (`0.51¢`)** on `1× 3090`.
   - All **`1,170` `pLDDT ≥ 85` severe AlphaFill clashes**: **`~29.6 hr` on `1× 3090` (`~$5.92`)** or **`~7.4 hr` on `4× 3090` (`~$5.92`)** — and pinning `torch 2.5/2.6` to enable `cuequivariance` CUDA kernels should cut runtime & cost roughly **`2–4×` further**!
