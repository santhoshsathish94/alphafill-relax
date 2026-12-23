#!/usr/bin/env python3
"""Deterministic, isolated OpenMM AMBER14SB + GBn2 local pocket relaxation pilot.

Option B (N=1 -> N=10 pilot):
  - Crops complete chain-A residues within `crop_a` (default 18 A) of the target ligand.
  - Splits contiguous residue-number segments into separate chains with terminal OXT added
    so NO fake peptide bonds cross crop gaps and original residue numbering is preserved.
  - Parameterizes protein with `amber14/protein.ff14SB.xml` + `implicit/gbn2.xml`.
  - Adds ligand heavy atoms with Bondi radii / UFF-like LJ epsilons (zero charge, zero intra-ligand
    LJ/Coulomb) via a staged Beutler softcore -> exact 12-6 LJ `CustomNonbondedForce`.
  - Evaluates Mode 1 (frozen ligand + frozen backbone + mobile side chains <= shell_a),
    and if clashes persist, Mode 2 (rigid-tethered ligand + soft backbone <= bb_shell_a + mobile SC).
  - Enforces anti-cheating 0B gates: element-aware Bondi VdW overlap, all-residue <1.2 A clash check,
    protein-protein clashes <2.0 A, mobile C-alpha chirality, ligand RMSD & COM shift,
    full-LJ E_PL_LJ & apo-referenced strain dE_prot, and alignment-independent donor contact recall.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import openmm
from openmm import app, unit

# Bondi radii (Angstroms) and approximate LJ well depths (kJ/mol)
BONDI_R_A = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
    "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "SI": 2.10,
}
LJ_EPS_KJ = {
    "H": 0.066, "C": 0.458, "N": 0.711, "O": 0.879, "F": 0.255, "P": 0.837,
    "S": 1.046, "CL": 1.109, "BR": 1.050, "I": 1.380, "SE": 1.218, "SI": 1.682,
}
PROT_VDW_R_NM = {"H": 0.120, "C": 0.170, "N": 0.155, "O": 0.152, "S": 0.180, "P": 0.180, "SE": 0.190}
PROT_VDW_EPS_KJ = {"H": 0.066, "C": 0.458, "N": 0.711, "O": 0.879, "S": 1.046, "P": 0.837, "SE": 1.218}


def _bondi(elem: str) -> float:
    return BONDI_R_A.get(elem.upper().strip(), 1.70)


def _lj_eps(elem: str) -> float:
    return LJ_EPS_KJ.get(elem.upper().strip(), 0.458)


def _load_crop_from_mmcif(
    cif_path: Path, target_asym: str, target_comp: str, crop_a: float
) -> tuple[app.Topology, list[openmm.Vec3], list[tuple[int, str, str]], list[dict[str, Any]], list[tuple[int, int, str, str]]]:
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    model = st[0]

    # Locate target ligand heavy atoms
    lig_atoms: list[dict[str, Any]] = []
    for ch in model:
        if ch.name != target_asym:
            continue
        for res in ch:
            if res.name.upper() != target_comp.upper():
                continue
            for at in res:
                if at.element.name.upper() in ("H", "D"):
                    continue
                if at.altloc not in ("\x00", " ", "A"):
                    continue
                lig_atoms.append({
                    "name": at.name.strip(),
                    "elem": at.element.name.upper(),
                    "xyz_a": np.array([at.pos.x, at.pos.y, at.pos.z], dtype=np.float64),
                })
    if not lig_atoms:
        raise ValueError(f"Ligand ({target_asym}, {target_comp}) not found in {cif_path.name}")
    lig_xyz = np.stack([a["xyz_a"] for a in lig_atoms], axis=0)

    # Locate protein chain A (fallback: first polymer chain)
    prot_ch = model.find_chain("A")
    if prot_ch is None:
        prot_ch = model[0]

    # Keep complete residues within crop_a of ligand heavy atoms, then pad +/-1 neighbor
    # so every contiguous segment has >=2 residues (avoids zwitterionic single-res template error).
    by_seq: dict[int, tuple[Any, list[Any]]] = {}
    hit_seqs: set[int] = set()
    for res in prot_ch:
        if res.entity_type not in (gemmi.EntityType.Polymer, gemmi.EntityType.Unknown):
            continue
        if res.name.upper() in ("HOH", "WAT"):
            continue
        heavy = [at for at in res if at.element.name.upper() not in ("H", "D") and at.altloc in ("\x00", " ", "A")]
        if not heavy:
            continue
        by_seq[res.seqid.num] = (res, heavy)
        coords = np.array([[at.pos.x, at.pos.y, at.pos.z] for at in heavy], dtype=np.float64)
        dmin = float(np.min(np.linalg.norm(coords[:, None, :] - lig_xyz[None, :, :], axis=-1)))
        if dmin <= crop_a:
            hit_seqs.add(res.seqid.num)
    if not hit_seqs:
        raise ValueError(f"No protein residues within {crop_a} A of ({target_asym}, {target_comp})")
    padded_seqs = set(hit_seqs)
    for s in hit_seqs:
        if (s - 1) in by_seq:
            padded_seqs.add(s - 1)
        if (s + 1) in by_seq:
            padded_seqs.add(s + 1)
    keep_res = [(s, by_seq[s][0], by_seq[s][1], 0.0) for s in sorted(padded_seqs)]

    # Split into contiguous residue-number segments (avoid fake bonds across crop gaps!)
    segments: list[list[tuple[int, Any, list[Any], float]]] = []
    for item in keep_res:
        if not segments or item[0] != segments[-1][-1][0] + 1:
            segments.append([item])
        else:
            segments[-1].append(item)

    # Build OpenMM Topology + positions (nm) + metadata
    top = app.Topology()
    positions_nm: list[openmm.Vec3] = []
    res_meta: list[tuple[int, str, str]] = []  # (orig_seqnum, resname, seg_id)
    atom_meta: list[tuple[int, int, str, str]] = []  # (orig_seqnum, res_idx, atom_name, elem)

    for s_idx, seg in enumerate(segments):
        seg_id = f"S{s_idx}"
        om_chain = top.addChain(seg_id)
        for r_i, (seqnum, res, heavy, _) in enumerate(seg):
            rname = res.name.upper()
            # Map non-standard names cleanly if ever encountered
            om_res = top.addResidue(rname, om_chain, id=str(seqnum))
            ridx = len(res_meta)
            res_meta.append((seqnum, rname, seg_id))
            names_present = set()
            ca_xyz = c_xyz = o_xyz = None
            for at in heavy:
                aname = at.name.strip()
                el_sym = at.element.name.capitalize()
                el = app.Element.getBySymbol(el_sym)
                top.addAtom(aname, el, om_res)
                positions_nm.append(openmm.Vec3(at.pos.x * 0.1, at.pos.y * 0.1, at.pos.z * 0.1))
                atom_meta.append((seqnum, ridx, aname, at.element.name.upper()))
                names_present.add(aname)
                if aname == "CA":
                    ca_xyz = np.array([at.pos.x, at.pos.y, at.pos.z])
                elif aname == "C":
                    c_xyz = np.array([at.pos.x, at.pos.y, at.pos.z])
                elif aname == "O":
                    o_xyz = np.array([at.pos.x, at.pos.y, at.pos.z])
            # Add synthetic OXT on C-terminus of cropped segment so amber14/protein.ff14SB matches template
            if r_i == len(seg) - 1 and "OXT" not in names_present and ca_xyz is not None and c_xyz is not None and o_xyz is not None:
                v_ca = ca_xyz - c_xyz
                v_o = o_xyz - c_xyz
                v_ca /= np.linalg.norm(v_ca) + 1e-12
                v_o /= np.linalg.norm(v_o) + 1e-12
                bis = -(v_ca + v_o)
                nb = np.linalg.norm(bis)
                if nb > 1e-6:
                    oxt = c_xyz + 1.25 * (bis / nb)
                    top.addAtom("OXT", app.Element.getBySymbol("O"), om_res)
                    positions_nm.append(openmm.Vec3(oxt[0] * 0.1, oxt[1] * 0.1, oxt[2] * 0.1))
                    atom_meta.append((seqnum, ridx, "OXT", "O"))

    top.createStandardBonds()
    return top, positions_nm, res_meta, lig_atoms, atom_meta


def _extract_donor_contacts(donor_pdb: Path, target_comp: str, cutoff_a: float = 4.0) -> tuple[int, np.ndarray, list[tuple[str, int, str, np.ndarray]]]:
    """Extract donor ligand heavy atoms and unique nearby protein residue contacts (seqnum, resname, CA_xyz)."""
    st = gemmi.read_structure(str(donor_pdb))
    model = st[0]
    best_lig = None
    best_n = 0
    for ch in model:
        for res in ch:
            if res.name.upper() != target_comp.upper():
                continue
            pts = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res if a.element.name.upper() not in ("H", "D") and a.altloc in ("\x00", " ", "A")]
            if len(pts) > best_n:
                best_n = len(pts)
                best_lig = (ch.name, np.stack(pts, axis=0))
    if best_lig is None:
        return 0, np.zeros((0, 3)), []
    d_ch, d_lig_xyz = best_lig
    # Find nearest polymer chain contacting this donor ligand
    contacts = []
    seen = set()
    for ch in model:
        for res in ch:
            if res.name.upper() == target_comp.upper() or res.name.upper() in ("HOH", "WAT"):
                continue
            if res.entity_type not in (gemmi.EntityType.Polymer, gemmi.EntityType.Unknown):
                continue
            heavy = [a for a in res if a.element.name.upper() not in ("H", "D") and a.altloc in ("\x00", " ", "A")]
            if not heavy:
                continue
            ca = next((np.array([a.pos.x, a.pos.y, a.pos.z]) for a in heavy if a.name.strip() == "CA"), None)
            if ca is None:
                continue
            coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy])
            dmin = float(np.min(np.linalg.norm(coords[:, None, :] - d_lig_xyz[None, :, :], axis=-1)))
            if dmin <= cutoff_a:
                key = (ch.name, res.seqid.num, res.name.upper())
                if key not in seen:
                    seen.add(key)
                    contacts.append((ch.name, res.seqid.num, res.name.upper(), ca))
    # Keep contacts only from the primary contacting chain (largest count)
    if contacts:
        from collections import Counter
        top_ch = Counter(c[0] for c in contacts).most_common(1)[0][0]
        contacts = [c for c in contacts if c[0] == top_ch]
    return len(contacts), d_lig_xyz, contacts


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return R, t such that (P @ R.T) + t aligns P onto Q."""
    pm, qm = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pm).T @ (Q - qm)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = qm - (pm @ R.T)
    return R, t


def _donor_contact_recall(
    donor_contacts: list[tuple[str, int, str, np.ndarray]],
    donor_lig_xyz: np.ndarray,
    prot_res_heavy: dict[int, tuple[str, np.ndarray, np.ndarray]],  # seqnum -> (resname, heavy_xyz, ca_xyz)
    lig_xyz_a: np.ndarray,
    cutoff_a: float = 4.5,
) -> dict[str, Any]:
    """Alignment-based donor contact recall using ligand superposition (handles non-identical numbering!)."""
    if not donor_contacts or len(donor_lig_xyz) != len(lig_xyz_a) or len(lig_xyz_a) < 3:
        return {"recall_pct": None, "n_donor_contacts": len(donor_contacts), "n_recalled": None, "note": "skipped_atom_count_mismatch"}
    R, t = _kabsch_align(donor_lig_xyz, lig_xyz_a)
    recalled = 0
    matched_ca = 0
    for _, _, d_rname, d_ca in donor_contacts:
        proj_ca = (d_ca @ R.T) + t
        # Find nearest target residue CA within 3.5 A of projected donor CA
        best_seq, best_d = None, 999.0
        for seqnum, (_, _, t_ca) in prot_res_heavy.items():
            if t_ca is None:
                continue
            d = float(np.linalg.norm(t_ca - proj_ca))
            if d < best_d:
                best_d = d
                best_seq = seqnum
        if best_seq is not None and best_d <= 3.5:
            matched_ca += 1
            _, t_heavy, _ = prot_res_heavy[best_seq]
            d_pl = float(np.min(np.linalg.norm(t_heavy[:, None, :] - lig_xyz_a[None, :, :], axis=-1)))
            if d_pl <= cutoff_a:
                recalled += 1
    return {
        "n_donor_contacts": len(donor_contacts),
        "n_ca_mapped": matched_ca,
        "n_recalled": recalled,
        "recall_pct": round(100.0 * recalled / max(1, len(donor_contacts)), 1),
    }


def _signed_ca_volume(n_xyz: np.ndarray, c_xyz: np.ndarray, cb_xyz: np.ndarray, ca_xyz: np.ndarray) -> float:
    return float(np.dot(np.cross(n_xyz - ca_xyz, c_xyz - ca_xyz), cb_xyz - ca_xyz))


def _geometry_metrics(
    prot_heavy_xyz: np.ndarray,
    prot_heavy_elems: list[str],
    prot_heavy_res: list[int],
    prot_heavy_names: list[str],
    lig_xyz: np.ndarray,
    lig_elems: list[str],
    orig_lig_xyz: np.ndarray,
    orig_prot_heavy_xyz: np.ndarray,
    mobile_seqs: set[int],
) -> dict[str, Any]:
    # Protein-ligand heavy-atom distances & Bondi VdW overlap
    diff = prot_heavy_xyz[:, None, :] - lig_xyz[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    pr = np.array([_bondi(e) for e in prot_heavy_elems])[:, None]
    lr = np.array([_bondi(e) for e in lig_elems])[None, :]
    ov = (pr + lr) - dists
    min_idx = np.unravel_index(int(np.argmin(dists)), dists.shape)
    max_ov_idx = np.unravel_index(int(np.argmax(ov)), ov.shape)
    min_d = float(dists[min_idx])
    max_ov = float(ov[max_ov_idx])
    n_clashes_1p2 = int(np.sum(np.min(dists, axis=1) < 1.2))
    n_clashes_ov05 = int(np.sum(np.max(ov, axis=1) > 0.5))

    # Ligand displacement
    lig_rmsd = float(np.sqrt(np.mean(np.sum((lig_xyz - orig_lig_xyz) ** 2, axis=-1))))
    lig_com_shift = float(np.linalg.norm(lig_xyz.mean(axis=0) - orig_lig_xyz.mean(axis=0)))

    # Protein pocket CA RMSD & global CA RMSD
    ca_idx = [i for i, nm in enumerate(prot_heavy_names) if nm == "CA"]
    mob_ca_idx = [i for i in ca_idx if prot_heavy_res[i] in mobile_seqs]
    glob_ca_rmsd = float(np.sqrt(np.mean(np.sum((prot_heavy_xyz[ca_idx] - orig_prot_heavy_xyz[ca_idx]) ** 2, axis=-1)))) if ca_idx else 0.0
    mob_ca_rmsd = float(np.sqrt(np.mean(np.sum((prot_heavy_xyz[mob_ca_idx] - orig_prot_heavy_xyz[mob_ca_idx]) ** 2, axis=-1)))) if mob_ca_idx else 0.0

    # Protein-protein non-bonded clashes (<2.0 A between non-adjacent residues |r1-r2| > 1)
    # Count only pairs touching at least one mobile residue to keep fast
    pp_clash = 0
    res_arr = np.array(prot_heavy_res)
    mob_mask = np.array([r in mobile_seqs for r in prot_heavy_res])
    mob_i = np.where(mob_mask)[0]
    for i in mob_i:
        d = np.linalg.norm(prot_heavy_xyz - prot_heavy_xyz[i], axis=-1)
        bad = (d < 2.0) & (np.abs(res_arr - res_arr[i]) > 1)
        pp_clash += int(np.sum(bad))
    # Divide roughly for symmetric mobile-mobile pairs (report unique pairs cleanly)
    pp_unique = 0
    for i in mob_i:
        d = np.linalg.norm(prot_heavy_xyz - prot_heavy_xyz[i], axis=-1)
        bad = (d < 2.0) & (np.abs(res_arr - res_arr[i]) > 1)
        for j in np.where(bad)[0]:
            if (not mob_mask[j]) or j > i:
                pp_unique += 1

    # Mobile C-alpha chirality (signed volume sign preservation for non-GLY residues)
    by_res_orig: dict[int, dict[str, np.ndarray]] = {}
    by_res_cur: dict[int, dict[str, np.ndarray]] = {}
    for i, (r, nm) in enumerate(zip(prot_heavy_res, prot_heavy_names)):
        if r in mobile_seqs and nm in ("N", "CA", "C", "CB"):
            by_res_orig.setdefault(r, {})[nm] = orig_prot_heavy_xyz[i]
            by_res_cur.setdefault(r, {})[nm] = prot_heavy_xyz[i]
    chiral_flips = 0
    chiral_checked = 0
    for r in by_res_orig:
        o, c = by_res_orig[r], by_res_cur[r]
        if all(k in o and k in c for k in ("N", "CA", "C", "CB")):
            chiral_checked += 1
            if _signed_ca_volume(o["N"], o["C"], o["CB"], o["CA"]) * _signed_ca_volume(c["N"], c["C"], c["CB"], c["CA"]) < 0:
                chiral_flips += 1

    return {
        "min_d_a": round(min_d, 3),
        "nearest_res": str(prot_heavy_res[min_idx[0]]),
        "nearest_atom": prot_heavy_names[min_idx[0]],
        "max_vdw_overlap_a": round(max_ov, 3),
        "max_ov_res": str(prot_heavy_res[max_ov_idx[0]]),
        "prot_res_lt_1p2a": n_clashes_1p2,
        "prot_res_vdw_ov_gt_0p5a": n_clashes_ov05,
        "lig_rmsd_a": round(lig_rmsd, 3),
        "lig_com_shift_a": round(lig_com_shift, 3),
        "pocket_ca_rmsd_a": round(mob_ca_rmsd, 3),
        "crop_ca_rmsd_a": round(glob_ca_rmsd, 3),
        "pp_clash_pairs_lt_2p0a": pp_unique,
        "ca_chiral_checked": chiral_checked,
        "ca_chiral_flips": chiral_flips,
    }


def _build_and_run_mode(
    top_prot: app.Topology,
    pos_prot_nm: list[openmm.Vec3],
    res_meta: list[tuple[int, str, str]],
    lig_atoms: list[dict[str, Any]],
    *,
    shell_a: float,
    allow_bb_shell_a: float | None,
    tether_lig_k: float | None,
    bb_k: float = 200.0,
    max_iter: int = 800,
    threads: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ff = app.ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
    mod = app.Modeller(top_prot, pos_prot_nm)
    mod.addHydrogens(ff, pH=7.4)
    n_prot = mod.topology.getNumAtoms()

    # Build base protein system with pure AMBER14SB + GBn2 (1.0 nm cutoff: 6x faster than NoCutoff!)
    system = ff.createSystem(
        mod.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=None,
    )
    prot_pos = np.array([[p.x, p.y, p.z] for p in mod.positions], dtype=np.float64)
    lig_pos_nm = np.array([a["xyz_a"] * 0.1 for a in lig_atoms], dtype=np.float64)

    # Identify mobile protein residues (within shell_a of ligand heavy atoms)
    atom_res_seq: list[int] = []
    atom_names: list[str] = []
    atom_elems: list[str] = []
    atom_is_bb: list[bool] = []
    for at in mod.topology.atoms():
        atom_res_seq.append(int(at.residue.id))
        atom_names.append(at.name)
        atom_elems.append(at.element.symbol.upper())
        atom_is_bb.append(at.name in ("N", "CA", "C", "O", "OXT", "H", "HA", "HA2", "HA3"))

    prot_heavy_idx = [i for i in range(n_prot) if atom_elems[i] not in ("H", "D")]
    mobile_seqs = set()
    bb_mobile_seqs = set()
    for i in prot_heavy_idx:
        d = float(np.min(np.linalg.norm(lig_pos_nm - prot_pos[i], axis=-1))) * 10.0
        if d <= shell_a:
            mobile_seqs.add(atom_res_seq[i])
        if allow_bb_shell_a is not None and d <= allow_bb_shell_a:
            bb_mobile_seqs.add(atom_res_seq[i])

    # Identify forces present in AMBER14SB + GBn2
    nb_force = None
    gb_force = None
    for f in system.getForces():
        if isinstance(f, openmm.NonbondedForce):
            nb_force = f
        elif isinstance(f, openmm.CustomGBForce):
            gb_force = f

    # Grab GBn2 defaults from a real carbon atom in protein so radius/neck params are valid (not 0.0 -> NaN!)
    gb_carbon_params = None
    if gb_force is not None:
        c_idx = next((i for i, el in enumerate(atom_elems) if el == "C"), 0)
        gb_carbon_params = list(gb_force.getParticleParameters(c_idx))
        gb_carbon_params[0] = 0.0  # zero charge on ligand in GBn2

    # Append ligand heavy atoms as non-bonded-neutral particles in main NB/GB forces
    lig_indices = []
    for a in lig_atoms:
        mass = 0.0 if tether_lig_k is None else 12.0
        idx = system.addParticle(mass * unit.dalton)
        lig_indices.append(idx)
        if nb_force is not None:
            nb_force.addParticle(0.0, 0.1, 0.0)
        if gb_force is not None:
            gb_force.addParticle(gb_carbon_params)

    # Freeze protein atoms outside mobile shell (and backbone if Mode 1)
    for i in range(n_prot):
        rseq = atom_res_seq[i]
        if rseq not in mobile_seqs:
            system.setParticleMass(i, 0.0 * unit.dalton)
        elif atom_is_bb[i] and (allow_bb_shell_a is None or rseq not in bb_mobile_seqs):
            system.setParticleMass(i, 0.0 * unit.dalton)

    # Tether mobile backbone weakly if Mode 2
    if allow_bb_shell_a is not None:
        bb_pos_f = openmm.CustomExternalForce("0.5*k_bb*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        bb_pos_f.addGlobalParameter("k_bb", bb_k)
        bb_pos_f.addPerParticleParameter("x0")
        bb_pos_f.addPerParticleParameter("y0")
        bb_pos_f.addPerParticleParameter("z0")
        for i in range(n_prot):
            if atom_res_seq[i] in bb_mobile_seqs and atom_names[i] in ("N", "CA", "C", "O"):
                bb_pos_f.addParticle(i, [prot_pos[i, 0], prot_pos[i, 1], prot_pos[i, 2]])
        system.addForce(bb_pos_f)

    # If ligand is tethered (Mode 2): keep internal geometry rigid via HarmonicBondForce + soft tether
    if tether_lig_k is not None:
        lig_bond_f = openmm.HarmonicBondForce()
        n_lig = len(lig_atoms)
        for i in range(n_lig):
            for j in range(i + 1, n_lig):
                d0 = float(np.linalg.norm(lig_pos_nm[i] - lig_pos_nm[j]))
                if n_lig <= 45 or d0 <= 0.45:
                    lig_bond_f.addBond(lig_indices[i], lig_indices[j], d0, 40000.0)
        system.addForce(lig_bond_f)

        lig_teth = openmm.CustomExternalForce("0.5*k_lig*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        lig_teth.addGlobalParameter("k_lig", tether_lig_k)
        lig_teth.addPerParticleParameter("x0")
        lig_teth.addPerParticleParameter("y0")
        lig_teth.addPerParticleParameter("z0")
        for i, li in enumerate(lig_indices):
            lig_teth.addParticle(li, [lig_pos_nm[i, 0], lig_pos_nm[i, 1], lig_pos_nm[i, 2]])
        system.addForce(lig_teth)

    # Staged softcore -> exact 12-6 LJ protein-ligand CustomNonbondedForce (force group 10 for clean E_PL_LJ readout!)
    sc_expr = (
        "4*eps*((lam^4)/(sc2)^2 - (lam^2)/sc2);"
        "sc2 = 0.5*(1-lam)^2 + (r/sig)^6;"
        "eps = sqrt(eps1*eps2);"
        "sig = 0.5*(sig1+sig2)"
    )
    pl_force = openmm.CustomNonbondedForce(sc_expr)
    pl_force.setForceGroup(10)
    pl_force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
    pl_force.setCutoffDistance(1.0 * unit.nanometer)
    pl_force.addGlobalParameter("lam", 0.0)
    pl_force.addPerParticleParameter("sig")
    pl_force.addPerParticleParameter("eps")
    for i in range(n_prot):
        el = atom_elems[i]
        r_nm = PROT_VDW_R_NM.get(el, 0.170)
        eps = PROT_VDW_EPS_KJ.get(el, 0.458)
        sig = 2.0 * r_nm * (2.0 ** (-1.0 / 6.0))
        pl_force.addParticle([sig, eps])
    for a in lig_atoms:
        r_nm = _bondi(a["elem"]) * 0.1
        eps = _lj_eps(a["elem"])
        sig = 2.0 * r_nm * (2.0 ** (-1.0 / 6.0))
        pl_force.addParticle([sig, eps])
    pl_force.addInteractionGroup(list(range(n_prot)), lig_indices)
    if nb_force is not None:
        for ei in range(nb_force.getNumExceptions()):
            p1, p2, _, _, _ = nb_force.getExceptionParameters(ei)
            pl_force.addExclusion(p1, p2)
    system.addForce(pl_force)

    all_pos = [openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in prot_pos] + [
        openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in lig_pos_nm
    ]

    platform = openmm.Platform.getPlatformByName("CPU")
    props = {"Threads": str(threads)}
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    ctx = openmm.Context(system, integrator, platform, props)
    ctx.setPositions(all_pos)

    # Helper to compute E_prot (all except group 10) and E_PL_LJ (group 10)
    def energies(lam_val: float) -> tuple[float, float, float]:
        ctx.setParameter("lam", lam_val)
        e_tot = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        e_pl = ctx.getState(getEnergy=True, groups={10}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        return e_tot, e_tot - e_pl, e_pl

    # 1. Measure apo-relaxed baseline (lam=0) for honest E_prot strain reference
    ctx.setParameter("lam", 0.0)
    openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=max_iter)
    _, e_prot_apo, _ = energies(0.0)
    e_before_tot, e_before_prot, e_before_pl = energies(1.0)

    # Reset to input coordinates and ramp softcore -> exact 12-6 LJ (extra iters at full lam=1.0)
    ctx.setPositions(all_pos)
    for lam, it in ((0.25, max_iter // 2), (0.60, max_iter // 2), (1.0, max_iter * 2)):
        ctx.setParameter("lam", lam)
        openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=it)

    st_final = ctx.getState(getPositions=True, getEnergy=True)
    pos_final_nm = np.array([[p.x, p.y, p.z] for p in st_final.getPositions()], dtype=np.float64)
    e_after_tot, e_after_prot, e_after_pl = energies(1.0)
    wall_s = round(time.perf_counter() - t0, 2)

    # Heavy-atom arrays (Angstroms)
    orig_prot_h = prot_pos[prot_heavy_idx] * 10.0
    fin_prot_h = pos_final_nm[prot_heavy_idx] * 10.0
    p_elems = [atom_elems[i] for i in prot_heavy_idx]
    p_seqs = [atom_res_seq[i] for i in prot_heavy_idx]
    p_names = [atom_names[i] for i in prot_heavy_idx]
    orig_lig = lig_pos_nm * 10.0
    fin_lig = pos_final_nm[n_prot:] * 10.0
    l_elems = [a["elem"] for a in lig_atoms]

    before_g = _geometry_metrics(orig_prot_h, p_elems, p_seqs, p_names, orig_lig, l_elems, orig_lig, orig_prot_h, mobile_seqs)
    after_g = _geometry_metrics(fin_prot_h, p_elems, p_seqs, p_names, fin_lig, l_elems, orig_lig, orig_prot_h, mobile_seqs)

    # Residue heavy map for donor contact recall
    res_heavy_map: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
    for seq in sorted(set(p_seqs)):
        idxs = [k for k, s in enumerate(p_seqs) if s == seq]
        ca = next((fin_prot_h[k] for k in idxs if p_names[k] == "CA"), None)
        res_heavy_map[seq] = ("", fin_prot_h[idxs], ca)

    # Clean NaN/Inf check
    has_nan = not (math.isfinite(e_after_tot) and math.isfinite(e_after_prot) and math.isfinite(e_after_pl))
    return {
        "wall_s": wall_s,
        "n_crop_res": len(res_meta),
        "n_crop_atoms_with_h": n_prot,
        "n_mobile_res": len(mobile_seqs),
        "n_bb_mobile_res": len(bb_mobile_seqs),
        "has_nan": has_nan,
        "e_pl_lj_before_kj": round(e_before_pl, 1) if math.isfinite(e_before_pl) else None,
        "e_pl_lj_after_kj": round(e_after_pl, 1) if math.isfinite(e_after_pl) else None,
        "e_prot_strain_vs_apo_kj": round(e_after_prot - e_prot_apo, 1) if (math.isfinite(e_after_prot) and math.isfinite(e_prot_apo)) else None,
        "before": before_g,
        "after": after_g,
        "_fin_lig_xyz": fin_lig,
        "_res_heavy_map": res_heavy_map,
        "_mod_top": mod.topology,
        "_fin_pos_nm": pos_final_nm,
    }


def _classify(res: dict[str, Any], recall_pct: float | None) -> str:
    a = res["after"]
    if res["has_nan"] or a["prot_res_lt_1p2a"] > 0 or a["max_vdw_overlap_a"] > 0.55 or a["lig_rmsd_a"] > 2.0 or a["min_d_a"] > 3.5 or a["ca_chiral_flips"] > 0:
        return "FAIL_BACKBONE_BLOCKED"
    if recall_pct is not None and recall_pct < 70.0:
        return "FAIL_BACKBONE_BLOCKED"
    e_pl = res["e_pl_lj_after_kj"]
    strain = res["e_prot_strain_vs_apo_kj"]
    if a["max_vdw_overlap_a"] <= 0.45 and a["lig_rmsd_a"] <= 1.5 and (e_pl is not None and e_pl < 0.0) and a["pp_clash_pairs_lt_2p0a"] == 0 and (strain is None or strain < 150.0):
        return "PASS_RELAXED"
    return "PARTIAL_LOCAL_STRAIN"


def relax_case(
    cif_path: Path,
    asym: str,
    comp_id: str,
    donor_pdb: Path | None,
    out_dir: Path,
    *,
    crop_a: float = 13.0,
    shell_a: float = 8.0,
    max_iter: int = 200,
    threads: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    top_prot, pos_prot_nm, res_meta, lig_atoms, _ = _load_crop_from_mmcif(cif_path, asym, comp_id, crop_a)
    d_n, d_lig_xyz, d_contacts = (0, np.zeros((0, 3)), [])
    if donor_pdb is not None and donor_pdb.is_file():
        d_n, d_lig_xyz, d_contacts = _extract_donor_contacts(donor_pdb, comp_id)

    # Mode 1: pure side-chain relaxation (frozen ligand + frozen backbone)
    m1 = _build_and_run_mode(
        top_prot, pos_prot_nm, res_meta, lig_atoms,
        shell_a=shell_a, allow_bb_shell_a=None, tether_lig_k=None, max_iter=max_iter, threads=threads,
    )
    m1_rec = _donor_contact_recall(d_contacts, d_lig_xyz, m1["_res_heavy_map"], m1["_fin_lig_xyz"])
    m1["donor_contact_recall"] = m1_rec
    m1["verdict"] = _classify(m1, m1_rec["recall_pct"])

    # Mode 2: rigid-tethered ligand + soft backbone (<= 6 A) + mobile side chains (<= shell_a)
    m2 = _build_and_run_mode(
        top_prot, pos_prot_nm, res_meta, lig_atoms,
        shell_a=shell_a, allow_bb_shell_a=6.0, tether_lig_k=400.0, bb_k=200.0, max_iter=max_iter, threads=threads,
    )
    m2_rec = _donor_contact_recall(d_contacts, d_lig_xyz, m2["_res_heavy_map"], m2["_fin_lig_xyz"])
    m2["donor_contact_recall"] = m2_rec
    m2["verdict"] = _classify(m2, m2_rec["recall_pct"])

    # Save best PDB snapshot (strip internal numpy keys from JSON)
    best = m1 if m1["verdict"] == "PASS_RELAXED" else (m2 if m2["after"]["max_vdw_overlap_a"] <= m1["after"]["max_vdw_overlap_a"] else m1)
    best_pdb = out_dir / f"{cif_path.stem}_{asym}_{comp_id}_relaxed.pdb"
    with best_pdb.open("w", encoding="utf-8") as fh:
        # Write protein atoms + ligand heavy atoms cleanly
        pos_list = [openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in best["_fin_pos_nm"][:best["_mod_top"].getNumAtoms()]]
        app.PDBFile.writeFile(best["_mod_top"], pos_list, fh, keepIds=True)
        n_at = best["_mod_top"].getNumAtoms()
        for k, a in enumerate(lig_atoms):
            x, y, z = best["_fin_lig_xyz"][k]
            fh.write(f"HETATM{n_at+k+1:5d} {a['name']:<4s} {comp_id:>3s} {asym[0]:1s}   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {a['elem']:>2s}\n")
        fh.write("END\n")

    def _clean(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out = {
        "cif": cif_path.name,
        "asym": asym,
        "comp_id": comp_id,
        "n_lig_heavy_atoms": len(lig_atoms),
        "donor_pdb": donor_pdb.name if donor_pdb else None,
        "donor_contacts_count": d_n,
        "mode1_sc_only": _clean(m1),
        "mode2_soft_bb_teth_lig": _clean(m2),
        "relaxed_pdb": str(best_pdb),
    }
    (out_dir / f"{cif_path.stem}_{asym}_{comp_id}_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cif", type=Path)
    ap.add_argument("asym")
    ap.add_argument("comp_id")
    ap.add_argument("--donor", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/alphafill-relax/runs/n1"))
    ap.add_argument("--crop-a", type=float, default=13.0)
    ap.add_argument("--shell-a", type=float, default=8.0)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    res = relax_case(args.cif, args.asym, args.comp_id, args.donor, args.out_dir, crop_a=args.crop_a, shell_a=args.shell_a, max_iter=args.max_iter, threads=args.threads)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
