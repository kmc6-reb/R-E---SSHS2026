"""심장 이온채널(KCNQ1·KCNH2·SCN5A·RYR2)과 Kir2.1(KCNJ2) DMS 변이 데이터 로더.

공통 규약
 - 변이 하나 = 샘플 하나. 점군 = 변이 위치 Cα 중심 반경 18 Å의 Cα(4량체 조립체 포함), 가중 알파 복합체(가중치 = 잔기 부피 환산 반지름²,
   변이 위치는 치환 아미노산). 그 persistence diagram(H0/H1/H2)을 `diagrams`로 돌려준다.
 - vanilla 특징(구 baseline B) 5개: 조립체 무게중심까지 거리, 반경 18 Å 이웃 수, 부피·소수성·전하 변화량.
 - 라벨 y: 이온채널 = 병원성 1 / 양성 0. Kir2.1 = 표면발현 점수가 전체 missense 변이의 하위 20% 이하이면 1('발현 저하').
 - 위치 블록 groups = pos // 20 (인접 변이의 점군 중복에 의한 누수 방지용 교차검증 단위).
캐시: 이온채널 = data/processed/honest_features_r18.npz + ion_eda/diagrams.npz, Kir2.1 = data/processed/dms_eda/kir21_ml_diagrams.npz.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
RAW_DMS = RAW / "dms"
RADIUS = 18.0
ION_GENES = ("KCNQ1", "KCNH2", "SCN5A", "RYR2")
DATASETS = ION_GENES + ("Kir2.1",)
LABEL_NAMES = {
    "ion": {1: "Pathogenic", 0: "Benign"},
    "Kir2.1": {1: "Low expression (bottom 20%)", 0: "Other variants"},
}
KIR_Q = 0.20           # Kir2.1 라벨: 변이 점수 하위 20%
KIR_MIN_VAR = 10       # 위치당 치환 수 하한
T3 = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G", His="H", Ile="I", Leu="L", Lys="K", Met="M", Phe="F", Pro="P", Ser="S", Thr="T", Trp="W", Tyr="Y", Val="V")
_PAT = re.compile(r"^p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})$")
_EXCL = {"del", "Ter", "ins", "dup"}


@dataclass
class Data:
    name: str
    y: np.ndarray            # (n,) 0/1
    pos: np.ndarray          # (n,) 잔기 번호
    vanilla: np.ndarray      # (n, 5)
    diagrams: tuple          # (d0, d1, d2): 각 (n,) 객체 배열, 원소 = (k,2) birth/death
    label_names: dict

    @property
    def groups(self):
        return self.pos // 20


def obj_array(items):
    out = np.empty(len(items), dtype=object)
    for i, it in enumerate(items):
        out[i] = it
    return out


# ------------------------------------------------------------------------------ 이온채널
def load_ion(gene: str) -> Data:
    d = np.load(PROC / "honest_features_r18.npz", allow_pickle=True)
    d = {k: d[k] for k in ("gene", "y", "pos", "X_b")}
    z = np.load(PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
    z = {k: z[k] for k in ("d0", "d1", "d2", "ok")}
    idx = np.where((d["gene"] == gene) & z["ok"])[0]
    return Data(gene, d["y"][idx].astype(int), d["pos"][idx].astype(int), d["X_b"][idx].astype(float),
                tuple(obj_array([z[k][i] for i in idx]) for k in ("d0", "d1", "d2")), LABEL_NAMES["ion"])


# ------------------------------------------------------------------------------ Kir2.1
def download_kir21():
    """MaveDB 점수(urn:mavedb:00000660-a-1), 사람 Kir2.1 구조 7ZDZ, UniProt 서열(사람 P63252, 마우스 P35561)을 data/raw/dms/에 받는다."""
    RAW_DMS.mkdir(parents=True, exist_ok=True)

    def fetch(url, dest):
        if dest.exists() and dest.stat().st_size > 0:
            return
        dest.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read())
    urn = "urn:mavedb:00000660-a-1"
    fetch(f"https://api.mavedb.org/api/v1/score-sets/{urn}/scores", RAW_DMS / "kir21_surface_scores.csv")
    meta = json.load(urllib.request.urlopen(f"https://api.mavedb.org/api/v1/score-sets/{urn}", timeout=60))
    (RAW_DMS / "kir21_surface_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (RAW_DMS / "kir21_surface_target.fa").write_text(">kir21_surface\n" + meta["targetGenes"][0]["targetSequence"]["sequence"] + "\n")
    fetch("https://files.rcsb.org/download/7ZDZ.pdb", RAW_DMS / "7ZDZ.pdb")
    fetch("https://rest.uniprot.org/uniprotkb/P63252.fasta", RAW_DMS / "P63252_human_KCNJ2.fa")
    fetch("https://rest.uniprot.org/uniprotkb/P35561.fasta", RAW_DMS / "P35561_mouse_Kcnj2.fa")


def _read_scores():
    df = pd.read_csv(RAW_DMS / "kir21_surface_scores.csv").dropna(subset=["score"])
    rows = []
    for h, s in zip(df.hgvs_pro.astype(str), df.score):
        m = _PAT.match(h)
        if m and m.group(3) not in _EXCL and m.group(3) in T3:
            rows.append((int(m.group(2)), T3[m.group(3)], float(s)))
    return pd.DataFrame(rows, columns=["pos", "mut", "s"])


def _kir_map():
    """DMS 라이브러리 번호(마우스 서열 + 태그 삽입) -> 사람 KCNJ2(=7ZDZ) 번호. 두 서열의 WT 잔기가 같은 위치만."""
    from Bio import Align, SeqIO
    tg = json.load(open(RAW_DMS / "kir21_surface_meta.json", encoding="utf-8"))["targetGenes"][0]["targetSequence"]["sequence"]
    mouse = str(next(SeqIO.parse(RAW_DMS / "P35561_mouse_Kcnj2.fa", "fasta")).seq)
    human = str(next(SeqIO.parse(RAW_DMS / "P63252_human_KCNJ2.fa", "fasta")).seq)
    al = Align.PairwiseAligner(); al.mode = "global"; al.open_gap_score = -5; al.extend_gap_score = -0.5
    al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")

    def pairs(a, b):
        aln = al.align(a, b)[0]
        return {i1 + 1: i2 + 1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for i1, i2 in zip(range(s1, e1), range(s2, e2)) if a[i1] == b[i2]}
    t2m, m2h = pairs(tg, mouse), pairs(mouse, human)
    return {tp: m2h[t2m[tp]] for tp in t2m if t2m[tp] in m2h}


def _kir_structure():
    from tda.assembly import load_assembly
    asm = load_assembly(RAW_DMS / "7ZDZ.pdb", "A", ["A", "B", "C", "D"])
    S = dict(copy=np.array([a[0] for a in asm]), res=np.array([a[1] for a in asm]), aa=np.array([a[2] for a in asm]), xyz=np.stack([a[3] for a in asm]))
    S["idx"] = {r: i for i, (c, r) in enumerate(zip(S["copy"], S["res"])) if c == "A"}
    return S


_S = {}


def _diagram_task(args):
    from tda.persistence import compute_persistence
    from tda.residue_properties import residue_radius
    if "S" not in _S:
        _S["S"] = _kir_structure()
    S, out = _S["S"], []
    for pos, mut in args:
        i = S["idx"][pos]
        sel = np.where(np.linalg.norm(S["xyz"] - S["xyz"][i], axis=1) <= RADIUS)[0]
        w = np.array([residue_radius(mut if j == i else S["aa"][j]) ** 2 for j in sel])
        try:
            dg = compute_persistence(S["xyz"][sel], max_dim=2, weights=w)
            out.append((dg[0], dg[1], dg[2]))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def load_kir21(workers: int = 8) -> Data:
    from tda.residue_properties import charge_change, hydrophobicity_change, volume_change
    if not (RAW_DMS / "kir21_surface_scores.csv").exists():
        download_kir21()
    S, mp, sc = _kir_structure(), _kir_map(), _read_scores()
    sc = sc[sc.pos.isin(mp)].copy(); sc["pos"] = sc.pos.map(mp)
    npos = sc.groupby("pos").size()
    sc = sc[sc.pos.isin(npos[npos >= KIR_MIN_VAR].index) & sc.pos.isin(list(S["idx"]))].reset_index(drop=True)
    sc["wt"] = [S["aa"][S["idx"][int(p)]] for p in sc.pos]
    sc = sc[sc.wt != sc.mut].reset_index(drop=True)
    key = np.array([f"{p}_{m}" for p, m in zip(sc.pos, sc.mut)])
    cache = PROC / "dms_eda" / "kir21_ml_diagrams.npz"
    if cache.exists() and len(np.load(cache, allow_pickle=True)["key"]) == len(key) and (np.load(cache, allow_pickle=True)["key"] == key).all():
        z = np.load(cache, allow_pickle=True); d0, d1, d2, ok = z["d0"], z["d1"], z["d2"], z["ok"]
    else:
        tasks = [list(zip(sc.pos.astype(int)[s:s + 40], sc.mut[s:s + 40])) for s in range(0, len(sc), 40)]
        res = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_diagram_task, tasks):
                res += r
        ok = np.array([r is not None for r in res])
        d0, d1, d2 = (obj_array([r[k] if r is not None else np.zeros((0, 2)) for r in res]) for k in range(3))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, key=key, d0=d0, d1=d1, d2=d2, ok=ok)
    sc = sc[ok].reset_index(drop=True); d0, d1, d2 = d0[ok], d1[ok], d2[ok]
    pos = sc.pos.values.astype(int)
    y = (sc.s.values <= np.quantile(sc.s.values, KIR_Q)).astype(int)
    xyz = S["xyz"]; cen = xyz.mean(0); B = []
    for p, w_, m_ in zip(pos, sc.wt, sc.mut):
        i = S["idx"][int(p)]; dd = np.linalg.norm(xyz - xyz[i], axis=1)
        B.append([np.linalg.norm(xyz[i] - cen), (dd <= RADIUS).sum() - 1, volume_change(w_, m_), hydrophobicity_change(w_, m_), charge_change(w_, m_)])
    return Data("Kir2.1", y, pos, np.array(B, float), (d0, d1, d2), LABEL_NAMES["Kir2.1"])


def load(name: str) -> Data:
    return load_kir21() if name == "Kir2.1" else load_ion(name)
