"""GNM(Gaussian Network Model) 기반 열적 유동(thermal fluctuation) 일치 구조 섭동.

이론적 근거(참고 문서: docs/gnm/GNM_TDA_연구_파이프라인_2_Calpha_only_260828_171121.pdf, docs/gnm/Del R 찾기.pdf):
  - Bahar, Atilgan, Erman (1997) "Direct Evaluation of Thermal Fluctuations in Proteins Using a Single-Parameter
    Harmonic Potential", Folding and Design 2(3), 173-181 — GNM 원 논문.
  - Haliloglu, Bahar, Erman (1997) "Gaussian Dynamics of Folded Proteins", PRL 79, 3090 — 공분산 구조의 이론적 배경.
  - <ΔR_i·ΔR_j> = (3k_BT/γ)[Γ+]_ij  (isotropic GNM fluctuation 공식)
  - Γ: contact cutoff 기반 Kirchhoff(그래프 Laplacian) 행렬, Γ+: 0-모드(전체 병진) 제외한 pseudoinverse.

임의의 랜덤 noise가 아니라, 단백질의 실제 접촉망(contact topology)이 만드는 상관된
(correlated) 변위를 재현한다 — 강체로 연결된 부분은 같이 움직이고, 유연한 루프는 더 크게
흔들리는 식으로, 진짜 열적 요동과 같은 공분산 구조를 가진다.

γ/T의 절대값 대신 목표 RMSD로 직접 scale을 맞춘다(문서의 "방법 4") — B-factor 같은 정답
타겟이 없는 우리 상황에서 leakage 없이 가장 안전한 선택.

섭동 샘플링 방식 두 가지 (docs/gnm/ 의 증명·리뷰와 연결):
  - 주 실험 `sample_fixed_scale` / `sample_iid_fixed_scale`: 스케일 s를 샘플링 전에 고정(기대 제곱 RMSD = rho0^2).
    변위가 가우시안 그대로이므로 증명의 확률 상한이 그대로 적용된다.
  - 보조 `sample`(옛 방식): 표본마다 RMSD를 정확히 rho0로 재조정. 변위가 더 이상 가우시안이 아니라 기존 상한이 그대로는
    성립하지 않는다(증명 부록 A의 보정판 필요). "같은 크기에서 GNM과 iid 비교"를 하는 보조 실험에만 쓴다.
사용한 모드(0-모드는 모두 제외, RYR2는 저주파 n_modes개로 절단)의 공분산 C에 대해 trC, r_eff를 `GNMModel`이 노출한다.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.linalg


def build_kirchhoff(coords: np.ndarray, cutoff: float = 7.5) -> np.ndarray:
    """Cα 좌표(N,3)에서 Kirchhoff(그래프 Laplacian) 행렬 Γ(N,N)을 만든다."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist <= cutoff).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    Gamma = -adj
    np.fill_diagonal(Gamma, adj.sum(axis=1))
    return Gamma


def gnm_modes(Gamma: np.ndarray, zero_tol_ratio: float = 1e-6):
    """고유분해 후 0-모드(전체 병진, 연결된 성분 수만큼 존재)를 제외한 (eigenvalues, eigenvectors) 반환.

    원 설계 문서는 "0-모드가 정확히 1개"를 강제로 assert했는데, 우리처럼 여러 서브유닛이
    약하게 연결된 큰 조립체에서는 깨지기 쉬워 더 견고하게(최대 고유값 대비 상대 tolerance)
    처리한다. 연결 성분이 여러 개면 0-모드도 그만큼 여러 개인 게 정상이라 에러 대신 로그만 남김.
    """
    eigenvalues, U = np.linalg.eigh(Gamma)
    tol = zero_tol_ratio * eigenvalues.max()
    nonzero = eigenvalues > tol
    n_zero = int((~nonzero).sum())
    if n_zero < 1:
        raise ValueError("0-모드가 하나도 없음 — Kirchhoff 행렬 계산 오류 가능성")
    return eigenvalues[nonzero], U[:, nonzero], n_zero


class GNMModel:
    """유전자(구조)당 한 번만 고유분해(O(N^3), 가장 비싼 연산)를 수행하고 캐싱해,
    여러 RMSD·여러 replicate 샘플링을 값싸게 반복할 수 있게 한다.

    RYR2처럼 매우 큰 조립체(수만 원자)는 완전 고유분해가 비현실적으로 느려서
    (O(N^3)), n_modes를 지정하면 가장 낮은 주파수(저주파, 가장 큰 협동적 운동을
    지배하는) 모드 n_modes개만 sparse ARPACK(shift-invert)로 구해 근사한다.
    ENM 문헌에서 저주파 모드 수십~수백 개가 전체 유동의 대부분을 설명한다는 것은
    잘 알려진 사실(예: Bahar & Rader 2005 review)이라 물리적으로도 defensible한 근사.
    """

    def __init__(self, coords: np.ndarray, cutoff: float = 7.5, n_modes: int | None = None):
        self.coords = coords
        Gamma = build_kirchhoff(coords, cutoff)
        if n_modes is None or coords.shape[0] <= n_modes + 5:
            self.eigenvalues, self.U, self.n_zero = gnm_modes(Gamma)
        else:
            # shift-invert로 0 근처(가장 작은) 고유값 n_modes+여유분을 구한 뒤 0-모드 제외
            sparse_Gamma = scipy.sparse.csr_matrix(Gamma)
            k = n_modes + 3
            eigenvalues, U = scipy.sparse.linalg.eigsh(sparse_Gamma, k=k, sigma=1e-8, which="LM")
            order = np.argsort(eigenvalues)
            eigenvalues, U = eigenvalues[order], U[:, order]
            tol = 1e-6 * eigenvalues.max()
            nonzero = eigenvalues > tol
            self.n_zero = int((~nonzero).sum())
            self.eigenvalues, self.U = eigenvalues[nonzero][:n_modes], U[:, nonzero][:, :n_modes]
        self._inv_sqrt_lambda_U = self.U / np.sqrt(self.eigenvalues)
        # 실제 사용한 모드의 공분산 C = U_K Λ_K^-1 U_K^T 에 대한 요약량 (고정 스케일·RMSD 집중도·증명의 상수에 쓰임)
        self.n_nodes = int(coords.shape[0])
        self.trC = float((1.0 / self.eigenvalues).sum())
        self.trC2 = float((1.0 / self.eigenvalues ** 2).sum())
        self.r_eff = self.trC ** 2 / self.trC2  # Var(RMSD^2)/E[RMSD^2]^2 = 2/(3 r_eff)
        self._C_diag = None

    def sample_unit(self, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Xi = rng.standard_normal((self.U.shape[1], 3))
        return self._inv_sqrt_lambda_U @ Xi  # (N,3), s=1 기준

    def sample(self, target_rmsd: float, seed: int | None = None) -> np.ndarray:
        """Δ는 s에 선형이므로(Δ=s·Δ_unit) RMSD(s)도 선형 — 반복 탐색 없이 한 번의
        unit-scale 샘플링 후 선형 재조정으로 정확히 목표 RMSD를 맞춘다."""
        delta_unit = self.sample_unit(seed)
        rmsd_unit = np.sqrt((delta_unit ** 2).sum(axis=1).mean())
        if rmsd_unit == 0:
            raise ValueError("unit perturbation RMSD가 0 — 모드가 없음")
        return (target_rmsd / rmsd_unit) * delta_unit


def _gnm_fixed_scale_methods():
    """GNMModel에 고정 스케일 샘플링과 국소 공분산 진단 메서드를 붙인다(클래스 본문을 길게 만들지 않으려는 분리)."""

    def scale_for_rmsd(self, rho0: float) -> float:
        """고정 스케일 s = rho0 * sqrt(N / (3 tr C)). 정렬 없이 계산한 RMSD에 대해 E[RMSD^2] = 3 s^2 tr(C) / N = rho0^2.
        (E[RMSD] = rho0 는 아니다. 표본마다의 재조정은 하지 않으므로 변위는 가우시안 그대로다.)"""
        return float(rho0 * np.sqrt(self.n_nodes / (3.0 * self.trC)))

    def sample_fixed_scale(self, rho0: float, seed: int | None = None) -> np.ndarray:
        """주 실험용 섭동: Δ = s · U_K Λ_K^-1/2 Z, Z ~ N(0, I) (좌표축 3개 독립). 반환 (N, 3)."""
        rng = np.random.default_rng(seed)
        return self.scale_for_rmsd(rho0) * (self._inv_sqrt_lambda_U @ rng.standard_normal((self.U.shape[1], 3)))

    @property
    def C_diag(self) -> np.ndarray:
        if self._C_diag is None:
            self._C_diag = (self.U ** 2 / self.eigenvalues).sum(axis=1)
        return self._C_diag

    def local_cov(self, idx: np.ndarray) -> np.ndarray:
        """C의 국소 주부분행렬 C_L (idx = 원본에서 고른 국소 잔기 인덱스)."""
        A = self._inv_sqrt_lambda_U[idx]
        return A @ A.T

    def local_c_stars(self, idx: np.ndarray) -> tuple[float, float]:
        """(c_*, c~_*) = (max_i C_ii, max_i (P C_L P)_ii), P = I - 11^T/n (국소 평균 변위를 뺀 중심화)."""
        CL = self.local_cov(idx)
        centered = np.diag(CL) - 2.0 * CL.mean(axis=1) + CL.mean()
        return float(np.diag(CL).max()), float(centered.max())

    GNMModel.scale_for_rmsd = scale_for_rmsd
    GNMModel.sample_fixed_scale = sample_fixed_scale
    GNMModel.C_diag = C_diag
    GNMModel.local_cov = local_cov
    GNMModel.local_c_stars = local_c_stars


_gnm_fixed_scale_methods()


def sample_iid_fixed_scale(n_nodes: int, rho0: float, seed: int | None = None) -> np.ndarray:
    """iid 대조군(C = I): s = rho0 / sqrt(3) 로 고정, Δ = s Z. E[RMSD^2] = rho0^2. 반환 (N, 3)."""
    return (rho0 / np.sqrt(3.0)) * np.random.default_rng(seed).standard_normal((n_nodes, 3))


def displacement_rmsd(delta: np.ndarray) -> float:
    """정렬(superposition) 없이 계산한 변위 RMSD."""
    return float(np.sqrt((delta ** 2).sum(axis=1).mean()))


def eta(R: float, r_star: float) -> float:
    """가중 alpha 함수의 sup 차이 상한(부호 있는 제곱근 척도): R + 2 sqrt(r_* R). PL 차이의 상한이기도 하다."""
    return float(R + 2.0 * np.sqrt(r_star * R))


def gaussian_norm_factor(n: int, delta: float) -> float:
    """sqrt(3) + sqrt(2 log(n / delta)): n개 점의 3차원 가우시안 노름이 확률 1-delta 이상으로 s·sqrt(c)·(이 값) 이하."""
    return float(np.sqrt(3.0) + np.sqrt(2.0 * np.log(n / delta)))


def sample_gnm_perturbation(coords: np.ndarray, target_rmsd: float, cutoff: float = 7.5, seed: int | None = None) -> np.ndarray:
    """1회성 헬퍼(내부적으로 GNMModel을 새로 만듦). 여러 번 호출할 땐 GNMModel을 직접 재사용할 것."""
    return GNMModel(coords, cutoff).sample(target_rmsd, seed)


def sample_iid_gaussian_perturbation(coords: np.ndarray, target_rmsd: float, seed: int | None = None) -> np.ndarray:
    """대조군: 잔기 간 상관관계 없는 iid Gaussian noise, 동일 RMSD로 스케일 맞춤.

    GNM perturbation과 비교해 "구조의 접촉망이 만드는 상관된 변위"가 실제로 의미 있는지
    (단순히 좌표를 흔든 효과와 다른지) 판단하는 대조 실험용.
    """
    rng = np.random.default_rng(seed)
    N = coords.shape[0]
    delta_unit = rng.standard_normal((N, 3))
    rmsd_unit = np.sqrt((delta_unit ** 2).sum(axis=1).mean())
    scale = target_rmsd / rmsd_unit
    return scale * delta_unit
