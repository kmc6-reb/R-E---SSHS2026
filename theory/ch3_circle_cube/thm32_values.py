"""정리 3.2의 오분류율 상계 R_n(s)를 계산해 3.2절의 수치(n = 100에서 1.60%, 2.35%, n = 80에서 8.4%)를 재현한다.

R_n(s) <= n/2 (1 - arcsin(L)/pi)^(n-1) + n/4 (8s/5)^(4 n^(1/3)) + 32/s^3 (1 - s^3)^((1+s) n + 4 n^(2/3)),  L = 1 - 2s - 2eps
사용법: python theory/ch3_circle_cube/thm32_values.py
"""
import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def R(n, s, eps=0.0):
    L = 1 - 2 * s - 2 * eps
    return (n / 2 * (1 - math.asin(L) / math.pi) ** (n - 1)
            + n / 4 * (8 * s / 5) ** (4 * n ** (1 / 3))
            + 32 / s ** 3 * (1 - s ** 3) ** ((1 + s) * n + 4 * n ** (2 / 3)))


if __name__ == "__main__":
    for n, s, eps in ((100, 0.370, 0.0), (100, 0.365, 0.01), (80, 0.374, 0.0)):
        print(f"n={n} s={s} eps={eps}: R_n(s) < {100 * R(n, s, eps):.2f}%")
    for eps in (0.0, 0.01):
        best = min((R(100, k / 1000, eps), k / 1000) for k in range(1, int((0.5 - eps) * 1000)))
        print(f"n=100 eps={eps}: s를 최적으로 고르면 {100 * best[0]:.2f}% (s={best[1]})")
    print("n -> inf (s=0.37):", [f"{R(n, 0.37):.2e}" for n in (64, 100, 200, 500, 1000)])
