import numpy as np
import matplotlib.pyplot as plt
from lr11 import F, gradF, penalty, g1, g2, fx, x0, tau

x0b = np.array([5.0, -5.0])
x_corner = np.array([3.0, -4.0])
A = np.array([[-1.0, -1.0], [0.0, 1.0], [0.0, -1.0]])
b = np.array([1.0, -2.0, 4.0])
eps = 0.01


def golden(ph, a, bb, tol):
    x1 = a + (1 - tau) * (bb - a)
    x2 = a + tau * (bb - a)
    f1, f2 = ph(x1), ph(x2)
    while bb - a > tol:
        if f1 <= f2:
            bb = x2
            x2, f2 = x1, f1
            x1 = a + (1 - tau) * (bb - a)
            f1 = ph(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (bb - a)
            f2 = ph(x2)
    return (a + bb) / 2


def line_search(phi, hmax=np.inf, delta=0.01, tol=1e-6):
    cnt = [0]

    def ph(t):
        cnt[0] += 1
        return phi(t)

    xp, x, fx_, step = 0.0, 0.0, ph(0.0), delta
    while True:
        xn = min(x + step, hmax)
        fn = ph(xn)
        if fn < fx_:
            if xn >= hmax:
                golden(ph, x, hmax, tol)
                return hmax, cnt[0]
            xp, x, fx_, step = x, xn, fn, 2 * step
        else:
            return golden(ph, xp, xn, tol), cnt[0]


def rosen(A, b, x, names, e=eps, maxit=200):
    x = np.array(x, float)
    g = A @ x - b
    if (g > 1e-9).any():
        j = np.argmax(g)
        xp = x - g[j] / (A[j] @ A[j]) * A[j]
        print(f"крок 0: x0 = {fx(x)} не в Ω, g = {g.max():.4f}, проєкція -> {fx(xp)}, F = {F(xp):.4f}")
        x = xp
    path = [x.copy()]
    I = [j for j in range(len(b)) if abs(A[j] @ x - b[j]) < 1e-9]
    nf = ng = steps = 0
    print(f"{'k':>2} {'x(k)':>20} {'I':>6} {'d':>20} {'hmax':>8} {'h':>8} {'F':>10} {'NF':>5}")
    k = 0
    while k < maxit:
        gr = gradF(x)
        ng += 1
        AI = A[I]
        P = np.eye(2) - AI.T @ np.linalg.solve(AI @ AI.T, AI) if I else np.eye(2)
        d = -P @ gr
        label = "{" + ",".join(str(names[j]) for j in I) + "}" if I else "∅"
        if np.linalg.norm(d) <= e:
            u = -np.linalg.solve(AI @ AI.T, AI @ gr) if I else np.array([])
            print(f"{k:>2} {fx(x):>20} {label:>6} {fx(d):>20} {'':>8} {'':>8} {F(x):10.4f} {nf:>5}   "
                  f"|d| = {np.linalg.norm(d):.1e}, u = {np.round(u, 4)}")
            if (u >= 0).all():
                res = np.linalg.norm(gr + AI.T @ u) if I else np.linalg.norm(gr)
                return dict(x=x, I=I, u=u, steps=steps, nf=nf, ng=ng, path=path, res=res,
                            viol=max(0.0, (A @ x - b).max()))
            j = I[int(np.argmin(u))]
            print(f"   u_{names[j]} < 0 -> відпускаємо стіну {names[j]}")
            I.remove(j)
            continue
        hmax, jhit = np.inf, None
        for j in range(len(b)):
            if j not in I and A[j] @ d > 1e-12:
                hj = (b[j] - A[j] @ x) / (A[j] @ d)
                if hj < hmax:
                    hmax, jhit = hj, j
        h, kk = line_search(lambda t: F(x + t * d), hmax)
        nf += kk
        xn = x + h * d
        if jhit is not None and abs(h - hmax) < 1e-9:
            I_new = I + [jhit]
            xn = xn - (A[jhit] @ xn - b[jhit]) / (A[jhit] @ A[jhit]) * A[jhit]
        else:
            I_new = I
        hs = f"{hmax:8.4f}" if np.isfinite(hmax) else f"{'inf':>8}"
        print(f"{k:>2} {fx(x):>20} {label:>6} {fx(d):>20} {hs} {h:8.4f} {F(xn):10.4f} {nf:>5}")
        x, I = xn, I_new
        path.append(x.copy())
        steps += 1
        k += 1
    raise RuntimeError("ліміт ітерацій")


def main():
    print(f"x0 = {fx(x0)}, x0' = {fx(x0b)}, ε = {eps}")
    print("стіни: 1) a = (-1; -1), b = 1; 2) a = (0; 1), b = -2; 3) a = (0; -1), b = 4\n")

    print("Прогін 1: стіна 1, старт x0")
    r1 = rosen(A[[0]], b[[0]], x0, [1])
    print(f"x* = {fx(r1['x'])}, F* = {F(r1['x']):.4f}, u = {np.round(r1['u'], 4)}, "
          f"|grad F + A'u| = {r1['res']:.1e}, кроків {r1['steps']}, NF = {r1['nf']}, N∇F = {r1['ng']}\n")

    print("Прогін 2: стіни 1 + 2, старт x0")
    r2 = rosen(A[[0, 1]], b[[0, 1]], x0, [1, 2])
    print(f"x* = {fx(r2['x'])}, F* = {F(r2['x']):.4f}, u = {np.round(r2['u'], 4)}, "
          f"|grad F + A'u| = {r2['res']:.1e}, кроків {r2['steps']}, NF = {r2['nf']}, N∇F = {r2['ng']}\n")

    print("Другий старт: стіна 1, старт x0'")
    r1b = rosen(A[[0]], b[[0]], x0b, [1])
    print(f"x* = {fx(r1b['x'])}, F* = {F(r1b['x']):.4f}, u = {np.round(r1b['u'], 4)}, "
          f"|grad F + A'u| = {r1b['res']:.1e}, кроків {r1b['steps']}, NF = {r1b['nf']}, N∇F = {r1b['ng']}\n")

    print("Прогін 3: стіни 1 + 3, старт у куті")
    r3 = rosen(A[[0, 2]], b[[0, 2]], x_corner, [1, 3])
    print(f"x* = {fx(r3['x'])}, F* = {F(r3['x']):.4f}, u = {np.round(r3['u'], 4)}, "
          f"|grad F + A'u| = {r3['res']:.1e}, кроків {r3['steps']}, NF = {r3['nf']}, N∇F = {r3['ng']}\n")

    p1 = penalty([g1], [], x0)
    p12 = penalty([g1, g2], [], x0)

    def pen_row(name, rows):
        return (name, len(rows), sum(r["nphi"] for r in rows), sum(r["ng"] for r in rows),
                rows[-1]["x"], max(rows[-1]["s"]), rows[-1]["F"], rows[-1]["lam"])

    def ros_row(name, r):
        return (name, r["steps"], r["nf"], r["ng"], r["x"], r["viol"], F(r["x"]), list(r["u"]))

    print("Порівняння з ЛР 11")
    print(f"{'прогін':<24} {'ітер.':>5} {'NF':>5} {'N∇F':>5} {'відповідь':>20} {'порушення':>10} {'F':>9}  lambda")
    for row in (pen_row("штраф, стіна 1", p1), ros_row("Розен, стіна 1, x0", r1),
                ros_row("Розен, стіна 1, x0'", r1b), pen_row("штраф, стіни 1+2", p12),
                ros_row("Розен, стіни 1+2, x0", r2)):
        name, n, nf, ng, x, v, f, lam = row
        print(f"{name:<24} {n:>5} {nf:>5} {ng:>5} {fx(x):>20} {v:10.2e} {f:9.4f}  "
              + "; ".join(f"{v_:.3f}" for v_ in lam))

    xs = np.linspace(-6, 8, 400)
    ys = np.linspace(-9, 5, 400)
    X, Y = np.meshgrid(xs, ys)
    Z = 2 * X ** 2 + 2 * Y ** 2 - X * Y + X + 11 * Y
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a_ in ax:
        a_.contour(X, Y, Z, 25, colors="lightgray")
        a_.plot(xs, -1 - xs, "k")
        a_.set_xlim(-6, 8)
        a_.set_ylim(-9, 5)
        a_.set_aspect("equal")
        a_.set_xlabel("x1")
    ax[0].fill_between(xs, -1 - xs, 5, color="tab:green", alpha=0.12)
    for path, lab, col in ((r1["path"], "Розен, x0", "tab:orange"), (r1b["path"], "Розен, x0'", "tab:purple")):
        p = np.array([x0 if col == "tab:orange" else x0b] + path)
        ax[0].plot(p[:, 0], p[:, 1], "o-", color=col, label=lab)
    pp = np.array([x0] + [r["x"] for r in p1])
    ax[0].plot(pp[:, 0], pp[:, 1], "o-", color="tab:blue", ms=4, label="ЛР 11, x(r)")
    ax[0].plot(*r1["x"], "k*", ms=12)
    ax[0].legend()
    ax[1].fill_between(xs, np.maximum(-1 - xs, -9), -2, where=(-1 - xs) < -2, color="tab:green", alpha=0.12)
    ax[1].axhline(-2, color="gray")
    for path, lab, col in ((r2["path"], "Розен, стіни 1+2", "tab:orange"),):
        p = np.array([x0] + path)
        ax[1].plot(p[:, 0], p[:, 1], "o-", color=col, label=lab)
    pp = np.array([x0] + [r["x"] for r in p12])
    ax[1].plot(pp[:, 0], pp[:, 1], "o-", color="tab:blue", ms=4, label="ЛР 11, x(r)")
    ax[1].plot(*r2["x"], "r*", ms=12)
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("lr12_graph.png", dpi=130)


if __name__ == "__main__":
    main()
