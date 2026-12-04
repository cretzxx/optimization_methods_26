import numpy as np
import matplotlib.pyplot as plt

tau = (5 ** 0.5 - 1) / 2
x0 = np.array([3.0, -6.0])
x_in = np.array([3.0, 0.0])
x_c2 = np.array([-3.0, 6.0])
R = 5.0
eps = 0.01


def F(x):
    return 2 * x[0] ** 2 + 2 * x[1] ** 2 - x[0] * x[1] + x[0] + 11 * x[1]


def gradF(x):
    return np.array([4 * x[0] - x[1] + 1, 4 * x[1] - x[0] + 11])


g1 = (lambda x: -1 - x[0] - x[1], lambda x: np.array([-1.0, -1.0]))
g2 = (lambda x: x[1] + 2, lambda x: np.array([0.0, 1.0]))
gc = (lambda x: R ** 2 - x[0] ** 2 - x[1] ** 2, lambda x: np.array([-2 * x[0], -2 * x[1]]))


def golden(ph, a, b, tol):
    x1 = a + (1 - tau) * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = ph(x1), ph(x2)
    while b - a > tol:
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = a + (1 - tau) * (b - a)
            f1 = ph(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = ph(x2)
    return (a + b) / 2


def line_search(phi, delta=0.01, tol=1e-6):
    cnt = [0]

    def ph(t):
        cnt[0] += 1
        return phi(t)

    f0, f1 = ph(0.0), ph(delta)
    if f1 >= f0:
        return golden(ph, 0.0, delta, tol), cnt[0]
    xp, x, fx, k = 0.0, delta, f1, 1
    while True:
        xn = x + 2 ** k * delta
        fn = ph(xn)
        if fn < fx:
            xp, x, fx, k = x, xn, fn, k + 1
        else:
            return golden(ph, xp, xn, tol), cnt[0]


def fletcher_reeves(Phi, gradPhi, x, e, maxit=3000):
    x = np.array(x, float)
    g = gradPhi(x)
    d = -g
    it, nphi, ng = 0, 0, 1
    while np.linalg.norm(g) > e:
        if it >= maxit:
            print("ліміт ітерацій досягнуто")
            break
        h, k = line_search(lambda t: Phi(x + t * d))
        nphi += k
        x = x + h * d
        gn = gradPhi(x)
        ng += 1
        it += 1
        d = -gn if it % 2 == 0 else -gn + (gn @ gn) / (g @ g) * d
        g = gn
    return x, it, nphi, ng


def sphere(Phi, gradPhi, x, e, h0=1.0, maxit=20000):
    x = np.array(x, float)
    g = gradPhi(x)
    f = Phi(x)
    it, nphi, ng = 0, 1, 1
    while np.linalg.norm(g) > e:
        if it >= maxit:
            print("ліміт ітерацій досягнуто")
            break
        d = g / np.linalg.norm(g)
        h = h0
        while True:
            xn = x - h * d
            fn = Phi(xn)
            nphi += 1
            if fn < f:
                break
            h /= 2
            if h < 1e-14:
                return x, it, nphi, ng
        x, f = xn, fn
        g = gradPhi(x)
        ng += 1
        it += 1
    return x, it, nphi, ng


def penalty(cons, eqs, x, r0=1.0, c=10.0, e=eps, e_in=eps, inner=fletcher_reeves, r_min=0.0):
    r = r0
    rows = []
    while True:
        def Phi(z):
            return (F(z) + r * (sum(max(0.0, g(z)) ** 2 for g, _ in cons)
                                + sum(h(z) ** 2 for h, _ in eqs)))

        def gradPhi(z):
            v = gradF(z)
            for g, dg in cons:
                v = v + 2 * r * max(0.0, g(z)) * dg(z)
            for h, dh in eqs:
                v = v + 2 * r * h(z) * dh(z)
            return v

        x, it, nphi, ng = inner(Phi, gradPhi, x, e_in)
        s = [max(0.0, g(x)) for g, _ in cons] + [h(x) for h, _ in eqs]
        P = sum(v * v for v in s)
        rows.append(dict(r=r, x=x.copy(), s=s, F=F(x), rP=r * P, lam=[2 * r * v for v in s],
                         it=it, nphi=nphi, ng=ng))
        if (r * P <= e and r >= r_min) or r > 1e12:
            return rows
        r *= c


def barrier(cons, x, mu0=10.0, c=10.0, e=eps, e_in=eps):
    x = np.array(x, float)
    mu = mu0
    rows = []
    while True:
        def Phi(z):
            gs = [g(z) for g, _ in cons]
            return np.inf if max(gs) >= 0 else F(z) - mu * sum(np.log(-v) for v in gs)

        def gradPhi(z):
            v = gradF(z)
            for g, dg in cons:
                v = v - mu / g(z) * dg(z)
            return v

        x, it, nphi, ng = fletcher_reeves(Phi, gradPhi, x, e_in)
        gv = [g(x) for g, _ in cons]
        rows.append(dict(mu=mu, x=x.copy(), g=gv, F=F(x), lam=[-mu / v for v in gv],
                         it=it, nphi=nphi, ng=ng))
        if mu * len(cons) <= e:
            return rows
        mu /= c


def fx(x):
    return f"({x[0]:.4f}; {x[1]:.4f})"


def totals(rows, n=None):
    rows = rows[:n]
    return len(rows), sum(r["nphi"] for r in rows), sum(r["ng"] for r in rows)


def viol(row):
    return max(row["s"])


def main():
    summary = []

    x_ref = np.array([0.5, -1.5])
    lam_ref = 4.5
    print(f"F = 2x1^2 + 2x2^2 - x1x2 + x1 + 11x2, x0 = {fx(x0)}, F(x0) = {F(x0):.4f}")
    print("безумовний мінімум (-1; -3), F = -17: порушує g1 = -1 - x1 - x2 <= 0")
    print(f"на межі g1 = 0: x* = {fx(x_ref)}, F* = {F(x_ref):.4f}, lambda = {lam_ref}\n")

    print("Частина 1: зовнішній штраф, обмеження 1")
    rows1 = penalty([g1], [], x0, r_min=1e4)
    stop1 = next(i for i, r in enumerate(rows1) if r["rP"] <= eps) + 1
    print(f"{'r':>7} {'x(r)':>20} {'g(x(r))':>9} {'F':>10} {'r*P':>9} {'2r*g':>8} {'it/NΦ':>8}")
    for i, r in enumerate(rows1):
        mark = "  <- стоп" if i + 1 == stop1 else ""
        print(f"{r['r']:7.0f} {fx(r['x']):>20} {r['s'][0]:9.5f} {r['F']:10.4f} {r['rP']:9.4f} "
              f"{r['lam'][0]:8.4f} {r['it']:>3}/{r['nphi']:<4}{mark}")
    n, a, b = totals(rows1, stop1)
    print(f"до зупинки: зовнішніх ітерацій {n}, NΦ = {a}, N∇Φ = {b}")
    print(f"x* = {fx(x_ref)}, F* = {F(x_ref):.4f}, lambda = {lam_ref}; "
          f"|x(r) - x*| = {np.linalg.norm(rows1[stop1 - 1]['x'] - x_ref):.5f}\n")
    summary.append(("штраф, обм. 1", n, a, b, rows1[stop1 - 1], rows1[stop1 - 1]["lam"][0]))

    print("Завдання 1: множник c")
    print(f"{'c':>4} {'ітер.':>6} {'r_кін':>8} {'NΦ':>6} {'N∇Φ':>5} {'порушення':>10}  x")
    for c in (2, 4, 10, 100):
        rows = penalty([g1], [], x0, c=c)
        n, a, b = totals(rows)
        print(f"{c:>4} {n:>6} {rows[-1]['r']:8.0f} {a:>6} {b:>5} {viol(rows[-1]):10.5f}  {fx(rows[-1]['x'])}")
    print()

    print("Завдання 2: внутрішній ε")
    print(f"{'ε':>6} {'ітер.':>6} {'NΦ':>6} {'N∇Φ':>5} {'x при r_кін':>22} {'|x-x*|':>8} {'порушення':>10}")
    for e_in in (0.1, 0.01, 0.001):
        rows = penalty([g1], [], x0, e_in=e_in)
        n, a, b = totals(rows)
        print(f"{e_in:>6} {n:>6} {a:>6} {b:>5} {fx(rows[-1]['x']):>22} "
              f"{np.linalg.norm(rows[-1]['x'] - x_ref):8.5f} {viol(rows[-1]):10.5f}")
    print()

    print("Завдання 3: рівність h(x) = -1 - x1 - x2 = 0")
    rows3 = penalty([], [g1], x0)
    print(f"{'r':>7} {'x(r)':>20} {'h':>9} {'F':>10} {'it/NΦ':>8} {'|x_h - x_g|':>12}")
    for r, q in zip(rows3, rows1):
        print(f"{r['r']:7.0f} {fx(r['x']):>20} {r['s'][0]:9.5f} {r['F']:10.4f} "
              f"{r['it']:>3}/{r['nphi']:<4} {np.linalg.norm(r['x'] - q['x']):12.6f}")
    n, a, b = totals(rows3)
    print(f"зовнішніх ітерацій {n}, NΦ = {a}, N∇Φ = {b}\n")
    summary.append(("рівність h = 0", n, a, b, rows3[-1], rows3[-1]["lam"][0]))

    print("Завдання 4: логарифмічний бар'єр, старт", fx(x_in), "g1 =", g1[0](x_in))
    rows4 = barrier([g1], x_in)
    print(f"{'μ':>6} {'x(μ)':>20} {'g':>10} {'F':>10} {'F-F*':>8} {'μ/(-g)':>8} {'it/NΦ':>8} {'NΦ разом':>9}")
    acc = 0
    for r in rows4:
        acc += r["nphi"]
        print(f"{r['mu']:6.3f} {fx(r['x']):>20} {r['g'][0]:10.6f} {r['F']:10.4f} {r['F'] - F(x_ref):8.4f} "
              f"{r['lam'][0]:8.4f} {r['it']:>3}/{r['nphi']:<4} {acc:>9}")
    n, a, b = totals(rows4)
    print(f"зовнішніх ітерацій {n}, NΦ = {a}, N∇Φ = {b}")
    print(f"F(x(r)) <= F* <= F(x(μ)): {rows1[stop1 - 1]['F']:.4f} <= {F(x_ref):.4f} <= {rows4[-1]['F']:.4f}\n")
    summary.append(("бар'єр", n, a, b, dict(x=rows4[-1]["x"], s=[0.0], F=rows4[-1]["F"]), rows4[-1]["lam"][0]))

    print("Завдання 5: обмеження 1 + 2")
    rows5 = penalty([g1, g2], [], x0)
    A = np.array([g1[1](x0), g2[1](x0)]).T
    x5 = np.array([1.0, -2.0])
    lam5 = np.linalg.solve(A, -gradF(x5))
    print(f"Кун-Таккер у куті {fx(x5)}: grad F = {gradF(x5)}, lambda = ({lam5[0]:.4f}; {lam5[1]:.4f}), "
          f"F* = {F(x5):.4f}")
    print(f"{'r':>7} {'x(r)':>20} {'s1':>9} {'s2':>9} {'F':>10} {'r*P':>8} {'2r*s1':>8} {'2r*s2':>8} {'it/NΦ':>8}")
    for r in rows5:
        print(f"{r['r']:7.0f} {fx(r['x']):>20} {r['s'][0]:9.5f} {r['s'][1]:9.5f} {r['F']:10.4f} {r['rP']:8.4f} "
              f"{r['lam'][0]:8.4f} {r['lam'][1]:8.4f} {r['it']:>3}/{r['nphi']:<4}")
    n, a, b = totals(rows5)
    print(f"зовнішніх ітерацій {n}, NΦ = {a}, N∇Φ = {b}\n")
    summary.append(("штраф, обм. 1+2", n, a, b, rows5[-1], rows5[-1]["lam"]))

    print(f"Завдання 6: коло x1^2 + x2^2 >= {R ** 2:.0f}")
    th = np.linspace(0, 2 * np.pi, 2000001)
    Fc = F(np.array([R * np.cos(th), R * np.sin(th)]))
    j = Fc.argmin()
    x_circ = np.array([R * np.cos(th[j]), R * np.sin(th[j])])
    loc = np.where(np.diff(np.sign(np.diff(Fc))) > 0)[0].size
    print(f"перебір по колу: локальних мінімумів {loc}, x* = {fx(x_circ)}, F* = {Fc[j]:.4f}")
    rows6 = []
    for name, st in (("старт 1", x0), ("старт 2", x_c2)):
        rows = penalty([gc], [], st)
        rows6.append(rows)
        print(f"{name} {fx(st)}, g = {gc[0](st):.2f}")
        print(f"{'r':>7} {'x(r)':>20} {'|x|':>8} {'s':>9} {'F':>10} {'r*P':>8} {'it/NΦ':>8}")
        for r in rows:
            print(f"{r['r']:7.0f} {fx(r['x']):>20} {np.linalg.norm(r['x']):8.4f} {r['s'][0]:9.5f} "
                  f"{r['F']:10.4f} {r['rP']:8.4f} {r['it']:>3}/{r['nphi']:<4}")
        n, a, b = totals(rows)
        print(f"зовнішніх ітерацій {n}, NΦ = {a}, N∇Φ = {b}")
        summary.append((f"коло, {name}", n, a, b, rows[-1], rows[-1]["lam"][0]))
    print()

    print("Завдання 7: внутрішній метод, старт", fx(x0))
    print(f"{'метод':<22} {'r':>5} {'ітер.':>6} {'NΦ':>6} {'N∇Φ':>5} {'порушення':>10}")
    for name, inner in (("сферична метрика", sphere), ("Флетчер-Рівс", fletcher_reeves)):
        for r0 in (1, 10, 100):
            row = penalty([g1], [], x0, r0=r0, e=np.inf, inner=inner)[0]
            print(f"{name:<22} {r0:>5} {row['it']:>6} {row['nphi']:>6} {row['ng']:>5} {row['s'][0]:10.5f}")
    print()

    print("Завдання 8: зведена таблиця")
    print(f"{'прогін':<17} {'ітер.':>5} {'NΦ':>5} {'N∇Φ':>5} {'відповідь':>20} {'порушення':>10} {'F':>9}  lambda")
    for name, n, a, b, row, lam in summary:
        lam = np.atleast_1d(lam)
        print(f"{name:<17} {n:>5} {a:>5} {b:>5} {fx(row['x']):>20} {max(row['s']):10.5f} {row['F']:9.4f}  "
              + "; ".join(f"{v:.3f}" for v in lam))

    xs = np.linspace(-8, 8, 400)
    ys = np.linspace(-8, 8, 400)
    X, Y = np.meshgrid(xs, ys)
    Z = 2 * X ** 2 + 2 * Y ** 2 - X * Y + X + 11 * Y
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].contour(X, Y, Z, 25, colors="lightgray")
    ax[0].plot(xs, -1 - xs, "k", label="x1 + x2 = -1")
    ax[0].axhline(-2, color="gray", label="x2 = -2")
    for rows, st, lab, col in ((rows1, x0, "штраф, обм. 1", "tab:blue"),
                               (rows5, x0, "штраф, обм. 1+2", "tab:orange"),
                               (rows4, x_in, "бар'єр", "tab:purple")):
        pts = np.array([st] + [r["x"] for r in rows])
        ax[0].plot(pts[:, 0], pts[:, 1], "o-", ms=4, color=col, label=lab)
    ax[0].plot(*x_ref, "k*", ms=12)
    ax[0].plot(*x5, "r*", ms=12)
    ax[0].set_xlim(-4, 6)
    ax[0].set_ylim(-8, 4)
    ax[0].set_xlabel("x1")
    ax[0].set_ylabel("x2")
    ax[0].legend()
    ax[0].set_aspect("equal")
    ax[1].contour(X, Y, Z, 25, colors="lightgray")
    t = np.linspace(0, 2 * np.pi, 400)
    ax[1].plot(R * np.cos(t), R * np.sin(t), "k")
    for rows, st, lab, col in ((rows6[0], x0, "старт 1", "tab:blue"), (rows6[1], x_c2, "старт 2", "tab:red")):
        pts = np.array([st] + [r["x"] for r in rows])
        ax[1].plot(pts[:, 0], pts[:, 1], "o-", ms=4, color=col, label=lab)
    ax[1].plot(*x_circ, "g*", ms=12)
    ax[1].set_xlim(-8, 8)
    ax[1].set_ylim(-8, 8)
    ax[1].set_xlabel("x1")
    ax[1].legend()
    ax[1].set_aspect("equal")
    plt.tight_layout()
    plt.savefig("lr11_graph.png", dpi=130)


if __name__ == "__main__":
    main()
