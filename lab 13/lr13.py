import itertools
from fractions import Fraction as Fr
import numpy as np
import matplotlib.pyplot as plt

SUB = "₁₂₃₄₅"
c = [6, 5]
A = [[1, 0], [0, 1], [4, 4]]
b = [7, 3, 32]
c2 = [6, 1]


def names_for(n, m, extra=0):
    return ([f"x{SUB[i]}" for i in range(n)] + [f"s{SUB[j]}" for j in range(m)]
            + [f"a{SUB[j]}" for j in range(extra)])


def show(T, basis, names):
    print(f"{'базис':>5} " + " ".join(f"{v:>5}" for v in names) + f" {'b':>6}")
    for i, row in enumerate(T):
        label = names[basis[i]] if i < len(basis) else "Z"
        print(f"{label:>5} " + " ".join(f"{str(v):>5}" for v in row[:-1]) + f" {str(row[-1]):>6}")


def pivot(T, r, col):
    T[r] = [v / T[r][col] for v in T[r]]
    for i in range(len(T)):
        if i != r and T[i][col] != 0:
            T[i] = [a - T[i][col] * p for a, p in zip(T[i], T[r])]


def iterate(T, basis, names, rule, cols, title, path, flip=False, label="Z"):
    m = len(basis)
    k = 0
    while True:
        print(f"{title}, таблиця {k}")
        show(T, basis, names)
        x = [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(2)]
        val = -T[-1][-1] if flip else T[-1][-1]
        path.append((x, val))
        head = f"вершина ({x[0]}; {x[1]}), {label} = {val}"
        neg = [j for j in range(cols) if T[-1][j] < 0]
        if not neg:
            print(f"{head}: у рядку Z немає від'ємних -> оптимум\n")
            return "optimum"
        col = min(neg, key=lambda j: T[-1][j]) if rule == "dantzig" else min(neg)
        rows = [(T[i][-1] / T[i][col], i) for i in range(m) if T[i][col] > 0]
        if not rows:
            print(f"{head}: у стовпці {names[col]} немає додатних -> Z необмежена\n")
            return "unbounded"
        if rule == "dantzig":
            row = min(rows)[1]
        else:
            row = min(rows, key=lambda t: (t[0], basis[t[1]]))[1]
        print(f"{head}; вводимо {names[col]}, виводимо {names[basis[row]]}, елемент {T[row][col]}\n")
        pivot(T, row, col)
        basis[row] = col
        k += 1


def simplex(c, A, b, rule, title):
    m, n = len(A), len(c)
    T = [[Fr(v) for v in A[i]] + [Fr(int(i == j)) for j in range(m)] + [Fr(b[i])] for i in range(m)]
    T.append([-Fr(v) for v in c] + [Fr(0)] * m + [Fr(0)])
    basis = [n + i for i in range(m)]
    path = []
    status = iterate(T, basis, names_for(n, m), rule, n + m, title, path)
    x = [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(n)]
    return x, T[-1][-1], T[-1][n:n + m], path, status


def two_phase(c, A_ge, b_ge, A_le, b_le):
    n = len(c)
    m = 1 + len(A_le)
    names = names_for(n, m, 1)
    w = n + m
    rows = [[Fr(v) for v in A_ge[0]] + [Fr(-1)] + [Fr(0)] * len(A_le) + [Fr(1)] + [Fr(b_ge[0])]]
    for i, (a, bi) in enumerate(zip(A_le, b_le)):
        rows.append([Fr(v) for v in a] + [Fr(0)] + [Fr(int(i == j)) for j in range(len(A_le))] + [Fr(0), Fr(bi)])
    z = [-v for v in rows[0]]
    z[w] = Fr(0)
    T = rows + [z]
    basis = [w] + [n + 1 + i for i in range(len(A_le))]
    path1 = []
    iterate(T, basis, names, "dantzig", w, "Фаза 1", path1)
    if T[-1][-1] != 0:
        print("Ω порожня")
        return None
    T = [r[:w] + [r[-1]] for r in T]
    names = names[:w]
    z = [Fr(v) for v in c] + [Fr(0)] * m + [Fr(0)]
    for i, j in enumerate(basis):
        if z[j] != 0:
            z = [a - z[j] * p for a, p in zip(z, T[i])]
    T[-1] = z
    path2 = []
    print("Фаза 2: Z = -W")
    iterate(T, basis, names, "dantzig", w, "Фаза 2", path2, flip=True, label="W")
    x = [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(n)]
    return x, -T[-1][-1], path1, path2


def vertices(walls):
    pts = {}
    for (a1, b1, n1), (a2, b2, n2) in itertools.combinations(walls, 2):
        det = a1[0] * a2[1] - a1[1] * a2[0]
        if det == 0:
            continue
        x = Fr(b1 * a2[1] - a1[1] * b2, det)
        y = Fr(a1[0] * b2 - b1 * a2[0], det)
        if all(a[0] * x + a[1] * y <= bb for a, bb, _ in walls):
            pts.setdefault((x, y), set()).update([n1, n2])
    return pts


def neighbours(pts):
    keys = list(pts)
    cx = sum(float(k[0]) for k in keys) / len(keys)
    cy = sum(float(k[1]) for k in keys) / len(keys)
    keys.sort(key=lambda k: np.arctan2(float(k[1]) - cy, float(k[0]) - cx))
    return {k: (keys[i - 1], keys[(i + 1) % len(keys)]) for i, k in enumerate(keys)}


def pt(p):
    return f"({p[0]}; {p[1]})"


print("Частина 1: Z = 6x1 + 5x2 -> max, x1 <= 7, x2 <= 3, 4x1 + 4x2 <= 32, x >= 0")
print("канонічна форма: x1 + s1 = 7, x2 + s2 = 3, 4x1 + 4x2 + s3 = 32, x, s >= 0\n")

walls1 = [((-1, 0), 0, "x1 = 0"), ((0, -1), 0, "x2 = 0"), ((1, 0), 7, "x1 = 7"),
          ((0, 1), 3, "x2 = 3"), ((4, 4), 32, "4x1 + 4x2 = 32")]
V1 = vertices(walls1)
nb = neighbours(V1)
print("Вершини Ω")
print(f"{'вершина':>9} {'активні стіни':<28} {'Z':>4}  сусіди")
for p in sorted(V1, key=lambda k: (k[0], k[1])):
    z = c[0] * p[0] + c[1] * p[1]
    print(f"{pt(p):>9} {', '.join(sorted(V1[p])):<28} {str(z):>4}  {pt(nb[p][0])}, {pt(nb[p][1])}")
best = max(V1, key=lambda p: c[0] * p[0] + c[1] * p[1])
print(f"максимум за перебором: {pt(best)}, Z = {c[0] * best[0] + c[1] * best[1]}\n")

xd, zd, yd, path_d, st = simplex(c, A, b, "dantzig", "Данциг")
print(f"Данциг: x* = ({xd[0]}; {xd[1]}), Z* = {zd}, s = ({'; '.join(str(v) for v in [b[i] - sum(A[i][j] * xd[j] for j in range(2)) for i in range(3)])}), "
      f"тіньові ціни y = ({'; '.join(str(v) for v in yd)}), переходів {len(path_d) - 1}, таблиць {len(path_d)}\n")

xb, zb, yb, path_b, st = simplex(c, A, b, "bland", "Бленд")
print(f"Бленд: x* = ({xb[0]}; {xb[1]}), Z* = {zb}, переходів {len(path_b) - 1}, таблиць {len(path_b)}")
print("шляхи Данцига і Бленда:", "збігаються" if path_d == path_b else "різні")
print("Данциг:", " -> ".join(f"{pt(p[0])} Z={p[1]}" for p in path_d))
print("Бленд: ", " -> ".join(f"{pt(p[0])} Z={p[1]}" for p in path_b), "\n")

active = [j for j in range(3) if yd[j] != 0]
grad = [sum(yd[j] * A[j][i] for j in active) for i in range(2)]
print("перевірка Куна-Таккера: grad Z = sum y_j a_j по активних стінах")
print(f"({c[0]}; {c[1]}) = " + " + ".join(f"{yd[j]}*({A[j][0]}; {A[j][1]})" for j in active)
      + f" = ({grad[0]}; {grad[1]})", "ok" if grad == c else "ПОМИЛКА")
dual_lhs = [sum(A[j][i] * yd[j] for j in range(3)) for i in range(2)]
Wd = sum(b[j] * yd[j] for j in range(3))
print("двоїста задача: W = 7y1 + 3y2 + 32y3 -> min, y1 + 4y3 >= 6, y2 + 4y3 >= 5, y >= 0")
print(f"y = ({'; '.join(str(v) for v in yd)}): y1 + 4y3 = {dual_lhs[0]}, y2 + 4y3 = {dual_lhs[1]}, "
      f"W* = {Wd} = Z* = {zd}\n")

print("Частина 2: W = 6x1 + x2 -> min, x1 + x2 >= 6, x1 <= 6, x2 <= 4, x >= 0")
print("канонічна форма: x1 + x2 - s1 + a1 = 6, x1 + s2 = 6, x2 + s3 = 4\n")
x2, W2, p1, p2 = two_phase(c2, [[1, 1]], [6], [[1, 0], [0, 1]], [6, 4])
print(f"двофазний метод: x* = ({x2[0]}; {x2[1]}), W* = {W2}, переходів: фаза 1 - {len(p1) - 1}, фаза 2 - {len(p2) - 1}")
walls2 = [((-1, 0), 0, "x1 = 0"), ((0, -1), 0, "x2 = 0"), ((1, 0), 6, "x1 = 6"),
          ((0, 1), 4, "x2 = 4"), ((-1, -1), -6, "x1 + x2 = 6")]
V2 = vertices(walls2)
print("перебір вершин Ω:")
for p in sorted(V2):
    print(f"  {pt(p)}  W = {c2[0] * p[0] + c2[1] * p[1]}")
bm = min(V2, key=lambda p: c2[0] * p[0] + c2[1] * p[1])
print(f"мінімум за перебором: {pt(bm)}, W = {c2[0] * bm[0] + c2[1] * bm[1]}")

poly = sorted(V1, key=lambda k: np.arctan2(float(k[1]) - 1.6, float(k[0]) - 3.5))
px = [float(p[0]) for p in poly] + [float(poly[0][0])]
py = [float(p[1]) for p in poly] + [float(poly[0][1])]
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.fill(px, py, color="tab:green", alpha=0.15)
ax.plot(px, py, "k")
xs = np.linspace(-0.5, 9, 10)
for p in V1:
    z = c[0] * p[0] + c[1] * p[1]
    ax.plot(xs, (float(z) - c[0] * xs) / c[1], "--", color="gray", lw=0.8)
    ax.annotate(f"{pt(p)}, Z = {z}", (float(p[0]), float(p[1])), textcoords="offset points",
                xytext=(6, 6), fontsize=9)
ax.plot(px[:-1], py[:-1], "ko")
pd = np.array([[float(v) for v in p[0]] for p in path_d])
pb = np.array([[float(v) for v in p[0]] for p in path_b])
ax.plot(pd[:, 0], pd[:, 1], "o-", color="tab:blue", lw=3, label="Данциг")
ax.plot(pb[:, 0], pb[:, 1], "o--", color="tab:red", lw=1.5, label="Бленд")
ax.plot(float(xd[0]), float(xd[1]), "r*", ms=16)
ax.annotate("", xy=(1.5 + c[0] / 3, 0.5 + c[1] / 3), xytext=(1.5, 0.5),
            arrowprops=dict(arrowstyle="->", color="tab:purple", lw=2))
ax.text(3.6, 1.0, "grad Z = (6; 5)", color="tab:purple")
ax.set_xlim(-0.5, 9)
ax.set_ylim(-0.5, 5.5)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("lr13_graph.png", dpi=130)
