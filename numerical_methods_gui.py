"""
Numerical Methods GUI Calculator  ─  Enhanced with Plots
Covers:
  - Root Finding     : Bisection, Newton-Raphson, Secant
  - Linear Systems   : Gaussian Elimination, LU Decomposition, Jacobi, Gauss-Seidel
  - Interpolation    : Lagrange, Newton's Divided Difference
  - Differentiation  : Forward, Backward, Central Difference

New in v2:
  - Embedded matplotlib plots for every method
  - Root finding: f(x) curve + root marker + convergence error plot
  - Interpolation: data points + polynomial curve + interpolated point
  - Differentiation: f(x) curve + tangent line at x + truncation error vs h
  - Linear systems (iterative): convergence error plot per iteration
"""

import tkinter as tk
from tkinter import ttk, scrolledtext
import math
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ═══════════════════════════════════════════════
#  THEME CONSTANTS
# ═══════════════════════════════════════════════
DARK_BG  = "white"
PANEL_BG = "#1a1d2e"
CARD_BG  = "#252840"
ACCENT   = "#6c63ff"
ACCENT2  = "#00d4aa"
TEXT     = "#e8e9f3"
SUBTEXT  = "#9899b0"
ENTRY_BG = "#1e2133"
BORDER   = "#3a3d5c"
SUCCESS  = "#00d4aa"
ERROR    = "#ff6b6b"
PLOT_BG  = "#12141f"
PLOT_AX  = "#1e2133"
GOLD     = "#f5c842"
CYAN     = "#00d4aa"
PURPLE   = "#6c63ff"
PINK     = "#ff6b9d"

FONT_TITLE = ("Courier New", 20, "bold")
FONT_HEAD  = ("Courier New", 11, "bold")
FONT_LABEL = ("Courier New", 10)
FONT_ENTRY = ("Courier New", 10)
FONT_RESULT= ("Courier New", 9)
FONT_BTN   = ("Courier New", 11, "bold")


# ═══════════════════════════════════════════════
#  NUMERICAL METHODS
# ═══════════════════════════════════════════════

def safe_eval(expr, x):
    allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    allowed.update({"x": x, "e": math.e, "pi": math.pi})
    return eval(expr, {"__builtins__": {}}, allowed)


# ── Root Finding ──────────────────────────────────────────────────────────────

def bisection(f_str, a, b, tol=1e-6, max_iter=100):
    steps, errors, midpoints = [], [], []
    fa = safe_eval(f_str, a)
    fb = safe_eval(f_str, b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")
    for i in range(1, max_iter + 1):
        c  = (a + b) / 2
        fc = safe_eval(f_str, c)
        err = abs(b - a) / 2
        midpoints.append(c)
        errors.append(err)
        steps.append(f"Iter {i:3d}: a={a:.6f}, b={b:.6f}, c={c:.6f}, f(c)={fc:.6e}, err={err:.2e}")
        if abs(fc) < tol or err < tol:
            steps.append(f"\n✔ Root ≈ {c:.10f}  (after {i} iterations)")
            return c, steps, errors, midpoints
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    raise ValueError("Bisection did not converge.")


def newton_raphson(f_str, df_str, x0, tol=1e-6, max_iter=100):
    steps, errors, iterates = [], [], [x0]
    x = x0
    for i in range(1, max_iter + 1):
        fx  = safe_eval(f_str, x)
        dfx = safe_eval(df_str, x)
        if dfx == 0:
            raise ValueError("Derivative is zero.")
        x_new = x - fx / dfx
        err = abs(x_new - x)
        errors.append(err)
        iterates.append(x_new)
        steps.append(f"Iter {i:3d}: x={x:.8f}, f(x)={fx:.6e}, f'(x)={dfx:.6e}, x_new={x_new:.8f}, err={err:.2e}")
        if err < tol:
            steps.append(f"\n✔ Root ≈ {x_new:.10f}  (after {i} iterations)")
            return x_new, steps, errors, iterates
        x = x_new
    raise ValueError("Newton-Raphson did not converge.")


def secant(f_str, x0, x1, tol=1e-6, max_iter=100):
    steps, errors, iterates = [], [], [x0, x1]
    for i in range(1, max_iter + 1):
        f0 = safe_eval(f_str, x0)
        f1 = safe_eval(f_str, x1)
        if f1 - f0 == 0:
            raise ValueError("Division by zero.")
        x2  = x1 - f1 * (x1 - x0) / (f1 - f0)
        err = abs(x2 - x1)
        errors.append(err)
        iterates.append(x2)
        steps.append(f"Iter {i:3d}: x0={x0:.8f}, x1={x1:.8f}, x2={x2:.8f}, err={err:.2e}")
        if err < tol:
            steps.append(f"\n✔ Root ≈ {x2:.10f}  (after {i} iterations)")
            return x2, steps, errors, iterates
        x0, x1 = x1, x2
    raise ValueError("Secant did not converge.")


# ── Linear Systems ────────────────────────────────────────────────────────────

def parse_matrix(text):
    rows = [list(map(float, l.split())) for l in text.strip().splitlines() if l.strip()]
    return np.array(rows, dtype=float)


def gaussian_elimination(Ab_text):
    Ab = parse_matrix(Ab_text); n = Ab.shape[0]
    steps = [f"Augmented Matrix:\n{np.round(Ab,4)}\n"]
    for col in range(n):
        pivot = np.argmax(abs(Ab[col:, col])) + col
        Ab[[col, pivot]] = Ab[[pivot, col]]
        for row in range(col + 1, n):
            if Ab[col, col] == 0: raise ValueError("Zero pivot.")
            f = Ab[row, col] / Ab[col, col]
            Ab[row] -= f * Ab[col]
            steps.append(f"Elim row {row+1} via row {col+1}, factor={f:.4f}")
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (Ab[i,-1] - np.dot(Ab[i,i+1:n], x[i+1:n])) / Ab[i,i]
    steps.append("\n✔ Solution:")
    for i, xi in enumerate(x): steps.append(f"  x{i+1} = {xi:.8f}")
    return x, steps, None


def lu_decomposition(Ab_text):
    Ab = parse_matrix(Ab_text); n = Ab.shape[0]
    A, b = Ab[:, :n].copy(), Ab[:, n].copy()
    L, U = np.eye(n), A.copy()
    steps = ["LU Decomposition:\n"]
    for col in range(n):
        for row in range(col+1, n):
            if U[col,col] == 0: raise ValueError("Zero pivot.")
            f = U[row,col] / U[col,col]; L[row,col] = f; U[row] -= f * U[col]
    steps += [f"L =\n{np.round(L,4)}\n", f"U =\n{np.round(U,4)}\n"]
    y = np.zeros(n)
    for i in range(n): y[i] = b[i] - np.dot(L[i,:i], y[:i])
    x = np.zeros(n)
    for i in range(n-1,-1,-1): x[i] = (y[i] - np.dot(U[i,i+1:], x[i+1:])) / U[i,i]
    steps.append("✔ Solution:")
    for i, xi in enumerate(x): steps.append(f"  x{i+1} = {xi:.8f}")
    return x, steps, None


def jacobi(Ab_text, tol=1e-6, max_iter=100):
    Ab = parse_matrix(Ab_text); n = Ab.shape[0]
    A, b = Ab[:, :n], Ab[:, n]
    x, steps, errors = np.zeros(n), [], []
    for it in range(1, max_iter+1):
        x_new = np.array([(b[i] - sum(A[i,j]*x[j] for j in range(n) if j!=i)) / A[i,i] for i in range(n)])
        err = np.max(np.abs(x_new - x)); errors.append(err)
        steps.append(f"Iter {it:3d}: x={np.round(x_new,6)}  err={err:.2e}")
        x = x_new
        if err < tol: steps.append(f"\n✔ Converged after {it} iterations."); break
    else: steps.append("\n⚠ Max iterations reached.")
    for i, xi in enumerate(x): steps.append(f"  x{i+1} = {xi:.8f}")
    return x, steps, errors


def gauss_seidel(Ab_text, tol=1e-6, max_iter=100):
    Ab = parse_matrix(Ab_text); n = Ab.shape[0]
    A, b = Ab[:, :n], Ab[:, n]
    x, steps, errors = np.zeros(n), [], []
    for it in range(1, max_iter+1):
        x_old = x.copy()
        for i in range(n): x[i] = (b[i] - sum(A[i,j]*x[j] for j in range(n) if j!=i)) / A[i,i]
        err = np.max(np.abs(x - x_old)); errors.append(err)
        steps.append(f"Iter {it:3d}: x={np.round(x,6)}  err={err:.2e}")
        if err < tol: steps.append(f"\n✔ Converged after {it} iterations."); break
    else: steps.append("\n⚠ Max iterations reached.")
    for i, xi in enumerate(x): steps.append(f"  x{i+1} = {xi:.8f}")
    return x, steps, errors


# ── Interpolation ─────────────────────────────────────────────────────────────

def parse_points(text):
    data = [list(map(float, l.split())) for l in text.strip().splitlines() if l.strip()]
    xs, ys = zip(*[(r[0], r[1]) for r in data if len(r) >= 2])
    return np.array(xs), np.array(ys)


def lagrange(points_text, x_val):
    xs, ys = parse_points(points_text)
    n, result, steps = len(xs), 0.0, [f"Lagrange Interpolation at x = {x_val}\n"]
    for i in range(n):
        Li, terms = 1.0, []
        for j in range(n):
            if j != i:
                Li *= (x_val - xs[j]) / (xs[i] - xs[j])
                terms.append(f"(x-{xs[j]:.3f})/({xs[i]:.3f}-{xs[j]:.3f})")
        steps.append(f"L{i}(x) = {'·'.join(terms)} = {Li:.6f}")
        steps.append(f"  → {Li:.6f} × {ys[i]:.6f} = {Li*ys[i]:.6f}")
        result += Li * ys[i]
    steps.append(f"\n✔ P({x_val}) ≈ {result:.10f}")
    return result, steps, xs, ys


def newton_divided_diff(points_text, x_val):
    xs, ys = parse_points(points_text); n = len(xs)
    table = np.zeros((n, n)); table[:, 0] = ys
    steps = ["Divided Difference Table:\n"]
    for j in range(1, n):
        for i in range(n - j):
            table[i,j] = (table[i+1,j-1] - table[i,j-1]) / (xs[i+j] - xs[i])
    for i in range(n):
        steps.append("Row {}: {}".format(i, "  ".join(f"{table[i,j]:10.6f}" for j in range(n-i))))
    coeffs = [table[0, j] for j in range(n)]
    result, product = coeffs[0], 1.0
    for k in range(1, n): product *= (x_val - xs[k-1]); result += coeffs[k] * product
    steps.append(f"\n✔ P({x_val}) ≈ {result:.10f}")
    return result, steps, xs, ys


# ── Differentiation ───────────────────────────────────────────────────────────

def numerical_diff(f_str, x_val, h, method):
    steps = [f"f(x) = {f_str}   x = {x_val},  h = {h}\n"]
    fx = safe_eval(f_str, x_val)
    if method == "Forward":
        fxh = safe_eval(f_str, x_val + h); deriv = (fxh - fx) / h
        steps += [f"f(x)   = {fx:.8f}", f"f(x+h) = {fxh:.8f}",
                  f"f'(x) ≈ [f(x+h)-f(x)]/h = {deriv:.8f}"]
    elif method == "Backward":
        fxh = safe_eval(f_str, x_val - h); deriv = (fx - fxh) / h
        steps += [f"f(x)   = {fx:.8f}", f"f(x-h) = {fxh:.8f}",
                  f"f'(x) ≈ [f(x)-f(x-h)]/h = {deriv:.8f}"]
    else:
        fxph = safe_eval(f_str, x_val + h); fxmh = safe_eval(f_str, x_val - h)
        deriv = (fxph - fxmh) / (2 * h)
        steps += [f"f(x+h) = {fxph:.8f}", f"f(x-h) = {fxmh:.8f}",
                  f"f'(x) ≈ [f(x+h)-f(x-h)]/(2h) = {deriv:.8f}"]
    steps.append(f"\n✔ f'({x_val}) ≈ {deriv:.10f}")
    return deriv, steps


# ═══════════════════════════════════════════════
#  PLOT HELPERS
# ═══════════════════════════════════════════════

def make_figure(rows=1, cols=1, h=3.5):
    fig = Figure(figsize=(8.5, h), facecolor=PLOT_BG)
    axes = []
    for i in range(rows * cols):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.set_facecolor(PLOT_AX)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, linestyle="--", alpha=0.6)
        axes.append(ax)
    fig.tight_layout(pad=2)
    return fig, axes


def embed_figure(fig, parent):
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return canvas


def _style_ax(ax):
    ax.set_facecolor(PLOT_AX)
    ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.6)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.tick_params(colors=SUBTEXT, labelsize=7)


# ═══════════════════════════════════════════════
#  MAIN APPLICATION
# ═══════════════════════════════════════════════

class NumericalCalculator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Numerical Methods Calculator  —  HUE · Faculty of AI")
        self.configure(bg=DARK_BG)
        self.geometry("1250x840")
        self.resizable(True, True)
        self._build_ui()

    # ── Layout ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        hdr = tk.Frame(self, bg=PANEL_BG, pady=10)
        hdr.pack(fill="x")
        tk.Label(hdr, text="⟨ Numerical Methods Calculator ⟩",
                 font=FONT_TITLE, bg=PANEL_BG, fg=ACCENT).pack()
        tk.Label(hdr, text="Horus University Egypt  ·  Faculty of Artificial Intelligence",
                 font=FONT_LABEL, bg=PANEL_BG, fg=GOLD).pack()
        tk.Label(hdr, text="Root Finding  ·  Linear Systems  ·  Interpolation  ·  Differentiation",
                 font=("Courier New", 9), bg=PANEL_BG, fg=SUBTEXT).pack()

        body = tk.Frame(self, bg=DARK_BG)
        body.pack(fill="both", expand=True, padx=12, pady=8)

        # Sidebar
        left = tk.Frame(body, bg=PANEL_BG, width=195)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)
        self._build_sidebar(left)

        # Notebook
        right = tk.Frame(body, bg=DARK_BG)
        right.pack(side="left", fill="both", expand=True)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self._style_notebook()

        self.pages = {}
        for name in ["Root Finding", "Linear Systems", "Interpolation", "Differentiation"]:
            f = tk.Frame(self.nb, bg=DARK_BG)
            self.nb.add(f, text=f"  {name}  ")
            self.pages[name] = f

        self._build_root_finding(self.pages["Root Finding"])
        self._build_linear_systems(self.pages["Linear Systems"])
        self._build_interpolation(self.pages["Interpolation"])
        self._build_differentiation(self.pages["Differentiation"])

        self.status_var = tk.StringVar(value="Ready — select a tab and press Calculate")
        tk.Label(self, textvariable=self.status_var,
                 bg=PANEL_BG, fg=SUBTEXT, font=FONT_LABEL,
                 anchor="w", padx=12, pady=4).pack(fill="x", side="bottom")

    def _style_notebook(self):
        s = ttk.Style(); s.theme_use("clam")
        s.configure("TNotebook", background=DARK_BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL_BG, foreground=SUBTEXT,
                    font=FONT_HEAD, padding=[10, 5])
        s.map("TNotebook.Tab",
              background=[("selected", CARD_BG)],
              foreground=[("selected", ACCENT)])

    def _build_sidebar(self, p):
        tk.Label(p, text="METHODS", font=("Courier New", 9, "bold"),
                 bg=PANEL_BG, fg=ACCENT, pady=12).pack()
        for cat, methods in {
            "Root Finding":   ["Bisection", "Newton-Raphson", "Secant"],
            "Linear Systems": ["Gaussian Elim.", "LU Decomp.", "Jacobi", "Gauss-Seidel"],
            "Interpolation":  ["Lagrange", "Newton Div. Diff."],
            "Differentiation":["Forward", "Backward", "Central"],
        }.items():
            tk.Label(p, text=cat.upper(), font=("Courier New", 8, "bold"),
                     bg=PANEL_BG, fg=ACCENT2, pady=5, padx=8, anchor="w").pack(fill="x")
            for m in methods:
                tk.Label(p, text=f"  • {m}", font=FONT_LABEL,
                         bg=PANEL_BG, fg=TEXT, pady=1, anchor="w").pack(fill="x")

    # ── Widget helpers ───────────────────────────────────────────────────────

    def _section(self, p, title):
        return tk.LabelFrame(p, text=f"  {title}  ", bg=CARD_BG, fg=ACCENT,
                             font=("Courier New", 9, "bold"), relief="flat",
                             highlightbackground=BORDER, highlightthickness=1)

    def _lbl(self, p, t):
        return tk.Label(p, text=t, bg=CARD_BG, fg=SUBTEXT, font=FONT_LABEL)

    def _ent(self, p, w=28, d=""):
        e = tk.Entry(p, bg=ENTRY_BG, fg=TEXT, font=FONT_ENTRY,
                     insertbackground=ACCENT, relief="flat",
                     highlightbackground=BORDER, highlightthickness=1, width=w)
        if d: e.insert(0, d)
        return e

    def _btn(self, p, text, cmd):
        return tk.Button(p, text=text, command=cmd, bg=ACCENT, fg="white",
                         font=FONT_BTN, relief="flat", padx=12, pady=5,
                         activebackground="#8a82ff", cursor="hand2")

    def _rbox(self, p, h=8):
        return scrolledtext.ScrolledText(p, bg=ENTRY_BG, fg=SUCCESS,
                                         font=FONT_RESULT, height=h,
                                         relief="flat", wrap="word",
                                         highlightbackground=BORDER, highlightthickness=1)

    def _show(self, box, lines, error=False):
        box.configure(state="normal"); box.delete("1.0", "end")
        box.configure(fg=ERROR if error else SUCCESS)
        box.insert("end", "\n".join(lines)); box.configure(state="disabled")

    def _placeholder(self, axes, fig, canvas, msg="Run calculation to see plot"):
        for ax in axes:
            ax.clear(); ax.set_facecolor(PLOT_AX)
            ax.text(0.5, 0.5, msg, ha="center", va="center",
                    color=SUBTEXT, fontsize=9, transform=ax.transAxes)
            ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.5)
        fig.tight_layout(pad=2); canvas.draw()

    # ══════════════════════════════════════════
    #  TAB 1 — ROOT FINDING
    # ══════════════════════════════════════════

    def _build_root_finding(self, parent):
        pane = tk.PanedWindow(parent, orient="horizontal", bg=DARK_BG, sashwidth=4)
        pane.pack(fill="both", expand=True)
        left = tk.Frame(pane, bg=DARK_BG)
        right = tk.Frame(pane, bg=DARK_BG)
        pane.add(left, minsize=410); pane.add(right, minsize=370)

        top = tk.Frame(left, bg=DARK_BG)
        top.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(top, text="Method:", bg=DARK_BG, fg=TEXT, font=FONT_HEAD).pack(side="left")
        self.root_method = tk.StringVar(value="Bisection")
        for m in ["Bisection", "Newton-Raphson", "Secant"]:
            tk.Radiobutton(top, text=m, variable=self.root_method, value=m,
                           bg=DARK_BG, fg=TEXT, selectcolor=ACCENT, font=FONT_LABEL,
                           activebackground=DARK_BG,
                           command=self._update_root_inputs).pack(side="left", padx=8)

        inp = self._section(left, "Input Parameters")
        inp.pack(fill="x", padx=8, pady=6)

        self._lbl(inp, "f(x) =").grid(row=0, column=0, sticky="e", padx=6, pady=4)
        self.rf_fx = self._ent(inp, 32, "x**3 - x - 2")
        self.rf_fx.grid(row=0, column=1, columnspan=3, sticky="w", pady=4)

        self.rf_df_label = self._lbl(inp, "f'(x) =")
        self.rf_df_label.grid(row=1, column=0, sticky="e", padx=6, pady=4)
        self.rf_dfx = self._ent(inp, 32, "3*x**2 - 1")
        self.rf_dfx.grid(row=1, column=1, columnspan=3, sticky="w", pady=4)

        self.rf_a_label = self._lbl(inp, "a =")
        self.rf_a_label.grid(row=2, column=0, sticky="e", padx=6, pady=4)
        self.rf_a = self._ent(inp, 10, "1"); self.rf_a.grid(row=2, column=1, sticky="w")

        self.rf_b_label = self._lbl(inp, "b =")
        self.rf_b_label.grid(row=2, column=2, sticky="e", padx=6, pady=4)
        self.rf_b = self._ent(inp, 10, "2"); self.rf_b.grid(row=2, column=3, sticky="w")

        self._lbl(inp, "Tolerance =").grid(row=3, column=0, sticky="e", padx=6, pady=4)
        self.rf_tol = self._ent(inp, 10, "1e-6"); self.rf_tol.grid(row=3, column=1, sticky="w")
        self._lbl(inp, "Max Iter =").grid(row=3, column=2, sticky="e", padx=6)
        self.rf_maxiter = self._ent(inp, 8, "100"); self.rf_maxiter.grid(row=3, column=3, sticky="w")

        self._btn(left, "▶  Calculate", self._run_root_finding).pack(pady=5)

        res = self._section(left, "Iteration Log")
        res.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.rf_result = self._rbox(res, 10)
        self.rf_result.pack(fill="both", expand=True, padx=6, pady=6)

        pf = self._section(right, "Graphs")
        pf.pack(fill="both", expand=True, padx=8, pady=8)
        self.rf_fig, self.rf_axes = make_figure(rows=2, cols=1, h=6.2)
        self.rf_canvas = embed_figure(self.rf_fig, pf)
        self._placeholder(self.rf_axes, self.rf_fig, self.rf_canvas)
        self._update_root_inputs()

    def _update_root_inputs(self):
        m = self.root_method.get()
        if m == "Bisection":
            self.rf_df_label.config(text="f'(x) = [not needed]", fg="#555")
            self.rf_dfx.config(state="disabled")
            self