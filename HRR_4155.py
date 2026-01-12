import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import sympy as sp
from tabulate import tabulate
import tkinter as tk
from tkinter import scrolledtext, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def analytical_f_double_prime(n):
    return -(2 * n + 1) / (2 * (n + 1))

def derive_ode(n):
    l = 2 - 1 / (n + 1)
    t, y0, y1, y2, y3 = sp.symbols('t y0 y1 y2 y3')
    f = sp.Function('f')(t)
    srr = l * f + f.diff(t, 2)
    stt = l * (l - 1) * f
    srt = (1 - l) * f.diff(t, 1)
    se2 = srr**2 - srr * stt + stt**2 + 3 * srt**2
    se = sp.sqrt(se2)
    err = sp.Rational(1, 2) * se**(n - 1) * (2 * srr - stt)
    ett = sp.Rational(1, 2) * se**(n - 1) * (2 * stt - srr)
    ert = sp.Rational(3, 2) * se**(n - 1) * srt
    coeff_ert = -(2 * ((l - 2) * n + 1))
    coeff_err = -(l - 2) * n
    coeff_ett = ((l - 2) * n + 1) * (l - 2) * n
    eqn_body = coeff_ert * ert.diff(t) + err.diff(t, 2) + coeff_err * err + coeff_ett * ett
    f4 = f.diff(t, 4)
    A_expr = eqn_body.diff(f4)
    B_expr = eqn_body.subs(f4, 0)
    f4_explicit = -B_expr / A_expr
    f4_final = f4_explicit.subs({f.diff(t, 3): y3, f.diff(t, 2): y2, f.diff(t, 1): y1, f: y0})
    compute_f4 = sp.lambdify((t, y0, y1, y2, y3), f4_final, modules="numpy")
    return l, compute_f4

def system_ode(t, y, compute_f4):
    y0, y1, y2, y3 = y
    try:
        dy3_dt = compute_f4(t, y0, y1, y2, y3)
    except Exception:
        dy3_dt = 0.0
    return [y1, y2, y3, dy3_dt]

def shooting_residual(guess, n, method='RK45'):
    f_double_prime_0 = guess[0] if hasattr(guess, '__len__') else guess
    l, compute_f4 = derive_ode(n)
    initial = [1.0, 0.0, f_double_prime_0, 0.0]
    t_span = [0, np.pi]
    sol = solve_ivp(lambda t, y: system_ode(t, y, compute_f4), t_span, initial, method=method, rtol=1e-10, atol=1e-10)
    if not sol.success:
        return 1e10
    f_pi = sol.y[0][-1]
    df_pi = sol.y[1][-1]
    return f_pi**2 + df_pi**2

def compute_numerical_f_double_prime(n, method='RK45'):
    x0 = analytical_f_double_prime(n)
    res = minimize(shooting_residual, x0, args=(n, method), method='L-BFGS-B', bounds=[(-1.0, -0.5)], tol=1e-10)
    if res.success and res.fun < 1e-6:
        return res.x[0]
    print(f"Ошибка для n={n}")
    return np.nan

results = {}

def run_calculation():
    try:
        start_n = int(entry_start.get())
        end_n = int(entry_end.get())
        global graph_ns
        graph_ns = [int(x.strip()) for x in entry_graphs.get().split(',') if x.strip()]

        n_values = list(range(start_n, end_n + 1))
        analytical = [analytical_f_double_prime(n) for n in n_values]
        numerical = []
        for n in n_values:
            method = 'RK45' if n < 10 else 'BDF'
            num = compute_numerical_f_double_prime(n, method=method)
            numerical.append(num)
            results[n] = (analytical_f_double_prime(n), num)

        table_data = [[n, anal, num, abs(anal - num)/abs(anal)*100 if not np.isnan(num) else np.nan]
                      for n, anal, num in zip(n_values, analytical, numerical)]
        output_text.delete(1.0, tk.END)
        output_text.insert(tk.END, tabulate(table_data, headers=["n", "Аналитическая оценка f''(0)", "Численное f''(0)", "Разница (%)"], floatfmt=".7f"))

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        axs[0].plot(n_values, analytical, 'o-', label='Аналитическая')
        axs[0].plot(n_values, numerical, 'x-', label='Численное')
        axs[0].set_xlabel('n'); axs[0].set_ylabel(r"$f'''(0)$"); axs[0].legend(); axs[0].grid()
        diffs = [row[3] for row in table_data]
        axs[1].plot(n_values, diffs, 's-', color='red')
        axs[1].set_xlabel('n'); axs[1].set_ylabel("Разница (%)"); axs[1].grid()

        for widget in comparison_frame.winfo_children():
            widget.destroy()
        canvas = FigureCanvasTkAgg(fig, master=comparison_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        btn_plots.config(state="normal")
    except Exception as e:
        messagebox.showerror("Ошибка", str(e))

def show_angular_plots():
    for n in graph_ns:
        if n not in results:
            continue
        anal, num = results[n]
        if np.isnan(num):
            continue
        l, compute_f4 = derive_ode(n)
        y0_init = [1.0, 0.0, num, 0.0]

        sol_pos = solve_ivp(lambda t, y: system_ode(t, y, compute_f4), [0, np.pi], y0_init, t_eval=np.linspace(0, np.pi, 200), method='RK45')
        sol_neg = solve_ivp(lambda t, y: system_ode(t, y, compute_f4), [0, -np.pi], y0_init, t_eval=np.linspace(0, -np.pi, 200), method='RK45')

        theta = np.concatenate((sol_neg.t[::-1][:-1], sol_pos.t[1:]))
        F = np.concatenate((sol_neg.y[0][::-1][:-1], sol_pos.y[0][1:]))
        dF = np.concatenate((sol_neg.y[1][::-1][:-1], sol_pos.y[1][1:]))
        d2F = np.concatenate((sol_neg.y[2][::-1][:-1], sol_pos.y[2][1:]))

        s_rr = l * F + d2F
        s_tt = l * (l - 1) * F
        s_rt = (1 - l) * dF
        s_xx = s_rr * np.cos(theta)**2 + s_tt * np.sin(theta)**2 - s_rt * np.sin(2*theta)
        s_yy = s_rr * np.sin(theta)**2 + s_tt * np.cos(theta)**2 + s_rt * np.sin(2*theta)
        s_xy = 0.5*(s_rr - s_tt)*np.sin(2*theta) + s_rt * np.cos(2*theta)

        max_abs = np.max(np.abs(s_tt))
        for arr in [s_rr, s_tt, s_rt, s_xx, s_yy, s_xy]:
            arr /= max_abs

        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f"Угловые распределения HRR для n={n}")
        data = [(s_rr, r'$\tilde{\sigma}_{rr}$'), (s_tt, r'$\tilde{\sigma}_{\theta\theta}$'), (s_rt, r'$\tilde{\sigma}_{r\theta}$'),
                (s_xx, r'$\tilde{\sigma}_{xx}$'), (s_yy, r'$\tilde{\sigma}_{yy}$'), (s_xy, r'$\tilde{\sigma}_{xy}$')]
        for i, (arr, label) in enumerate(data):
            ax = axs[i//3, i%3]
            ax.plot(theta, arr, linewidth=2)
            ax.set_title(label)
            ax.set_xlabel(r'$\theta$ (рад)')
            ax.set_ylabel('Нормализованное напряжение')
            ax.set_xlim(-np.pi, np.pi)
            ax.grid(True, linestyle=':', alpha=0.3)
        plt.tight_layout()
        plt.show()

root = tk.Tk()
root.title("Решатель HRR")

tk.Label(root, text="Начальное n:").grid(row=0, column=0, pady=5)
entry_start = tk.Entry(root); entry_start.grid(row=0, column=1); entry_start.insert(0, "1")

tk.Label(root, text="Конечное n:").grid(row=1, column=0, pady=5)
entry_end = tk.Entry(root); entry_end.grid(row=1, column=1); entry_end.insert(0, "20")

tk.Label(root, text="n для угловых графиков (через запятую):").grid(row=2, column=0, pady=5)
entry_graphs = tk.Entry(root); entry_graphs.grid(row=2, column=1); entry_graphs.insert(0, "1,5,10")

tk.Button(root, text="Рассчитать и сравнить", command=run_calculation).grid(row=3, column=0, columnspan=2, pady=10)

btn_plots = tk.Button(root, text="Показать угловые графики", command=show_angular_plots, state="disabled")
btn_plots.grid(row=4, column=0, columnspan=2, pady=5)

output_text = scrolledtext.ScrolledText(root, width=90, height=15)
output_text.grid(row=5, column=0, columnspan=2, pady=10)

comparison_frame = tk.Frame(root)
comparison_frame.grid(row=6, column=0, columnspan=2, pady=10)

root.mainloop()