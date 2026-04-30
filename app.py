# -*- coding: utf-8 -*-
import sys
import io
import base64
import webbrowser
import threading
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import sympy as sp
from flask import Flask, render_template, request, jsonify

import metodos

app = Flask(__name__)


# ─── Helpers ────────────────────────────────────────────────

def parse_funcion(expr, variables=('x',)):
    """Parsea una expresión matemática de forma segura con sympy."""
    try:
        syms = sp.symbols(' '.join(variables))
        if not isinstance(syms, tuple):
            syms = (syms,)
        f_sym = sp.sympify(expr)
        f_num = sp.lambdify(syms, f_sym, modules=['numpy'])
        return f_sym, f_num, None
    except Exception as e:
        return None, None, str(e)


def run_capture(func, *args, **kwargs):
    """Ejecuta func capturando su stdout. Devuelve (output_str, return_value, error_str)."""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    result = None
    error = None
    try:
        result = func(*args, **kwargs)
    except Exception as e:
        error = str(e)
    finally:
        sys.stdout = old
    return buf.getvalue(), result, error


def get_graph_b64():
    """Guarda la figura matplotlib actual en base64 y cierra todas las figuras."""
    if not plt.get_fignums():
        return None
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    plt.close('all')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def json_error(msg, code=400):
    return jsonify({'error': msg}), code


# ─── Rutas principales ──────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


# ─── Aitken ─────────────────────────────────────────────────

@app.route('/api/aitken', methods=['POST'])
def api_aitken():
    d = request.json

    f_str = d.get('f', '').strip()
    g_str = d.get('g', '').strip()

    f_sym, f_num, err_f = parse_funcion(f_str)
    if err_f:
        return json_error(f'Error en f(x) para Bolzano: {err_f}')

    g_num = None
    if g_str:
        _, g_num, err_g = parse_funcion(g_str)
        if err_g:
            return json_error(f'Error en g(x) de iteración: {err_g}')

    try:
        a = float(d['a'])
        b = float(d['b'])
        x0 = float(d['x0'])
        tol = float(d.get('tol', 1e-6))
        max_iter = int(d.get('max_iter', 50))
        forzar = bool(d.get('forzar', False))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        metodos.demostrar_bolzano(f_num, a, b)

        if g_num is None:
            # Auto-despeje de g(x) desde f(x)
            x_sym = sp.Symbol('x')
            _, g_num = metodos._buscar_g_desde_f(f_sym, x_sym, x0)
            if g_num is None:
                print("\n🛑 No se pudo calcular g(x) automáticamente. Ingresala manualmente.")
                sys.stdout = old
                return jsonify({'output': buf.getvalue(), 'imagen': None})

        cumple = metodos.verificar_lipschitz_semilla(g_num, x0)
        if cumple or forzar:
            if not cumple:
                print("\n⚠️ Forzando ejecución a pesar de que falló Lipschitz...")
            metodos.aitken_steffensen(g_num, x0, tol, max_iter)
        else:
            print("\n🛑 Se detuvo: |g'(x0)| >= 1. Activá 'Forzar ejecución' para continuar igual.")
    except Exception as e:
        sys.stdout = old
        return json_error(str(e), 500)
    finally:
        sys.stdout = old

    return jsonify({'output': buf.getvalue(), 'imagen': None})


# ─── Newton-Raphson ─────────────────────────────────────────

@app.route('/api/newton_raphson', methods=['POST'])
def api_newton_raphson():
    d = request.json
    funcion_str = d.get('funcion', '')
    df_str = d.get('df', '').strip()

    f_sym, f_num, err = parse_funcion(funcion_str)
    if err:
        return json_error(f'Error en f(x): {err}')

    x_sym = sp.Symbol('x')

    # Derivada automática si no se provee
    if df_str:
        df_sym, df_num, err_df = parse_funcion(df_str)
        if err_df:
            return json_error(f'Error en f\'(x): {err_df}')
    else:
        try:
            df_sym = sp.diff(f_sym, x_sym)
            df_num = sp.lambdify(x_sym, df_sym, modules=['numpy'])
        except Exception as e:
            return json_error(f'No se pudo derivar automáticamente: {e}')

    try:
        tol = float(d.get('tol', 1e-8))
        max_iter = int(d.get('max_iter', 50))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    x0_str = str(d.get('x0', '')).strip()
    a_str = str(d.get('a', '')).strip()
    b_str = str(d.get('b', '')).strip()
    a = float(a_str) if a_str else None
    b = float(b_str) if b_str else None

    if x0_str:
        try:
            x0 = float(x0_str)
        except Exception as e:
            return json_error(f'x₀ inválido: {e}')
    elif a is not None and b is not None:
        x0 = None  # la función lo calcula con scan redondo
    else:
        return json_error('Ingresá x₀ o el intervalo [a, b] para calcularla automáticamente.')

    f_pretty = metodos.pretty(f_sym)
    df_pretty = metodos.pretty(df_sym)

    plt.close('all')
    output, raiz, error = run_capture(
        metodos.newton_raphson_elaborado,
        f_num, df_num, x0, tol, max_iter,
        f_pretty, df_pretty, a, b
    )
    if error:
        return json_error(error, 500)

    # Gráfico
    try:
        if a is not None and b is not None:
            margin = (b - a) * 0.3 or 1
            x_vals = np.linspace(a - margin, b + margin, 600)
        elif raiz is not None:
            rng_plot = abs(raiz) * 1.5 + 2
            x_vals = np.linspace(raiz - rng_plot, raiz + rng_plot, 600)
        else:
            x_vals = np.linspace(-5, 5, 600)
        y_vals = f_num(x_vals)
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, y_vals, color='#2563eb', linewidth=2, label='f(x)')
        plt.axhline(0, color='#374151', linewidth=1)
        if a is not None:
            plt.axvline(a, color='#9ca3af', linewidth=0.7, linestyle=':')
            plt.axvline(b, color='#9ca3af', linewidth=0.7, linestyle=':')
        if raiz is not None:
            plt.plot(raiz, 0, 'ro', markersize=9, zorder=5, label=f'Raíz ≈ {raiz:.6f}')
        plt.title('Newton-Raphson')
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
    except Exception:
        plt.close('all')

    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── Lagrange ───────────────────────────────────────────────

@app.route('/api/lagrange', methods=['POST'])
def api_lagrange():
    d = request.json
    try:
        x_pts = np.array([float(v.strip()) for v in d['x_puntos'].split(',')])
        y_pts = np.array([float(v.strip()) for v in d['y_puntos'].split(',')])
    except Exception:
        return json_error('Formato inválido para los puntos. Use: 0, 1, 3, 4')

    if len(x_pts) != len(y_pts):
        return json_error('La cantidad de puntos X e Y debe ser igual.')
    if len(x_pts) < 2:
        return json_error('Se necesitan al menos 2 puntos.')

    x_eval_str = str(d.get('x_eval', '')).strip()
    x_eval = float(x_eval_str) if x_eval_str else None

    funcion_str = str(d.get('funcion_exacta', '')).strip()
    f_exacta = None
    if funcion_str:
        _, f_exacta, err = parse_funcion(funcion_str)
        if err:
            return json_error(f'Error en función exacta: {err}')

    plt.close('all')
    output, poly, error = run_capture(metodos.lagrange, x_pts, y_pts, x_eval, f_exacta)
    if error:
        return json_error(error, 500)

    # Gráfico
    img_b64 = None
    try:
        if poly is not None:
            margin = (max(x_pts) - min(x_pts)) * 0.3 or 1
            x_curva = np.linspace(min(x_pts) - margin, max(x_pts) + margin, 400)
            y_curva = poly(x_curva)
            plt.figure(figsize=(9, 6))
            plt.plot(x_curva, y_curva, color='#2563eb', linewidth=2, label='P(x) Lagrange')
            plt.scatter(x_pts, y_pts, color='#111827', s=60, zorder=5, label='Nodos')
            if x_eval is not None:
                plt.scatter([x_eval], [poly(x_eval)], color='red', s=80, zorder=5,
                            label=f'P({x_eval:.2f}) = {poly(x_eval):.4f}')
            if f_exacta is not None:
                x_ex = np.linspace(min(x_pts), max(x_pts), 400)
                plt.plot(x_ex, f_exacta(x_ex), '--', color='#16a34a', linewidth=1.5, label='f(x) exacta')
            plt.axhline(0, color='#9ca3af', linewidth=0.8)
            plt.axvline(0, color='#9ca3af', linewidth=0.8)
            plt.title('Interpolación de Lagrange')
            plt.xlabel('x')
            plt.ylabel('y')
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.legend()
            img_b64 = get_graph_b64()
    except Exception:
        plt.close('all')

    return jsonify({'output': output, 'imagen': img_b64})


# ─── Diferencias Finitas ────────────────────────────────────

@app.route('/api/diferencias_finitas', methods=['POST'])
def api_diferencias_finitas():
    d = request.json
    modo = d.get('modo', 'funcion')

    try:
        punto_x = float(d['punto_x'])
        h_val = float(d['h'])
        orden = int(d.get('orden', 2))
        lmin_str = str(d.get('limite_min', '')).strip()
        lmax_str = str(d.get('limite_max', '')).strip()
        limite_min = float(lmin_str) if lmin_str else None
        limite_max = float(lmax_str) if lmax_str else None
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    if modo == 'funcion':
        data_input = d.get('funcion', '').strip()
        if not data_input:
            return json_error('Ingresá una función.')
        output, _, error = run_capture(
            metodos.reporte_maestro, data_input, punto_x, h_val, orden,
            limite_min, limite_max, None
        )
    else:
        try:
            x_tab = [float(v.strip()) for v in d['x_tabla'].split(',')]
            y_tab = [float(v.strip()) for v in d['y_tabla'].split(',')]
        except Exception:
            return json_error('Formato inválido para la tabla. Use: 0, 1, 2, 3, 4')
        output, _, error = run_capture(
            metodos.reporte_maestro, x_tab, punto_x, h_val, orden,
            limite_min, limite_max, y_tab
        )

    if error:
        return json_error(error, 500)

    return jsonify({'output': output, 'imagen': None})


# ─── Newton-Cotes ───────────────────────────────────────────

@app.route('/api/newton_cotes', methods=['POST'])
def api_newton_cotes():
    d = request.json
    funcion_str = d.get('funcion', '').strip()
    if not funcion_str:
        return json_error('Ingresá una función.')

    try:
        a = float(d['a'])
        b = float(d['b'])
        n = int(d['n'])
        metodo_str = d.get('metodo', '').strip() or None
        xi_str = str(d.get('xi_eval', '')).strip()
        xi_eval = float(xi_str) if xi_str else None
        err_pct_str = str(d.get('verificar_error_pct', '')).strip()
        verificar_error_pct = float(err_pct_str) if err_pct_str else None
        comparar_simpson = bool(d.get('comparar_simpson', False))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    output, _, error = run_capture(
        metodos.reporte_newton_cotes, funcion_str, a, b, n, metodo_str, xi_eval,
        verificar_error_pct, comparar_simpson
    )
    if error:
        return json_error(error, 500)

    return jsonify({'output': output, 'imagen': None})


# ─── Montecarlo ─────────────────────────────────────────────

@app.route('/api/montecarlo', methods=['POST'])
def api_montecarlo():
    d = request.json
    tipo = d.get('tipo', 'simple')

    try:
        semilla_str = str(d.get('semilla', '')).strip()
        semilla = int(semilla_str) if semilla_str else None
        sim = metodos.SimuladorMontecarlo(semilla=semilla)
    except Exception as e:
        return json_error(f'Error al inicializar: {e}')

    plt.close('all')
    output, _, error = '', None, None

    if tipo == 'pi':
        try:
            n = int(d.get('n', 10000))
            repeticiones = int(d.get('repeticiones', 1))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
        if repeticiones > 1:
            output, _, error = run_capture(sim.estimar_pi_multi_run, n, repeticiones)
        else:
            output, _, error = run_capture(sim.estimar_pi_detallado, n)

    elif tipo == 'simple':
        funcion_str = d.get('funcion', '').strip()
        _, f_num, err = parse_funcion(funcion_str)
        if err:
            return json_error(f'Error en f(x): {err}')
        try:
            a = float(d['a'])
            b = float(d['b'])
            n = int(d.get('n', 5000))
            confianza = float(d.get('confianza', 95))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
        output, _, error = run_capture(
            sim.estimar_con_n_fijo_detallado, f_num, a, b, n, confianza
        )

    elif tipo == 'doble':
        funcion_str = d.get('funcion', '').strip()
        _, f_num, err = parse_funcion(funcion_str, variables=('x', 'y'))
        if err:
            return json_error(f'Error en f(x,y): {err}')
        try:
            a = float(d['a'])
            b = float(d['b'])
            c = float(d['c'])
            dv = float(d['d'])
            n = int(d.get('n', 10000))
            confianza = float(d.get('confianza', 90))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
        output, _, error = run_capture(
            sim.estimar_doble_con_n_fijo_detallado, f_num, a, b, c, dv, n, confianza
        )

    elif tipo == 'error_objetivo':
        funcion_str = d.get('funcion', '').strip()
        _, f_num, err = parse_funcion(funcion_str)
        if err:
            return json_error(f'Error en f(x): {err}')
        try:
            a = float(d['a'])
            b = float(d['b'])
            error_max = float(d['error_max'])
            z = float(d.get('z', 1.96))
            n_piloto = int(d.get('n_piloto', 1000))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
        output, _, error = run_capture(
            sim.integrar_con_error_objetivo, f_num, a, b, error_max, z, n_piloto
        )

    elif tipo == 'rechazo':
        f_str = d.get('f_piso', '').strip()
        g_str = d.get('g_techo', '').strip()
        f_sym_r, f_num, err_f = parse_funcion(f_str)
        g_sym_r, g_num, err_g = parse_funcion(g_str)
        if err_f:
            return json_error(f'Error en f(x) piso: {err_f}')
        if err_g:
            return json_error(f'Error en g(x) techo: {err_g}')
        try:
            n = int(d.get('n', 10000))
            repeticiones = int(d.get('repeticiones', 1))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')

        a_str = str(d.get('a', '')).strip()
        b_str = str(d.get('b', '')).strip()
        inter_output = ''

        if not a_str or not b_str:
            try:
                x_sym = sp.Symbol('x')
                eq = sp.simplify(f_sym_r - g_sym_r)
                soluciones = sp.solve(eq, x_sym)
                reales = []
                for s in soluciones:
                    try:
                        val = complex(s.evalf())
                        if abs(val.imag) < 1e-9:
                            reales.append(val.real)
                    except Exception:
                        pass
                reales = sorted(reales)
                if len(reales) < 2:
                    return json_error('No se encontraron 2 intersecciones reales. Ingresá a y b manualmente.')
                a, b = reales[0], reales[-1]
                W = 60
                lines = [
                    '═' * W,
                    ' PASO PREVIO: INTERVALO DE INTEGRACIÓN',
                    '═' * W,
                    ' Hallamos dónde se cruzan las curvas igualando f(x) = g(x):',
                    '',
                    f'   {metodos.pretty(f_sym_r)} = {metodos.pretty(g_sym_r)}',
                    '',
                    f'   {metodos.pretty(f_sym_r)} - ({metodos.pretty(g_sym_r)}) = 0',
                    f'   {metodos.pretty(eq)} = 0',
                    '',
                    ' Soluciones reales:',
                ]
                for s in soluciones:
                    try:
                        val = complex(s.evalf())
                        if abs(val.imag) < 1e-9:
                            lines.append(f'   x = {metodos.pretty(s)}  ≈  {val.real:.6f}')
                    except Exception:
                        pass
                lines += [
                    '',
                    f' → Intervalo detectado: a = {a}, b = {b}',
                    '═' * W,
                    '',
                ]
                inter_output = '\n'.join(lines) + '\n'
            except Exception as e:
                return json_error(f'No se pudo calcular el intervalo automáticamente: {e}. Ingresá a y b manualmente.')
        else:
            try:
                a = float(a_str)
                b = float(b_str)
            except Exception as e:
                return json_error(f'Parámetros inválidos: {e}')

        if repeticiones > 1:
            output, _, error = run_capture(
                sim.rechazo_multi_run, f_num, g_num, n, repeticiones, a, b
            )
        else:
            output, _, error = run_capture(
                sim.rechazo_entre_curvas, f_num, g_num, n, a, b
            )
        if error:
            return json_error(error, 500)
        output = inter_output + output
    else:
        return json_error(f'Tipo desconocido: {tipo}')

    if error:
        return json_error(error, 500)

    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── Paso a paso helpers ────────────────────────────────────

def _latex(expr):
    """sp.latex() with \\log → \\ln fix."""
    s = sp.latex(expr)
    return re.sub(r'\\log(?!_)', r'\\ln', s)


def _regla_derivada(expr, x):
    def d(e): return _latex(sp.simplify(sp.diff(e, x)))
    P = r'^{\prime}'          # prime notation safe for KaTeX
    Q = r' \quad '

    if not expr.has(x):
        return {'nombre': 'Constante', 'formula': r'\frac{d}{dx}[c] = 0', 'detalle': ''}
    if expr == x:
        return {'nombre': 'Variable', 'formula': r'\frac{d}{dx}[x] = 1', 'detalle': ''}

    if isinstance(expr, sp.Add):
        args = expr.args
        f, g = args[0], sp.Add(*args[1:]) if len(args) > 2 else args[1]
        return {'nombre': 'Regla de la Suma',
                'formula': r'\frac{d}{dx}[f + g] = f^{\prime} + g^{\prime}',
                'detalle': 'f = ' + _latex(f) + Q + r'g = ' + _latex(g)}

    if isinstance(expr, sp.Mul):
        cv = [a for a in expr.args if not a.has(x)]
        fv = [a for a in expr.args if a.has(x)]
        if cv and len(fv) == 1:
            c, f = sp.Mul(*cv), fv[0]
            return {'nombre': 'Constante × Función',
                    'formula': r'\frac{d}{dx}[c \cdot f] = c \cdot f^{\prime}',
                    'detalle': 'c = ' + _latex(c) + Q + 'f = ' + _latex(f) + Q + 'f' + P + ' = ' + d(f)}
        if len(fv) >= 2:
            f, g = fv[0], sp.Mul(*fv[1:]) if len(fv) > 2 else fv[1]
            return {'nombre': 'Regla del Producto',
                    'formula': r'\frac{d}{dx}[f \cdot g] = f^{\prime}g + fg^{\prime}',
                    'detalle': 'f = ' + _latex(f) + Q + 'f' + P + ' = ' + d(f) + Q + 'g = ' + _latex(g) + Q + 'g' + P + ' = ' + d(g)}

    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if not exp.has(x):
            if base == x:
                return {'nombre': 'Regla de la Potencia',
                        'formula': r'\frac{d}{dx}[x^n] = n \cdot x^{n-1}',
                        'detalle': 'n = ' + _latex(exp)}
            return {'nombre': 'Cadena + Potencia',
                    'formula': r'\frac{d}{dx}[u^n] = n \cdot u^{n-1} \cdot u^{\prime}',
                    'detalle': 'u = ' + _latex(base) + Q + 'n = ' + _latex(exp) + Q + r'u^{\prime} = ' + d(base)}
        if not base.has(x):
            return {'nombre': 'Exponencial (base constante)',
                    'formula': r'\frac{d}{dx}[a^u] = a^u \ln(a) \cdot u^{\prime}',
                    'detalle': 'a = ' + _latex(base) + Q + 'u = ' + _latex(exp) + Q + r'u^{\prime} = ' + d(exp)}

    if isinstance(expr, sp.exp):
        u = expr.args[0]
        if u == x: return {'nombre': 'Exponencial Natural', 'formula': r'\frac{d}{dx}[e^x] = e^x', 'detalle': ''}
        return {'nombre': 'Cadena + e^u',
                'formula': r'\frac{d}{dx}[e^u] = e^u \cdot u^{\prime}',
                'detalle': 'u = ' + _latex(u) + Q + r'u^{\prime} = ' + d(u)}

    if isinstance(expr, sp.log):
        u = expr.args[0]
        if u == x: return {'nombre': 'Logaritmo Natural', 'formula': r'\frac{d}{dx}[\ln x] = \frac{1}{x}', 'detalle': ''}
        return {'nombre': 'Cadena + ln(u)',
                'formula': r'\frac{d}{dx}[\ln u] = \frac{u^{\prime}}{u}',
                'detalle': 'u = ' + _latex(u) + Q + r'u^{\prime} = ' + d(u)}

    TRIG = [
        (sp.sin,  'Seno',         r'\frac{d}{dx}[\sin x]=\cos x',
                                   r'\frac{d}{dx}[\sin u]=\cos(u)\cdot u^{\prime}'),
        (sp.cos,  'Coseno',       r'\frac{d}{dx}[\cos x]=-\sin x',
                                   r'\frac{d}{dx}[\cos u]=-\sin(u)\cdot u^{\prime}'),
        (sp.tan,  'Tangente',     r'\frac{d}{dx}[\tan x]=\sec^2 x',
                                   r'\frac{d}{dx}[\tan u]=\sec^2(u)\cdot u^{\prime}'),
        (sp.asin, 'Arcoseno',     r'\frac{d}{dx}[\arcsin x]=\frac{1}{\sqrt{1-x^2}}',
                                   r'\frac{d}{dx}[\arcsin u]=\frac{u^{\prime}}{\sqrt{1-u^2}}'),
        (sp.acos, 'Arcocoseno',   r'\frac{d}{dx}[\arccos x]=\frac{-1}{\sqrt{1-x^2}}',
                                   r'\frac{d}{dx}[\arccos u]=\frac{-u^{\prime}}{\sqrt{1-u^2}}'),
        (sp.atan, 'Arcotangente', r'\frac{d}{dx}[\arctan x]=\frac{1}{1+x^2}',
                                   r'\frac{d}{dx}[\arctan u]=\frac{u^{\prime}}{1+u^2}'),
    ]
    for cls, nombre, fdir, fchain in TRIG:
        if isinstance(expr, cls):
            u = expr.args[0]
            if u == x: return {'nombre': nombre, 'formula': fdir, 'detalle': ''}
            return {'nombre': 'Cadena + ' + nombre, 'formula': fchain,
                    'detalle': 'u = ' + _latex(u) + Q + r'u^{\prime} = ' + d(u)}

    return {'nombre': 'Derivación directa', 'formula': '', 'detalle': ''}


def _pasos_derivada(expr_str, var_str, orden):
    x = sp.Symbol(var_str)
    expr = sp.sympify(expr_str)
    pasos = [{'titulo': 'Expresión original', 'latex': _latex(expr)}]
    current = expr
    for n in range(orden):
        if orden > 1:
            pasos.append({'titulo': f'── Derivada n°{n+1}', 'latex': ''})
        r = _regla_derivada(current, x)
        pasos.append({'titulo': r['nombre'], 'latex': r['formula']})
        if r['detalle']:
            pasos.append({'titulo': '  Identificación', 'latex': r['detalle']})
        current = sp.simplify(sp.diff(current, x))
        pasos.append({'titulo': 'Resultado', 'latex': _latex(current)})
    return pasos


def _parsear_integral_steps(steps, x, vstr='x'):
    pasos = []
    t = type(steps).__name__
    NOMBRES = {
        'PowerRule':         ('Regla de la Potencia',       r'\int x^n\, dx = \frac{x^{n+1}}{n+1} + C'),
        'ConstantRule':      ('Integral de constante',      r'\int c\, dx = c \cdot x + C'),
        'ConstantTimesRule': ('Constante × Función',        r'\int c\cdot f\, dx = c\int f\, dx'),
        'AddRule':           ('Linealidad (Suma)',           r'\int [f+g]\, dx = \int f\, dx + \int g\, dx'),
        'URule':             ('Sustitución u',               r'\int f(g(x))\,g\'(x)\, dx = F(g(x)) + C'),
        'PartsRule':         ('Integración por Partes',     r'\int u\, dv = u\cdot v - \int v\, du'),
        'ExpRule':           ('Exponencial',                r'\int e^x\, dx = e^x + C'),
        'LogRule':           ('Logaritmo',                  r'\int \frac{1}{x}\, dx = \ln|x| + C'),
        'TrigRule':          ('Integral trigonométrica',    ''),
        'ArctanRule':        ('Arcotangente',               r'\int \frac{1}{1+x^2}\, dx = \arctan(x) + C'),
    }
    if t in NOMBRES:
        nombre, formula = NOMBRES[t]
        try:
            if t == 'TrigRule':
                fname = steps.func.__name__
                TRIG_F = {'sin': r'\int\sin x\,dx=-\cos x+C', 'cos': r'\int\cos x\,dx=\sin x+C',
                          'tan': r'\int\tan x\,dx=-\ln|\cos x|+C'}
                formula = TRIG_F.get(fname, formula)
        except Exception: pass
        pasos.append({'titulo': nombre, 'latex': formula})
    try:
        if t == 'PowerRule':
            pasos.append({'titulo': '  Exponente', 'latex': rf'n = {_latex(steps.exp)}'})
        elif t == 'ConstantTimesRule':
            pasos.append({'titulo': '  Constante', 'latex': rf'c = {_latex(steps.constant)}'})
            pasos += _parsear_integral_steps(steps.substep, x, vstr)
        elif t == 'AddRule':
            for s in steps.substeps:
                pasos += _parsear_integral_steps(s, x, vstr)
        elif t == 'URule':
            u_expr = steps.u_func(x)
            du = sp.diff(u_expr, x)
            pasos.append({'titulo': '  Sustitución', 'latex': rf'u = {_latex(u_expr)}'})
            pasos.append({'titulo': '  Diferencial', 'latex': rf'du = {_latex(du)}\, d{vstr}'})
            pasos += _parsear_integral_steps(steps.substep, steps.u_var, str(steps.u_var))
        elif t == 'PartsRule':
            pasos.append({'titulo': '  Identificación',
                         'latex': rf'u = {_latex(steps.u)},\quad dv = {_latex(steps.dv)}\,d{vstr}'})
            pasos += _parsear_integral_steps(steps.v_step, x, vstr)
    except Exception: pass
    try:
        pasos.append({'titulo': 'Antiderivada', 'latex': _latex(steps.result) + ' + C'})
    except Exception: pass
    return pasos


def _pasos_integral(expr_str, var_str, a_str=None, b_str=None):
    x = sp.Symbol(var_str)
    expr = sp.sympify(expr_str)
    pasos = [{'titulo': 'Expresión', 'latex': rf'\int {_latex(expr)}\, d{var_str}'}]
    try:
        from sympy.integrals.manualintegrate import integral_steps
        pasos += _parsear_integral_steps(integral_steps(expr, x), x, var_str)
    except Exception:
        res = sp.integrate(expr, x)
        pasos.append({'titulo': 'Antiderivada', 'latex': _latex(res) + ' + C'})
    if a_str and b_str:
        a, b = sp.sympify(a_str), sp.sympify(b_str)
        try:
            F = sp.integrate(expr, x)
            Fb = sp.simplify(F.subs(x, b))
            Fa = sp.simplify(F.subs(x, a))
            res = sp.simplify(Fb - Fa)
            pasos.append({'titulo': 'Teorema Fundamental del Cálculo',
                         'latex': rf'F(b) - F(a) = F({_latex(b)}) - F({_latex(a)})'})
            pasos.append({'titulo': 'Evaluación',
                         'latex': rf'{_latex(Fb)} - \left({_latex(Fa)}\right) = {_latex(res)}'})
        except Exception: pass
    return pasos


# ─── Derivar / Integrar (analítico) ────────────────────────

@app.route('/api/derivar', methods=['POST'])
def api_derivar():
    d = request.json or {}
    expr_str = d.get('expr', '').strip()
    var_str  = (d.get('var', 'x') or 'x').strip()
    orden    = max(1, min(10, int(d.get('orden', 1) or 1)))
    if not expr_str:
        return json_error('Ingresá una función.')
    try:
        var  = sp.Symbol(var_str)
        expr = sp.sympify(expr_str)
        res  = sp.simplify(sp.diff(expr, var, orden))
        pasos = _pasos_derivada(expr_str, var_str, orden)
        return jsonify({'latex_expr': _latex(expr), 'latex_result': _latex(res),
                        'result_str': str(res), 'steps': pasos})
    except Exception as e:
        return json_error(str(e))


@app.route('/api/integrar', methods=['POST'])
def api_integrar():
    d = request.json or {}
    expr_str = d.get('expr', '').strip()
    var_str  = (d.get('var', 'x') or 'x').strip()
    a_str    = str(d.get('a', '')).strip()
    b_str    = str(d.get('b', '')).strip()
    if not expr_str:
        return json_error('Ingresá una función.')
    try:
        var  = sp.Symbol(var_str)
        expr = sp.sympify(expr_str)
        if a_str and b_str:
            res = sp.integrate(expr, (var, sp.sympify(a_str), sp.sympify(b_str)))
            definida = True
        else:
            res = sp.integrate(expr, var)
            definida = False
        res = sp.simplify(res)
        pasos = _pasos_integral(expr_str, var_str, a_str or None, b_str or None)
        return jsonify({'latex_expr': _latex(expr), 'latex_result': _latex(res),
                        'result_str': str(res), 'definida': definida, 'steps': pasos})
    except Exception as e:
        return json_error(str(e))


# ─── MODO PARCIAL: Punto 1 — Comparativo Steffensen vs Newton ──

@app.route('/api/parcial/punto1', methods=['POST'])
def api_parcial_punto1():
    d = request.json or {}
    f_str = d.get('f', '').strip()
    g_str = d.get('g', '').strip()
    if not f_str:
        return json_error('Ingresá f(x).')
    try:
        a = float(d['a']); b = float(d['b']); x0 = float(d['x0'])
        tol_steff = float(d.get('tol_steff', 1e-6))
        tol_newton = float(d.get('tol_newton', 1e-8))
        max_iter = int(d.get('max_iter', 50))
        forzar = bool(d.get('forzar', False))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    plt.close('all')
    output, _, error = run_capture(
        metodos.comparar_steffensen_newton,
        f_str, g_str, a, b, x0, tol_steff, tol_newton, max_iter, forzar
    )
    if error:
        return json_error(error, 500)
    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── MODO PARCIAL: Punto 2 — Lagrange + k + DF central ────────

@app.route('/api/parcial/punto2', methods=['POST'])
def api_parcial_punto2():
    d = request.json or {}

    funcion_str = str(d.get('funcion', '')).strip()

    # ─── VARIANTE B: f(x) conocida ─────────────────────
    if funcion_str:
        try:
            x_pts = [float(v.strip()) for v in d['x_puntos'].split(',')]
            x_eval_df = float(d.get('x_eval_df', 0.75))
            h_str = str(d.get('h_df', '')).strip()
            h_df = float(h_str) if h_str else 0.25
            xi_str = str(d.get('xi_error', '')).strip()
            if not xi_str:
                return json_error('Para esta variante hay que dar ξ (xi para error local).')
            xi_error = float(xi_str)
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')

        # validar la función
        _, _, err = parse_funcion(funcion_str)
        if err:
            return json_error(f'Error en f(x): {err}')

        plt.close('all')
        output, _, error = run_capture(
            metodos.lagrange_funcion_y_df,
            x_pts, funcion_str, xi_error, x_eval_df, h_df
        )
        if error:
            return json_error(error, 500)
        return jsonify({'output': output, 'imagen': get_graph_b64()})

    # ─── VARIANTE A: nodo k desconocido (comportamiento original) ─────
    try:
        x_pts = [float(v.strip()) for v in d['x_puntos'].split(',')]
        y_raw = [v.strip() for v in d['y_puntos'].split(',')]
        idx_k = None
        y_pts = []
        for i, v in enumerate(y_raw):
            if v.lower() in ('k', '?', ''):
                idx_k = i
                y_pts.append(0.0)
            else:
                y_pts.append(float(v))
        # idx_k queda None si no hay k/? → tabla completa, no hay nodo incógnito
        x_eval_df = float(d.get('x_eval_df', 2.5))
        h_str = str(d.get('h_df', '')).strip()
        h_df = float(h_str) if h_str else None
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    plt.close('all')
    output, _, error = run_capture(
        metodos.lagrange_con_k_y_df, x_pts, y_pts, idx_k, x_eval_df, h_df
    )
    if error:
        return json_error(error, 500)
    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── MODO PARCIAL: Punto 4a — Integral doble analítica ────────

@app.route('/api/parcial/punto4a', methods=['POST'])
def api_parcial_punto4a():
    d = request.json or {}
    f_str = d.get('funcion', '').strip()
    var_x = d.get('var_x', 'x') or 'x'
    var_y = d.get('var_y', 'y') or 'y'
    if not f_str:
        return json_error('Ingresá f(x,y).')
    try:
        a = d['a']; b = d['b']; c = d['c']; dv = d['d']
    except KeyError as e:
        return json_error(f'Falta el parámetro {e}')

    output, _, error = run_capture(
        metodos.integral_doble_analitica, f_str, var_x, var_y, a, b, c, dv
    )
    if error:
        return json_error(error, 500)
    return jsonify({'output': output, 'imagen': None})


# ─── MODO PARCIAL: Punto 4b — Demostración 1/√n ───────────────

@app.route('/api/parcial/punto4b', methods=['POST'])
def api_parcial_punto4b():
    d = request.json or {}
    f_str = d.get('funcion', '').strip()
    if not f_str:
        return json_error('Ingresá f(x,y).')
    _, f_num, err = parse_funcion(f_str, variables=('x', 'y'))
    if err:
        return json_error(f'Error en f(x,y): {err}')
    try:
        a = float(d['a']); b = float(d['b']); c = float(d['c']); dv = float(d['d'])
        n = int(d.get('n', 10000))
        seed = int(d.get('seed', 0))
        confianza = float(d.get('confianza', 95))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    plt.close('all')
    output, _, error = run_capture(
        metodos.demostracion_error_montecarlo_doble,
        f_num, a, b, c, dv, n, seed, confianza
    )
    if error:
        return json_error(error, 500)
    return jsonify({'output': output, 'imagen': None})


# ─── MODO PARCIAL: Punto 5 — EDO Euler + RK4 ──────────────────

@app.route('/api/parcial/punto5', methods=['POST'])
def api_parcial_punto5():
    d = request.json or {}
    f_str = d.get('funcion', '').strip()
    var_x = d.get('var_x', 'x') or 'x'
    var_y = d.get('var_y', 'y') or 'y'
    if not f_str:
        return json_error('Ingresá f(x, y).')
    try:
        # Permitir expresiones simbólicas (pi, e, fracciones) en todos los inputs
        x0_expr = sp.sympify(str(d['x0']).strip())
        y0_expr = sp.sympify(str(d['y0']).strip())
        x_final_expr = sp.sympify(str(d['x_final']).strip())
        h_expr = sp.sympify(str(d['h']).strip())
        x0 = float(x0_expr.evalf())
        y0 = float(y0_expr.evalf())
        x_final = float(x_final_expr.evalf())
        h = float(h_expr.evalf())
        # display strings con π/e
        x0_sym = metodos.pretty(x0_expr)
        y0_sym = metodos.pretty(y0_expr)
        x_final_sym = metodos.pretty(x_final_expr)
        h_sym = metodos.pretty(h_expr)
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    plt.close('all')
    output, _, error = run_capture(
        metodos.edo_euler_rk4, f_str, x0, y0, x_final, h, var_x, var_y,
        x_final_sym, h_sym, x0_expr, y0_expr
    )
    if error:
        return json_error(error, 500)
    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── Convertir a LaTeX ──────────────────────────────────────

@app.route('/api/to_latex', methods=['POST'])
def api_to_latex():
    d = request.json or {}
    expr_str = d.get('expr', '').strip()
    if not expr_str:
        return jsonify({'latex': ''})
    try:
        expr = sp.sympify(expr_str)
        return jsonify({'latex': _latex(expr)})
    except Exception:
        return jsonify({'error': 'invalid'}), 400


# ─── Arranque ───────────────────────────────────────────────

def abrir_navegador():
    webbrowser.open('http://127.0.0.1:5000')

if __name__ == '__main__':
    threading.Timer(1.2, abrir_navegador).start()
    app.run(debug=False, threaded=True)
