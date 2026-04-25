# -*- coding: utf-8 -*-
import sys
import io
import base64
import webbrowser
import threading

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

    _, f_num, err_f = parse_funcion(d.get('f', ''))
    if err_f:
        return json_error(f'Error en f(x) para Bolzano: {err_f}')

    _, g_num, err_g = parse_funcion(d.get('g', ''))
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

    # Derivada automática si no se provee
    if df_str:
        _, df_num, err_df = parse_funcion(df_str)
        if err_df:
            return json_error(f'Error en f\'(x): {err_df}')
    else:
        try:
            x_sym = sp.Symbol('x')
            df_sym = sp.diff(f_sym, x_sym)
            df_num = sp.lambdify(x_sym, df_sym, modules=['numpy'])
        except Exception as e:
            return json_error(f'No se pudo derivar automáticamente: {e}')

    try:
        x0 = float(d['x0'])
        tol = float(d.get('tol', 1e-8))
        max_iter = int(d.get('max_iter', 50))
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    plt.close('all')
    output, raiz, error = run_capture(metodos.newton_raphson, f_num, df_num, x0, tol, max_iter)
    if error:
        return json_error(error, 500)

    # Gráfico
    try:
        rng_plot = abs(x0) * 1.5 + 2
        x_vals = np.linspace(x0 - rng_plot, x0 + rng_plot, 600)
        y_vals = f_num(x_vals)
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, y_vals, color='#2563eb', linewidth=2, label='f(x)')
        plt.axhline(0, color='#374151', linewidth=1)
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
    except Exception as e:
        return json_error(f'Parámetros inválidos: {e}')

    output, _, error = run_capture(
        metodos.reporte_newton_cotes, funcion_str, a, b, n, metodo_str, xi_eval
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
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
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
        _, f_num, err_f = parse_funcion(f_str)
        _, g_num, err_g = parse_funcion(g_str)
        if err_f:
            return json_error(f'Error en f(x) piso: {err_f}')
        if err_g:
            return json_error(f'Error en g(x) techo: {err_g}')
        try:
            n = int(d.get('n', 10000))
            a = float(d.get('a', 0))
            b = float(d.get('b', 1))
        except Exception as e:
            return json_error(f'Parámetros inválidos: {e}')
        output, _, error = run_capture(
            sim.rechazo_entre_curvas, f_num, g_num, n, a, b
        )
    else:
        return json_error(f'Tipo desconocido: {tipo}')

    if error:
        return json_error(error, 500)

    return jsonify({'output': output, 'imagen': get_graph_b64()})


# ─── Arranque ───────────────────────────────────────────────

def abrir_navegador():
    webbrowser.open('http://127.0.0.1:5000')

if __name__ == '__main__':
    threading.Timer(1.2, abrir_navegador).start()
    app.run(debug=False)
