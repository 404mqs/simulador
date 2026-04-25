# -*- coding: utf-8 -*-
"""
Métodos numéricos - Modelado y Simulación.
Funciones puras: cálculo + print. Sin ejecuciones de ejemplo.
"""

import numpy as np
import math
import sympy as sp
import scipy.integrate as spi
import scipy.stats as stats
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════
#  BISECCIÓN
# ═══════════════════════════════════════════════════════════

def biseccion_detallada(f, a, b, tol=1e-6, max_iter=100):
    def fmt(n):
        return f"{n:.4f}".rstrip('0').rstrip('.')

    fa, fb = f(a), f(b)

    print(f"{'Iter':<5} | {'a':<10} | {'b':<10} | {'xm':<10} | {'Actualiza':<10}")
    print("-" * 55)

    it = 1
    while (b - a) / 2 > tol:
        if it > max_iter:
            print(f"\n⚠️ Máximo de iteraciones ({max_iter}) alcanzado.")
            break
        xm = (a + b) / 2
        fxm = f(xm)
        actualiza = "b" if fa * fxm < 0 else "a"
        print(f"{it:<5} | {fmt(a):<10} | {fmt(b):<10} | {fmt(xm):<10} | {actualiza:<10}")
        if actualiza == "b":
            b, fb = xm, fxm
        else:
            a, fa = xm, fxm
        it += 1

    raiz = (a + b) / 2
    print(f"\nRaíz final encontrada: {raiz:.8f}")
    return raiz


# ═══════════════════════════════════════════════════════════
#  PUNTO FIJO
# ═══════════════════════════════════════════════════════════

def punto_fijo(g, x0, tol=1e-4, max_iter=50):
    def derivada_num(g, x, h=1e-6):
        return (g(x + h) - g(x)) / h

    derivada_raw = abs(derivada_num(g, x0))
    derivada_inicial = round(derivada_raw, 4)

    if derivada_inicial >= 1:
        print(f"⚠️ ERROR TEÓRICO: |g'(x0)| = {derivada_inicial} (>= 1)")
        print("El criterio no se cumple. Abortando iteración.")
        return None

    print(f"✅ Check inicial: |g'(x0)| = {derivada_inicial} (< 1). Arranca el método...\n")
    print(f"{'Iteración':<10} | {'x_actual':<12} | {'x_nuevo':<12} | {'Error':<12}")
    print("-" * 55)

    x_actual = x0
    for i in range(max_iter):
        x_nuevo = g(x_actual)
        error = abs(x_nuevo - x_actual)
        print(f"{i+1:<10} | {x_actual:<12.6f} | {x_nuevo:<12.6f} | {error:<12.6f}")
        if error < tol:
            print("-" * 55)
            print(f"🎯 Convergió a {x_nuevo:.6f} en {i+1} iteraciones.")
            return x_nuevo
        x_actual = x_nuevo

    print("-" * 55)
    print("❌ Se alcanzó el máximo de iteraciones sin converger.")
    return None


# ═══════════════════════════════════════════════════════════
#  AITKEN / STEFFENSEN
# ═══════════════════════════════════════════════════════════

def demostrar_bolzano(f, a, b):
    print("\n--- TEOREMA DE BOLZANO ---")
    fa = f(a)
    fb = f(b)
    print(f"f({a}) = {fa:.6f}")
    print(f"f({b}) = {fb:.6f}")
    if fa * fb < 0:
        print("✅ Cumple Bolzano: Hay cambio de signo, existe al menos una raíz en el intervalo.")
        return True
    else:
        print("❌ No cumple Bolzano o el intervalo no encierra una cantidad impar de raíces.")
        return False


def verificar_lipschitz_semilla(g, x0):
    print("\n--- CONDICIÓN DE LIPSCHITZ (Heurística en x0) ---")
    h = 1e-5
    derivada_x0 = abs((g(x0 + h) - g(x0 - h)) / (2 * h))
    print(f"Valor de |g'({x0})|: {derivada_x0:.3f}")
    if derivada_x0 < 1:
        print("✅ |g'(x0)| < 1. La base parece contractiva. Avanzando...")
        return True
    else:
        print("❌ |g'(x0)| >= 1. Probablemente diverja. Revisar despeje.")
        return False


def aitken_steffensen(g, x0, tol=1e-6, max_iter=50):
    print("\n--- MÉTODO DE STEFFENSEN (AITKEN ACELERADO) ---")
    print(f"{'Iter':<5} | {'xi (Base)':<10} | {'x_acc (Aitken)':<15} | {'Error':<10}")
    print("-" * 55)

    xi = x0
    for i in range(1, max_iter + 1):
        x1 = g(xi)
        x2 = g(x1)
        denominador = x2 - 2 * x1 + xi

        if abs(denominador) < 1e-15:
            print("❌ Error: Denominador nulo.")
            return xi

        x_acc = xi - ((x1 - xi) ** 2) / denominador
        error = abs(x_acc - xi)
        print(f"{i:<5} | {xi:<10.6f} | {x_acc:<15.6f} | {error:<10.2e}")

        if error < tol:
            print(f"\n✅ Convergió en {i} iteraciones.")
            print(f"🚀 Raíz aproximada (6 cifras): {x_acc:.6f}")
            return x_acc

        xi = x_acc

    print("\n❌ No convergió.")
    return xi


# ═══════════════════════════════════════════════════════════
#  NEWTON-RAPHSON
# ═══════════════════════════════════════════════════════════

def newton_raphson(f, df, x0, tol=1e-8, max_iter=50):
    col_df = "f'(xi)"
    print(f"{'Iter':<5} | {'xi':<12} | {'f(xi)':<12} | {col_df:<12} | {'x_next':<12} | {'Error':<12}")
    print("-" * 85)

    xi = x0
    for i in range(max_iter):
        f_xi = f(xi)
        df_xi = df(xi)

        if df_xi == 0:
            print("⚠️ Derivada cero. El método falla.")
            return None

        x_next = xi - f_xi / df_xi
        error = abs(x_next - xi)
        print(f"{i+1:<5} | {xi:<12.8f} | {f_xi:<12.8f} | {df_xi:<12.8f} | {x_next:<12.8f} | {error:<12.8f}")

        if error < tol:
            print(f"\n✅ Convergencia alcanzada tras {i+1} iteraciones.")
            print(f"La raíz calculada es: {x_next:.8f}")
            return x_next

        xi = x_next

    print("\n⚠️ Se alcanzó el número máximo de iteraciones sin converger.")
    return xi


# ═══════════════════════════════════════════════════════════
#  LAGRANGE
# ═══════════════════════════════════════════════════════════

def _formatear_valor(val):
    if abs(val) < 1e-9:
        return "0"
    rel_pi = val / np.pi
    if abs(rel_pi - round(rel_pi)) < 1e-5:
        n = int(round(rel_pi))
        if n == 1: return "π"
        if n == -1: return "-π"
        return f"{n}π"
    if abs(rel_pi * 2 - round(rel_pi * 2)) < 1e-5:
        n = int(round(rel_pi * 2))
        if n == 1: return "π/2"
        if n == -1: return "-π/2"
        return f"{n}π/2"
    if abs(rel_pi * 4 - round(rel_pi * 4)) < 1e-5:
        n = int(round(rel_pi * 4))
        if n == 1: return "π/4"
        if n == -1: return "-π/4"
        return f"{n}π/4"
    if val > 0:
        rel_e = np.log(val)
        if abs(rel_e - round(rel_e)) < 1e-5 and round(rel_e) != 0:
            n = int(round(rel_e))
            if n == 1: return "e"
            return f"e^{n}"
    if abs(val - round(val)) < 1e-5:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip('0').rstrip('.')


def _formato_potencia(poly):
    coeffs = poly.coeffs
    grado = len(coeffs) - 1
    partes = []
    for i, c in enumerate(coeffs):
        pwr = grado - i
        if abs(c) < 1e-7:
            continue
        signo = "+ " if c > 0 and i > 0 else ("- " if c < 0 and i > 0 else ("-" if c < 0 else ""))
        valor = abs(c)
        if pwr > 1:
            partes.append(f"{signo}{valor:.4f}x**{pwr}")
        elif pwr == 1:
            partes.append(f"{signo}{valor:.4f}x")
        else:
            partes.append(f"{signo}{valor:.4f}")
    return " ".join(partes) if partes else "0"


def _formato_potencia_geogebra(poly):
    coeffs = poly.coeffs
    grado = len(coeffs) - 1
    partes = []
    for i, c in enumerate(coeffs):
        pwr = grado - i
        if abs(c) < 1e-7:
            continue
        signo = " + " if c > 0 and i > 0 else (" - " if c < 0 and i > 0 else ("-" if c < 0 else ""))
        valor_abs = f"{abs(c):.4f}".rstrip('0').rstrip('.')
        if valor_abs == "1" and pwr > 0:
            valor_display = ""
        else:
            valor_display = valor_abs
        if pwr > 1:
            partes.append(f"{signo}{valor_display}x^{pwr}")
        elif pwr == 1:
            partes.append(f"{signo}{valor_display}x")
        else:
            partes.append(f"{signo}{valor_abs}")
    return "".join(partes).strip() if partes else "0"


def _derivada_numerica(f, x_val, orden, h=1e-3):
    if orden == 0:
        return f(x_val)
    return (_derivada_numerica(f, x_val + h / 2, orden - 1, h) -
            _derivada_numerica(f, x_val - h / 2, orden - 1, h)) / h


def lagrange(x_puntos, y_puntos, x_eval=None, funcion_exacta=None):
    n_puntos = len(x_puntos)
    grado_polinomio = n_puntos - 1
    polinomio_final = np.poly1d([0])

    header = f"{'i':<3} | {'j (j≠i)':<8} | {'X_i':<6} | {'Y_i':<6} | {'FÓRMULA CRUDA L_i(x)':<55} | {'POLINOMIO L_i(x)':<30}"
    print(header)
    print("-" * len(header))

    terminos_sumatoria = []

    for i in range(n_puntos):
        li = np.poly1d([1])
        str_numerador = ""
        str_denominador = ""
        js_utilizados = []

        for j in range(n_puntos):
            if i != j:
                js_utilizados.append(str(j))
                divisor = (x_puntos[i] - x_puntos[j])
                termino = np.poly1d([1, -x_puntos[j]]) / divisor
                li *= termino

                val_j_fmt = _formatear_valor(x_puntos[j])
                val_i_fmt = _formatear_valor(x_puntos[i])

                if val_j_fmt.startswith("-"):
                    str_numerador += f"(x + {val_j_fmt[1:]})"
                    str_denominador += f"({val_i_fmt} + {val_j_fmt[1:]})"
                else:
                    str_numerador += f"(x - {val_j_fmt})"
                    str_denominador += f"({val_i_fmt} - {val_j_fmt})"

        polinomio_final += li * y_puntos[i]
        terminos_sumatoria.append(f"({_formatear_valor(y_puntos[i])} * L_{i})")

        formula_cruda = f"{str_numerador} / {str_denominador}"
        str_js = ", ".join(js_utilizados)
        print(f"{i:<3} | {str_js:<8} | {_formatear_valor(x_puntos[i]):<6} | {_formatear_valor(y_puntos[i]):<6} | {formula_cruda:<55} | {_formato_potencia(li)}")

    print("-" * len(header))
    print("\n[ CUENTA FINAL (Σ y_i * L_i) ]")
    print(f"P(x) = {' + '.join(terminos_sumatoria)}")
    print("\n[ POLINOMIO SIMPLIFICADO ]")
    print(f"P(x) = {_formato_potencia(polinomio_final)}")

    if x_eval is not None and funcion_exacta is not None:
        valor_aprox = polinomio_final(x_eval)
        valor_exacto = funcion_exacta(x_eval)
        error_local = abs(valor_exacto - valor_aprox)

        print("=" * len(header))
        print(f"\n[ ANÁLISIS DE ERROR EN x = {_formatear_valor(x_eval)} ]")
        print(f"P({_formatear_valor(x_eval)}) (Aproximado) = {valor_aprox:.6f}")
        print(f"f({_formatear_valor(x_eval)}) (Exacto)     = {valor_exacto:.6f}")
        print(f"Error Local |f(x) - P(x)| = {error_local:.6f}")

        n_mas_1 = grado_polinomio + 1
        x_rango = np.linspace(min(x_puntos), max(x_puntos), 1000)
        valores_derivada = [abs(_derivada_numerica(funcion_exacta, xv, n_mas_1)) for xv in x_rango]
        max_derivada_n1 = max(valores_derivada)
        idx_max = valores_derivada.index(max_derivada_n1)
        x_pico_maximo = x_rango[idx_max]

        factorial_termino = math.factorial(n_mas_1)
        productoria = np.prod([abs(x_eval - xi) for xi in x_puntos])
        cota_global = (max_derivada_n1 / factorial_termino) * productoria

        print("\n" + "-" * 40)
        print("[ COTA DE ERROR GLOBAL (Paso a Paso) ]")
        print(f"\n1) Denominador: {n_mas_1}! = {factorial_termino}")
        print(f"   -> Al usar {n_puntos} puntos (n={grado_polinomio}), la fórmula exige dividir por (n+1)!.")
        print(f"\n2) Numerador (Derivada Máx): {max_derivada_n1:.6f}")
        print(f"   -> Máximo absoluto de la derivada {n_mas_1} de f(x)")
        print(f"      en [{_formatear_valor(min(x_puntos))}, {_formatear_valor(max(x_puntos))}].")
        print(f"   -> El peor caso ocurre cerca de x = {x_pico_maximo:.4f}")
        str_prod = " * ".join([f"|{_formatear_valor(x_eval)} - {_formatear_valor(xi)}|" for xi in x_puntos])
        print(f"\n3) Productoria: Π = {str_prod} = {productoria:.6f}")
        print(f"\n4) E_G <= ( {max_derivada_n1:.6f} / {factorial_termino} ) * {productoria:.6f} = {cota_global:.6f}")
        print(f"   -> El error nunca superará este valor.")

    elif x_eval is not None:
        valor_aprox = polinomio_final(x_eval)
        print(f"\n[ EVALUACIÓN EN x = {_formatear_valor(x_eval)} ]")
        print(f"P({_formatear_valor(x_eval)}) = {valor_aprox:.6f}")

    print("\n" + "=" * 50)
    print("OUTPUT PARA COPIAR EN GEOGEBRA:")
    print("=" * 50)
    print(f"Polinomio:\nP(x) = {_formato_potencia_geogebra(polinomio_final)}")
    puntos_ggb = [f"({_formatear_valor(xi)}, {_formatear_valor(yi)})"
                  for xi, yi in zip(x_puntos, y_puntos)]
    print(f"\nPuntos:\n{', '.join(puntos_ggb)}")
    print("=" * 50 + "\n")

    return polinomio_final


# ═══════════════════════════════════════════════════════════
#  DIFERENCIAS FINITAS
# ═══════════════════════════════════════════════════════════

def reporte_maestro(data_input, punto_x, h_val, orden=2,
                    limite_min=None, limite_max=None, y_values=None):
    x_sym = sp.symbols('x')
    valor_real_1 = None
    valor_real_2 = None

    if isinstance(data_input, str):
        funcion_texto = data_input.replace('np.', '')
        f_simbolica = sp.sympify(funcion_texto)
        f_numpy = sp.lambdify(x_sym, f_simbolica, 'numpy')
        f_p1_sim = sp.diff(f_simbolica, x_sym)
        f_p2_sim = sp.diff(f_simbolica, x_sym, 2)
        valor_real_1 = float(f_p1_sim.subs(x_sym, punto_x))
        valor_real_2 = float(f_p2_sim.subs(x_sym, punto_x))

        def evaluar(val):
            return float(f_numpy(val))
    else:
        tiempos = np.array(data_input)
        posiciones = np.array(y_values)

        def evaluar(val):
            idx = np.where(np.isclose(tiempos, val))[0]
            if len(idx) > 0:
                return posiciones[idx[0]]
            return None

    metodo = ""
    f1_str, f1_num = "", ""
    f2_str, f2_num = "", ""
    v_aprox, a_aprox = 0.0, 0.0

    if limite_min is not None and round(punto_x - h_val, 5) < limite_min:
        metodo = "PROGRESIVA (Forward)"
        p0 = evaluar(punto_x)
        p1 = evaluar(punto_x + h_val)
        p2 = evaluar(punto_x + 2 * h_val)
        p3 = evaluar(punto_x + 3 * h_val)

        if orden == 1:
            v_aprox = (p1 - p0) / h_val
            f1_str = "[f(x+h) - f(x)] / h"
            f1_num = f"[{p1:.4f} - {p0:.4f}] / {h_val}"
            a_aprox = (p2 - 2 * p1 + p0) / (h_val ** 2)
            f2_str = "[f(x+2h) - 2f(x+h) + f(x)] / h²"
            f2_num = f"[{p2:.4f} - 2*({p1:.4f}) + {p0:.4f}] / {h_val ** 2}"
        else:
            v_aprox = (-3 * p0 + 4 * p1 - p2) / (2 * h_val)
            f1_str = "[-3f(x) + 4f(x+h) - f(x+2h)] / 2h"
            f1_num = f"[-3*({p0:.4f}) + 4*({p1:.4f}) - {p2:.4f}] / {2 * h_val}"
            a_aprox = (2 * p0 - 5 * p1 + 4 * p2 - p3) / (h_val ** 2)
            f2_str = "[2f(x) - 5f(x+h) + 4f(x+2h) - f(x+3h)] / h²"
            f2_num = f"[2*({p0:.4f}) - 5*({p1:.4f}) + 4*({p2:.4f}) - {p3:.4f}] / {h_val ** 2}"

    elif limite_max is not None and round(punto_x + h_val, 5) > limite_max:
        metodo = "REGRESIVA (Backward)"
        p0 = evaluar(punto_x)
        p1 = evaluar(punto_x - h_val)
        p2 = evaluar(punto_x - 2 * h_val)
        p3 = evaluar(punto_x - 3 * h_val)

        if orden == 1:
            v_aprox = (p0 - p1) / h_val
            f1_str = "[f(x) - f(x-h)] / h"
            f1_num = f"[{p0:.4f} - {p1:.4f}] / {h_val}"
            a_aprox = (p0 - 2 * p1 + p2) / (h_val ** 2)
            f2_str = "[f(x) - 2f(x-h) + f(x-2h)] / h²"
            f2_num = f"[{p0:.4f} - 2*({p1:.4f}) + {p2:.4f}] / {h_val ** 2}"
        else:
            v_aprox = (3 * p0 - 4 * p1 + p2) / (2 * h_val)
            f1_str = "[3f(x) - 4f(x-h) + f(x-2h)] / 2h"
            f1_num = f"[3*({p0:.4f}) - 4*({p1:.4f}) + {p2:.4f}] / {2 * h_val}"
            a_aprox = (2 * p0 - 5 * p1 + 4 * p2 - p3) / (h_val ** 2)
            f2_str = "[2f(x) - 5f(x-h) + 4f(x-2h) - f(x-3h)] / h²"
            f2_num = f"[2*({p0:.4f}) - 5*({p1:.4f}) + 4*({p2:.4f}) - {p3:.4f}] / {h_val ** 2}"

    else:
        metodo = "CENTRAL (Mejor precisión O(h²))"
        p_mas = evaluar(punto_x + h_val)
        p_act = evaluar(punto_x)
        p_men = evaluar(punto_x - h_val)

        v_aprox = (p_mas - p_men) / (2 * h_val)
        f1_str = "[f(x+h) - f(x-h)] / 2h"
        f1_num = f"[{p_mas:.4f} - {p_men:.4f}] / {2 * h_val}"

        if p_act is not None:
            a_aprox = (p_mas - 2 * p_act + p_men) / (h_val ** 2)
            f2_str = "[f(x+h) - 2f(x) + f(x-h)] / h²"
            f2_num = f"[{p_mas:.4f} - 2*({p_act:.4f}) + {p_men:.4f}] / {h_val ** 2}"
        else:
            a_aprox = None
            f2_str = "No calculable (falta f(x) central en la tabla)"
            f2_num = "N/A"

    print(f"=== REPORTE PARA x = {punto_x} (h = {h_val}) ===")
    print(f"MÉTODO: {metodo} | ORDEN: {orden}")
    print("-" * 50)
    print("1ra DERIVADA:")
    print(f"  > Fórmula:     {f1_str}")
    print(f"  > Sustitución: {f1_num}")
    print(f"  > Aproximada:  {v_aprox:.6f}")
    if valor_real_1 is not None:
        print(f"  > Real:        {valor_real_1:.6f}")
        print(f"  > Error:       {abs(v_aprox - valor_real_1):.8f}")
    print("-" * 50)
    print("2da DERIVADA:")
    print(f"  > Fórmula:     {f2_str}")
    print(f"  > Sustitución: {f2_num}")
    if a_aprox is not None:
        print(f"  > Aproximada:  {a_aprox:.6f}")
        if valor_real_2 is not None:
            print(f"  > Real:        {valor_real_2:.6f}")
            print(f"  > Error:       {abs(a_aprox - valor_real_2):.8f}")
    else:
        print("  > Aproximada:  N/A")
    print("=" * 50 + "\n")


# ═══════════════════════════════════════════════════════════
#  NEWTON-COTES
# ═══════════════════════════════════════════════════════════

def reporte_newton_cotes(funcion_texto, a, b, n, metodo=None, xi_eval=None):
    x_sym = sp.symbols('x')
    f_sym = sp.sympify(funcion_texto)
    f_num = sp.lambdify(x_sym, f_sym, 'numpy')

    try:
        valor_real, _ = spi.quad(f_num, a, b)
    except Exception as e:
        print(f"⚠️ No se pudo calcular el valor real exacto. Error: {e}")
        valor_real = 0.0

    h = (b - a) / n
    puntos_x = np.linspace(a, b, n + 1)
    puntos_y = f_num(puntos_x)

    def sub(i):
        return "".join([chr(0x2080 + int(d)) for d in str(i)])

    if metodo is None:
        if n % 3 == 0:
            metodo = "simpson38"
            razon = "n es múltiplo de 3 (Precisión cúbica)"
        elif n % 2 == 0:
            metodo = "simpson13"
            razon = "n es par (Precisión cuadrática)"
        else:
            metodo = "trapecio"
            razon = "n es impar (Aproximación lineal)"
    else:
        razon = "Selección manual del usuario"

    metodo = metodo.lower()
    formula_t = ""
    sustitucion = ""
    integral_aprox = 0.0

    if metodo == "trapecio":
        nombre = "Regla del Trapecio Compuesta"
        str_t_internos = " + ".join([f"f(x{sub(i)})" for i in range(1, n)])
        term_t_medio = f"2*({str_t_internos})" if str_t_internos else "0"
        formula_t = f"I ≈ (h/2) * [f(x₀) + {term_t_medio} + f(x{sub(n)})]"

        str_internos = " + ".join([f"{y:.4f}" for y in puntos_y[1:-1]])
        termino_medio_str = f"2*({str_internos})" if str_internos else "0"
        integral_aprox = (h / 2) * (puntos_y[0] + 2 * np.sum(puntos_y[1:-1]) + puntos_y[-1])
        sustitucion = f"({h:.4f}/2) * [{puntos_y[0]:.4f} + {termino_medio_str} + {puntos_y[-1]:.4f}]"

    elif metodo == "simpson13":
        nombre = "Regla de Simpson 1/3 Compuesta"
        if n % 2 != 0:
            raise ValueError("n debe ser par para Simpson 1/3")

        str_t_imp = " + ".join([f"f(x{sub(i)})" for i in range(1, n, 2)])
        str_t_par = " + ".join([f"f(x{sub(i)})" for i in range(2, n, 2)])
        term_t_imp = f"4*({str_t_imp})" if str_t_imp else "0"
        term_t_par = f"2*({str_t_par})" if str_t_par else "0"
        formula_t = f"I ≈ (h/3) * [f(x₀) + {term_t_imp} + {term_t_par} + f(x{sub(n)})]"

        str_imp = " + ".join([f"{y:.4f}" for y in puntos_y[1:-1:2]])
        str_par = " + ".join([f"{y:.4f}" for y in puntos_y[2:-1:2]])
        term_imp_str = f"4*({str_imp})" if str_imp else "0"
        term_par_str = f"2*({str_par})" if str_par else "0"
        sum_imp = 4 * np.sum(puntos_y[1:-1:2])
        sum_par = 2 * np.sum(puntos_y[2:-1:2])
        integral_aprox = (h / 3) * (puntos_y[0] + sum_imp + sum_par + puntos_y[-1])
        sustitucion = f"({h:.4f}/3) * [{puntos_y[0]:.4f} + {term_imp_str} + {term_par_str} + {puntos_y[-1]:.4f}]"

    elif metodo == "simpson38":
        nombre = "Regla de Simpson 3/8 Compuesta"
        if n % 3 != 0:
            raise ValueError("n debe ser múltiplo de 3 para Simpson 3/8")

        coefs = []
        for i in range(n + 1):
            if i == 0 or i == n:
                coefs.append(1)
            elif i % 3 == 0:
                coefs.append(2)
            else:
                coefs.append(3)

        partes_t = []
        for i, c in enumerate(coefs):
            tag = f"f(x{sub(i)})"
            if c == 1:
                partes_t.append(tag)
            elif c == 2:
                partes_t.append(f"2·{tag}")
            else:
                partes_t.append(f"3·{tag}")
        formula_t = f"I ≈ (3h/8) * [{' + '.join(partes_t)}]"

        partes_num = []
        for c, y in zip(coefs, puntos_y):
            if c == 1:
                partes_num.append(f"{y:.4f}")
            else:
                partes_num.append(f"{c}·{y:.4f}")
        integral_aprox = (3 * h / 8) * sum(c * y for c, y in zip(coefs, puntos_y))
        sustitucion = f"(3·{h:.4f}/8) * [{' + '.join(partes_num)}]"

    else:
        raise ValueError(f"Método desconocido: {metodo}. Use: trapecio, simpson13, simpson38")

    print(f"{'='*65}")
    print(f"SISTEMA DE INTEGRACIÓN NEWTON-COTES")
    print(f"{'='*65}")
    print(f"Función: f(x) = {funcion_texto}")
    print(f"Intervalo: [a={a}, b={b}]  |  n = {n}  |  h = {h:.6f}")
    print(f"Método Utilizado: {nombre}")
    print(f"Razón de selección: {razon}")
    print(f"{'-'*65}")
    print(f"Fórmula Teórica:\n  {formula_t}")
    print(f"\nSustitución Numérica:\n  {sustitucion}")
    print(f"{'-'*65}")
    print(f"RESULTADO APROXIMADO: {integral_aprox:.10f}")
    print(f"RESULTADO REAL (E):   {valor_real:.10f}")
    print(f"ERROR ABSOLUTO (Ea):  {abs(valor_real - integral_aprox):.12f}")

    if xi_eval is not None:
        print(f"{'-'*65}")
        print(f"CÁLCULO DEL ERROR DE TRUNCAMIENTO TEÓRICO (ξ = {xi_eval})")
        print(f"{'-'*65}")

        if metodo == "trapecio":
            derivada = sp.diff(f_sym, x_sym, 2)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 12
            h2 = h ** 2
            et = coef * h2 * val_d
            print(f"1. Fórmula: Et = -[(b-a)/12] * h² * f''(ξ)")
            print(f"2. Derivada f''(x): {sp.simplify(derivada)}")
            print(f"3. Evaluando f''({xi_eval}): {val_d:.6f}")
            print(f"4. Sustitución: Et = -[({b}-{a})/12] * ({h:.4f})² * ({val_d:.6f})")
            print(f"5. Cuenta parcial: Et = ({coef:.6f}) * ({h2:.6f}) * ({val_d:.6f})")
            print(f"🚀 Et = {et:.8f}")

        elif metodo == "simpson13":
            derivada = sp.diff(f_sym, x_sym, 4)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 180
            h4 = h ** 4
            et = coef * h4 * val_d
            print(f"1. Fórmula: Es = -[(b-a)/180] * h⁴ * f''''(ξ)")
            print(f"2. Derivada f''''(x): {sp.simplify(derivada)}")
            print(f"3. Evaluando f''''({xi_eval}): {val_d:.6f}")
            print(f"4. Sustitución: Es = -[({b}-{a})/180] * ({h:.4f})⁴ * ({val_d:.6f})")
            print(f"5. Cuenta parcial: Es = ({coef:.6f}) * ({h4:.6f}) * ({val_d:.6f})")
            print(f"🚀 Es = {et:.8f}")

        elif metodo == "simpson38":
            derivada = sp.diff(f_sym, x_sym, 4)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 80
            h4 = h ** 4
            et = coef * h4 * val_d
            print(f"1. Fórmula: E38 = -[(b-a)/80] * h⁴ * f''''(ξ)")
            print(f"2. Derivada f''''(x): {sp.simplify(derivada)}")
            print(f"3. Evaluando f''''({xi_eval}): {val_d:.6f}")
            print(f"4. Sustitución: E38 = -[({b}-{a})/80] * ({h:.4f})⁴ * ({val_d:.6f})")
            print(f"5. Cuenta parcial: E38 = ({coef:.6f}) * ({h4:.6f}) * ({val_d:.6f})")
            print(f"🚀 E38 = {et:.8f}")

    print(f"{'='*65}\n")
    return integral_aprox


# ═══════════════════════════════════════════════════════════
#  MONTECARLO
# ═══════════════════════════════════════════════════════════

class SimuladorMontecarlo:
    def __init__(self, n_simulaciones=100000, semilla=None):
        self.n_default = n_simulaciones
        self.semilla = semilla
        self.rng = np.random.default_rng(semilla)

    def _obtener_z(self, nivel_confianza):
        alfa = 1 - (nivel_confianza / 100.0)
        return stats.norm.ppf(1 - alfa / 2)

    def estimar_pi_detallado(self, n_tiros=10000):
        print("\n" + "═" * 70)
        print(" RESOLUCIÓN PASO A PASO: APROXIMACIÓN DE PI (MUESTREO POR RECHAZO)")
        print("═" * 70)
        print("DATOS DEL MODELO:")
        print(" - Figura contenedora: Cuadrado de lado 2 (Área = 4)")
        print(" - Figura de interés:  Círculo de radio 1 (Área = π)")
        print(f" - Muestra (n):        {n_tiros} puntos aleatorios")

        print("\n" + "─" * 70)
        print("[PASO 1] LANZAMIENTO DE PUNTOS ALEATORIOS")
        print("─" * 70)

        rng = np.random.default_rng(self.semilla)
        x = rng.uniform(-1, 1, n_tiros)
        y = rng.uniform(-1, 1, n_tiros)
        dentro = x ** 2 + y ** 2 <= 1
        aciertos = np.sum(dentro)

        print(f"> Puntos DENTRO del círculo: {aciertos}")
        print(f"> Puntos FUERA (Rechazados): {n_tiros - aciertos}")

        print("\n" + "─" * 70)
        print("[PASO 2] CÁLCULO DE LA PROPORCIÓN Y DESPEJE DE π")
        print("─" * 70)

        proporcion = aciertos / n_tiros
        pi_estimado = 4 * proporcion

        print("> RELACIÓN GEOMÉTRICA:")
        print("  Puntos_Adentro / Total ≈ Área_Círculo / Área_Cuadrado")
        print("  Puntos_Adentro / Total ≈ π / 4")
        print("\n> SUSTITUCIÓN Y RESULTADO:")
        print(f"  π ≈ 4 * ({aciertos} / {n_tiros})")
        print(f"  π ≈ 4 * {proporcion:.6f}")
        print(f"  π ≈ {pi_estimado:.6f}")
        print("═" * 70 + "\n")

        # Graph
        plt.figure(figsize=(7, 7))
        plt.scatter(x[~dentro], y[~dentro], color='red', s=1, alpha=0.4, label='Fuera')
        plt.scatter(x[dentro], y[dentro], color='green', s=1, alpha=0.5, label='Dentro')
        theta = np.linspace(0, 2 * np.pi, 300)
        plt.plot(np.cos(theta), np.sin(theta), 'b-', linewidth=2)
        plt.xlim(-1.1, 1.1)
        plt.ylim(-1.1, 1.1)
        plt.gca().set_aspect('equal')
        plt.title(f"Estimación de π = {pi_estimado:.5f}  (n={n_tiros})", fontweight='bold')
        plt.legend(markerscale=5)
        plt.grid(True, linestyle='--', alpha=0.4)

        return pi_estimado

    def estimar_con_n_fijo_detallado(self, funcion, a, b, n=None, nivel_confianza=95):
        if n is None:
            n = self.n_default
        z_critico = self._obtener_z(nivel_confianza)
        rng = np.random.default_rng(self.semilla)
        x = rng.uniform(a, b, n)
        y_vals = funcion(x)

        print("═" * 80)
        print(f" RESOLUCIÓN ULTRA DETALLADA: INTEGRAL SIMPLE (Confianza {nivel_confianza}%)")
        print("═" * 80)

        ancho = b - a
        print(f"\n[ DATOS INICIALES ]")
        print(f"  a = {a}  |  b = {b}  |  (b-a) = {ancho}  |  n = {n}")

        print(f"\n[ PRIMERAS 3 ITERACIONES ]")
        for i in range(min(3, n)):
            print(f"  i={i+1} | x_{i+1} = {x[i]:.6f}  -->  f(x_{i+1}) = {y_vals[i]:.6f}")
        print(f"  ... (hasta {n} evaluaciones)")

        media_y = np.mean(y_vals)
        area_final = ancho * media_y
        print(f"\n[ 1. ÁREA ]")
        print(f"  Media = Σf(x_i) / n = {np.sum(y_vals):.4f} / {n} = {media_y:.6f}")
        print(f"  Área  = (b-a) * Media = {ancho:.4f} * {media_y:.6f} = {area_final:.6f}")

        suma_cuadrados = np.sum((y_vals - media_y) ** 2)
        desviacion = np.sqrt(suma_cuadrados / (n - 1))
        print(f"\n[ 2. DESVÍO ESTÁNDAR MUESTRAL (s) ]")
        print(f"  s = √( {suma_cuadrados:.4f} / {n - 1} ) = {desviacion:.6f}")

        error_estandar = ancho * (desviacion / np.sqrt(n))
        print(f"\n[ 3. ERROR ESTÁNDAR ]")
        print(f"  EE = (b-a) * (s / √n) = {ancho:.4f} * ({desviacion:.6f} / √{n}) = {error_estandar:.6f}")

        error_logrado = z_critico * error_estandar
        print(f"\n[ 4. MARGEN DE ERROR MÁXIMO ]")
        print(f"  Error = Z * EE = {z_critico:.4f} * {error_estandar:.6f} = {error_logrado:.6f}")

        ic_inf = area_final - error_logrado
        ic_sup = area_final + error_logrado
        print(f"\n[ 5. INTERVALO DE CONFIANZA ]")
        print(f"  IC = [ {area_final:.6f} - {error_logrado:.6f} , {area_final:.6f} + {error_logrado:.6f} ]")
        print(f"  IC = [ {ic_inf:.6f} , {ic_sup:.6f} ]")
        print("═" * 80 + "\n")

        return area_final

    def estimar_doble_con_n_fijo_detallado(self, funcion, a, b, c, d, n=None, nivel_confianza=90):
        if n is None:
            n = self.n_default
        z_critico = self._obtener_z(nivel_confianza)
        rng = np.random.default_rng(self.semilla)
        x = rng.uniform(a, b, n)
        y = rng.uniform(c, d, n)
        z_vals = funcion(x, y)

        print("═" * 80)
        print(f" RESOLUCIÓN ULTRA DETALLADA: INTEGRAL DOBLE (Confianza {nivel_confianza}%)")
        print("═" * 80)

        area_base = (b - a) * (d - c)
        print(f"\n[ DATOS INICIALES ]")
        print(f"  Límites X = [{a}, {b}]  |  Límites Y = [{c}, {d}]")
        print(f"  Área Base = (b-a)*(d-c) = {area_base}  |  n = {n}")

        print(f"\n[ PRIMERAS 3 ITERACIONES ]")
        for i in range(min(3, n)):
            print(f"  i={i+1} | x={x[i]:.4f}, y={y[i]:.4f}  -->  f(x,y) = {z_vals[i]:.6f}")
        print(f"  ... (hasta {n})")

        media_z = np.mean(z_vals)
        volumen_final = area_base * media_z
        print(f"\n[ 1. VOLUMEN ]")
        print(f"  Media = {np.sum(z_vals):.4f} / {n} = {media_z:.6f}")
        print(f"  Vol   = Área_Base * Media = {area_base} * {media_z:.6f} = {volumen_final:.6f}")

        suma_cuadrados = np.sum((z_vals - media_z) ** 2)
        desviacion = np.sqrt(suma_cuadrados / (n - 1))
        error_estandar = area_base * (desviacion / np.sqrt(n))
        error_logrado = z_critico * error_estandar

        print(f"\n[ 2. ESTADÍSTICAS Y ERROR ]")
        print(f"  s   = √( {suma_cuadrados:.4f} / {n - 1} ) = {desviacion:.6f}")
        print(f"  EE  = {area_base} * ({desviacion:.6f} / √{n}) = {error_estandar:.6f}")
        print(f"  Margen = Z * EE = {z_critico:.4f} * {error_estandar:.6f} = {error_logrado:.6f}")

        print(f"\n[ 3. INTERVALO DE CONFIANZA ]")
        print(f"  IC = [ {volumen_final:.6f} - {error_logrado:.6f} , {volumen_final:.6f} + {error_logrado:.6f} ]")
        print(f"  IC = [ {volumen_final - error_logrado:.6f} , {volumen_final + error_logrado:.6f} ]")
        print("═" * 80 + "\n")

        return volumen_final

    def integrar_con_error_objetivo(self, funcion, a, b, error_maximo, confianza_z, n_piloto=1000):
        escala = b - a
        print("\n" + "═" * 70)
        print(" RESOLUCIÓN PASO A PASO: ESTIMACIÓN POR MUESTREO ALEATORIO")
        print("═" * 70)
        print(f"DATOS INICIALES:")
        print(f" - a={a}  b={b}  Escala={escala}  Error exigido={error_maximo}  Z={confianza_z}")

        print("\n" + "─" * 70)
        print(f"[PASO 1] PRUEBA PILOTO (n = {n_piloto})")
        print("─" * 70)

        rng = np.random.default_rng(self.semilla)
        x_piloto = rng.uniform(a, b, n_piloto)
        y_piloto = funcion(x_piloto)
        y_prom = np.mean(y_piloto)
        suma_dif2 = np.sum((y_piloto - y_prom) ** 2)
        s_piloto = np.sqrt(suma_dif2 / (n_piloto - 1))

        print("> S = √[ Σ(yi - ȳ)² / (n-1) ]")
        print(f"  ȳ = {y_prom:.6f}")
        print(f"  Σ(yi-ȳ)² = {suma_dif2:.6f}  |  n-1 = {n_piloto-1}")
        print(f"  S = {s_piloto:.6f}")

        print("\n" + "─" * 70)
        print("[PASO 2] TAMAÑO DE MUESTRA FINAL (N)")
        print("─" * 70)

        n_float = ((confianza_z * s_piloto * escala) / error_maximo) ** 2
        n_necesario = math.ceil(n_float)

        print("> N = [ (Z * S * escala) / E ]²")
        print(f"  N = [ ({confianza_z} * {s_piloto:.6f} * {escala}) / {error_maximo} ]²")
        print(f"  N = {n_float:.4f}  -->  N = {n_necesario} (redondeo hacia arriba)")

        print("\n" + "─" * 70)
        print(f"[PASO 3] SIMULACIÓN FINAL (N = {n_necesario})")
        print("─" * 70)

        x_final = rng.uniform(a, b, n_necesario)
        y_final = funcion(x_final)
        prom_final = np.mean(y_final)
        area_final = escala * prom_final
        s_final = np.std(y_final, ddof=1)
        error_logrado = escala * (s_final / np.sqrt(n_necesario)) * confianza_z

        print(f"> Área = {escala} * {prom_final:.6f} = {area_final:.6f}")
        print(f"> Error logrado = {error_logrado:.6f}  (exigido: {error_maximo})")
        if error_logrado <= error_maximo:
            print(f"  ✅ ¡ÉXITO! Error logrado <= exigido.")
        else:
            print(f"  ⚠️ Error logrado supera al exigido. Revisar cálculos.")

        ic_inf = area_final - error_logrado
        ic_sup = area_final + error_logrado
        print("\n" + "═" * 70)
        print(f" Área Estimada:   {area_final:.6f}")
        print(f" Error Logrado:   {error_logrado:.6f}")
        print(f" IC = [ {ic_inf:.6f} , {ic_sup:.6f} ]")
        print("═" * 70 + "\n")

        return area_final

    def rechazo_entre_curvas(self, f_piso, g_techo, n=10000, a=0, b=1):
        rng = np.random.default_rng(self.semilla)
        x = rng.uniform(a, b, n)
        y = rng.uniform(0, 1, n)

        techo = g_techo(x)
        piso = f_piso(x)
        aceptados = (y >= piso) & (y <= techo)
        aciertos = np.sum(aceptados)
        area_caja = (b - a) * 1.0
        area_estimada = area_caja * (aciertos / n)

        print("═" * 60)
        print(" RESULTADOS: MÉTODO DE RECHAZO (ÁREA ENTRE CURVAS)")
        print("═" * 60)
        print(f" Dardos Totales:     {n}")
        print(f" Dardos Aceptados:   {aciertos}")
        print(f" Tasa de Aceptación: {aciertos/n*100:.2f}%")
        print(f" Área Estimada:      {area_estimada:.6f}")
        print("═" * 60)

        # Graph
        x_lin = np.linspace(a, b, 500)
        plt.figure(figsize=(8, 8))
        plt.scatter(x[~aceptados], y[~aceptados], color='red', s=2, alpha=0.4, label='Rechazados')
        plt.scatter(x[aceptados], y[aceptados], color='green', s=2, alpha=0.6, label='Aceptados')
        plt.plot(x_lin, f_piso(x_lin), 'b-', linewidth=2, label='f(x) Piso')
        plt.plot(x_lin, g_techo(x_lin), 'k-', linewidth=2, label='g(x) Techo')
        plt.title(f"Rechazo entre curvas (n={n})\nÁrea ≈ {area_estimada:.4f}", fontweight='bold')
        plt.xlim(a - 0.05, b + 0.05)
        plt.ylim(-0.05, 1.05)
        plt.legend(markerscale=5)
        plt.grid(True, linestyle='--', alpha=0.5)

        return area_estimada
