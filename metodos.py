# -*- coding: utf-8 -*-
"""
Métodos numéricos - Modelado y Simulación.
Funciones puras: cálculo + print. Sin ejecuciones de ejemplo.
"""

import re
import numpy as np
import math
import sympy as sp
import scipy.integrate as spi
import scipy.stats as stats
import matplotlib.pyplot as plt
import concurrent.futures


# ═══════════════════════════════════════════════════════════
#  HELPER: pretty-print de expresiones simbólicas
# ═══════════════════════════════════════════════════════════
_SUP_MAP = {'0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹','-':'⁻','+':'⁺'}


def pretty(expr):
    """Convierte una expresión sympy / string Python a notación legible.
    Ejemplos:
      sqrt(2)*x**(2*x-1)*(log(x)+1)**2  →  √2·x^(2x-1)·(ln(x)+1)²
    """
    s = str(expr) if not isinstance(expr, str) else expr

    def to_sup(t):
        return ''.join(_SUP_MAP.get(c, c) for c in t)

    # 1. Potencias con paréntesis: **(...) → ^(...)
    while True:
        new_s = re.sub(r'\*\*\(([^()]*)\)', r'^(\1)', s)
        if new_s == s:
            break
        s = new_s
    # 2. Potencias simples: **letra → ^letra
    s = re.sub(r'\*\*([a-zA-Z])', r'^\1', s)
    # 3. Potencias enteras: **n → superscript Unicode
    s = re.sub(r'\*\*(-?\d+)', lambda m: to_sup(m.group(1)), s)
    # 4. sqrt(x) → √(x)  ;  √(N) → √N para enteros
    s = re.sub(r'\bsqrt\(', '√(', s)
    s = re.sub(r'√\((\d+)\)', r'√\1', s)
    # 5. log → ln
    s = re.sub(r'\blog\(', 'ln(', s)
    # 6. exp(x) → e^(x), e^x para 1 caracter
    s = re.sub(r'\bexp\(([a-zA-Z0-9])\)', r'e^\1', s)
    s = re.sub(r'\bexp\(', 'e^(', s)
    # 7. pi → π, E → e (constante de Euler)
    s = re.sub(r'\bpi\b', 'π', s)
    s = re.sub(r'\bE\b', 'e', s)
    # 8. * → ·  (multiplicación)
    s = s.replace('*', '·')
    # 9. _u → u (variable de sustitución de sympy)
    s = re.sub(r'\b_u\b', 'u', s)
    return s


# ═══════════════════════════════════════════════════════════
#  BISECCIÓN
# ═══════════════════════════════════════════════════════════

def biseccion_detallada(f, a, b, tol=1e-6, max_iter=100):
    def fmt(n):
        return f"{n:.4f}".rstrip('0').rstrip('.')

    fa, fb = f(a), f(b)

    print(f"{'Iter':<5} | {'a':<10} | {'b':<10} | {'xm':<10} | {'Actualiza':<10}")
    print("-" * 55)

    it = 0
    while (b - a) / 2 > tol:
        if it >= max_iter:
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
        print(f"{i:<10} | {x_actual:<12.6f} | {x_nuevo:<12.6f} | {error:<12.6f}")
        if error < tol:
            print("-" * 55)
            print(f"🎯 Convergió a {x_nuevo:.6f} en {i+1} iteraciones.")
            return x_nuevo
        x_actual = x_nuevo

    print("-" * 55)
    print("❌ Se alcanzó el máximo de iteraciones sin converger.")
    return None


# ═══════════════════════════════════════════════════════════
#  BÚSQUEDA AUTOMÁTICA DE g(x) DESDE f(x)
# ═══════════════════════════════════════════════════════════

def _buscar_g_desde_f(f_sym, x, x0):
    """
    Dado f(x) y una semilla x0, encuentra g(x) tal que f(x)=0 ⟺ x=g(x)
    y |g'(x0)| < 1 (condición de Lipschitz).

    Estrategias:
      1. sp.solve algebraico directo (con timeout)
      2. Para cada término aditivo T donde x aparece como factor:
         mueve el resto al otro lado y divide: x = -resto / (T/x)

    Retorna (g_sym, g_num) o (None, None).
    """
    H = 1e-5
    x0f = float(x0)

    def lipschitz(g_s):
        try:
            gn = sp.lambdify(x, g_s, 'numpy')
            val = abs((gn(x0f + H) - gn(x0f - H)) / (2 * H))
            return round(float(val), 6)
        except Exception:
            return None

    def x_es_factor(t):
        """True si x aparece como factor directo en el término t."""
        for a in sp.Mul.make_args(t):
            if a is x:
                return True
        return False

    def cofactor(t):
        """Devuelve el producto de todos los factores de t excepto x."""
        args = [a for a in sp.Mul.make_args(t) if a is not x]
        return sp.Mul(*args) if args else sp.Integer(1)

    candidatas = []  # (g_sym, pasos[], lip_val)

    # --- Estrategia 1: sp.solve con timeout ---
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(sp.solve, f_sym, x)
            try:
                sols = fut.result(timeout=5)
            except concurrent.futures.TimeoutError:
                sols = []
        for s in sols:
            lip = lipschitz(s)
            pasos = [
                f"  Partimos de f(x) = 0:",
                f"    {pretty(f_sym)} = 0",
                f"  Sympy despeja algebraicamente:",
                f"    x = {pretty(s)}",
                f"  g(x) = {pretty(s)}",
            ]
            candidatas.append((s, pasos, lip))
    except Exception:
        pass

    def x_pow_info(t):
        """Si t = c * x**n (c constante, n entero >= 1), retorna (c, n). Sino None."""
        coeff, rest = t.as_coeff_Mul()
        if rest is x:
            return coeff, 1
        if isinstance(rest, sp.Pow) and rest.base is x:
            exp = rest.exp
            if isinstance(exp, sp.Integer) and int(exp) >= 2 and not coeff.has(x):
                return coeff, int(exp)
        return None

    terms = list(sp.Add.make_args(f_sym))
    if len(terms) == 1:
        terms = list(sp.Add.make_args(sp.expand(f_sym)))

    # --- Estrategia 2: x como factor directo (ej: 2·x·cos(x)) ---
    for i, t in enumerate(terms):
        if not x_es_factor(t):
            continue
        try:
            otros = cofactor(t)
            otros_term = [terms[j] for j in range(len(terms)) if j != i]
            resto = sp.Add(*otros_term) if otros_term else sp.Integer(0)
            g = sp.simplify(-resto / otros)
            lip = lipschitz(g)
            pasos = [
                f"  Partimos de f(x) = 0:",
                f"    {pretty(f_sym)} = 0",
                f"  Movemos los demas terminos al otro lado:",
                f"    {pretty(t)} = {pretty(-resto)}",
                f"  Dividimos por {pretty(otros)}:",
                f"    x = {pretty(g)}",
                f"  g(x) = {pretty(g)}",
            ]
            candidatas.append((g, pasos, lip))
        except Exception:
            continue

    # --- Estrategia 3: c·x**n → tomar raíz n-ésima (ej: x**3 = sin(x)+5) ---
    for i, t in enumerate(terms):
        info = x_pow_info(t)
        if info is None:
            continue
        try:
            c, n = info
            otros_term = [terms[j] for j in range(len(terms)) if j != i]
            resto = sp.Add(*otros_term) if otros_term else sp.Integer(0)
            inner = sp.simplify(-resto / c)
            g = sp.Pow(inner, sp.Rational(1, n))
            lip = lipschitz(g)
            raiz_str = f"raiz {n}" if n > 1 else ""
            pasos = [
                f"  Partimos de f(x) = 0:",
                f"    {pretty(f_sym)} = 0",
                f"  Movemos los demas terminos al otro lado:",
                f"    {pretty(t)} = {pretty(-resto)}",
                f"  Dividimos por {pretty(c)} y tomamos {raiz_str}:",
                f"    x = {pretty(g)}",
                f"  g(x) = {pretty(g)}",
            ]
            candidatas.append((g, pasos, lip))
        except Exception:
            continue

    # --- Estrategia 4: Despeje via funcion inversa ---
    # Si un termino es c*trans(u(x)) con trans en {ln, exp, sin, cos, tan, sqrt}
    # y u(x) lineal en x, despejamos x aplicando la inversa.
    INVERSAS = [
        (sp.log,  lambda v: sp.exp(v),    'ln',     'exp'),
        (sp.exp,  lambda v: sp.log(v),    'exp',    'ln'),
        (sp.sin,  lambda v: sp.asin(v),   'sin',    'arcsin'),
        (sp.cos,  lambda v: sp.acos(v),   'cos',    'arccos'),
        (sp.tan,  lambda v: sp.atan(v),   'tan',    'arctan'),
        (sp.sinh, lambda v: sp.asinh(v),  'sinh',   'arcsinh'),
        (sp.cosh, lambda v: sp.acosh(v),  'cosh',   'arccosh'),
        (sp.tanh, lambda v: sp.atanh(v),  'tanh',   'arctanh'),
    ]
    for fn_directa, fn_inversa, nombre_dir, nombre_inv in INVERSAS:
        for i, t in enumerate(terms):
            try:
                coeff, rest_factor = t.as_coeff_Mul()
                if not isinstance(rest_factor, fn_directa):
                    continue
                if coeff.has(x):
                    continue
                u_inner = rest_factor.args[0]
                if not u_inner.has(x):
                    continue
                poly = sp.Poly(sp.expand(u_inner), x)
                if poly.degree() != 1:
                    continue
                a_lin, b_lin = poly.all_coeffs()
                otros_term = [terms[j] for j in range(len(terms)) if j != i]
                resto = sp.Add(*otros_term) if otros_term else sp.Integer(0)
                rhs = sp.simplify(-resto / coeff)
                u_value = fn_inversa(rhs)
                g = sp.simplify((u_value - b_lin) / a_lin)
                lip = lipschitz(g)
                pasos = [
                    f"  Partimos de f(x) = 0:",
                    f"    {pretty(f_sym)} = 0",
                    f"  Aislamos el termino con {nombre_dir}:",
                    f"    {pretty(t)} = {pretty(-resto)}",
                    f"  Aplicamos la inversa ({nombre_inv}) a ambos lados:",
                    f"    {pretty(u_inner)} = {nombre_inv}({pretty(rhs)})",
                    f"  Despejamos x:",
                    f"    x = {pretty(g)}",
                    f"  g(x) = {pretty(g)}",
                ]
                candidatas.append((g, pasos, lip))
            except Exception:
                continue

    # --- Estrategia 5: Fallback universal g(x) = x + alpha * f(x) ---
    # Para cualquier f derivable, g(x) = x + alpha*f(x) tiene los mismos puntos
    # fijos que las raices de f. Eligiendo alpha bien, |g'(x0)| < 1.
    try:
        df_sym_local = sp.diff(f_sym, x)
        df_lambdified = sp.lambdify(x, df_sym_local, 'numpy')
        df_x0_val = float(df_lambdified(x0f))
        if math.isfinite(df_x0_val):
            alphas = [(sp.Integer(-1), "Restamos f(x):  g(x) = x - f(x)"),
                      (sp.Integer(1),  "Sumamos f(x):  g(x) = x + f(x)")]
            if abs(df_x0_val) > 1e-10:
                a_newton = round(-1.0 / df_x0_val, 6)
                alphas.append((sp.Float(a_newton),
                               f"Tomamos alpha = -1/f'(x0) ~ {a_newton:.4f} (forma optima)"))
            for alpha, descripcion in alphas:
                try:
                    g = sp.simplify(x + alpha * f_sym)
                    lip = lipschitz(g)
                    if lip is None:
                        continue
                    pasos = [
                        f"  Partimos de f(x) = 0:",
                        f"    {pretty(f_sym)} = 0",
                        f"  {descripcion}",
                        f"    x = x + ({alpha})*({pretty(f_sym)})",
                        f"  g(x) = {pretty(g)}",
                    ]
                    candidatas.append((g, pasos, lip))
                except Exception:
                    continue
    except Exception:
        pass

    if not candidatas:
        print("\n  ⚠️  No se encontro g(x) automaticamente. Ingresala manualmente.")
        return None, None

    # Ordenar: primero las válidas (lip < 1), luego el resto
    validas   = [(g, p, l) for g, p, l in candidatas if l is not None and l < 1]
    invalidas = [(g, p, l) for g, p, l in candidatas if l is None or l >= 1]
    ranking   = sorted(validas, key=lambda t: t[2]) + \
                sorted(invalidas, key=lambda t: t[2] if t[2] is not None else 9999)

    if not ranking:
        return None, None

    best_g, best_pasos, best_lip = ranking[0]

    # Imprimir procedimiento
    print("\n" + "=" * 60)
    print(" DESPEJE AUTOMATICO DE g(x) DESDE f(x)")
    print("=" * 60)
    for linea in best_pasos:
        print(linea)
    print()
    if best_lip is not None and best_lip < 1:
        print(f"  OK Lipschitz en x0={x0f}: |g'(x0)| aprox {best_lip:.6f} < 1 -> valida")
    else:
        print(f"  AVISO |g'(x0)| aprox {best_lip} -- no cumple Lipschitz, puede diverger")

    # Mostrar otras candidatas
    if len(ranking) > 1:
        print(f"\n  Otras candidatas evaluadas:")
        for g_alt, _, l_alt in ranking[1:]:
            estado = f"|g'(x0)| aprox {l_alt:.4f}" if l_alt is not None else "error al evaluar"
            marca = "OK" if (l_alt is not None and l_alt < 1) else "XX"
            print(f"    [{marca}]  g(x) = {pretty(g_alt)}   ({estado})")

    try:
        g_num = sp.lambdify(x, best_g, 'numpy')
        return best_g, g_num
    except Exception:
        return None, None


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
    for i in range(max_iter):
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
            print(f"\n✅ Convergió en {i+1} iteraciones.")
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
        print(f"{i:<5} | {xi:<12.8f} | {f_xi:<12.8f} | {df_xi:<12.8f} | {x_next:<12.8f} | {error:<12.8f}")

        if error < tol:
            print(f"\n✅ Convergencia alcanzada tras {i+1} iteraciones.")
            print(f"La raíz calculada es: {x_next:.8f}")
            return x_next

        xi = x_next

    print("\n⚠️ Se alcanzó el número máximo de iteraciones sin converger.")
    return xi


def _scan_x0_redondo(f_num, a, b):
    """
    Escanea [a,b] con pasos redondos y devuelve (x0, scan_list, subintervalo).
    scan_list: [(x, f(x)), ...]
    subintervalo: (x_left, x_right) donde ocurre el cambio de signo, o None.
    """
    rng = b - a
    if rng <= 1:
        step = 0.1
    elif rng <= 4:
        step = 0.5
    else:
        step = 1.0

    pts = []
    x = float(a)
    while x <= float(b) + 1e-10:
        pts.append(round(x, 8))
        x += step
    if not pts or abs(pts[-1] - float(b)) > 1e-10:
        pts.append(float(b))

    scan = []
    for p in pts:
        try:
            scan.append((p, float(f_num(p))))
        except Exception:
            pass

    # Buscar primer cambio de signo
    for i in range(len(scan) - 1):
        x1, f1 = scan[i]
        x2, f2 = scan[i + 1]
        if f1 * f2 <= 0:
            x0 = x1 if abs(f1) <= abs(f2) else x2
            return x0, scan, (x1, x2), step
    # Sin cambio de signo, devolver el de menor |f|
    best = min(scan, key=lambda t: abs(t[1]))
    return best[0], scan, None, step


def newton_raphson_elaborado(f_num, df_num, x0=None, tol=1e-8, max_iter=50,
                              f_pretty=None, df_pretty=None, a=None, b=None):
    """Newton-Raphson con output elaborado (para copiar al examen).
    Si x0 es None y se proveen a y b, calcula x0 automáticamente con scan redondo.
    """
    W = 72
    print("█" * W)
    print("  NEWTON-RAPHSON — Raíz con 8 cifras significativas")
    print("█" * W)
    if f_pretty:
        print(f"\n  f(x)  = {f_pretty}")
    if df_pretty:
        print(f"  f'(x) = {df_pretty}   (derivada simbólica)")

    # Bolzano
    if a is not None and b is not None:
        print(f"\n{'═'*W}")
        print(f"  PASO 1) VERIFICACIÓN DE BOLZANO en [{a}, {b}]")
        print(f"{'═'*W}")
        fa, fb = f_num(float(a)), f_num(float(b))
        prod = fa * fb
        print(f"\n  f({a}) = {fa:.8f}")
        print(f"  f({b}) = {fb:.8f}")
        print(f"  f({a}) · f({b}) = {prod:.4e}")
        if prod < 0:
            print(f"  ✅ Cambio de signo → existe al menos una raíz en [{a}, {b}]")
        else:
            print(f"  ⚠️  Sin cambio de signo — la raíz puede no estar en ese intervalo")

    # Semilla
    print(f"\n{'═'*W}")
    print("  PASO 2) SELECCIÓN DE SEMILLA x₀")
    print(f"{'═'*W}")

    sub = None
    if x0 is None and a is not None and b is not None:
        # Scan de puntos redondos
        x0, scan, sub, step = _scan_x0_redondo(f_num, a, b)
        fmt_step = int(step) if step == int(step) else step
        print(f"\n  Evaluamos f en puntos redondos de [{a}, {b}] (paso = {fmt_step}):\n")
        print(f"  {'x':>8}  │  {'f(x)':>14}  │  signo")
        print(f"  {'─'*8}──┼──{'─'*14}──┼──{'─'*6}")
        for xi, fxi in scan:
            signo = "(+)" if fxi > 0 else "(-)"
            marker = "  ← cambio de signo" if sub and abs(xi - sub[1]) < 1e-9 and fxi * f_num(sub[0]) <= 0 else ""
            xi_str = int(xi) if xi == int(xi) else xi
            print(f"  {xi_str!s:>8}  │  {fxi:>14.8f}  │  {signo}{marker}")
        if sub:
            s0, s1 = sub
            s0d = int(s0) if s0 == int(s0) else s0
            s1d = int(s1) if s1 == int(s1) else s1
            print(f"\n  Cambio de signo entre x={s0d} y x={s1d} → raíz en [{s0d}, {s1d}]")
            x0d = int(x0) if x0 == int(x0) else x0
            print(f"  Elegimos  x₀ = {x0d}  (|f({x0d})| = {abs(f_num(x0)):.4f})")
        else:
            x0d = int(x0) if x0 == int(x0) else x0
            print(f"\n  No se detectó cambio de signo claro; elegimos el punto de menor |f|:")
            print(f"  x₀ = {x0d}")
    elif x0 is not None:
        x0d = int(x0) if x0 == int(x0) else x0
        print(f"\n  x₀ = {x0d}  (ingresada manualmente)")

    fx0  = f_num(x0)
    dfx0 = df_num(x0)
    x0d  = int(x0) if float(x0) == int(x0) else x0
    print(f"\n  f(x₀)  = f({x0d}) = {fx0:.8f}")
    print(f"  f'(x₀) = f'({x0d}) = {dfx0:.8f}  {'(≠ 0 ✅)' if abs(dfx0) > 1e-12 else '(= 0 ⚠️)'}")
    print(f"\n  Fórmula iterativa:   x_{{n+1}} = xₙ - f(xₙ) / f'(xₙ)")
    print(f"  Criterio de parada:  |x_{{n+1}} - xₙ| < {tol}")

    print(f"\n{'═'*W}")
    print("  PASO 3) ITERACIONES")
    print(f"{'═'*W}\n")
    raiz = newton_raphson(f_num, df_num, x0, tol, max_iter)

    if raiz is not None:
        print(f"\n{'═'*W}")
        print("  RESULTADO FINAL")
        print(f"{'═'*W}")
        print(f"  Raíz:          x* = {raiz:.8f}")
        print(f"  Verificación:  f({raiz:.8f}) = {f_num(raiz):.4e}  (≈ 0 ✅)")
        print(f"  Criterio:      ε = {tol}")
        print(f"  Convergencia:  CUADRÁTICA (orden 2) — el error se eleva al cuadrado")
        print()
        if a is not None and b is not None:
            print(f"  CONCLUSIÓN: La raíz de f(x) en [{a}, {b}] es  x* ≈ {raiz:.8f}")
        else:
            print(f"  CONCLUSIÓN: La raíz de f(x) es  x* ≈ {raiz:.8f}")
    return raiz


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
    SUP = {'0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹'}
    def to_sup(n): return ''.join(SUP.get(c, c) for c in str(n))
    for i, c in enumerate(coeffs):
        pwr = grado - i
        if abs(c) < 1e-7:
            continue
        signo = "+ " if c > 0 and i > 0 else ("- " if c < 0 and i > 0 else ("-" if c < 0 else ""))
        valor = abs(c)
        if pwr > 1:
            partes.append(f"{signo}{valor:.4f}x{to_sup(pwr)}")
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
    if isinstance(data_input, str):
        print(f"FUNCIÓN: f(x) = {pretty(f_simbolica)}")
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

def reporte_newton_cotes(funcion_texto, a, b, n, metodo=None, xi_eval=None,
                          verificar_error_pct=None, comparar_simpson=False):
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
    puntos_y = np.array([float(f_num(xi)) for xi in puntos_x], dtype=float)
    # Singularidades removibles: reemplazar nan/inf con el límite simbólico
    for idx, yi in enumerate(puntos_y):
        if not np.isfinite(yi):
            try:
                lim_val = float(sp.limit(f_sym, x_sym, puntos_x[idx]))
                puntos_y[idx] = lim_val
                print(f"  [Nota] f({puntos_x[idx]:.4f}) indeterminado -> limite = {lim_val:.6f}")
            except Exception:
                pass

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

    # Para rectangulo los puntos de evaluación son los puntos medios, no los extremos
    if metodo.lower() == "rectangulo":
        mid_x = np.array([a + (i + 0.5) * h for i in range(n)])
        mid_y = np.array([float(f_num(xi)) for xi in mid_x], dtype=float)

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

    elif metodo == "rectangulo":
        nombre = "Regla del Rectángulo (Punto Medio)"

        def _sub(i): return "".join([chr(0x2080 + int(d)) for d in str(i)])
        if n <= 6:
            str_t_pts = " + ".join([f"f(x{_sub(i)}½)" for i in range(n)])
        else:
            str_t_pts = " + ".join([f"f(x{_sub(i)}½)" for i in range(3)]) + f" + ... + f(x{_sub(n-1)}½)"
        formula_t = f"I ≈ h · [{str_t_pts}]"

        str_vals = " + ".join([f"{v:.6f}" for v in mid_y])
        integral_aprox = h * np.sum(mid_y)
        sustitucion = f"{h:.6f} · ({str_vals})"

    else:
        raise ValueError(f"Método desconocido: {metodo}. Use: trapecio, simpson13, simpson38, rectangulo")

    print(f"{'='*65}")
    print(f"SISTEMA DE INTEGRACIÓN NEWTON-COTES")
    print(f"{'='*65}")
    print(f"Función: f(x) = {pretty(f_sym)}")
    print(f"Intervalo: [a={a}, b={b}]  |  n = {n}  |  h = {h:.6f}")
    print(f"Método Utilizado: {nombre}")
    print(f"Razón de selección: {razon}")
    print(f"{'-'*65}")
    print(f"Fórmula Teórica:\n  {formula_t}")
    print(f"\nSustitución Numérica:\n  {sustitucion}")

    # Para rectángulo: tabla de puntos medios
    if metodo == "rectangulo":
        print(f"\nTabla de puntos medios:")
        print(f"  {'i':>3}  │  {'xᵢ₊₁/₂':>10}  │  {'f(xᵢ₊₁/₂)':>14}")
        print(f"  {'─'*3}──┼──{'─'*10}──┼──{'─'*14}")
        for i, (xi, yi) in enumerate(zip(mid_x, mid_y)):
            print(f"  {i:>3}  │  {xi:>10.6f}  │  {yi:>14.6f}")
        print(f"  {'─'*3}──┴──{'─'*10}──┴──{'─'*14}")
        print(f"  Suma = {np.sum(mid_y):.6f}")
        print(f"  I ≈ {h:.6f} · {np.sum(mid_y):.6f}")

    print(f"{'-'*65}")
    error_abs = abs(valor_real - integral_aprox)
    error_rel_pct = abs(error_abs / valor_real * 100) if abs(valor_real) > 1e-15 else 0.0
    print(f"RESULTADO APROXIMADO: {integral_aprox:.10f}")
    print(f"RESULTADO REAL (E):   {valor_real:.10f}")
    print(f"ERROR ABSOLUTO (Ea):  {error_abs:.12f}")
    print(f"ERROR RELATIVO:       {error_rel_pct:.6f}%")

    if xi_eval is not None:
        print(f"{'='*65}")
        print(f"CÁLCULO DEL ERROR DE TRUNCAMIENTO TEÓRICO")
        print(f"{'='*65}")
        print(f"\nEl error de truncamiento mide cuánto se desvía la aproximación")
        print(f"respecto al valor exacto de la integral, en función de:")
        print(f"  - La longitud del intervalo (b - a)")
        print(f"  - El paso h = (b-a)/n")
        print(f"  - Una derivada de f evaluada en un punto ξ ∈ [a, b]")
        print(f"\nEl punto ξ representa el 'peor caso' donde la derivada toma")
        print(f"su valor extremo. Para este ejercicio se usa ξ = {xi_eval}.\n")

        if metodo == "trapecio":
            derivada = sp.diff(f_sym, x_sym, 2)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 12
            h2 = h ** 2
            et = coef * h2 * val_d
            print(f"─── Trapecio Compuesto ───")
            print(f"\n[1] Fórmula del error:")
            print(f"      Et = -[(b-a)/12] · h² · f''(ξ)")
            print(f"\n[2] Calculamos la 2da derivada de f(x):")
            print(f"      f(x)  = {pretty(f_sym)}")
            print(f"      f''(x) = {pretty(sp.simplify(derivada))}")
            print(f"\n[3] Evaluamos f''(ξ) con ξ = {xi_eval}:")
            print(f"      f''({xi_eval}) = {val_d:.6f}")
            print(f"\n[4] Sustituimos en la fórmula:")
            print(f"      Et = -[({b} - {a})/12] · ({h:.4f})² · ({val_d:.6f})")
            print(f"      Et = ({coef:.6f}) · ({h2:.6f}) · ({val_d:.6f})")
            print(f"\n[5] Resultado:")
            print(f"      🚀  Et = {et:.8f}")

        elif metodo == "simpson13":
            derivada = sp.diff(f_sym, x_sym, 4)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 180
            h4 = h ** 4
            et = coef * h4 * val_d
            print(f"─── Simpson 1/3 Compuesto ───")
            print(f"\n[1] Fórmula del error:")
            print(f"      Es = -[(b-a)/180] · h⁴ · f⁽⁴⁾(ξ)")
            print(f"      (depende de la 4ta derivada porque Simpson 1/3 es exacto para")
            print(f"      polinomios hasta grado 3)")
            print(f"\n[2] Calculamos la 4ta derivada de f(x):")
            print(f"      f(x)     = {pretty(f_sym)}")
            print(f"      f⁽⁴⁾(x)  = {pretty(sp.simplify(derivada))}")
            print(f"\n[3] Evaluamos f⁽⁴⁾(ξ) con ξ = {xi_eval}:")
            print(f"      f⁽⁴⁾({xi_eval}) = {val_d:.6f}")
            print(f"\n[4] Sustituimos en la fórmula:")
            print(f"      Es = -[({b} - {a})/180] · ({h:.4f})⁴ · ({val_d:.6f})")
            print(f"      Es = ({coef:.6f}) · ({h4:.6f}) · ({val_d:.6f})")
            print(f"\n[5] Resultado:")
            print(f"      🚀  Es = {et:.8f}")

        elif metodo == "simpson38":
            derivada = sp.diff(f_sym, x_sym, 4)
            val_d = float(derivada.subs(x_sym, xi_eval).evalf())
            coef = -(b - a) / 80
            h4 = h ** 4
            et = coef * h4 * val_d
            print(f"─── Simpson 3/8 Compuesto ───")
            print(f"\n[1] Fórmula del error:")
            print(f"      E38 = -[(b-a)/80] · h⁴ · f⁽⁴⁾(ξ)")
            print(f"\n[2] Calculamos la 4ta derivada de f(x):")
            print(f"      f(x)     = {pretty(f_sym)}")
            print(f"      f⁽⁴⁾(x)  = {pretty(sp.simplify(derivada))}")
            print(f"\n[3] Evaluamos f⁽⁴⁾(ξ) con ξ = {xi_eval}:")
            print(f"      f⁽⁴⁾({xi_eval}) = {val_d:.6f}")
            print(f"\n[4] Sustituimos en la fórmula:")
            print(f"      E38 = -[({b} - {a})/80] · ({h:.4f})⁴ · ({val_d:.6f})")
            print(f"      E38 = ({coef:.6f}) · ({h4:.6f}) · ({val_d:.6f})")
            print(f"\n[5] Resultado:")
            print(f"      🚀  E38 = {et:.8f}")

    # ─── Verificación de error relativo ────────────────────
    n2_aprox = None
    if verificar_error_pct is not None:
        print(f"\n{'─'*65}")
        print(f"VERIFICACIÓN: ¿Error relativo < {verificar_error_pct}%?")
        if error_rel_pct <= verificar_error_pct:
            print(f"  ✅ {error_rel_pct:.4f}% ≤ {verificar_error_pct}%  → Tolerancia cumplida con n={n}")
        else:
            print(f"  ❌ {error_rel_pct:.4f}% > {verificar_error_pct}%  → Reintentando con n={2*n}...")
            n2 = 2 * n
            h2 = (b - a) / n2
            if metodo == "rectangulo":
                mid2 = np.array([a + (i + 0.5) * h2 for i in range(n2)])
                n2_aprox = h2 * np.sum([float(f_num(xi)) for xi in mid2])
            elif metodo == "trapecio":
                py2 = np.array([float(f_num(xi)) for xi in np.linspace(a, b, n2+1)])
                n2_aprox = (h2/2) * (py2[0] + 2*np.sum(py2[1:-1]) + py2[-1])
            elif metodo in ("simpson13", "simpson38"):
                py2 = np.array([float(f_num(xi)) for xi in np.linspace(a, b, n2+1)])
                if metodo == "simpson13":
                    n2_aprox = (h2/3)*(py2[0]+4*np.sum(py2[1:-1:2])+2*np.sum(py2[2:-1:2])+py2[-1])
                else:
                    coefs2 = [1 if (i==0 or i==n2) else (2 if i%3==0 else 3) for i in range(n2+1)]
                    n2_aprox = (3*h2/8)*sum(c*y for c,y in zip(coefs2,py2))
            if n2_aprox is not None:
                e2_abs = abs(valor_real - n2_aprox)
                e2_pct = abs(e2_abs / valor_real * 100) if abs(valor_real) > 1e-15 else 0.0
                print(f"\n  n={n2}, h={h2:.6f}")
                print(f"  RESULTADO con n={n2}: {n2_aprox:.10f}")
                print(f"  ERROR ABSOLUTO:       {e2_abs:.12f}")
                print(f"  ERROR RELATIVO:       {e2_pct:.6f}%")
                if e2_pct <= verificar_error_pct:
                    print(f"  ✅ {e2_pct:.4f}% ≤ {verificar_error_pct}%  → Tolerancia cumplida con n={n2}")
                else:
                    print(f"  ⚠️  Aún supera {verificar_error_pct}% con n={n2}")

    # ─── Comparación con Simpson 1/3 ───────────────────────
    if comparar_simpson and metodo != "simpson13":
        n_s = n if n % 2 == 0 else n + 1
        h_s = (b - a) / n_s
        py_s = np.array([float(f_num(xi)) for xi in np.linspace(a, b, n_s+1)])
        simp_aprox = (h_s/3)*(py_s[0]+4*np.sum(py_s[1:-1:2])+2*np.sum(py_s[2:-1:2])+py_s[-1])
        simp_err_abs = abs(valor_real - simp_aprox)
        simp_err_pct = abs(simp_err_abs / valor_real * 100) if abs(valor_real) > 1e-15 else 0.0

        print(f"\n{'═'*65}")
        print(f"COMPARACIÓN: {nombre}  vs  Simpson 1/3 (n={n_s})")
        print(f"{'═'*65}")
        print(f"\n  Simpson 1/3 (n={n_s}, h={h_s:.6f}):")
        print(f"    I ≈ (h/3)·[f(x₀) + 4·Σf(impares) + 2·Σf(pares) + f(xₙ)]")
        print(f"    Resultado: {simp_aprox:.10f}")
        print(f"    Error abs: {simp_err_abs:.12f}  |  Error rel: {simp_err_pct:.6f}%")

        nombre_corto = "Rectángulo" if metodo == "rectangulo" else metodo.capitalize()
        print(f"\n{'─'*58}")
        print(f"  TABLA COMPARATIVA")
        print(f"{'─'*58}")
        print(f"  {'Método':<14}  {'n':>4}  {'Resultado':>14}  {'Err. rel.':>10}")
        print(f"  {'─'*14}──{'─'*4}──{'─'*14}──{'─'*10}")
        print(f"  {nombre_corto:<14}  {n:>4}  {integral_aprox:>14.8f}  {error_rel_pct:>9.4f}%")
        if n2_aprox is not None:
            e2p = abs((valor_real-n2_aprox)/valor_real*100) if abs(valor_real)>1e-15 else 0.0
            print(f"  {nombre_corto:<14}  {2*n:>4}  {n2_aprox:>14.8f}  {e2p:>9.4f}%")
        print(f"  {'Simpson 1/3':<14}  {n_s:>4}  {simp_aprox:>14.8f}  {simp_err_pct:>9.4f}%")
        print(f"  {'─'*14}──{'─'*4}──{'─'*14}──{'─'*10}")
        print(f"\n  CONVERGENCIA:")
        print(f"  • {nombre_corto}: O(h²) — el error se divide ~4 al duplicar n")
        print(f"  • Simpson 1/3: O(h⁴) — el error se divide ~16 al duplicar n")
        print(f"  → Simpson converge significativamente más rápido")

    print(f"{'='*65}\n")
    return integral_aprox


# ═══════════════════════════════════════════════════════════
#  MONTECARLO
# ═══════════════════════════════════════════════════════════

class SimuladorMontecarlo:
    def __init__(self, n_simulaciones=100000, semilla=None):
        self.n_default = n_simulaciones
        self.semilla = semilla
        self._reset_seed()

    def _reset_seed(self):
        """Aplica np.random.seed(semilla) clásico (compatible con código de cátedra)."""
        if self.semilla is not None:
            np.random.seed(self.semilla)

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
        if self.semilla is not None:
            print(f" - Semilla:            np.random.seed({self.semilla})")

        print("\n" + "─" * 70)
        print("[PASO 1] LANZAMIENTO DE PUNTOS ALEATORIOS")
        print("─" * 70)

        self._reset_seed()
        x = np.random.uniform(-1, 1, n_tiros)
        y = np.random.uniform(-1, 1, n_tiros)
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

    def estimar_pi_multi_run(self, n_tiros=10000, repeticiones=10):
        PI_REAL = math.pi
        resultados = []
        W = 65
        print("█" * W)
        print("  ESTIMACIÓN DE π — MONTECARLO (Multi-corrida)")
        print("█" * W)
        print(f"\n  Modelo: Círculo radio 1 centrado en origen")
        print(f"  Cuadrado: [-1,1] × [-1,1]  →  π ≈ 4 × (aciertos / n)")
        print(f"  n por corrida: {n_tiros:,}  |  Repeticiones: {repeticiones}\n")
        print(f"  {'Corrida':>7}  │  {'n':>8}  │  {'π estimado':>12}  │  {'Error abs':>11}  │  {'Error %':>8}")
        print(f"  {'─'*7}──┼──{'─'*8}──┼──{'─'*12}──┼──{'─'*11}──┼──{'─'*8}")
        for i in range(repeticiones):
            x = np.random.uniform(-1, 1, n_tiros)
            y = np.random.uniform(-1, 1, n_tiros)
            aciertos = int(np.sum(x**2 + y**2 <= 1))
            pi_est = 4 * aciertos / n_tiros
            err_abs = abs(pi_est - PI_REAL)
            err_pct = err_abs / PI_REAL * 100
            resultados.append(pi_est)
            print(f"  {i+1:>7}  │  {n_tiros:>8,}  │  {pi_est:>12.8f}  │  {err_abs:>11.8f}  │  {err_pct:>7.4f}%")
        promedio = float(np.mean(resultados))
        std = float(np.std(resultados))
        err_prom = abs(promedio - PI_REAL)
        err_prom_pct = err_prom / PI_REAL * 100
        print(f"  {'─'*7}──┼──{'─'*8}──┼──{'─'*12}──┼──{'─'*11}──┼──{'─'*8}")
        print(f"  {'PROMEDIO':>7}  │  {'':>8}  │  {promedio:>12.8f}  │  {err_prom:>11.8f}  │  {err_prom_pct:>7.4f}%")
        print(f"\n  Desv. estándar:   {std:.8f}")
        print(f"  Valor real de π:  {PI_REAL:.8f}")
        print(f"\n  CONCLUSIÓN: promedio de {repeticiones} corridas = {promedio:.8f}")
        print(f"  Error relativo del promedio: {err_prom_pct:.4f}%")
        return promedio

    def estimar_con_n_fijo_detallado(self, funcion, a, b, n=None, nivel_confianza=95):
        if n is None:
            n = self.n_default
        z_critico = self._obtener_z(nivel_confianza)
        self._reset_seed()
        x = np.random.uniform(a, b, n)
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

    def estimar_doble_con_n_fijo_detallado(self, funcion, a, b, c, d, n=None, nivel_confianza=95):
        if n is None:
            n = self.n_default
        z_critico = self._obtener_z(nivel_confianza)
        self._reset_seed()
        x = np.random.uniform(a, b, n)
        y = np.random.uniform(c, d, n)
        z_vals = funcion(x, y)

        print("═" * 80)
        print(f" RESOLUCIÓN ULTRA DETALLADA: INTEGRAL DOBLE (Confianza {nivel_confianza}%)")
        print("═" * 80)

        area_base = (b - a) * (d - c)
        print(f"\n[ DATOS INICIALES ]")
        print(f"  Límites X = [{a}, {b}]  |  Límites Y = [{c}, {d}]")
        print(f"  Área Base = (b-a)*(d-c) = {area_base}  |  n = {n}")
        if self.semilla is not None:
            print(f"  Semilla   = np.random.seed({self.semilla})")
        print(f"  Z crítico ({nivel_confianza}%) = {z_critico:.4f}")

        print(f"\n[ PRIMERAS 3 ITERACIONES ]")
        for i in range(min(3, n)):
            print(f"  i={i+1} | x={x[i]:.6f}, y={y[i]:.6f}  -->  f(x,y) = {z_vals[i]:.6f}")
        print(f"  ... (hasta n = {n})")

        media_z = float(np.mean(z_vals))
        volumen_final = area_base * media_z
        suma_cuadrados = float(np.sum((z_vals - media_z) ** 2))
        varianza = suma_cuadrados / (n - 1)
        desviacion = float(np.sqrt(varianza))
        error_estandar = area_base * (desviacion / np.sqrt(n))
        error_logrado = z_critico * error_estandar
        ic_inf = volumen_final - error_logrado
        ic_sup = volumen_final + error_logrado

        print(f"\n[ 1. VOLUMEN (ESTIMACIÓN) ]")
        print(f"  Media muestral ȳ = Σf(xᵢ,yᵢ)/n = {np.sum(z_vals):.6f} / {n} = {media_z:.6f}")
        print(f"  Volumen ≈ Área_Base · ȳ = {area_base} · {media_z:.6f} = {volumen_final:.6f}")

        print(f"\n[ 2. VARIANZA Y DESVÍO MUESTRAL ]")
        print(f"  Σ(yᵢ - ȳ)² = {suma_cuadrados:.6f}")
        print(f"  s² = Σ(yᵢ - ȳ)² / (n-1) = {suma_cuadrados:.6f} / {n-1} = {varianza:.6f}")
        print(f"  s  = √s² = {desviacion:.6f}")

        print(f"\n[ 3. ERROR ESTÁNDAR ]")
        print(f"  EE = Área_Base · (s / √n) = {area_base} · ({desviacion:.6f} / √{n})")
        print(f"  EE = {error_estandar:.6f}")

        print(f"\n[ 4. MARGEN DE ERROR ]")
        print(f"  E = Z · EE = {z_critico:.4f} · {error_estandar:.6f} = {error_logrado:.6f}")

        print(f"\n[ 5. INTERVALO DE CONFIANZA AL {nivel_confianza}% ]")
        print(f"  IC = [Vol - E ; Vol + E]")
        print(f"  IC = [{volumen_final:.6f} - {error_logrado:.6f} ; {volumen_final:.6f} + {error_logrado:.6f}]")
        print(f"  IC = [{ic_inf:.6f} ; {ic_sup:.6f}]")

        print(f"\n┌─────────────────────────────────────────┐")
        print(f"│ TABLA RESUMEN                           │")
        print(f"├─────────────────────────────────────────┤")
        print(f"│ n              = {n:<22}│")
        print(f"│ Media muestral = {media_z:<22.6f}│")
        print(f"│ Varianza  s²   = {varianza:<22.6f}│")
        print(f"│ Desvío    s    = {desviacion:<22.6f}│")
        print(f"│ Error est.EE   = {error_estandar:<22.6f}│")
        print(f"│ Z ({nivel_confianza}%)         = {z_critico:<22.4f}│")
        print(f"│ Margen err.E   = {error_logrado:<22.6f}│")
        print(f"│ Volumen        = {volumen_final:<22.6f}│")
        print(f"│ IC inferior    = {ic_inf:<22.6f}│")
        print(f"│ IC superior    = {ic_sup:<22.6f}│")
        print(f"└─────────────────────────────────────────┘")
        print("═" * 80 + "\n")

        return {
            'volumen': volumen_final,
            'media': media_z,
            'varianza': varianza,
            'desviacion': desviacion,
            'error_estandar': error_estandar,
            'error_margen': error_logrado,
            'z': z_critico,
            'ic': (ic_inf, ic_sup),
            'n': n,
        }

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

        self._reset_seed()
        x_piloto = np.random.uniform(a, b, n_piloto)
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

        x_final = np.random.uniform(a, b, n_necesario)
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
        self._reset_seed()
        x = np.random.uniform(a, b, n)

        x_lin = np.linspace(a, b, 1000)
        try:
            y_max = float(np.max(g_techo(x_lin)))
        except Exception:
            y_max = 1.0

        y = np.random.uniform(0, y_max, n)

        techo = g_techo(x)
        piso = f_piso(x)
        aceptados = (y >= piso) & (y <= techo)
        aciertos = int(np.sum(aceptados))
        area_caja = (b - a) * y_max
        area_estimada = area_caja * (aciertos / n)

        try:
            area_real, _ = spi.quad(lambda xv: max(0.0, float(g_techo(np.array([xv]))[0]) - float(f_piso(np.array([xv]))[0])), a, b)
        except Exception:
            try:
                area_real, _ = spi.quad(lambda xv: max(0.0, float(g_techo(xv)) - float(f_piso(xv))), a, b)
            except Exception:
                area_real = None

        W = 60
        print("═" * W)
        print(" MÉTODO DE RECHAZO — ÁREA ENTRE CURVAS")
        print("═" * W)
        print(f" Intervalo:          [{a}, {b}]")
        print(f" Caja de muestreo:   [0, {y_max:.6f}]  (máx de g(x))")
        print(f" Área de caja:       {area_caja:.6f}")
        print()
        print(f" Dardos Totales:     {n:,}")
        print(f" Dardos Aceptados:   {aciertos:,}")
        print(f" Tasa de Aceptación: {aciertos/n*100:.4f}%")
        print()
        print(f" Área Estimada:      {area_estimada:.8f}")
        if area_real is not None:
            error_abs = abs(area_estimada - area_real)
            error_pct = error_abs / abs(area_real) * 100
            print(f" Área Real (exacta): {area_real:.8f}")
            print(f" Error Absoluto:     {error_abs:.8f}")
            print(f" Error Relativo:     {error_pct:.4f}%")
        print("═" * W)

        # Graph
        x_plot = np.linspace(a, b, 500)
        plt.figure(figsize=(8, 8))
        plt.scatter(x[~aceptados], y[~aceptados], color='red', s=2, alpha=0.4, label='Rechazados')
        plt.scatter(x[aceptados], y[aceptados], color='green', s=2, alpha=0.6, label='Aceptados')
        plt.plot(x_plot, f_piso(x_plot), 'b-', linewidth=2, label='f(x) Piso')
        plt.plot(x_plot, g_techo(x_plot), 'k-', linewidth=2, label='g(x) Techo')
        plt.title(f"Rechazo entre curvas (n={n})\nÁrea ≈ {area_estimada:.6f}", fontweight='bold')
        plt.xlim(a - 0.05, b + 0.05)
        plt.ylim(-0.05, y_max * 1.05)
        plt.legend(markerscale=5)
        plt.grid(True, linestyle='--', alpha=0.5)

        return area_estimada

    def rechazo_multi_run(self, f_piso, g_techo, n=10000, repeticiones=10, a=0, b=1):
        try:
            area_real, _ = spi.quad(lambda xv: max(0.0, float(g_techo(np.array([xv]))[0]) - float(f_piso(np.array([xv]))[0])), a, b)
        except Exception:
            try:
                area_real, _ = spi.quad(lambda xv: max(0.0, float(g_techo(xv)) - float(f_piso(xv))), a, b)
            except Exception:
                area_real = None

        x_lin = np.linspace(a, b, 1000)
        try:
            y_max = float(np.max(g_techo(x_lin)))
        except Exception:
            y_max = 1.0

        resultados = []
        W = 65
        print("█" * W)
        print("  ÁREA ENTRE CURVAS — MONTECARLO (Multi-corrida)")
        print("█" * W)
        print(f"\n  Método: Muestreo por rechazo en [{a}, {b}] × [0, {y_max:.4f}]")
        print(f"  n por corrida: {n:,}  |  Repeticiones: {repeticiones}")
        if area_real is not None:
            print(f"  Área exacta (scipy): {area_real:.8f}")
        print()
        tiene_real = area_real is not None
        print(f"  {'Corrida':>7}  │  {'n':>8}  │  {'Área est.':>12}  │  {'Error abs':>11}  │  {'Error %':>8}")
        print(f"  {'─'*7}──┼──{'─'*8}──┼──{'─'*12}──┼──{'─'*11}──┼──{'─'*8}")
        for i in range(repeticiones):
            xr = np.random.uniform(a, b, n)
            yr = np.random.uniform(0, y_max, n)
            aceptados = int(np.sum((yr >= f_piso(xr)) & (yr <= g_techo(xr))))
            area_est = (b - a) * y_max * aceptados / n
            resultados.append(area_est)
            if tiene_real:
                ea = abs(area_est - area_real)
                ep = ea / abs(area_real) * 100
                print(f"  {i+1:>7}  │  {n:>8,}  │  {area_est:>12.8f}  │  {ea:>11.8f}  │  {ep:>7.4f}%")
            else:
                print(f"  {i+1:>7}  │  {n:>8,}  │  {area_est:>12.8f}  │  {'─':>11}  │  {'─':>7}")
        promedio = float(np.mean(resultados))
        std = float(np.std(resultados))
        print(f"  {'─'*7}──┼──{'─'*8}──┼──{'─'*12}──┼──{'─'*11}──┼──{'─'*8}")
        if tiene_real:
            ep = abs(promedio - area_real) / abs(area_real) * 100
            print(f"  {'PROMEDIO':>7}  │  {'':>8}  │  {promedio:>12.8f}  │  {abs(promedio-area_real):>11.8f}  │  {ep:>7.4f}%")
        else:
            print(f"  {'PROMEDIO':>7}  │  {'':>8}  │  {promedio:>12.8f}  │  {'─':>11}  │  {'─':>7}")
        print(f"\n  Desv. estándar: {std:.8f}")
        if tiene_real:
            print(f"  Área real:      {area_real:.8f}")
        print(f"\n  CONCLUSIÓN: promedio de {repeticiones} corridas = {promedio:.8f}")
        if tiene_real:
            print(f"  Error relativo del promedio: {abs(promedio-area_real)/abs(area_real)*100:.4f}%")

        # Gráfico de visualización (muestra una corrida representativa)
        n_vis = min(n, 5000)
        x_vis = np.random.uniform(a, b, n_vis)
        y_vis = np.random.uniform(0, y_max, n_vis)
        mask_vis = (y_vis >= f_piso(x_vis)) & (y_vis <= g_techo(x_vis))
        x_plot = np.linspace(a, b, 500)
        plt.figure(figsize=(8, 7))
        plt.scatter(x_vis[~mask_vis], y_vis[~mask_vis], color='red', s=2, alpha=0.3, label='Rechazados')
        plt.scatter(x_vis[mask_vis], y_vis[mask_vis], color='green', s=2, alpha=0.5, label='Aceptados')
        plt.plot(x_plot, f_piso(x_plot), 'b-', linewidth=2, label='f(x) Piso')
        plt.plot(x_plot, g_techo(x_plot), 'k-', linewidth=2, label='g(x) Techo')
        plt.title(f"Rechazo entre curvas ({repeticiones} corridas × n={n})\nÁrea promedio ≈ {promedio:.6f}", fontweight='bold')
        plt.xlim(a - 0.05*(b - a), b + 0.05*(b - a))
        plt.ylim(-0.05 * y_max, y_max * 1.1)
        plt.legend(markerscale=5)
        plt.grid(True, linestyle='--', alpha=0.5)

        return promedio


# ═══════════════════════════════════════════════════════════
#  PUNTO 1 — COMPARATIVO BOLZANO + STEFFENSEN + NEWTON
# ═══════════════════════════════════════════════════════════

def comparar_steffensen_newton(f_str, g_str, a, b, x0, tol_steff=1e-6,
                               tol_newton=1e-8, max_iter=50, forzar=False):
    """Corre Bolzano + Steffensen + Newton sobre la misma f y arma análisis comparativo."""
    x_sym = sp.symbols('x')
    f_sym = sp.sympify(f_str)
    f_num = sp.lambdify(x_sym, f_sym, 'numpy')

    df_sym = sp.diff(f_sym, x_sym)
    df_num = sp.lambdify(x_sym, df_sym, 'numpy')

    g_sym = sp.sympify(g_str) if g_str else None
    g_num = sp.lambdify(x_sym, g_sym, 'numpy') if g_sym is not None else None

    print("█" * 80)
    print(" PUNTO 1 — RESOLUCIÓN COMPLETA: BOLZANO + STEFFENSEN + NEWTON-RAPHSON")
    print("█" * 80)
    print(f"  f(x) = {pretty(f_sym)}")
    print(f"  f'(x) = {pretty(df_sym)}")
    if g_sym is not None:
        print(f"  g(x) = {pretty(g_sym)}  (función auxiliar de iteración — ingresada manualmente)")
    print(f"  Intervalo: [{a}, {b}]   Semilla x₀ = {x0}")
    print()

    # Si no se proveyó g(x), intentar encontrarla automáticamente
    if g_num is None:
        g_sym, g_num = _buscar_g_desde_f(f_sym, x_sym, x0)
        if g_sym is not None:
            print(f"  g(x) encontrada: {pretty(g_sym)}")
        print()

    # 1) Bolzano
    print("\n" + "═" * 80)
    print(" PARTE A) DEMOSTRACIÓN POR BOLZANO")
    print("═" * 80)
    cumple_bolzano = demostrar_bolzano(f_num, a, b)

    raiz_steff = None
    iter_steff = None

    # 2) Steffensen
    if g_num is not None:
        print("\n" + "═" * 80)
        print(" PARTE B-1) STEFFENSEN-AITKEN (con función auxiliar g(x))")
        print("═" * 80)
        print(f"\n  Idea: Punto Fijo (x = g(x)) acelerado con la transformación Δ² de Aitken.")
        print(f"\n  Fórmula:  x_acc = x_i - (g(x_i) - x_i)² / (g(g(x_i)) - 2·g(x_i) + x_i)")
        print(f"\n  Requiere |g'(x)| < 1 en un entorno de la raíz (condición de Lipschitz).")
        print(f"  Verificamos esta condición en la semilla x₀ = {x0}:\n")
        cumple_lipschitz = verificar_lipschitz_semilla(g_num, x0)
        if cumple_lipschitz or forzar:
            if not cumple_lipschitz:
                print("\n⚠️ Forzando ejecución a pesar de que falló Lipschitz...")
            raiz_steff, iter_steff = _aitken_steffensen_con_count(g_num, x0, tol_steff, max_iter)
        else:
            print("\n🛑 No se ejecuta Steffensen porque |g'(x₀)| ≥ 1.")
    else:
        print("\n⚠️ No se proveyó g(x) para Steffensen — se omite esa parte.")

    # 3) Newton-Raphson
    print("\n" + "═" * 80)
    print(" PARTE B-2) NEWTON-RAPHSON")
    print("═" * 80)
    print(f"\n  Fórmula iterativa:  x_{{i+1}} = x_i - f(x_i)/f'(x_i)")
    print(f"\n  Datos:")
    print(f"    f(x)  = {pretty(f_sym)}")
    print(f"    f'(x) = {pretty(df_sym)}    (derivada calculada simbólicamente)")
    print(f"    x₀    = {x0}")
    print(f"    tol   = {tol_newton}")
    print(f"\n  El método itera mientras |x_{{i+1}} - x_i| ≥ tol.")
    print(f"  La convergencia es CUADRÁTICA cerca de la raíz simple.\n")
    raiz_newton, iter_newton = _newton_raphson_con_count(f_num, df_num, x0, tol_newton, max_iter)

    # 4) Análisis comparativo
    print("\n" + "═" * 80)
    print(" PARTE C) ANÁLISIS COMPARATIVO")
    print("═" * 80)
    print(f"\n┌{'─'*22}┬{'─'*16}┬{'─'*18}┬{'─'*18}┐")
    print(f"│ {'MÉTODO':<20} │ {'ITERACIONES':<14} │ {'RAÍZ':<16} │ {'TOLERANCIA':<16} │")
    print(f"├{'─'*22}┼{'─'*16}┼{'─'*18}┼{'─'*18}┤")
    s_iter = str(iter_steff) if iter_steff is not None else 'N/A'
    s_raiz = f"{raiz_steff:.6f}" if raiz_steff is not None else 'N/A'
    print(f"│ {'Steffensen-Aitken':<20} │ {s_iter:<14} │ {s_raiz:<16} │ {tol_steff:<16} │")
    n_iter = str(iter_newton) if iter_newton is not None else 'N/A'
    n_raiz = f"{raiz_newton:.8f}" if raiz_newton is not None else 'N/A'
    print(f"│ {'Newton-Raphson':<20} │ {n_iter:<14} │ {n_raiz:<16} │ {tol_newton:<16} │")
    print(f"└{'─'*22}┴{'─'*16}┴{'─'*18}┴{'─'*18}┘")

    print("\n[ CONVERGENCIA ]")
    print("  • Newton-Raphson: convergencia CUADRÁTICA (orden 2).")
    print("    El error se eleva al cuadrado en cada iteración cerca de la raíz.")
    print("  • Steffensen-Aitken: convergencia CUADRÁTICA acelerada (orden ≥ 2).")
    print("    Aplica la transformación Δ² de Aitken sobre el punto fijo.")

    print("\n[ PRECISIÓN ]")
    if raiz_steff is not None and raiz_newton is not None:
        diff = abs(raiz_steff - raiz_newton)
        print(f"  • Diferencia entre las dos raíces: |x_S - x_N| = {diff:.2e}")
        print(f"  • Ambas convergen al mismo valor con la tolerancia exigida.")

    print("\n[ DIFICULTAD ]")
    print("  • Newton requiere CONOCER y EVALUAR f'(x).")
    print("  • Steffensen NO requiere derivada — solo despeja g(x) tal que x = g(x).")
    print("  • Steffensen evalúa g(x) DOS veces por iteración; Newton evalúa f y f' una vez.")

    # 5) Gráfico
    rng_plot = max(abs(b - a), 1.0)
    x_vals = np.linspace(a - 0.3 * rng_plot, b + 0.3 * rng_plot, 600)
    y_vals = f_num(x_vals)
    plt.figure(figsize=(9, 5.5))
    plt.plot(x_vals, y_vals, color='#2563eb', linewidth=2, label='f(x)')
    plt.axhline(0, color='#374151', linewidth=1)
    plt.axvline(a, color='#9ca3af', linewidth=0.7, linestyle=':')
    plt.axvline(b, color='#9ca3af', linewidth=0.7, linestyle=':')
    if raiz_newton is not None:
        plt.plot(raiz_newton, 0, 'o', color='#dc2626', markersize=10, zorder=5,
                 label=f'Newton ≈ {raiz_newton:.6f}')
    if raiz_steff is not None:
        plt.plot(raiz_steff, 0, 'x', color='#16a34a', markersize=12, zorder=5,
                 label=f'Steffensen ≈ {raiz_steff:.6f}', markeredgewidth=3)
    plt.title('Punto 1 — Raíz por Steffensen y Newton-Raphson')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()

    print("\n" + "█" * 80 + "\n")
    return {'steff': raiz_steff, 'newton': raiz_newton}


def _aitken_steffensen_con_count(g, x0, tol, max_iter):
    """Steffensen que devuelve también la cantidad de iteraciones."""
    print(f"\n{'Iter':<5} | {'xi (Base)':<12} | {'x_acc (Aitken)':<15} | {'Error':<12}")
    print("-" * 60)
    xi = x0
    for i in range(max_iter):
        x1 = g(xi)
        x2 = g(x1)
        denom = x2 - 2 * x1 + xi
        if abs(denom) < 1e-15:
            print("❌ Denominador nulo.")
            return xi, i + 1
        x_acc = xi - ((x1 - xi) ** 2) / denom
        error = abs(x_acc - xi)
        print(f"{i:<5} | {xi:<12.6f} | {x_acc:<15.6f} | {error:<12.2e}")
        if error < tol:
            print(f"\n✅ Convergió en {i+1} iteraciones.")
            print(f"🚀 Raíz aproximada (6 cifras): {x_acc:.6f}")
            return x_acc, i + 1
        xi = x_acc
    print("\n❌ No convergió.")
    return xi, max_iter


def _newton_raphson_con_count(f, df, x0, tol, max_iter):
    """Newton-Raphson que devuelve también la cantidad de iteraciones."""
    print(f"\n{'Iter':<5} | {'xi':<14} | {'f(xi)':<14} | {'fp(xi)':<14} | {'x_next':<14} | {'Error':<14}")
    print("-" * 95)
    xi = x0
    for i in range(max_iter):
        f_xi = f(xi)
        df_xi = df(xi)
        if df_xi == 0:
            print("⚠️ Derivada cero. El método falla.")
            return None, i + 1
        x_next = xi - f_xi / df_xi
        error = abs(x_next - xi)
        print(f"{i:<5} | {xi:<14.10f} | {f_xi:<14.10f} | {df_xi:<14.10f} | {x_next:<14.10f} | {error:<14.2e}")
        if error < tol:
            print(f"\n✅ Convergencia alcanzada tras {i+1} iteraciones.")
            print(f"🚀 Raíz: x ≈ {x_next:.10f}")
            return x_next, i + 1
        xi = x_next
    print("\n⚠️ Máximo de iteraciones sin converger.")
    return xi, max_iter


# ═══════════════════════════════════════════════════════════
#  PUNTO 2 — LAGRANGE: BUSCAR k + DF CENTRAL SOBRE POLINOMIO
# ═══════════════════════════════════════════════════════════

def lagrange_con_k_y_df(x_pts, y_pts, idx_k, x_eval_df, h_df=None):
    x_pts = np.array(x_pts, dtype=float)
    y_pts = list(y_pts)
    if h_df is None:
        h_df = 0.5

    # ── TABLA COMPLETA (sin nodo incógnito) ─────────────────────────────────
    if idx_k is None:
        print("█" * 80)
        print(" PUNTO 2 — LAGRANGE (TABLA COMPLETA) + DIFERENCIAS FINITAS CENTRALES")
        print("█" * 80)
        print(f"\n  Nodos:")
        print(f"  ┌{'─'*8}┬" + "┬".join("─" * 12 for _ in x_pts) + "┐")
        print(f"  │ {'x':<6} │ " + " │ ".join(f"{float(xv):<10}" for xv in x_pts) + " │")
        print(f"  │ {'y':<6} │ " + " │ ".join(f"{float(yv):<10}" for yv in y_pts) + " │")
        print(f"  └{'─'*8}┴" + "┴".join("─" * 12 for _ in x_pts) + "┘")
        print()
        print("─" * 80)
        print(f" PASO 1 — POLINOMIO DE LAGRANGE DE GRADO {len(x_pts)-1}")
        print("─" * 80)
        x_arr = np.array(x_pts)
        y_arr = np.array([float(v) for v in y_pts])
        poly_final = lagrange(x_arr, y_arr, x_eval=x_eval_df)

        p_mas = float(poly_final(x_eval_df + h_df))
        p_men = float(poly_final(x_eval_df - h_df))
        p_act = float(poly_final(x_eval_df))
        df_central = (p_mas - p_men) / (2 * h_df)

        print("\n" + "─" * 80)
        print(f" PASO 2 — DIFERENCIAS FINITAS CENTRALES EN x = {x_eval_df}  (h = {h_df})")
        print("─" * 80)
        print(f"\n  Tabla de valores del polinomio:")
        print(f"  ┌{'─'*8}┬{'─'*16}┬{'─'*16}┬{'─'*16}┐")
        print(f"  │ {'x':<6} │ {x_eval_df-h_df:<14} │ {x_eval_df:<14} │ {x_eval_df+h_df:<14} │")
        print(f"  │ {'P(x)':<6} │ {p_men:<14.6f} │ {p_act:<14.6f} │ {p_mas:<14.6f} │")
        print(f"  └{'─'*8}┴{'─'*16}┴{'─'*16}┴{'─'*16}┘")
        print(f"\n  Fórmula:      f'(x) ≈ [f(x+h) - f(x-h)] / (2h)")
        print(f"  Sustitución:  f'({x_eval_df}) ≈ [{p_mas:.6f} - {p_men:.6f}] / (2·{h_df})")
        print(f"  Resultado:    f'({x_eval_df}) ≈ {df_central:.6f}")

        print("\n" + "─" * 80)
        print(f" PASO 3 — DERIVADA ANALÍTICA DEL POLINOMIO (verificación error < 1%)")
        print("─" * 80)
        deriv_poly = poly_final.deriv()
        print(f"\n  P'(x) = {_formato_potencia(deriv_poly)}")
        df_exacta = float(deriv_poly(x_eval_df))
        print(f"  P'({x_eval_df}) = {df_exacta:.6f}")

        err_abs = abs(df_central - df_exacta)
        err_pct = (err_abs / abs(df_exacta) * 100) if df_exacta != 0 else err_abs * 100
        print(f"\n  Error absoluto:  |{df_central:.6f} - {df_exacta:.6f}| = {err_abs:.2e}")
        print(f"  Error relativo:  {err_abs:.2e} / |{df_exacta:.6f}| × 100 = {err_pct:.6f}%")
        grado = len(x_pts) - 1
        if err_pct < 1.0:
            print(f"\n  ✓ {err_pct:.6f}% < 1%  →  CONDICIÓN CUMPLIDA  (h = {h_df})")
            print(f"\n  📝 ¿Por qué el error es prácticamente cero?")
            print(f"     El error de truncamiento de la fórmula de DF central es:")
            print(f"         E = h²/6 · f'''(ξ)   para algún ξ ∈ (x-h, x+h)")
            print(f"     El polinomio de Lagrange tiene grado {grado}, por lo que")
            print(f"     su derivada de orden {grado+1} (y todas las superiores) es CERO.")
            print(f"     → E = h²/6 · 0 = 0  (exacto en aritmética real)")
            print(f"     El residuo {err_abs:.2e} es solo error de redondeo de punto flotante.")
        else:
            print(f"\n  ✗ {err_pct:.4f}% ≥ 1%  →  Reduciendo h hasta cumplir la condición...")
            h_test = h_df / 2
            for _ in range(15):
                pm = float(poly_final(x_eval_df + h_test))
                pn = float(poly_final(x_eval_df - h_test))
                df_t = (pm - pn) / (2 * h_test)
                ep = (abs(df_t - df_exacta) / abs(df_exacta) * 100) if df_exacta != 0 else abs(df_t - df_exacta) * 100
                if ep < 1.0:
                    print(f"  ✓ h = {h_test}  →  error = {ep:.6f}% < 1%  →  CONDICIÓN CUMPLIDA")
                    df_central = df_t
                    break
                h_test /= 2
            print(f"\n  📝 Nota teórica: error de DF central = h²/6 · f'''(ξ). Reducir h disminuye el error en O(h²).")

        margen = (max(x_pts) - min(x_pts)) * 0.2
        x_curva = np.linspace(min(x_pts) - margen, max(x_pts) + margen, 400)
        plt.figure(figsize=(9, 6))
        plt.plot(x_curva, poly_final(x_curva), color='#2563eb', linewidth=2, label='P(x) Lagrange')
        plt.scatter(x_pts, [float(v) for v in y_pts], color='#111827', s=80, zorder=5, label='Nodos')
        plt.scatter([x_eval_df], [p_act], color='#16a34a', s=140, zorder=6,
                    marker='*', label=f"P({x_eval_df})={p_act:.4f},  f'≈{df_central:.4f}")
        plt.axhline(0, color='#9ca3af', linewidth=0.8)
        plt.title('Interpolación de Lagrange — tabla completa')
        plt.xlabel('x'); plt.ylabel('y')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()

        print("\n" + "█" * 80 + "\n")
        return {'df_central': df_central, 'df_exacta': df_exacta, 'poly': poly_final}

    # ── NODO INCÓGNITO (comportamiento original) ─────────────────────────────
    print("█" * 80)
    print(" PUNTO 2 — LAGRANGE CON NODO INCÓGNITO + DF CENTRAL SOBRE EL POLINOMIO")
    print("█" * 80)
    print(f"\n  Tabla original:")
    print(f"  ┌{'─'*8}┬" + "┬".join("─" * 12 for _ in x_pts) + "┐")
    print(f"  │ {'x':<6} │ " + " │ ".join(f"{xv:<10}" for xv in x_pts) + " │")
    fila_y = []
    for i, yv in enumerate(y_pts):
        if i == idx_k:
            fila_y.append("k (?)")
        else:
            fila_y.append(str(yv))
    print(f"  │ {'y':<6} │ " + " │ ".join(f"{v:<10}" for v in fila_y) + " │")
    print(f"  └{'─'*8}┴" + "┴".join("─" * 12 for _ in x_pts) + "┘")
    print(f"\n  Nodo incógnito: x_{idx_k} = {x_pts[idx_k]}  →  hallar y = k\n")

    # Construir polinomio sin el nodo k
    x_otros = np.array([x_pts[i] for i in range(len(x_pts)) if i != idx_k])
    y_otros = np.array([y_pts[i] for i in range(len(y_pts)) if i != idx_k])

    print("─" * 80)
    print(" PASO 1 — CONSTRUCCIÓN DEL POLINOMIO LAGRANGE CON LOS OTROS NODOS")
    print("─" * 80)
    polinomio = lagrange(x_otros, y_otros, x_eval=None, funcion_exacta=None)

    # Hallar k
    k_val = float(polinomio(x_pts[idx_k]))
    print("\n" + "─" * 80)
    print(f" PASO 2 — EVALUACIÓN EN EL NODO INCÓGNITO")
    print("─" * 80)
    print(f"\n  k = P({x_pts[idx_k]}) = {k_val:.6f}")

    # Construir polinomio FINAL con todos los puntos (incluyendo k hallado)
    y_completo = list(y_pts)
    y_completo[idx_k] = k_val
    print(f"\n  Tabla COMPLETA (con k = {k_val:.4f}):")
    fmt_x = [f"{float(v):g}" for v in x_pts]
    fmt_y = [f"{float(v):g}" for v in y_completo]
    print(f"  ┌{'─'*8}┬" + "┬".join("─" * 10 for _ in x_pts) + "┐")
    print(f"  │ {'x':<6} │ " + " │ ".join(f"{v:<8}" for v in fmt_x) + " │")
    print(f"  │ {'y':<6} │ " + " │ ".join(f"{v:<8}" for v in fmt_y) + " │")
    print(f"  └{'─'*8}┴" + "┴".join("─" * 10 for _ in x_pts) + "┘")

    poly_final = np.poly1d([0.0])
    for i in range(len(x_pts)):
        li = np.poly1d([1.0])
        for j in range(len(x_pts)):
            if i != j:
                li *= np.poly1d([1.0, -x_pts[j]]) / (x_pts[i] - x_pts[j])
        poly_final += li * y_completo[i]

    print(f"\n  Polinomio final:")
    print(f"  P(x) = {_formato_potencia(poly_final)}")

    # PASO 3 — DF central
    print("\n" + "─" * 80)
    print(f" PASO 3 — DIFERENCIAS FINITAS CENTRALES EN x = {x_eval_df}  (h = {h_df})")
    print("─" * 80)

    p_mas = float(poly_final(x_eval_df + h_df))
    p_men = float(poly_final(x_eval_df - h_df))
    p_act = float(poly_final(x_eval_df))

    print(f"\n  Tabla generada por el polinomio (alrededor de x = {x_eval_df}):")
    print(f"  ┌{'─'*8}┬{'─'*16}┬{'─'*16}┬{'─'*16}┐")
    print(f"  │ {'x':<6} │ {x_eval_df - h_df:<14} │ {x_eval_df:<14} │ {x_eval_df + h_df:<14} │")
    print(f"  │ {'P(x)':<6} │ {p_men:<14.6f} │ {p_act:<14.6f} │ {p_mas:<14.6f} │")
    print(f"  └{'─'*8}┴{'─'*16}┴{'─'*16}┴{'─'*16}┘")

    df_central = (p_mas - p_men) / (2 * h_df)
    print(f"\n  Fórmula DF central:  f'(x) ≈ [f(x+h) - f(x-h)] / (2h)")
    print(f"  Sustitución:         f'({x_eval_df}) ≈ [{p_mas:.6f} - {p_men:.6f}] / (2·{h_df})")
    print(f"  Resultado:           f'({x_eval_df}) ≈ {df_central:.6f}")

    # PASO 4 — Derivada analítica
    print("\n" + "─" * 80)
    print(f" PASO 4 — DERIVADA ANALÍTICA DEL POLINOMIO (verificación)")
    print("─" * 80)
    deriv_poly = poly_final.deriv()
    print(f"\n  P'(x) = {_formato_potencia(deriv_poly)}")
    df_exacta = float(deriv_poly(x_eval_df))
    print(f"  P'({x_eval_df}) = {df_exacta:.6f}")

    err_abs = abs(df_central - df_exacta)
    err_pct = (err_abs / abs(df_exacta) * 100) if df_exacta != 0 else err_abs * 100
    print(f"\n  Error absoluto:  |{df_central:.6f} - {df_exacta:.6f}| = {err_abs:.2e}")
    print(f"  Error relativo:  {err_pct:.6f}%")
    if err_pct < 1.0:
        print(f"  ✓ {err_pct:.6f}% < 1%  →  CONDICIÓN CUMPLIDA  (h = {h_df})")
    else:
        print(f"  ✗ {err_pct:.4f}% ≥ 1%  →  (usar h menor si se exige)")

    # Gráfico
    margen = (max(x_pts) - min(x_pts)) * 0.2
    x_curva = np.linspace(min(x_pts) - margen, max(x_pts) + margen, 400)
    y_curva = poly_final(x_curva)
    plt.figure(figsize=(9, 6))
    plt.plot(x_curva, y_curva, color='#2563eb', linewidth=2, label='P(x) Lagrange')
    plt.scatter([x_pts[i] for i in range(len(x_pts)) if i != idx_k],
                [y_pts[i] for i in range(len(x_pts)) if i != idx_k],
                color='#111827', s=80, zorder=5, label='Nodos conocidos')
    plt.scatter([x_pts[idx_k]], [k_val], color='#dc2626', s=120, zorder=6,
                marker='D', label=f'k = {k_val:.4f}')
    plt.scatter([x_eval_df], [poly_final(x_eval_df)], color='#16a34a', s=120, zorder=6,
                marker='*', label=f"P({x_eval_df}) — punto donde f'≈{df_central:.4f}")
    plt.axhline(0, color='#9ca3af', linewidth=0.8)
    plt.title('Punto 2 — Lagrange + nodo incógnito')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()

    print("\n" + "█" * 80 + "\n")
    return {'k': k_val, 'df_central': df_central, 'df_exacta': df_exacta, 'poly': poly_final}


# ─────────────────────────────────────────────────────────────
#  PUNTO 2 (variante) — f(x) conocida + Lagrange + Error + DF
# ─────────────────────────────────────────────────────────────

def lagrange_funcion_y_df(x_pts, funcion_str, xi_error, x_eval_df, h_df):
    """
    Variante del Punto 2: f(x) está dada. Auto-genera y_i = f(x_i),
    construye el polinomio de Lagrange, calcula error local en ξ y cota
    global, después aplica DF central en x_eval_df (paso h_df) sobre la
    tabla generada por el polinomio y compara con la derivada analítica
    de f.
    """
    x_pts = np.array(x_pts, dtype=float)
    x_sym = sp.symbols('x')
    f_sym = sp.sympify(funcion_str)
    f_num = sp.lambdify(x_sym, f_sym, modules=['numpy'])

    y_pts = np.array([float(f_num(xv)) for xv in x_pts])

    print("█" * 80)
    print(" PUNTO 2 (variante) — f(x) CONOCIDA + LAGRANGE + ERROR + DF CENTRAL")
    print("█" * 80)
    print(f"\n  Función dada:  f(x) = {pretty(f_sym)}")
    print(f"\n  Tabla auto-generada desde f(x):")
    print(f"  ┌{'─'*8}┬" + "┬".join("─" * 14 for _ in x_pts) + "┐")
    print(f"  │ {'x':<6} │ " + " │ ".join(f"{xv:<12g}" for xv in x_pts) + " │")
    print(f"  │ {'f(x)':<6} │ " + " │ ".join(f"{yv:<12.6f}" for yv in y_pts) + " │")
    print(f"  └{'─'*8}┴" + "┴".join("─" * 14 for _ in x_pts) + "┘")

    # PASO 1 — Polinomio + error local + cota global (los hace lagrange() con funcion_exacta)
    print("\n" + "─" * 80)
    print(" PASO 1 — POLINOMIO DE LAGRANGE + ANÁLISIS DE ERROR")
    print("─" * 80 + "\n")
    poly_final = lagrange(x_pts, y_pts, x_eval=xi_error, funcion_exacta=f_num)

    # PASO 2 — DF central usando el polinomio
    print("\n" + "─" * 80)
    print(f" PASO 2 — DF CENTRAL EN x = {x_eval_df}  (h = {h_df})")
    print("─" * 80)

    x_men = x_eval_df - h_df
    x_mas = x_eval_df + h_df
    p_men = float(poly_final(x_men))
    p_mas = float(poly_final(x_mas))
    p_act = float(poly_final(x_eval_df))

    en_tabla_men = any(abs(x_men - xv) < 1e-9 for xv in x_pts)
    en_tabla_mas = any(abs(x_mas - xv) < 1e-9 for xv in x_pts)

    print(f"\n  Tabla a usar para DF central:")
    nota_men = "(coincide con nodo)" if en_tabla_men else "(evaluado en P(x))"
    nota_mas = "(coincide con nodo)" if en_tabla_mas else "(evaluado en P(x))"
    print(f"  ┌{'─'*10}┬{'─'*22}┬{'─'*22}┬{'─'*22}┐")
    print(f"  │ {'x':<8} │ {x_men:<20g} │ {x_eval_df:<20g} │ {x_mas:<20g} │")
    print(f"  │ {'P(x)':<8} │ {p_men:<20.6f} │ {p_act:<20.6f} │ {p_mas:<20.6f} │")
    print(f"  └{'─'*10}┴{'─'*22}┴{'─'*22}┴{'─'*22}┘")
    print(f"  Nota:  x-h {nota_men}  |  x+h {nota_mas}")

    df_central = (p_mas - p_men) / (2 * h_df)
    print(f"\n  Fórmula DF central:  f'(x) ≈ [P(x+h) - P(x-h)] / (2h)")
    print(f"  Sustitución:         f'({x_eval_df}) ≈ [{p_mas:.6f} - {p_men:.6f}] / (2·{h_df})")
    print(f"  Resultado:           f'({x_eval_df}) ≈ {df_central:.6f}")

    # PASO 3 — Derivada analítica de f (¡no del polinomio!)
    print("\n" + "─" * 80)
    print(f" PASO 3 — DERIVADA ANALÍTICA DE f(x) (verificación)")
    print("─" * 80)
    df_sym = sp.diff(f_sym, x_sym)
    df_num = sp.lambdify(x_sym, df_sym, modules=['numpy'])
    df_exacta = float(df_num(x_eval_df))
    print(f"\n  f'(x) = {pretty(df_sym)}")
    print(f"  f'({x_eval_df}) = {df_exacta:.6f}")

    err_df = abs(df_central - df_exacta)
    print(f"\n  Error |DF central - f'(x) exacto| = {err_df:.6e}")

    # Tabla resumen
    print("\n" + "─" * 80)
    print(" TABLA RESUMEN")
    print("─" * 80)
    print(f"\n  ┌─────────────────────────────────────────────┐")
    print(f"  │ Polinomio de Lagrange grado n = {len(x_pts)-1:<10}  │")
    print(f"  │ ξ (error local)        = {xi_error:<18.4f} │")
    print(f"  │ P(ξ)                   = {float(poly_final(xi_error)):<18.6f} │")
    print(f"  │ f(ξ)                   = {float(f_num(xi_error)):<18.6f} │")
    print(f"  │ Error local            = {abs(float(f_num(xi_error)) - float(poly_final(xi_error))):<18.6e} │")
    print(f"  │ ─────────────────────────────────────────── │")
    print(f"  │ x donde se halla f'(x) = {x_eval_df:<18.4f} │")
    print(f"  │ DF central             = {df_central:<18.6f} │")
    print(f"  │ f'(x) exacto           = {df_exacta:<18.6f} │")
    print(f"  │ |Error DF|             = {err_df:<18.6e} │")
    print(f"  └─────────────────────────────────────────────┘")

    # Gráfico
    margen = (max(x_pts) - min(x_pts)) * 0.2
    x_curva = np.linspace(min(x_pts) - margen, max(x_pts) + margen, 400)
    plt.figure(figsize=(9, 6))
    plt.plot(x_curva, poly_final(x_curva), color='#2563eb', linewidth=2, label='P(x) Lagrange')
    plt.plot(x_curva, f_num(x_curva), '--', color='#16a34a', linewidth=1.6, label='f(x) exacta')
    plt.scatter(x_pts, y_pts, color='#111827', s=70, zorder=5, label='Nodos')
    plt.scatter([xi_error], [float(poly_final(xi_error))], color='#dc2626', s=110,
                zorder=6, marker='D', label=f'ξ = {xi_error}')
    plt.scatter([x_eval_df], [float(poly_final(x_eval_df))], color='#f59e0b', s=120,
                zorder=6, marker='*', label=f"x={x_eval_df}: f'≈{df_central:.4f}")
    plt.axhline(0, color='#9ca3af', linewidth=0.8)
    plt.title('Punto 2 (variante) — f(x) conocida + Lagrange + DF')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()

    print("\n" + "█" * 80 + "\n")
    return {
        'poly': poly_final,
        'df_central': df_central,
        'df_exacta': df_exacta,
        'error_df': err_df,
    }


# ═══════════════════════════════════════════════════════════
#  PUNTO 4a — INTEGRAL DOBLE ANALÍTICA PASO A PASO
# ═══════════════════════════════════════════════════════════

def _explicar_integral(expr, var, indent='    '):
    """
    Genera una lista de líneas explicando paso a paso cómo se integra una expresión.
    Usa sympy.integrals.manualintegrate.integral_steps para identificar la regla aplicada.
    """
    from sympy.integrals.manualintegrate import integral_steps
    try:
        step = integral_steps(expr, var)
    except Exception:
        return [f"{indent}∫ {pretty(expr)} d{var} = {pretty(sp.integrate(expr, var))}"]

    return _format_step(step, var, indent)


def _format_step(step, var, indent):
    t = type(step).__name__
    out = []
    sub_indent = indent + '  '

    if t == 'ConstantRule':
        c = step.constant
        out.append(f"{indent}• Integral de una constante:  ∫ {pretty(c)} d{var} = {pretty(c*var)}")

    elif t == 'PowerRule':
        n = step.exp
        if n == -1:
            out.append(f"{indent}• Caso especial (n = -1):  ∫ {var}⁻¹ d{var} = ln|{var}|")
        else:
            out.append(f"{indent}• Regla de la potencia:  ∫ {var}ⁿ d{var} = {var}ⁿ⁺¹/(n+1)")
            out.append(f"{indent}  Con n = {pretty(n)}:  ∫ {pretty(var**n)} d{var} = {pretty(var**(n+1))}/{pretty(n+1)} = {pretty(step.context if hasattr(step,'context') else var**n)}")

    elif t == 'ExpRule':
        var_show = 'u' if str(var).startswith('_u') else str(var)
        out.append(f"{indent}• Regla de la exponencial:  ∫ e^{var_show} d{var_show} = e^{var_show}")

    elif t == 'LogRule':
        out.append(f"{indent}• Regla del logaritmo:  ∫ 1/{var} d{var} = ln|{var}|")

    elif t == 'TrigRule':
        fname = getattr(step, 'func', None)
        nombres = {'sin': 'seno', 'cos': 'coseno', 'tan': 'tangente'}
        nm = nombres.get(getattr(fname, '__name__', '') if fname else '', 'trigonométrica')
        formulas = {
            'sin': f'∫ sin({var}) d{var} = -cos({var})',
            'cos': f'∫ cos({var}) d{var} = sin({var})',
            'tan': f'∫ tan({var}) d{var} = -ln|cos({var})|',
        }
        nm_clave = getattr(fname, '__name__', '') if fname else ''
        out.append(f"{indent}• Integral del {nm}:  {formulas.get(nm_clave, '∫ trig')}")

    elif t == 'ConstantTimesRule':
        c = step.constant
        other = getattr(step, 'other', None)
        var_show = 'u' if str(var).startswith('_u') else str(var)
        out.append(f"{indent}• {pretty(c)} es constante respecto de {var_show}, sale fuera de la integral:")
        if other is not None:
            out.append(f"{indent}  ∫ {pretty(step.integrand)} d{var_show} = {pretty(c)} · ∫ {pretty(other)} d{var_show}")
        else:
            out.append(f"{indent}  ∫ {pretty(step.integrand)} d{var_show} = {pretty(c)} · ∫ f({var_show}) d{var_show}")
        out += _format_step(step.substep, var, sub_indent)

    elif t == 'AddRule':
        out.append(f"{indent}• Linealidad de la integral:  ∫ [f + g] d{var} = ∫ f d{var} + ∫ g d{var}")
        for s in step.substeps:
            out.append(f"{indent}  ── Término:")
            out += _format_step(s, var, sub_indent)

    elif t == 'URule':
        u_func = step.u_func
        u_expr = u_func(var) if callable(u_func) else u_func
        du = sp.diff(u_expr, var)
        var_show = 'u' if str(var).startswith('_u') else str(var)
        out.append(f"{indent}• Aplicamos sustitución u:  u = {pretty(u_expr)}  →  du = {pretty(du)} d{var_show}")
        out.append(f"{indent}  Reescribimos en términos de u y resolvemos:")
        # Pasar 'u' como var visible; el substep sigue usando step.u_var internamente
        out += _format_step(step.substep, step.u_var, sub_indent)

    elif t == 'PartsRule':
        u, dv = step.u, step.dv
        out.append(f"{indent}• Integración por partes:  ∫ u dv = u·v - ∫ v du")
        out.append(f"{indent}  Elegimos u = {pretty(u)}  →  du = {pretty(sp.diff(u, var))} d{var}")
        out.append(f"{indent}  Y      dv = {pretty(dv)} d{var}")

    elif t == 'AlternativeRule':
        # Sympy ofrece múltiples caminos — tomamos el primero que es típicamente el más natural
        if step.alternatives:
            out += _format_step(step.alternatives[0], var, indent)
        else:
            integrand = getattr(step, 'integrand', var)
            out.append(f"{indent}• Resultado: {pretty(sp.integrate(integrand, var))}")

    elif t == 'DontKnowRule':
        integrand = getattr(step, 'integrand', var)
        try:
            res = sp.integrate(integrand, var)
            out.append(f"{indent}• Integral directa:  ∫ {pretty(integrand)} d{var} = {pretty(res)}")
        except Exception:
            out.append(f"{indent}• (regla no descrita)")

    else:
        # Fallback genérico: recurrir a sp.integrate sobre el integrando
        try:
            integrand = getattr(step, 'integrand', None) or getattr(step, 'context', None)
            target_var = getattr(step, 'variable', var)
            if integrand is not None:
                res = sp.integrate(integrand, target_var)
                out.append(f"{indent}• {t}:  ∫ {pretty(integrand)} d{target_var} = {pretty(res)}")
        except Exception:
            pass

    return out


def integral_doble_analitica(f_str, var_x='x', var_y='y',
                             a=None, b=None, c=None, d=None):
    """
    Resuelve I = ∫_a^b ∫_c^d f(x,y) dy dx con desarrollo paso a paso REAL:
    factorización, sustituciones, regla de la potencia, etc.
    """
    x = sp.Symbol(var_x)
    y = sp.Symbol(var_y)
    f_sym = sp.sympify(f_str)
    a_s, b_s, c_s, d_s = [sp.sympify(v) for v in (a, b, c, d)]

    print("█" * 80)
    print(" PUNTO 4a — INTEGRAL DOBLE: DESARROLLO ANALÍTICO PASO A PASO")
    print("█" * 80)
    print(f"\n  Integral a resolver:")
    print(f"    I = ∫({a_s}→{b_s}) ∫({c_s}→{d_s}) {pretty(f_sym)}  d{var_y} d{var_x}")
    print(f"\n  Estrategia: integrar primero respecto de {var_y} (tratando {var_x} como constante),")
    print(f"  obtenemos g({var_x}); después integramos g({var_x}) respecto de {var_x}.")

    # ═══════════════ PASO 1 — Integramos respecto de y ═══════════════
    print("\n" + "═" * 80)
    print(f" PASO 1 — INTEGRAL INTERNA:  ∫({c_s}→{d_s}) {pretty(f_sym)} d{var_y}")
    print("═" * 80)

    # Mostrar factorización si aplica
    f_collected = sp.collect(f_sym, sp.exp(sp.Wild('w'))) if f_sym.has(sp.exp) else f_sym
    factored = _factorizar_respecto_de(f_sym, x, y)
    if factored is not None:
        cte_x, parte_y = factored
        print(f"\n  [a] Factorizamos para separar lo que depende de {var_y}:")
        print(f"      {pretty(f_sym)} = {pretty(cte_x)} · {pretty(parte_y)}")
        print(f"      ({pretty(cte_x)} no depende de {var_y}, sale fuera de la integral)")
        print(f"\n  [b] Reescribimos la integral:")
        print(f"      ∫ {pretty(f_sym)} d{var_y} = {pretty(cte_x)} · ∫ {pretty(parte_y)} d{var_y}")
        print(f"\n  [c] Resolvemos ∫ {pretty(parte_y)} d{var_y} :")
        for line in _explicar_integral(parte_y, y, '      '):
            print(line)
    else:
        print(f"\n  [a] Resolvemos ∫ {pretty(f_sym)} d{var_y} directamente:")
        for line in _explicar_integral(f_sym, y, '      '):
            print(line)

    F_y = sp.integrate(f_sym, y)
    F_y_simpl = sp.simplify(F_y)
    print(f"\n  → Antiderivada:  F({var_x},{var_y}) = {pretty(F_y_simpl)}")

    F_y_d = sp.simplify(F_y.subs(y, d_s))
    F_y_c = sp.simplify(F_y.subs(y, c_s))
    g_x = sp.simplify(F_y_d - F_y_c)

    print(f"\n  [d] Aplicamos regla de Barrow (evaluamos entre {var_y}={c_s} y {var_y}={d_s}):")
    print(f"      F({var_x}, {d_s}) = {pretty(F_y_d)}")
    print(f"      F({var_x}, {c_s}) = {pretty(F_y_c)}")
    print(f"\n      g({var_x}) = F({var_x},{d_s}) - F({var_x},{c_s})")
    print(f"      g({var_x}) = ({pretty(F_y_d)}) - ({pretty(F_y_c)})")
    print(f"      g({var_x}) = {pretty(g_x)}")

    # ═══════════════ PASO 2 — Integramos respecto de x ═══════════════
    print("\n" + "═" * 80)
    print(f" PASO 2 — INTEGRAL EXTERNA:  ∫({a_s}→{b_s}) g({var_x}) d{var_x}")
    print("═" * 80)

    print(f"\n  Tenemos:  g({var_x}) = {pretty(g_x)}")
    print(f"\n  [a] Resolvemos ∫ g({var_x}) d{var_x}:")
    for line in _explicar_integral(g_x, x, '      '):
        print(line)

    G_x = sp.integrate(g_x, x)
    G_x_simpl = sp.simplify(G_x)
    print(f"\n  → Antiderivada:  G({var_x}) = {pretty(G_x_simpl)}")

    G_b = sp.simplify(G_x.subs(x, b_s))
    G_a = sp.simplify(G_x.subs(x, a_s))
    I_exacto = sp.simplify(G_b - G_a)

    print(f"\n  [b] Aplicamos regla de Barrow (evaluamos entre {var_x}={a_s} y {var_x}={b_s}):")
    print(f"      G({b_s}) = {pretty(G_b)}")
    print(f"      G({a_s}) = {pretty(G_a)}")
    print(f"\n      I = G({b_s}) - G({a_s})")
    print(f"      I = ({pretty(G_b)}) - ({pretty(G_a)})")
    print(f"      I = {pretty(I_exacto)}")

    I_num = float(I_exacto.evalf())
    print(f"\n" + "═" * 80)
    print(f" RESULTADO EXACTO:    I = {pretty(I_exacto)}")
    print(f" RESULTADO NUMÉRICO:  I ≈ {I_num:.10f}")
    print("═" * 80 + "\n")

    return {'I_simbolico': str(I_exacto), 'I_numerico': I_num}


def _factorizar_respecto_de(expr, var_constante, var_integracion):
    """
    Si expr se puede factorizar como (parte que depende solo de var_constante) · (parte que depende solo de var_integracion),
    devuelve (cte_x, parte_y). Si no, devuelve None.
    Funciona para casos típicos: e^(ax+by), x^n · y^m, x · sin(y), etc.
    """
    expr = sp.expand(expr)
    # Caso 1: producto puro
    if isinstance(expr, sp.Mul):
        cte = sp.Integer(1)
        parte = sp.Integer(1)
        for arg in expr.args:
            if not arg.has(var_integracion):
                cte *= arg
            elif not arg.has(var_constante):
                parte *= arg
            else:
                # término con ambas variables — intentar factorizar exponenciales
                if isinstance(arg, sp.exp):
                    inner = arg.args[0]
                    if inner.is_Add:
                        c_part = sp.Integer(0)
                        p_part = sp.Integer(0)
                        for t in inner.args:
                            if not t.has(var_integracion):
                                c_part += t
                            elif not t.has(var_constante):
                                p_part += t
                            else:
                                return None
                        cte *= sp.exp(c_part)
                        parte *= sp.exp(p_part)
                        continue
                return None
        if cte != 1 and parte != 1 and cte != expr:
            return (cte, parte)
        return None
    # Caso 2: e^(ax+by)
    if isinstance(expr, sp.exp):
        inner = expr.args[0]
        if inner.is_Add:
            c_part = sp.Integer(0)
            p_part = sp.Integer(0)
            for t in inner.args:
                if not t.has(var_integracion):
                    c_part += t
                elif not t.has(var_constante):
                    p_part += t
                else:
                    return None
            if c_part != 0 and p_part != 0:
                return (sp.exp(c_part), sp.exp(p_part))
    return None


# ═══════════════════════════════════════════════════════════
#  PUNTO 4b — DEMOSTRACIÓN ERROR ∝ 1/√n
# ═══════════════════════════════════════════════════════════

def demostracion_error_montecarlo_doble(funcion, a, b, c, d, n_inicial,
                                        seed=0, nivel_confianza=95):
    """Corre Monte Carlo doble con n y 4n, demuestra que el error se reduce a la mitad."""
    print("█" * 80)
    print(" PUNTO 4b — DEMOSTRACIÓN: error ∝ 1/√n  (reducir error a la mitad ⇒ n×4)")
    print("█" * 80)

    # 1) Demostración matemática
    print("\n" + "─" * 80)
    print(" PARTE 1 — DEMOSTRACIÓN MATEMÁTICA")
    print("─" * 80)
    print("""
  El error estándar del estimador de Monte Carlo es:

        EE = (V) · (s / √n)

  donde V es el volumen del dominio y s es el desvío muestral.

  Para REDUCIR el error a la mitad necesitamos que:

        EE_nuevo = EE / 2

        (V) · (s / √n_nuevo) = ½ · (V) · (s / √n)

        1 / √n_nuevo = 1 / (2 √n)

        √n_nuevo = 2 √n

        n_nuevo = 4 · n              ◄── Hay que CUADRUPLICAR la muestra

  Conclusión: El error decae como 1/√n. Para bajar el error a la mitad, n × 4.
""")

    # 2) Simulación con n y 4n
    n_nuevo = 4 * n_inicial
    print("─" * 80)
    print(f" PARTE 2 — SIMULACIÓN CON n = {n_inicial}")
    print("─" * 80)
    sim1 = SimuladorMontecarlo(semilla=seed)
    res1 = sim1.estimar_doble_con_n_fijo_detallado(funcion, a, b, c, d,
                                                   n=n_inicial, nivel_confianza=nivel_confianza)

    print("─" * 80)
    print(f" PARTE 3 — SIMULACIÓN CON n_nuevo = 4·n = {n_nuevo}")
    print("─" * 80)
    sim2 = SimuladorMontecarlo(semilla=seed)
    res2 = sim2.estimar_doble_con_n_fijo_detallado(funcion, a, b, c, d,
                                                   n=n_nuevo, nivel_confianza=nivel_confianza)

    # 3) Comparación
    print("─" * 80)
    print(" PARTE 4 — COMPARACIÓN DE ERRORES")
    print("─" * 80)
    e1 = res1['error_margen']
    e2 = res2['error_margen']
    ratio = e1 / e2 if e2 != 0 else float('inf')
    print(f"\n┌{'─'*16}┬{'─'*14}┬{'─'*18}┬{'─'*18}┐")
    print(f"│ {'Muestra':<14} │ {'n':<12} │ {'Error margen':<16} │ {'Volumen':<16} │")
    print(f"├{'─'*16}┼{'─'*14}┼{'─'*18}┼{'─'*18}┤")
    print(f"│ {'Original':<14} │ {n_inicial:<12} │ {e1:<16.6f} │ {res1['volumen']:<16.6f} │")
    print(f"│ {'Nueva (n×4)':<14} │ {n_nuevo:<12} │ {e2:<16.6f} │ {res2['volumen']:<16.6f} │")
    print(f"└{'─'*16}┴{'─'*14}┴{'─'*18}┴{'─'*18}┘")
    print(f"\n  Ratio E_original / E_nuevo = {e1:.6f} / {e2:.6f} = {ratio:.4f}")
    print(f"  Ratio teórico esperado = 2 (porque n se multiplicó por 4)")
    if abs(ratio - 2) < 0.3:
        print(f"  ✅ CONFIRMADO: el error se redujo aproximadamente a la mitad.")
    else:
        print(f"  ⚠️ El ratio difiere algo del valor teórico (2). Esto es normal por")
        print(f"     la variabilidad estadística inherente al Monte Carlo.")

    print("\n" + "█" * 80 + "\n")
    return {'n1': n_inicial, 'n2': n_nuevo, 'e1': e1, 'e2': e2, 'ratio': ratio}


# ═══════════════════════════════════════════════════════════
#  PUNTO 5 — EDO: EULER + RUNGE-KUTTA 4
# ═══════════════════════════════════════════════════════════

def _explicar_resolucion_edo(f_sym, x, y_var, x0, y0, sol_final, var_x, var_y):
    """
    Detecta el tipo de EDO dy/dx = f(x, y) y muestra el desarrollo paso a paso.
    Soporta: separable (autónoma o producto), lineal de 1er orden (factor integrante).
    Si no se identifica, muestra solo el resultado.
    """
    print("\n" + "═" * 80)
    print(" SOLUCIÓN ANALÍTICA — DESARROLLO PASO A PASO")
    print("═" * 80)

    # Intento 1: ¿es lineal de primer orden?  dy/dx + P(x)·y = Q(x)
    # Reescribo:   dy/dx = -P(x)·y + Q(x)  →  f = a(x,y)·y + b(x,y)
    # Si f es polinomio de grado 1 en y con coefs solo en x, es lineal.
    es_lineal = False
    P, Q = None, None
    try:
        poly_y = sp.Poly(f_sym, y_var)
        if poly_y.degree() == 1:
            coefs = poly_y.all_coeffs()  # [coef_y1, coef_y0]
            coef_y = coefs[0]
            coef_indep = coefs[1] if len(coefs) > 1 else sp.Integer(0)
            # Ambos deben depender solo de x (no de y)
            if not coef_y.has(y_var) and not coef_indep.has(y_var):
                P = -coef_y       # porque f = -P·y + Q  →  coef_y = -P
                Q = coef_indep
                es_lineal = True
    except sp.PolynomialError:
        pass

    if es_lineal:
        _resolver_lineal_1er_orden(P, Q, x, x0, y0, sol_final, var_x, var_y)
        return

    # Intento 2: ¿es separable?  dy/dx = g(x) · h(y)
    es_separable = False
    g_x, h_y = None, None
    try:
        f_factored = sp.factor(f_sym)
        if isinstance(f_factored, sp.Mul):
            args = f_factored.args
            cte_x = sp.Integer(1)
            parte_y = sp.Integer(1)
            ok = True
            for arg in args:
                if not arg.has(y_var):
                    cte_x *= arg
                elif not arg.has(x):
                    parte_y *= arg
                else:
                    ok = False
                    break
            if ok and cte_x != 1 and parte_y != 1:
                g_x, h_y = cte_x, parte_y
                es_separable = True
        # Caso autónomo: f depende sólo de y (g(x) = 1)
        if not es_separable and not f_sym.has(x):
            g_x, h_y = sp.Integer(1), f_sym
            es_separable = True
        # Caso "solo de x": f depende sólo de x (h(y) = 1) → integración directa
        if not es_separable and not f_sym.has(y_var):
            g_x, h_y = f_sym, sp.Integer(1)
            es_separable = True
    except Exception:
        pass

    if es_separable:
        _resolver_separable(g_x, h_y, x, y_var, x0, y0, sol_final, var_x, var_y)
        return

    # Fallback: solo mostrar el resultado
    print(f"\n  (No identifico el tipo de EDO automáticamente; uso sympy.dsolve directo)")
    print(f"\n  → Solución particular:  {var_y}({var_x}) = {pretty(sol_final)}")


def _resolver_lineal_1er_orden(P, Q, x, x0, y0, sol_final, var_x, var_y):
    """Desarrollo paso a paso para EDO lineal de 1er orden por factor integrante."""
    print("\n  ► TIPO DE EDO: Lineal de primer orden")
    print(f"\n     Forma estándar:  d{var_y}/d{var_x} + P({var_x})·{var_y} = Q({var_x})")
    print(f"\n     Identificamos:")
    print(f"       P({var_x}) = {pretty(P)}")
    print(f"       Q({var_x}) = {pretty(Q)}")

    print(f"\n  ► MÉTODO: Factor Integrante")
    print(f"\n     Multiplicamos toda la ecuación por μ({var_x}) = e^(∫P({var_x}) d{var_x})")
    print(f"     para que el lado izquierdo se vuelva la derivada de un producto.")

    # PASO 1: calcular μ
    int_P = sp.integrate(P, x)
    mu = sp.exp(int_P)
    mu_simpl = sp.simplify(mu)
    print(f"\n  [PASO 1] Calcular el factor integrante μ({var_x}):")
    print(f"           ∫ P({var_x}) d{var_x} = ∫ {pretty(P)} d{var_x} = {pretty(int_P)}")
    print(f"           μ({var_x}) = e^({pretty(int_P)}) = {pretty(mu_simpl)}")

    # PASO 2: multiplicar la ecuación
    print(f"\n  [PASO 2] Multiplicamos la EDO por μ({var_x}):")
    print(f"           {pretty(mu_simpl)} · d{var_y}/d{var_x} + {pretty(mu_simpl)}·{pretty(P)} · {var_y} = {pretty(mu_simpl)} · {pretty(Q)}")
    print(f"\n     El lado izquierdo es exactamente la derivada del producto μ·{var_y}:")
    print(f"           d/d{var_x} [ μ({var_x}) · {var_y} ] = {pretty(mu_simpl)} · {pretty(Q)}")

    # PASO 3: integrar ambos lados
    rhs_int = sp.integrate(mu * Q, x)
    rhs_int_simpl = sp.simplify(rhs_int)
    print(f"\n  [PASO 3] Integramos ambos lados respecto de {var_x}:")
    print(f"           μ({var_x}) · {var_y} = ∫ {pretty(sp.simplify(mu*Q))} d{var_x} + C")
    print(f"           {pretty(mu_simpl)} · {var_y} = {pretty(rhs_int_simpl)} + C")

    # PASO 4: despejar y
    sol_general = (rhs_int + sp.Symbol('C')) / mu
    sol_general_simpl = sp.simplify(sol_general)
    print(f"\n  [PASO 4] Despejamos {var_y}:")
    print(f"           {var_y}({var_x}) = ({pretty(rhs_int_simpl)} + C) / {pretty(mu_simpl)}")
    print(f"           {var_y}({var_x}) = {pretty(sol_general_simpl)}")
    print(f"\n     ↑ Esta es la SOLUCIÓN GENERAL (familia de soluciones, una por cada C).")

    # PASO 5: aplicar condición inicial
    print(f"\n  [PASO 5] Aplicamos la condición inicial {var_y}({pretty(x0)}) = {pretty(y0)}:")
    Cval = sp.solve(sol_general_simpl.subs(x, x0) - y0, sp.Symbol('C'))
    if Cval:
        Cval = Cval[0]
        print(f"           {pretty(y0)} = {pretty(sol_general_simpl.subs(x, x0))}")
        print(f"           Despejando: C = {pretty(Cval)}")
        sol_part = sol_general_simpl.subs(sp.Symbol('C'), Cval)
        sol_part = sp.simplify(sol_part)
        print(f"\n  ► SOLUCIÓN PARTICULAR:")
        print(f"           {var_y}({var_x}) = {pretty(sol_part)}")
    else:
        print(f"\n  ► SOLUCIÓN PARTICULAR (vía sympy):")
        print(f"           {var_y}({var_x}) = {pretty(sol_final)}")


def _resolver_separable(g_x, h_y, x, y_var, x0, y0, sol_final, var_x, var_y):
    """Desarrollo paso a paso para EDO separable: dy/dx = g(x)·h(y)."""
    print("\n  ► TIPO DE EDO: Separable")
    print(f"\n     Forma:  d{var_y}/d{var_x} = g({var_x}) · h({var_y})")
    print(f"\n     Identificamos:")
    print(f"       g({var_x}) = {pretty(g_x)}")
    print(f"       h({var_y}) = {pretty(h_y)}")

    print(f"\n  ► MÉTODO: Separación de variables")
    print(f"     Pasamos los {var_y} a un lado y los {var_x} al otro, y después integramos.")

    # PASO 1: separar
    print(f"\n  [PASO 1] Separamos las variables:")
    if h_y == 1:
        print(f"           d{var_y} = {pretty(g_x)} d{var_x}")
    else:
        print(f"           d{var_y} / h({var_y}) = g({var_x}) d{var_x}")
        print(f"           d{var_y} / ({pretty(h_y)}) = {pretty(g_x)} d{var_x}")

    # PASO 2: integrar
    print(f"\n  [PASO 2] Integramos ambos lados:")
    int_y = sp.integrate(1/h_y, y_var) if h_y != 1 else y_var
    int_x = sp.integrate(g_x, x) if g_x != 1 else x
    print(f"           ∫ 1/h({var_y}) d{var_y} = ∫ g({var_x}) d{var_x} + C")
    print(f"           {pretty(int_y)} = {pretty(int_x)} + C")

    # PASO 3: despejar y
    eq = sp.Eq(int_y, int_x + sp.Symbol('C'))
    print(f"\n  [PASO 3] Despejamos {var_y} (cuando es posible):")
    try:
        sol_general = sp.solve(eq, y_var)
        if sol_general:
            sol_g = sol_general[0]
            print(f"           {var_y}({var_x}) = {pretty(sol_g)}")

            # Aplicar CI
            print(f"\n  [PASO 4] Aplicamos la condición {var_y}({pretty(x0)}) = {pretty(y0)}:")
            Cval = sp.solve(sol_g.subs(x, x0) - y0, sp.Symbol('C'))
            if Cval:
                Cval = Cval[0]
                print(f"           Despejando: C = {pretty(Cval)}")
                sol_part = sp.simplify(sol_g.subs(sp.Symbol('C'), Cval))
                print(f"\n  ► SOLUCIÓN PARTICULAR:")
                print(f"           {var_y}({var_x}) = {pretty(sol_part)}")
                return
        # Si no se pudo despejar
        print(f"           Forma implícita: {pretty(int_y)} = {pretty(int_x)} + C")
        print(f"\n  ► SOLUCIÓN PARTICULAR (vía sympy):")
        print(f"           {var_y}({var_x}) = {pretty(sol_final)}")
    except Exception:
        print(f"\n  ► SOLUCIÓN PARTICULAR (vía sympy):")
        print(f"           {var_y}({var_x}) = {pretty(sol_final)}")


def edo_euler_rk4(f_str, x0, y0, x_final, h, var_x='x', var_y='y',
                  x_final_sym=None, h_sym=None, x0_sym=None, y0_sym=None):
    """
    Resuelve dy/dx = f(x, y) con condiciones iniciales y(x0) = y0.
    Detecta el tipo de EDO (lineal 1er orden, separable) y aplica el método correspondiente.
    Aplica Euler y Runge-Kutta 4 con paso h.
    """
    x = sp.Symbol(var_x)
    y_var = sp.Symbol(var_y)
    y = sp.Function(var_y)
    f_sym = sp.sympify(f_str)
    f_num = sp.lambdify((x, y_var), f_sym, 'numpy')

    # Display strings para cabecera (usar símbolo si disponible)
    xfin_show = x_final_sym if x_final_sym else f"{x_final}"
    h_show = h_sym if h_sym else f"{h}"
    x0_show = x0_sym if x0_sym is not None else f"{x0}"
    y0_show = y0_sym if y0_sym is not None else f"{y0}"

    # Versión simbólica de x0/y0 para la resolución analítica
    x0_expr = sp.sympify(x0_sym) if x0_sym is not None else sp.sympify(x0)
    y0_expr = sp.sympify(y0_sym) if y0_sym is not None else sp.sympify(y0)

    print("█" * 80)
    print(" PUNTO 5 — EDO  dy/dx = f(x, y)   |   EULER + RUNGE-KUTTA 4")
    print("█" * 80)
    print(f"\n  EDO:        d{var_y}/d{var_x} = {pretty(f_sym)}")
    print(f"  Condición:  {var_y}({x0_show}) = {y0_show}")
    print(f"  Intervalo:  [{x0_show}, {xfin_show}]")
    print(f"  Paso:       h = {h_show}")

    n_pasos = int(round((x_final - x0) / h))
    xs = [x0 + i * h for i in range(n_pasos + 1)]

    # --- SOLUCIÓN ANALÍTICA con desarrollo paso a paso ---
    sol_analitica_func = None
    sol_analitica_str = None
    try:
        ode = sp.Eq(y(x).diff(x), f_sym.subs(y_var, y(x)))
        def _run_dsolve():
            return sp.dsolve(ode, y(x), ics={y(x0_expr): y0_expr})
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _ex:
            _fut = _ex.submit(_run_dsolve)
            try:
                sol = _fut.result(timeout=8)
            except concurrent.futures.TimeoutError:
                raise RuntimeError("dsolve excedió el tiempo límite (8 s)")
        sol_analitica_str = pretty(sol.rhs)
        sol_analitica_func = sp.lambdify(x, sol.rhs, 'numpy')

        _explicar_resolucion_edo(f_sym, x, y_var, x0_expr, y0_expr, sol.rhs, var_x, var_y)
    except Exception as e:
        print("\n" + "─" * 80)
        print(" SOLUCIÓN ANALÍTICA — no se pudo obtener forma cerrada")
        print("─" * 80)
        print(f"  Razón: {e}")
        print(f"  Se usará una aproximación numérica de muy alta precisión como referencia.")

    # --- Solución de referencia numérica (RK4 con paso muy fino) ---
    if sol_analitica_func is None:
        h_ref = h / 100
        n_ref = int(round((x_final - x0) / h_ref))
        x_ref = x0
        y_ref = float(y0)
        ref_dict = {round(x_ref, 12): y_ref}
        for _ in range(n_ref):
            k1 = f_num(x_ref, y_ref)
            k2 = f_num(x_ref + h_ref/2, y_ref + h_ref*k1/2)
            k3 = f_num(x_ref + h_ref/2, y_ref + h_ref*k2/2)
            k4 = f_num(x_ref + h_ref, y_ref + h_ref*k3)
            y_ref = y_ref + (h_ref/6) * (k1 + 2*k2 + 2*k3 + k4)
            x_ref = x_ref + h_ref
            ref_dict[round(x_ref, 12)] = y_ref

        def sol_analitica_func(xv):
            xv_arr = np.atleast_1d(xv).astype(float)
            out = np.zeros_like(xv_arr, dtype=float)
            for i, xx in enumerate(xv_arr):
                key = min(ref_dict.keys(), key=lambda k: abs(k - xx))
                out[i] = ref_dict[key]
            return out if xv_arr.size > 1 else float(out[0])

    # --- EULER ---
    print("\n" + "═" * 80)
    print(f" PARTE A) MÉTODO DE EULER  (h = {h})")
    print("═" * 80)
    print(f"\n  Fórmula:  y_{{i+1}} = y_i + h · f(x_i, y_i)")
    print(f"\n  ┌{'─'*5}┬{'─'*14}┬{'─'*16}┬{'─'*16}┬{'─'*16}┐")
    print(f"  │ {'i':<3} │ {'x_i':<12} │ {'y_i':<14} │ {'f(x_i, y_i)':<14} │ {'y_{i+1}':<14} │")
    print(f"  ├{'─'*5}┼{'─'*14}┼{'─'*16}┼{'─'*16}┼{'─'*16}┤")
    y_euler = [float(y0)]
    yi = float(y0)
    for i in range(n_pasos):
        xi = xs[i]
        fi = float(f_num(xi, yi))
        y_next = yi + h * fi
        print(f"  │ {i:<3} │ {xi:<12.6f} │ {yi:<14.6f} │ {fi:<14.6f} │ {y_next:<14.6f} │")
        y_euler.append(y_next)
        yi = y_next
    print(f"  │ {n_pasos:<3} │ {xs[n_pasos]:<12.6f} │ {yi:<14.6f} │ {'—':<14} │ {'—':<14} │")
    print(f"  └{'─'*5}┴{'─'*14}┴{'─'*16}┴{'─'*16}┴{'─'*16}┘")
    print(f"\n  ► Iteraciones realizadas: {n_pasos}   →   y({xfin_show}) = {yi:.6f}")

    # --- RK4 ---
    print("\n" + "═" * 80)
    print(f" PARTE B) MÉTODO DE RUNGE-KUTTA 4  (h = {h})")
    print("═" * 80)
    print(f"\n  Fórmulas:")
    print(f"    k1 = f(x_i, y_i)                          [pendiente extremo izquierdo]")
    print(f"    k2 = f(x_i + h/2, y_i + h·k1/2)           [pendiente punto medio (1)]")
    print(f"    k3 = f(x_i + h/2, y_i + h·k2/2)           [pendiente punto medio (2)]")
    print(f"    k4 = f(x_i + h,   y_i + h·k3)             [pendiente extremo derecho]")
    print(f"    y_{{i+1}} = y_i + (h/6)·(k1 + 2k2 + 2k3 + k4)")

    print(f"\n  ┌{'─'*5}┬{'─'*12}┬{'─'*14}┬{'─'*12}┬{'─'*12}┬{'─'*12}┬{'─'*12}┬{'─'*14}┐")
    print(f"  │ {'i':<3} │ {'x_i':<10} │ {'y_i':<12} │ {'k1':<10} │ {'k2':<10} │ {'k3':<10} │ {'k4':<10} │ {'y_{i+1}':<12} │")
    print(f"  ├{'─'*5}┼{'─'*12}┼{'─'*14}┼{'─'*12}┼{'─'*12}┼{'─'*12}┼{'─'*12}┼{'─'*14}┤")
    y_rk4 = [float(y0)]
    yi = float(y0)
    for i in range(n_pasos):
        xi = xs[i]
        k1 = float(f_num(xi, yi))
        k2 = float(f_num(xi + h/2, yi + h*k1/2))
        k3 = float(f_num(xi + h/2, yi + h*k2/2))
        k4 = float(f_num(xi + h, yi + h*k3))
        y_next = yi + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
        print(f"  │ {i:<3} │ {xi:<10.6f} │ {yi:<12.6f} │ {k1:<10.4f} │ {k2:<10.4f} │ {k3:<10.4f} │ {k4:<10.4f} │ {y_next:<12.6f} │")
        y_rk4.append(y_next)
        yi = y_next
    print(f"  │ {n_pasos:<3} │ {xs[n_pasos]:<10.6f} │ {yi:<12.6f} │ {'—':<10} │ {'—':<10} │ {'—':<10} │ {'—':<10} │ {'—':<12} │")
    print(f"  └{'─'*5}┴{'─'*12}┴{'─'*14}┴{'─'*12}┴{'─'*12}┴{'─'*12}┴{'─'*12}┴{'─'*14}┘")
    print(f"\n  ► Iteraciones realizadas: {n_pasos}   →   y({xfin_show}) = {yi:.6f}")

    # --- Comparación ---
    print("\n" + "═" * 80)
    print(" PARTE C) COMPARACIÓN  EULER  vs  RK4  vs  ANALÍTICA")
    print("═" * 80)
    print(f"\n  ┌{'─'*5}┬{'─'*12}┬{'─'*14}┬{'─'*14}┬{'─'*14}┬{'─'*14}┬{'─'*14}┐")
    print(f"  │ {'i':<3} │ {'x_i':<10} │ {'y Euler':<12} │ {'y RK4':<12} │ {'y exacta':<12} │ {'Err Euler':<12} │ {'Err RK4':<12} │")
    print(f"  ├{'─'*5}┼{'─'*12}┼{'─'*14}┼{'─'*14}┼{'─'*14}┼{'─'*14}┼{'─'*14}┤")
    err_euler_max = 0.0
    err_rk4_max = 0.0
    for i, xi in enumerate(xs):
        y_real = float(sol_analitica_func(xi))
        e_eu = abs(y_euler[i] - y_real)
        e_rk = abs(y_rk4[i] - y_real)
        err_euler_max = max(err_euler_max, e_eu)
        err_rk4_max = max(err_rk4_max, e_rk)
        print(f"  │ {i:<3} │ {xi:<10.6f} │ {y_euler[i]:<12.6f} │ {y_rk4[i]:<12.6f} │ {y_real:<12.6f} │ {e_eu:<12.2e} │ {e_rk:<12.2e} │")
    print(f"  └{'─'*5}┴{'─'*12}┴{'─'*14}┴{'─'*14}┴{'─'*14}┴{'─'*14}┴{'─'*14}┘")

    print(f"\n  Error máximo Euler: {err_euler_max:.6e}")
    print(f"  Error máximo RK4:   {err_rk4_max:.6e}")
    print(f"  RK4 es ~{err_euler_max/err_rk4_max:.0f}× más preciso que Euler para este h.")

    # --- Gráfico ---
    x_fino = np.linspace(x0, x_final, 300)
    y_real_fino = sol_analitica_func(x_fino)
    plt.figure(figsize=(10, 6))
    plt.plot(x_fino, y_real_fino, color='#16a34a', linewidth=2.5, label='Solución analítica')
    plt.plot(xs, y_euler, 'o--', color='#dc2626', linewidth=1.5, markersize=8, label=f'Euler (h={h})')
    plt.plot(xs, y_rk4, 's-', color='#2563eb', linewidth=1.5, markersize=7, label=f'RK4 (h={h})')
    plt.title('Punto 5 — EDO: Euler vs RK4 vs Solución analítica')
    plt.xlabel(var_x)
    plt.ylabel(var_y)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()

    print("\n" + "█" * 80 + "\n")
    return {
        'xs': xs,
        'y_euler': y_euler,
        'y_rk4': y_rk4,
        'y_final_euler': y_euler[-1],
        'y_final_rk4': y_rk4[-1],
        'err_euler_max': err_euler_max,
        'err_rk4_max': err_rk4_max,
        'analitica': sol_analitica_str,
    }
