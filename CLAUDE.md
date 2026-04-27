# CLAUDE.md

Guía para Claude Code al trabajar con este repositorio.

## Proyecto

**SIMULADORv3000** — aplicación web Flask para la materia *Modelado y Simulación* (UTN).
Expone los métodos numéricos de `metodos.py` a través de una UI de browser.

**Stack:** Flask + HTML/CSS/JS puro (sin SPA framework). Todo servido desde Flask.  
**Dependencias:** `flask numpy sympy scipy matplotlib`

## Estructura actual

```
app.py              # Servidor Flask + todos los endpoints REST
metodos.py          # Algoritmos numéricos puros (solo print + cálculo, sin side-effects)
templates/
  index.html        # UI completa (CSS + HTML + JS en un solo archivo)
static/             # (vacío — todo inline en index.html)
CLAUDE.md           # Este archivo
RESUMEN_EDO.md      # Apuntes consolidados de EDOs (separación variables + factor integrante)
                    # Generado para el usuario como material de estudio.
```

## Arranque

```bash
pip install flask numpy sympy scipy matplotlib
python app.py        # Abre http://localhost:5000 automáticamente
```

---

## API REST (`app.py`)

Todos los endpoints aceptan y devuelven JSON. Errores: `{"error": "..."}` con HTTP 4xx/5xx.

### Helpers internos

| Función | Qué hace |
|---------|----------|
| `parse_funcion(expr, variables)` | Convierte string a `(f_sym, f_num, error)` usando `sympify` + `lambdify`. Nunca usa `eval()`. |
| `run_capture(func, *args)` | Redirige `sys.stdout` a `StringIO`, ejecuta `func`, devuelve `(output_str, retval, error)`. |
| `get_graph_b64()` | Guarda la figura matplotlib activa en PNG base64 y cierra todas las figuras. |
| `json_error(msg, code)` | Atajo para `jsonify({'error': msg}), code`. |
| `_latex(expr)` | `sp.latex(expr)` + reemplaza `\log` por `\ln` (sympy llama `log` a `ln`). **Usar siempre en lugar de `sp.latex()` directo.** |

### Endpoints numéricos

#### `POST /api/aitken`
Corre Bolzano + verificación Lipschitz + Steffensen.

| Campo JSON | Tipo | Default |
|-----------|------|---------|
| `f` | string expr | — |
| `g` | string expr (función de iteración) | — |
| `a`, `b` | float (intervalo Bolzano) | — |
| `x0` | float | — |
| `tol` | float | 1e-6 |
| `max_iter` | int | 50 |
| `forzar` | bool | false |

Respuesta: `{"output": "...", "imagen": null}`

Si `forzar=false` y Lipschitz falla, se detiene y lo indica en `output`.

#### `POST /api/newton_raphson`
Newton-Raphson con gráfico automático.

| Campo | Tipo | Default |
|-------|------|---------|
| `funcion` | string expr | — |
| `df` | string expr (opcional) | derivada automática vía sympy |
| `x0` | float | — |
| `tol` | float | 1e-8 |
| `max_iter` | int | 50 |

Respuesta: `{"output": "...", "imagen": "<base64 PNG>"}`

#### `POST /api/lagrange`
Interpolación de Lagrange con gráfico.

| Campo | Tipo | Notas |
|-------|------|-------|
| `x_puntos` | string `"0, 1, 3"` | separados por coma |
| `y_puntos` | string `"1, 2, 5"` | misma longitud que x |
| `x_eval` | float (opcional) | punto a evaluar |
| `funcion_exacta` | string expr (opcional) | para calcular error |

Respuesta: `{"output": "...", "imagen": "<base64 PNG o null>"}`

#### `POST /api/diferencias_finitas`

| Campo | Tipo | Notas |
|-------|------|-------|
| `modo` | `"funcion"` \| `"tabla"` | — |
| `funcion` | string expr | si modo=funcion |
| `x_tabla`, `y_tabla` | strings CSV | si modo=tabla |
| `punto_x` | float | — |
| `h` | float | — |
| `orden` | int | 1 o 2 |
| `limite_min`, `limite_max` | float (opcionales) | determinan Forward/Backward/Central |

Auto-selección de método: si `punto_x - h < limite_min` → Forward; si `punto_x + h > limite_max` → Backward; si no → Central.

Respuesta: `{"output": "...", "imagen": null}`

#### `POST /api/newton_cotes`

| Campo | Tipo | Notas |
|-------|------|-------|
| `funcion` | string expr | — |
| `a`, `b` | float | — |
| `n` | int | determina método si no se especifica |
| `metodo` | `"trapecio"` \| `"simpson13"` \| `"simpson38"` (opcional) | auto-selección por paridad de n |
| `xi_eval` | float (opcional) | calcula error de truncamiento |

Auto-selección: n múltiplo de 3 → Simpson 3/8; n par → Simpson 1/3; n impar → Trapecio.

Respuesta: `{"output": "...", "imagen": null}`

#### `POST /api/montecarlo`

| Campo | Tipo | Notas |
|-------|------|-------|
| `tipo` | `"simple"` \| `"doble"` \| `"pi"` \| `"error_objetivo"` \| `"rechazo"` | — |
| `semilla` | int (opcional) | reproducibilidad |
| `funcion` | string expr | según tipo |
| `a`, `b` | float | límites |
| `n` | int | muestras |
| `confianza` | float | nivel % |
| ... | | ver código para campos específicos de cada tipo |

Tipos `pi` y `rechazo` devuelven gráfico. Respuesta: `{"output": "...", "imagen": "<base64 o null>"}`

---

### Modo Parcial — endpoints del simulacro

Cada uno cubre un punto específico del simulacro de Modelado y Simulación. Diseñados para producir output paso a paso copiable a papel.

#### `POST /api/parcial/punto1`
Bolzano + Steffensen + Newton-Raphson sobre la misma f(x). Output incluye los 3 métodos secuenciales más una tabla comparativa al final (iteraciones, raíz, tolerancia, dificultad). Genera gráfico de la función con las raíces marcadas.

| Campo | Notas |
|---|---|
| `f` | string expr |
| `g` | string expr (función auxiliar de iteración para Steffensen) |
| `a`, `b`, `x0` | float |
| `tol_steff`, `tol_newton` | floats; defaults 1e-6 y 1e-8 |
| `max_iter` | int default 50 |
| `forzar` | bool, fuerza ejecución aunque falle Lipschitz |

#### `POST /api/parcial/punto2`
Lagrange con un nodo desconocido (k). El input acepta `'k'`, `'?'` o vacío en el lugar del valor incógnito. Construye el polinomio con los demás nodos, evalúa en el nodo desconocido para hallar k, luego aplica DF central sobre el polinomio reconstruido y compara con la derivada analítica.

| Campo | Ejemplo |
|---|---|
| `x_puntos` | `"0, 1, 2, 3, 4"` |
| `y_puntos` | `"2, 6, k, 12, 16"` |
| `x_eval_df` | float (donde se calcula f') |
| `h_df` | float (paso DF central, default 0.5) |

#### `POST /api/parcial/punto4a`
Integral doble analítica con desarrollo paso a paso. Usa `_factorizar_respecto_de` para detectar factorizaciones tipo `e^(ax+by) = e^(ax)·e^(by)` y `_explicar_integral` para mostrar las reglas (sustitución u, regla de la potencia, etc) usando `sympy.integrals.manualintegrate.integral_steps`.

#### `POST /api/parcial/punto4b`
Demostración matemática y empírica de que el error de Monte Carlo decae como 1/√n. Corre la simulación con n y 4n, compara errores.

#### `POST /api/parcial/punto5`
EDO Euler + RK4. Detecta automáticamente el tipo (lineal 1er orden, separable, autónoma) vía `_explicar_resolucion_edo` y muestra desarrollo paso a paso con el método correspondiente:
- **Lineal 1er orden** → `_resolver_lineal_1er_orden` (factor integrante con 5 pasos: identificar P/Q, calcular μ, multiplicar, integrar, aplicar CI).
- **Separable** → `_resolver_separable` (separación de variables).

Acepta expresiones simbólicas en `x0`, `y0`, `x_final`, `h` (ej. `pi`, `pi/4`). Las cabeceras del output muestran π como símbolo (no decimal). Las celdas de tabla muestran decimales para chequear cuentas.

| Campo | Ejemplo |
|---|---|
| `funcion` | `"x*exp(-cos(x)) + y*sin(x)"` |
| `x0`, `y0` | `"0"`, `"1"` |
| `x_final`, `h` | `"pi"`, `"pi/4"` |

### Helper `pretty(expr)`

Convierte expresiones sympy o strings de Python a notación matemática Unicode legible para copiar al examen:

| Notación Python | Salida `pretty()` |
|---|---|
| `sqrt(2)*x**(2*x-1)` | `√2·x^(2·x - 1)` |
| `exp(3*(x-y))` | `e^(3·x - 3·y)` |
| `log(x)` | `ln(x)` |
| `pi/4` | `π/4` |
| `2.71828...` (E) | `e` |
| `_u` (variable interna sympy) | `u` |

**Reglas que aplica:**
1. `**(N)` → superíndice Unicode (`²`, `³`...)
2. `**(expr)` → `^(expr)`
3. `sqrt(x)` → `√x`
4. `log(x)` → `ln(x)` (sympy usa `log` para logaritmo natural)
5. `exp(x)` → `e^x`
6. `pi` → `π`, `E` → `e`
7. `*` → `·`
8. `_u` → `u`

**Reglas para usarlo en outputs:**
- Aplicar a TODA expresión simbólica que se imprima al usuario.
- En el endpoint `/api/parcial/punto5`, los inputs `x0`, `y0`, `x_final`, `h` se sympify-ean ANTES de convertir a float, para preservar los símbolos `π`/`e` en cabeceras.

### Calculadora analítica (oculta — `Alt+C`)

Modal accesible solo por atajo de teclado. Dos tabs: **Derivada** e **Integral**.

#### `POST /api/derivar`

| Campo | Tipo | Default |
|-------|------|---------|
| `expr` | string expr | — |
| `var` | string | `"x"` |
| `orden` | int 1–10 | 1 |

Respuesta:
```json
{
  "latex_expr": "...",
  "latex_result": "...",
  "result_str": "...",
  "steps": [{"titulo": "...", "latex": "..."}, ...]
}
```

`steps` es una lista de pasos generada por `_pasos_derivada()`. Cada paso tiene:
- `titulo`: nombre de la regla aplicada ("Regla del Producto", "Constante × Función", etc.)
- `latex`: fórmula KaTeX o string vacío (para separadores)

Reglas implementadas en `_regla_derivada()`: Constante, Variable, Suma, Constante×Función, Producto, Potencia, Cadena+Potencia, Exponencial base constante, `e^u`, `ln(u)`, y las 6 funciones trigonométricas + inversas.

#### `POST /api/integrar`

| Campo | Tipo | Default |
|-------|------|---------|
| `expr` | string expr | — |
| `var` | string | `"x"` |
| `a`, `b` | string (opcionales) | indefinida si vacío |

Respuesta:
```json
{
  "latex_expr": "...",
  "latex_result": "...",
  "result_str": "...",
  "definida": true/false,
  "steps": [...]
}
```

`steps` usa `sympy.integrals.manualintegrate.integral_steps()` vía `_parsear_integral_steps()`.
Reglas reconocidas: PowerRule, ConstantRule, ConstantTimesRule, AddRule, URule (sustitución-u), PartsRule (por partes), ExpRule, LogRule, TrigRule, ArctanRule.
Si la integral es definida, agrega pasos del Teorema Fundamental del Cálculo.

#### `POST /api/to_latex`
Convierte expresión de texto a LaTeX (para preview en tiempo real).

| Campo | Tipo |
|-------|------|
| `expr` | string |

Respuesta: `{"latex": "..."}` o `{"error": "invalid"}` (HTTP 400).

---

## `metodos.py` — Referencia de funciones

### Bisección

```python
biseccion_detallada(f, a, b, tol=1e-6, max_iter=100)
```
Bisección iterativa. Imprime tabla `Iter | a | b | xm | Actualiza`. Devuelve `raiz`.  
**Nota:** la verificación de Bolzano (`fa*fb >= 0`) está comentada intencionalmente — corre siempre.

### Punto Fijo

```python
punto_fijo(g, x0, tol=1e-4, max_iter=50)
```
Verifica `|g'(x0)| < 1` antes de iterar. Imprime tabla de iteraciones. Devuelve `x_nuevo` o `None`.

### Aitken / Steffensen

```python
demostrar_bolzano(f, a, b)          # Imprime f(a), f(b) y resultado Bolzano. Devuelve bool.
verificar_lipschitz_semilla(g, x0)  # Diferencias finitas centradas para |g'(x0)|. Devuelve bool.
aitken_steffensen(g, x0, tol=1e-6, max_iter=50)  # Steffensen con tabla. Devuelve x_acc.
```

### Newton-Raphson

```python
newton_raphson(f, df, x0, tol=1e-8, max_iter=50)
```
Tabla `Iter | xi | f(xi) | f'(xi) | x_next | Error`. Devuelve `x_next`.

### Lagrange

```python
lagrange(x_puntos, y_puntos, x_eval=None, funcion_exacta=None)
```
Imprime tabla de polinomios base `L_i(x)`, polinomio final simplificado, análisis de error (si se da `funcion_exacta`), y output para copiar en GeoGebra. Devuelve `np.poly1d` del polinomio.

Helpers internos:
- `_formatear_valor(val)` — formatea floats como fracciones de π, e, o enteros cuando aplica.
- `_formato_potencia(poly)` / `_formato_potencia_geogebra(poly)` — formatos de display.
- `_derivada_numerica(f, x_val, orden, h)` — derivada numérica recursiva para la cota de error.

### Diferencias Finitas

```python
reporte_maestro(data_input, punto_x, h_val, orden=2,
                limite_min=None, limite_max=None, y_values=None)
```
- `data_input`: string (expresión simbólica) o lista de valores x (modo tabla).
- Si es string, calcula el valor real exacto con sympy y muestra el error.
- Selección automática de Forward/Backward/Central según límites del intervalo.
- Órdenes 1 y 2 implementados para cada método.

### Newton-Cotes

```python
reporte_newton_cotes(funcion_texto, a, b, n, metodo=None, xi_eval=None)
```
- Imprime fórmula teórica, sustitución numérica, resultado, error absoluto vs. `scipy.integrate.quad`.
- Si `xi_eval` se provee: calcula error de truncamiento analítico con la derivada simbólica correspondiente (2da para trapecio, 4ta para Simpson).

### Montecarlo

```python
sim = SimuladorMontecarlo(semilla=None)
sim.estimar_pi_detallado(n_tiros=10000)
sim.estimar_con_n_fijo_detallado(funcion, a, b, n, nivel_confianza=95)
sim.estimar_doble_con_n_fijo_detallado(funcion, a, b, c, d, n, nivel_confianza=90)
sim.integrar_con_error_objetivo(funcion, a, b, error_maximo, confianza_z, n_piloto=1000)
sim.rechazo_entre_curvas(f_piso, g_techo, n=10000, a=0, b=1)
```
Los métodos `estimar_pi_detallado` y `rechazo_entre_curvas` generan una figura matplotlib (capturada por `get_graph_b64()`).

---

## Arquitectura — reglas críticas

### Captura de stdout

Todo método de `metodos.py` imprime via `print()`. El endpoint captura con:

```python
buf = io.StringIO()
old = sys.stdout
sys.stdout = buf
try:
    metodos.funcion(...)
finally:
    sys.stdout = old
output = buf.getvalue()
```

Nunca reformatear ni truncar el output — se muestra verbatim en `<pre><code>` para que el alumno pueda copiarlo en un examen.

### Gráficos

Los métodos que usan `plt` guardan figuras activas. El endpoint llama `get_graph_b64()` después de ejecutar el método, que guarda en BytesIO y cierra todo. El frontend renderiza: `<img src="data:image/png;base64,...">`.

### Parsing de expresiones

Siempre `sympify()` + `lambdify()`. Jamás `eval()`. Wrap en try/except con `json_error()`.

### LaTeX — usar `_latex()` siempre

`sp.latex(log(x))` devuelve `\log{...}` pero KaTeX debe renderizar `\ln`. El helper `_latex(expr)` aplica el fix automáticamente. **Nunca llamar `sp.latex()` directamente** en los helpers de pasos (`_pasos_derivada`, `_parsear_integral_steps`, `_pasos_integral`) ni en los endpoints analíticos.

### LaTeX — notación prima

En strings Python/KaTeX, `f\'` (apóstrofe en raw string) es un acento TeX inválido en modo matemático. Usar siempre:

```python
P = r'^{\prime}'   # prima segura para KaTeX
# Ejemplo: 'f' + P + ' = ' + _latex(df)  →  f^{\prime} = ...
```

### Frontend — output colorizado

`showResult()` asigna `innerHTML = colorizeOutput(data.output)` para colorear el output con `<span>`.  
`copyOutput()` usa `textContent` para copiar el texto plano sin tags HTML.  
No cambiar este patrón — es intencional para el caso de uso de examen.

### Teclado matemático (z-index)

El teclado `#mathkb` tiene `z-index: 700` para aparecer por encima del overlay del modal de la calculadora (`z-index: 600`). No bajar este valor.

### Calculadora analítica

Accesible solo con `Alt+C` (sin botón visible en la UI). El hint en la hero section tiene `opacity: 0.5` — no subirlo ni hacerlo más prominente.
