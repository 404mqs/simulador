# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

SIMULADORv3000 is a web app that exposes the numerical methods in `scripts_mys.py` through a browser UI for the course *Modelado y Simulación*. The source scripts use `numpy`, `sympy`, `scipy`, and `matplotlib`.

**Stack:** Flask backend + plain HTML/CSS/JS frontend (Bootstrap or Tailwind). No framework SPA — everything is served from Flask.

### Intended structure (to be built)
```
app.py              # Flask server and API endpoints
templates/
  index.html        # Full UI entry point
static/
  style.css
  main.js
scripts_mys.py      # Source algorithms — import from here, don't duplicate
```

## Running the app

```bash
pip install flask numpy sympy scipy matplotlib
python app.py
```

Open `http://localhost:5000`.

## Numerical methods in scripts_mys.py

| Method | Key entry point | Inputs |
|--------|----------------|--------|
| Bisección | `biseccion_detallada(f, a, b, tol, max_iter)` | callable `f`, interval `[a, b]` |
| Punto Fijo | `punto_fijo(g, x0, tol, max_iter)` | iteration function `g`, seed `x0` |
| Aitken/Steffensen | `aitken_steffensen(g, x0, tol, max_iter)` | same as Punto Fijo |
| Newton-Raphson | `newton_raphson(f, df, x0, tol, max_iter)` | `f` and its derivative `df` |
| Lagrange | `lagrange(x_puntos, y_puntos, x_eval, funcion_exacta)` | node arrays, optional eval point |
| Diferencias Finitas | `reporte_maestro(data_input, punto_x, h_val, orden, limite_min, limite_max, y_values)` | string expr or x-array; auto-selects Forward/Backward/Central |
| Newton-Cotes | `reporte_newton_cotes(funcion_texto, a, b, n, metodo, xi_eval)` | string expr; auto-selects Trapezoid/Simpson by `n` parity |
| Montecarlo | `SimuladorMontecarlo` class | methods: `estimar_con_n_fijo_detallado`, `estimar_doble_con_n_fijo_detallado`, `integrar_con_error_objetivo`, `estimar_pi_detallado` |

## Architecture constraints

### Capturing stdout (critical)
Every method prints its step-by-step work to stdout via `print()`. The API layer must redirect `sys.stdout` to `io.StringIO`, call the method, then return the captured string verbatim. Never reformat or truncate it.

```python
import sys, io
buf = io.StringIO()
sys.stdout = buf
# call the method...
sys.stdout = sys.__stdout__
output = buf.getvalue()
```

### Graph rendering
Methods that call `plt.show()` (Newton-Raphson, Lagrange, Montecarlo rejection) must instead save to a `BytesIO` buffer before the endpoint returns:

```python
buf = io.BytesIO()
plt.savefig(buf, format='png', bbox_inches='tight')
plt.close()
img_b64 = base64.b64encode(buf.getvalue()).decode()
```

Return `img_b64` in the JSON response; the frontend renders it as `<img src="data:image/png;base64,...">`.

### Function input translation
User-typed expressions (e.g. `sin(x) + e^x`, `1/sqrt(2) * x**(2*x)`) must be passed through `sympy.sympify()` on the backend to produce a callable via `sympy.lambdify`. Wrap in try/except and return a JSON error if parsing fails — never call `eval()` directly on user input.

### Frontend output display
The captured stdout must render in `<pre><code>` blocks so the user can transcribe the step-by-step work to paper during exams. Do not use collapsible sections or hide any intermediate lines.

### Bisección note
The Bolzano check (`fa * fb >= 0`) is commented out in the source — the function runs regardless of sign change. This is intentional.
