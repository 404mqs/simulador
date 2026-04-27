# SIMULADORv3000

Calculadora numérica paso a paso para **Modelado y Simulación (UTN)**. Cada output está listo para copiar y explicar en el examen.

---

## Instalación

```bash
pip install flask numpy sympy scipy matplotlib
```

## Uso

```bash
python app.py
```

Se abre automáticamente en `http://localhost:5000`.

---

## Funcionalidades

### Modo Parcial — resolución completa por punto

Accedé desde la pantalla de inicio. Cada punto replica la estructura del simulacro.

| Punto | Contenido |
|---|---|
| **1** | Bolzano + Steffensen-Aitken + Newton-Raphson. `g(x)` se calcula automáticamente desde `f(x)` si se deja vacío. |
| **2** | Interpolación de Lagrange con nodo incógnito `k`. Busca el valor faltante y aplica Diferencias Finitas central. |
| **3** | Newton-Cotes (Trapecio, Simpson 1/3, Simpson 3/8) con error de truncamiento. Selección automática de método según paridad de `n`. |
| **4a** | Integral doble analítica paso a paso. |
| **4b** | Demostración empírica de que el error de Montecarlo decae como `1/√n`. |
| **5** | EDO: solución analítica por factor integrante o separación de variables + tablas de Euler y RK4 + gráfico comparativo. |

### Métodos individuales

Raíces, interpolación, diferenciación numérica, integración y Montecarlo con todos sus variantes.

### Calculadora analítica oculta

Presioná `Alt + C` para abrir la calculadora de derivadas e integrales paso a paso.

---

## Expresiones soportadas

| Escribí | Significa |
|---|---|
| `x**2` | x² |
| `sqrt(x)` | √x |
| `exp(x)` | eˣ |
| `log(x)` | ln(x) |
| `sin(x)`, `cos(x)`, `tan(x)` | funciones trigonométricas |
| `pi`, `E` | π, e |

---

## Notas

- Las iteraciones arrancan desde `i = 0` en todos los métodos.
- Newton-Cotes maneja singularidades removibles (ej: `log(x+1)/x` en `x=0`) calculando el límite simbólico automáticamente.
- El campo `g(x)` del Punto 1 es opcional: el simulador intenta despejar `x = g(x)` desde `f(x) = 0` automáticamente.
