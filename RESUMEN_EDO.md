# Apuntes de EDO — Modelado y Simulación

> Resumen consolidado de la clase del 2026-04-26.
> Repaso de cara al parcial del jueves 2026-04-30.

---

## 1. ¿Qué es una EDO?

Una **ecuación diferencial ordinaria** es una ecuación donde la incógnita es una **función** (no un número), y aparece su **derivada**.

| Ecuación común | EDO |
|---|---|
| `x² − 4 = 0`  →  x = ±2 (un número) | `dy/dx = 2x`  →  y(x) = x² + C (una función) |

La solución de una EDO es una **familia de funciones** (todas se diferencian por una constante `+ C`).

### Condición inicial (Problema de Cauchy)

Si te dan un dato del tipo `y(x₀) = y₀`, despejás `C` y obtenés UNA función específica.

```
EDO:    dy/dx = 2x
CI:     y(0) = 5

→ Solución general:    y(x) = x² + C
→ Aplicando CI:        5 = 0² + C → C = 5
→ Solución particular: y(x) = x² + 5
```

---

## 2. Notación

```
y' ≡ dy/dx          ← son lo mismo, distintas notaciones
```

- `y'` (apóstrofe): notación de Lagrange. Cómoda y corta.
- `dy/dx` (cociente): notación de Leibniz. Muestra respecto a qué variable derivás.

En las EDO se mezclan las dos. **No te confundas: significan lo mismo.**

---

## 3. Cuándo NO se puede integrar directo

Si la EDO es de la forma `dy/dx = (algo que solo depende de x)`, alcanza con integrar el lado derecho.

```
dy/dx = 3x² + 2 → y(x) = x³ + 2x + C    (fácil)
```

Pero si el lado derecho **tiene `y` también**, no podés integrar directo. Necesitás un método específico.

```
dy/dx = 2x · y          ← acá no podés integrar el lado derecho sin saber y(x)
```

---

## 4. Método 1 — Separación de Variables

### Cuándo se usa
Cuando podés escribir la EDO como **producto** de una parte solo en `x` y otra solo en `y`:

```
dy/dx = g(x) · h(y)
```

Ejemplos: `dy/dx = x·y`, `dy/dx = e^x·cos(y)`, `dy/dx = -3y`.

NO es separable si tenés sumas mezcladas (`dy/dx = x + y`).

### Receta

```
[1] Separar variables:
       dy / h(y) = g(x) dx

[2] Integrar ambos lados:
       ∫ dy/h(y) = ∫ g(x) dx + C

[3] Despejar y(x).

[4] Aplicar CI para hallar C.
```

### Ejemplo resuelto

```
EDO:  dy/dx = -3y    con    y(0) = 5
```

**[1]** `dy/y = -3 dx`

**[2]** `ln|y| = -3x + C`

**[3]** Aplicamos `e^( )` a ambos lados (e y ln son inversas):
```
|y| = e^(-3x + C) = e^(-3x) · e^C
```

Llamamos `K = e^C` (es constante positiva). Después permitimos que K sea cualquier real para absorber el signo del valor absoluto:
```
y = K · e^(-3x)
```

**[4]** `y(0) = K · e^0 = K = 5  →  K = 5`

**Solución:** `y(x) = 5 · e^(-3x)`

### Confusiones frecuentes

- `e^x` siempre es positivo, sin importar el exponente. Por ejemplo `e^(-2) = 1/e² ≈ 0.135` (positivo, no negativo).
- En el paso de absorber el `|y|` en K, redefinimos K para que pueda ser **cualquier número real** (incluso negativo). Es un truco para escribir UNA fórmula que cubra los dos signos posibles de `y`.

---

## 5. Método 2 — Factor Integrante (lineal de 1er orden) ⭐ EL DEL PARCIAL

### Cuándo se usa

Cuando la EDO se puede escribir en forma estándar:

```
dy/dx + P(x) · y = Q(x)
```

Donde P(x) y Q(x) son funciones **solo de x** (no tienen y), y `y` aparece a la primera potencia (sin estar al cuadrado, ni adentro de un seno).

### La idea

Multiplicamos toda la EDO por una **función mágica** `μ(x)` (factor integrante) elegida a propósito. La elección hace que el lado izquierdo se vuelva **la derivada de un producto**:
```
LADO IZQUIERDO  =  d/dx [ μ(x) · y ]
```

Una vez que el lado izquierdo es una sola derivada, **integramos ambos lados** (la integral cancela la derivada del lado izquierdo) y despejamos `y`.

### Fórmula del factor integrante

```
μ(x) = e^(∫ P(x) dx)
```

(Memorizá esto, es la herramienta principal.)

### Receta de 5 pasos

```
[1] Llevar la EDO a forma estándar:  dy/dx + P(x)·y = Q(x)
    (si el y está sumando del otro lado, pasarlo restando)

[2] Calcular μ(x) = e^(∫ P(x) dx)

[3] Multiplicar la EDO por μ(x).
    Lado izquierdo se vuelve d/dx [ μ(x) · y ]   ← por construcción

[4] Integrar ambos lados:
       d/dx [ μ·y ] = μ·Q(x)
       ∫ d/dx [ μ·y ] dx = ∫ μ·Q(x) dx
       μ·y = ∫ μ·Q(x) dx + C
    Despejar y dividiendo por μ.

[5] Aplicar CI para hallar C.
```

### Ejemplos resueltos

#### Ejemplo simple — `dy/dx + y = 1` con `y(0) = 0`

| Paso | Cuenta |
|---|---|
| [1] | P(x) = 1, Q(x) = 1 |
| [2] | μ(x) = e^(∫1 dx) = e^x |
| [3] | e^x·y' + e^x·y = e^x  →  d/dx[e^x · y] = e^x |
| [4] | e^x · y = e^x + C  →  y = 1 + C·e^(-x) |
| [5] | y(0) = 1 + C = 0 → C = -1 |

**Solución:** `y(x) = 1 - e^(-x)`

#### Ejemplo del simulacro — `dy/dx = x·e^(-cos(x)) + y·sin(x)` con `y(0) = 1`

**[1] Forma estándar** — pasamos `y·sin(x)` al lado izquierdo:
```
dy/dx - sin(x)·y = x·e^(-cos(x))
                 ↓
P(x) = -sin(x)        Q(x) = x·e^(-cos(x))
```

**[2] Factor integrante:**
```
μ(x) = e^(∫ -sin(x) dx) = e^(cos(x))
```
(porque `∫ -sin(x) dx = cos(x)`, ya que `d/dx[cos(x)] = -sin(x)`)

**[3] Multiplicar la EDO por μ:**
```
e^(cos(x)) · dy/dx − sin(x)·e^(cos(x)) · y = e^(cos(x)) · x · e^(-cos(x))
```

El lado derecho se simplifica:
```
e^(cos(x)) · e^(-cos(x)) = e^0 = 1
```

Entonces:
```
d/dx [ e^(cos(x)) · y ] = x
```

**[4] Integrar:**
```
e^(cos(x)) · y = x²/2 + C
```

Despejar:
```
y(x) = (x²/2 + C) · e^(-cos(x))         ← solución general
```

**[5] Aplicar y(0) = 1:**
```
y(0) = (0 + C) · e^(-cos(0))
     = C · e^(-1)
     = C/e
     = 1
→ C = e
```

**Solución particular:**
```
y(x) = (x²/2 + e) · e^(-cos(x))
```

---

## 6. Verificación (siempre conviene)

Después de resolver una EDO, verificá:

1. **Derivá tu solución** y sustituila en la EDO original. Tiene que dar la igualdad.
2. **Aplicá la CI** a tu solución particular. Tiene que dar el valor que pidieron.

Para el ejemplo del simulacro:
- `y(0) = (0 + e)·e^(-1) = e·(1/e) = 1` ✓

---

## 7. Próximo: aproximación numérica (Euler y RK4)

El simulacro pide:
- **a)** Resolver analíticamente + aproximar con **Euler** (paso h = π/4) → comparar.
- **b)** Aproximar con **Runge-Kutta 4** (más preciso) → comparar con Euler.

Estos métodos son **mucho más mecánicos** que la parte analítica. Solo aplicás fórmulas iteración por iteración.

```
Euler:   y_{i+1} = y_i + h · f(x_i, y_i)

RK4:     k1 = f(x_i, y_i)
         k2 = f(x_i + h/2, y_i + h·k1/2)
         k3 = f(x_i + h/2, y_i + h·k2/2)
         k4 = f(x_i + h, y_i + h·k3)
         y_{i+1} = y_i + (h/6)·(k1 + 2k2 + 2k3 + k4)
```

(La app ya genera las tablas. Pedírmelo cuando quieras estudiar este tema.)

---

## 8. Mapa mental rápido

```
EDO recibida
     │
     ▼
¿El lado derecho tiene solo x (no y)?
     │
     ├── SÍ  →  integrar directo: y = ∫f(x)dx + C
     │
     └── NO  →  ¿es separable? (producto g(x)·h(y))
                 │
                 ├── SÍ →  separación de variables
                 │         (dy/h(y) = g(x)dx, integrar ambos lados)
                 │
                 └── NO →  ¿es lineal? (dy/dx + P(x)y = Q(x))
                            │
                            ├── SÍ →  factor integrante
                            │         (μ = e^(∫P dx), multiplicar, integrar, despejar)
                            │
                            └── NO →  (más complejo, no lo cubrimos)
```

---

## 9. Glosario rápido

| Término | Significado |
|---|---|
| EDO | Ecuación diferencial ordinaria |
| Solución general | Familia con `+ C` (sin condición inicial aplicada) |
| Solución particular | Una función específica (con C ya despejado) |
| Condición inicial (CI) | Dato del tipo `y(x₀) = y₀` |
| Problema de Cauchy | EDO + CI |
| Forma estándar | `dy/dx + P(x)·y = Q(x)` |
| Factor integrante | `μ(x) = e^(∫P dx)` |
| Lineal | `y` aparece a la 1ra potencia |
| Separable | El lado derecho se factoriza como `g(x)·h(y)` |

---

## 10. Recursos

- **Simulador del proyecto** (`http://localhost:5000`) → módulo "Punto 5 · EDO Euler+RK4". Te muestra el desarrollo paso a paso con factor integrante (igual que arriba), más las tablas de Euler y RK4.
- **Calculadora analítica** (`Alt+C`) → para derivar/integrar cosas sueltas con paso a paso.

---

*Documento generado el 2026-04-26 después de la primera clase de EDOs.*
