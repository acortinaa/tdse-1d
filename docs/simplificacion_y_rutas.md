# Simplificación del código y guía de rutas/archivos

Alcance: `src/output_paths.py`, `src/utils.py`, `src/numerical_analysis.py`,
`src/wave_packet.py` y las piezas que gestionan rutas o archivos en
`src/batch_analysis.py`, `src/config.py`, `src/plotting.py`, `src/animations.py`
y `src/main.py`.

Jerarquía de importancia usada en este documento:

1. **Nivel 1 — Eliminación:** código o módulos que no participan en el flujo y
   se pueden quitar sin cambiar la simulación.
2. **Nivel 2 — Reducción de complejidad:** cambios que mantienen la
   funcionalidad, pero acortan funciones y quitan auxiliares innecesarios.
3. **Nivel 3 — Comprensión de rutas y archivos:** documentación detallada del
   manejo de `pathlib.Path`, guardado de resultados y lectura de parámetros.

---

## 1. Nivel 1 — Elementos eliminables o fuera del flujo

### 1.1 `manim/manim_main.py` (eliminación real)

Es el único módulo Python completamente desconectado del simulador. Define la
escena `Matem` (`manim/manim_main.py:4`), una animación de la identidad de
Euler, y no es importada ni llamada desde `src/`. Requiere además el CLI de
Manim, que no está declarado entre las dependencias del trabajo.

**Acción recomendada:** si la animación de Manim no forma parte de la entrega,
borrar el directorio `manim/` completo. Si se quiere conservar como material
divulgativo, dejarlo fuera de `src/` y documentarlo como ejemplo independiente,
no como parte del flujo `python src/main.py <estudio>`.

### 1.2 `src/batch_analysis.py` (eliminable solo si no se entrega el análisis por lotes)

`batch_analysis.py` **no es llamado por `main.py`**; tiene su propio `main()`
(`src/batch_analysis.py:328`). Sin embargo, `src/run_cases.sh:80` imprime
expresamente el comando para usarlo y genera los CSV que consume. Por tanto:

- Si el lote y la figura `figures/comparacion_lote.pdf` se entregan: **no
  eliminar**.
- Si solo se entregan los estudios individuales: se puede eliminar junto con
  el último `echo` de `run_cases.sh`.

Antes de eliminarlo, corregir la duplicación de constantes:
`BASE_FIGURES_DIR` está definido en `src/output_paths.py:5` y copiado en
`src/batch_analysis.py:19`. Lo correcto es importarlo:

```python
from output_paths import BASE_FIGURES_DIR
```

### 1.3 Referencias a código inexistente en la documentación antigua

`docs/documentacion_src.org` describe módulos/funciones que ya no están en
`src/`. Se pueden eliminar esos párrafos porque inducen a error:

| Referencia antigua | Situación real |
| --- | --- |
| `integral_sympy.py` (`docs/documentacion_src.org:578-591`) | No existe; la forma cerrada ya está en `src/wave_packet.py`. |
| `utils.create_grid()` (`docs/documentacion_src.org:570-576`) | No existe; cada estudio crea `x` y `t` con `np.linspace`. |
| `plot_barrier()`, `plot_wave_packets()` | No existen en `src/plotting.py`. |
| `PATH_FIGURES` | No existe; se usa `output_paths.output_file()`. |

### 1.4 Código "muerto" dentro de módulos que sí se usan

| Elemento | Estado | Recomendación |
| --- | --- | --- |
| `run_all_studies()` (`src/studies.py:694`) | Lanza `NotImplementedError`; el resto del cuerpo está comentado. La opción `all` de la CLI (`src/main.py:55`) siempre falla. | Quitar la opción `all` del parser y de la tabla de despacho, o implementarla llamando a los seis estudios. |
| `wave_packet()` (`src/wave_packet.py:4`) | No se importa desde otros archivos, **pero sí se usa** dentro de `wave_packet_superposition()` (`src/wave_packet.py:38`). | No eliminar sin antes integrar su fórmula en la superposición (ver nivel 2). |
| `validate_save_filename()` (`src/utils.py:135`) | Solo llama a `_save_kind()`. | Se puede eliminar y validar directamente en `main.py`, pero conviene conservarlo como API pública de validación temprana. |

### 1.5 Importaciones que parecen sobrar pero no deben borrarse

- `scienceplots` en `src/plotting.py:5`: no se usa por su nombre, pero registra
  los estilos `"science"` e `"ieee"` que se aplican en
  `src/plotting.py:28`. Borrarlo rompe el estilo de las figuras. Si un linter
  lo marca como `F401`, añadir `# noqa: F401`, como ya hace
  `src/batch_analysis.py:11`.
- En los cuatro módulos solicitados **no hay imports de nombres sin usar**：
  `datetime`, `Path`, `gzip`, `pandas`, `matplotlib`, `numpy`, etc. aparecen
  todos en el código.

---

## 2. Nivel 2 — Modificaciones para reducir código y complejidad

Todas las propuestas de este apartado conservan los archivos generados, los
nombres de columnas CSV y los valores devueltos por las funciones públicas.

### 2.1 `output_paths.py`: simplificar `_sanitize_name()`

La función actual (`src/output_paths.py:11`) recorre carácter a carácter con
una bandera `previous_invalid`. Es equivalente a una expresión regular:

```python
import re

def _sanitize_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
    if not name:
        raise ValueError("El nombre del directorio no es válido.")
    return name
```

Esto mantiene el comportamiento: caracteres ASCII alfanuméricos y `_. -` se
conservan; cada grupo de caracteres no admitidos se sustituye por un solo `_`;
se recortan puntos, guiones y guiones bajos de los extremos; un nombre vacío
sigue lanzando `ValueError`.

**No recomendado:** eliminar `_RUN_DIR` y pasar la ruta explícitamente a todas
las funciones de `plotting.py` y `animations.py`. Aunque quita un global,
añade un parámetro a muchas llamadas y aumenta el código total. El estado
global está justificado aquí porque todas las figuras de una ejecución van a
la misma carpeta. Eso sí: documentar que el módulo no es seguro para ejecutar
dos estudios en paralelo en el mismo proceso.

### 2.2 `utils.py`: simplificar la detección de formato

`_save_kind()` (`src/utils.py:114`) ordena el diccionario `_SAVE_FORMATS` por
longitud en cada llamada. Se puede sustituir por una comprobación explícita
del único sufijo compuesto (`.csv.gz`):

```python
name = str(filename).lower()
suffix = ".csv.gz" if name.endswith(".csv.gz") else Path(name).suffix
try:
    return _SAVE_FORMATS[suffix]
except KeyError:
    raise ValueError(f"formato no soportado para guardar datos: {filename!r}") from None
```

Requiere `from pathlib import Path` y mantiene los cuatro formatos actuales:
`.csv`, `.csv.gz`, `.npz` y `.txt`/`.dat`/`.xyz` como `text`.

### 2.3 `utils.py`: unificar el troceado de `_save_csv()` y `_save_text()`

`_save_csv()` (`src/utils.py:172`) y `_save_text()` (`src/utils.py:216`)
repiten la misma lógica de bloques:

```python
rows_per_chunk = max(1, 250_000 // len(x))
np.repeat(t[start:end], len(x))
np.tile(x, end - start)
probability[start:end].reshape(-1)
```

Extraer un generador compartido:

```python
def _blocks(x, t, probability):
    rows_per_chunk = max(1, 250_000 // len(x))
    for start in range(0, len(t), rows_per_chunk):
        end = min(start + rows_per_chunk, len(t))
        yield (
            np.repeat(t[start:end], len(x)),
            np.tile(x, end - start),
            probability[start:end].reshape(-1),
        )
```

Después, `_save_csv()` crea el `DataFrame` con esos tres bloques y
`_save_text()` usa `np.column_stack()` con esos mismos bloques. Se eliminan
unas 15-20 líneas de lógica duplicada y un solo cambio arregla el tamaño de
bloque para ambos formatos.

### 2.4 `utils.py`: `save_results()` con tabla de writers (opcional)

La cadena `if/elif` de `src/utils.py:281-293` se puede reemplazar por un
diccionario de funciones. No reduce mucho código porque `.csv` y `.csv.gz`
comparten función con distinto valor de `compressed`, pero hace explícita la
relación extensión → escritor:

```python
writers = {
    "npz": lambda p: _save_npz(p, metadata, x, t, probability),
    "csv": lambda p: _save_csv(p, metadata, x, t, probability, False),
    "csv.gz": lambda p: _save_csv(p, metadata, x, t, probability, True),
    "text": lambda p: _save_text(p, metadata, x, t, probability),
}
writers[kind](filepath)
```

Prioridad baja: la versión actual es más legible para un trabajo docente.

### 2.5 `numerical_analysis.py`: dividir una función de 324 líneas

`numerical_analysis_cranknicolson()` (`src/numerical_analysis.py:78`) hace cinco
tareas independientes: error/normalización en el tiempo, aviso de dominio,
convergencia espacial, convergencia temporal y tres gráficos. Tiene una sola
llamada externa (`src/studies.py:141`). Propuesta manteniendo la firma y las
tres tablas devueltas:

- `_analysis_over_time(x, t, psi_numerica, psi_analitica)`: calcula el
  `DataFrame` `df_analysis` (líneas 90-110).
- `_warn_if_domain_too_small(params, positions)`: encapsula el aviso de las
  líneas 118-145; así `resolve_packet_positions()` se llama una sola vez.
- `_cn_solution(x, t, params)`: construye `psi0`, el potencial nulo y llama a
  `crank_nicolson()`; lo usan los dos bucles de convergencia.
- `_spatial_convergence(...)` y `_temporal_convergence(...)`: devuelven
  `(DataFrame, orden)`; sustituyen las líneas 147-305.
- `_save_analysis_plots(...)`: un único helper con parámetros
  `(valores, errores, titulo, etiqueta_eje_x, nombre_archivo, log)` sustituye
  los tres bloques de `plt.subplots()`/`savefig()` de las líneas 322-399.

Con esto la función pública queda como una secuencia de cinco llamadas y el
archivo baja de forma clara de ~400 líneas. `_l2_error()` y
`_convergence_order()` deben permanecer: son cortos y nombran conceptos
matemáticos concretos.

### 2.6 `wave_packet.py`: quitar la closure `_sum()`

`wave_packet_superposition()` (`src/wave_packet.py:20`) define `_sum()` dentro
y la ejecuta dos veces: en `t=0` para normalizar y en `t` para devolver. Se
puede pasar a una función auxiliar de módulo:

```python
def _unnormalized_sum(x, t, x0_positions, k0, sigma):
    psi = np.zeros_like(x, dtype=complex)
    for index, x0 in enumerate(x0_positions):
        k0_i = k0 if index % 2 == 0 else -k0
        psi += wave_packet(x, t, x0=x0, k0=k0_i, sigma=sigma) * np.exp(-1j * k0_i * x0)
    return psi
```

La función pública queda con tres operaciones: validar posiciones, calcular
`norm0` con `_unnormalized_sum(0.0)` y devolver `_unnormalized_sum(t)` dividido
por `sqrt(norm0)`. Mantiene `wave_packet()` como función separada porque es la
fórmula analítica documentada y facilita verificar el resultado.

### 2.7 `batch_analysis.py`: small clean-ups

- Importar `BASE_FIGURES_DIR` de `output_paths.py` en lugar de repetir la
  expresión `Path(__file__).resolve().parent.parent / "figures"`.
- `load_results()` (`src/batch_analysis.py:80`) usa
  `for path in map(Path, csv_paths)`. Como los argumentos de la CLI ya son
  `Path` (`type=Path` en `src/batch_analysis.py:323`), basta con
  `for path in csv_paths: path = Path(path)` para seguir admitiendo también
  cadenas.
- `plot_comparison()` guarda la figura con `output.parent.mkdir(...)` y
  `fig.savefig(...)`; si se decide centralizar todo el guardado, se podría
  usar `output_file(output)`, pero entonces una ruta absoluta elegida por el
  usuario pasaría a depender del directorio activo. **Mejor conservar el
  comportamiento actual** y documentar la diferencia (ver §3.5).

---

## 3. Nivel 3 — Comprensión del tratamiento de archivos y rutas

### 3.1 Conceptos de `pathlib.Path` usados en el proyecto

| Expresión | Significado en este código |
| --- | --- |
| `Path(__file__)` | Ruta del archivo Python que se está ejecutando. |
| `.resolve()` | Convierte a ruta absoluta y normaliza `.` y `..`. |
| `.parent.parent` | Sube dos niveles: de `src/output_paths.py` a la raíz del proyecto. |
| `/ "figures"` | Operador de unión de rutas; equivalente a `os.path.join`, pero más legible. |
| `Path(filename)` | Acepta indistintamente `str` o `Path` y lo normaliza a `Path`. |
| `.is_absolute()` | En `output_file()` decide si la ruta se respeta o se sitúa en la carpeta de la ejecución. |
| `.name` | Último componente: se usa para el `run_id` en metadatos y para `source_file` en los CSV cargados. |
| `.parent` | Carpeta contenedora; sobre ella se llama a `mkdir()`. |
| `mkdir(parents=True, exist_ok=False)` | Crea toda la cadena de carpetas y falla si ya existía: evita mezclar ejecuciones con el mismo `run_id`. |
| `mkdir(parents=True, exist_ok=True)` | Crea la carpeta solo si falta: se usa al guardar cada archivo. |
| `.exists()` | Comprueba que el directorio de entrada existe antes de buscar CSV. |
| `.rglob(pattern)` | Búsqueda recursiva; encuentra `results_*.csv` en cualquier subcarpeta de `figures/`. |
| `.suffix` / `.suffixes` | Extensión(es) del archivo; base para elegir el formato de guardado. |

### 3.2 `src/output_paths.py`: el estado de la ejecución

| Elemento | Línea actual | Qué hace |
| --- | --- | --- |
| `BASE_FIGURES_DIR` | `src/output_paths.py:5` | `Path` absoluto a `<proyecto>/figures`. |
| `_RUN_DIR` | `src/output_paths.py:8` | Variable global con la carpeta activa; `None` antes de inicializar. |
| `_sanitize_name()` | `src/output_paths.py:11` | Limpia `study` o `run_id` para usarlo como nombre de carpeta; lanza `ValueError` si queda vacío. |
| `init_run_directory()` | `src/output_paths.py:38` | Compone `DDMMYYYY_HH:MM_microsegundos_estudio` si no hay `run_id`, o usa el identificador saneado; crea la carpeta con `exist_ok=False`, la guarda en `_RUN_DIR` y la devuelve. |
| `get_run_directory()` | `src/output_paths.py:65` | Devuelve `_RUN_DIR` o lanza `RuntimeError` si no se inicializó. |
| `output_file()` | `src/output_paths.py:79` | Si el nombre es relativo, lo coloca dentro de `_RUN_DIR`; si es absoluto, lo deja como está; crea la carpeta contenedora y devuelve la `Path` lista para escribir. |

**Flujo:** `main.py` llama a `init_run_directory()` una sola vez
(`src/main.py:266-269`). Desde ese momento, `plotting.py`, `animations.py`,
`numerical_analysis.py` y `utils.py` pueden pedir rutas con `output_file()`
sin conocer el `run_id`.

**Consecuencias que conviene conocer:**

- La fecha incluye `HH:MM` con dos puntos; es válido en Linux/macOS, pero no
  en Windows. Si se quiere portabilidad, cambiar `":"` por `"-"`.
- Un `run_id` repetido provoca `FileExistsError` por el `exist_ok=False`.
- Como `_RUN_DIR` es global, dos estudios concurrentes en el mismo proceso
  competirían por la misma carpeta.
- `output_file()` crea carpetas incluso para rutas absolutas; es un efecto
  secundario intencionado.

### 3.3 `src/utils.py`: guardado de resultados y metadatos

| Función | Línea actual | Qué hace |
| --- | --- | --- |
| `print_parameters()` | `src/utils.py:10` | Recorre los `dataclass` de `params` con `fields()` y muestra una tabla pandas. No toca archivos. |
| `_flatten_parameters()` | `src/utils.py:48` | Aplana `grid`, `wave_packet`, `barrier` y `lattice` en columnas (`grid_tf`, `wave_k0`, `barrier_width`, ...). Esas columnas son las que después lee `batch_analysis.py`. |
| `_SAVE_FORMATS` | `src/utils.py:104` | Tabla extensión → formato (`csv`, `csv.gz`, `npz`, `text`). |
| `_save_kind()` | `src/utils.py:114` | Elige el formato mirando el final del nombre; comprueba `.csv.gz` antes que `.csv`; lanza `ValueError` si no coincide. |
| `validate_save_filename()` | `src/utils.py:135` | Validación temprana que hace `main.py` antes de ejecutar el estudio (`src/main.py:184`). No crea archivos. |
| `_data_arrays()` | `src/utils.py:144` | Verifica que el resultado tenga `x`, `t` y `probability`, y que `probability.shape == (len(t), len(x))`. Devuelve `None` si faltan claves. |
| `_save_csv()` | `src/utils.py:172` | Escribe metadatos + columnas `t`, `x`, `probability` por bloques de unas 250 000 celdas; usa `gzip.open` si `compressed=True`. |
| `_save_text()` | `src/utils.py:216` | Igual que el CSV, pero con cabeceras `# clave = valor` y una tabla de texto. |
| `_save_npz()` | `src/utils.py:247` | Guarda metadatos y los tres arrays en un NPZ comprimido con `np.savez_compressed`. |
| `save_results()` | `src/utils.py:264` | Orquesta todo: decide formato, valida datos, obtiene `run_id` con `get_run_directory().name`, construye metadatos, resuelve la ruta con `output_file()`, llama al escritor e imprime la ruta. Devuelve la `Path` escrita o `None`. |

Detalle importante: los metadatos incluyen `"run_id": run_dir.name`, es decir,
el **nombre de la carpeta de salida**, no un valor pasado por argumento. Así
los CSV de un lote quedan etiquetados automáticamente con el nombre elegido en
`--run-id` o con el timestamp generado.

### 3.4 `src/numerical_analysis.py` y `src/wave_packet.py`: qué generan en disco

Aunque `wave_packet.py` es puramente analítico, el módulo de análisis numérico
sí escribe figuras a través de `output_file()`. Resumen de sus funciones:

| Función | Línea | Qué hace |
| --- | --- | --- |
| `_analytical_wavefunction()` | `src/numerical_analysis.py:12` | Resuelve las posiciones de los paquetes y devuelve la solución analítica libre con `wave_packet_superposition()`. |
| `_l2_error()` | `src/numerical_analysis.py:36` | Integra `|psi_numérica - psi_referencia|^2` con `np.trapezoid()` y devuelve la norma L2. |
| `_convergence_order()` | `src/numerical_analysis.py:53` | Ajusta una recta a `log(resolución)` frente a `log(error)` y devuelve la pendiente; con menos de dos valores válidos devuelve `NaN`. |
| `numerical_analysis_cranknicolson()` | `src/numerical_analysis.py:78` | Calcula error y normalización en el tiempo, avisa si el dominio es pequeño, ejecuta los barridos de `Nx` y `Nt`, imprime tres tablas y devuelve sus DataFrames. |
| `wave_packet()` | `src/wave_packet.py:4` | Evalúa un paquete gaussiano libre con prefactor, exponente complejo y fase `exp(i(kx - k²t/2))`. |
| `_sum()` | `src/wave_packet.py:32` | Función anidada que suma los paquetes con `k0` alterno y el factor de fase `exp(-i k0_i x0)`. Se llama en `t=0` y en el `t` pedido. |
| `wave_packet_superposition()` | `src/wave_packet.py:20` | Valida que haya posiciones, normaliza la superposición con la norma en `t=0` y devuelve la solución en `t`. |

- `numerical_analysis_cranknicolson()` guarda `errorL2_t.pdf`,
  `convergenciaespacial.pdf` y `convergenciatemporal.pdf`
  (`src/numerical_analysis.py:340`, `:367`, `:394` en el archivo original;
  bloque `if PLOT_CONDITION` al final de la función).
- `wave_packet.py` no escribe archivos: solo calcula la solución analítica.
  `wave_packet()` da un paquete gaussiano libre y
  `wave_packet_superposition()` suma paquetes con `k0` alterno, calcula la
  norma en `t=0` con `np.trapezoid()` y normaliza. Por eso es la referencia
  tanto de `studies.py:85` como de `_analytical_wavefunction()`
  (`src/numerical_analysis.py:12`).

### 3.5 `src/batch_analysis.py`: lectura y escritura de rutas

| Función / constante | Línea actual | Qué hace con rutas |
| --- | --- | --- |
| `BASE_FIGURES_DIR` | `src/batch_analysis.py:19` | Duplica el `Path` de `output_paths.py:5`. |
| `DEFAULT_INPUT_DIR` y `DEFAULT_PATTERN` | `src/batch_analysis.py:23-26` | Directorio por defecto y patrón `results_*.csv`. |
| `DEFAULT_OUTPUT` | `src/batch_analysis.py:27` | `BASE_FIGURES_DIR / "comparacion_lote.pdf"`. |
| `find_result_files()` | `src/batch_analysis.py:53` | Convierte `input_dir` a `Path`, comprueba `.exists()` y devuelve `sorted(directory.rglob(pattern))`. |
| `load_results()` | `src/batch_analysis.py:80` | Lee cada CSV con pandas, valida `REQUIRED_COLUMNS` y añade `source_file = path.name`. |
| `plot_comparison()` | `src/batch_analysis.py:174` | Convierte `output` a `Path`, crea `output.parent` con `mkdir(..., exist_ok=True)`, guarda el PDF y devuelve la ruta. |
| `main()` | `src/batch_analysis.py:328` | Recibe las rutas desde la CLI (`argparse` con `type=Path`) y pasa `args.csv`, `args.input_dir` y `args.output`. |

Diferencia deliberada con `output_file()`: aquí las rutas son **absolutas o
explícitas** y no dependen del directorio activo de `output_paths.py`. Por eso
`batch_analysis.py` funciona incluso si se ejecuta después de cerrar el
proceso que generó los CSV.

### 3.6 Lectura de parámetros: `src/config.py`

`load_parameters()` (`src/config.py:112`) es la otra entrada de archivos del
programa:

1. Comprueba que la extensión sea `.xyz`, `.csv` o `.txt`.
2. Abre con `open(path, encoding="utf-8")` y lee todas las líneas.
3. Interpreta secciones `[grid]`, `[wave_packet]`, etc., y pares `clave = valor`.
4. Convierte cada valor según el tipo que ya tenía en `base` o en los valores
   por defecto, y devuelve un `Parameters` nuevo con `dataclasses.replace`.
5. Los errores se informan como `ValueError` indicando archivo y línea.

`main.py` lo usa en `src/main.py:190` cuando se pasa `--read ARCHIVO`.

### 3.7 Otros puntos de escritura

- `plotting._save_figure()` (`src/plotting.py:44`): llama a `output_file()` y
  guarda con `fig.savefig(filepath, dpi=..., bbox_inches="tight")`.
- `animations.animate_time_evolution()` (`src/animations.py:8`): elige un
  nombre según `case_name`, añade `.gif` si falta, resuelve con
  `output_file()` y guarda con `PillowWriter`.
- `main()` (`src/main.py:266-269`, `:403-417`): inicializa la carpeta, guarda
  datos si se pasó `--save-data` y genera la animación si se pasó `--animate`.

### 3.8 Mapa completo del flujo de archivos

```
python src/main.py <estudio> [--run-id ID] [--read ARCHIVO] [--save-data NOMBRE]
        |
        +-- config.load_parameters() ................ lee parámetros (si --read)
        +-- output_paths.init_run_directory() ....... crea figures/<run_id>/
        |       +-- _sanitize_name()
        |
        +-- studies.<estudio>()
        |       +-- plotting._save_figure() ......... output_file() -> PDF
        |       +-- numerical_analysis_cranknicolson() output_file() -> PDFs
        |       +-- animations.animate_time_evolution() output_file() -> GIF
        |
        +-- utils.save_results() ................... get_run_directory().name
        |       +-- _flatten_parameters() ........... metadatos CSV/NPZ/texto
        |       +-- output_file() .................. ruta final
        |       +-- _save_csv / _save_text / _save_npz
        |
        +-- python src/batch_analysis.py ............ rglob('results_*.csv')
                +-- load_results() -> DataFrame
                +-- plot_comparison() -> figures/comparacion_lote.pdf
```

---

## 4. Docstrings añadidos o reescritos

Se han dejado docstrings breves en español, centrados en qué hace la función y
qué efecto tiene sobre archivos/rutas:

- `src/output_paths.py`: `_sanitize_name()`, `init_run_directory()`,
  `get_run_directory()` y `output_file()`.
- `src/utils.py`: `_flatten_parameters()`, `_save_kind()`,
  `validate_save_filename()`, `_data_arrays()`, `_save_csv()`, `_save_text()`,
  `_save_npz()` y `save_results()`.
- `src/config.py`: `load_parameters()`.
- `src/batch_analysis.py`: `find_result_files()`, `load_results()` y
  `plot_comparison()`.
- `src/plotting.py`: `_save_figure()`.
- `src/animations.py`: `animate_time_evolution()` (se sustituye el bloque
  numpydoc largo por un resumen en español; los detalles de parámetros quedan
  recogidos en el apartado 3.7).

No se han cambiado firmas ni comportamientos: únicamente documentación y
docstrings. Las propuestas de los niveles 1 y 2 son recomendaciones para
aplicar si se decide simplificar el proyecto, no cambios ya ejecutados.
