# V5 — Persistencia e inferencia sin reentrenamiento

Extensión aditiva, requiere V1–V4.1. Solo Python estándar y NumPy. No modifica código ni resultados anteriores. Esta fase todavía no usa Qwen/DeepSeek; tampoco es el agente autónomo del punto 6.

## Modelos
- `text`: ensemble TF-IDF bigramas, configuración `tfidf_small_l2` seleccionada en V4.1, umbrales recalibrados exclusivamente en el conjunto de calibración anterior.
- `verbs`: MLP V3 para terminaciones de infinitivos ar/er/ir.
- `suffix`: MLP V3 para completar n/d/e al final de la palabra (entrada debe tener exactamente una máscara final `?`).
- `semantic`, `vowels`: ensembles de referencia de V4.1. Se preservan como experimentos con abstención obligatoria; sus candidatos y probabilidades son diagnósticos, no respuestas autorizadas.

V3 es piloto sin calibración: no garantiza generalización ni validez lingüística para entradas arbitrarias. No presentar sus puntuaciones como certeza. V4.1 conserva limitaciones de rechazo. Los conjuntos de prueba utilizados en V5 ya eran conocidos: se utilizan para comprobar paridad, no para medir generalización nueva. Los pesos de V1–V4.1 no fueron guardados, así que prepare vuelve a entrenar las configuraciones elegidas una sola vez. No ajusta Qwen ni DeepSeek.

## Artefactos
Cada modelo se guarda en `artifacts/models_v5/<id>/`: `weights.npz` (pesos, sesgos, IDF y matriz de referencia de entrenamiento si aplica); `metadata.json` (arquitectura, etiquetas, vocabulario, alfabeto, parámetros, política, léxico y huellas de datasets); `manifest.json` (SHA-256 de los otros dos archivos). La matriz y el léxico guardados permiten reproducir el rechazo sin consultar los CSV. La carga valida integridad, formas, valores finitos, etiquetas, tipos de preprocesador; `np.load` usa `allow_pickle=False`. Es un formato para artefactos propios y confiables, no un sandbox de código ni una firma criptográfica autenticada. La carga instancia la estructura MLP y restaura todos los parámetros, sin optimizador, entrenamiento, fit de vectorizador ni acceso a Ollama. No guarda estados de optimizador porque se destina a inferencia, no reanudación del entrenamiento. No sobrescribe modelos existentes; si se desea un experimento nuevo usar otro `--root` y `--out`.

## Ejecución
```bash
cd ~/ai-lab
source .venv/bin/activate
set -o pipefail
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v 2>&1 | tee evidence/19_numpy_v5_tests.txt
OPENBLAS_NUM_THREADS=1 python -m tasks.persistence_demo prepare 2>&1 | tee evidence/20_numpy_v5_prepare.txt
OPENBLAS_NUM_THREADS=1 python -m tasks.persistence_demo demo 2>&1 | tee evidence/21_numpy_v5_inference.txt
OPENBLAS_NUM_THREADS=1 python -m tasks.persistence_demo predict text 'El DHCP no asigna una dirección IP'
OPENBLAS_NUM_THREADS=1 python -m tasks.persistence_demo predict verbs 'caminar' 'comer' 'escribir'
OPENBLAS_NUM_THREADS=1 python -m tasks.persistence_demo predict suffix 'colecció?' 'realida?' 'felizment?'
```
`prepare` solo una vez; `demo` y `predict` pueden repetirse después de reiniciar. Para una nueva preparación: `python -m tasks.persistence_demo --root artifacts/models_v5_new --out results/persistence_v5_new prepare` (opciones globales antes del subcomando).

`results/persistence_v5/parity.json` registra diferencias de probabilidades, decisiones, tiempos, tamaños, procedencia y accuracy crudo de regresión. `demo.json` registra inferencias en otro proceso. Son tiempos de pared observados, no benchmark riguroso de rendimiento. Los tests usan directorios temporales y no alteran modelos reales. No se incluye ningún peso en el ZIP: se crea en la VM.
