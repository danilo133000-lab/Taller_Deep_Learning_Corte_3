# V4.1: evaluación robusta y abstención

Extensión aditiva de V4.0; requiere V1–V4 instaladas. Python estándar y NumPy.

- Usa exclusivamente train y validation originales de V4 para entrenar y seleccionar configuraciones. El test V4 queda como antecedente; no se usa para elegir. Prueba nueva (78 entradas etiquetadas y 26 casos para rechazo); calibración nueva (55 etiquetadas y 19 casos para rechazo, algunos son sondeos ya conocidos). Datos manuales, sintéticos/controlados; no corpus real ni prueba representativa de producción. No garantiza independencia de familias léxicas ni etiquetas únicas en máscaras sin contexto.
- Se entrenan 11 configuraciones x 3 semillas; predicción por promedio de probabilidades de tres MLP (ensemble). Se incluye la configuración V4 seleccionada como referencia, también con ensemble. Las métricas no son directamente comparables a los promedios de accuracies de V4: cambian el test y la agregación. Los n-gramas de caracteres 2–4 complementan one-hot; no introducen significado externo ni contexto. El texto usa TF-IDF con bigramas y dos variantes de hiperparámetros.
- Selección según F1 macro, accuracy y pérdida en validation; calibración posterior con un conjunto separado, buscando cobertura máxima con al menos cuatro aceptaciones, precisión selectiva empírica >=90% y ningún negativo aceptado. Si no hay combinación viable, abstención total. Señales: puntuación softmax, margen top1–top2, similitud coseno al train y cobertura de palabras no funcionales (esta última solo para textos). Los umbrales no garantizan seguridad; evaluar también cobertura y falsos aceptados. La referencia fixed_065 usa solo puntuación, no reproduce exactamente el filtro de V4. El top3 para tres clases es trivial; solo resulta informativo para cinco vocales.
- No existe semántica intrínseca suficiente en grafías aisladas; para resolver ambigüedad se requiere contexto adicional. Las etiquetas de vocales corresponden a la palabra objetivo elegida, no necesariamente a la única reconstrucción válida. No usar las predicciones de baja calidad como respuestas confiables. Si se mejora con conocimiento de estos resultados, reservar otro test nuevo.

## Ejecución
```bash
cd ~/ai-lab
source .venv/bin/activate
set -o pipefail
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v 2>&1 | tee evidence/17_numpy_v41_tests.txt
OPENBLAS_NUM_THREADS=1 python -m tasks.robust_evaluation 2>&1 | tee evidence/18_numpy_v41_training.txt
```
Resultados: `results/robust_v41/summary.json`, tres CSV de predicciones, 33 historiales CSV. No sobrescribe resultados V4. No guarda pesos aún: V5.
