# V4 — evaluación exigente y optimización (Python + NumPy)

## Instalación y ejecución

El ZIP es un complemento: requiere las V1, V2 y V3 instaladas. No reemplaza sus archivos.
Desde `~/ai-lab`, activar `.venv` y ejecutar:

```bash
python -m zipfile -e etapa2_numpy_v4.zip .
set -o pipefail
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v 2>&1 | tee evidence/15_numpy_v4_tests.txt
OPENBLAS_NUM_THREADS=1 python -m tasks.advanced_evaluation 2>&1 | tee evidence/16_numpy_v4_training.txt
```

No requiere GPU ni Ollama. `--task text`, `--task semantic`, `--task completion` permiten ejecutar un dominio; `--out` permite elegir otra carpeta y no sobrescribir resultados. El modo por defecto evalúa los tres. 25 pruebas acumuladas (14 antiguas + 11 nuevas).

## Datos y protocolo

Tres CSV curados para este ejercicio, no corpus externo representativo. Las frases de soporte son sintéticas; las palabras son vocablos seleccionados manualmente. No se usan registros de clientes. Los conjuntos están fijos, balanceados por clase, sin entradas exactas repetidas. Las palabras codificadas y máscaras tampoco colisionan entre particiones. Puede existir parecido ortográfico o temático; no se garantiza independencia por familia lingüística. La etiqueta de compleción es la vocal de la palabra de origen, no la única respuesta lingüísticamente válida. Las sondas de ambigüedad son cualitativas, no un test adicional; algunas palabras (ratón, mango) ya aparecen en entrenamiento.

| Tarea | Train | Validación | Test | Clases |
|---|---:|---:|---:|---|
| Textos de soporte | 72 | 24 | 36 | hardware, software, redes |
| Palabras semánticas | 90 | 30 | 36 | animales, alimentos, herramientas |
| Compleción interna | 100 | 40 | 50 | a, e, i, o, u |

Se reutiliza el MLP V1, con SGD de referencia, mini-batches, Adam con corrección de sesgo, L2 sobre pesos, clipping por norma global, parada anticipada con restauración de los mejores pesos. Todas las configuraciones conservan los pesos de menor pérdida de validación, incluso cuando no usan parada anticipada. Las comparaciones SGD/Adam también cambian la tasa de aprendizaje (0.1 vs 0.003); no atribuir todos los cambios al optimizador. TF-IDF con bigramas modifica dos aspectos a la vez. La configuración adicional de 64 neuronas permite evaluar capacidad. El vocabulario se ajusta exclusivamente a train. La representación de palabras es one-hot posicional (21 x 35, 735 entradas); la máscara de compleción se centra en la ventana.

Se realizan 57 entrenamientos: (7+6+6) configuraciones x 3 semillas (42,17,73). Máximo 160 épocas cada uno. Selección por F1 macro media en validación, luego accuracy media y menor pérdida. Solo se evalúan en test el ganador y la referencia SGD predefinida; no se selecciona por test. Los baselines son clase mayoritaria y vecino más cercano por coseno sobre las características seleccionadas. Se reportan media y desviación estándar poblacional de tres semillas, no intervalos de confianza ni tres conjuntos de prueba independientes.

La abstención usa un umbral fijo de 0.65 sobre la salida Softmax, no calibrada. Vectores de texto totalmente desconocidos también se rechazan. Se mide cobertura y exactitud entre aceptados, dejando `null` cuando no hay aceptados. El mecanismo puede aceptar casos fuera de dominio y rechazar casos correctos: no es un detector fiable de OOD. No usar para decisiones reales sin validación adicional. No se ha realizado fine-tuning de Qwen o DeepSeek: esta es la referencia neuronal NumPy.

## Artefactos

`results/advanced_v4/`: 57 historias CSV con loss de train, validación y objetivo regularizado, tres métricas JSON completas con hashes SHA256 de los datasets, tres CSV de predicciones del ganador (todas las semillas) y `summary.json`. Se guardan métricas, no pesos persistentes; eso corresponde a V5. Si se repite una ejecución, guardar en otro directorio para conservar evidencias.

## Interpretación

En esta ejecución de referencia, la clasificación de texto mejoró frente a SGD. La clasificación semántica por grafía es débil y no supera al vecino más cercano; la predicción de vocales internas tiene ambigüedad y la configuración elegida por validación rindió peor que SGD en test. No cambiar la elección usando el test: para nuevos ajustes reservar otro conjunto de prueba. Incorporar contexto lingüístico, más datos y pruebas externas para mejorar esos dominios. El objetivo es documentar límites reales, no maximizar artificialmente accuracy. Un código matemáticamente correcto no implica que la tarea tenga información suficiente para inferir su etiqueta.
