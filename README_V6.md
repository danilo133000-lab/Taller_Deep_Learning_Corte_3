# V6.0 — Evaluador preliminar para código NumPy generado

Esta versión añade archivos, no cambia V1–V5. No es el dataset de destilación ni el benchmark final pass@k. Los cinco casos públicos son pruebas de humo, pequeños y sencillos; los dos de palabras reutilizan el piloto V3. No usarlos como evaluación final de generalización. Para el benchmark definitivo, reservar requerimientos y ejemplos nuevos, separados de los usados para ajuste y calibración. No considerar el 75% de este piloto como criterio universal.

## Contrato
El candidato es un archivo Python autónomo sin Markdown, con `solve(train, labels, test, spec)`. `train` y `test` son listas de textos o listas de secuencias de índices enteros; `labels` son los índices de las clases de entrenamiento. `spec` contiene `kind` (`text`/`encoded`), `representation` (`incidence`, `bow`, `tfidf`, `onehot`), `classes`, `seed` y, para secuencias, `alphabet_size`. No hay etiquetas de prueba en la entrada al candidato. Debe ajustar el vectorizador solo sobre entrenamiento, usar NumPy para la red y retropropagación manual, respetar la representación, semilla y número de clases. Devuelve un dict con `train_proba` (N_train, K), `test_proba` (N_test, K), `loss_history` (pérdida cross-entropy inicial y tras cada actualización, incluyendo pérdida final coherente con train_proba). Las probabilidades deben ser finitas, no negativas y sumar uno por fila. Se permite numpy, re, math y collections. El ejemplo autónomo `benchmark/reference_v6.py` implementa las cuatro representaciones y una MLP de una capa oculta.

## Ejecución
Desde ai-lab, con .venv activo:

```
set -o pipefail
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v 2>&1 | tee evidence/22_numpy_v6_tests.txt
OPENBLAS_NUM_THREADS=1 python -m benchmark.evaluator_v6 --demo 2>&1 | tee evidence/23_numpy_v6_demo.txt
cat results/validator_v6/demo.json
```

Resultado esperado: 54 pruebas acumuladas; 5/5 casos de referencia. `--demo` ejecuta exclusivamente el ejemplo incluido, conocido y revisado. No ejecuta Ollama. La pérdida final se recalcula externamente, se verifica accuracy de entrenamiento y prueba >= 0.75, y se repite la ejecución con la misma semilla para verificar reproducibilidad. La pérdida no necesita disminuir en cada paso individual, solo entre inicio y final. No se verifica automáticamente toda la derivación de gradientes ni se prueba que el candidato realmente entrenó o que usó exactamente la representación pedida; el filtro AST no demuestra ausencia de trampas, por lo que se necesita revisión y pruebas adicionales antes de la destilación/benchmark final.

## Candidatos externos
`python -m benchmark.evaluator_v6 --candidate archivo.py --static-only` analiza sintaxis/importaciones/contrato sin ejecutar código. El modo dinámico para candidatos externos exige bubblewrap (`bwrap`) y no permite fallback no aislado. El comando `--candidate archivo.py --case sentiment_binary` intenta usar namespaces aislados, sin red, montajes de sistema y entorno Python de solo lectura, y límites de tiempo, memoria y tamaño de salida. No expone la carpeta del proyecto completa, ni etiquetas de prueba, ni claves de API. La ruta dinámica no se ha probado en el entorno de entrega porque no dispone de bubblewrap. En Ubuntu, si no está disponible o las restricciones de namespaces impiden su ejecución, debe fallar; no desactivar protecciones del sistema para hacerlo funcionar. No es una garantía de seguridad absoluta; para ejecutar código no confiable se debe verificar el aislamiento y usar una VM desechable sin secretos, carpetas compartidas ni red. No ejecutar directamente código de los LLM. Las pruebas unitarias verifican el rechazo cuando falta bwrap, no la efectividad de los namespaces.

## Casos
- sentiment_binary: 2 clases, incidencia.
- support_three: 3 clases, conteos BoW.
- news_four: 4 clases, TF-IDF.
- words_classification: 3 clases, secuencias V3 (one-hot).
- words_completion: 3 caracteres posibles, secuencias V3 (one-hot).

Las categorías de noticias/sentimientos son solo ejemplos sintéticos. En el punto 3 se crearán pares de requerimiento y código de maestro, con pruebas y separación por familias de tareas. Los casos de este módulo no deben confundirse con el conjunto independiente definitivo de evaluación. Para fine-tuning, preparar una respuesta de maestro completa y validada, no simplemente pasar las etiquetas de la V3 a los LLM.
