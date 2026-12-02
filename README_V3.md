# V3 — Palabras codificadas

Extensión incremental de V1 y V2. No reemplaza archivos anteriores. Python estándar y NumPy.

## Ejecución desde ai-lab (entorno .venv activo)

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v
OPENBLAS_NUM_THREADS=1 python -m tasks.encoded_words
```

Dos MLP independientes: clasificación de infinitivos regulares por terminación ar/er/ir; predicción del último carácter oculto entre n/d/e en palabras de familias ortográficas seleccionadas. No es un modelo general de lenguaje ni un decodificador criptográfico. Datos piloto de palabras reales seleccionadas manualmente, sin corpus externo. Cada tarea contiene 36 palabras de entrenamiento, 12 de validación y 12 de prueba, balanceadas. Se verifica ausencia de duplicados de las representaciones codificadas, también entre particiones. Las familias ortográficas se comparten intencionalmente; no mide generalización a familias nuevas.

Codificación: 33 letras (26 básicas, 5 vocales acentuadas, ü, ñ) y dos símbolos especiales PAD=0, MASK=1. Se conservan los últimos 10 caracteres, alineados a la derecha, con relleno al inicio. La letra objetivo se reemplaza por ? antes de vectorizar. One-hot por posición y aplanado: 10 x 35 = 350 entradas. En clasificación se usa la palabra sin máscara. Cada modelo tiene una capa oculta de 32 unidades ReLU, salida de 3 clases, cross-entropy, SGD, semilla 42 y 300 épocas. No se emplean etiquetas de entrada como características.

Archivos de salida: results/words_v3/metrics.json, history_classification.csv, history_completion.csv. Se registran etiquetas, predicciones, índices, pérdidas, accuracy, F1 macro y matriz de confusión. Las pruebas evalúan codificación, máscara, dimensiones, entradas inválidas, separación y convergencia.

Limitaciones: dataset pequeño y patrones de terminación simples, resolubles también mediante reglas. La prueba es independiente por palabra y vector, no por familia. No reutilizarla para elegir hiperparámetros; reservar ejemplos nuevos para una futura evaluación. Pesos persistentes e inferencia general quedan para V5. Las pruebas realizadas sobre los ZIP V1/V2 originales y V3 obtuvieron 14/14; en ambos dominios 12/12 aciertos en prueba piloto. Verificar nuevamente dentro de la VM.
