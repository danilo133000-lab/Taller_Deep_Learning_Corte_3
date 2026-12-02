# V2.0 – Clasificación piloto de textos

Requiere los módulos de la V1.0, Python y NumPy. No sustituye ningún archivo de V1.

Desde la raíz del proyecto, con .venv activo:

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v
OPENBLAS_NUM_THREADS=1 python -m tasks.text_classification
```

Datos: `datasets/pilot/soporte_textos.csv`, 84 frases sintéticas escritas para esta prueba, 28 por categoría. División fija: 60 entrenamiento, 12 validación, 12 prueba. No son tickets reales. Hay vocabulario y temas similares entre conjuntos, aunque no hay duplicados exactos. No mide generalización a un dominio real. No es el dataset de destilación de LLM.

Vectorizadores: conteos BoW y TF-IDF suavizado con normalización L2; ambos aprenden vocabulario exclusivamente con entrenamiento. Palabras fuera del vocabulario se ignoran. Red MLP V1, 32 neuronas ocultas, 3 clases, SGD, lr 0.1, 300 épocas, semilla 42. Se compara en validación, priorizando F1 macro, accuracy y menor loss como desempate. Solo el seleccionado se evalúa en prueba. No hay optimización exhaustiva ni persistencia de pesos todavía.

Salidas: `results/text_v2/metrics.json`, `history_bow.csv`, `history_tfidf.csv`. Las matrices de confusión usan filas reales y columnas predichas, en orden hardware, software, redes. No modificar el conjunto de prueba para optimizar el modelo; crear un nuevo conjunto reservado para futuras evaluaciones.
