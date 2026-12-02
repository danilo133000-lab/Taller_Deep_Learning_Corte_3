# Punto 6: agente y caché, piloto 01

Independiente de los benchmarks congelados. No modifica archivos anteriores ni usa sus tareas reservadas. Dependencias ya instaladas: Python, NumPy, evaluador V6, módulo benchmark.frozen01.run (cliente Ollama/extracción/monitor) y Bubblewrap. La CLI siempre aísla cualquier entrenamiento, incluso la referencia. Las pruebas locales usan una ruta interna de confianza exclusivamente para la referencia incluida; las pruebas de selección y fallos de generación utilizan mocks.

## Contrato

El archivo job declara el tipo de entrada, representación, categorías ordenadas, hiperparámetros, datos de entrenamiento y validación etiquetados. Las consultas nuevas van en otro archivo. La vectorización fija se ajusta solo al entrenamiento: incidencia, BoW o TF-IDF en texto; one-hot con padding izquierdo y truncado por la izquierda en secuencias. Se admite una arquitectura fija MLP configurable (una capa oculta ReLU y salida softmax, SGD manual). El LLM recibe solo la descripción del contrato, no datos ni etiquetas. Su código implementa solve con matrices numéricas, devuelve probabilidades de train y validation, historial de pérdidas y cuatro arrays de pesos/sesgos. No equivale al contrato completo de texto crudo del corpus de distilación; es una extensión experimental. Solo NumPy puede importarse en los candidatos. La validación comprueba dimensiones, pérdida, accuracy mínimo en train/validation, reproducibilidad y coincidencia de probabilidades con el forward confiable desde los pesos. No demuestra que todos los pasos de entrenamiento implementen SGD correctamente.

## Caché

La clave SHA-256 incluye job completo (incluye validación), arquitectura, hiperparámetros, etiquetas, orden, política fija por versión, lista ordenada de tags solicitados, modo referencia/generación, prompt y código del agente. Excluye consultas. Un cambio de tag, datos o código cambia la clave. Si una etiqueta Ollama se actualiza in situ, se conserva el modelo neuronal cacheado de esa etiqueta: el digest de origen se guarda al generar, pero no se consulta Ollama en hit. Para comparar modelos de lenguaje actualizados usar tags diferentes o raíz nueva. El cache hit solo recupera JSON y usa forward NumPy confiable; no ejecuta el código candidato. El directorio se publica tras validar todos los datos, sin sobrescribir. Las huellas detectan corrupción accidental, no son firmas autenticadas. No hay soporte concurrente, de entrenamiento incremental, ni de tareas arbitrarias de lenguaje natural.

En miss se intenta una generación por tag, secuencialmente. Selección entre candidatos aprobados: accuracy de validación mayor, pérdida final de entrenamiento menor, tiempo menor. No representa selección estadística definitiva del LLM. Sin candidato aprobado se devuelve NO_VALID_MODEL y no se guarda modelo ni se usa la referencia automáticamente. La referencia es una ruta de demostración explícita, separada por clave y raíz. Los datos de validación son pequeños y sintéticos. Abstención fija si score <0.8 o vector cero, no calibrada. No se garantiza detección general de entradas fuera de dominio.

## Ejecución

Desde ~/ai-lab, con .venv activado:

```
OPENBLAS_NUM_THREADS=1 python -m unittest agents.cache01.test_agent -v
OPENBLAS_NUM_THREADS=1 python -m agents.cache01.run --reference --job agents/cache01/demo_text.json --queries agents/cache01/queries_text.json --root artifacts/agent_reference01
OPENBLAS_NUM_THREADS=1 python -m agents.cache01.run --reference --job agents/cache01/demo_text.json --queries agents/cache01/queries_text2.json --root artifacts/agent_reference01
OPENBLAS_NUM_THREADS=1 python -m agents.cache01.run --reference --job agents/cache01/demo_encoded.json --queries agents/cache01/queries_encoded.json --root artifacts/agent_reference01
OPENBLAS_NUM_THREADS=1 python -m agents.cache01.run --model qwen2.5-coder:1.5b --model deepseek-coder:1.3b --job agents/cache01/demo_text.json --queries agents/cache01/queries_text.json --root artifacts/agent_generated01
```

Repetir el último comando solo si se guardó un modelo válido. El agente no usa el código de referencia en el modo generado. En caso de error conservar evidencia. No deshabilitar protecciones. Para ejecutar candidatos externos usar una VM desechable, sin secretos ni carpetas compartidas; Bubblewrap y AST no son una garantía absoluta. En hit no se inicia ningún proceso candidato, ni se carga el LLM. training_attempts cuenta candidatos enviados a validación (cada validación aprobada implica dos ejecuciones de entrenamiento por reproducibilidad), no cantidad de ejecuciones ni de actualizaciones.
