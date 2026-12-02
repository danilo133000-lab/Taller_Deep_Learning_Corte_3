# Punto 6: revisión 02

No reemplaza cache01, V6, el corpus docente ni los benchmarks. Python estándar y NumPy; conserva Bubblewrap para toda ejecución candidata en CLI. No instalar frameworks. Requiere cache01 y sus dependencias ya instaladas.

## Consola de solo lectura

Desde ~/ai-lab con .venv activo:

```
OPENBLAS_NUM_THREADS=1 python -m agents.cache02.console --kind text
OPENBLAS_NUM_THREADS=1 python -m agents.cache02.console --kind encoded
```

Usa los jobs de referencia anteriores y artifacts/agent_reference01 por defecto. Introducir texto o lista JSON de enteros como [10,7,1]. salir termina. --query permite una consulta no interactiva. Si no existe la caché correcta, falla sin entrenar ni llamar a Ollama. Se comprueban hashes antes de cargar; no son firmas autenticadas. Se carga una vez en memoria, sin ejecutar candidato. Para otra caché se puede indicar --job, --root, --version y --model repetido, en el mismo orden de la generación original. La interfaz no interpreta requerimientos libres ni crea nuevas tareas.

## Medición emparejada

```
OPENBLAS_NUM_THREADS=1 python -m agents.cache02.measure --kind text --repeats 3
OPENBLAS_NUM_THREADS=1 python -m agents.cache02.measure --kind encoded --repeats 3
```

Cada pareja usa una caché temporal nueva y las mismas consultas; verifica identidad de predicciones y cero entrenamiento/generación en hit. No altera la caché anterior. Mide mediana del tiempo total de cada modo y razón de medianas; incluye validación doble del código de referencia, no latencia de Ollama. No mide arranque de Python ni RAM. Los tiempos dependen del equipo.

## Generación revisión 02 (opcional, cuando estén los modelos ajustados)

```
OPENBLAS_NUM_THREADS=1 python -m agents.cache02.run --model TAG_QWEN --model TAG_DEEPSEEK --job agents/cache01/demo_text.json --queries agents/cache01/queries_text.json --root artifacts/agent_generated02
```

Sustituir tags por nombres reales instalados. No volver a ejecutar modelos originales por obligación. Se explicita spec["seed"] y el contrato matricial. Se guardan solicitud, metadatos del modelo, respuesta completa, código extraído cuando exista, diagnóstico AST complementario y resultado por intento bajo results/agents/cache02. Son archivos locales, no ejecutar candidate.py directamente. El directorio identity.json incluye job y datos locales; no compartir si contienen información sensible. El evaluador V6 permanece intacto y el diagnóstico no relaja su política. No promete que los LLM generen código válido. La caché tiene clave nueva por versión y prompt; no sustituye las cachés antiguas. Sin candidato válido, no guarda pesos ni usa referencia de forma silenciosa. El contrato de pesos es distinto del contrato de destilación previo; necesita evaluación/adaptación específica. training_attempts cuenta candidatos remitidos a validación, incluso si el análisis estático los rechaza. No significa entrenamientos exitosos.

## Pruebas

```
OPENBLAS_NUM_THREADS=1 python -m unittest agents.cache02.test_revision -v
```

Ocho pruebas locales: código de referencia confiable y simulación de API para los casos fallidos/truncados; no se probaron Ollama real ni Bubblewrap en el entorno de creación. En CLI no existe opción de ejecución no aislada para entrenamiento. La seguridad del aislamiento requiere VM sin secretos ni carpetas compartidas. La política de abstención sigue fija, no calibrada. No se garantiza generalización. La selección por candidato no equivale a seleccionar el mejor LLM estadísticamente mediante pass@k.
