# Taller_Deep_Learning_Corte_3

## Taller final de Deep Learning

Proyecto académico orientado a la generación, entrenamiento,
evaluación y reutilización de redes neuronales mediante
Python estándar y NumPy.

### Objetivos

1. Configurar una infraestructura Linux de recursos limitados.
2. Desplegar Qwen 2.5 Coder 1.5B y DeepSeek Coder 1.3B.
3. Construir un dataset mediante Knowledge Distillation.
4. Realizar fine-tuning de los modelos estudiantes.
5. Evaluar las soluciones mediante pass@k.
6. Implementar un agente autónomo con reutilización de pesos.
7. Integrar un servidor neuronal mediante MCP.
8. Comparar calidad, rendimiento y consumo de recursos.

### Implementaciones neuronales

| Versión | Funcionalidad |
|---|---|
| V1 | MLP, forward y retropropagación manual |
| V2 | Clasificación de textos con BoW y TF-IDF |
| V3 | Clasificación e inferencia de palabras codificadas |
| V4 | Arquitecturas, optimizadores y evaluación avanzada |
| V4.1 | Robustez y mecanismos de abstención |
| V5 | Persistencia y recuperación de pesos |
| V6 | Evaluación automática de código neuronal |

### Tecnologías

- Python 3.12
- NumPy
- Ubuntu Server
- Ollama
- Bubblewrap
- Model Context Protocol (MCP)
- Git y GitHub

### Restricciones

Las operaciones de las redes neuronales generadas se
implementan exclusivamente mediante Python estándar y NumPy.

### Estado del proyecto

Proyecto en desarrollo. Los componentes y las evidencias
experimentales se incorporan progresivamente.

---

## Información académica

**Universidad CESMAG**

**Asignatura:** Deep Learning – Electiva Disciplinar III

**Docente:** Héctor Mora

### Integrantes

- David Alejandro Getial Rosero
- Jhelen Xilena Quintas
- Henry Danilo Jurado
- Stefhania Ortega

## Documentación y recursos

- [Informe técnico del proyecto](docs/Informe_Tecnico_CESMAG_Deep_Learning_2026.pdf)
- [Notebook de Kaggle – Tune Qwen](https://www.kaggle.com/code/jhelenquintas/tune-qwen)

## Resultados experimentales

| Indicador | Resultado |
|---|---:|
| Candidatos docentes generados | 47 |
| Soluciones docentes aprobadas | 43 |
| Ejemplos de entrenamiento | 34 |
| Ejemplos de validación | 9 |
| Pruebas funcionales aprobadas de destilación | 92/94 |
| Generaciones evaluadas de los modelos originales | 80 |
| Aceleración con caché de textos | 279.85x |
| Aceleración con caché de secuencias | 119.97x |

Las aceleraciones corresponden a redes de referencia,
con tres repeticiones y consultas idénticas.

Los resultados corresponden a escenarios experimentales
controlados y no constituyen una garantía de generalización.

