# Comparación punto 8 — versión 01
Desde ai-lab, con venv activo:

```
set -o pipefail
python -m unittest results_tools.comparison01.test_report -v
python -m results_tools.comparison01.report
```
Solo Python estándar. Lee manifiestos, solicitudes y resultados de frozen01 y evidence/57 y 58. No ejecuta candidatos, Ollama ni entrenamientos. Recalcula pass@k, tiempos, memoria y caché; contrasta resúmenes, hashes registrados y prompts. No autentica los archivos ni vuelve a verificar las predicciones. Las pruebas unitarias usan registros sintéticos, no mediciones de LLM. Los resultados reales se leerán en el servidor.

Los tags ajustados por defecto son marcadores `tune_qwen:latest` y `tune_deepseek:latest`. Cuando se conozcan los tags reales, usar `--tune-qwen TAG --tune-deepseek TAG`. Si hay más de una ejecución completa de un tag, especificar la carpeta de ejecución con `--qwen-run`, `--deepseek-run`, `--tune-qwen-run` o `--tune-deepseek-run`. No se elige silenciosamente la mejor corrida. Los modelos ajustados sin ejecución completa se marcan pendientes. La salida incluye CSV, JSON y Markdown en results/comparison/comparison01/FECHA. No incluye costos API ni auditoría de privacidad o fidelidad arquitectónica; se necesitan evidencias independientes. Las mediciones de caché son de código de referencia. No enviar benchmark al fine-tuning.
