# Proyecto Sanborn

**Detección y Mapeo de Peligros Industriales Heredados (1880–1922)**

Este repositorio contiene la investigación, herramientas y modelos para la detección y geolocalización automatizada de riesgos industriales históricos (tanques de almacenamiento de hidrocarburos, químicos, gasómetros y usos afines) a partir de los mapas de seguros contra incendios de la Sanborn Map Company (1880–1922), conservados en la Biblioteca del Congreso de EE.UU. (Library of Congress - LoC).

## Objetivos del Proyecto

1. **Fase 0 (Spike de Legibilidad):** Verificación de legibilidad tipográfica (OCR) y detección de geometrías circulares (Hough Circles) en recortes de mapas de resolución estándar y alta (IIIF).
2. **Fase 1 (Dataset y Anotación):** Selección de ciudad industrial histórica con 2–3 ediciones temporales y anotación de recortes calibrados.
3. **Fase 2 (Baselines):**
   - Baseline A: Transformada Circular de Hough + Filtro heurístico.
   - Baseline B: Pipeline OCR con extracción léxica de palabras clave.
   - Baseline C: Detector de objetos de aprendizaje profundo ajustado (YOLO / Vision Transformers).
4. **Fase 3 (Evaluación & Métricas):** Comparativa rigurosa (Precisión, Recall, F1-Score, AP) en conjuntos de prueba no vistos.

## Estructura del Repositorio

```
sanborn/
├── data/
│   ├── samples/       # Muestras representativas para pruebas y calibración
│   └── annotations/   # Guías de etiquetado y etiquetas
├── docs/              # Documentos de diseño, decisiones y notas de spike
├── src/               # Código fuente del pipeline de detección y OCR
├── tests/             # Pruebas unitarias y de integración
├── requirements.txt   # Dependencias del proyecto
└── README.md
```

## Primeros Pasos

Consulte la documentación en `docs/` para detalles metodológicos y bitácora de experimentos.
