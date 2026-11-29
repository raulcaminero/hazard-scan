# Protocolo Formal de Evaluación y Benchmarking de Modelos
**Proyecto Hazard-Scan (Proyecto Sanborn) · Fase 2: Métricas Cuantitativas**  
*Estándar de medición conforme a los criterios del plan de trabajo y evidencia NIW*

---

## 1. Objetivo

Este documento define el protocolo matemático y operativo para evaluar y comparar objetivamente el desempeño de los **tres baselines** del proyecto:
1. **Baseline 1:** Transformada Circular de Hough con filtro heurístico.
2. **Baseline 2:** Extracción léxica y semántica mediante OCR (RapidOCR).
3. **Baseline 3:** Detector de aprendizaje profundo ajustado (YOLOv11 / *Detect_MGP*).

---

## 2. Definición Matemática de Métricas

### 2.1 Intersection over Union (IoU)
La concordancia espacial entre una caja predicha ($B_p$) y una caja Ground Truth ($B_{gt}$) se calcula como:

$$\text{IoU}(B_p, B_{gt}) = \frac{\text{Área}(B_p \cap B_{gt})}{\text{Área}(B_p \cup B_{gt})}$$

* **Criterio de Acierto (True Positive):** Un par $(B_p, B_{gt})$ se clasifica como acierto si:
  $$\text{IoU}(B_p, B_{gt}) \ge 0.50 \quad \text{y} \quad \text{Clase}(B_p) = \text{Clase}(B_{gt})$$

---

### 2.2 Precisión, Recall y F1-Score
Para cada clase $c \in \{\text{tanque\_circular}, \text{rotulo\_tanque}\}$:

$$\text{Precisión}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$$

$$\text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$$

$$\text{F1-Score}_c = 2 \times \frac{\text{Precisión}_c \times \text{Recall}_c}{\text{Precisión}_c + \text{Recall}_c}$$

---

### 2.3 Average Precision (AP@50) y mAP@50
Se calcula la precisión media interpolada en 11 niveles de cobertura de recall ($r \in \{0.0, 0.1, \dots, 1.0\}$) siguiendo el estándar PASCAL VOC / COCO:

$$\text{AP}_c = \frac{1}{11} \sum_{r \in \{0.0, 0.1, \dots, 1.0\}} \max_{\tilde{r} \ge r} p(\tilde{r})$$

$$\text{mAP@50} = \frac{1}{N_{\text{clases}}} \sum_{c=1}^{N_{\text{clases}}} \text{AP}_c$$

---

## 3. Criterios de Decisión del Plan de Trabajo (Go / No-Go)

Conforme a las directrices de la Sección 5 del plan de trabajo:

| Condición | Umbral Matemático | Acción del Proyecto |
| :--- | :---: | :--- |
| **Continuar con Éxito** | $\text{F1}(\text{tanque\_circular}) \ge 0.70$ | Se valida la superioridad del modelo y se procede a la georreferenciación y preprint. |
| **Aceptable / Calibrar** | $0.50 \le \text{F1}(\text{tanque\_circular}) < 0.70$ | Re-entrenar con aumento de datos (*data augmentation*) y ajuste fino de hiperparámetros. |
| **Replantear / Abandonar** | $\text{F1}(\text{tanque\_circular}) < 0.50$ | Replantear la arquitectura tras 2 iteraciones sin convergencia. |

---

## 4. Instrucciones de Ejecución

Para contrastar las predicciones de cualquier modelo frente a las etiquetas anotadas:

```bash
python src/eval_metrics.py \
  --gt-dir data/annotations/ground_truth/labels \
  --pred-dir data/annotations/predictions/labels \
  --iou 0.50 \
  --report-out docs/benchmark_results.md
```

El script genera automáticamente la tabla de evaluación comparativa en Markdown lista para anexar al preprint y expediente de evidencia.
