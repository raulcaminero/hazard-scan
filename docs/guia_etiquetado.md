# Guía Formal de Etiquetado y Protocolo de Anotación
**Proyecto Hazard-Scan (Proyecto Sanborn) · Fase 1: Datos y Calibración**  
*Estándar de anotación para detección de pasivos ambientales en mapas de seguros de incendios Sanborn (1880–1922)*

---

## 1. Objetivo y Alcance

Esta guía establece el protocolo formal de anotación supervisada para construir el dataset de referencia (*Ground Truth*) utilizado en el entrenamiento y evaluación de los modelos de visión por computadora y extracción léxica de **Hazard-Scan**.

El objetivo primario es identificar y geolocalizar estructuras de almacenamiento industrial histórico (hidrocarburos, químicos y fluidos a presión) y su rotulación tipográfica asociada para alimentar estudios de evaluación ambiental de sitio (*Phase I Environmental Site Assessment - ESA / EPA Brownfields*).

---

## 2. Definición del Esquema de Clases

Se define una taxonomía de **dos clases primarias** complementarias:

| Clase | Identificador | Código de Color | Descripción Funcional |
| :--- | :--- | :---: | :--- |
| **Tanque Circular** | `tanque_circular` | `#00E5FF` (Cian) | Huella geométrica circular/cilíndrica correspondiente a una estructura de almacenamiento o contención de fluidos. |
| **Rótulo de Tanque** | `rotulo_tanque` | `#FF1744` (Rojo) | Inscripción tipográfica que califica el contenido, sustancia química, capacidad volumétrica o uso del tanque. |

---

## 3. Especificación Detallada: `tanque_circular`

### 3.1 Criterios de Inclusión
Se debe etiquetar como `tanque_circular` cualquier estructura que cumpla con:
1. **Geometría de Huella:** Proyección cilíndrica circular (círculo cerrado o arco continuo superior al 70% de la circunferencia).
2. **Tipologías admitidas:**
   - Tanques de almacenamiento de petróleo crudo y derivados (*Oil Tanks, Crude Tanks*).
   - Tanques de gasolina, bencina, nafta y queroseno.
   - Gasómetros (*Gas Holders*) de plantas municipales de gas de carbón.
   - Tanques elevados de agua o químicos sobre torres (*Elevated Water/Chemical Tanks, Standpipes*).
   - Cubas y tanques de proceso en destilerías, fábricas químicas y plantas de fundición.

### 3.2 Criterios de Exclusión (No etiquetar como tanque)
* **Números de Manzana o Lote:** Círculos que contienen exclusivamente un número de bloque (típicos en las esquinas de manzanas o intersecciones de calles).
* **Rosas de los vientos / Compás:** Indicadores de orientación norte que forman círculos decorativos.
* **Silos o Estructuras Poligonales:** Silos de grano cuadrados o rectangulares (a menos que presenten compartimentos circulares individuales explícitos).
* **Pozos ordinarios o fuentes ornamentales pequeñas:** A menos que indiquen almacenamiento a escala industrial.

### 3.3 Reglas de Delimitación (Bounding Box)
* El rectángulo delimitador debe ser **mínimo y ajustado** a los bordes exteriores del círculo del tanque (sin incluir texto adyacente ni sombras exteriores).
* **Tanques cortados por el borde de la hoja:** Si el tanque está seccionado por el margen del plano pero al menos el 50% de su contorno es visible, se etiqueta ajustando el bounding box al borde visible.
* **Tanques anidados o baterías de tanques (*Tank Farms*):** Cada tanque individual debe recibir su propio bounding box independiente, sin fusionarlos.

---

## 4. Especificación Detallada: `rotulo_tanque`

### 4.1 Criterios de Inclusión
Se etiqueta como `rotulo_tanque` cualquier bloque de texto tipográfico o caligráfico que describa:
1. **Sustancia / Contenido:** `"OIL"`, `"CRUDE"`, `"GASOLINE"`, `"NAPHTHA"`, `"KEROSENE"`, `"GAS"`, `"BENZINE"`, `"WATER"`, `"CHEMICAL"`, `"ACID"`.
2. **Capacidad / Dimensiones:** `"CAP. 50,000 GALS"`, `"10,000 BBLS"`, `"CAPACITY 25,000 GALLONS"`, `"30' DIAM."`, `"40 FT HIGH"`.
3. **Tipo Constructivo:** `"IRON TANK"`, `"STEEL TANK"`, `"WOOD TANK"`, `"STANDPIPE"`, `"ELEVATED TANK"`.

### 4.2 Reglas de Delimitación (Bounding Box)
* El bounding box debe contener la totalidad de la frase o unidad léxica descriptiva.
* Si el texto está inscrito **dentro del círculo del tanque**, se crea el bounding box del texto superpuesto al área del tanque.
* Si el texto está ubicado **al lado del tanque** (unido con una línea de referencia o flecha), se etiqueta el texto directamente, excluyendo la línea de referencia.

---

## 5. Medición de Tiempos y Calibración (Métricas NIW)

Conforme a los requerimientos de evidencia cuantitativa del proyecto:
1. **Cronometraje por caja:** El anotador debe registrar el tiempo invertido en etiquetar cada recorte de 512x512 px.
2. **Métrica objetivo:** Determinar el tiempo promedio por anotación manual ($t_{\text{manual}}$ en segundos/caja).
3. **Cálculo de retorno de inversión de la automatización:**
   $$\text{Ahorro de Tiempo} = \frac{T_{\text{manual total}} - T_{\text{inferencia}}}{T_{\text{manual total}}} \times 100\%$$
   *(Este indicador se incluirá en el reporte final del preprint para demostrar el valor económico y operativo frente a la revisión manual exhaustiva).*

---

## 6. Formato de Salida y Exportación

Las anotaciones se gestionarán en formato estándar **YOLO v8/v11** y **COCO JSON**:
* **Formato YOLO:** Archivos `.txt` por recorte con coordenadas normalizadas:
  `<class_id> <x_center> <y_center> <width> <height>`
  * `0`: `tanque_circular`
  * `1`: `rotulo_tanque`
