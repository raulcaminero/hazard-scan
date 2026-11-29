# Configuración de Label Studio para Anotación de Hazard-Scan

Esta guía describe cómo iniciar la interfaz gráfica de anotación de **Label Studio** de forma 100% local en tu computadora para etiquetar el dataset de calibración.

---

## 1. Instalación y Ejecución

Dentro de la carpeta del proyecto con el entorno virtual activado:

```bash
# 1. Instalar Label Studio (si aún no está instalado)
pip install label-studio

# 2. Iniciar el servidor local de Label Studio
label-studio start
```

Se abrirá automáticamente tu navegador en `http://localhost:8080`.

---

## 2. Configuración del Proyecto en 3 Pasos

1. **Crear Proyecto:**
   - Haz clic en **Create Project**.
   - Nombre: `Hazard-Scan Calibration`.
2. **Importar Plantilla de Etiquetas:**
   - En la pestaña **Labeling Setup**, selecciona **Custom template**.
   - Pega el contenido del archivo `data/annotations/label_studio_config.xml`.
   - Verás los botones con sus atajos de teclado:
     - Tecla `1`: `tanque_circular` (#00E5FF)
     - Tecla `2`: `rotulo_tanque` (#FF1744)
3. **Cargar los Recortes (*Data Import*):**
   - Ve a la pestaña **Data Import**.
   - Arrastra las imágenes desde la carpeta local:  
     `data/annotations/raw_crops/`
   - O bien sube el archivo de manifiesto `data/annotations/calibration_dataset_manifest.csv`.

---

## 3. Protocolo de Anotación y Cronometraje

* Conforme a la [Guía de Etiquetado](guia_etiquetado.md), cronometra el tiempo que toma etiquetar un lote de 20 recortes para calcular la media de segundos por caja ($t_{\text{manual}}$).
* Al finalizar, exporta las etiquetas desde el menú superior:  
  **Export -> YOLO** (o **COCO JSON**).
