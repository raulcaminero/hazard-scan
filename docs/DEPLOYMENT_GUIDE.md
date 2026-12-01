# Guía de Despliegue en la Nube (Ready-to-Deploy)

El repositorio **Hazard-Scan v2.0** queda completamente preparado para desplegarse en vivo cuando tú lo decidas. **Ningún despliegue se activa automáticamente al hacer `git push`**; tú controlas exactamente el momento de encender cada servicio.

---

## Opción 1: GitHub Pages (Visor GIS de 3 Regiones + Preprint PDF/HTML — Gratis)

Publica el portal estático (`site/index.html`), el **Visor GIS Interactivo (PA · TX · CA · 97 activos)** y el **Preprint Académico v2.0 (HTML y PDF)** en:
`https://raulcaminero.github.io/hazard-scan/`

### Pasos cuando quieras activarlo:
1. Abre tu repositorio en GitHub: [github.com/raulcaminero/hazard-scan](https://github.com/raulcaminero/hazard-scan).
2. Ve a **Settings → Pages**.
3. En **Build and deployment → Source**, selecciona **GitHub Actions**.
4. Ve a la pestaña **Actions** → selecciona el workflow **`Deploy Static Showcase to GitHub Pages (Manual Trigger)`**.
5. Haz clic en **Run workflow → Run workflow** (rama `main`).
6. En ~45 segundos tendrás tu enlace público en vivo.

---

## Opción 2: Render.com (App Web Flask + Escáner IA en Vivo con Docker)

El archivo [`render.yaml`](../render.yaml) ya configura el servidor WSGI de producción (**Gunicorn** + **Docker** + probe `/api/health`).

### Pasos cuando quieras activarlo:
1. Inicia sesión en [dashboard.render.com](https://dashboard.render.com/).
2. Haz clic en **New + → Blueprint**.
3. Conecta el repositorio `raulcaminero/hazard-scan`.
4. Render detectará `render.yaml` automáticamente y creará el servicio `hazard-scan-web` (plan gratuito, `autoDeploy: false`).
5. Haz clic en **Apply** y luego **Manual Deploy** cuando quieras encenderlo.

---

## Opción 3: Hugging Face Spaces (App Web Flask con Docker)

El `Dockerfile` ya soporta dinámicamente la variable `PORT` y expone el puerto **`7860`** requerido por Hugging Face Spaces.

### Pasos cuando quieras activarlo:
1. Crea un nuevo Space en [huggingface.co/new-space](https://huggingface.co/new-space) eligiendo **SDK: Docker (Blank)**.
2. En el `README.md` del Space agrega el encabezado YAML:
   ```yaml
   ---
   title: Hazard-Scan
   emoji: 🗺️
   colorFrom: blue
   colorTo: red
   sdk: docker
   app_port: 7860
   ---
   ```
3. Configura la variable de entorno `PORT=7860` en **Settings → Variables** del Space y vincula o sube el repositorio.

---

## Verificación Local con Docker (Sin Internet / Privado)

Si prefieres probar el contenedor de producción localmente antes de publicarlo:

```bash
docker compose up --build -d
# Verificar salud del servidor WSGI Gunicorn:
curl http://localhost:5000/api/health
# Abrir en navegador: http://localhost:5000
docker compose down
```
