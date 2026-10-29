# Interfaz web del agente

Interfaz React para conversar con el grafo LangGraph, adjuntar una imagen,
consultar el estado de conexión y configurar el workspace de imágenes.

## Requisitos

- Node.js 18 o superior y npm.
- El servidor LangGraph iniciado desde la raíz del proyecto:

  ```powershell
  uv run langgraph dev --no-browser
  ```

## Instalación y ejecución

Desde esta carpeta:

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

Abre la dirección que muestra Vite, normalmente `http://127.0.0.1:5173`.

La URL del API y el identificador del asistente también se pueden editar desde
el botón de configuración de la interfaz. El workspace es una ruta local del
equipo donde se ejecuta LangGraph; para enviar una imagen desde el navegador,
usa el botón para adjuntarla en el chat.

## Uso

- Escribe una solicitud o selecciona uno de los ejemplos sugeridos.
- Adjunta una imagen opcional. Se envía al agente codificada en base64.
- Configura el workspace si vas a utilizar herramientas que leen imágenes
  desde una carpeta del servidor.
- Inicia una conversación nueva para limpiar el hilo actual.

La interfaz conserva el hilo durante la sesión del navegador y envía cada
mensaje al endpoint `threads/{thread_id}/runs/wait` de LangGraph.
