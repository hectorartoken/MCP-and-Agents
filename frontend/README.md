# Interfaz React del agente

Interfaz en español para el grafo `tesis_langgraph_agent`. Usa React, Vite y el SDK oficial `@langchain/langgraph-sdk`. No sustituye al agente ni al servidor MCP.

![Vista de la interfaz React](preview.jpg)

## Arquitectura

El navegador crea un thread y transmite cada turno mediante `client.runs.stream`. Agent Server ejecuta el mismo grafo definido en `langgraph.json`, conserva su estado y mantiene la integración con LangSmith Studio. El agente continúa llamando herramientas mediante MCP. Las rutas Starlette de `app/web_app.py` solo cargan y entregan archivos.

Las claves `OPENAI_API_KEY` y `LANGSMITH_API_KEY` permanecen en `.env` del servidor. No se copian al frontend ni a variables `VITE_*`.

## Ejecutar la interfaz con tu agente

Requisitos: Python 3.13 o superior, `uv`, Node.js 22.12 o superior y npm. Ejecuta los siguientes pasos después de integrar esta rama.

Desde la raíz del repositorio:

```bash
uv sync
cd frontend
npm ci
npm run build
cd ..
```

Conserva tu `.env` actual con las claves del modelo y de LangSmith. Para usar detección, configura los pesos que ya entrenaste:

```dotenv
YOLO_WEIGHTS_PATH=weights/best.pt
LANGSMITH_TRACING=true
```

Inicia el servidor MCP en una terminal, desde la raíz:

```bash
uv run python -m app.mcp_server
```

Inicia el Agent Server en otra terminal, también desde la raíz:

```bash
uv run langgraph dev --no-browser
```

Abre **http://127.0.0.1:2024/ui/**. No hace falta iniciar Vite para esta modalidad. LangSmith Studio sigue disponible con la URL que muestra el CLI.

Si cambias código React, vuelve a ejecutar `npm run build` dentro de `frontend`. Durante desarrollo con recarga automática puedes usar una tercera terminal:

```bash
cd frontend
npm run dev
```

Abre la URL que muestre Vite con el sufijo `/ui/` (normalmente http://localhost:5173/ui/). Vite reenvía `/agent-api` al Agent Server en `127.0.0.1:2024`. Si usas otro puerto, define `LANGGRAPH_API_URL` en la terminal antes de iniciar Vite; no se necesita CORS adicional.

## Uso

1. Adjunta una muestra y escribe una instrucción, por ejemplo: «Dime las dimensiones de esta imagen».
2. Continúa en el mismo chat: «Ahora rótala 90 grados».
3. Solicita «Detecta los parásitos Trypanosoma cruzi» para usar YOLO a través de MCP.
4. Revisa la imagen, el conteo, las confidencias y los resultados de herramientas. Descarga las detecciones en JSON o abre la imagen resultante para guardarla.
5. En **Actividad**, consulta observaciones de herramientas, tokens, llamadas al LLM y tiempo del turno medido por el navegador.

Las tarjetas de ejemplo preparan una instrucción para revisarla y enviarla. No ejecutan herramientas directamente.

## Imágenes e historial

- Formatos: PNG, JPG/JPEG, WebP, BMP y TIFF. Límite por archivo: 12 MiB y 25 megapíxeles; son límites definidos por esta interfaz.
- Se valida el contenido del archivo y se conserva el archivo original, sin normalizar píxeles, profundidad ni formato. TIFF puede no tener vista previa nativa en el navegador; el archivo sigue disponible para el agente.
- Los archivos se guardan con un identificador único en `uploads/`; las transformaciones siguen usando `outputs/` y YOLO escribe en `uploads/detections/`.
- Solo se entregan imágenes de esos directorios. El servidor MCP y el Agent Server deben compartir el repositorio y el sistema de archivos.
- La web trabaja con las imágenes adjuntadas. No publica imágenes de directorios arbitrarios configurados mediante Studio.
- Los identificadores y títulos de las últimas conversaciones se guardan en el navegador. Los mensajes y el estado los conserva Agent Server. Limpiar el navegador, cambiar de dispositivo o reiniciar/restablecer el almacenamiento de desarrollo puede dejar conversaciones sin acceso desde esta interfaz.
- Los errores se muestran sin reenviar automáticamente una ejecución: esto evita repetir transformaciones o inferencias ante un fallo HTTP.

## Verificación

Desde la raíz:

```bash
uv run pytest tests/test_web_app.py -q
```

Desde `frontend`:

```bash
npm test
npm run build
```

Las pruebas HTTP cubren carga válida y corrupta, límites, preservación de TIFF de 16 bits, resultados anotados y rechazo de rutas/enlaces simbólicos fuera de los directorios permitidos. Las pruebas JS incluyen el contrato SSE real del SDK con transporte simulado y la ausencia de reintentos HTTP. No requieren un modelo ni claves y no constituyen una evaluación de precisión de YOLO.

Para la verificación completa en tu entorno, prueba los tres pasos de Uso con tus claves y pesos, revisa el hilo en LangSmith Studio y confirma que cada herramienta aparece en Actividad. La inferencia real queda condicionada a ese entorno.

## Alcance del despliegue

Esta integración está preparada para investigación local. El servidor de desarrollo permite ejecutar herramientas del proyecto y acceder a sus imágenes: mantenlo en loopback. Un despliegue compartido requiere autenticación, autorización y separación de archivos por usuario; no se incorpora en esta entrega.

La vista privada alojada muestra el diseño React y sus controles, pero no incluye el servidor Python, los pesos ni las claves del investigador. Allí aparecerá **Sin conexión**. El chat operativo se ejecuta con los comandos anteriores.

## Referencias

- Rutas personalizadas del Agent Server: https://docs.langchain.com/langsmith/custom-routes
- SDK JavaScript/TypeScript de LangGraph: https://github.com/langchain-ai/langgraphjs/tree/main/libs/sdk
