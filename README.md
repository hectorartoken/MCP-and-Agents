# Ejecutar agente LangGraph con LangSmith

Este proyecto utiliza **LangGraph** para implementar un agente basado en estados y nodos, y **LangSmith Studio** para visualizar, depurar y analizar la ejecución del grafo.

## Organización de `app`

- `app/agent/`: grafo LangGraph, nodos, estado, prompts, cliente LLM y coordinación de herramientas.
- `app/mcp/`: servidor MCP, registro de herramientas, configuración y cliente MCP usado por el agente.
- `app/tools/`: implementaciones de las herramientas de imágenes, workspace y detección; `yolo_config.py` contiene la configuración de YOLO.

Los puntos de entrada `app.langgraph_agent` y `app.mcp_server` se conservan para compatibilidad. El grafo configurado en `langgraph.json` apunta al paquete `app.agent`.

La ejecución local se realiza mediante:

```bash
langgraph dev
```

Este comando levanta un servidor local de LangGraph y permite abrir el agente en LangSmith Studio.

---

## 1. Requisitos

Se recomienda tener instalado:

- Python 3.11 o superior.
- `uv`.
- LangGraph.
- LangGraph CLI.
- Una cuenta de LangSmith.
- Una API key de LangSmith.
- La API key correspondiente al modelo utilizado por el agente.

Para verificar Python:

```bash
python --version
```

Para verificar `uv`:

```bash
uv --version
```

---

## 2. Instalar dependencias

Desde la raíz del proyecto ejecutar:

```bash
uv sync
```

Si LangGraph todavía no está instalado:

```bash
uv add langgraph
```

Para utilizar el servidor local de desarrollo:

```bash
uv add "langgraph-cli[inmem]"
```

El paquete `langgraph-cli[inmem]` permite ejecutar `langgraph dev` utilizando almacenamiento en memoria durante el desarrollo.

Para verificar que el CLI funciona:

```bash
uv run langgraph --help
```

---

## 3. Variables de entorno

Crear un archivo:

```text
.env
```

en la raíz del proyecto.

Ejemplo:

```env
OPENAI_API_KEY=TU_OPENAI_API_KEY
OPENAI_MODEL=gpt-5-mini

LANGSMITH_API_KEY=TU_LANGSMITH_API_KEY
LANGSMITH_TRACING=true
```

### OPENAI_API_KEY

Es la clave utilizada por el agente para acceder al modelo configurado.

### OPENAI_MODEL

Indica el modelo que utilizará el agente.

Ejemplo:

```env
OPENAI_MODEL=gpt-5-mini
```

### LANGSMITH_API_KEY

Permite conectar el servidor local con LangSmith.

La clave puede obtenerse desde la configuración de la cuenta de LangSmith.

### LANGSMITH_TRACING

Para registrar las ejecuciones en LangSmith:

```env
LANGSMITH_TRACING=true
```

Si no se desea enviar trazas:

```env
LANGSMITH_TRACING=false
```

## 4. Configuración de LangGraph

En la raíz del proyecto debe existir:

```text
langgraph.json
```

Ejemplo:

```json
{
  "dependencies": [
    "."
  ],
  "graphs": {
    "tesis_langgraph_agent": "./app/agent/langgraph_agent.py:langgraph_agent"
  },
  "env": ".env"
}
```

La configuración indica a LangGraph:

- dónde se encuentran las dependencias;
- qué grafo debe cargar;
- dónde se encuentran las variables de entorno.

La expresión:

```text
./app/agent/langgraph_agent.py:langgraph_agent
```

significa:

```text
archivo Python
        :
objeto de grafo exportado
```

Por ejemplo, dentro de:

```text
app/agent/langgraph_agent.py
```

debe existir algo similar a:

```python
langgraph_agent = build_langgraph_agent()
```

---

## 5. Ejecutar LangGraph localmente

Desde la raíz del proyecto:

```bash
uv run langgraph dev
```

`langgraph dev` ejecuta el servidor de desarrollo local con recarga automática.

De forma predeterminada, el servidor utiliza:

```text
http://127.0.0.1:2024
```

Si no se desea que el navegador se abra automáticamente:

```bash
uv run langgraph dev --no-browser
```

También es posible indicar otro puerto:

```bash
uv run langgraph dev --port 2025
```

---

## 6. Abrir LangSmith Studio

Al ejecutar:

```bash
uv run langgraph dev
```

el CLI puede abrir automáticamente LangSmith Studio.

También mostrará información similar a:

```text
API: http://127.0.0.1:2024
Studio UI: ...
```

Dentro de Studio debe aparecer el grafo configurado en:

```json
"tesis_langgraph_agent"
```

---

## 7. Ejecutar sin LangSmith Studio

El grafo también puede ejecutarse directamente desde Python.

Por ejemplo:

```python
from app.agent.langgraph_agent import run_langgraph_agent


result = run_langgraph_agent(
    user_input="Dime las dimensiones de esta imagen.",
    current_image_id="muestra.png",
)

print(result["final_answer"])
```

Esto resulta útil para:

```text
tests/
evaluation/
scripts automáticos
```

mientras que LangSmith Studio se utiliza principalmente para inspección y depuración visual.

---

## 8. Detener el servidor

En la terminal donde se ejecuta:

```bash
uv run langgraph dev
```

presionar:

```text
Ctrl + C
```

## 9. Interfaz web React

La carpeta `frontend/` contiene una interfaz web para utilizar el agente.
Requiere Node.js 18 o superior. Con el servidor LangGraph iniciado, abre otra
terminal y ejecuta:

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Abre la URL que muestra Vite. La interfaz permite conversar con el agente,
adjuntar imágenes y configurar la URL del API, el asistente y el workspace.
Consulta [frontend/README.md](frontend/README.md) para más información.

---

## Comandos principales

Instalar dependencias:

```bash
uv sync
```

Instalar LangGraph:

```bash
uv add langgraph
```

Instalar LangGraph CLI para desarrollo:

```bash
uv add "langgraph-cli[inmem]"
```

Verificar CLI:

```bash
uv run langgraph --help
```

Comprobar grafo:

```bash
uv run python -c "from app.agent.langgraph_agent import langgraph_agent; print('Graph import OK')"
```

Ejecutar servidor y Studio:

```bash
uv run langgraph dev
```

Ejecutar únicamente el servidor:

```bash
uv run langgraph dev --no-browser
```

Detener:

```text
Ctrl + C
```

---

## Referencias

- LangGraph CLI:  
  https://reference.langchain.com/python/langgraph-cli

- LangGraph:  
  https://reference.langchain.com/python/langgraph

- LangSmith:  
  https://reference.langchain.com/python/langsmith

- Documentación general de LangChain, LangGraph y LangSmith:  
  https://docs.langchain.com/