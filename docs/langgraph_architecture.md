# Arquitectura del sistema agéntico

El sistema implementa un agente ReAct con LangGraph para analizar y
transformar imágenes. LangGraph conserva el estado y decide el flujo; el
servidor MCP publica las herramientas de dominio y ejecuta sus operaciones.

## Arquitectura de componentes

### Versión simplificada: componentes básicos

```mermaid
flowchart LR
    Usuario["Usuario"] --> Interfaz["Interfaz web<br/>React"]
    Interfaz <-->|"mensajes y respuestas<br/>vía API LangGraph"| Agente["Agente AI<br/>LangGraph"]
    Agente <-->|"consulta / respuesta"| LLM["Modelo de lenguaje<br/>OpenAI"]
    Agente -->|"usa herramientas"| MCP["Servidor MCP"]
    MCP --> Tools["Herramientas<br/>imágenes y YOLO"]
    Tools <-->|"lee / guarda"| Archivos[("Imágenes y resultados")]
```

### Versión detallada

```mermaid
flowchart LR
    subgraph Entrada["Clientes y entrada"]
        Usuario["Usuario"]
        Studio["LangSmith Studio / Chat"]
        Python["Cliente Python"]
        API["Servidor API LangGraph<br/>langgraph dev"]
        Usuario --> Studio
        Studio --> API
        Python --> Grafo
    end

    subgraph Orquestacion["Orquestación — LangGraph"]
        Grafo["Grafo ReAct"]
        Preparar["prepare_turn<br/>extrae texto e imagen"]
        Razonar["reason_action<br/>propone acción estructurada"]
        Validar["validate<br/>valida y normaliza"]
        Ejecutar["act_observe<br/>invoca herramienta y registra resultado"]
        Responder["final_answer<br/>genera respuesta"]
        Estado[("LangGraphState<br/>messages, history, image_id,<br/>workspace y métricas")]

        Grafo --> Preparar --> Razonar --> Validar
        Validar -->|herramienta válida| Ejecutar
        Validar -->|finalizar o sin herramienta| Responder
        Ejecutar -->|iterar, hasta MAX_STEPS| Razonar
        Ejecutar -->|límite o fin| Responder
        Preparar <--> Estado
        Razonar <--> Estado
        Validar <--> Estado
        Ejecutar <--> Estado
        Responder <--> Estado
    end

    API --> Grafo

    subgraph Modelos["Servicios de modelos"]
        LLM["OpenAI Responses API<br/>modelo configurado"]
        YOLO["YOLO / Ultralytics<br/>pesos weights/best.pt"]
    end
    Razonar <-->|acción JSON con schema| LLM
    Responder <-->|redacción de respuesta| LLM

    subgraph MCP["Servidor MCP — HTTP stateless"]
        ClienteMCP["app.mcp.client<br/>MCP sobre Streamable HTTP"]
        ServidorMCP["MCPServer<br/>registro y despacho de tools"]
        Herramientas["Herramientas de dominio"]
        ClienteMCP <-->|list_tools / call_tool| ServidorMCP
        ServidorMCP --> Herramientas
        Herramientas -->|detección| YOLO
    end
    Ejecutar --> ClienteMCP

    subgraph Recursos["Recursos locales"]
        Uploads[("uploads/<br/>imágenes recibidas")]
        Workspace[("Workspace<br/>imágenes del usuario")]
        Resultados[("Salidas y detecciones<br/>imágenes derivadas")]
    end
    Preparar --> Uploads
    Herramientas <--> Workspace
    Herramientas --> Resultados

    Observabilidad["LangSmith tracing<br/>y métricas por turno"]
    API -. trazas .-> Observabilidad
    Estado -. uso, latencias e iteraciones .-> Observabilidad
```

### Componentes y responsabilidades

- **Clientes y API:** LangSmith Studio entrega mensajes al servidor de
  desarrollo de LangGraph. También es posible invocar el mismo grafo desde
  Python. Los mensajes pueden incluir imágenes, que se guardan localmente y
  se representan en el estado mediante `current_image_id`.
- **Orquestación:** el grafo administra los nodos y las transiciones ReAct. El
  estado separa el historial conversacional (`messages`) de la traza de
  acciones y observaciones del turno (`history`).
- **LLM:** OpenAI produce una acción estructurada conforme a `ACTION_SCHEMA`
  y, al final, redacta la respuesta para el usuario.
- **Validación:** `validate` comprueba la acción propuesta antes de permitir
  que llegue a una herramienta; también aplica las reglas de control del
  agente y de las imágenes.
- **Integración MCP:** el agente se comunica con un servidor MCP mediante
  Streamable HTTP. El servidor es stateless: el agente transmite explícitamente
  el workspace y los identificadores de imagen en cada llamada.
- **Herramientas y recursos:** MCP registra operaciones de workspace
  (configurar directorio y listar imágenes), procesamiento de imagen
  (inspección, análisis, rotación y escala de grises) y detección de parásitos
  con YOLO. Las operaciones leen imágenes y pueden generar archivos de salida.
- **Observabilidad:** el estado acumula iteraciones, llamadas al modelo,
  tiempos, tokens y resultados de herramientas; LangSmith puede registrar
  trazas cuando está configurado.

## Flujo del grafo ReAct

```mermaid
flowchart TD
    Inicio([START]) --> Preparar["prepare_turn"]
    Preparar --> Razonar["reason_action"]
    Razonar --> Validar["validate"]
    Validar -->|acción válida y ejecutable| Actuar["act_observe"]
    Validar -->|finalizar, responder sin herramienta<br/>o validación fallida| Final["final_answer"]
    Actuar -->|continuar y no excede MAX_STEPS| Razonar
    Actuar -->|terminar o alcanzar MAX_STEPS| Final
    Final --> Fin([END])
```

## Responsabilidad de cada nodo

### `prepare_turn`

Adapta la entrada de LangSmith Chat al estado interno del agente.

- Extrae el texto del último `HumanMessage`.
- Guarda una imagen adjunta en `uploads/` cuando corresponde.
- Mantiene `current_image_id` si el turno no incluye una imagen nueva.
- Reinicia la traza y las métricas ReAct del turno.

### `reason_action`

Implementa **Reason + Action**.

- Construye el prompt con la solicitud, la imagen actual y el historial.
- Consulta al LLM con un esquema JSON estricto.
- Valida la salida con `AgentAction` y guarda la acción propuesta.
- No ejecuta herramientas.

### `validate`

Es la barrera entre la salida del LLM y las herramientas.

- Valida y normaliza `AgentAction`.
- Procesa `finalizar` y `responder_sin_herramienta`.
- Comprueba los parámetros de imagen y workspace.
- Impide ejecutar una acción que no cumpla el contrato esperado.

### `act_observe`

Implementa **Act + Observe**.

- Controla repeticiones solicitadas.
- Traduce `AgentAction` a argumentos MCP y ejecuta la herramienta.
- Guarda la observación en `history`.
- Actualiza `current_image_id` cuando la herramienta devuelve
  `output_image_id`.

### `final_answer`

Cierra el turno generando una respuesta a partir de la solicitud y la traza
ReAct, y acumula las métricas de la llamada final.

## Estado y routing

`LangGraphState` extiende `MessagesState` y mantiene dos memorias:

- `messages`: conversación entre turnos.
- `history`: acciones y observaciones del turno actual.

Los routers no son nodos ni ejecutan herramientas:

- `route_after_validation` envía a `act_observe` o `final_answer`.
- `route_after_observe` vuelve a `reason_action` o termina al alcanzar
  `MAX_STEPS`.

## Organización de módulos

```text
app/
├── agent/                   # Agente AI y orquestación LangGraph
│   ├── langgraph_agent.py   # Construcción y ejecución del grafo
│   ├── langgraph_state.py   # Estado e input del agente
│   ├── langgraph_nodes.py   # Nodos ReAct
│   ├── langgraph_routing.py # Rutas condicionales
│   ├── langgraph_chat.py    # Adaptación de mensajes e imágenes
│   ├── langgraph_prompts.py # Prompts del agente
│   ├── langgraph_tools.py   # Acciones y seguimiento de tools
│   ├── llm_client.py        # Cliente de OpenAI
│   ├── agent_contracts.py   # Esquema de acciones
│   └── agent_logger.py      # Trazas y métricas locales
├── mcp/                     # Comunicación y servidor MCP
│   ├── client.py            # Cliente MCP usado por el agente
│   ├── server.py            # Inicialización del servidor
│   ├── registry.py          # Registro de herramientas públicas
│   └── config.py            # Host, puerto y URL
└── tools/
    ├── workspace_tools.py   # Validación y listado del workspace
    ├── image_tools.py       # Inspección y transformaciones
    ├── detection_tools.py   # Detección mediante YOLO
    └── yolo_config.py       # Configuración del modelo YOLO
```

## Principio de diseño

LangGraph es el **orquestador**: controla el estado, el ciclo de decisión y las
transiciones. El LLM propone acciones, pero no las ejecuta directamente. El
código Python valida cada propuesta y el servidor MCP proporciona una
frontera desacoplada para descubrir y ejecutar herramientas.
