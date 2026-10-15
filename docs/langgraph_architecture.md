# Arquitectura del agente LangGraph

Este documento describe la organización interna del agente ReAct implementado con LangGraph.

## Flujo del grafo

```text
START
  |
  v
prepare_turn
  |
  v
reason_action
  |
  v
validate
  |\
  | \ finished
  |  \
  v   v
act_observe   final_answer
  |               |
  |               v
  +---------->   END
  |
  +----> reason_action
```

## Responsabilidad de cada nodo

### prepare_turn

Adapta la entrada de LangSmith Chat al estado interno del agente.

- Extrae el texto del último `HumanMessage`.
- Guarda una imagen adjunta dentro de `uploads/` cuando corresponda.
- Mantiene `current_image_id` entre turnos.
- Reinicia la traza y las métricas del turno ReAct.

### reason_action

Implementa las fases **Reason + Action**.

- Construye el prompt con la solicitud, imagen actual e historial.
- Consulta al LLM.
- Exige una salida estructurada mediante `ACTION_SCHEMA`.
- Guarda la acción propuesta en el estado.
- No ejecuta herramientas.

### validate

Es la barrera entre el LLM y las herramientas.

- Valida `AgentAction` con Pydantic.
- Procesa `finalizar` y `responder_sin_herramienta`.
- Valida `image_id`.
- Bloquea rutas arbitrarias.
- Normaliza la rotación cuando no se especifican grados.

### act_observe

Implementa **Act + Observe**.

- Controla repeticiones solicitadas.
- Ejecuta la herramienta seleccionada.
- Guarda la observación en `history`.
- Actualiza `current_image_id` cuando existe `output_image_id`.
- Elimina resultados intermedios del turno cuando ya no son necesarios.

### final_answer

Cierra el turno.

- Construye el prompt final usando la traza ReAct.
- Consulta al LLM para redactar la respuesta.
- Añade un `AIMessage` a `messages` para LangSmith Chat.
- Conserva métricas de la llamada final.

## Routing

Los routers no son nodos y no modifican el estado.

- `route_after_validation`: envía a `act_observe` o `final_answer`.
- `route_after_observe`: vuelve a `reason_action` o termina por `MAX_STEPS`.

## Estado

`LangGraphState` extiende `MessagesState`.

Se distinguen dos memorias:

- `messages`: conversación persistente.
- `history`: traza ReAct del turno actual.

Esta separación evita que una transformación ejecutada en un turno anterior sea contada como repetición del turno actual.

## Organización de módulos

```text
app/
├── langgraph_agent.py       # Topología y ejecución del StateGraph
├── langgraph_state.py       # Esquemas de estado e input
├── langgraph_nodes.py       # Nodos del grafo
├── langgraph_routing.py     # Aristas condicionales
├── langgraph_chat.py        # Adaptador de LangSmith Chat
├── langgraph_prompts.py     # Construcción/carga de prompts
├── langgraph_tools.py       # Dispatch y helpers de tools
├── langgraph_config.py      # Constantes y rutas
├── agent_contracts.py       # AgentAction y ACTION_SCHEMA
├── llm_client.py            # Cliente del modelo
└── tools/
    └── image_tools.py       # Herramientas de imagen
```

## Principio de diseño

LangGraph se utiliza como **orquestador**. El framework controla estado, nodos y transiciones, mientras que la decisión de la siguiente acción continúa siendo realizada por el LLM y validada por código Python antes de ejecutar cualquier herramienta.
