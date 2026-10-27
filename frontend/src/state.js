export const labels = {
  prepare_turn: "Preparando tu solicitud",
  reason_action: "Seleccionando la siguiente acción",
  validate: "Validando la acción",
  act_observe: "Ejecutando herramienta MCP",
  final_answer: "Redactando la respuesta",
};

export function textContent(content) {
  if (typeof content === "string") return content;
  return Array.isArray(content)
    ? content
        .filter((b) => b.type === "text")
        .map((b) => b.text)
        .join("\n")
    : "";
}

export function visibleMessages(messages = []) {
  return messages
    .filter((m) =>
      ["human", "ai", "user", "assistant"].includes(m.type || m.role),
    )
    .map((m) => ({
      id: m.id,
      role: ["human", "user"].includes(m.type || m.role) ? "user" : "assistant",
      text: textContent(m.content),
      imageId: m.additional_kwargs?.web_image_id,
    }));
}

export function latestDetection(history = []) {
  return [...history]
    .reverse()
    .map((s) => s.observation)
    .find((o) => o?.tool === "detectar_parasitos" && o.status === "success");
}

export function resultImage(state = {}) {
  return (
    latestDetection(state.history)?.annotated_image ||
    state.current_image_id ||
    ""
  );
}

export function runHasError(state = {}) {
  return (
    state.validation_status === "error" ||
    state.final_answer_metadata?.status === "error" ||
    state.history?.some((step) => step.observation?.status === "error")
  );
}

export function formatTime(ms) {
  return Number.isFinite(ms) ? `${(ms / 1000).toFixed(1)} s` : "—";
}
