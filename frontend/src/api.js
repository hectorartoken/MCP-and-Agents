const trimTrailingSlash = (value) => value.trim().replace(/\/+$/, "");

export async function checkConnection(apiUrl) {
  const response = await fetch(`${trimTrailingSlash(apiUrl)}/ok`);
  if (!response.ok) {
    throw new Error(`El servidor respondió con HTTP ${response.status}.`);
  }
  return true;
}

async function createThread(apiUrl) {
  const response = await fetch(`${trimTrailingSlash(apiUrl)}/threads`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });

  if (!response.ok) {
    throw new Error(await readError(response, "No se pudo crear la conversación."));
  }

  const thread = await response.json();
  if (!thread.thread_id) {
    throw new Error("LangGraph no devolvió un identificador de conversación.");
  }
  return thread.thread_id;
}

async function readError(response, fallback) {
  const body = await response.json().catch(() => null);
  const detail = body?.detail ?? body?.message ?? body?.error;
  return typeof detail === "string" ? detail : `${fallback} (HTTP ${response.status}).`;
}

function imageContentBlock(image) {
  return {
    type: "image",
    source_type: "base64",
    mime_type: image.mimeType,
    data: image.base64,
    metadata: { filename: image.name },
  };
}

export async function sendMessage({
  apiUrl,
  assistantId,
  threadId,
  text,
  image,
  workspaceDir,
}) {
  const baseUrl = trimTrailingSlash(apiUrl);
  const activeThreadId = threadId || (await createThread(baseUrl));
  const content = [];

  if (text.trim()) {
    content.push({ type: "text", text: text.trim() });
  }
  if (image) {
    content.push(imageContentBlock(image));
  }

  const input = {
    messages: [{ role: "user", content }],
  };
  if (workspaceDir.trim()) {
    input.workspace_dir = workspaceDir.trim();
  }

  const response = await fetch(
    `${baseUrl}/threads/${encodeURIComponent(activeThreadId)}/runs/wait`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        assistant_id: assistantId,
        input,
      }),
    },
  );

  if (!response.ok) {
    throw new Error(await readError(response, "No se pudo ejecutar el agente."));
  }

  return {
    threadId: activeThreadId,
    result: await response.json(),
  };
}

export function getAgentAnswer(result) {
  const state = result?.values ?? result?.output ?? result;
  const directAnswer = state?.final_answer;
  if (typeof directAnswer === "string" && directAnswer.trim()) {
    return directAnswer.trim();
  }

  const messages = state?.messages ?? result?.messages;
  if (Array.isArray(messages)) {
    const lastAssistantMessage = [...messages]
      .reverse()
      .find((message) => message?.type === "ai" || message?.role === "assistant");
    const content = lastAssistantMessage?.content;
    if (typeof content === "string" && content.trim()) {
      return content.trim();
    }
    if (Array.isArray(content)) {
      const text = content
        .filter((part) => part?.type === "text" && typeof part.text === "string")
        .map((part) => part.text)
        .join("\n")
        .trim();
      if (text) return text;
    }
  }

  return "El agente terminó el turno, pero no devolvió texto de respuesta.";
}
