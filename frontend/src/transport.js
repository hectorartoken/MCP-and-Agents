import { Client } from "@langchain/langgraph-sdk";

export function createAgentClient(apiUrl, fetch) {
  return new Client({
    apiUrl,
    apiKey: null,
    callerOptions: { maxRetries: 0, ...(fetch ? { fetch } : {}) },
  });
}

export function streamTurn(client, threadId, assistantId, input) {
  return client.runs.stream(threadId, assistantId, {
    input,
    streamMode: ["values", "updates"],
    multitaskStrategy: "reject",
    config: { recursion_limit: 100 },
  });
}
