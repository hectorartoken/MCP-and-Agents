import test from "node:test";
import assert from "node:assert/strict";
import { createAgentClient, streamTurn } from "../src/transport.js";

test("El SDK envía una única solicitud SSE con el hilo, los mensajes y el workspace", async () => {
  const requests = [];
  const client = createAgentClient("http://agent.test", async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(
      'event: values\ndata: {"messages":[{"type":"ai","content":"Resultado"}]}\n\nevent: updates\ndata: {"final_answer":{"finished":true}}\n\n',
      { headers: { "Content-Type": "text/event-stream" } },
    );
  });
  const input = {
    messages: [{ type: "human", content: "Inspecciona la imagen" }],
    current_image_id: "sample.tiff",
    workspace_dir: "/project/uploads",
  };
  const chunks = [];
  for await (const chunk of streamTurn(
    client,
    "thread-1",
    "assistant-1",
    input,
  ))
    chunks.push(chunk);
  assert.equal(requests.length, 1);
  assert.equal(
    requests[0].url,
    "http://agent.test/threads/thread-1/runs/stream",
  );
  const body = JSON.parse(requests[0].init.body);
  assert.deepEqual(body.input, input);
  assert.deepEqual(body.stream_mode, ["values", "updates"]);
  assert.equal(body.multitask_strategy, "reject");
  assert.equal(body.assistant_id, "assistant-1");
  assert.deepEqual(
    chunks.map((chunk) => chunk.event),
    ["values", "updates"],
  );
  assert.equal(chunks[0].data.messages[0].content, "Resultado");
});

test("Un error HTTP no provoca reintentos que dupliquen herramientas", async () => {
  let attempts = 0;
  const client = createAgentClient("http://agent.test", async () => {
    attempts += 1;
    return new Response('{"detail":"unavailable"}', {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });
  });
  await assert.rejects(async () => {
    for await (const chunk of streamTurn(client, "thread-1", "assistant-1", {
      messages: [],
    }))
      void chunk;
  });
  assert.equal(attempts, 1);
});
