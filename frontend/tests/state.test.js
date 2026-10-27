import test from "node:test";
import assert from "node:assert/strict";
import {
  visibleMessages,
  resultImage,
  latestDetection,
  runHasError,
  formatTime,
} from "../src/state.js";

test("Conversa con mensajes serializados de LangGraph y conserva la imagen adjunta", () => {
  assert.deepEqual(
    visibleMessages([
      {
        id: "1",
        type: "human",
        content: [{ type: "text", text: "Hola" }],
        additional_kwargs: { web_image_id: "muestra.png" },
      },
      { id: "2", type: "tool", content: "Interno" },
      { id: "3", type: "ai", content: "Respuesta" },
    ]),
    [
      { id: "1", role: "user", text: "Hola", imageId: "muestra.png" },
      { id: "3", role: "assistant", text: "Respuesta", imageId: undefined },
    ],
  );
});

test("Muestra la última detección exitosa, incluido un conteo cero", () => {
  const history = [
    {
      observation: {
        status: "success",
        tool: "detectar_parasitos",
        annotated_image: "old.png",
        parasite_count: 3,
      },
    },
    {
      observation: {
        status: "success",
        tool: "detectar_parasitos",
        annotated_image: "new.png",
        parasite_count: 0,
      },
    },
    { observation: { status: "error", tool: "detectar_parasitos" } },
  ];
  assert.equal(latestDetection(history).parasite_count, 0);
  assert.equal(
    resultImage({ history, current_image_id: "original.png" }),
    "new.png",
  );
  assert.equal(
    resultImage({ history: [], current_image_id: "rotated.png" }),
    "rotated.png",
  );
});

test("Distingue errores de validación, herramientas y respuesta final", () => {
  assert.equal(runHasError({}), undefined);
  assert.equal(runHasError({ validation_status: "error" }), true);
  assert.equal(
    runHasError({ final_answer_metadata: { status: "error" } }),
    true,
  );
  assert.equal(
    runHasError({ history: [{ observation: { status: "error" } }] }),
    true,
  );
  assert.equal(
    runHasError({ history: [{ observation: { status: "success" } }] }),
    false,
  );
});

test("El tiempo deriva de milisegundos y el valor ausente queda vacío", () => {
  assert.equal(formatTime(1200), "1.2 s");
  assert.equal(formatTime(null), "—");
});
