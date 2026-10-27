import { createAgentClient } from "./transport";

// En desarrollo Vite reenvía al Agent Server. La versión compilada comparte origen.
export const apiBase = import.meta.env.DEV ? "/agent-api" : "";
export const client = createAgentClient(`${window.location.origin}${apiBase}`);
export const imageUrl = (name) =>
  `${apiBase}/web/images/${encodeURIComponent(name)}`;

export async function webRequest(path, options = {}) {
  const response = await fetch(`${apiBase}/web/${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      body.detail || `El servidor respondió con un error (${response.status}).`,
    );
  }
  return response.json();
}

export function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("No se pudo leer la imagen."));
    reader.readAsDataURL(file);
  });
}
