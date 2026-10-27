import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import Markdown from "react-markdown";
import {
  ArrowUp,
  ArrowUpRight,
  Check,
  ChevronDown,
  CircleAlert,
  Download,
  FileImage,
  FlaskConical,
  ImagePlus,
  Images,
  LoaderCircle,
  MessageSquare,
  Microscope,
  PanelLeftClose,
  Plus,
  RotateCw,
  ScanLine,
  Settings2,
  Sparkles,
  X,
  Activity,
  Clock3,
  Hash,
  ChevronRight,
} from "lucide-react";
import { apiBase, client, imageUrl, readImage, webRequest } from "./agent";
import {
  formatTime,
  labels,
  latestDetection,
  resultImage,
  runHasError,
  visibleMessages,
} from "./state";
import { streamTurn } from "./transport";
import "./style.css";

const examples = [
  {
    icon: ScanLine,
    title: "Detectar parásitos",
    detail: "Localiza T. cruzi en una muestra",
    prompt: "Detecta los parásitos Trypanosoma cruzi en esta imagen.",
  },
  {
    icon: FileImage,
    title: "Inspeccionar imagen",
    detail: "Consulta dimensiones y formato",
    prompt: "Dime las dimensiones, el formato y el tamaño de esta imagen.",
  },
  {
    icon: RotateCw,
    title: "Preparar la muestra",
    detail: "Rota o convierte a escala de grises",
    prompt: "Convierte esta imagen a escala de grises.",
  },
];
const storageKey = "cruzi-conversations-v1";
function savedConversations() {
  try {
    const data = JSON.parse(localStorage.getItem(storageKey) || "[]");
    return Array.isArray(data)
      ? data.filter((x) => x?.id && x?.title).slice(0, 30)
      : [];
  } catch {
    return [];
  }
}

function App() {
  const [conversations, setConversations] = useState(savedConversations);
  const [threadId, setThreadId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [graph, setGraph] = useState({});
  const [config, setConfig] = useState(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState("");
  const [draft, setDraft] = useState("");
  const [attachment, setAttachment] = useState(null);
  const [tab, setTab] = useState("sample");
  const [settings, setSettings] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [elapsed, setElapsed] = useState(null);
  const fileInput = useRef(null);
  const scrollEnd = useRef(null);
  const composer = useRef(null);

  async function connect() {
    setError("");
    setPhase("Comprobando conexión");
    try {
      const cfg = await webRequest("config");
      const assistants = await client.assistants.search({
        graphId: cfg.assistant_id,
        limit: 1,
      });
      if (!assistants.length) throw new Error("Grafo no disponible.");
      setConfig({ ...cfg, assistant_id: assistants[0].assistant_id });
      setConnected(true);
    } catch {
      setConnected(false);
      setError(
        "No se pudo conectar con el agente. Inicia el servidor MCP y langgraph dev; después vuelve a conectar.",
      );
    } finally {
      setPhase("");
    }
  }
  useEffect(() => {
    connect();
  }, []);
  useEffect(() => {
    localStorage.setItem(storageKey, JSON.stringify(conversations));
  }, [conversations]);
  useEffect(() => {
    scrollEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, phase]);

  async function attach(file) {
    if (!file || busy) return;
    if (file.size > (config?.max_upload_bytes || 12 * 1024 * 1024)) {
      setError("La imagen debe pesar como máximo 12 MiB.");
      return;
    }
    if (!/\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name)) {
      setError("Selecciona una imagen PNG, JPG, WebP, BMP o TIFF.");
      return;
    }
    try {
      const preview = await readImage(file);
      setAttachment({ file, preview });
      setError("");
    } catch (e) {
      setError(e.message);
    }
    if (fileInput.current) fileInput.current.value = "";
  }

  function newChat() {
    if (busy) return;
    setThreadId(null);
    setMessages([]);
    setGraph({});
    setAttachment(null);
    setDraft("");
    setError("");
    setElapsed(null);
    setSidebar(false);
  }

  async function openChat(id) {
    if (busy) return;
    setBusy(true);
    setError("");
    setSidebar(false);
    setAttachment(null);
    setElapsed(null);
    try {
      const state = await client.threads.getState(id);
      setThreadId(id);
      setGraph(state.values || {});
      setMessages(visibleMessages(state.values?.messages));
      setDraft("");
    } catch {
      setError(
        "Esta conversación ya no está disponible en el servidor. Puedes iniciar un análisis nuevo.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function send(event) {
    event?.preventDefault();
    if (busy || !connected || (!draft.trim() && !attachment)) return;
    const prompt = draft.trim() || "Analiza la imagen adjunta.";
    const selected = attachment;
    const before = messages;
    let activeId = threadId;
    let started = false;
    const start = performance.now();
    setBusy(true);
    setError("");
    setPhase("Preparando tu solicitud");
    setElapsed(null);
    try {
      let imageId = "";
      if (selected) {
        setPhase("Subiendo la muestra");
        const uploaded = await webRequest("upload", {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Filename": encodeURIComponent(selected.file.name),
          },
          body: selected.file,
        });
        imageId = uploaded.image_id;
      }
      if (!activeId) {
        const thread = await client.threads.create();
        activeId = thread.thread_id;
        setThreadId(activeId);
        setConversations((list) =>
          [{ id: activeId, title: prompt.slice(0, 48) }, ...list].slice(0, 30),
        );
      }
      const input = {
        messages: [
          {
            type: "human",
            content: prompt,
            additional_kwargs: { web_image_id: imageId },
          },
        ],
        ...(imageId
          ? { current_image_id: imageId, workspace_dir: config.workspace_dir }
          : {}),
      };
      setMessages([...before, { role: "user", text: prompt, imageId }]);
      setDraft("");
      setAttachment(null);
      setGraph((old) => ({
        ...old,
        ...(imageId ? { current_image_id: imageId } : {}),
        history: [],
      }));
      started = true;
      let finalState;
      for await (const chunk of streamTurn(
        client,
        activeId,
        config.assistant_id,
        input,
      )) {
        if (chunk.event === "error")
          throw new Error(
            chunk.data?.message || "El agente devolvió un error.",
          );
        if (chunk.event === "updates") {
          const node = Object.keys(chunk.data || {}).find((key) => labels[key]);
          if (node) setPhase(labels[node]);
        }
        if (chunk.event === "values") {
          finalState = chunk.data;
          setGraph(chunk.data);
          const visible = visibleMessages(chunk.data?.messages);
          if (visible.length) setMessages(visible);
        }
      }
      if (!finalState) {
        const snapshot = await client.threads.getState(activeId);
        finalState = snapshot.values;
        setGraph(finalState || {});
        setMessages(visibleMessages(finalState?.messages));
      }
      if (runHasError(finalState))
        setError(
          "La ejecución terminó con un error. Revisa los detalles en la pestaña Actividad.",
        );
    } catch (e) {
      setError(
        `${e.message || "Se interrumpió la conexión."}${started ? " No se reenviará la solicitud automáticamente." : ""}`,
      );
      if (!started) {
        setDraft(prompt);
        setAttachment(selected);
      }
      if (started && activeId) {
        try {
          const snapshot = await client.threads.getState(activeId);
          setGraph(snapshot.values || {});
          setMessages(visibleMessages(snapshot.values?.messages));
        } catch {
          /* El mensaje visible conserva la solicitud mientras el servidor está desconectado. */
        }
      }
    } finally {
      setElapsed(performance.now() - start);
      setBusy(false);
      setPhase("");
    }
  }

  const detection = latestDetection(graph.history);
  const activeImage = resultImage(graph);
  const title =
    conversations.find((c) => c.id === threadId)?.title || "Nuevo análisis";
  const metrics = [
    ["Tiempo total", formatTime(elapsed)],
    [
      "Herramientas",
      graph.history?.filter(
        (s) =>
          s.observation?.tool && !["validation"].includes(s.observation.tool),
      ).length ?? "—",
    ],
    ["Tokens", graph.total_tokens?.toLocaleString("es-MX") ?? "—"],
    ["Llamadas al LLM", graph.llm_calls ?? "—"],
  ];

  return (
    <div className="app">
      <aside className={`sidebar ${sidebar ? "open" : ""}`}>
        <a className="brand" href="/ui/" aria-label="Cruzi, inicio">
          <span className="brand-symbol">
            <Microscope size={23} />
          </span>
          cruzi<span className="brand-dot">.</span>
        </a>
        <div className="project-label">ESPACIO DE INVESTIGACIÓN</div>
        <div className="project-card">
          <div className="project-icon">
            <FlaskConical size={19} />
          </div>
          <div>
            <strong>MCP & Agents</strong>
            <small>Proyecto de tesis</small>
          </div>
          <ChevronDown size={14} />
        </div>
        <button className="new-chat" onClick={newChat} disabled={busy}>
          <Plus size={18} /> Nuevo análisis <kbd>＋</kbd>
        </button>
        <div className="section-label">
          CONVERSACIONES <span>{conversations.length}</span>
        </div>
        <nav className="conversation-list" aria-label="Conversaciones">
          {!conversations.length && (
            <p className="no-conversations">Tus análisis aparecerán aquí.</p>
          )}
          {conversations.map((c) => (
            <button
              key={c.id}
              disabled={busy}
              className={`conversation ${c.id === threadId ? "selected" : ""}`}
              onClick={() => openChat(c.id)}
            >
              <MessageSquare size={16} />
              <span>{c.title}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="research-note">
            <span className="tiny-mark">✳</span>
            <strong>Un espacio para explorar</strong>
            <p>Del procesamiento de imágenes a la detección de parásitos.</p>
          </div>
          <button className="settings-button" onClick={() => setSettings(true)}>
            <Settings2 size={17} /> Conexión del agente{" "}
            <ChevronRight size={14} />
          </button>
          <div className="profile">
            <span>HH</span>
            <div>
              <strong>Investigación de T. cruzi</strong>
              <small>Entorno local</small>
            </div>
            <span className={`status-dot ${connected ? "online" : ""}`} />
          </div>
        </div>
      </aside>
      <main>
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="mobile-menu icon-button"
              aria-label="Abrir menú"
              onClick={() => setSidebar(!sidebar)}
            >
              <PanelLeftClose size={18} />
            </button>
            <span>Área de trabajo</span>
            <ChevronRight size={13} />
            <strong>{title}</strong>
          </div>
          <div className={`connection ${connected ? "connected" : ""}`}>
            <span className="status-dot" />
            {connected ? "Agente conectado" : "Sin conexión"}
          </div>
        </header>
        <div className="workspace">
          <section className="chat-pane" aria-label="Chat con el agente">
            <div className="chat-scroll">
              {!messages.length ? (
                <div className="welcome">
                  <div className="eyebrow">
                    <span /> ASISTENTE DE INVESTIGACIÓN
                  </div>
                  <h1>
                    Una nueva mirada
                    <br />a tus <span>muestras.</span>
                  </h1>
                  <p>
                    Explora, prepara y analiza imágenes de{" "}
                    <i>Trypanosoma cruzi</i>.<br className="desktop-break" /> Tu
                    agente se encarga de conectar las herramientas.
                  </p>
                  <div className="welcome-cards">
                    {examples.map(({ icon: Icon, title, detail, prompt }) => (
                      <button
                        key={title}
                        onClick={() => {
                          setDraft(prompt);
                          composer.current?.focus();
                        }}
                      >
                        <span className="card-icon">
                          <Icon size={20} />
                        </span>
                        <strong>
                          {title}
                          <ArrowUpRight size={15} />
                        </strong>
                        <small>{detail}</small>
                      </button>
                    ))}
                  </div>
                  <div className="workflow">
                    <span>Tu muestra</span>
                    <span className="workflow-line" />
                    <span>Tu pregunta</span>
                    <span className="workflow-line" />
                    <span>Un resultado para explorar</span>
                  </div>
                </div>
              ) : (
                <div className="messages">
                  {messages.map((m, i) => (
                    <article key={m.id || i} className={`message ${m.role}`}>
                      <div className="message-avatar">
                        {m.role === "user" ? "TÚ" : <Microscope size={17} />}
                      </div>
                      <div className="message-body">
                        <div className="message-label">
                          {m.role === "user" ? "Tú" : "Cruzi"}
                          {m.role === "assistant" && <span>AGENTE</span>}
                        </div>
                        {m.imageId && (
                          <img
                            className="chat-image"
                            src={imageUrl(m.imageId)}
                            alt="Muestra adjunta"
                          />
                        )}
                        <Markdown>{m.text}</Markdown>
                      </div>
                    </article>
                  ))}
                </div>
              )}
              {busy && (
                <div className="progress" role="status">
                  <LoaderCircle className="spin" size={17} />
                  <span>{phase || "Consultando el agente"}</span>
                  <span className="progress-dots">···</span>
                </div>
              )}
              <div ref={scrollEnd} />
            </div>
            <div className="composer-area">
              {error && (
                <div className="error-banner" role="alert">
                  <CircleAlert size={17} />
                  <span>{error}</span>
                  {!connected && <button onClick={connect}>Reconectar</button>}
                  <button
                    aria-label="Cerrar aviso"
                    onClick={() => setError("")}
                  >
                    <X size={14} />
                  </button>
                </div>
              )}
              <form
                className="composer"
                onSubmit={send}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  attach(e.dataTransfer.files[0]);
                }}
              >
                {attachment && (
                  <div className="attachment">
                    <img
                      src={attachment.preview}
                      alt="Vista previa de la imagen seleccionada"
                    />
                    <div>
                      <strong>{attachment.file.name}</strong>
                      <small>
                        {(attachment.file.size / 1024).toFixed(0)} KB · Lista
                        para enviar
                      </small>
                    </div>
                    <button
                      type="button"
                      className="icon-button"
                      disabled={busy}
                      aria-label="Quitar imagen"
                      onClick={() => setAttachment(null)}
                    >
                      <X size={15} />
                    </button>
                  </div>
                )}
                <textarea
                  ref={composer}
                  value={draft}
                  disabled={busy}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder="¿Qué quieres explorar en tu imagen?"
                  aria-label="Mensaje para el agente"
                  rows={2}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      send();
                    }
                  }}
                />
                <div className="composer-toolbar">
                  <button
                    type="button"
                    className="attach-button"
                    disabled={busy}
                    onClick={() => fileInput.current?.click()}
                  >
                    <ImagePlus size={17} />
                    <span>Adjuntar imagen</span>
                  </button>
                  <div className="model-label">
                    <span className="status-dot online" />
                    Agente LangGraph
                  </div>
                  <button
                    className="send-button"
                    type="submit"
                    disabled={
                      busy || !connected || (!draft.trim() && !attachment)
                    }
                    aria-label="Enviar mensaje"
                  >
                    {busy ? (
                      <LoaderCircle size={19} className="spin" />
                    ) : (
                      <ArrowUp size={21} />
                    )}
                  </button>
                </div>
              </form>
              <input
                ref={fileInput}
                type="file"
                accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                hidden
                onChange={(e) => attach(e.target.files[0])}
              />
              <div className="composer-footnote">
                <span>Enter para enviar · Shift + Enter para nueva línea</span>
                <span>
                  <FlaskConical size={12} /> Uso de investigación
                </span>
              </div>
            </div>
          </section>
          <aside className="inspector" aria-label="Muestra y resultados">
            <div className="inspector-header">
              <div>
                <span className="eyebrow">MESA DE ANÁLISIS</span>
                <h2>Tu muestra</h2>
              </div>
              <Images size={19} />
            </div>
            <div className="tabs" role="tablist">
              <button
                role="tab"
                aria-selected={tab === "sample"}
                onClick={() => setTab("sample")}
              >
                Muestra
              </button>
              <button
                role="tab"
                aria-selected={tab === "activity"}
                onClick={() => setTab("activity")}
              >
                Actividad
                {graph.history?.length > 0 && (
                  <span>{graph.history.length}</span>
                )}
              </button>
            </div>
            <div className="inspector-content">
              {tab === "sample" ? (
                <>
                  <div
                    className={`sample-view ${activeImage || attachment ? "has-image" : ""}`}
                  >
                    {activeImage || attachment ? (
                      <img
                        key={activeImage || attachment.preview}
                        src={attachment?.preview || imageUrl(activeImage)}
                        alt={
                          detection
                            ? "Resultado de detección de parásitos"
                            : "Muestra activa"
                        }
                        onError={(e) => {
                          e.currentTarget.style.display = "none";
                          e.currentTarget.parentElement.querySelector(
                            ".image-unavailable",
                          ).hidden = false;
                        }}
                      />
                    ) : (
                      <>
                        <div className="empty-image-icon">
                          <ScanLine size={31} />
                        </div>
                        <strong>Aquí comienza el análisis</strong>
                        <p>
                          Adjunta una imagen para ver
                          <br />
                          tu muestra y sus resultados.
                        </p>
                        <button
                          onClick={() => fileInput.current?.click()}
                          disabled={busy}
                        >
                          <Plus size={14} /> Cargar imagen
                        </button>
                      </>
                    )}
                    <p className="image-unavailable" hidden>
                      La imagen ya no está disponible.
                    </p>
                  </div>
                  {(activeImage || attachment) && (
                    <div className="image-caption">
                      <span>
                        {attachment ? attachment.file.name : activeImage}
                      </span>
                      {activeImage && !attachment && (
                        <a
                          href={imageUrl(activeImage)}
                          target="_blank"
                          rel="noreferrer"
                          aria-label="Abrir imagen para descargar"
                        >
                          <Download size={16} />
                        </a>
                      )}
                    </div>
                  )}
                  <div className="formats">
                    PNG, JPG, WebP, BMP, TIFF <span>Hasta 12 MiB</span>
                  </div>
                  <div className="result-heading">
                    <h3>Resultados</h3>
                    {detection && (
                      <span className="ready-badge">
                        <Check size={12} /> Completado
                      </span>
                    )}
                  </div>
                  {detection ? (
                    <div className="detection-results">
                      <div className="detection-count">
                        <span>Parásitos detectados</span>
                        <strong>{detection.parasite_count}</strong>
                        <small>
                          Umbral de confianza: {detection.confidence_threshold}
                        </small>
                      </div>
                      {detection.detections?.length > 0 && (
                        <div className="detection-table">
                          <table>
                            <thead>
                              <tr>
                                <th>Detección</th>
                                <th>Confianza</th>
                              </tr>
                            </thead>
                            <tbody>
                              {detection.detections.map((d, i) => (
                                <tr key={i}>
                                  <td>
                                    {d.class_name || "T. cruzi"} · {i + 1}
                                  </td>
                                  <td>
                                    {typeof d.confidence === "number"
                                      ? `${(d.confidence * 100).toFixed(1)} %`
                                      : "—"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                      <button
                        className="download-json"
                        onClick={() => {
                          const blob = new Blob(
                            [JSON.stringify(detection, null, 2)],
                            { type: "application/json" },
                          );
                          const url = URL.createObjectURL(blob);
                          const a = document.createElement("a");
                          a.href = url;
                          a.download = "detecciones.json";
                          a.click();
                          setTimeout(() => URL.revokeObjectURL(url), 1000);
                        }}
                      >
                        <Download size={15} /> Descargar detecciones JSON
                      </button>
                    </div>
                  ) : (
                    <div className="empty-results">
                      <Activity size={17} />
                      <p>
                        Los resultados aparecerán después
                        <br />
                        de ejecutar una herramienta.
                      </p>
                    </div>
                  )}
                  {graph.history
                    ?.filter(
                      (s) =>
                        s.observation?.status === "success" &&
                        s.observation.tool !== "detectar_parasitos",
                    )
                    .map((s, i) => (
                      <div className="tool-result" key={i}>
                        <strong>
                          {s.observation.tool.replaceAll("_", " ")}
                        </strong>
                        {s.observation.width && (
                          <span>
                            {s.observation.width} × {s.observation.height} px
                          </span>
                        )}
                        {s.observation.format && (
                          <span>{s.observation.format}</span>
                        )}
                      </div>
                    ))}
                </>
              ) : (
                <div className="activity-panel">
                  <h3>Resumen de ejecución</h3>
                  <div className="metrics-grid">
                    {metrics.map(([label, value]) => (
                      <div key={label}>
                        <small>{label}</small>
                        <strong>{value}</strong>
                      </div>
                    ))}
                  </div>
                  {!graph.history?.length && (
                    <p className="muted">Aún no hay herramientas ejecutadas.</p>
                  )}
                  {graph.history?.map((s, i) => (
                    <details key={i} className="step">
                      <summary>
                        <span
                          className={`step-dot ${s.observation?.status === "success" ? "success" : "failed"}`}
                        />
                        <span>
                          {s.action?.tool_name || s.observation?.tool || "Paso"}
                          <small>{s.observation?.status}</small>
                        </span>
                        <ChevronDown size={14} />
                      </summary>
                      <pre>{JSON.stringify(s.observation, null, 2)}</pre>
                    </details>
                  ))}
                  {threadId && (
                    <div className="thread-info">
                      <span>Hilo de LangGraph</span>
                      <code>{threadId}</code>
                    </div>
                  )}
                </div>
              )}
            </div>
            <div className="inspector-footer">
              <span className="status-dot" />
              Herramientas a través de MCP
            </div>
          </aside>
        </div>
      </main>
      {settings && (
        <div className="modal-backdrop" onClick={() => setSettings(false)}>
          <section
            className="settings-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Conexión del agente"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              className="modal-close icon-button"
              onClick={() => setSettings(false)}
              aria-label="Cerrar"
            >
              <X size={19} />
            </button>
            <div className="modal-icon">
              <Settings2 size={25} />
            </div>
            <h2>Conexión del agente</h2>
            <p>
              Esta interfaz utiliza el mismo grafo que LangSmith Studio. Las
              claves se configuran en el archivo .env del servidor.
            </p>
            <label>Grafo</label>
            <code>tesis_langgraph_agent</code>
            <label>Iniciar servidor MCP</label>
            <code>uv run python -m app.mcp_server</code>
            <label>Iniciar Agent Server</label>
            <code>uv run langgraph dev --no-browser</code>
            <p className="modal-note">
              El historial depende del almacenamiento del Agent Server. No
              expongas el servidor de desarrollo a Internet.
            </p>
            <button
              className="primary-button"
              onClick={() => {
                setSettings(false);
                connect();
              }}
            >
              Comprobar conexión <ArrowUpRight size={16} />
            </button>
          </section>
        </div>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
