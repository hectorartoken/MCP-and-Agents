import { useEffect, useRef, useState } from "react";
import { checkConnection, getAgentAnswer, sendMessage } from "./api.js";

const DEFAULT_API_URL =
  import.meta.env.VITE_LANGGRAPH_API_URL || "http://127.0.0.1:2024";
const DEFAULT_ASSISTANT =
  import.meta.env.VITE_LANGGRAPH_ASSISTANT_ID || "tesis_langgraph_agent";
const SETTINGS_KEY = "react-agent-ui-settings";
const MAX_IMAGE_SIZE = 15 * 1024 * 1024;
const SUGGESTIONS = [
  { icon: "scan", title: "Analiza esta imagen", prompt: "Analiza esta imagen y describe sus características principales." },
  { icon: "info", title: "Inspecciona una imagen", prompt: "Inspecciona la imagen y dime sus dimensiones, formato y tamaño." },
  { icon: "sparkles", title: "Detecta parásitos", prompt: "Detecta los parásitos visibles en esta imagen." },
];

function Icon({ name, size = 20 }) {
  const paths = {
    logo: <><path d="M12 3 21 8v8l-9 5-9-5V8l9-5Z" /><path d="m3.3 7.8 8.7 5 8.7-5M12 13v8" /><path d="m8 5.2 9 5.2" /></>,
    plus: <><path d="M12 5v14M5 12h14" /></>,
    chat: <><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5 8 8 0 0 1-3.5-.8L4 20l1.5-4A7.5 7.5 0 1 1 20 11.5Z" /></>,
    gear: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.7a8 8 0 0 1-1.7 1l-.3 1.8h-2.8l-.3-1.8a8 8 0 0 1-1.7-1l-1.7.7-1.4-2.4L7.3 15a8 8 0 0 1 0-2l-1.4-1.1 1.4-2.4 1.7.7a8 8 0 0 1 1.7-1l.3-1.8h2.8l.3 1.8a8 8 0 0 1 1.7 1l1.7-.7 1.4 2.4-1.4 1.1a8 8 0 0 1-.1 2Z" /></>,
    paperclip: <><path d="m8 12.5 6.7-6.7a3 3 0 0 1 4.2 4.2l-8.5 8.5a5 5 0 0 1-7.1-7.1l8.1-8.1" /></>,
    send: <><path d="m21 3-7.5 18-3.8-7.7L2 9.5 21 3Z" /><path d="M9.7 13.3 21 3" /></>,
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3m8 0h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3" /><circle cx="12" cy="12" r="3" /></>,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
    sparkles: <><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" /><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15ZM5 3l.7 1.8L7.5 5.5l-1.8.7L5 8l-.7-1.8L2.5 5.5l1.8-.7L5 3Z" /></>,
    close: <><path d="m18 6-12 12M6 6l12 12" /></>,
    image: <><rect x="3" y="3" width="18" height="18" rx="3" /><circle cx="8.5" cy="8.5" r="1.5" /><path d="m21 15-5-5L5 21" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
  };

  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {paths[name]}
    </svg>
  );
}

function readSavedSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    return {
      apiUrl: saved.apiUrl || DEFAULT_API_URL,
      assistantId: saved.assistantId || DEFAULT_ASSISTANT,
      workspaceDir: saved.workspaceDir || "",
    };
  } catch {
    return {
      apiUrl: DEFAULT_API_URL,
      assistantId: DEFAULT_ASSISTANT,
      workspaceDir: "",
    };
  }
}

function fileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const value = String(reader.result || "");
      const comma = value.indexOf(",");
      if (comma < 0) {
        reject(new Error("No se pudo leer la imagen."));
        return;
      }
      resolve(value.slice(comma + 1));
    };
    reader.onerror = () => reject(new Error("No se pudo leer la imagen."));
    reader.readAsDataURL(file);
  });
}

function App() {
  const [settings, setSettings] = useState(readSavedSettings);
  const [draftSettings, setDraftSettings] = useState(settings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [connection, setConnection] = useState("unknown");
  const [messages, setMessages] = useState([]);
  const [threadId, setThreadId] = useState("");
  const [draft, setDraft] = useState("");
  const [attachment, setAttachment] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const fileInput = useRef(null);
  const messageList = useRef(null);
  const composer = useRef(null);

  useEffect(() => {
    messageList.current?.scrollTo({
      top: messageList.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, busy]);

  useEffect(() => {
    if (!notice) return undefined;
    const timeout = window.setTimeout(() => setNotice(""), 3000);
    return () => window.clearTimeout(timeout);
  }, [notice]);

  useEffect(() => {
    function handleShortcut(event) {
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key.toLowerCase() === "k"
      ) {
        event.preventDefault();
        if (busy) return;
        setMessages([]);
        setThreadId("");
        setDraft("");
        setAttachment(null);
        setError("");
        composer.current?.focus();
      }
    }

    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [busy]);

  async function handleConnectionCheck() {
    setConnection("checking");
    setError("");
    try {
      await checkConnection(settings.apiUrl);
      setConnection("connected");
    } catch (requestError) {
      setConnection("disconnected");
      setError(
        `${requestError.message} Comprueba que LangGraph esté iniciado y que la URL sea correcta.`,
      );
    }
  }

  function saveSettings(event) {
    event.preventDefault();
    const nextSettings = {
      apiUrl: draftSettings.apiUrl.trim().replace(/\/+$/, ""),
      assistantId: draftSettings.assistantId.trim(),
      workspaceDir: draftSettings.workspaceDir.trim(),
    };

    if (!nextSettings.apiUrl || !nextSettings.assistantId) {
      setError("La URL del API y el identificador del agente son obligatorios.");
      return;
    }

    localStorage.setItem(SETTINGS_KEY, JSON.stringify(nextSettings));
    setSettings(nextSettings);
    setSettingsOpen(false);
    setThreadId("");
    setMessages([]);
    setConnection("unknown");
    setError("");
    setNotice("Configuración guardada.");
  }

  function startNewChat() {
    if (busy) return;
    setMessages([]);
    setThreadId("");
    setDraft("");
    setAttachment(null);
    setError("");
    setNotice("Conversación nueva lista.");
    composer.current?.focus();
  }

  function addImage(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Selecciona un archivo de imagen válido.");
      return;
    }
    if (file.size > MAX_IMAGE_SIZE) {
      setError("La imagen debe pesar menos de 15 MB.");
      return;
    }
    setError("");
    setAttachment({
      file,
      name: file.name,
      mimeType: file.type,
      preview: URL.createObjectURL(file),
    });
  }

  async function handleSend(event) {
    event?.preventDefault();
    if (busy) return;
    if (!draft.trim() && !attachment) return;

    setBusy(true);
    setError("");
    const userText = draft.trim();
    const currentAttachment = attachment;
    const imagePreview = currentAttachment?.preview || "";
    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      text: userText || "Analiza la imagen adjunta.",
      imagePreview,
      imageName: currentAttachment?.name || "",
    };

    setMessages((current) => [...current, userMessage]);
    setDraft("");
    setAttachment(null);

    try {
      const image = currentAttachment
        ? {
            name: currentAttachment.name,
            mimeType: currentAttachment.mimeType,
            base64: await fileAsBase64(currentAttachment.file),
          }
        : null;
      const response = await sendMessage({
        ...settings,
        threadId,
        text: userText,
        image,
      });

      setThreadId(response.threadId);
      setConnection("connected");
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          text: getAgentAnswer(response.result),
          history:
            response.result?.values?.history ??
            response.result?.history ??
            [],
        },
      ]);
    } catch (requestError) {
      setConnection("disconnected");
      setError(requestError.message);
    } finally {
      setBusy(false);
      composer.current?.focus();
    }
  }

  function handleComposerKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSend();
    }
  }

  function chooseSuggestion(prompt) {
    setDraft(prompt);
    composer.current?.focus();
  }

  function openSettings() {
    if (busy) return;
    setDraftSettings(settings);
    setSettingsOpen(true);
  }

  const isEmpty = messages.length === 0;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Icon name="logo" size={23} /></div>
          <div>
            <div className="brand-name">micro<span>scope</span></div>
            <div className="brand-caption">AGENT WORKSPACE</div>
          </div>
        </div>

        <button className="new-chat-button" onClick={startNewChat} disabled={busy}>
          <Icon name="plus" size={18} />
          <span>Nueva conversación</span>
          <kbd>⌘ K</kbd>
        </button>

        <div className="sidebar-section-label">ESPACIO DE TRABAJO</div>
        <div className="sidebar-current">
          <div className="current-icon"><Icon name="chat" size={17} /></div>
          <div className="current-copy">
            <span>Agente de imágenes</span>
            <small>{isEmpty ? "Nueva sesión" : "Sesión actual"}</small>
          </div>
          <span className="active-dot" />
        </div>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <div className={`connection-indicator ${connection}`} />
            <div className="connection-copy">
              <span>{connectionLabel(connection)}</span>
              <small>Servidor LangGraph</small>
            </div>
            <button
              className="icon-button sidebar-refresh"
              onClick={handleConnectionCheck}
              aria-label="Comprobar conexión"
              title="Comprobar conexión"
            >
              <Icon name="arrow" size={16} />
            </button>
          </div>
          <div className="sidebar-footer">
            <div className="avatar">MA</div>
            <div className="profile-copy">
              <span>Microscopy Agent</span>
              <small>Procesamiento visual</small>
            </div>
            <button
              className="icon-button settings-shortcut"
              onClick={openSettings}
              aria-label="Abrir configuración"
              title="Configuración"
            >
              <Icon name="gear" size={18} />
            </button>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <strong>Agente de imágenes</strong>
          </div>
          <div className="topbar-actions">
            <div className={`server-badge ${connection}`}>
              <span className="server-badge-dot" />
              {connectionLabel(connection)}
            </div>
            <button
              className="icon-button top-settings"
              onClick={openSettings}
              aria-label="Configuración del agente"
              title="Configuración"
            >
              <Icon name="gear" size={19} />
            </button>
          </div>
        </header>

        <section className="conversation">
          {isEmpty ? (
            <div className="welcome-content">
              <div className="welcome-eyebrow">
                <span className="eyebrow-line" />
                ANÁLISIS VISUAL INTELIGENTE
              </div>
              <div className="welcome-icon">
                <Icon name="scan" size={31} />
                <span className="welcome-icon-sparkle"><Icon name="sparkles" size={15} /></span>
              </div>
              <h1>¿Qué imagen<br /><span>exploramos hoy?</span></h1>
              <p className="welcome-description">
                Analiza, transforma y detecta detalles en tus imágenes.
                <br className="desktop-break" /> Cuéntame qué necesitas o adjunta una imagen para empezar.
              </p>

              <div className="suggestion-grid">
                {SUGGESTIONS.map((suggestion) => (
                  <button
                    className="suggestion-card"
                    key={suggestion.title}
                    onClick={() => chooseSuggestion(suggestion.prompt)}
                  >
                    <span className="suggestion-icon"><Icon name={suggestion.icon} size={19} /></span>
                    <span className="suggestion-copy">
                      <strong>{suggestion.title}</strong>
                      <small>{suggestion.prompt}</small>
                    </span>
                    <span className="suggestion-arrow"><Icon name="arrow" size={16} /></span>
                  </button>
                ))}
              </div>
              <div className="welcome-note">
                <span className="note-dot" />
                Las herramientas trabajan con imágenes de tu entorno
              </div>
            </div>
          ) : (
            <div className="message-list" ref={messageList} aria-live="polite">
              <div className="conversation-date"><span>CONVERSACIÓN ACTUAL</span></div>
              {messages.map((message) => (
                <article className={`message-row ${message.role}`} key={message.id}>
                  {message.role === "assistant" && (
                    <div className="message-avatar"><Icon name="logo" size={17} /></div>
                  )}
                  <div className="message-content">
                    <div className="message-author">
                      {message.role === "user" ? "Tú" : "Microscopy Agent"}
                      {message.role === "assistant" && <span className="assistant-label">AGENTE</span>}
                    </div>
                    <div className="message-bubble">
                      {message.imagePreview && (
                        <div className="message-image">
                          <img src={message.imagePreview} alt={message.imageName || "Imagen adjunta"} />
                          <span><Icon name="image" size={14} />{message.imageName}</span>
                        </div>
                      )}
                      <p>{message.text}</p>
                      {message.history?.length > 0 && (
                        <div className="tool-summary">
                          <Icon name="check" size={14} />
                          {message.history.filter((step) => step?.action?.tool_name).length} acciones completadas
                        </div>
                      )}
                    </div>
                  </div>
                  {message.role === "user" && <div className="user-avatar">T</div>}
                </article>
              ))}
              {busy && (
                <div className="message-row assistant">
                  <div className="message-avatar"><Icon name="logo" size={17} /></div>
                  <div className="message-content">
                    <div className="message-author">Microscopy Agent <span className="assistant-label">AGENTE</span></div>
                    <div className="thinking-bubble"><span /><span /><span /><small>Analizando tu solicitud</small></div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <div className="composer-area">
          {error && (
            <div className="error-banner" role="alert">
              <Icon name="info" size={17} />
              <span>{error}</span>
              <button onClick={() => setError("")} aria-label="Cerrar aviso"><Icon name="close" size={16} /></button>
            </div>
          )}
          {notice && <div className="toast-message" role="status">{notice}</div>}
          {attachment && (
            <div className="attachment-preview">
              <img src={attachment.preview} alt={`Vista previa de ${attachment.name}`} />
              <div><strong>{attachment.name}</strong><small>{formatBytes(attachment.file.size)}</small></div>
              <button
                className="icon-button"
                onClick={() => setAttachment(null)}
                aria-label="Quitar imagen"
              ><Icon name="close" size={17} /></button>
            </div>
          )}
          <form className="composer" onSubmit={handleSend}>
            <textarea
              ref={composer}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Escribe tu mensaje..."
              aria-label="Escribe tu mensaje"
              rows={2}
              disabled={busy}
            />
            <div className="composer-toolbar">
              <div className="composer-tools">
                <input
                  ref={fileInput}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(event) => {
                    addImage(event.target.files?.[0]);
                    event.target.value = "";
                  }}
                />
                <button
                  type="button"
                  className={`attach-button ${attachment ? "has-attachment" : ""}`}
                  onClick={() => fileInput.current?.click()}
                  disabled={busy}
                >
                  <Icon name="paperclip" size={17} />
                  <span>{attachment ? "Cambiar imagen" : "Adjuntar imagen"}</span>
                </button>
                {settings.workspaceDir && (
                  <span className="workspace-chip" title={settings.workspaceDir}>
                    <Icon name="image" size={14} /> Workspace configurado
                  </span>
                )}
              </div>
              <div className="composer-send-area">
                <span className="keyboard-hint">Shift + Enter para nueva línea</span>
                <button
                  type="submit"
                  className="send-button"
                  disabled={busy || (!draft.trim() && !attachment)}
                  aria-label="Enviar mensaje"
                >
                  {busy ? <span className="send-spinner" /> : <Icon name="send" size={17} />}
                  <span>Enviar</span>
                </button>
              </div>
            </div>
          </form>
          <div className="disclaimer">
            <Icon name="sparkles" size={13} />
            El agente puede cometer errores. Verifica los resultados importantes.
          </div>
        </div>
      </main>

      {settingsOpen && (
        <div className="modal-backdrop" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setSettingsOpen(false);
        }}>
          <section className="settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
            <div className="modal-header">
              <div>
                <span className="modal-kicker">PREFERENCIAS</span>
                <h2 id="settings-title">Configuración del agente</h2>
              </div>
              <button className="icon-button" onClick={() => setSettingsOpen(false)} aria-label="Cerrar configuración">
                <Icon name="close" size={19} />
              </button>
            </div>
            <form onSubmit={saveSettings}>
              <label className="form-field">
                <span>URL del servidor LangGraph</span>
                <input
                  type="url"
                  value={draftSettings.apiUrl}
                  onChange={(event) => setDraftSettings({ ...draftSettings, apiUrl: event.target.value })}
                  placeholder="http://127.0.0.1:2024"
                  required
                />
                <small>Dirección del API de desarrollo de LangGraph.</small>
              </label>
              <label className="form-field">
                <span>Identificador del agente</span>
                <input
                  value={draftSettings.assistantId}
                  onChange={(event) => setDraftSettings({ ...draftSettings, assistantId: event.target.value })}
                  placeholder="tesis_langgraph_agent"
                  required
                />
              </label>
              <label className="form-field">
                <span>Workspace de imágenes <em>opcional</em></span>
                <input
                  value={draftSettings.workspaceDir}
                  onChange={(event) => setDraftSettings({ ...draftSettings, workspaceDir: event.target.value })}
                  placeholder="C:\\ruta\\a\\mis-imagenes"
                />
                <small>Ruta accesible desde el equipo que ejecuta LangGraph, no desde el navegador.</small>
              </label>
              <div className="modal-actions">
                <button type="button" className="cancel-button" onClick={() => setSettingsOpen(false)}>Cancelar</button>
                <button type="submit" className="save-button">Guardar configuración</button>
              </div>
            </form>
          </section>
        </div>
      )}
    </div>
  );
}

function connectionLabel(status) {
  if (status === "connected") return "Conectado";
  if (status === "checking") return "Conectando";
  if (status === "disconnected") return "Sin conexión";
  return "Sin verificar";
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default App;
