import { useEffect, useState } from "react";

const SUGGESTIONS = [
  "Where is my order ORD-1001?",
  "How do I return an item?",
  "My payment failed, what now?",
];

const TOOL_LABELS = {
  get_order_status: "Checked order status",
  list_my_orders: "Listed your orders",
  create_support_ticket: "Created support ticket",
  search_knowledge_base: "Searched FAQ",
};

function formatToolLabel(name) {
  return TOOL_LABELS[name] || name.replace(/_/g, " ");
}

function getErrorFeedback(status, detail = "") {
  if (status === null) {
    return {
      level: "error",
      text: "The assistant service isn't reachable. Make sure the API is running.",
    };
  }
  if (status === 401) {
    return {
      level: "error",
      text: "The API key is missing or wrong. Check API_KEY in your .env file.",
    };
  }
  if (status === 403) {
    return {
      level: "info",
      text: detail || "That question is outside customer support scope.",
    };
  }
  if (status === 409) {
    return {
      level: "info",
      text: "That request is still processing. Please wait a few seconds.",
    };
  }
  if (status === 429) {
    return {
      level: "error",
      text: "You're sending messages too quickly, or today's limit is reached. Try again shortly.",
    };
  }
  return {
    level: "error",
    text: detail || `Unexpected error from assistant service (HTTP ${status}).`,
  };
}

export default function App() {
  const [userId, setUserId] = useState("demo-customer");
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const [messages, setMessages] = useState([]);
  const [memories, setMemories] = useState([]);
  const [lastTrace, setLastTrace] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState(null);
  const [pendingRetry, setPendingRetry] = useState(null);

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      setBackendOnline(res.ok);
    } catch {
      setBackendOnline(false);
    }
  }

  async function refreshMemories(targetUserId) {
    if (!targetUserId.trim()) {
      setMemories([]);
      return;
    }
    try {
      const res = await fetch(`/api/users/${encodeURIComponent(targetUserId)}/memories`);
      if (res.ok) {
        const data = await res.json();
        setMemories(data.memories || []);
      }
    } catch {
      setMemories([]);
    }
  }

  useEffect(() => {
    refreshHealth();
    const timer = setInterval(refreshHealth, 15000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    refreshMemories(userId);
  }, [userId]);

  function handleNewConversation() {
    setUserId("");
    setMemories([]);
    setSessionId(crypto.randomUUID());
    setMessages([]);
    setLastTrace(null);
    setNotice(null);
    setPendingRetry(null);
  }

  async function handleForgetMemory(memoryId) {
    try {
      const res = await fetch(
        `/api/users/${encodeURIComponent(userId)}/memories/${memoryId}`,
        { method: "DELETE" }
      );
      if (res.ok) {
        refreshMemories(userId);
      }
    } catch {
      // Ignore transient delete errors
    }
  }

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;

    const idemKey =
      pendingRetry && pendingRetry.message === trimmed
        ? pendingRetry.key
        : crypto.randomUUID();

    setNotice(null);
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Idempotency-Key": idemKey,
        },
        body: JSON.stringify({
          user_id: userId.trim() || "demo-customer",
          session_id: sessionId,
          message: trimmed,
        }),
      });

      if (!res.ok) {
        let detail = "";
        try {
          const errData = await res.json();
          detail = errData.detail || errData.reply || "";
        } catch {
          detail = "";
        }
        if ([409, 429, 500, 503].includes(res.status)) {
          setPendingRetry({ message: trimmed, key: idemKey });
        } else {
          setPendingRetry(null);
        }
        setNotice(getErrorFeedback(res.status, detail));
        return;
      }

      setPendingRetry(null);
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.reply,
          sources: data.sources || [],
          tools_used: data.tools_used || [],
          llm_fallback: Boolean(data.guardrails?.llm_fallback),
        },
      ]);
      setLastTrace(data);
      refreshMemories(userId);
    } catch {
      setPendingRetry({ message: trimmed, key: idemKey });
      setNotice(getErrorFeedback(null));
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    sendMessage(input);
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div>
          <h2 className="sidebar-title">🎧 Support Assistant</h2>
          <p className="sidebar-subtitle">Ask about orders, returns and payments</p>

          <div className="status-row">
            <span className={`status-dot ${backendOnline ? "ok" : "down"}`} />
            <span>{backendOnline ? "Backend online" : "Backend unreachable"}</span>
          </div>

          <label className="field-label" htmlFor="customer-id">
            Customer ID
          </label>
          <input
            id="customer-id"
            className="text-input"
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
          />

          <button className="primary-btn" type="button" onClick={handleNewConversation}>
            New conversation
          </button>

          <hr className="divider" />
          <h3 className="section-title">Your saved details</h3>

          {memories.length === 0 ? (
            <p className="empty-hint">
              Nothing saved yet. The assistant remembers useful details as you chat.
            </p>
          ) : (
            memories.map((mem) => (
              <div key={mem.id} className="memory-card">
                <span className="memory-text">{mem.fact}</span>
                <button
                  type="button"
                  className="forget-btn"
                  onClick={() => handleForgetMemory(mem.id)}
                >
                  Forget
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">support-chatbot-memory v1.0.0</div>
      </aside>

      <main className="main">
        <div className="main-header">
          <h1>Support Assistant</h1>
        </div>

        {messages.length === 0 && (
          <div className="suggestions">
            {SUGGESTIONS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                className="suggestion-btn"
                onClick={() => sendMessage(prompt)}
              >
                {prompt}
              </button>
            ))}
          </div>
        )}

        <div className="chat-list">
          {messages.map((msg, idx) => (
            <div key={idx} className={`msg-row ${msg.role}`}>
              {msg.role === "assistant" && <div className="avatar">🎧</div>}
              <div className={`bubble ${msg.role}`}>
                <div>{msg.content}</div>
                {msg.role === "assistant" && msg.llm_fallback && (
                  <div className="fallback-note">
                    Answered with a limited response because the AI service is busy.
                  </div>
                )}
                {msg.role === "assistant" &&
                  ((msg.sources && msg.sources.length > 0) ||
                    (msg.tools_used && msg.tools_used.length > 0)) && (
                    <div className="chips-row">
                      {(msg.sources || []).map((src) => (
                        <span key={src} className="source-chip">
                          {src}
                        </span>
                      ))}
                      {[...new Set(msg.tools_used || [])].map((tool) => (
                        <span key={tool} className="source-chip">
                          {formatToolLabel(tool)}
                        </span>
                      ))}
                    </div>
                  )}
              </div>
              {msg.role === "user" && <div className="avatar">🙂</div>}
            </div>
          ))}

          {loading && (
            <div className="msg-row assistant">
              <div className="avatar">🎧</div>
              <div className="bubble assistant">Thinking...</div>
            </div>
          )}
        </div>

        {notice && <div className={`notice-box ${notice.level}`}>{notice.text}</div>}

        <form className="composer" onSubmit={handleSubmit}>
          <input
            className="chat-input"
            placeholder="Type your question..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
          />
          <button className="send-btn" type="submit" disabled={loading}>
            Send
          </button>
        </form>

        {lastTrace && (
          <details className="trace-details">
            <summary>Last response details</summary>
            <div className="trace-body">
              <div>
                <strong>Trace ID:</strong>
                <div className="trace-code">{lastTrace.trace_id}</div>
              </div>
              <div>
                <strong>Tools used:</strong>{" "}
                {(lastTrace.tools_used || []).map(formatToolLabel).join(" · ") || "None"}
              </div>
              <div>
                <strong>Guardrails:</strong>{" "}
                {lastTrace.guardrails?.pii_redacted?.length > 0 && (
                  <span className="badge badge-warn">PII redacted</span>
                )}
                {lastTrace.guardrails?.injection_detected && (
                  <span className="badge badge-warn">Injection flagged</span>
                )}
                {lastTrace.guardrails?.llm_fallback && (
                  <span className="badge badge-warn">Fallback used</span>
                )}
                {!lastTrace.guardrails?.pii_redacted?.length &&
                  !lastTrace.guardrails?.injection_detected &&
                  !lastTrace.guardrails?.llm_fallback && (
                    <span className="badge badge-ok">Checks OK</span>
                  )}
              </div>
              <div>
                <strong>Tokens:</strong> input {lastTrace.tokens?.input || 0} · output{" "}
                {lastTrace.tokens?.output || 0}
              </div>
              <div>
                <strong>Estimated cost:</strong> $
                {(lastTrace.est_cost_usd || 0).toFixed(6)} USD
              </div>
              {__LANGSMITH_TRACING__ && (
                <a
                  className="langsmith-link"
                  href={`https://smith.langchain.com/o/default/projects/p/${__LANGSMITH_PROJECT__}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  View in LangSmith →
                </a>
              )}
            </div>
          </details>
        )}
      </main>
    </div>
  );
}
