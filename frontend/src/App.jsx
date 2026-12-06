import { useState, useEffect, useRef } from 'react'
import './index.css'

const API_BASE = '/api'

function App() {
  // ── System State ────────────────────────────────────────
  const [status, setStatus] = useState(null)
  const [exampleQuestions, setExampleQuestions] = useState([])
  const [faqEntries, setFaqEntries] = useState([])
  const [threshold, setThreshold] = useState(0.28)
  const [topK, setTopK] = useState(4)
  const [isRebuilding, setIsRebuilding] = useState(false)
  const [toast, setToast] = useState(null)

  // ── Chat State ──────────────────────────────────────────
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: 'Hello! I\'m the Nullclass Support Assistant. Ask me anything about our data science courses, virtual internships, EMI options, prerequisites, or technical doubts.',
      sources: [],
      score: null
    }
  ])
  const [input, setInput] = useState('')
  const [isGenerating, setIsGenerating] = useState(false)
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  // ── Fetch system status on mount ────────────────────────
  useEffect(() => {
    fetch(`${API_BASE}/status`)
      .then(r => r.json())
      .then(data => {
        setStatus(data)
        setThreshold(data.similarity_threshold)
        setTopK(data.top_k)
      })
      .catch(() => setStatus({ is_online: false, faq_count: 0, faiss_loaded: false }))

    fetch(`${API_BASE}/example-questions`)
      .then(r => r.json())
      .then(data => setExampleQuestions(data.questions || []))
      .catch(() => {})

    fetch(`${API_BASE}/dataset`)
      .then(r => r.json())
      .then(data => setFaqEntries(data.entries || []))
      .catch(() => {})
  }, [])

  // ── Auto-scroll on new messages ─────────────────────────
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // ── Show toast ──────────────────────────────────────────
  const showToast = (msg, duration = 2500) => {
    setToast(msg)
    setTimeout(() => setToast(null), duration)
  }

  // ── Send message ────────────────────────────────────────
  const sendMessage = async (text) => {
    const trimmed = (text || input).trim()
    if (!trimmed || isGenerating) return

    // Add user message
    setMessages(prev => [...prev, { role: 'user', content: trimmed, sources: [], score: null }])
    setInput('')
    setIsGenerating(true)

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: trimmed, threshold, top_k: topK })
      })

      const data = await res.json()

      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.response || 'No response received.',
        sources: data.sources || [],
        score: data.top_score,
        mode: data.mode
      }])
    } catch (err) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: '⚠️ Could not reach the server. Make sure the Flask API is running on port 5000.',
        sources: [],
        score: null
      }])
    } finally {
      setIsGenerating(false)
      inputRef.current?.focus()
    }
  }

  // ── Clear chat ──────────────────────────────────────────
  const clearChat = async () => {
    try { await fetch(`${API_BASE}/reset`, { method: 'POST' }) } catch {}
    setMessages([{
      role: 'assistant',
      content: 'Chat cleared! How can I help you today?',
      sources: [],
      score: null
    }])
    showToast('💬 Conversation cleared')
  }

  // ── Rebuild KB ──────────────────────────────────────────
  const rebuildKB = async () => {
    setIsRebuilding(true)
    try {
      const res = await fetch(`${API_BASE}/rebuild`, { method: 'POST' })
      const data = await res.json()
      if (data.status === 'ok') {
        showToast('✅ Knowledge base rebuilt successfully!')
        // Refresh status
        const s = await fetch(`${API_BASE}/status`).then(r => r.json())
        setStatus(s)
      } else {
        showToast('❌ Rebuild failed: ' + data.message)
      }
    } catch {
      showToast('❌ Server unreachable')
    } finally {
      setIsRebuilding(false)
    }
  }

  // ── Submit feedback ─────────────────────────────────────
  const submitFeedback = async (type) => {
    try {
      await fetch(`${API_BASE}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback: type })
      })
      showToast(type === 'helpful' ? '👍 Thanks for the feedback!' : '👎 We\'ll improve our responses')
    } catch {}
  }

  return (
    <div className="app-layout">
      {/* ═══════════════ SIDEBAR ═══════════════ */}
      <aside className="sidebar">
        {/* Brand */}
        <div className="sidebar-brand">
          <div className="sidebar-brand-icon">🎓</div>
          <div>
            <h2>Nullclass Support</h2>
            <p>RAG-Powered AI Assistant</p>
          </div>
        </div>

        <hr className="divider" />

        {/* Status */}
        <h3>System Status</h3>
        <div className={`status-badge ${status?.is_online ? 'online' : 'offline'}`}>
          <span className={`status-dot ${status?.is_online ? 'online' : 'offline'}`}></span>
          {status?.is_online
            ? `Online (${status?.provider === 'groq' ? 'Groq' : 'OpenAI'} RAG)`
            : 'Offline (TF-IDF Fallback)'}
        </div>

        {/* Metrics */}
        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-label">FAQ Entries</div>
            <div className="metric-value">{status?.faq_count || '...'}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">FAISS Index</div>
            <div className="metric-value" style={{ fontSize: '0.95rem' }}>
              {status?.faiss_loaded ? '✅ Loaded' : '⏳ Pending'}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Chat Model</div>
            <div className="metric-value" style={{ fontSize: '0.82rem' }}>
              {status?.chat_model || '—'}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Embeddings</div>
            <div className="metric-value" style={{ fontSize: '0.72rem' }}>
              {status?.embed_model || '—'}
            </div>
          </div>
        </div>

        <hr className="divider" />

        {/* Controls */}
        <h3>Controls</h3>

        <div className="slider-group">
          <div className="slider-label">
            <span>Similarity Threshold</span>
            <span className="slider-value">{threshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min="0.10"
            max="0.90"
            step="0.01"
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
          />
        </div>

        <div className="slider-group">
          <div className="slider-label">
            <span>Top-K Documents</span>
            <span className="slider-value">{topK}</span>
          </div>
          <input
            type="range"
            min="1"
            max="8"
            step="1"
            value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value))}
          />
        </div>

        <div className="sidebar-btn-group">
          <button className="sidebar-btn" onClick={clearChat}>
            🧹 Clear Chat
          </button>
          <button
            className="sidebar-btn"
            onClick={rebuildKB}
            disabled={isRebuilding}
          >
            {isRebuilding ? '⏳ Building...' : '🔄 Rebuild KB'}
          </button>
        </div>

        <hr className="divider" />

        {/* All 76 Frequently Asked Questions */}
        <h3>💡 Frequently Asked Questions ({faqEntries.length || exampleQuestions.length})</h3>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '340px', overflowY: 'auto', paddingRight: '4px' }}>
          {(faqEntries.length > 0
            ? faqEntries.map((entry, i) => ({ label: `${i + 1}. ${entry.prompt}`, query: entry.prompt }))
            : exampleQuestions.map((q, i) => ({ label: `${i + 1}. ${q}`, query: q }))
          ).map((item, i) => (
            <button
              key={i}
              className="example-btn"
              onClick={() => sendMessage(item.query)}
              title={item.query}
            >
              {item.label}
            </button>
          ))}
        </div>
      </aside>

      {/* ═══════════════ MAIN AREA ═══════════════ */}
      <main className="main-area">
        <div className="main-header">
          <h1 className="main-title">🎓 Nullclass Student Support</h1>
          <p className="subtitle">
            Ask questions about courses, EMI options, internships, job assistance, Power BI, Excel, SQL, and more.
          </p>
        </div>

        {!status?.is_online && (
          <div className="banner-info">
            ℹ️ <strong>Offline Mode Active</strong> — Using local TF-IDF + LSA semantic retrieval with verified FAQ responses. Set an OpenAI API key for enhanced RAG.
          </div>
        )}

        {/* Chat Messages */}
        <div className="chat-messages">
          {messages.map((msg, idx) => (
            <ChatMessage
              key={idx}
              message={msg}
              index={idx}
              onFeedback={submitFeedback}
            />
          ))}

          {isGenerating && (
            <div className="chat-message assistant-message">
              <div className="chat-avatar ai-avatar">AI</div>
              <div className="chat-content">
                <div className="typing-indicator">
                  <span className="typing-dot"></span>
                  <span className="typing-dot"></span>
                  <span className="typing-dot"></span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </main>

      {/* ═══════════════ CHAT INPUT BAR ═══════════════ */}
      <div className="chat-input-bar">
        <div className="chat-input-inner">
          <input
            ref={inputRef}
            type="text"
            placeholder="Ask a question about our courses, internships, or technical doubts..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') sendMessage() }}
            disabled={isGenerating}
          />
          <button
            className="send-btn"
            onClick={() => sendMessage()}
            disabled={!input.trim() || isGenerating}
            title="Send message"
          >
            ➤
          </button>
        </div>
      </div>

      {/* ═══════════════ TOAST ═══════════════ */}
      {toast && <div className="toast">{toast}</div>}
    </div>
  )
}


/* ═══════════════════════ CHAT MESSAGE COMPONENT ═══════════════════════ */
function ChatMessage({ message, index, onFeedback }) {
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const [feedbackGiven, setFeedbackGiven] = useState(null)
  const isUser = message.role === 'user'
  const isAssistant = message.role === 'assistant'

  const handleFeedback = (type) => {
    setFeedbackGiven(type)
    onFeedback(type)
  }

  return (
    <div className={`chat-message ${isUser ? 'user-message' : 'assistant-message'}`}>
      <div className={`chat-avatar ${isUser ? 'user-avatar' : 'ai-avatar'}`}>
        {isUser ? 'YOU' : 'AI'}
      </div>
      <div className="chat-content">
        <FormattedContent content={message.content} />

        {/* Sources expander */}
        {isAssistant && message.sources && message.sources.length > 0 && (
          <div className="sources-expander">
            <button
              className="sources-toggle"
              onClick={() => setSourcesOpen(!sourcesOpen)}
            >
              <span>🔍 Retrieved Sources ({message.sources.length})</span>
              <span>{sourcesOpen ? '▲' : '▼'}</span>
            </button>
            {sourcesOpen && (
              <div className="sources-body">
                {message.sources.map((s, i) => (
                  <div key={i} className="source-item">
                    <strong>FAQ:</strong> {s.prompt}
                    <span className="source-score">
                      Score: {s.score?.toFixed(3)}
                    </span>
                    <span style={{ color: 'var(--text-muted)', marginLeft: '0.4rem', fontSize: '0.75rem' }}>
                      {s.source}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Feedback buttons (skip greeting) */}
        {isAssistant && index > 0 && (
          <div className="feedback-row">
            <button
              className={`feedback-btn ${feedbackGiven === 'helpful' ? 'active' : ''}`}
              onClick={() => handleFeedback('helpful')}
              disabled={feedbackGiven !== null}
            >
              👍
            </button>
            <button
              className={`feedback-btn ${feedbackGiven === 'not_helpful' ? 'active' : ''}`}
              onClick={() => handleFeedback('not_helpful')}
              disabled={feedbackGiven !== null}
            >
              👎
            </button>
          </div>
        )}
      </div>
    </div>
  )
}


/* ═══════════════════════ FORMATTED CONTENT ═══════════════════════ */
function FormattedContent({ content }) {
  if (!content) return null

  // Parse markdown-like formatting
  const lines = content.split('\n')
  const elements = []
  let listItems = null
  let listType = null

  const flushList = (keyPrefix) => {
    if (!listItems) return
    if (listType === 'ul') {
      elements.push(<ul key={`${keyPrefix}-ul`}>{listItems.map((item, i) => <li key={i}>{item}</li>)}</ul>)
    } else {
      elements.push(<ol key={`${keyPrefix}-ol`}>{listItems.map((item, i) => <li key={i}>{item}</li>)}</ol>)
    }
    listItems = null
    listType = null
  }

  lines.forEach((rawLine, i) => {
    const trimmed = rawLine.trim()
    if (!trimmed) { flushList(`l-${i}`); return }

    if (trimmed.startsWith('### ')) {
      flushList(`l-${i}`)
      elements.push(<h4 key={`h-${i}`}>{renderInline(trimmed.slice(4))}</h4>)
      return
    }
    if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
      flushList(`l-${i}`)
      const text = trimmed.startsWith('## ') ? trimmed.slice(3) : trimmed.slice(2)
      elements.push(<h3 key={`h-${i}`}>{renderInline(text)}</h3>)
      return
    }

    if (trimmed.startsWith('- ') || trimmed.startsWith('* ') || trimmed.startsWith('• ')) {
      if (listType !== 'ul') { flushList(`l-${i}`); listItems = []; listType = 'ul' }
      listItems.push(renderInline(trimmed.slice(2)))
      return
    }

    const numMatch = trimmed.match(/^(\d+)\.\s+(.*)$/)
    if (numMatch) {
      if (listType !== 'ol') { flushList(`l-${i}`); listItems = []; listType = 'ol' }
      listItems.push(renderInline(numMatch[2]))
      return
    }

    flushList(`l-${i}`)
    elements.push(<p key={`p-${i}`}>{renderInline(trimmed)}</p>)
  })

  flushList('end')
  return <div className="formatted-output">{elements}</div>
}

function renderInline(text) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g)
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4)
      return <strong key={i}>{part.slice(2, -2)}</strong>
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2)
      return <code key={i}>{part.slice(1, -1)}</code>
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2)
      return <em key={i}>{part.slice(1, -1)}</em>
    return <span key={i}>{part}</span>
  })
}

export default App
