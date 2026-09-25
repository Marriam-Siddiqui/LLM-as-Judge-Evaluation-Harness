import { useEffect, useMemo, useState } from 'react'
import { loadPipelineData } from './data'

const pipelineInfo = {
  a: { label: 'Pipeline A', detail: 'Vector similarity', tone: 'teal' },
  b: { label: 'Pipeline B', detail: 'BM25 keyword', tone: 'orange' },
}

function average(items, pipeline, metricKey) {
  const values = items.map((item) => item[`${pipeline}Scores`]?.[metricKey === 'faithfulness' ? 0 : 1] ?? 0)
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0
}

function Score({ value }) {
  return <span className={`score score-${value >= 4 ? 'good' : value >= 3 ? 'mid' : 'low'}`}>{value.toFixed(2)}<small>/5</small></span>
}

function App() {
  const [data, setData] = useState({ a: [], b: [] })
  const [selectedId, setSelectedId] = useState(1)
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('all')
  const [showContext, setShowContext] = useState(false)

  useEffect(() => {
    const fetchData = async () => {
      const payload = await loadPipelineData()
      setData(payload)
    }
    fetchData()
  }, [])

  const pipelineData = useMemo(() => {
    const a = (data.a ?? []).map((item, index) => ({
      id: index + 1,
      question: item.question,
      reference: item.reference_answer,
      a: item.generated_answer,
      b: (data.b ?? [])[index]?.generated_answer ?? '',
      context: (item.retrieved_context ?? []).join('\n\n'),
      aScores: [item.judge_scores?.faithfulness ?? 0, item.judge_scores?.relevance ?? 0],
      aReason: item.judge_scores?.reasoning ?? '',
      bScores: [(data.b ?? [])[index]?.judge_scores?.faithfulness ?? 0, (data.b ?? [])[index]?.judge_scores?.relevance ?? 0],
      bReason: (data.b ?? [])[index]?.judge_scores?.reasoning ?? '',
      reference_answer: item.reference_answer,
    }))
    return a
  }, [data])

  const selected = pipelineData.find((item) => item.id === selectedId) ?? pipelineData[0]
  const filtered = useMemo(() => pipelineData.filter((item) => {
    const matchesQuery = item.question.toLowerCase().includes(query.toLowerCase())
    const gap = item.aScores[0] - item.bScores[0]
    const matchesFilter = filter === 'all' || (filter === 'wins' && gap > 0) || (filter === 'gaps' && gap < 0) || (filter === 'ties' && gap === 0)
    return matchesQuery && matchesFilter
  }), [pipelineData, query, filter])

  const metrics = {
    aFaithfulness: average(pipelineData, 'a', 'faithfulness'),
    aRelevance: average(pipelineData, 'a', 'relevance'),
    bFaithfulness: average(pipelineData, 'b', 'faithfulness'),
    bRelevance: average(pipelineData, 'b', 'relevance'),
  }

  const bestPipeline = metrics.aFaithfulness + metrics.aRelevance >= metrics.bFaithfulness + metrics.bRelevance ? 'Pipeline A' : 'Pipeline B'
  const selectedGap = selected ? selected.aScores[0] - selected.bScores[0] : 0

  if (!selected) {
    return <div className="app-shell"><main className="main-content"><h1>Evaluation data unavailable</h1><p>{data.error ?? 'The backend returned no records.'}</p></main></div>
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-mark">RE</div>
        <div className="brand-copy"><strong>RAG Eval</strong><span>Harness / 01</span></div>
        <div className="rail-line" />
        <nav>
          <a className="nav-item active" href="#overview"><span className="nav-icon">01</span>Overview</a>
          <a className="nav-item" href="#questions"><span className="nav-icon">02</span>Questions</a>
          <a className="nav-item" href="#comparison"><span className="nav-icon">03</span>Comparison</a>
        </nav>
        <div className="sidebar-bottom"><span className="status-dot" />Dataset loaded<span className="muted">{pipelineData.length} records</span></div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div><p className="eyebrow">Evaluation workspace</p><h1>Retrieval, under the microscope.</h1></div>
          <div className="topbar-meta"><span className="live-pill"><i /> Live backend</span><span className="date-label">Auto-updating</span></div>
        </header>

        <section className="intro-row" id="overview">
          <div><p className="section-kicker">LLM-as-judge comparison</p><p className="intro-copy">A clear read on how vector similarity and BM25 keyword retrieval hold up against the same golden questions.</p></div>
          <div className="winner-note"><span className="winner-number">{bestPipeline === 'Pipeline A' ? 'A' : 'B'}</span><div><span>Leading overall</span><strong>{bestPipeline}</strong></div></div>
        </section>

        <section className="metric-grid" aria-label="Summary metrics">
          <MetricCard label="A / Faithfulness" value={metrics.aFaithfulness} accent="teal" note="Vector groundedness" />
          <MetricCard label="A / Relevance" value={metrics.aRelevance} accent="teal" note="Question coverage" />
          <MetricCard label="B / Faithfulness" value={metrics.bFaithfulness} accent="orange" note="Keyword groundedness" />
          <MetricCard label="B / Relevance" value={metrics.bRelevance} accent="orange" note="Question coverage" />
        </section>

        <section className="comparison-section" id="comparison">
          <div className="section-heading"><div><p className="section-kicker">Signal check</p><h2>Average score profile</h2></div><span className="scale-label">Scale / 1 to 5</span></div>
          <div className="score-chart">
            {['faithfulness', 'relevance'].map((metric) => <div className="chart-row" key={metric}><span className="chart-label">{metric}</span><div className="bars"><Bar label="Pipeline A" value={metrics[`a${metric[0].toUpperCase()}${metric.slice(1)}`]} tone="teal" /><Bar label="Pipeline B" value={metrics[`b${metric[0].toUpperCase()}${metric.slice(1)}`]} tone="orange" /></div></div>)}
            <div className="chart-scale"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span></div>
          </div>
        </section>

        <section className="workspace-grid" id="questions">
          <div className="results-panel">
            <div className="section-heading results-heading"><div><p className="section-kicker">Golden set / {filtered.length} visible</p><h2>Question results</h2></div><span className="result-count">{pipelineData.length} total</span></div>
            <div className="controls"><label className="search-box"><span>⌕</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search questions" /></label><select value={filter} onChange={(event) => setFilter(event.target.value)}><option value="all">All outcomes</option><option value="wins">A scores higher</option><option value="gaps">B scores higher</option><option value="ties">Tied scores</option></select></div>
            <div className="result-list">{filtered.map((item) => <button className={`result-item ${item.id === selected.id ? 'selected' : ''}`} key={item.id} onClick={() => { setSelectedId(item.id); setShowContext(false) }}><span className="result-index">{String(item.id).padStart(2, '0')}</span><span className="result-question">{item.question}</span><span className={`delta ${item.aScores[0] === item.bScores[0] ? 'neutral' : item.aScores[0] > item.bScores[0] ? 'teal-text' : 'orange-text'}`}>{item.aScores[0] === item.bScores[0] ? '=' : item.aScores[0] > item.bScores[0] ? 'A +' : 'B +'}</span></button>)}</div>
          </div>

          <article className="detail-panel">
            <div className="detail-top"><div><p className="section-kicker">Question {String(selected.id).padStart(2, '0')} / inspection</p><h2>{selected.question}</h2></div><span className={`outcome-badge ${selectedGap === 0 ? 'neutral-badge' : selectedGap > 0 ? 'teal-badge' : 'orange-badge'}`}>{selectedGap === 0 ? 'Matched' : `${selectedGap > 0 ? 'A' : 'B'} leads`}</span></div>
            <div className="answer-grid"><AnswerCard pipeline="a" answer={selected.a} scores={selected.aScores} reasoning={selected.aReason} /><AnswerCard pipeline="b" answer={selected.b} scores={selected.bScores} reasoning={selected.bReason} /></div>
            <div className="reference-block"><div className="block-label"><span>Reference answer</span><span className="verified">Golden / verified</span></div><p>{selected.reference}</p></div>
            <button className="context-toggle" onClick={() => setShowContext((current) => !current)}>{showContext ? 'Hide retrieved context' : 'Show retrieved context'} <span>{showContext ? '−' : '+'}</span></button>
            {showContext && <pre className="context-block">{selected.context}</pre>}
          </article>
        </section>
        <footer>RAG Evaluation Harness <span>•</span> Local analysis surface</footer>
      </main>
    </div>
  )
}

function MetricCard({ label, value, accent, note }) {
  return <div className={`metric-card ${accent}`}><div className="metric-head"><span>{label}</span><span className="metric-dot" /></div><Score value={value} /><p>{note}</p><div className="mini-track"><i style={{ width: `${value / 5 * 100}%` }} /></div></div>
}

function Bar({ label, value, tone }) {
  return <div className="bar-line"><span>{label}</span><div className="bar-track"><i className={tone} style={{ width: `${value / 5 * 100}%` }} /></div><strong>{value.toFixed(2)}</strong></div>
}

function AnswerCard({ pipeline, answer, scores, reasoning }) {
  const info = pipelineInfo[pipeline]
  return <div className={`answer-card ${info.tone}`}><div className="answer-head"><span className="pipeline-tag">{info.label}</span><span>{info.detail}</span></div><p className="answer-copy">{answer}</p><div className="answer-scores"><span>Faithfulness <b>{scores[0]}/5</b></span><span>Relevance <b>{scores[1]}/5</b></span></div><p className="reasoning">{reasoning}</p></div>
}

export default App
