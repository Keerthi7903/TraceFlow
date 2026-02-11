import React, { useEffect, useState } from 'react'
import axios from 'axios'
import GraphViewer from './components/GraphViewer'

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000'

export default function App(){
  const [topk, setTopk] = useState([])
  const [selected, setSelected] = useState(null)
  const [explanation, setExplanation] = useState(null)

  useEffect(() => {
    fetchTopk(25)
  }, [])

  async function fetchTopk(k=25){
    try{
      const res = await axios.post(`${API_BASE}/topk`, {k})
      setTopk(res.data.topk || [])
    }catch(err){
      console.error(err)
      setTopk([])
    }
  }

  async function inspect(wallet_id){
    setSelected(wallet_id)
    try{
      const r = await axios.post(`${API_BASE}/explain`, {wallet_id, method: 'gnnexplainer'})
      setExplanation(r.data)
    }catch(err){
      console.error(err)
      setExplanation({error: String(err)})
    }
  }

  return (
    <div className="app">
      <header>
        <h1>TraceFlow - Compliance Demo</h1>
      </header>
      <div className="layout">
        <aside className="side">
          <h3>Top suspicious wallets</h3>
          <ul>
            {topk.map(t => (
              <li key={t.wallet_id}>
                <button onClick={() => inspect(t.wallet_id)}>{t.wallet_id} ({t.score.toFixed(3)})</button>
              </li>
            ))}
          </ul>
        </aside>
        <main className="main">
          <section>
            <h3>Inspector</h3>
            {selected ? <div><strong>{selected}</strong></div> : <div>Select a wallet</div>}
            <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify(explanation, null, 2)}</pre>
          </section>
          <section>
            <GraphViewer walletId={selected} apiBase={API_BASE} />
          </section>
        </main>
      </div>
    </div>
  )
}