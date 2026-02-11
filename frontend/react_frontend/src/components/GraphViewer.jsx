import React, { useEffect, useRef } from 'react'
import cytoscape from 'cytoscape'

export default function GraphViewer({ walletId, apiBase }){
  const ref = useRef(null)
  const cyRef = useRef(null)

  useEffect(() => {
    if(!ref.current) return
    cyRef.current = cytoscape({ container: ref.current, elements: [], style: [
      { selector: 'node', style: { 'label': 'data(label)', 'width': 20, 'height': 20 } },
      { selector: 'edge', style: { 'curve-style': 'bezier', 'target-arrow-shape': 'triangle' } }
    ]})
  }, [])

  useEffect(() => {
    if(!cyRef.current) return
    const cy = cyRef.current
    cy.elements().remove()
    if(!walletId) return
    // fetch k-hop evidence via API /score and draw nodes (API returns evidence_khop list)
    fetch(`${apiBase}/score`, {method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({wallet_id: walletId, k:2})})
      .then(r=>r.json()).then(js => {
        const neigh = js.evidence_khop || []
        // create star-like edges for visualization using the returned list (no full edges present)
        neigh.forEach((n, i) => cy.add({ group: 'nodes', data: { id: n, label: String(n) } }))
        for(let i=0;i<neigh.length;i++){
          cy.add({ group:'edges', data: { id: `e${i}`, source: walletId, target: neigh[i] } })
        }
        cy.layout({ name: 'cose' }).run()
      }).catch(e=>console.error(e))
  }, [walletId, apiBase])

  return <div ref={ref} style={{width: '100%', height: 500}} />
}