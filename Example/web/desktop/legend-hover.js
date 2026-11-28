// Place this group in the same viewBox as the chart image and tooltip overlay.
let legendOverlaySequence = 0;

function attachLegendHighlight(overlay, {legend, marks}) {
  if (!legend?.length) return;
  const prefix = `legend-highlight-${++legendOverlaySequence}`;
  const shape = (tag, attrs = {}) => {
    const node = overlay.ownerDocument.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    return node;
  };
  const rect = ([x, y, width, height]) => shape('rect', {x, y, width, height});
  const group = shape('g', {'aria-label': 'Chart legend', role: 'group'});
  const defs = shape('defs');
  const outlines = shape('g', {fill: 'none', 'pointer-events': 'none', 'aria-hidden': 'true'});
  const clips = new Map();
  const rows = new Map();
  const marksBySeries = new Map();
  for (const mark of marks) {
    if (!marksBySeries.has(mark.series)) marksBySeries.set(mark.series, []);
    marksBySeries.get(mark.series).push(mark);
  }
  let hovered, focused;
  function update() {
    const active = hovered ?? focused;
    for (const [entry, row] of rows) row.setAttribute('fill-opacity', entry === active ? '0.10' : '0');
    outlines.replaceChildren();
    for (const series of active?.series ?? []) {
      for (const mark of marksBySeries.get(series) ?? []) {
        const hit = mark.hit_region;
        const attrs = {d: hit.d, 'vector-effect': 'non-scaling-stroke'};
        if (hit.clip_bounds) {
          const key = hit.clip_bounds.join(' ');
          if (!clips.has(key)) {
            const clip = shape('clipPath', {id: `${prefix}-${clips.size}`});
            clip.append(rect(hit.clip_bounds));
            defs.append(clip);
            clips.set(key, clip.id);
          }
          attrs['clip-path'] = `url(#${clips.get(key)})`;
        }
        const path = shape('g', {'data-mark': mark.id, 'data-series': series});
        path.append(shape('path', {...attrs, stroke: '#fff', 'stroke-width': 3.2}),
                    shape('path', {...attrs, stroke: '#173228', 'stroke-width': 1.35}));
        outlines.append(path);
      }
    }
  }
  group.append(defs, outlines);
  for (const entry of legend) {
    const row = rect(entry.bounds);
    row.setAttribute('class', 'legend-highlight-row');
    row.setAttribute('fill', '#1f4d3a');
    row.setAttribute('fill-opacity', '0');
    row.setAttribute('tabindex', '0');
    row.setAttribute('role', 'img');
    row.setAttribute('aria-label', `Highlight ${entry.label}`);
    row.setAttribute('data-legend-row', entry.id);
    row.addEventListener('pointerenter', () => { hovered = entry; update(); });
    row.addEventListener('pointerleave', () => { hovered = null; update(); });
    row.addEventListener('focus', () => { focused = row.matches(':focus-visible') ? entry : null; update(); });
    row.addEventListener('blur', () => { focused = null; update(); });
    rows.set(entry, row);
    group.append(row);
  }
  overlay.append(group);
}
