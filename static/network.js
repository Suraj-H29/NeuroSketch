// Schematic connections between contiguous groups. Nodes show actual group
// maxima and softmax outputs. No sampling or fabricated edge weights.
const svg = document.querySelector('#graph');
const inspection = document.querySelector('#inspection span');
const help = inspection.textContent;
const labels = [...document.querySelectorAll('#distribution li > span')].map(el => el.textContent);
const groups = 16;
const layers = [
  { name: 'Pixels', key: 'input', count: groups, size: Number(document.querySelector("#pixels").width) ** 2 / groups, color: 'var(--graphite)' },
  { name: 'ReLU', key: 'activations', count: groups, size: Number(document.querySelector("#units").dataset.count) / groups, color: 'var(--teal)' },
  { name: 'Digit', key: 'probabilities', count: labels.length, size: 1, color: 'var(--orange)' },
];
let nodes = [];
let links = [];
let result = null;
let selected = null;

export function formatProbability(p) {
  if (p === undefined) return '—';
  if (p > 0 && p < 0.0001) return '<0.01%';
  if (p < 1 && p > 0.99995) return '>99.99%';
  return (100 * p).toFixed(2) + '%';
}

function element(tag, attributes, parent = svg) {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  parent.append(item);
  return item;
}

function inspect(node) {
  selected = node;
  inspection.textContent = node ? node.label : help;
  for (const { a, b, line } of links) {
    const connected = node === a || node === b;
    const winner = result?.digit === b.digit && b.layer === 2;
    const opacity = node ? (connected ? 0.82 : 0.045)
      : winner ? 0.23 + a.strength * 0.77
      : 0.055 + a.strength * 0.16 + b.strength * 0.10;
    line.setAttribute('opacity', opacity);
    line.setAttribute('stroke-width', connected || winner ? 1.45 : 0.85);
    line.setAttribute('stroke', winner ? 'var(--orange)' : 'url(#flow' + a.layer + ')');
  }
  for (const n of nodes) n.ring.setAttribute('opacity', n === node ? 1 : 0);
}

export function showNetwork(data) {
  result = data;
  const max = Math.max(...(data?.activations || [0])) || 1;
  for (const n of nodes) {
    const { key, name, color, size } = layers[n.layer];
    const start = n.index * size;
    const value = data ? Math.max(...data[key].slice(start, start + size)) : 0;
    n.strength = value / (n.layer === 1 ? max : 1);
    const output = n.layer === 2;
    const top = output && n.digit === data?.digit;
    const range = output ? labels[n.index] : (start + 1) + '–' + (start + size);
    const detail = output ? formatProbability(value) : 'peak ' + value.toFixed(3);
    n.label = name + ' ' + range + (data ? ' · ' + detail : '');
    n.group.setAttribute('aria-label', n.label);
    n.core.setAttribute('fill-opacity', top ? 1 : 0.12 + n.strength * 0.88);
    n.core.setAttribute('stroke-opacity', top ? 1 : 0.5 + n.strength * 0.5);
    n.glow.setAttribute('opacity', top ? 0.2 : n.strength * 0.075);
    if (output) {
      n.text.setAttribute('fill', top ? color : 'var(--muted)');
      n.text.setAttribute('font-weight', top ? 700 : 400);
      n.core.setAttribute('r', top ? 7 : 5);
    }
  }
  inspect(selected);
}

function draw() {
  // SVG coordinates use layout pixels, including when a parent is zoomed.
  const width = svg.clientWidth;
  const height = svg.clientHeight;
  if (!width || !height) return;
  svg.replaceChildren();
  nodes = [];
  links = [];
  selected = null;
  const defs = element('defs', {});
  for (const i of [0, 1]) {
    const gradient = element('linearGradient', { id: 'flow' + i, gradientUnits: 'userSpaceOnUse',
      x1: width * (0.105 + i * 0.395), x2: width * (0.5 + i * 0.395) }, defs);
    element('stop', { 'stop-color': layers[i].color }, gradient);
    element('stop', { offset: 1, 'stop-color': i ? 'var(--muted)' : layers[1].color }, gradient);
  }
  const edges = element('g', { 'pointer-events': 'none' });
  const columns = layers.map(({ count, color }, layer) => {
    const x = width * [0.105, 0.5, 0.895][layer];
    const inset = layer === 0 ? 12 : height * (layer === 1 ? 0.073 : 0.12);
    const step = (height - 2 * inset) / (count - 1);
    return Array.from({ length: count }, (_, index) => {
      const y = inset + index * step;
      const group = element('g', { transform: 'translate(' + x + ' ' + y + ')', tabindex: index ? -1 : 0, role: 'img' });
      const radius = layer === 2 ? 5 : Math.min(5.2, step * 0.28);
      element('circle', { r: Math.min(14, step / 2), fill: 'transparent' }, group);
      const glow = element('circle', { r: radius * 2, fill: color }, group);
      const ring = element('circle', { r: radius + 3, stroke: color, fill: 'none' }, group);
      element('circle', { r: radius, fill: 'var(--card)' }, group);
      const core = element('circle', { r: radius, stroke: color, 'stroke-width': 1.4, fill: color }, group);
      const node = { layer, index, x, y, group, glow, ring, core };
      if (layer === 2) {
        node.digit = index;
        node.text = element('text', { x: 13, y: 4.5, 'font-size': 13, 'font-family': 'monospace' }, group);
        node.text.textContent = labels[index];
      }
      for (const type of ['pointerenter', 'focus', 'click']) group.addEventListener(type, () => inspect(node));
      for (const type of ['pointerleave', 'blur']) group.addEventListener(type, () => inspect(null));
      group.addEventListener('keydown', event => {
        const delta = { ArrowUp: -1, ArrowDown: 1 }[event.key];
        if (!delta) return;
        event.preventDefault();
        const next = columns[layer][index + delta];
        if (next) {
          group.tabIndex = -1;
          next.group.tabIndex = 0;
          next.group.focus();
        }
      });
      nodes.push(node);
      return node;
    });
  });

  for (const layer of [0, 1]) {
    for (const a of columns[layer]) {
      for (const b of columns[layer + 1]) {
        const dx = (b.x - a.x) * 0.46;
        const d = `M${a.x},${a.y} C${a.x + dx},${a.y} ${b.x - dx},${b.y} ${b.x},${b.y}`;
        links.push({ a, b, line: element('path', { d, fill: 'none', class: 'link' }, edges) });
      }
    }
  }
  showNetwork(result);
}
new ResizeObserver(draw).observe(svg);

// Reuse the live graph so expanded and embedded views always agree.
const dialog = document.querySelector('dialog');
const diagram = document.querySelector('#diagram');
document.querySelector('#expand').onclick = () => {
  document.querySelector('#large').append(diagram);
  dialog.showModal();
};
document.querySelector('#close').onclick = () => dialog.close();
dialog.onclose = () => document.querySelector('.network').append(diagram);
