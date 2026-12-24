import { createUnits, renderBars, map, heat, gray } from './readouts.js';
import { compare } from './compare.js';
import { readInk, setupDrawing } from './drawing.js';
import { formatProbability, showNetwork } from './network.js';

const byId = id => document.getElementById(id);
const dashboard = document.querySelector('.dashboard');
const activations = createUnits(document.querySelector('.hidden'));
let current = null;
let comparing = dashboard.classList.contains('comparing');

function render(data) {
  current = data;
  if (comparing) {
    compare(data?.models);
    return;
  }
  const probs = data?.probabilities;
  byId('winner').textContent = data?.digit ?? '—';
  byId('confidence').textContent = formatProbability(probs?.[data.digit]);
  renderBars(document.querySelector('.primary'), data);
  const runners = byId('runners');
  runners.textContent = data ? '' : '—';
  if (data) {
    const ranked = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
    for (const digit of ranked.slice(1, 3)) {
      const item = document.createElement('span');
      const label = document.createElement('b');
      label.textContent = digit;
      item.append(label, formatProbability(probs[digit]));
      runners.append(item);
    }
  }
  byId('class').textContent = data ? 'Class ' + data.digit : '∇ input';
  map(byId('pixels'), data?.input, gray);
  map(byId('saliency'), data?.saliency, heat, data ? Math.max(...data.saliency) : 1);
  activations(data?.activations);
  showNetwork(data);
}

const prediction = document.querySelectorAll('.prediction,.model');
const error = byId('error');
const ready = error.hidden;
let timer;
let pending;
let lastSent = 0;

async function requestPrediction() {
  const controller = new AbortController();
  pending = controller;
  lastSent = performance.now();
  try {
    const response = await fetch(comparing ? '/api/compare' : '/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' },
      body: readInk(), signal: controller.signal,
    });
    const data = await response.json();
    if (controller !== pending) return;
    if (!response.ok) throw new Error(data.error);
    error.hidden = true;
    byId('status').classList.remove('offline');
    byId('status').textContent = 'Model ready';
    render(data.digit === null ? null : data);
  } catch (exception) {
    if (controller !== pending) return;
    render(null);
    byId('status').classList.add('offline');
    byId('status').textContent = 'Unavailable';
    error.textContent = exception instanceof TypeError || exception instanceof SyntaxError
      ? 'Could not reach NeuroSketch. Check the local Flask server and draw again.'
      : exception.message;
    error.hidden = false;
  } finally {
    if (controller === pending) setBusy(false);
  }
}

function schedule(blank, final) {
  clearTimeout(timer);
  if (blank || final) {
    pending?.abort();
    pending = null;
  }
  setBusy(!blank && ready);
  if (blank || !ready) {
    render(null);
    return;
  }
  // Debounce bursts, with a maximum wait so continuous strokes stay live.
  const delay = Math.min(75, Math.max(0, lastSent + 140 - performance.now()));
  timer = setTimeout(requestPrediction, final ? 0 : delay);
}

function setBusy(value) {
  for (const panel of prediction) panel.setAttribute('aria-busy', String(value));
}

function mode() {
  comparing = location.pathname === '/compare';
  dashboard.classList.toggle('comparing', comparing);
  const title = comparing ? 'Model comparison' : 'Digit recognition';
  document.title = title + ' · NeuroSketch';
  document.querySelector('h1').textContent = title;
  document.querySelector('.intro p').textContent = comparing
    ? 'Compare three training stages on the same drawing.'
    : 'Draw a digit from 0 to 9 to explore the network in real time.';
  document.querySelector('.comparison-note').hidden = !comparing;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.pathname === location.pathname) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (ready) {
    error.hidden = !comparing || !dashboard.dataset.compareError;
    error.textContent = error.hidden ? '' : dashboard.dataset.compareError;
    byId('status').textContent = error.hidden ? 'Model ready' : 'Unavailable';
    byId('status').classList.toggle('offline', !error.hidden);
  }
  render(null);
  schedule(byId('clear').disabled, true);
}

// Switch instruments in place to retain the original vector strokes and undo history.
for (const link of document.querySelectorAll('nav a[href="/"],nav a[href="/compare"]')) {
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.pathname !== link.pathname) history.pushState({}, '', link.pathname);
    mode();
  };
}
window.addEventListener('popstate', mode);
byId('theme').addEventListener('click', () => render(current));
setupDrawing(schedule);
mode();
