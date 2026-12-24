import { formatProbability } from './network.js';

export const heat = [[28,36,38], [90,53,41], [193,75,30], [255,153,53], [255,246,170]];
const teal = [[224,228,217], [0,105,94]];
const night = [[42,53,51], [98,220,195]];
export const gray = [[0,0,0], [255,255,255]];

function color(scale, value) {
  const at = value * (scale.length - 1);
  const i = Math.min(Math.floor(at), scale.length - 2);
  return scale[i].map((c, j) => Math.round(c + (at - i) * (scale[i + 1][j] - c)));
}

export function map(canvas, values, palette, max = 1) {
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(canvas.width, canvas.height);
  values?.forEach((v, i) => image.data.set([...color(palette, v / (max || 1)), 255], i * 4));
  ctx.putImageData(image, 0, 0);
}

export function createUnits(panel) {
  const grid = panel.querySelector('.units');
  const active = panel.querySelector('.active');
  const peak = panel.querySelector('.peak');
  let activeText;
  const units = Array.from({ length: Number(grid.dataset.count) }, (_, index) => {
    const cell = document.createElement('button');
    cell.tabIndex = index ? -1 : 0;
    const inspect = () => { active.textContent = cell.title; };
    const reset = () => { active.textContent = activeText; };
    cell.onpointerenter = cell.onfocus = cell.onclick = inspect;
    cell.onpointerleave = cell.onblur = reset;
    cell.onkeydown = event => {
      const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -16, ArrowDown: 16 }[event.key];
      if (step) {
        event.preventDefault();
        units[index + step]?.focus();
      }
    };
    grid.append(cell);
    return cell;
  });

  return function activations(values, max = values ? Math.max(...values) : 0) {
    const palette = document.documentElement.dataset.theme === 'dark' ? night : teal;
    activeText = values ? values.filter(v => v > 0).length + ' / ' + units.length + ' active' : '— active';
    active.textContent = activeText;
    peak.textContent = values ? max.toFixed(2) : 'Max';
    units.forEach((cell, i) => {
      cell.title = 'Unit ' + (i + 1) + ' · ' + (values ? values[i].toFixed(4) : '—');
      cell.setAttribute('aria-label', cell.title);
      cell.style.background = max ? 'rgb(' + color(palette, values[i] / max) + ')' : '';
      cell.disabled = !values;
    });
  };
}

export function renderBars(panel, data) {
  const probs = data?.probabilities;
  const rows = panel.querySelectorAll('ol li');
  rows.forEach((row, digit) => {
    row.classList.toggle('best', digit === data?.digit);
    row.querySelector('output').value = formatProbability(probs?.[digit]);
    row.querySelector('i').style.width = (100 * (probs?.[digit] ?? 0)) + '%';
  });

}
