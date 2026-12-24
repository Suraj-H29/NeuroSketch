// Each panel uses the same controls and probability formatting as the playground.
import { renderBars, createUnits, map, heat } from './readouts.js';
import { formatProbability } from './network.js';

const panels = Array.from(document.querySelectorAll('.model'), panel => {
  const find = selector => panel.querySelector(selector);
  const display = createUnits(panel);
  return (results, maximum, gradientMax) => {
    const data = results?.[panel.dataset.stage];
    find('.winner').textContent = data?.digit ?? '—';
    find('.confidence').textContent = formatProbability(data?.probabilities[data.digit]);
    renderBars(panel, data);
    display(data?.activations, maximum);
    find('.score').textContent = data ? 'Class ' + data.digit : '—';
    find('.limit').textContent = results ? gradientMax.toFixed(3) : '—';
    map(find('canvas'), data?.saliency, heat, gradientMax);
  };
});

export function compare(results) {
  // Shared scales allow direct magnitude comparisons across checkpoints.
  const values = Object.values(results || {});
  const max = Math.max(0, ...values.flatMap(m => m.activations));
  const gradientMax = Math.max(0, ...values.flatMap(m => m.saliency));
  for (const display of panels) display(results, max, gradientMax);
}
