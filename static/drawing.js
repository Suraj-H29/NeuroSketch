// Canvas-space strokes, independent of display scaling. Examples are hand-authored
// paths that pass through the exact same ink capture and inference as user strokes.
export const examples = [
  'M83 79 Q110 71 154 70 C189 69 215 66 237 68 Q217 91 200 116 C170 159 140 211 128 257',
  'M92 105 C119 26 253 44 207 121 C183 162 114 210 86 247 Q145 240 236 246',
  'M170 58 C79 79 60 265 161 257 C236 251 260 54 170 58',
  'M103 82 C168 35 285 62 150 148 C282 134 211 306 96 235',
  'M154 52 C137 82 95 142 86 173 Q149 171 237 167 M202 95 Q193 167 185 257',
  'M218 65 C67 32 48 271 166 254 C255 240 238 102 115 166',
  'M126 105 Q161 80 183 58 L161 258',
  'M224 62 L120 68 L101 153 C248 85 251 274 101 242',
  'M155 146 C-4 47 308 13 183 128 C164 146 121 163 106 194 C82 266 227 277 214 201 C210 175 170 155 155 146',
  'M216 92 C202 26 102 61 99 128 C96 189 187 165 216 92 Q193 187 137 254',
];

export function setupDrawing(onChange) {
  const canvas = document.querySelector('#ink');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const brush = document.querySelector('#brush');
  const undo = document.querySelector('#undo');
  const clear = document.querySelector('#clear');
  const sample = document.querySelector('#sample');
  const strokes = [];
  let nextExample = 0;
  let pointer = null;

  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.strokeStyle = ctx.fillStyle = '#242622';

  function redraw(final = true) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const { path, width } of strokes) {
      ctx.lineWidth = width;
      ctx.stroke(path);
    }
    const blank = !strokes.length;
    sample.hidden = !strokes[0]?.example;
    document.querySelector('#prompt').hidden = !blank;
    undo.disabled = clear.disabled = blank;
    onChange(blank, final);
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * canvas.width / rect.width,
            (event.clientY - rect.top) * canvas.height / rect.height];
  }

  canvas.addEventListener('pointerdown', event => {
    if (pointer !== null || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    pointer = event.pointerId;
    if (strokes[0]?.example) strokes.length = 0;
    const path = new Path2D();
    const start = point(event);
    path.moveTo(...start);
    path.lineTo(...start);
    strokes.push({ path, width: Number(brush.value) });
    redraw(false);
  });

  canvas.addEventListener('pointermove', event => {
    if (event.pointerId !== pointer) return;
    const points = event.getCoalescedEvents?.();
    for (const p of points?.length ? points : [event]) strokes.at(-1).path.lineTo(...point(p));
    redraw(false);
  });

  function finish(event) {
    if (event.pointerId !== pointer) return;
    pointer = null;
    redraw();
  }
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, finish);
  }

  undo.onclick = () => {
    pointer = null;
    strokes.pop();
    redraw();
  };
  clear.onclick = () => {
    pointer = null;
    strokes.length = 0;
    redraw();
  };
  document.addEventListener('keydown', event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
      event.preventDefault();
      undo.click();
    }
  });
  brush.oninput = () => {
    document.querySelector('#width').value = brush.value + ' px';
    const fill = (brush.value - brush.min) / (brush.max - brush.min);
    brush.style.setProperty('--fill', (fill * 100) + '%');
  };
  brush.oninput();

  const example = document.querySelector('#example');
  example.onclick = () => {
    pointer = null;
    strokes.length = 0;
    strokes.push({ example: true, path: new Path2D(examples[nextExample]), width: 24 });
    nextExample = (nextExample + 1) % examples.length;
    redraw();
  };
  example.click();
}

export function readInk() {
  // Only send opacity. The dotted background and guides live in CSS.
  const canvas = document.querySelector('#ink');
  const { data } = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
  const mask = new Uint8Array(data.length / 4);
  for (let i = 0; i < mask.length; i++) mask[i] = data[4 * i + 3];
  return mask;
}
