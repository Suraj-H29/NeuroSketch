const root = document.documentElement;
try {
  root.dataset.theme = localStorage.getItem('theme') || 'light';
} catch {
  root.dataset.theme = 'light';
}
window.addEventListener('DOMContentLoaded', () => {
  const button = document.querySelector('#theme');
  const update = () => button.setAttribute('aria-pressed', root.dataset.theme === 'dark');
  update();
  button.onclick = () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    update();
    try { localStorage.setItem('theme', root.dataset.theme); } catch { /* Session only */ }
  };
});
