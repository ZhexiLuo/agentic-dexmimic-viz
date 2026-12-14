const id = new URLSearchParams(location.search).get('case');
const cases = await fetch('cases.json').then(response => response.json());
const task = cases.find(item => item.id === id);
document.title = `${task.dataset} ${id} · ${task.model} · Agentic DexMimic`;
document.querySelector('h1').textContent = task.method;
document.querySelector('.eyebrow').textContent = `${task.dataset} / ${task.model}`;

const source = document.querySelector('#source');
for (const file of task.files) {
  const response = await fetch(`source/${task.id}/${file}`);
  const title = document.createElement('h3');
  title.textContent = file;
  const code = document.createElement('pre');
  code.textContent = await response.text();
  source.append(title, code);
}
