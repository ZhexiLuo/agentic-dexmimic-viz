const allCases = document.querySelector('nav a[href="./"]');
const from = document.referrer.split('?')[0];
if (history.length > 1 && (from === allCases.href || from === allCases.href + 'index.html')) {
  allCases.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    history.back();
  };
}

const source = document.querySelector('#source');
document.querySelector('a[href="#source"]').onclick = event => {
  event.preventDefault();
  source.scrollIntoView();
};

const id = new URLSearchParams(location.search).get('case');
const cases = await fetch('cases.json').then(response => response.json());
const task = cases.find(item => item.id === id);
document.title = `${task.dataset} ${id} · ${task.model} · Agentic DexMimic`;
document.querySelector('h1').textContent = task.method;
document.querySelector('.eyebrow').textContent = `${task.dataset} / ${task.model}`;
if (task.note) document.querySelector('h1').after(task.note);

const tablist = source.querySelector('[role="tablist"]');
const picker = source.querySelector('select');
const tabs = task.files.map((file, index) => {
  const tab = document.createElement('button');
  tab.id = `file-${index}`;
  tab.role = 'tab';
  tab.textContent = file;
  tablist.append(tab);
  picker.add(new Option(file, index));

  const code = document.createElement('pre');
  code.id = `code-${index}`;
  code.role = 'tabpanel';
  code.tabIndex = 0;
  code.setAttribute('aria-labelledby', tab.id);
  tab.setAttribute('aria-controls', code.id);
  source.append(code);

  tab.onclick = () => selectFile(index);
  return { tab, code, file };
});

async function selectFile(index, initial = false) {
  tabs.forEach(({ tab, code }, i) => {
    tab.ariaSelected = i === index;
    tab.tabIndex = i === index ? 0 : -1;
    code.hidden = i !== index;
  });
  picker.selectedIndex = index;
  const { tab, file, code } = tabs[index];
  if (!initial) {
    source.scrollIntoView();
    tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  if (!code.textContent) {
    const response = await fetch(`source/${task.id}/${file}`);
    code.textContent = await response.text();
  }
}

picker.onchange = () => selectFile(picker.selectedIndex);
tablist.onkeydown = event => {
  const i = tabs.findIndex(({ tab }) => tab === event.target);
  const n = tabs.length;
  const next = { ArrowLeft: (i + n - 1) % n, ArrowRight: (i + 1) % n, Home: 0, End: n - 1 };
  if (!(event.key in next)) return;
  event.preventDefault();
  const { tab } = tabs[next[event.key]];
  tab.focus();
  tab.click();
};
selectFile(0, true);
