history.scrollRestoration = 'manual';
const cases = await fetch('cases.json').then(response => response.json());
const filters = [...document.querySelectorAll('select')];
const search = document.querySelector('input');
const latest = cases.map(task => task.updated).sort().at(-1);
document.querySelector('#updated').textContent = 'Updated ' +
  new Date(latest).toLocaleDateString('en-US', { dateStyle: 'medium', timeZone: 'UTC' });

for (const select of filters) {
  const values = new Set(cases.map(task => task[select.id]));
  for (const value of values) select.add(new Option(value, value));
}

function duration(seconds) {
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}m ${String(total % 60).padStart(2, '0')}s`;
}

function row(t) {
  return `<tr>
    <td class="case">
      <img src="thumbs/${t.id}.webp" width="80" height="50" alt="">
      <div title="${t.sequence ?? t.id}"><b>${t.dataset}</b><br>${t.name ?? t.id}</div>
    </td>
    <td class="model">${t.model}</td>
    <td class="status"><span class="${t.status}">${t.status}</span></td>
    <td class="primary"><b>${t.sr}%</b> <small>${t.seeds}</small></td>
    <td class="auxiliary" data-label="Aux. SR (%)">${t.auxiliary.join(' / ')}</td>
    <td class="hand" data-label="Hand / tips (cm)">${t.hand?.toFixed(2) ?? '–'} / ${t.tips?.toFixed(2) ?? '–'}</td>
    <td class="method">${t.method}${t.note ? '<br><small>Post-hoc evaluation</small>' : ''}</td>
    <td class="runtime" data-label="Runtime">${duration(t.seconds)}</td>
    <td class="replay"><a href="viewer.html?case=${t.id}" aria-label="3D Replay for ${t.id}">
      <svg aria-hidden="true"><use href="icons.svg#Play"/></svg>3D Replay</a></td>
  </tr>`;
}

function render() {
  const query = search.value.trim().toLowerCase();
  const list = cases.filter(task =>
    filters.every(s => !s.value || task[s.id] === s.value) &&
    `${task.dataset}_${task.sequence ?? 'seq_' + task.id} ${task.name ?? task.id} ${task.method} ${task.model}`.toLowerCase().includes(query)
  );
  const scored = list.filter(t => t.status !== 'interrupted');
  const mean = key => scored.reduce((sum, t) => sum + t[key], 0) / scored.length;
  document.querySelector('#total').textContent = list.length;
  document.querySelector('#passed').textContent = list.filter(t => t.status === 'success').length;
  document.querySelector('#rate').textContent = scored.length ? +mean('sr').toFixed(1) + '%' : '–';
  document.querySelector('#average').textContent = scored.length ? duration(mean('seconds')) : '–';
  document.querySelector('tbody').innerHTML = list.map(row).join('');
  document.querySelector('#empty').hidden = list.length > 0;
}

document.querySelector('.filters').addEventListener('input', render);
document.querySelector('tbody').addEventListener('click', event => {
  if (!event.target.closest('a')) return;
  history.replaceState({
    filters: filters.map(select => select.value),
    query: search.value,
    scrollY
  }, '');
});

if (history.state) {
  filters.forEach((select, i) => select.value = history.state.filters[i]);
  search.value = history.state.query;
}
render();
if (history.state) scrollTo(0, history.state.scrollY);
