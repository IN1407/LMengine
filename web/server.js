(() => {
  const $ = id => document.getElementById(`server-${id}`);
  const dialog = $('dialog'), port = $('port'), model = $('model'), ssd = $('ssd'), budget = $('budget');
  let status = null, timer = null, busy = new Set(), requestSeq = 0, lastApplied = 0, errorSource = '', selectOnRefresh = false, lastSyncedModel = '';
  function parseBudget() {
    const use_ssd = !$('ssd-options').hidden && ssd.checked;
    if (!use_ssd) return { use_ssd: false, ram_budget_gb: null };
    const raw = String(budget.value ?? '').trim();
    if (budget.validity?.badInput || (raw && typeof budget.reportValidity === 'function' && !budget.reportValidity())) {
      throw new Error('RAM budget must be between 2 and 1024 GiB.');
    }
    if (!raw) return { use_ssd: true, ram_budget_gb: null };
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 2 || n > 1024) {
      throw new Error('RAM budget must be between 2 and 1024 GiB.');
    }
    return { use_ssd: true, ram_budget_gb: n };
  }
  const serverParamsEditor = window.LMengineParams?.createEditor($('params-mount'), {
    scope: 'server',
    getExtraParams: () => {
      const { use_ssd, ram_budget_gb } = parseBudget();
      return {
        use_ssd: use_ssd || null,
        ram_budget_gb,
      };
    },
    onApplied: (res) => {
      const selected = Array.isArray(status?.models) ? status.models.find(m => m.id === model.value) : null;
      if (res?.params) {
        ssd.checked = Boolean(selected?.ssd?.eligibleMoE && res.params.use_ssd);
        budget.value = res.params.ram_budget_gb ?? '';
      }
      render();
      refresh();
    },
  });
  async function api(path, data) {
    const response = await fetch(path, data === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
    let body; try { body = await response.json(); } catch { body = {}; }
    if (!response.ok) throw new Error(body.error?.message || `Request failed (${response.status})`);
    return body;
  }
  function bytes(n) {
    if (n == null || !Number.isFinite(Number(n)) || Number(n) < 0) return '—';
    let value = Number(n), i = 0; const units = ['B','KiB','MiB','GiB','TiB'];
    while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
    return `${value.toFixed(i ? 1 : 0)} ${units[i]}`;
  }
  function syncModelPlacement(modelObj) {
    const id = modelObj?.id || '';
    if (id === lastSyncedModel) return;
    lastSyncedModel = id;
    const saved = window.LMengineParams?.getModelParams('server', id) || {};
    ssd.checked = Boolean(modelObj?.ssd?.eligibleMoE && saved.use_ssd);
    budget.value = saved.ram_budget_gb ?? '';
    serverParamsEditor?.setModel(modelObj || null, { forceRefresh: true });
  }
  function example() {
    const url = status?.base_url || `http://127.0.0.1:${port.value || '1234'}/v1`;
    const id = model.value || status?.model_id || 'MODEL_ID';
    const json = JSON.stringify({model:id,messages:[{role:'user',content:'Hello!'}]}).replace(/'/g, "'\\''");
    return `curl ${url}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '${json}'`;
  }
  const stateNames = {unloaded:'Unloaded', loading:'Loading', ready:'Ready', error:'Error'};
  function renderWorkers(workers, changing) {
    const schedule = status.scheduler;
    const multi = schedule?.mode === 'multi';
    $('scheduler').textContent = schedule
      ? `${multi ? 'Multi-model' : 'Single model'} · ${schedule.running.length} running · ${schedule.waiting.length} queued`
      : 'Single model';
    $('scheduler').classList.toggle('active', multi);
    const container = $('workers');
    const signature = JSON.stringify(workers.map(w => w.model_id));
    if (container.dataset.signature !== signature) {
      container.dataset.signature = signature;
      container.replaceChildren(...workers.map(({model_id}) => {
        const row = document.createElement('div'); row.className = 'server-worker';
        const select = document.createElement('button');
        select.type = 'button'; select.className = 'server-worker-select';
        const id = document.createElement('strong'); id.textContent = model_id;
        const progress = document.createElement('progress');
        progress.setAttribute('aria-label', 'Loading ' + model_id + ' into RAM');
        select.append(id, document.createElement('span'), progress);
        select.onclick = () => { model.value = model_id; showError(''); render(); };
        const unload = document.createElement('button');
        unload.type = 'button'; unload.className = 'server-secondary';
        unload.setAttribute('aria-label', 'Unload ' + model_id);
        unload.onclick = () => action('unload', {model:model_id});
        row.append(select, unload);
        return row;
      }));
    }
    workers.forEach((w, i) => {
      const row = container.children[i], [select, unload] = row.children;
      const match = r => r.scope === 'server' && r.model === w.model_id;
      const queued = schedule?.waiting.filter(match).length || 0;
      const count = schedule?.running.filter(match).length || 0;
      const label = count ? `${count} running` : stateNames[w.model_status];
      const active = w.model_id === model.value;
      row.classList.toggle('selected', active);
      select.setAttribute('aria-pressed', String(active));
      select.disabled = changing || !status.models.some(m => m.id === w.model_id);
      const mode = w.inference?.experimental ? w.inference.mode + ' · ' + w.inference.passes + '×' : '';
      const profile = w.effective_options?.optimization;
      const progress = select.querySelector('progress');
      progress.hidden = w.model_status !== 'loading';
      if (w.load_progress?.total) {
        progress.max = w.load_progress.total;
        progress.value = w.load_progress.done;
      } else progress.removeAttribute('value');
      select.children[1].textContent = [label, mode, profile && profile !== 'off' ? profile : '', queued ? `${queued} queued` : '',
        w.rss_bytes != null ? bytes(w.rss_bytes) + ' RAM' : '', w.error].filter(Boolean).join(' · ');
      unload.textContent = w.model_status === 'loading' ? 'Cancel' : 'Unload';
      unload.disabled = changing;
    });
  }
  function render() {
    if (!status) return;
    const running = !!status.running;
    const changing = busy.has('start') || busy.has('stop') || busy.has('unload');
    $('state').textContent = running ? 'Running' : 'Stopped';
    $('state').classList.toggle('active', running);
    if (document.activeElement !== port && !port.dataset.edited) port.value = status.port || 1234;
    const current = model.value, models = Array.isArray(status.models) ? status.models : [];
    const signature = JSON.stringify(models.map(m => [m.id,m.name,m.backend,m.ssd,m.available,m.reason,m.native_context]));
    if (model.dataset.signature !== signature) {
      model.dataset.signature = signature;
      const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = models.length ? 'Choose a model' : 'No installed models';
      const options = models.map(m => { const option = document.createElement('option'); option.value = m.id; option.title = m.reason || ''; option.textContent = `${m.name || m.id}${m.backend ? ` · ${m.backend}` : ''}${m.available === false ? ' · Unavailable' : ''}`; return option; });
      model.replaceChildren(placeholder, ...options);
      model.value = models.some(m => m.id === current) ? current : (status.model_id || '');
    }
    const selected = models.find(m => m.id === model.value);
    const workers = status.workers || [];
    const worker = workers.find(w => w.model_id === model.value);
    const full = workers.length >= status.max_models;
    renderWorkers(workers, changing);
    $('capacity').textContent = full
      ? 'Both slots are in use. Include the model ID in each request. Unload a model to free its slot.'
      : 'Load up to two models. Each uses additional memory, separate from chat.';
    $('model-state').textContent = stateNames[worker?.model_status || 'unloaded'];
    $('model-state').classList.toggle('active', worker?.model_status === 'ready');
    syncModelPlacement(selected);
    serverParamsEditor?.setModel(selected || null);
    $('ssd-options').hidden = !(status.ssd_available && selected?.ssd?.eligibleMoE);
    $('budget-label').hidden = !ssd.checked;
    budget.disabled = !ssd.checked || changing;
    ssd.disabled = changing; model.disabled = changing;
    $('url').textContent = status.base_url || 'Start the server to get a URL';
    $('model-id').textContent = model.value || 'No model selected';
    $('ctx').textContent = Number.isFinite(worker?.active_ctx)
      ? `${worker.active_ctx.toLocaleString()}${selected?.native_context ? ` / ${selected.native_context.toLocaleString()}` : ''}`
      : '—';
    $('weights').textContent = bytes(worker?.model_bytes); $('memory').textContent = bytes(worker?.rss_bytes);
    $('example').textContent = example();
    $('start').disabled = running || changing;
    $('stop').disabled = !running || changing;
    port.disabled = running || changing;
    $('compatibility').textContent = selected?.reason || ''; $('compatibility').hidden = !selected?.reason;
    const inUse = status.scheduler && [...status.scheduler.running, ...status.scheduler.waiting]
      .some(r => r.scope === 'server' && r.model === model.value);
    $('load').textContent = worker ? 'Reload model' : workers.length ? 'Load second model' : 'Load model';
    $('load').disabled = !selected || selected.available === false || !running || (!worker && full) ||
      worker?.model_status === 'loading' || inUse || busy.has('load') || changing;
    $('copy-url').disabled = !status.base_url; $('copy-model').disabled = !model.value;
    if (errorSource === 'status') showError('');
  }
  function showError(message, source = '') { errorSource = message ? source : ''; $('error').textContent = message; $('error').hidden = !message; }
  async function refresh() {
    const seq = ++requestSeq;
    try { const result = await api('/api/server'); if (seq >= lastApplied) { lastApplied = seq; status = result; render(); if (selectOnRefresh) { selectOnRefresh = false; if (status.model_id) { model.value = status.model_id; render(); } } } }
    catch (error) { if (seq >= lastApplied && errorSource !== 'action') showError(error.message, 'status'); }
  }
  async function action(name, data) {
    if (busy.has(name) || busy.has('start') || busy.has('stop') || busy.has('unload')) return false;
    busy.add(name); showError(''); render();
    const seq = ++requestSeq;
    let ok = false;
    try { const result = await api(`/api/server/${name}`, data); if (name === 'start') { delete port.dataset.edited; port.value = result.port || port.value; } if (seq >= lastApplied) { lastApplied = seq; status = result; } ok = true; }
    catch (error) { showError(error.message, 'action'); }
    finally { busy.delete(name); render(); refresh(); }
    return ok;
  }
  async function copy(value, button) {
    try { await navigator.clipboard.writeText(value); const old = button.textContent; button.textContent = 'Copied'; setTimeout(() => { button.textContent = old; }, 1500); }
    catch { showError('Could not copy to the clipboard. Select and copy the text instead.'); }
  }
  $('open').addEventListener('click', async () => {
    dialog.showModal();
    selectOnRefresh = true;
    lastSyncedModel = '';
    try { await window.LMengineParams?.refreshSettings(); } catch {}
    await refresh();
    timer = setInterval(refresh, 2000);
  });
  $('close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => { clearInterval(timer); timer = null; });
  port.addEventListener('input', () => { port.dataset.edited = '1'; if (status) render(); });
  model.addEventListener('change', () => { lastSyncedModel = ''; showError(''); render(); });
  ssd.addEventListener('change', render);
  $('start').addEventListener('click', () => { if (!port.reportValidity()) return; action('start', {port:Number(port.value)}); });
  $('stop').addEventListener('click', () => action('stop', {}));
  $('load').addEventListener('click', async () => {
    let use_ssd = false, ram_budget_gb = null;
    try {
      ({ use_ssd, ram_budget_gb } = parseBudget());
    } catch (err) {
      showError(err.message, 'action');
      return;
    }
    let params = null;
    if (serverParamsEditor) {
      try {
        params = serverParamsEditor.readParams();
        params.use_ssd = use_ssd || null;
        params.ram_budget_gb = ram_budget_gb;
      } catch (err) {
        showError(err.message, 'action');
        return;
      }
    }
    const ok = await action('load', {model:model.value, use_ssd, ram_budget_gb, ...(params ? {params} : {})});
    if (ok) {
      try { await window.LMengineParams?.refreshSettings(); } catch {}
      const selected = Array.isArray(status?.models) ? status.models.find(m => m.id === model.value) : null;
      serverParamsEditor?.setModel(selected || null, { forceRefresh: true });
    }
  });
  $('copy-url').addEventListener('click', () => copy(status?.base_url || '', $('copy-url')));
  $('copy-model').addEventListener('click', () => copy(model.value, $('copy-model')));
  $('copy-example').addEventListener('click', () => copy(example(), $('copy-example')));
})();
