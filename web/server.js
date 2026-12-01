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
    const id = status?.model_id || model.value || 'MODEL_ID';
    const json = JSON.stringify({model:id,messages:[{role:'user',content:'Hello!'}]}).replace(/'/g, "'\\''");
    return `curl ${url}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '${json}'`;
  }
  function render() {
    if (!status) return;
    const running = !!status.running, loading = status.model_status === 'loading';
    const changing = busy.has('start') || busy.has('stop') || busy.has('unload');
    $('state').textContent = running ? 'Running' : 'Stopped';
    $('state').classList.toggle('active', running);
    $('model-state').textContent = ({unloaded:'Unloaded',loading:'Loading',ready:'Ready',error:'Error'})[status.model_status] || 'Unknown';
    $('model-state').classList.toggle('active', status.model_status === 'ready');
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
    syncModelPlacement(selected);
    serverParamsEditor?.setModel(selected || null);
    $('ssd-options').hidden = !(status.ssd_available && selected?.ssd?.eligibleMoE);
    $('budget-label').hidden = !ssd.checked;
    budget.disabled = !ssd.checked || changing;
    ssd.disabled = changing; model.disabled = changing;
    $('url').textContent = status.base_url || 'Start the server to get a URL';
    $('model-id').textContent = status.model_id || 'No model loaded';
    $('ctx').textContent = Number.isFinite(status.active_ctx)
      ? `${status.active_ctx.toLocaleString()}${selected?.native_context ? ` / ${selected.native_context.toLocaleString()}` : ''}`
      : '—';
    $('weights').textContent = bytes(status.model_bytes); $('memory').textContent = bytes(status.rss_bytes);
    $('example').textContent = example();
    $('start').disabled = running || changing;
    $('stop').disabled = !running || changing;
    port.disabled = running || changing;
    $('compatibility').textContent = selected?.reason || ''; $('compatibility').hidden = !selected?.reason;
    $('load').disabled = selected?.available === false || !running || !model.value || loading || busy.has('load') || changing;
    $('unload').disabled = !running || (status.model_status === 'unloaded' && !busy.has('load')) || changing;
    $('copy-url').disabled = !status.base_url; $('copy-model').disabled = !status.model_id;
    if (status.error && errorSource !== 'action') showError(status.error, 'status');
    else if (!status.error && errorSource === 'status') showError('');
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
  model.addEventListener('change', () => { lastSyncedModel = ''; render(); });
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
  $('unload').addEventListener('click', () => action('unload', {}));
  $('copy-url').addEventListener('click', () => copy(status?.base_url || '', $('copy-url')));
  $('copy-model').addEventListener('click', () => copy(status?.model_id || '', $('copy-model')));
  $('copy-example').addEventListener('click', () => copy(example(), $('copy-example')));
})();
