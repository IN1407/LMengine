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
    loadActions: $('load-actions'),
    defaultProfile: id => ssd.checked ? 'off' : (status?.chat_profiles?.[id] || 'off'),
    onProfileChange: render,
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
  function cancelLoad(worker) {
    return action('cancel', {model:worker.model_id, load_id:worker.load_id});
  }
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
      select.children[1].textContent = [label, w.shared ? 'Shared with Chat' : '', mode, ...window.LMengineParams.profileLabels(profile), queued ? `${queued} queued` : '',
        w.rss_bytes != null ? bytes(w.rss_bytes) + ' RAM' : '', w.error].filter(Boolean).join(' · ');
      const loading = w.model_status === 'loading';
      // The selected model has a Cancel button beside its load settings.
      unload.hidden = loading && active;
      unload.textContent = loading ? 'Cancel' : 'Unload';
      unload.setAttribute('aria-label', (loading ? 'Cancel loading ' : 'Unload ') + w.model_id);
      unload.onclick = loading ? () => cancelLoad(w) : () => action('unload', {model:w.model_id});
      unload.title = w.shared ? 'Release the API session. Chat keeps the model loaded.' :
        loading ? 'Cancel loading this model' : 'Unload this model';
      unload.disabled = changing;
    });
  }
  const localTime = new Intl.DateTimeFormat(undefined, {year:'numeric', month:'short', day:'numeric',
    hour:'2-digit', minute:'2-digit', second:'2-digit', fractionalSecondDigits:3, hourCycle:'h23'});
  function when(iso) {
    return iso && Number.isFinite(Date.parse(iso)) ? localTime.format(new Date(iso)) : '—';
  }
  let logData, logVersion, rawSequence = 0, rawKey = '';
  async function showRaw() {
    const id = $('raw-request').value;
    const record = logData?.entries.find(row => row.id === id);
    if (!record || $('raw-panel').hidden) return;
    const key = id + (record.ended || '');
    if (rawKey === key && record.ended) return;
    const seq = ++rawSequence;
    const output = $('raw-output');
    if (rawKey !== key) output.textContent = 'Loading…';
    try {
      const data = await api('/api/server/log?request=' + encodeURIComponent(id));
      if (seq !== rawSequence) return;
      rawKey = key;
      let response = data.response;
      if (!record.stream && response) {
        try { response = JSON.stringify(JSON.parse(response), null, 2); } catch {}
      }
      output.textContent = 'REQUEST\n' + (data.request || '—') + '\n\nRESPONSE\n' +
        (response || (record.ended ? '—' : 'Waiting for output…')) +
        (data.truncated ? '\n\n[Raw capture truncated]' : '');
    } catch (error) {
      if (seq === rawSequence) output.textContent = error.message;
    }
  }
  function rawMode(open) {
    ++rawSequence;
    $('raw').setAttribute('aria-pressed', String(open));
    $('raw-panel').hidden = !open;
    $('log').hidden = open;
    if (open) showRaw();
    else { rawKey = ''; $('raw-output').textContent = ''; }
  }
  function renderLog(log) {
    logData = log;
    const version = JSON.stringify(log);
    if (logVersion === version) {
      if (!$('raw-panel').hidden) showRaw();
      return;
    }
    logVersion = version;
    const rows = log.entries.slice().reverse();
    const terminal = $('log'), picker = $('raw-request');
    const previous = picker.value;
    const available = rows.filter(row => row.raw_available);
    picker.replaceChildren(...available.map(row => new Option(
      when(row.received) + ' · ' + row.scope + ' · ' + (row.model || row.requested || 'Automatic'), row.id)));
    if (available.some(row => row.id === previous)) picker.value = previous;
    $('raw').disabled = !available.length;
    if (!available.length) rawMode(false);
    const atTop = terminal.scrollTop < 8;
    const offset = terminal.scrollHeight - terminal.scrollTop;
    const items = rows.map(row => {
      const item = document.createElement('article');
      const head = document.createElement('div');
      const badge = document.createElement('strong');
      badge.className = 'log-state';
      badge.dataset.state = row.state;
      badge.textContent = row.state;
      const source = row.scope === 'chat' ? 'Chat' : 'API';
      const info = [source, row.stream ? 'stream' : 'JSON', row.status,
        row.duration_ms != null ? (row.duration_ms / 1000).toFixed(2) + ' s' : '',
        row.tokens != null ? row.tokens + ' tokens' : '', row.finish_reason].filter(Boolean);
      head.append(badge, document.createTextNode(info.join(' · ')));
      item.append(head);
      const model = document.createElement('div');
      model.className = 'log-model';
      model.textContent = row.requested && row.requested === row.model
        ? 'Selected & used · ' + row.model
        : 'Selected  ' + (row.requested || 'Automatic') + '\nUsed      ' + (row.model || '—');
      const times = document.createElement('div');
      times.className = 'log-times';
      for (const [label, value] of [['Received', row.received],
        [row.first_observed ? 'Response received' : row.first_estimated ? 'First output (est.)' : 'First output', row.first], ['Ended', row.ended]]) {
        const time = document.createElement('span');
        const title = document.createElement('b');
        title.textContent = label;
        time.append(title, document.createTextNode(when(value)));
        times.append(time);
      }
      item.append(model, times);
      if (row.preview) {
        const result = document.createElement('div');
        result.className = 'log-preview';
        result.textContent = row.preview;
        item.append(result);
      }
      return item;
    });
    if (items.length) terminal.replaceChildren(...items);
    else terminal.textContent = 'Waiting for a Chat or API request…';
    terminal.scrollTop = atTop ? 0 : terminal.scrollHeight - offset;
    $('log-note').textContent = log.error ? 'Could not write log.txt · ' + log.error :
      'Timing and model details · log.txt · ' + bytes(log.limit) + ' limit. Raw messages are kept in memory only.';
    $('log-note').title = log.path;
    if (!$('raw-panel').hidden) showRaw();
  }
  $('raw').addEventListener('click', () => {
    if ($('raw-panel').hidden && $('raw-request').options.length) $('raw-request').selectedIndex = 0;
    rawMode($('raw-panel').hidden);
  });
  $('raw-request').addEventListener('change', showRaw);
  function chatProfile() {
    return status?.chat_profiles?.[model.value] ?? window.LMengineParams?.getModelParams('chat', model.value).optimization;
  }
  $('match').addEventListener('click', () => serverParamsEditor.setProfile(chatProfile() || 'off'));
  function renderLoadActions(selected, worker, changing) {
    const loading = worker?.model_status === 'loading';
    const inChat = status.chat_profiles?.[model.value] !== undefined;
    const chat = chatProfile();
    const profile = serverParamsEditor?.profile() || 'off';
    const active = worker?.effective_options?.optimization || worker?.loaded_params?.optimization || 'off';
    const compatible = chat && chat.split('+').every(key => selected?.optimizations?.includes(key));
    const match = compatible && profile !== chat && !ssd.checked;
    $('match').hidden = !match || loading;
    $('match').disabled = changing;
    $('load').hidden = loading;
    $('cancel').hidden = !loading;
    $('cancel').disabled = changing;
    $('cancel').onclick = loading ? () => cancelLoad(worker) : null;
    const labels = value => window.LMengineParams.profileLabels(value).join(' + ') || 'Off';
    let note = '';
    if (busy.has('cancel')) note = 'Cancelling load…';
    else if (busy.has('load')) note = 'Preparing model…';
    else if (loading) note = 'Loading into RAM' + (worker.load_progress?.total
      ? ' · ' + Math.floor(100 * worker.load_progress.done / worker.load_progress.total) + '%' : '…');
    else if (match && inChat) note = 'Chat has ' + labels(chat) + ' in RAM. Match it to share weights or eject it in Chat first.';
    else if (worker?.model_status === 'ready') note = 'Active optimizations · ' + labels(active) +
      (active === profile ? '' : '. Apply model settings to use your changes.');
    else if (match) note = 'Chat optimizations · ' + labels(chat);
    else if (profile !== 'off') note = 'Selected · ' + labels(profile);
    $('load-note').textContent = note;
  }
  function render() {
    if (!status) return;
    const running = !!status.running;
    const changing = busy.size > 0;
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
      : 'Load up to two models. Chat and API sessions share loaded weights and keep separate conversations.';
    const inChat = status.chat_models?.includes(model.value);
    $('model-state').textContent = !worker && inChat ? 'Loaded in Chat' : stateNames[worker?.model_status || 'unloaded'];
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
    if (status.log) renderLog(status.log);
    $('start').disabled = running || changing;
    $('stop').disabled = !running || changing;
    port.disabled = running || changing;
    $('compatibility').textContent = selected?.reason || ''; $('compatibility').hidden = !selected?.reason;
    const inUse = status.scheduler && [...status.scheduler.running, ...status.scheduler.waiting]
      .some(r => r.scope === 'server' && r.model === model.value);
    renderLoadActions(selected, worker, changing);
    $('load').textContent = busy.has('load') ? 'Loading…' :
      worker ? 'Apply model settings' : inChat ? 'Use loaded model' : workers.length ? 'Load second model' : 'Load model';
    $('load').disabled = !selected || selected.available === false || !running || (!worker && full) ||
      worker?.model_status === 'loading' || inUse || changing;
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
    if (busy.size) return false;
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
  dialog.addEventListener('close', () => { clearInterval(timer); timer = null; rawMode(false); });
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
