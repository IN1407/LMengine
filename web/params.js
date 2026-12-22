(() => {
  const CACHE_TYPES = ['f16', 'bf16', 'f32', 'q8_0', 'q5_1', 'q5_0', 'q4_1', 'q4_0', 'iq4_nl', 'f8_e4m3'];
  const LOAD_MODES = ['auto', 'mmap', 'mlock', 'mmap+mlock', 'none', 'dio'];

  const GROUPS = [
    {
      id: 'runtime',
      title: 'Server optimization',
      open: true,
      fields: [
        { key: 'optimization', label: 'Model optimization', type: 'profiles', reload: true },
      ],
    },
    {
      id: 'context',
      title: 'Context & Token Limits',
      open: true,
      fields: [
        { key: 'context_length', label: 'Context window (tokens)', type: 'int', min: 1, placeholder: 'Default (e.g. 4096)', reload: true, hint: 'Runtime KV cache context size. Changing reloads model.' },
        { key: 'max_input_tokens', label: 'Max input tokens', type: 'int', min: 1, placeholder: 'Unlimited', hint: 'Hard input token cap before sending to model.' },
        { key: 'overflow_policy', label: 'Overflow policy', type: 'select', options: [['', 'Default (Error)'], ['error', 'Return error when exceeded'], ['truncate', 'Truncate oldest turns (keep system + latest)']], hint: 'Action when formatted prompt exceeds Max input tokens.' },
        { key: 'max_tokens', label: 'Max output tokens', type: 'int', min: -1, placeholder: '512 (-1 = unlimited)', hint: 'Use -1 for unlimited within context window.' },
        { key: 'n_keep', label: 'Context keep tokens (n_keep)', type: 'int', min: -1, placeholder: '0 (-1 = keep prompt)', hint: 'GGUF prompt tokens preserved during KV context shift.' },
      ],
    },
    {
      id: 'template',
      title: 'Prompt & Reasoning',
      open: true,
      fields: [
        { key: 'system_prompt', label: 'Default system prompt', type: 'textarea', placeholder: 'Optional default instructions for this model…', hint: 'Default instructions used in Chat when no per-conversation system prompt is set, and by Local server when API callers omit a system prompt.' },
        { key: 'enable_thinking', label: 'Thinking / reasoning trace', type: 'bool', trueLabel: 'Force enable', falseLabel: 'Disable', defaultLabel: 'Model template default' },
        { key: 'reasoning_effort', label: 'Reasoning effort', type: 'select',
          options: [['', 'Default (Low)'], ['off', 'Off'], ['low', 'Low'], ['high', 'High'], ['xhigh', 'Extra high']],
          hint: 'Low still allows reasoning. Choose Off for a direct answer. Thinking and the final answer share the output limit.' },
      ],
    },
    {
      id: 'sampling',
      title: 'Sampling',
      open: true,
      fields: [
        { key: 'temperature', label: 'Temperature', type: 'float', min: 0, max: 10, step: 0.05, placeholder: '0.7' },
        { key: 'top_p', label: 'Top-P (nucleus)', type: 'float', min: 0, max: 1, step: 0.01, placeholder: '0.95' },
        { key: 'top_k', label: 'Top-K', type: 'int', min: 0, step: 1, placeholder: '40' },
        { key: 'min_p', label: 'Min-P', type: 'float', min: 0, max: 1, step: 0.01, placeholder: '0.05' },
        { key: 'typical_p', label: 'Typical-P', type: 'float', min: 0.01, max: 1, step: 0.01, placeholder: '1.0' },
        { key: 'seed', label: 'Seed (-1 random)', type: 'int', min: -1, step: 1, placeholder: '-1' },
        { key: 'stop', label: 'Stop sequences', type: 'stop', placeholder: 'Comma or newline separated (e.g. <|end|>, ###)' },
      ],
    },
    {
      id: 'advanced_samplers',
      title: 'Repetition, DRY, XTC & Mirostat',
      open: false,
      fields: [
        { key: 'repeat_penalty', label: 'Repeat penalty', type: 'float', min: 0, max: 5, step: 0.05, placeholder: '1.0' },
        { key: 'repeat_last_n', label: 'Repeat last N (-1 ctx)', type: 'int', min: -1, step: 1, placeholder: '64' },
        { key: 'presence_penalty', label: 'Presence penalty', type: 'float', min: -2, max: 2, step: 0.05, placeholder: '0.0' },
        { key: 'frequency_penalty', label: 'Frequency penalty', type: 'float', min: -2, max: 2, step: 0.05, placeholder: '0.0' },
        { key: 'dry_multiplier', label: 'DRY multiplier', type: 'float', min: 0, step: 0.05, placeholder: '0.0 (GGUF)' },
        { key: 'dry_base', label: 'DRY base', type: 'float', min: 0.1, step: 0.05, placeholder: '1.75' },
        { key: 'dry_allowed_length', label: 'DRY allowed length', type: 'int', min: 0, step: 1, placeholder: '2' },
        { key: 'dry_penalty_last_n', label: 'DRY penalty last N', type: 'int', min: 0, step: 1, placeholder: '64 (0 = off)' },
        { key: 'xtc_probability', label: 'XTC probability', type: 'float', min: 0, max: 1, step: 0.05, placeholder: '0.0' },
        { key: 'xtc_threshold', label: 'XTC threshold', type: 'float', min: 0, max: 1, step: 0.05, placeholder: '0.1' },
        { key: 'mirostat', label: 'Mirostat mode', type: 'select', valueType: 'int', options: [['', 'Default (0 Off)'], ['0', '0 · Disabled'], ['1', '1 · Mirostat v1'], ['2', '2 · Mirostat v2']] },
        { key: 'mirostat_tau', label: 'Mirostat tau', type: 'float', min: 0, step: 0.1, placeholder: '5.0' },
        { key: 'mirostat_eta', label: 'Mirostat eta', type: 'float', min: 0, step: 0.01, placeholder: '0.1' },
      ],
    },
    {
      id: 'hardware',
      title: 'Load & Hardware (reloads model when changed)',
      open: false,
      fields: [
        { key: 'gpu_layers', label: 'GPU offload layers', type: 'gpu_layers', placeholder: 'auto or integer (GGUF)', reload: true },
        { key: 'threads', label: 'CPU threads', type: 'int', min: 1, step: 1, placeholder: 'Auto (GGUF)', reload: true },
        { key: 'batch_size', label: 'Batch size (-b)', type: 'int', min: 1, step: 1, placeholder: '2048', reload: true },
        { key: 'ubatch_size', label: 'Micro-batch / prefill step', type: 'int', min: 1, step: 1, placeholder: '512', reload: true },
        { key: 'flash_attn', label: 'Flash Attention', type: 'select', options: [['', 'Default (auto)'], ['auto', 'auto'], ['on', 'on'], ['off', 'off']], reload: true },
        { key: 'kv_offload', label: 'Offload KV cache to GPU', type: 'bool', trueLabel: 'Enabled', falseLabel: 'Disabled', defaultLabel: 'Default (Enabled)', reload: true },
        { key: 'cache_type_k', label: 'KV cache K type', type: 'select', options: [['', 'Default (f16)'], ...CACHE_TYPES.map(v => [v, v])], reload: true },
        { key: 'cache_type_v', label: 'KV cache V type', type: 'select', options: [['', 'Default (f16)'], ...CACHE_TYPES.map(v => [v, v])], reload: true },
        { key: 'kv_bits', label: 'MLX KV cache bits', type: 'int', min: 2, max: 16, step: 1, placeholder: 'Full precision (4 or 8)', reload: true },
        { key: 'load_mode', label: 'Memory load mode (mmap/mlock)', type: 'select', options: [['', 'Default (auto)'], ...LOAD_MODES.map(v => [v, v])], reload: true },
        { key: 'rope_freq_base', label: 'RoPE base frequency', type: 'float', min: 0.0001, step: 'any', placeholder: 'Model metadata', reload: true },
        { key: 'rope_freq_scale', label: 'RoPE frequency scale', type: 'float', min: 0.0001, step: 'any', placeholder: 'Model metadata', reload: true },
        { key: 'ctx_shift', label: 'Context shift', type: 'bool', trueLabel: 'Enabled', falseLabel: 'Disabled', defaultLabel: 'Default', reload: true },
      ],
    },
  ];

  const ALL_KEYS = GROUPS.flatMap(g => g.fields.map(f => f.key));
  const LOAD_KEY_SET = new Set(GROUPS.flatMap(g => g.fields.filter(f => f.reload).map(f => f.key)));

  let cachedSettings = { chat_models: {}, server_models: {}, presets: {}, defaults: {} };

  async function api(path, data, signal) {
    const res = await fetch(path, data === undefined
      ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data), signal });
    let body;
    try { body = await res.json(); } catch { body = {}; }
    if (!res.ok) throw new Error(body.error?.message || `Request failed (${res.status})`);
    return body;
  }

  function publish(settings) {
    if (settings) cachedSettings = settings;
    window.dispatchEvent(new CustomEvent('lmengine-settings-changed', { detail: cachedSettings }));
    return cachedSettings;
  }

  async function refreshSettings() {
    return publish(await api('/api/settings'));
  }

  async function saveModelParams(scope, model, params, { apply = false, replace = true, signal } = {}) {
    const res = await api('/api/settings', { scope, model, params, apply, replace }, signal);
    publish(res.settings);
    return res;
  }

  async function resetModelParams(scope, model) {
    const res = await api('/api/settings', { action: 'reset', scope, model });
    publish(res.settings);
    return res;
  }

  async function savePreset(name, params, presetId = null) {
    const res = await api('/api/presets', { name, params, preset_id: presetId });
    publish(res.settings);
    return res;
  }

  async function applyPreset(presetId, scope, model) {
    const res = await api('/api/presets/apply', { preset_id: presetId, scope, model });
    publish(res.settings);
    return res;
  }

  async function deletePreset(presetId) {
    const res = await api('/api/presets/delete', { preset_id: presetId });
    publish(res.settings);
    return res;
  }

  function getModelParams(scope, modelId) {
    if (!modelId) return {};
    const bucket = scope === 'server' ? cachedSettings.server_models : cachedSettings.chat_models;
    return { ...(bucket?.[modelId] || {}) };
  }

  function parseStopList(text) {
    if (!text.trim()) return [];
    return text.split(/[,\n]/).map(s => s.trim()).filter(Boolean);
  }

  function createEditor(container, { scope, onStatus, onApplied, getExtraParams, onReload, onReloadEnd,
                                    loadActions, defaultProfile, onProfileChange } = {}) {
    container.replaceChildren();
    let activeModel = null;
    let modelMeta = null;
    let dirty = false;

    const root = document.createElement('div');
    root.className = 'params-editor';

    const topInfo = document.createElement('div');
    topInfo.className = 'params-model-bar';
    const ctxBadge = document.createElement('span');
    ctxBadge.className = 'params-badge';
    const dirtyBadge = document.createElement('span');
    dirtyBadge.className = 'params-dirty-badge';
    dirtyBadge.hidden = true;
    dirtyBadge.textContent = 'Unsaved edits';
    topInfo.append(ctxBadge, dirtyBadge);

    const presetBar = document.createElement('div');
    presetBar.className = 'params-preset-bar';
    const presetSelect = document.createElement('select');
    presetSelect.setAttribute('aria-label', 'Saved presets');
    const applyPresetBtn = document.createElement('button');
    applyPresetBtn.type = 'button';
    applyPresetBtn.className = 'params-btn-secondary';
    applyPresetBtn.textContent = 'Apply preset';
    const deletePresetBtn = document.createElement('button');
    deletePresetBtn.type = 'button';
    deletePresetBtn.className = 'params-btn-danger';
    deletePresetBtn.textContent = 'Delete';
    const presetName = document.createElement('input');
    presetName.type = 'text';
    presetName.maxLength = 80;
    presetName.placeholder = 'Preset name…';
    presetName.setAttribute('aria-label', 'New preset name');
    const savePresetBtn = document.createElement('button');
    savePresetBtn.type = 'button';
    savePresetBtn.className = 'params-btn-secondary';
    savePresetBtn.textContent = 'Save as preset';

    presetBar.append(presetSelect, applyPresetBtn, deletePresetBtn, presetName, savePresetBtn);

    const statusLine = document.createElement('div');
    statusLine.className = 'params-status';
    statusLine.hidden = true;

    const inputs = new Map();
    const groupsWrap = document.createElement('div');
    groupsWrap.className = 'params-groups';

    for (const group of GROUPS) {
      if (group.id === 'runtime' && scope !== 'server') continue;
      const details = document.createElement('details');
      details.className = 'param-group';
      details.open = Boolean(group.open);
      const summary = document.createElement('summary');
      summary.textContent = group.title;
      const grid = document.createElement('div');
      grid.className = 'params-grid';

      for (const field of group.fields) {
        const label = document.createElement(field.type === 'profiles' ? 'div' : 'label');
        label.className = ['profiles', 'textarea', 'stop'].includes(field.type) ? 'param-field param-wide' : 'param-field';
        const title = document.createElement('span');
        title.className = 'param-label';
        title.textContent = field.label;
        if (field.type !== 'profiles') label.append(title);

        let control, picker;
        if (field.type === 'profiles') {
          picker = profilePicker(() => {
            setDirty(true);
            onProfileChange?.();
          });
          control = picker.root;
        } else if (field.type === 'select' || field.type === 'bool') {
          control = document.createElement('select');
          const opts = field.type === 'bool'
            ? [['', field.defaultLabel || 'Default'], ['true', field.trueLabel || 'Enabled'], ['false', field.falseLabel || 'Disabled']]
            : field.options;
          for (const [val, text] of opts) control.add(new Option(text, val));
        } else if (field.type === 'textarea') {
          control = document.createElement('textarea');
          control.rows = 3;
          control.placeholder = field.placeholder || '';
        } else {
          control = document.createElement('input');
          control.type = (field.type === 'int' || field.type === 'float') ? 'number' : 'text';
          if (field.min !== undefined) control.min = String(field.min);
          if (field.max !== undefined) control.max = String(field.max);
          if (field.step !== undefined) control.step = String(field.step);
          control.placeholder = field.placeholder || '';
        }
        control.dataset.paramKey = field.key;
        control.addEventListener('input', () => setDirty(true));
        control.addEventListener('change', () => setDirty(true));
        label.append(control);
        let hint;
        if (field.hint) {
          hint = document.createElement('small');
          hint.className = 'param-hint';
          hint.textContent = field.hint;
          label.append(hint);
        }
        inputs.set(field.key, { field, control, hint, label, details, picker });
        grid.append(label);
      }

      details.append(summary, grid);
      if (group.id === 'runtime' && loadActions) root.append(details, loadActions);
      else groupsWrap.append(details);
    }

    const actions = document.createElement('div');
    actions.className = 'params-actions';
    const saveBtn = document.createElement('button');
    saveBtn.type = 'button';
    saveBtn.className = 'params-btn-primary';
    saveBtn.textContent = 'Save parameters';
    const saveApplyBtn = document.createElement('button');
    saveApplyBtn.type = 'button';
    saveApplyBtn.className = 'params-btn-secondary';
    saveApplyBtn.textContent = 'Save & reload active model';
    saveApplyBtn.hidden = scope !== 'chat';
    const cancelBtn = document.createElement('button');
    cancelBtn.className = 'params-btn-secondary';
    cancelBtn.type = 'button';
    cancelBtn.textContent = 'Cancel loading';
    cancelBtn.hidden = true;
    let reload = null;
    cancelBtn.onclick = () => reload?.abort();
    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'params-btn-secondary';
    resetBtn.textContent = 'Reset to defaults';
    actions.append(saveBtn, saveApplyBtn, cancelBtn, resetBtn);

    root.append(topInfo, presetBar, statusLine, groupsWrap, actions);
    container.append(root);

    function showStatus(msg, isError = false) {
      statusLine.textContent = msg || '';
      statusLine.classList.toggle('error', Boolean(isError));
      statusLine.hidden = !msg;
      if (onStatus) onStatus(msg, isError);
    }

    function setDirty(value) {
      dirty = Boolean(value);
      dirtyBadge.hidden = !dirty;
    }

    function renderPresetOptions() {
      const prev = presetSelect.value;
      const entries = Object.values(cachedSettings.presets || {}).sort((a, b) => a.name.localeCompare(b.name));
      presetSelect.replaceChildren();
      presetSelect.add(new Option(entries.length ? 'Choose a preset…' : 'No saved presets', ''));
      for (const p of entries) presetSelect.add(new Option(p.name, p.id));
      if (entries.some(p => p.id === prev)) presetSelect.value = prev;
      const selected = cachedSettings.presets?.[presetSelect.value];
      presetName.placeholder = selected ? `Update "${selected.name}" or enter new name` : 'Preset name…';
      applyPresetBtn.disabled = !presetSelect.value || !activeModel;
      deletePresetBtn.disabled = !presetSelect.value;
    }

    function writeFields(params) {
      const p = params || {};
      for (const [key, { field, control, picker }] of inputs.entries()) {
        let val = p[key];
        if (picker) {
          picker.sync(modelMeta, val ?? defaultProfile?.(activeModel) ?? 'off');
          continue;
        }
        if (key === 'reasoning_effort' && modelMeta?.chat_format?.reasoning_efforts) {
          val ??= p.enable_thinking == null ? '' : (p.enable_thinking ? 'high' : 'off');
          val = ({none: 'off', minimal: 'low', medium: 'low', max: 'xhigh'})[val] ?? val;
        }
        if (val === undefined || val === null) {
          control.value = '';
        } else if (field.type === 'bool') {
          control.value = val ? 'true' : 'false';
        } else if (field.type === 'stop') {
          control.value = Array.isArray(val) ? val.join(', ') : String(val);
        } else {
          control.value = String(val);
        }
      }
      setDirty(false);
    }

    function readFields() {
      const out = {};
      for (const [key, { field, control, picker }] of inputs.entries()) {
        if (picker) {
          out[key] = control.disabled ? null : picker.value();
          continue;
        }
        if ((key === 'reasoning_effort' && !modelMeta?.chat_format?.reasoning_efforts) ||
            (key === 'enable_thinking' && modelMeta?.chat_format?.reasoning_efforts)) {
          out[key] = null;
          continue;
        }
        if (control.validity?.badInput) {
          throw new Error(`${field.label} must be a valid number`);
        }
        const raw = control.value;
        if (field.type === 'textarea') {
          out[key] = raw.trim() ? raw : null;
          continue;
        }
        const trimmed = raw.trim();
        if (!trimmed) {
          out[key] = null;
          continue;
        }
        if (field.type === 'bool') {
          out[key] = trimmed === 'true';
        } else if (field.type === 'int' || field.valueType === 'int') {
          const n = Number(trimmed);
          if (!Number.isInteger(n)) throw new Error(`${field.label} must be a whole number`);
          if (key === 'max_tokens' && (n === 0 || n < -1)) {
            throw new Error('Max output tokens must be -1 or at least 1');
          }
          out[key] = n;
        } else if (field.type === 'float') {
          const n = Number(trimmed);
          if (!Number.isFinite(n)) throw new Error(`${field.label} must be a valid number`);
          out[key] = n;
        } else if (field.type === 'gpu_layers') {
          const lowered = trimmed.toLowerCase();
          if (['auto', 'all', 'max'].includes(lowered)) out[key] = 'auto';
          else if (/^\d+$/.test(trimmed) && Number.isSafeInteger(Number(trimmed))) out[key] = Number(trimmed);
          else throw new Error("GPU offload layers must be 'auto' or a nonnegative integer");
        } else if (field.type === 'stop') {
          const items = parseStopList(trimmed);
          out[key] = items.length ? items : null;
        } else {
          out[key] = trimmed;
        }
      }
      return out;
    }

    function setModel(modelObj, { forceRefresh = false } = {}) {
      const nextId = modelObj?.id || null;
      const changedModel = nextId !== activeModel;
      activeModel = nextId;
      modelMeta = modelObj || null;
      const native = modelMeta?.native_context;
      ctxBadge.textContent = activeModel
        ? `Model: ${modelMeta?.name || activeModel}${native ? ` · Native ctx: ${native.toLocaleString()}` : ''}`
        : 'Select a model to configure parameters';
      const ctxCtrl = inputs.get('context_length')?.control;
      if (ctxCtrl) {
        ctxCtrl.placeholder = native ? `Default (Native: ${native.toLocaleString()})` : 'Default (4096)';
      }
      const disabled = !activeModel;
      for (const { field, control, label, details, picker } of inputs.values()) {
        control.disabled = disabled;
        if (field.key === 'enable_thinking' || field.key === 'reasoning_effort') {
          const hasEffort = Boolean(modelMeta?.chat_format?.reasoning_efforts);
          label.hidden = field.key === 'reasoning_effort' ? !hasEffort
            : hasEffort || modelMeta?.chat_format?.can_toggle_thinking === false;
          control.disabled = disabled || label.hidden;
        }
        if (picker) {
          control.disabled = disabled || !picker.sync(modelMeta, picker.value());
          details.hidden = control.disabled;
        }
      }
      saveBtn.disabled = saveApplyBtn.disabled = resetBtn.disabled = disabled || Boolean(reload);
      savePresetBtn.disabled = disabled;
      if (changedModel || forceRefresh) {
        writeFields(getModelParams(scope, activeModel));
        showStatus('');
      }
      renderPresetOptions();
    }

    presetSelect.addEventListener('change', () => {
      applyPresetBtn.disabled = !presetSelect.value || !activeModel;
      deletePresetBtn.disabled = !presetSelect.value;
      const selected = cachedSettings.presets?.[presetSelect.value];
      presetName.placeholder = selected ? `Update "${selected.name}" or enter new name` : 'Preset name…';
    });

    applyPresetBtn.addEventListener('click', async () => {
      if (!activeModel || !presetSelect.value) return;
      try {
        showStatus('Applying preset…');
        const res = await applyPreset(presetSelect.value, scope, activeModel);
        writeFields(res.params);
        showStatus(`Applied preset "${cachedSettings.presets?.[presetSelect.value]?.name || presetSelect.value}".`);
        if (onApplied) onApplied(res);
      } catch (err) {
        showStatus(err.message, true);
      }
    });

    savePresetBtn.addEventListener('click', async () => {
      if (!activeModel) return;
      const chosen = cachedSettings.presets?.[presetSelect.value];
      const name = presetName.value.trim() || chosen?.name || '';
      if (!name) {
        showStatus('Enter a preset name before saving.', true);
        presetName.focus();
        return;
      }
      try {
        const params = readFields();
        const compact = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== null));
        showStatus('Saving preset…');
        const res = await savePreset(name, compact, presetName.value.trim() ? null : chosen?.id || null);
        renderPresetOptions();
        presetSelect.value = res.preset.id;
        presetName.value = '';
        applyPresetBtn.disabled = false;
        deletePresetBtn.disabled = false;
        showStatus(`Saved preset "${res.preset.name}".`);
      } catch (err) {
        showStatus(err.message, true);
      }
    });

    deletePresetBtn.addEventListener('click', async () => {
      if (!presetSelect.value) return;
      const id = presetSelect.value;
      const label = cachedSettings.presets?.[id]?.name || id;
      try {
        await deletePreset(id);
        presetSelect.value = '';
        renderPresetOptions();
        showStatus(`Deleted preset "${label}".`);
      } catch (err) {
        showStatus(err.message, true);
      }
    });

    async function doSave(apply) {
      if (!activeModel || reload) return;
      const model = activeModel;
      try {
        const params = { ...readFields(), ...(getExtraParams ? getExtraParams() : {}) };
        if (apply) {
          reload = new AbortController();
          saveBtn.disabled = saveApplyBtn.disabled = resetBtn.disabled = true;
          presetBar.inert = groupsWrap.inert = true;
          cancelBtn.hidden = false;
          onReload?.(model, reload);
        }
        showStatus(apply ? 'Saving and applying model configuration…' : 'Saving parameters…');
        const res = await saveModelParams(scope, model, params, { apply, replace: true, signal: reload?.signal });
        if (model !== activeModel) return;
        writeFields(res.params);
        showStatus(apply ? 'Parameters saved and model reloaded.' : 'Parameters saved for this model.');
        if (onApplied) onApplied(res);
      } catch (err) {
        if (reload?.signal.aborted) {
          // The server saves settings before starting the model.
          try { await refreshSettings(); } catch {}
          if (model === activeModel) showStatus('Model loading cancelled.');
        } else if (model === activeModel) showStatus(err.message, true);
      } finally {
        if (apply && reload) {
          onReloadEnd?.(reload);
          reload = null;
          cancelBtn.hidden = true;
          saveBtn.disabled = saveApplyBtn.disabled = resetBtn.disabled = !activeModel;
          presetBar.inert = groupsWrap.inert = false;
        }
      }
    }

    saveBtn.addEventListener('click', () => doSave(false));
    saveApplyBtn.addEventListener('click', () => doSave(true));

    resetBtn.addEventListener('click', async () => {
      if (!activeModel) return;
      try {
        showStatus('Resetting parameters…');
        const res = await resetModelParams(scope, activeModel);
        writeFields(res.params);
        showStatus('Reset parameters for this model to defaults.');
        if (onApplied) onApplied(res);
      } catch (err) {
        showStatus(err.message, true);
      }
    });

    window.addEventListener('lmengine-settings-changed', () => {
      renderPresetOptions();
      if (activeModel && !dirty) writeFields(getModelParams(scope, activeModel));
    });

    return {
      setModel,
      profile: () => inputs.get('optimization')?.picker.value() || 'off',
      setProfile(value) {
        inputs.get('optimization')?.picker.sync(modelMeta, value);
        setDirty(true);
        onProfileChange?.();
      },
      readParams: readFields,
      writeParams: writeFields,
      showStatus,
      isDirty: () => dirty,
    };
  }

  const profileNames = {
    repeat: 'N-gram drafting', prefill: 'Tuned prefill', memory: 'Q8 KV cache', basinkv: 'BasinKV',
  };
  function profileLabels(value) {
    return (value || 'off').split('+').map(key => profileNames[key]).filter(Boolean);
  }

  function profilePicker(onChange) {
    const root = document.createElement('div');
    root.className = 'profile-picker';
    root.setAttribute('role', 'group');
    root.setAttribute('aria-label', 'Model optimization');
    const head = document.createElement('div');
    head.className = 'profile-heading';
    const title = document.createElement('strong');
    title.textContent = 'Optimizations';
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.textContent = 'Clear all';
    head.append(title, clear);
    const options = document.createElement('div');
    options.className = 'profile-options';
    const hint = document.createElement('small');
    root.append(head, options, hint);
    const choices = [];
    let cuda = false;
    const value = () => choices.filter(c => c.box.checked).map(c => c.key).join('+') || 'off';
    function changed() {
      clear.disabled = value() === 'off';
      onChange(value());
    }
    for (const [key, name] of Object.entries(profileNames)) {
      const row = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.value = key;
      const text = document.createElement('span');
      text.textContent = name;
      row.append(box, text);
      options.append(row);
      choices.push({key, row, box, text});
      box.onchange = () => {
        if (box.checked) {
          for (const other of choices) {
            if (key === other.key) continue;
            if ((key === 'basinkv' && (cuda || other.key === 'memory')) ||
                (other.key === 'basinkv' && (cuda || key === 'memory'))) other.box.checked = false;
          }
        }
        changed();
      };
    }
    clear.onclick = () => {
      for (const {box} of choices) box.checked = false;
      changed();
    };
    function sync(model, selection) {
      const allowed = model?.optimizations || ['off'];
      const selected = selection.split('+');
      cuda = model?.backend === 'cuda';
      for (const {key, row, box, text} of choices) {
        row.hidden = box.disabled = !allowed.includes(key);
        box.checked = !row.hidden && selected.includes(key);
        if (key === 'basinkv') text.textContent = 'BasinKV · ' + (cuda ? 'CUDA' : 'Apple Q4');
      }
      clear.disabled = value() === 'off';
      hint.textContent = !allowed.includes('basinkv') ? 'Select any combination. Clear all to turn off.'
        : cuda ? 'BasinKV runs alone on CUDA. The other options can run together.'
        : 'Combine drafting and prefill with one cache. Selecting Q8 or BasinKV replaces the other.';
      return allowed.length > 1;
    }
    return {root, sync, value};
  }

  window.LMengineParams = {
    profilePicker,
    profileLabels,
    ALL_KEYS,
    LOAD_KEY_SET,
    refreshSettings,
    getSettings: () => cachedSettings,
    getModelParams,
    saveModelParams,
    resetModelParams,
    savePreset,
    applyPreset,
    deletePreset,
    createEditor,
  };
})();
