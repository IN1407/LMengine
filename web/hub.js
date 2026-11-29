(() => {
  const dialog = document.querySelector('#hub-dialog');
  const content = document.querySelector('#hub-content');
  const jobsEl = document.querySelector('#hub-jobs');
  const query = document.querySelector('#hub-query');
  const format = document.querySelector('#hub-format');
  const form = document.querySelector('#hub-search-form');
  let repository = null, results = [], jobs = [], selected = new Set(), timer = null, searchSeq = 0, submitting = false;
  const completed = new Set();
  const pendingJobs = new Set();

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function button(label, className, action) {
    const node = el('button', className, label); node.type = 'button'; node.addEventListener('click', action); return node;
  }
  async function api(url, options) {
    const response = await fetch(url, options);
    let body; try { body = await response.json(); } catch { body = {}; }
    if (!response.ok) throw new Error(body.error?.message || (typeof body.error === 'string' && body.error) || body.detail?.message || (typeof body.detail === 'string' && body.detail) || `Request failed (${response.status})`);
    return body;
  }
  const post = (url, data) => api(url, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data) });
  function bytes(value) {
    if (value === null || value === undefined) return 'Size unknown';
    const n = Number(value); if (!Number.isFinite(n) || n < 0) return 'Size unknown';
    const units = ['B','KB','MB','GB','TB']; let v = n, i = 0;
    while (v >= 1000 && i < units.length - 1) { v /= 1000; i++; }
    return `${v.toFixed(i && v < 10 ? 1 : 0)} ${units[i]}`;
  }
  function count(value) { return Number(value || 0).toLocaleString(); }
  function empty(title, message) { const box = el('div','hub-empty'); box.append(el('strong','',title), document.createTextNode(message)); return box; }
  function errorBox(message, retry) {
    const box = el('div','hub-error'); box.append(el('div','',String(message)));
    if (retry) box.append(button('Try again','hub-secondary',retry));
    return box;
  }
  function repoLink(id) {
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(id || '')) return null;
    const link = el('a','hub-repo-link','View repository on Hugging Face');
    link.href = `https://huggingface.co/${id}`; link.target = '_blank'; link.rel = 'noopener noreferrer'; return link;
  }
  async function search() {
    const seq = ++searchSeq; repository = null; selected.clear();
    content.replaceChildren(empty('Searching Hugging Face…','Finding available repositories.'));
    try {
      const data = await api(`/api/hub/search?${new URLSearchParams({q:query.value.trim(),format:format.value})}`);
      if (seq !== searchSeq) return;
      results = Array.isArray(data.models) ? data.models : []; renderResults();
    } catch (error) { if (seq === searchSeq) content.replaceChildren(errorBox(error.message,search)); }
  }
  function renderResults() {
    ++searchSeq; repository = null; content.replaceChildren();
    const heading = el('div','hub-section-heading');
    const title = el('div'); title.append(el('span','hub-kicker','EXPLORE'),el('h3','',query.value.trim() ? 'Search results' : 'Popular models'));
    heading.append(title,el('span','hub-section-note',`${results.length} repositories`)); content.append(heading);
    if (!results.length) { content.append(empty('No models found','Try another search or choose a different format.')); return; }
    results.forEach(model => {
      const id = model.id || model.repo_id; if (!id) return;
      const card = button('', 'hub-result', () => openRepo(id));
      const info = el('span','hub-result-main');
      info.append(el('span','hub-result-title',id),el('span','hub-result-meta',`${count(model.downloads)} downloads  ·  ${count(model.likes)} likes${model.gated ? '  ·  Gated' : ''}`));
      card.append(el('span','hub-result-icon','◇'),info); content.append(card);
    });
  }
  async function openRepo(id, revision = '') {
    const seq = ++searchSeq; selected.clear();
    content.replaceChildren(button('Back to results','hub-back',renderResults),empty('Loading model files…','Checking available variants.'));
    try {
      const data = await api(`/api/hub/repository?${new URLSearchParams({repo_id:id,revision})}`);
      if (seq !== searchSeq) return;
      repository = data; renderRepo();
    } catch (error) {
      if (seq !== searchSeq) return;
      content.replaceChildren(button('Back to results','hub-back',renderResults), errorBox(error.message,()=>openRepo(id,revision)));
      const link = repoLink(id); if (link) content.append(link);
    }
  }
  function variantState(variant) {
    const matching = jobs.filter(job => job.repo_id === repository?.repo_id &&
      job.revision === repository?.revision && job.variant_ids?.includes(variant.id));
    const installed = variant.installed || matching.some(job => job.status === 'completed');
    const active = matching.find(job => job.status === 'queued' || job.status === 'downloading');
    return { disabled: variant.downloadable === false || installed || Boolean(active) || submitting,
      label: installed ? 'Installed' : active ? 'Downloading…' : 'Download' };
  }
  function syncVariantControls() {
    if (!repository) return;
    const variants = new Map((repository.variants || []).map(variant => [variant.id, variant]));
    content.querySelectorAll('.hub-variant').forEach(card => {
      const variant = variants.get(card.dataset.variantId); if (!variant) return;
      const state = variantState(variant), check = card.querySelector('input[type=checkbox]');
      check.disabled = state.disabled;
      const download = card.querySelector('.hub-secondary');
      download.disabled = state.disabled; download.textContent = state.label;
      if (state.disabled) { selected.delete(variant.id); check.checked = false; }
    });
    updateSelection();
  }
  function renderRepo() {
    const repo = repository; if (!repo) return;
    content.replaceChildren(button('Back to results','hub-back',renderResults));
    const heading = el('div','hub-section-heading'); const title = el('div');
    title.append(el('span','hub-kicker','MODEL REPOSITORY'),el('h3','hub-repo-title',repo.repo_id)); heading.append(title); content.append(heading);
    const link = repoLink(repo.repo_id); if (link) content.append(link);
    if (repo.gated) content.append(errorBox('This repository may require access approval. Visit Hugging Face to review its terms and sign in locally before downloading.'));
    const variants = Array.isArray(repo.variants) ? repo.variants : [];
    if (!variants.length) { content.append(empty('No downloadable variants found','This repository has no supported model files.')); return; }
    const section = el('div','hub-section-heading'); section.append(el('h3','','Choose model files'),el('span','hub-section-note',`${variants.length} variants`)); content.append(section);
    variants.forEach(variant => {
      const card = el('div','hub-variant'); card.dataset.variantId = variant.id;
      const top = el('div','hub-variant-top'); const label = el('label'); const state = variantState(variant);
      const check = document.createElement('input'); check.type = 'checkbox'; check.checked = selected.has(variant.id); check.disabled = state.disabled;
      check.addEventListener('change', () => { if (check.checked) selected.add(variant.id); else selected.delete(variant.id); updateSelection(); });
      label.append(check,el('span','',variant.label || variant.quantization || variant.id));
      const download = button(state.label,'hub-secondary',()=>downloadVariants([variant.id])); download.disabled = state.disabled;
      top.append(label,el('span','hub-variant-size',bytes(variant.size)),download); card.append(top);
      if (variant.format || variant.quantization) card.append(el('div','hub-variant-format',[variant.format,variant.quantization].filter(Boolean).join(' · ')));
      if (variant.reason) card.append(el('div','hub-reason',variant.reason));
      const files = Array.isArray(variant.files) ? variant.files : [];
      if (files.length) {
        const details = el('details','hub-files'); details.append(el('summary','',`${files.length} ${files.length === 1 ? 'file' : 'files'}${files.length > 1 ? ' · all parts download together' : ''}`));
        const list = el('ul'); files.forEach(file => list.append(el('li','',`${file.name || file.path || file}${file.size ? ` · ${bytes(file.size)}` : ''}`))); details.append(list); card.append(details);
      }
      content.append(card);
    });
    const selection = el('div','hub-selection'); selection.append(el('span','', ''),button('Download selected','hub-primary',()=>downloadVariants([...selected]))); content.append(selection); updateSelection();
  }
  function updateSelection() {
    const bar = content.querySelector('.hub-selection'); if (!bar) return;
    const choices = (repository?.variants || []).filter(variant => selected.has(variant.id));
    const size = choices.every(variant => variant.size != null) ? choices.reduce((total, variant) => total + variant.size, 0) : null;
    bar.querySelector('span').textContent = `${selected.size} selected${selected.size ? ` · ${bytes(size)}` : ''}`;
    bar.querySelector('button').disabled = !selected.size || submitting;
  }
  async function downloadVariants(ids) {
    if (!repository || !ids.length || submitting) return;
    const repo = repository;
    submitting = true; renderRepo(); let failure = null;
    try {
      await post('/api/hub/download',{repo_id:repo.repo_id,revision:repo.revision,variant_ids:ids});
      selected.clear(); await refreshJobs();
    } catch (error) { failure = error; }
    finally { submitting = false; if (repository === repo) { renderRepo(); if (failure) content.prepend(errorBox(failure.message,()=>downloadVariants(ids))); } }
  }
  async function refreshJobs() {
    try {
      const data = await api('/api/hub/downloads'); jobs = Array.isArray(data.jobs) ? data.jobs : [];
      syncVariantControls();
      jobsEl.replaceChildren();
      if (!jobs.length) { jobsEl.append(empty('No downloads yet','Choose a model to get started.')); return; }
      jobs.forEach(job => {
        if (job.status === 'completed' && !completed.has(job.id)) { completed.add(job.id); window.dispatchEvent(new Event('models-updated')); }
        const card = el('div','hub-job'); card.append(el('div','hub-job-title',job.repo_id || 'Model download'));
        if (job.variant_ids?.length) card.append(el('div','hub-file-meta',job.variant_ids.map(id => id.slice(id.indexOf(':') + 1)).join(', ')));
        const status = job.status || 'queued'; let description = status.charAt(0).toUpperCase() + status.slice(1);
        if (status === 'downloading') description += ` · ${bytes(job.downloaded_bytes)}${job.total_bytes ? ` / ${bytes(job.total_bytes)}` : ''}${job.speed ? ` · ${bytes(job.speed)}/s` : ''}`;
        if (status === 'completed') description += ' · Added to local library';
        card.append(el('div','hub-job-status',description));
        if (status === 'downloading' || status === 'queued') { const progress = document.createElement('progress'); progress.setAttribute('aria-label','Download progress'); if (job.total_bytes > 0) { progress.max = job.total_bytes; progress.value = job.downloaded_bytes || 0; } card.append(progress); }
        if (job.current_file && status === 'downloading') card.append(el('div','hub-file-meta',job.current_file));
        if (job.error) card.append(el('div','hub-error',job.error));
        const actions = el('div','hub-job-actions');
        if (status === 'queued' || status === 'downloading') { const cancel = button('Cancel','hub-secondary',async()=>{ if (pendingJobs.has(job.id)) return; pendingJobs.add(job.id); cancel.disabled = true; try { await post('/api/hub/cancel',{job_id:job.id}); pendingJobs.delete(job.id); await refreshJobs(); } catch (error) { pendingJobs.delete(job.id); card.append(errorBox(error.message)); cancel.disabled = false; } }); cancel.disabled = pendingJobs.has(job.id); actions.append(cancel); }
        if ((status === 'error' || status === 'cancelled') && job.variant_ids?.length) { const retry = button('Retry','hub-secondary',async()=>{ if (pendingJobs.has(job.id)) return; pendingJobs.add(job.id); retry.disabled = true; try { await post('/api/hub/download',{repo_id:job.repo_id,revision:job.revision,variant_ids:job.variant_ids}); pendingJobs.delete(job.id); await refreshJobs(); } catch (error) { pendingJobs.delete(job.id); card.append(errorBox(error.message)); retry.disabled = false; } }); retry.disabled = pendingJobs.has(job.id); actions.append(retry); }
        if (status === 'error') { const link = repoLink(job.repo_id); if (link) actions.append(link); }
        card.append(actions); jobsEl.append(card);
      });
    } catch (error) { jobsEl.replaceChildren(errorBox(error.message,refreshJobs)); }
  }
  document.querySelector('#hub-open').addEventListener('click',()=>{ dialog.showModal(); query.focus(); search(); refreshJobs(); timer = setInterval(refreshJobs,2000); });
  document.querySelector('.hub-close').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>{ clearInterval(timer); timer = null; });
  form.addEventListener('submit',event=>{ event.preventDefault(); search(); });
  format.addEventListener('change',search);
})();
