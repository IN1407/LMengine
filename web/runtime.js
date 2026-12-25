// Local folder management, one-click inference and non-destructive packing.
// app.js owns the conversation, inventory and polling lifecycle.
(() => {
  "use strict";
  const features = ["loop", "coconut", "littlebit"];
  const names = {loop:"Loop", coconut:"Coconut", littlebit:"LittleBit"};
  const labels = list => list.map(k => names[k]).join(" + ");
  const chosen = new Set();
  let previewKey = "", preview = null, timer;
  const hints = {
    loop: "Repeat the decoder at each token position with a separate cache for each pass.",
    coconut: "Feed the last hidden state back at the next position before generating text.",
    littlebit: "Pack supported weights into scaled binary factors. This can reduce answer quality.",
  };
  const params = window.LMengineParams;
  const pendingProfiles = new Map();
  let starting = false;
  let owner = null;
  let foldersBusy = false;
  let deleting = false;
  let deletion = null;

  async function call(path, body) {
    const response = await fetch(path, body === undefined ? {cache:"no-store"} :
      {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || "Library request failed.");
    return data;
  }

  async function refreshLibrary() {
    if (pollPending) await pollPending;
    await poll();
    if (inventory.unreachable) throw new Error("Could not refresh the local model library.");
  }

  function selectModel(id) {
    if (!inventory.models.some(m => m.id === id)) return;
    $("models").value = id;
    $("models").onchange({target:$("models")});
    renderMessages();
  }

  const deleteDialog = $("delete-model-dialog");
  $("delete-model-cancel").onclick = () => deleteDialog.close();
  deleteDialog.onclose = () => { deletion = null; };
  $("delete-model").onclick = async () => {
    const model = current().model;
    if (!model || deleting) return;
    deleting = true;
    notice("");
    updateControls();
    try {
      const plan = await modelAction("/api/models/delete", {action:"preview", model});
      if (current().model !== model) return;
      deletion = plan;
      $("delete-model-title").textContent = plan.variant ? "Delete variant?" : "Delete model?";
      $("delete-model-name").textContent = plan.name;
      $("delete-model-copy").textContent = (plan.variant ?
        "The original model and any weights used by other variants will stay on disk." :
        "This permanently removes the selected model’s files from disk.") + " Your chats will be kept.";
      $("delete-dependents").hidden = !plan.dependents.length;
      $("delete-variants").replaceChildren(...plan.dependents.map(name => el("li", "", name)));
      $("delete-details").open = false;
      const size = plan.size < 1024 ** 2 ? fmt.format(plan.size) + " bytes" : bytes(plan.size);
      $("delete-file-summary").textContent = plan.files.length + (plan.files.length === 1 ? " file" : " files") +
        " to delete · " + size;
      $("delete-files").replaceChildren(...plan.files.map(path => el("li", "", path)));
      deleteDialog.showModal();
    } catch (error) { notice(error.message); }
    finally { deleting = false; updateControls(); }
  };
  $("delete-model-confirm").onclick = async () => {
    if (!deletion || deleting) return;
    const {model, confirmation, name} = deletion;
    deleting = true;
    deleteDialog.close();
    updateControls();
    try {
      const result = await modelAction("/api/models/delete", {action:"delete", model, confirmation});
      const chat = current();
      if (result.deleted.includes(chat.model)) {
        chat.model = result.source_id || "";
        chat.use_ssd = false;
        chosen.clear();
        save();
      }
      runtimeRevision++;
      await refreshLibrary();
      modelOptions();
      notice("Deleted " + name + ". Your chats were kept.");
    } catch (error) { notice(error.message); }
    finally { deleting = false; updateControls(); }
  };

  function reportFolder(text, error = false) {
    const status = $("folder-status");
    status.textContent = text;
    status.hidden = !text;
    status.classList.toggle("is-error", error);
  }

  function showFolders(data) {
    const list = $("folder-list");
    list.replaceChildren();
    for (const folder of data.folders) {
      const row = el("div", "folder-entry");
      const detail = el("div");
      const count = folder.count + (folder.count === 1 ? " model" : " models");
      detail.append(el("strong", "", folder.path),
        el("span", "", (folder.primary ? "Primary library" : "Read-only") + " · " +
          (folder.available ? count : "Offline")));
      row.append(icon("folder"), detail);
      if (folder.primary) {
        const open = el("button", "folder-link", "Open in " + (data.file_manager || "File Manager"));
        open.id = "open-models-folder";
        open.type = "button";
        open.disabled = !folder.available;
        open.title = folder.available ? folder.path : "The primary models folder is unavailable.";
        open.onclick = async () => {
          if (!data.file_manager) return reportFolder("Restart LMengine to enable opening the models folder.", true);
          open.disabled = true;
          reportFolder("");
          try {
            await call("/api/folders", {action:"open"});
          } catch (error) {
            reportFolder(error.message, true);
          } finally {
            open.disabled = false;
          }
        };
        row.append(open);
      } else {
        const remove = el("button", "folder-link", "Remove");
        remove.type = "button";
        remove.setAttribute("aria-label", "Remove " + folder.path + " from the library");
        remove.onclick = () => folders({action:"remove", path:folder.path});
        row.append(remove);
      }
      list.append(row);
    }
  }

  async function folders(change) {
    if (foldersBusy) return;
    foldersBusy = true;
    $("folders-add").disabled = true;
    $("folder-results").hidden = true;
    reportFolder(change?.action === "add" ? "Scanning local models…" : "");
    try {
      const data = await call("/api/folders", change);
      showFolders(data);
      if (!change) return;
      await refreshLibrary();
      if (change.action === "remove") {
        reportFolder("Folder removed. All files are still on disk.");
        return;
      }
      const matches = data.selection.map(id => inventory.models.find(m => m.id === id)).filter(Boolean);
      if (!matches.length) {
        reportFolder("Folder indexed. No model found yet. Add a GGUF file or a checkpoint with config.json and weights.");
        return;
      }
      $("folder-path").value = "";
      const first = matches.find(m => m.available) || matches[0];
      selectModel(first.id);
      if (matches.length === 1) {
        $("folders-dialog").close();
        notice("Selected " + modelName(first.id));
        return;
      }
      reportFolder("Found " + matches.length + " models. Choose one for this conversation.");
      const results = $("folder-results");
      results.hidden = false;
      results.replaceChildren();
      for (const model of matches) {
        const button = el("button", "folder-model", modelName(model.id));
        button.type = "button";
        button.append(el("span", "", model.available === false ? model.reason : model.id.split("/").slice(2).join("/")));
        button.onclick = () => { selectModel(model.id); $("folders-dialog").close(); notice(""); };
        results.append(button);
      }
    } catch (error) {
      reportFolder(error.message, true);
    } finally {
      foldersBusy = false;
      $("folders-add").disabled = false;
    }
  }

  $("folders-open").onclick = () => {
    $("folders-dialog").showModal();
    $("folder-path").focus();
    return folders();
  };
  $("folders-close").onclick = () => $("folders-dialog").close();
  $("folders-form").onsubmit = event => {
    event.preventDefault();
    return folders({action:"add",path:$("folder-path").value.trim()});
  };

  async function saveProfiles(value) {
    const id = current().model;
    if (!id || running.has(current().id)) return;
    notice("");
    const saving = pendingProfiles.has(id);
    pendingProfiles.set(id, value);
    updateControls();
    if (saving) return;
    try {
      await settingsReady;
      do {
        value = pendingProfiles.get(id);
        await params.saveModelParams("chat", id, {optimization:value}, {replace:false});
      } while (pendingProfiles.get(id) !== value);
    } catch (error) {
      if (current().model === id) notice(error.message);
    } finally {
      pendingProfiles.delete(id);
      updateControls();
    }
  }
  for (const key of features) {
    const button = $("mode-" + key);
    button.title = hints[key];
    button.onclick = () => {
      if (!chosen.delete(key)) chosen.add(key);
      notice("");
      updateControls();
    };
  }
  const picker = params.profilePicker(saveProfiles);
  const panel = $("profile-panel");
  panel.append(picker.root);
  function placePanel() {
    const anchor = $("quick-profile").getBoundingClientRect();
    panel.style.left = Math.max(10, Math.min(anchor.right, innerWidth - 10) - panel.offsetWidth) + "px";
    panel.style.top = anchor.bottom + 8 + "px";
  }
  panel.addEventListener("toggle", placePanel);
  window.addEventListener("resize", placePanel);

  const slider = $("littlebit-percent");
  const coverageLabels = {
    routed: "Compress routed experts",
    projections: "Compress projections",
    layers: "Compress layers",
  };
  let coverageModel;
  slider.oninput = () => { notice(""); updateControls(); };
  $("littlebit-reset").onclick = () => {
    slider.value = slider.defaultValue;
    slider.oninput();
  };

  function configureCoverage(model, locked) {
    const kind = model?.packing?.coverage;
    const show = Boolean(chosen.has("littlebit") && kind);
    $("littlebit-control").hidden = !show;
    if (coverageModel !== model?.id) {
      coverageModel = model?.id;
      slider.min = kind === "projections" ? "1" : "0";
      slider.defaultValue = kind === "projections" ? "100" : "0";
      slider.value = model?.littlebit_percent ?? slider.defaultValue;
    }
    if (!show) return;
    const value = Number(slider.value);
    $("littlebit-label").textContent = coverageLabels[kind];
    const label = kind === "layers" && !value ? "Auto" : value + "%";
    $("littlebit-value").value = label;
    slider.setAttribute("aria-valuetext", label);
    slider.disabled = Boolean(locked);
    $("littlebit-reset").disabled = slider.disabled || slider.value === slider.defaultValue;
    return value;
  }

  function coverageDetail(model, percent) {
    const kind = model.packing.coverage;
    const parts = [];
    if (kind === "routed" && !percent) {
      parts.push("Shared experts only");
    } else if (kind === "layers") {
      parts.push(percent ? "Middle layers first" : "Default selection");
    }
    if (preview?.eligible_count && (kind !== "routed" || percent)) {
      parts.push((kind === "routed" ? "Shared + " : "") + preview.selected_count + " of " + preview.eligible_count +
        (kind === "routed" ? " routed banks" : " projections"));
    }
    const savings = preview?.estimated_savings_bytes;
    if (Number.isFinite(savings)) {
      const change = kind === "layers" ? (savings >= 0 ? " smaller GGUF" : " larger GGUF")
        : (savings >= 0 ? " less weight memory" : " more weight memory");
      parts.push("~" + bytes(Math.abs(savings)) + change);
    }
    $("littlebit-detail").textContent = parts.join(" · ");
  }

  function checkSelection(model, selection, percent) {
    const key = JSON.stringify([model?.id, selection, percent, model?.available, model?.features, inventory.unreachable, inventory.packing?.job_id, inventory.packing?.status]);
    if (key === previewKey) return;
    clearTimeout(timer);
    previewKey = key;
    preview = null;
    if (!model || !selection.length || inventory.packing?.status === "running") return;
    timer = setTimeout(async () => {
      try {
        const result = await call("/api/variants", {action:"preview", model:model.id, features:selection, littlebit_percent:percent});
        if (previewKey === key) preview = result;
      } catch (error) {
        if (previewKey === key) preview = {error:error.message};
      }
      updateControls();
    }, 100);
  }

  $("create-variant").onclick = async () => {
    if (starting || owner || !preview || preview.error) return;
    const chat = current();
    const model = chat.model;
    const selection = features.filter(k => chosen.has(k));
    const percent = $("littlebit-control").hidden ? undefined : Number(slider.value);
    starting = true;
    notice("");
    updateControls();
    try {
      const job = await call("/api/variants", {model, features:selection, littlebit_percent:percent});
      owner = {model, chat:chat.id, selection, id:job.job_id};
      chosen.clear();
      if (job.status === "done" && inventory.models.some(m => m.id === job.output)) {
        renderJob(job, current());
      }
      await refreshLibrary();
    } catch (error) {
      owner = null;
      previewKey = "";
      notice(error.message);
    } finally {
      starting = false;
      updateControls();
    }
  };

  const convertDialog = $("convert-dialog");
  const format = $("convert-format");
  const precision = $("convert-precision");
  const convertButton = $("convert-model");
  const formatNames = {gguf:"GGUF", mlx:"MLX", safetensors:"Safetensors"};
  const precisionNames = {"4bit":"4-bit", "8bit":"8-bit", f16:"FP16", bf16:"BF16", f32:"FP32"};
  let conversion;
  function updateConversion() {
    const plan = conversion?.plan;
    const size = plan?.choices[format.value]?.[precision.value];
    const missing = size && size.required - plan.free;
    $("convert-start").disabled = !size || missing > 0 || convertButton.disabled || conversion.model !== current().model;
    if (!size) return;
    const dense = !precision.value.endsWith("bit");
    const description = ["Saves a separate copy in Converted."];
    if (plan.native && format.value === "safetensors") description.push("Keeps the MLX tensor layout.");
    if (plan.quantized && dense) description.push("Dequantization expands the stored values. It cannot recover lost precision.");
    if (!dense) description.push("Quantization can reduce quality. Some layers keep higher precision.");
    $("convert-description").textContent = description.join(" ");
    $("convert-size").textContent = bytes(size.bytes);
    $("convert-required").textContent = bytes(size.required);
    $("convert-free").textContent = bytes(plan.free);
    $("convert-warning").hidden = missing <= 0;
    $("convert-warning").textContent = missing > 0 ? "Free up " + bytes(missing) + " more to convert this model." : "";
  }
  function updatePrecision() {
    const previous = precision.value;
    const types = Object.keys(conversion.plan.choices[format.value]);
    const extra = format.value === "gguf" ? {"4bit":" · Q4_0", "8bit":" · Q8_0"} : {};
    precision.replaceChildren(...types.map(t => new Option(precisionNames[t] + (extra[t] || ""), t)));
    if (types.includes(previous)) precision.value = previous;
    updateConversion();
  }
  format.onchange = updatePrecision;
  precision.onchange = updateConversion;
  convertButton.onclick = async () => {
    const model = inventory.models.find(m => m.id === current().model);
    if (!model || convertButton.disabled) return;
    const request = conversion = {model:model.id};
    $("convert-name").textContent = model.name;
    $("convert-source").textContent = "Checking weights and disk space…";
    $("convert-options").hidden = true;
    $("convert-start").disabled = true;
    convertDialog.showModal();
    try {
      const plan = await call("/api/variants", {action:"conversion_options", model:model.id});
      if (request !== conversion) return;
      request.plan = plan;
      $("convert-source").textContent = plan.source;
      $("convert-reasons").textContent = Object.values(plan.reasons).join(" ");
      for (const option of format.options) option.disabled = !plan.choices[option.value];
      format.value = plan.quantized && plan.choices.safetensors ? "safetensors" :
        plan.choices.gguf ? "gguf" : Object.keys(plan.choices)[0];
      precision.replaceChildren();
      updatePrecision();
      $("convert-options").hidden = false;
    } catch (error) {
      if (request === conversion) $("convert-source").textContent = error.message === "Unknown model action." ?
        "Restart LMengine to enable conversion." : error.message;
    }
  };
  $("convert-cancel").onclick = () => convertDialog.close();
  convertDialog.onclose = () => { conversion = null; };
  $("convert-form").onsubmit = async event => {
    event.preventDefault();
    const chat = current();
    const model = conversion?.model;
    if (starting || owner || model !== chat.model || $("convert-start").disabled) return;
    starting = true;
    notice("");
    convertDialog.close();
    updateControls();
    try {
      const job = await call("/api/variants", {action:"convert", model, format:format.value, precision:precision.value});
      owner = {model, chat:chat.id, selection:[], id:job.job_id};
      await refreshLibrary();
    } catch (error) {
      owner = null;
      notice(error.message);
    } finally {
      starting = false;
      updateControls();
    }
  };

  const retrainDialog = $("retrain-dialog");
  const epochs = $("retrain-epochs");
  const training = () => inventory.packing?.status === "running" && inventory.packing.retraining;
  let retrainTarget;
  epochs.oninput = () => {
    $("retrain-steps").textContent = epochs.validity.valid ?
      fmt.format(30 * epochs.valueAsNumber) + " training steps" : "Enter 1–100 whole epochs";
  };
  $("retrain-model").onclick = () => {
    const model = inventory.models.find(m => m.id === current().model);
    if (!model || model.retrain_reason || starting || owner || $("retrain-model").disabled) return;
    retrainTarget = model.id;
    $("retrain-name").textContent = model.name;
    const details = [labels(model.features)];
    if (model.littlebit_percent) details.push(model.littlebit_percent + "% coverage");
    if (model.epochs) details.push("Continue from epoch " + model.epochs);
    $("retrain-features").textContent = details.join(" · ");
    epochs.value = "1";
    epochs.oninput();
    retrainDialog.showModal();
    updateControls();
    epochs.select();
  };
  $("retrain-cancel").onclick = () => retrainDialog.close();
  $("retrain-form").onsubmit = async event => {
    event.preventDefault();
    const chat = current();
    const model = retrainTarget;
    if (starting || owner || model !== chat.model || !epochs.reportValidity()) return;
    starting = true;
    notice("");
    retrainDialog.close();
    updateControls();
    try {
      const job = await call("/api/variants", {action:"retrain", model, epochs:epochs.valueAsNumber});
      owner = {model, chat:chat.id, selection:[], id:job.job_id};
      await refreshLibrary();
    } catch (error) {
      owner = null;
      notice(error.message);
    } finally {
      starting = false;
      updateControls();
    }
  };

  $("packing-cancel").onclick = async () => {
    try {
      await call("/api/variants", {action:"cancel", job_id:inventory.packing?.job_id});
      await refreshLibrary();
    } catch (error) { notice(error.message); }
  };

  const logDialog = $("training-log-dialog");
  const logOutput = $("training-log-output");
  const logState = $("training-log-state");
  const logFollow = $("training-log-follow");
  const logStatus = {running:"Running", done:"Completed", cancelled:"Cancelled", error:"Failed"};
  let logSession;
  function scrollLog() {
    if (logFollow.checked) logOutput.scrollTop = logOutput.scrollHeight;
  }
  async function readLog(session) {
    const query = new URLSearchParams({job_id:session.id, after:session.cursor});
    try {
      // A still-running older gateway serves the updated UI but only exposes
      // the latest step. Follow it without interrupting an active run.
      const endpoint = session.legacy ? "/api/variants" : "/api/variants/log?" + query;
      const response = await fetch(endpoint, {cache:"no-store"});
      const data = await response.json();
      if (session !== logSession) return;
      if (!session.legacy && response.status === 404 && data.error?.message === "Unknown path") {
        session.legacy = true;
        logOutput.append("Live progress only. Restart LMengine after this run to capture full worker output.\n");
        return readLog(session);
      }
      if (!response.ok) {
        logState.textContent = data.error?.message || "Log unavailable.";
        return;
      }
      if (session.legacy && session.id !== data.job_id) {
        logState.textContent = "This training log is no longer available.";
        return;
      }
      logState.textContent = logStatus[data.status] + (data.total ?
        (session.converting ? " · Tensor " : " · Step ") + data.processed + " / " + data.total : "");
      logState.dataset.status = data.status;
      if (session.legacy) {
        const line = logState.textContent + " · " + (data.error || data.stage);
        if (line !== session.last) {
          logOutput.append(line + "\n");
          session.last = line;
          scrollLog();
        }
      } else {
        if (data.skipped) logOutput.append("… " + data.skipped + " older lines omitted.\n");
        if (data.lines.length) {
          logOutput.append(data.lines.join("\n") + "\n");
          scrollLog();
        }
        session.cursor = data.cursor;
      }
      if (data.status !== "running") return;
    } catch {
      if (session !== logSession) return;
      logState.textContent = "Reconnecting to the worker…";
    }
    session.timer = setTimeout(() => readLog(session), 500);
  }
  $("retrain-log").onclick = () => {
    logSession = {id:inventory.packing.job_id, cursor:0, converting:inventory.packing.converting};
    $("training-log-title").textContent = logSession.converting ? "Conversion log" : "Training log";
    logOutput.setAttribute("aria-label", logSession.converting ? "Conversion output" : "Retraining output");
    logOutput.replaceChildren();
    logState.textContent = "Reading worker output…";
    delete logState.dataset.status;
    logFollow.checked = true;
    logDialog.showModal();
    readLog(logSession);
  };
  logFollow.onchange = scrollLog;
  $("training-log-copy").onclick = async () => {
    const button = $("training-log-copy");
    try {
      await navigator.clipboard.writeText(logOutput.textContent);
      button.textContent = "Copied";
    } catch { button.textContent = "Copy failed"; }
    setTimeout(() => { button.textContent = "Copy"; }, 1600);
  };
  $("training-log-close").onclick = () => logDialog.close();
  logDialog.onclose = () => {
    clearTimeout(logSession?.timer);
    logSession = null;
  };

  function renderJob(job, chat) {
    const working = job?.status === "running";
    const showLog = (job?.retraining || job?.converting) && (working || job.model === chat.model || job.output === chat.model);
    $("packing-job").hidden = !working && !showLog;
    $("retrain-log").hidden = !showLog;
    $("packing-cancel").hidden = !working;
    $("packing-progress").hidden = !working;
    if (showLog && !working) $("packing-stage").textContent =
      (job.converting ? "Last conversion · " : "Last retraining · ") + logStatus[job.status];
    if (working) {
      const progress = $("packing-progress");
      const count = job.total ? " · " + job.processed + " / " + job.total : "";
      $("packing-stage").textContent = (job.retraining ? "Retraining · " : "") + job.stage + count;
      if (job.total) {
        progress.max = job.total;
        progress.value = job.processed;
      } else {
        progress.removeAttribute("value");
      }
    } else if (owner && job && job.job_id !== owner.id && !starting) {
      owner = null;
      notice("The conversion list changed. Check the model menu for your variant.");
    } else if (owner && job && job.job_id === owner.id) {
      const original = owner;
      owner = null;
      if (job.status !== "done") {
        for (const key of original.selection) chosen.add(key);
        notice(job.error || (job.retraining ? "Retraining" : "Conversion") + " cancelled. The original model is unchanged.");
        return;
      }
      const messages = [];
      if (job.already.length) messages.push(labels(job.already) + " already present.");
      if (job.output !== original.model) {
        const auto = chat.model === original.model && chat.id === original.chat && !running.has(chat.id);
        if (!inventory.models.some(m => m.id === job.output)) {
          notice("Could not find the new variant. Refresh the model library.");
          return;
        }
        if (!job.reused) {
          settingsReady = params.refreshSettings().then(() => {
            syncParamsDialogModel(); syncSystemPromptUI(); updateControls();
          }).catch(() => notice("Could not refresh the new model’s settings. Reload the workspace."));
        }
        if (auto) selectModel(job.output);
        if (job.retraining) messages.push("Retrained for " + job.epochs + (job.epochs === 1 ? " epoch." : " epochs.") +
          (auto ? " New model selected." : " Ready in the model menu."));
        else if (job.converting) messages.push("Converted to " + formatNames[job.format] + " · " +
          precisionNames[job.precision] + " (" + bytes(job.size) + ")." +
          (auto ? " New model selected." : " Ready in the model menu."));
        else if (job.reused) messages.push(auto ? "Selected existing variant." : "Variant already in the model menu.");
        else messages.push("Added " + labels(job.added) + "." + (auto ? " New model selected." : " Ready in the model menu."));
      }
      notice(messages.join(" "));
    }
  }

  function render(model, chat, info, busy) {
    const settings = params.getModelParams("chat", chat.model);
    const mode = model?.variant_mode || "off";
    const profile = pendingProfiles.get(chat.model) || settings.optimization || "off";
    const disabled = busy || starting || deleting || !model || info.unreachable;
    const working = info.packing?.status === "running";
    const loading = Boolean(preloading || info.workers?.some(w => w.status === "loading"));
    const loaded = info.active === model?.id && info.status === "ready" &&
      Boolean(info.ssd_active) === Boolean(chat.use_ssd) &&
      (!chat.use_ssd || (info.ram_budget_gb ?? null) === (chat.ram_budget_gb ?? null));
    $("load-model-label").textContent = preloading?.model === model?.id && preloading ? "Loading…" :
      loaded ? "Loaded" : "Load";
    $("load-model").disabled = Boolean(disabled || training() || !model?.available || loaded || loading || ejecting ||
      pendingProfiles.has(chat.model) || info.scheduler?.running.some(r => r.scope === "chat"));
    $("load-model").title = loaded ? "Already loaded in Chat" :
      model?.reason || "Load the selected model into RAM without sending a message";
    $("delete-model").disabled = Boolean(disabled || working || loading || ejecting || owner);
    const present = model?.features || [];
    if (model?.epochs) chosen.clear();
    const selection = features.filter(k => chosen.has(k));
    convertButton.hidden = Boolean(selection.length);
    convertButton.disabled = Boolean(disabled || working || owner || pendingProfiles.has(chat.model));
    convertButton.title = "Convert a copy to GGUF, MLX or safetensors";
    if (convertDialog.open && conversion?.plan) updateConversion();
    const retrain = $("retrain-model");
    retrain.hidden = !present.length || Boolean(selection.length);
    const oldRuntime = present.length && !Object.hasOwn(model, "retrain_reason");
    retrain.disabled = Boolean(disabled || working || owner || loading || ejecting || model?.retrain_reason ||
      pendingProfiles.has(chat.model) || oldRuntime);
    retrain.title = oldRuntime ? "Restart LMengine to enable Retrain." :
      model?.retrain_reason || "Fine-tune this variant and keep its current quantization";
    if (retrainDialog.open) {
      const server = info.server_workers?.length || info.scheduler?.running.some(r => r.scope === "server");
      $("retrain-residency").textContent = server ? "Unload models in Local server before starting." :
        info.workers?.length ? "Starting will eject idle Chat models to free memory." : "";
      $("retrain-start").disabled = Boolean(server || retrain.disabled || retrainTarget !== chat.model);
    }
    for (const key of features) {
      const button = $("mode-" + key);
      button.setAttribute("aria-pressed", String(chosen.has(key)));
      button.setAttribute("aria-label", names[key] + (present.includes(key) ? ", already present" : ""));
      button.classList.toggle("installed", present.includes(key));
      button.title = (present.includes(key) ? names[key] + " already present. " : "") + hints[key];
      button.disabled = Boolean(starting || working || model?.epochs);
    }
    const select = $("quick-profile");
    const available = picker.sync(model, profile);
    const active = params.profileLabels(profile);
    const description = active.join(" + ") || "Use the backend defaults.";
    $("profile-count").textContent = active.length || "Off";
    select.disabled = Boolean(disabled || (profile === "off" && (mode !== "off" || chat.use_ssd || !available)));
    if (select.disabled && panel.matches(":popover-open")) panel.hidePopover();
    select.title = mode !== "off" ? "Choose the original model without Loop or Coconut."
      : chat.use_ssd ? "Turn off SSD offload to optimize."
      : !available ? "Choose a compatible GGUF or Apple Silicon MLX model."
      : disabled ? "Wait for the current operation to finish." : description;

    const percent = configureCoverage(model, starting || working);
    checkSelection(model, selection, percent);
    if (percent !== undefined) coverageDetail(model, percent);
    const create = $("create-variant");
    create.hidden = !selection.length && (!working || training() || info.packing?.converting);
    create.disabled = Boolean(disabled || pendingProfiles.has(chat.model) || owner || working || !preview || preview.error);
    create.textContent = working ? "Creating…" : preview?.reused ?
      (preview.output === model?.id ? "Already added" : "Select existing") : "Create model";
    const note = $("quick-note");
    const lines = [];
    if (selection.length && model) {
      const existing = preview?.already || selection.filter(k => present.includes(k));
      if (existing.length) lines.push(labels(existing) + " already present.");
      if (chosen.has("littlebit") && !model.packing?.coverage &&
          (["overlay", "initialize"].includes(model.packing?.action) ||
           (model.source_id && model.littlebit && !model.id.startsWith("gguf/")))) {
        lines.push("Restart LMengine to adjust LittleBit coverage.");
      } else if (chosen.has("littlebit") && model.littlebit && !model.packing?.coverage) {
        lines.push("Choose the original unpacked model to change coverage.");
      }
      if (preview?.error) lines.push(preview.error);
      else if (preview?.added?.length) {
        const name = preview.output_name || model.base_name + "-" + preview.features.join("-");
        lines.push(preview.reused ? name + " is already available." :
          "Add " + labels(preview.added) + " to create " + name + ".");
        if (preview.estimated_bytes) lines.push("About " + bytes(preview.estimated_bytes) + " extra on disk.");
        else if (!preview.reused) lines.push("Uses shared weights.");
        if (preview.estimated_bytes && preview.added.includes("littlebit") && model.packing.coverage === "layers") {
          lines.push(percent ? "Packs supported attention and feed-forward weights." : model.packing.reason);
        }
      } else if (!preview) lines.push("Checking compatibility…");
    } else if (present.length) {
      if (mode === "off") lines.push(labels(present) + " active.");
      else if (model.littlebit) lines.push("LittleBit active.");
    }
    else if (profile !== "off") lines.push(description);
    else if (!working) lines.push("Choose features to create a separate model. The original stays available.");
    if (mode !== "off") {
      if (mode !== "coconut") lines.push("Loop · " + (model?.trained_passes || 2) + " passes.");
      if (mode !== "loop") lines.push("Coconut · 1 latent step.");
    }
    const risky = mode !== "off" || (model?.littlebit && model?.packing?.experimental) ||
      preview?.added?.length || working;
    if (oldRuntime && !selection.length) lines.unshift(retrain.title);
    if (model?.epochs) {
      lines.push("Output layer retrained · " + model.epochs + (model.epochs === 1 ? " epoch." : " epochs."));
    } else if (risky && !preview?.error && !training()) {
      lines.push(percent && preview?.estimated_bytes ?
        "Higher coverage takes longer and can reduce answer quality." :
        "Untrained variants can give incorrect or repetitive replies.");
    }
    note.textContent = lines.join("  ");
    note.classList.toggle("is-experimental", Boolean(risky || preview?.error));
    renderJob(info.packing, chat);
  }

  window.LMengineQuick = {render, saving:() => deleting || training() || pendingProfiles.has(current().model)};
  updateControls();
})();
