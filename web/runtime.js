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
      if (!folder.primary) {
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

  function checkSelection(model, selection) {
    const key = JSON.stringify([model?.id, selection, model?.available, model?.features, inventory.unreachable, inventory.packing?.job_id, inventory.packing?.status]);
    if (key === previewKey) return;
    clearTimeout(timer);
    previewKey = key;
    preview = null;
    if (!model || !selection.length || inventory.packing?.status === "running") return;
    timer = setTimeout(async () => {
      try {
        const result = await call("/api/variants", {action:"preview", model:model.id, features:selection});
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
    starting = true;
    notice("");
    updateControls();
    try {
      const job = await call("/api/variants", {model, features:selection});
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

  $("packing-cancel").onclick = async () => {
    try {
      await call("/api/variants", {action:"cancel", job_id:inventory.packing?.job_id});
      await refreshLibrary();
    } catch (error) { notice(error.message); }
  };

  function renderJob(job, chat) {
    const working = job?.status === "running";
    $("packing-job").hidden = !working;
    if (working) {
      const progress = $("packing-progress");
      const count = job.total ? " · " + job.processed + " / " + job.total : "";
      $("packing-stage").textContent = job.stage + count;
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
        notice(job.error || "Conversion cancelled. The original model is unchanged.");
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
        if (job.reused) messages.push(auto ? "Selected existing variant." : "Variant already in the model menu.");
        else messages.push("Added " + labels(job.added) + "." + (auto ? " New model selected." : " Ready in the model menu."));
      }
      notice(messages.join(" "));
    }
  }

  function render(model, chat, info, busy) {
    const settings = params.getModelParams("chat", chat.model);
    const mode = model?.variant_mode || "off";
    const profile = pendingProfiles.get(chat.model) || settings.optimization || "off";
    const disabled = busy || starting || !model || info.unreachable;
    const working = info.packing?.status === "running";
    const present = model?.features || [];
    const selection = features.filter(k => chosen.has(k));
    for (const key of features) {
      const button = $("mode-" + key);
      button.setAttribute("aria-pressed", String(chosen.has(key)));
      button.setAttribute("aria-label", names[key] + (present.includes(key) ? ", already present" : ""));
      button.classList.toggle("installed", present.includes(key));
      button.title = (present.includes(key) ? names[key] + " already present. " : "") + hints[key];
      button.disabled = Boolean(starting || working);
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

    checkSelection(model, selection);
    const create = $("create-variant");
    create.disabled = Boolean(disabled || pendingProfiles.has(chat.model) || owner || working || !preview || preview.error);
    create.textContent = working ? "Creating…" : preview?.reused ?
      (preview.output === model?.id ? "Already added" : "Select existing") : "Create model";
    const note = $("quick-note");
    const lines = [];
    if (selection.length && model) {
      const existing = selection.filter(k => present.includes(k));
      if (existing.length) lines.push(labels(existing) + " already present.");
      if (preview?.error) lines.push(preview.error);
      else if (preview?.added?.length) {
        const name = model.base_name + "-" + preview.features.join("-");
        lines.push(preview.reused ? name + " is already available." :
          "Add " + labels(preview.added) + " to create " + name + ".");
        if (preview.estimated_bytes) lines.push("About " + bytes(preview.estimated_bytes) + " extra.");
        else if (!preview.reused) lines.push("Uses shared weights.");
        if (preview.estimated_bytes && preview.added.includes("littlebit")) {
          lines.push(model.packing.reason);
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
    if (risky && !preview?.error) lines.push("Untrained variants can give incorrect or repetitive replies.");
    note.textContent = lines.join("  ");
    note.classList.toggle("is-experimental", Boolean(risky || preview?.error));
    renderJob(info.packing, chat);
  }

  window.LMengineQuick = {render, saving:() => pendingProfiles.has(current().model)};
  updateControls();
})();
