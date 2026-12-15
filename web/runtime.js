// Local folder management, one-click inference and non-destructive packing.
// app.js owns the conversation, inventory and polling lifecycle.
(() => {
  "use strict";
  const modes = ["off", "loop", "coconut", "both"];
  const hints = {
    off: "Use the model’s ordinary decoder.",
    loop: "Repeat the decoder at each token position with a separate cache for each pass.",
    coconut: "Feed the last hidden state back at the next position before generating text.",
    both: "Repeat each pass, including the continuous latent positions.",
  };
  const profiles = {
    off: "Use the backend defaults.",
    repeat: "Draft repeated text from matching n-grams. The model verifies each proposal. Uses extra RAM.",
    basinkv: "Experimental NVIDIA profile. NVFP4 host history and a bounded GPU expert cache.",
    memory: "Bound prompt caching and use Q8 KV caches. This may change the output.",
    prefill: "Tune prompt batches for context length and memory. Short prompts may see little benefit.",
  };
  const params = window.LMengineParams;
  let saving = false;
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

  async function saveChoice(key, value) {
    const id = current().model;
    if (!id || saving || running.has(current().id)) return;
    notice("");
    saving = true;
    updateControls();
    try {
      await settingsReady;
      await params.saveModelParams("chat", id, {[key]:value}, {replace:false});
    } catch (error) {
      notice(error.message);
    } finally {
      saving = false;
      updateControls();
    }
  }
  for (const mode of modes) {
    $("mode-" + mode).onclick = () => saveChoice("inference_mode", mode);
  }
  $("quick-profile").onchange = event => saveChoice("optimization", event.target.value);

  $("quick-littlebit").onclick = async () => {
    if (starting || owner) return;
    starting = true;
    const chat = current();
    const model = chat.model;
    notice("");
    updateControls();
    try {
      const job = await call("/api/littlebit", {model});
      owner = {model, chat:chat.id};
      if (job.status === "done" && model === job.output) notice("This model already uses LittleBit.");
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
      await call("/api/littlebit", {action:"cancel"});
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
    } else if (owner && job && job.model === owner.model) {
      const original = owner;
      owner = null;
      if (job.status === "error") notice(job.error);
      if (job.status === "cancelled") notice("LittleBit conversion cancelled.");
      if (job.status === "done" && job.output !== original.model) {
        if (chat.model === original.model && chat.id === original.chat && !running.has(chat.id)) {
          selectModel(job.output);
          notice("Selected the packed copy. The original model is still available.");
        } else {
          notice("LittleBit copy ready in the model menu.");
        }
      }
    }
    return working;
  }

  function render(model, chat, info, busy) {
    const settings = params.getModelParams("chat", chat.model);
    const mode = settings.inference_mode || "off";
    const profile = settings.optimization || "off";
    const disabled = busy || saving || !model || info.unreachable;
    const allowed = model?.modes || ["off"];
    const pick = model?.packing;
    const conflict = chat.use_ssd || profile !== "off";
    for (const value of modes) {
      const button = $("mode-" + value);
      button.setAttribute("aria-pressed", String(mode === value));
      button.disabled = Boolean(disabled || (value !== "off" && (conflict || !allowed.includes(value))));
      button.title = value !== "off" && !allowed.includes(value) ? model?.mode_reason || "Choose a compatible decoder" :
        value !== "off" && conflict ? "Switch off SSD and optimization first." : hints[value];
    }
    const select = $("quick-profile");
    const basin = $("opt-basinkv");
    basin.hidden = basin.disabled = !model?.optimizations?.includes("basinkv");
    select.value = profile;
    select.disabled = Boolean(disabled || (profile === "off" && (mode !== "off" || chat.use_ssd || !(model?.optimizations?.length > 1))));
    select.title = select.disabled ? "Use a native GGUF with inference mode and SSD off." : profiles[profile];
    const packed = pick?.action === "use";
    const button = $("quick-littlebit");
    button.disabled = Boolean(disabled || starting || !pick || pick.action === "unavailable" || info.packing?.status === "running" || packed);
    button.title = pick?.reason || "Select a model to pack.";
    $("littlebit-label").textContent = packed ? "LittleBit ✓" : pick?.action === "export" ? "Export LittleBit" : "LittleBit";
    const note = $("quick-note");
    const lines = [];
    if (mode !== "off") {
      const passes = mode === "coconut" ? 1 : settings.loop_passes || 2;
      const steps = mode === "loop" ? 0 : settings.latent_steps || 1;
      lines.push("Untrained mode · " + passes + (passes === 1 ? " pass" : " passes") +
        " · " + steps + (steps === 1 ? " latent position" : " latent positions") + ". Replies may repeat or be blank.");
    } else if (profile !== "off") {
      lines.push(profiles[profile]);
    } else if (model?.mode_reason && model?.available) {
      lines.push(model.mode_reason);
    }
    if (packed && pick.experimental) lines.push("Untrained LittleBit copy. Quality may be lower.");
    else if (pick?.action === "initialize") lines.push("LittleBit creates a separate untrained copy.");
    else if (pick?.action === "export") lines.push("Export preserves this checkpoint’s LittleBit factors.");
    if (model && !lines.length) lines.push("Changes apply on the next reply. Set pass and step counts in Parameters.");
    note.textContent = lines.join(" ");
    note.hidden = !lines.length;
    note.classList.toggle("is-experimental", mode !== "off" || (packed && pick.experimental));
    renderJob(info.packing, chat);
  }

  window.LMengineQuick = {render, saving:() => saving};
  updateControls();
})();
