"use strict";

const $ = id => document.getElementById(id);
const storeKey = "littlebit.conversations.v1";
const newId = () => crypto.randomUUID?.() || Date.now().toString(36) + Math.random().toString(36).slice(2);
const makeChat = model => ({ id: newId(), title: "New conversation", model, systemPrompt: "", messages: [], draft: "", updated: Date.now() });
function readStore() {
  try {
    const data = JSON.parse(localStorage.getItem(storeKey));
    if (data && Array.isArray(data.chats) && data.chats.length &&
        data.chats.every(c => typeof c.id === "string" && Array.isArray(c.messages))) {
      if (!data.chats.some(c => c.id === data.active)) data.active = data.chats[0].id;
      // A browser refresh closes the stream without running its finally block.
      for (const chat of data.chats) for (const message of chat.messages) {
        if (message.pending) { delete message.pending; message.stopped = true; }
      }
      return data;
    }
  } catch {}
  const chat = makeChat("");
  return { chats: [chat], active: chat.id };
}

const state = readStore();
let inventory = { models: [], active: null, status: "connecting" };
const running = new Map(); // Each conversation owns its stream and stop button.
let popup = null;
let saveTimer, drawFrame;
let followScroll = true;
const current = () => state.chats.find(c => c.id === state.active);
function modelName(id, model = inventory.models.find(m => m.id === id)) {
  const name = model?.name || id || "Model";
  const backend = model?.backend || (id?.includes("/") ? id.split("/")[0] : "");
  return backend ? `${name} · ${backend.toUpperCase()}` : name;
}
const fmt = new Intl.NumberFormat();

function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}
function save() {
  clearTimeout(saveTimer);
  try { localStorage.setItem(storeKey, JSON.stringify(state)); }
  catch { notice("Browser storage is full or unavailable. New messages may be lost on refresh."); }
}
function saveSoon() { clearTimeout(saveTimer); saveTimer = setTimeout(save, 250); }
window.addEventListener("pagehide", save);
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + id);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}
function modelOptions() {
  const select = $("models");
  select.replaceChildren();
  if (!inventory.models.length) {
    if (inventory.status !== "connecting" && !inventory.unreachable) {
      let changed = false;
      for (const chat of state.chats) {
        if (chat.model && !running.has(chat.id)) {
          chat.model = "";
          changed = true;
        }
      }
      if (changed) save();
    }
    select.add(new Option(inventory.status === "connecting" ? "Loading models…" : "No models available", ""));
  } else {
    const counts = new Map();
    for (const m of inventory.models) {
      const label = modelName(m.id, m);
      counts.set(label, (counts.get(label) || 0) + 1);
    }
    for (const m of inventory.models) {
      const label = modelName(m.id, m);
      const option = new Option(label + (m.available === false ? " · Unavailable" : ""), m.id);
      option.title = m.reason || m.id;
      if (counts.get(label) > 1) {
        option.text += " · " + (m.source_id || m.id).split("/").slice(1).join("/");
      }
      select.add(option);
    }
    const chat = current();
    if (chat.model && !inventory.models.some(m => m.id === chat.model)) {
      select.add(new Option(modelName(chat.model) + " (unavailable)", chat.model));
    }
    if (!chat.model) {
      chat.model = inventory.active || inventory.models.find(m => m.available !== false)?.id || inventory.models[0].id;
      save();
    }
    select.value = chat.model;
  }
  select.disabled = !inventory.models.length;
}
function bytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GiB";
  return (n / 1024 ** 2).toFixed(1) + " MiB";
}
let chatParamsEditor = null;
let ejecting = false, preloading = null, loadTimer, runtimeRevision = 0;
const awaitingResponse = new Map();
function watchLoad(model, controller) {
  awaitingResponse.set(controller, model);
  if (awaitingResponse.size === 1) loadTimer = setTimeout(trackLoad, 120);
}
function showWorker() {
  const panel = $("chat-worker"), bar = $("load-progress"), eject = $("eject-model");
  const loading = inventory.workers?.filter(w => w.status === "loading") || [];
  const server = inventory.server_workers?.find(w => w.active === current().model);
  const pendingLoad = preloading && {active:preloading.model, status:"loading"};
  const worker = loading.find(w => w.active === preloading?.model) || pendingLoad ||
    loading.find(w => w.active === current().model) || loading[0] || server || inventory;
  const busy = inventory.scheduler?.running.some(r => r.scope === "chat" && r.model === worker.active);
  const model = worker.active;
  panel.hidden = !model || inventory.unreachable || !["loading","ready"].includes(worker.status);
  if (panel.hidden) return;
  const pending = worker.status === "loading";
  const cancel = $("cancel-load");
  const active = running.get(current().id);
  const controller = pending && (preloading?.model === model ? preloading.controller :
    awaitingResponse.get(active) === model ? active :
    [...awaitingResponse.keys()].find(c => awaitingResponse.get(c) === model));
  cancel.hidden = !controller;
  cancel.disabled = !controller || controller.signal.aborted;
  cancel.title = worker.shared ? "Cancel this request. Other sessions keep loading." : "Cancel loading " + modelName(model);
  cancel.onclick = () => {
    if (awaitingResponse.get(controller) !== model) return;
    cancel.disabled = true;
    controller.abort();
  };
  panel.dataset.loading = String(pending);
  const progress = worker.load_progress;
  $("worker-name").textContent = $("worker-name").title = modelName(model);
  $("worker-state").textContent = ejecting ? "Ejecting…" : pending ?
    (progress && progress.done === progress.total ? "Starting…" : "Loading into RAM") :
    (worker === server ? "Loaded in Local server" : worker.shared ? "Shared in RAM" : worker.ssd_active ? "SSD offload" : "Loaded");
  bar.hidden = !pending;
  if (pending && progress?.total) {
    bar.max = progress.total;
    bar.value = progress.done;
    $("worker-size").textContent = Math.floor(100 * progress.done / progress.total) + "% · " +
      bytes(progress.done) + " / " + bytes(progress.total);
  } else {
    bar.removeAttribute("value");
    $("worker-size").textContent = !pending && worker.model_bytes ? bytes(worker.model_bytes) + " weights" :
      worker.rss_bytes ? bytes(worker.rss_bytes) + " RAM" : "";
  }
  eject.hidden = pending || worker === server || !inventory.can_eject;
  eject.disabled = ejecting || Boolean(busy);
  eject.dataset.model = model;
  eject.title = busy ? "Stop generation before ejecting." : worker.shared ?
    "Release Chat’s session. Other sessions keep the model loaded." : "Release " + modelName(model) + " from memory";
}
// Poll just the workers during startup. Avoid scanning model folders at this rate.
async function trackLoad() {
  clearTimeout(loadTimer);
  if (!awaitingResponse.size || !inventory.can_eject) return;
  const revision = runtimeRevision;
  try {
    const res = await fetch("/api/chat/runtime", {cache:"no-store"});
    if (!res.ok) return;
    const data = await res.json();
    if (revision === runtimeRevision && awaitingResponse.size) {
      inventory = {...inventory, ...data};
      telemetry();
    }
  } catch { /* The normal inventory poll handles connection failures. */ }
  finally {
    clearTimeout(loadTimer);
    if (awaitingResponse.size) loadTimer = setTimeout(trackLoad, 350);
  }
}
async function modelAction(path, body, signal) {
  const res = await fetch(path, {
    method:"POST", headers:{"Content-Type":"application/json"}, signal, body:JSON.stringify(body),
  });
  const data = await res.json();
  // The workspace serves the current files even when the process predates
  // the buttons. A missing endpoint says nothing about the checkpoint.
  if (res.status === 404 && data.error?.message === "Unknown path") {
    throw new Error("The running LMengine version lacks this control. Stop it in Terminal with Ctrl+C, reopen LMengine, then refresh this page.");
  }
  if (!res.ok) throw new Error(data.error?.message || "Model action failed.");
  return data;
}

$("load-model").onclick = async () => {
  const chat = current(), model = chat.model;
  if (preloading || ejecting || !model || $("load-model").disabled) return;
  if (chat.use_ssd && !$("ssd-budget").reportValidity()) return;
  const controller = new AbortController();
  preloading = {model, controller};
  notice("");
  watchLoad(model, controller);
  telemetry(); updateControls();
  try {
    await settingsReady;
    const data = await modelAction("/api/chat/load", {
      model, use_ssd:Boolean(chat.use_ssd), ram_budget_gb:chat.ram_budget_gb ?? null,
    }, controller.signal);
    runtimeRevision++;
    inventory = {...inventory, ...data};
  } catch (error) {
    notice(controller.signal.aborted ? "Model load cancelled." : error.message);
  } finally {
    awaitingResponse.delete(controller);
    preloading = null;
    telemetry(); updateControls();
    if (pollPending) await pollPending;
    poll();
  }
};
$("eject-model").onclick = async event => {
  const model = event.currentTarget.dataset.model;
  if (ejecting || !model) return;
  ejecting = true;
  telemetry(); updateControls();
  try {
    const data = await modelAction("/api/chat/eject", {model});
    runtimeRevision++;
    inventory = {...inventory, ...data};
    notice("Ejected " + modelName(model) + ". Click Load or send a message to load it again.");
  } catch (error) { notice(error.message); }
  finally {
    ejecting = false;
    telemetry(); updateControls();
    if (pollPending) await pollPending;
    poll();
  }
};
function telemetry() {
  showWorker();
  const chat = current();
  const model = inventory.models.find(m => m.id === chat.model);
  const worker = inventory.workers?.find(w => w.active === chat.model) ||
    inventory.server_workers?.find(w => w.active === chat.model) || inventory;
  const selectedActive = Boolean(model && worker.active === model.id &&
    Boolean(worker.ssd_active) === Boolean(chat.use_ssd));
  let status = worker.status;
  if (model && !selectedActive && !inventory.unreachable && status !== "connecting") status = "idle";
  $("runtime-status").dataset.status = status;
  $("runtime-status").textContent = ({ready:"Ready", idle:"On demand", loading:"Loading", error:"Unavailable", connecting:"Connecting"})[status] || status;
  $("runtime-model").textContent = model ? modelName(model.id) : "—";
  const schedule = inventory.scheduler;
  $("runtime-scheduler").hidden = !schedule || (schedule.mode === "single" && !schedule.waiting.length);
  if (schedule) $("runtime-scheduler").textContent =
    `${schedule.mode === "multi" ? "Multi-model" : "Single model"} · ${schedule.running.length} running · ${schedule.waiting.length} queued`;
  const last = [...chat.messages].reverse().find(m => m.role === "assistant" && m.model === chat.model);
  const u = last?.usage || {};
  $("prompt-count").textContent = Number.isFinite(u.prompt_tokens) ? fmt.format(u.prompt_tokens) : "—";
  $("output-count").textContent = Number.isFinite(u.completion_tokens) ? fmt.format(u.completion_tokens) : "—";
  $("speed").textContent = last?.speed > 0 ? last.speed.toFixed(1) + " tok/s" : "—";
  const savedCtx = window.LMengineParams?.getModelParams("chat", chat.model)?.context_length;
  const activeCtx = selectedActive && Number.isFinite(worker.active_ctx) ? worker.active_ctx : (savedCtx || inventory.default_ctx);
  const nativeCtx = model?.native_context;
  $("runtime-ctx").textContent = activeCtx
    ? `${fmt.format(activeCtx)}${nativeCtx ? ` / ${fmt.format(nativeCtx)}` : ""}`
    : (nativeCtx ? `Native ${fmt.format(nativeCtx)}` : "—");
  $("weights").textContent = bytes(selectedActive ? worker.model_bytes : null);
  $("memory-context-row").hidden = !(selectedActive && worker.context_bytes > 0);
  $("memory-context").textContent = bytes(selectedActive ? worker.context_bytes : null);
  $("memory").textContent = bytes(selectedActive ? worker.rss_bytes : null);
}
function ssdControls() {
  const chat = current(), model = inventory.models.find(m => m.id === chat.model);
  const eligible = Boolean(model?.ssd?.eligibleMoE);
  const available = Boolean(inventory.ssd_available);
  const toggle = $("ssd-toggle"), budget = $("ssd-budget");
  const params = window.LMengineParams?.getModelParams("chat", chat.model);
  const incompatible = (model?.variant_mode || "off") !== "off" || (params?.optimization || "off") !== "off";
  toggle.disabled = !eligible || !available || running.has(chat.id) || inventory.unreachable || (incompatible && !chat.use_ssd);
  toggle.checked = eligible && Boolean(chat.use_ssd);
  budget.disabled = toggle.disabled || !toggle.checked;
  if (document.activeElement !== budget) budget.value = chat.ram_budget_gb ?? "";
  $("ssd-help").textContent = !eligible ? (model?.ssd?.reason || "Available for supported MoE GGUF models.") :
    !available ? "Build the InferSSD engine to enable offload." :
    incompatible ? "Choose the original model and turn off Optimize to use SSD offload." :
    toggle.checked ? "MoE experts stream from SSD. Lower RAM use trades speed for disk reads. Applies on the next reply." :
    "Stream MoE experts from SSD to fit larger models. Enable before your next reply.";
}
let pollPending = null;
function poll() {
  if (!pollPending) pollPending = refreshInventory().finally(() => { pollPending = null; });
  return pollPending;
}
async function refreshInventory() {
  const revision = runtimeRevision;
  try {
    const res = await fetch("/api/models", {cache:"no-store"});
    if (!res.ok) throw new Error();
    const result = await res.json();
    if (revision !== runtimeRevision) return;
    const oldModels = inventory.models;
    inventory = result;
    if (JSON.stringify(oldModels) !== JSON.stringify(result.models) || !current().model) {
      modelOptions(); syncParamsDialogModel(); syncSystemPromptUI(); renderMessages();
    }
  } catch {
    inventory = {...inventory, status:"error", unreachable:true, rss_bytes:null, model_bytes:null, workers:[], scheduler:null};
  } finally { telemetry(); updateControls(); }
}

function dismissMenu() { popup?.remove(); popup = null; }
function mobileSidebar(open) {
  $("layout").classList.toggle("sidebar-open", open);
  $("scrim").hidden = !open;
  if (!open) dismissMenu();
}
function chooseChat(id) {
  state.active = id;
  mobileSidebar(false);
  notice("");
  followScroll = true;
  renderAll();
  save();
}
function newChat() {
  const chat = makeChat(current().model);
  state.chats.unshift(chat);
  chooseChat(chat.id);
  $("prompt").focus();
}
function chatMenu(chat, anchor) {
  dismissMenu();
  const box = el("div", "chat-menu");
  for (const [label, action] of [["Rename","rename"],["Delete","delete"]]) {
    const btn = el("button", action, label);
    btn.onclick = () => { dismissMenu(); editChat(chat, action); };
    box.append(btn);
  }
  document.body.append(box);
  const rect = anchor.getBoundingClientRect();
  box.style.left = Math.max(5, rect.right - box.offsetWidth) + "px";
  box.style.top = Math.min(rect.bottom + 4, innerHeight - box.offsetHeight - 5) + "px";
  popup = box;
  box.querySelector("button").focus();
}
document.addEventListener("click", e => { if (popup && !popup.contains(e.target) && !e.target.closest(".more")) dismissMenu(); });
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { dismissMenu(); mobileSidebar(false); }
});
function editChat(chat, mode) {
  const dialog = $("edit-dialog"), input = $("dialog-input"), action = $("dialog-action");
  const rename = mode === "rename";
  $("dialog-title").textContent = rename ? "Rename conversation" : "Delete conversation?";
  $("dialog-copy").textContent = rename ? "" : "This removes “" + chat.title + "” and its messages from this browser.";
  $("dialog-copy").hidden = rename;
  input.hidden = !rename;
  input.value = chat.title;
  action.textContent = rename ? "Save" : "Delete";
  action.classList.toggle("danger", !rename);
  dialog.returnValue = "";
  dialog.onclose = () => {
    if (dialog.returnValue !== "confirm") return;
    if (rename) {
      if (input.value.trim()) chat.title = input.value.trim();
    } else {
      running.get(chat.id)?.abort();
      state.chats = state.chats.filter(c => c.id !== chat.id);
      if (!state.chats.length) state.chats.push(makeChat(chat.model));
      if (state.active === chat.id) state.active = state.chats[0].id;
    }
    renderAll(); save();
  };
  dialog.showModal();
  if (rename) { input.focus(); input.select(); }
}
function sidebar() {
  const nav = $("conversation-list");
  const rows = [...state.chats].sort((a,b) => b.updated - a.updated);
  nav.replaceChildren(...rows.map(chat => {
    const row = el("div", "conversation" + (chat.id === state.active ? " active" : ""));
    const select = el("button", "select-chat");
    select.title = chat.title;
    select.setAttribute("aria-current", chat.id === state.active ? "page" : "false");
    select.append(icon("chat"), el("span", "", chat.title));
    if (running.has(chat.id)) {
      row.classList.toggle("generating", true);
      select.setAttribute("aria-label", chat.title + " · Reply in progress");
    }
    select.onclick = () => chooseChat(chat.id);
    const more = el("button", "more");
    more.setAttribute("aria-label", "Options for " + chat.title);
    more.append(icon("menu")); more.onclick = () => chatMenu(chat, more);
    row.append(select, more);
    return row;
  }));
}
const thinkingExpanded = new WeakMap();
const renderedThinking = new WeakMap();

// Keep protocol parsing local to the model that generated each message.
// Old conversations without template metadata use the known marker set.
function splitThinking(text, pending, format) {
  let answer = "", thought = "", thinking = false, fence = null;
  const parts = [];
  const uses = key => !format || format.protocols.includes(key);
  const pairs = format?.thinking ?? [["<think>", "</think>"], ["<thinking>", "</thinking>"],
    ["<longcat_think>", "</longcat_think>"], ["<|think:start|>", "<|think:end|>"]];
  const markers = [];
  const add = (key, values, action = "skip") => {
    if (uses(key)) for (const value of values) markers.push([value, action]);
  };
  for (const [start, end] of pairs) markers.push([start,"open"], [end,"close"]);
  add("channel", ["<|channel>thought", "<|channel>analysis"], "open");
  add("channel", ["<channel|>", "<|channel>final", "<|channel>commentary"], "close");
  add("harmony", ["<|channel|>analysis", "<|channel|>thought"], "open");
  add("harmony", ["<|channel|>final", "<|channel|>commentary", "<|end|>", "<|start|>assistant"], "close");
  add("harmony", ["<|message|>", "<|return|>", "<|call|>", "<|constrain|>"]);
  add("chatml", ["<|im_start|>assistant", "<|im_end|>"]);
  add("turn", ["<|turn>model", "<turn|>"]);
  add("gemma", ["<start_of_turn>model", "<end_of_turn>"]);
  add("llama", ["<|start_header_id|>assistant<|end_header_id|>", "<|eot_id|>", "<|begin_of_text|>", "<|end_of_text|>"]);
  add("inst", ["[INST]", "[/INST]", "<s>", "</s>"]);
  add("xtml", ["<|open|>response<|sep|>", "<|close|>response<|sep|>", "<|end_of_msg|>"]);
  if (!format) add("legacy", ["<bos>", "<eos>", "<|endoftext|>", "<|eot|>", "<|eom_id|>"]);
  const append = value => { if (thinking) thought += value; else answer += value; };
  for (let i = 0; i < text.length;) {
    if (i === 0 || text[i - 1] === "\n") {
      const marker = text.slice(i).match(/^ {0,3}(\x60{3,}|~{3,})([^\n]*)(?:\n|$)/);
      if (marker && (!fence || (marker[1][0] === fence[0] && marker[1].length >= fence.length && !marker[2].trim()))) {
        fence = fence ? null : marker[1];
        append(marker[0]); i += marker[0].length; continue;
      }
    }
    if (!fence && text[i] === "\x60") {
      const ticks = text.slice(i).match(/^\x60+/)[0];
      const end = text.indexOf(ticks, i + ticks.length);
      if (end >= 0) {
        append(text.slice(i, end + ticks.length));
        i = end + ticks.length; continue;
      }
    }
    if (!fence && (text[i] === "<" || text[i] === "[")) {
      const tail = text.slice(i, i + 80).toLowerCase();
      const match = markers.find(([tag]) => tail.startsWith(tag.toLowerCase()));
      if (match) {
        const [tag, action] = match;
        if (action === "open") thinking = true;
        if (action === "close") {
          if (thought.trim()) parts.push(thought.trim());
          thought = ""; thinking = false;
        }
        i += tag.length; continue;
      }
      if (pending && markers.some(([tag]) => tag.toLowerCase().startsWith(tail))) break;
    }
    append(text[i++]);
  }
  if (thought.trim()) parts.push(thought.trim());
  return {answer, reasoning:parts.join("\n\n"), thinking};
}

function displayParts(msg) {
  const format = msg.chatFormat;
  let text = msg.content || "";
  const explicit = msg.reasoning || msg.reasoning_content || "";
  if ((!format || format.protocols.includes("assistant_json")) && text.trimStart().startsWith("{")) {
    try {
      const message = JSON.parse(text);
      if (message?.role === "assistant" && typeof message.content === "string") text = message.content;
    } catch {}
  }
  if (!explicit && msg.thinkingPrefix) text = msg.thinkingPrefix + text;
  const split = splitThinking(text, msg.pending, format);
  return {
    answer: split.answer.trimStart(),
    reasoning: [explicit, split.reasoning].filter(Boolean).join("\n\n"),
    thinking: split.thinking,
  };
}
function showRaw(msg) {
  const raw = msg.raw || window.LMengineAttachments.trace(
    state.chats.find(chat => chat.messages.some(turn => turn.id === msg.id)), msg);
  const tokenInfo = Array.isArray(raw?.response_token_ids)
    ? ` (${fmt.format(raw.response_token_ids.length)} generated tokens)`
    : "";
  $("raw-note").textContent = raw?.note || (raw?.protocol ? `${raw.protocol}${tokenInfo}` : "") ||
    (raw ? `Complete templated prompt and raw sampled response, including special tokens${tokenInfo}.`
      : msg.pending ? "The token trace will be available when generation finishes."
        : "No token trace was saved for this reply. New replies include a Raw trace.");
  $("raw-prompt").textContent = raw?.prompt ?? "Unavailable";
  $("raw-response").textContent = raw?.response ?? (raw?.note || "Unavailable");
  $("raw-copy").disabled = !raw || (raw.prompt == null && raw.response == null);
  $("raw-copy").onclick = async () => {
    try { await navigator.clipboard.writeText((raw.prompt || "") + (raw.response || "")); }
    catch { notice("Copy is unavailable in this browser."); }
  };
  $("raw-dialog").showModal();
}
function renderText(container, text) {
  // A desktop server started before an asset update can serve a newer page
  // while the Markdown script is still unavailable. Keep chat usable.
  if (window.LMengineMarkdown?.render) {
    try {
      window.LMengineMarkdown.render(container, text);
      return;
    } catch (error) {
      console.warn("Could not format the message. Showing plain text.", error);
    }
  }
  container.style.whiteSpace = "pre-wrap";
  container.textContent = text;
}
function updateThinking(node, msg, {answer, reasoning, thinking}) {
  let details = node.querySelector("details.thinking-block");
  if (!reasoning && !thinking) {
    details?.remove();
    return;
  }
  if (!details) {
    details = el("details", "thinking-block");
    const summary = el("summary");
    summary.onclick = event => {
      event.preventDefault();
      details.open = !details.open;
      thinkingExpanded.set(msg, details.open);
    };
    details.append(summary, el("div", "reason-body"));
    node.append(details);
  }
  const unfinished = thinking || !answer;
  const live = msg.pending && unfinished;
  const partial = !msg.pending && unfinished && (thinking || msg.stopped || msg.limited || msg.error);
  const [summary, body] = details.children;
  details.open = thinkingExpanded.get(msg) ?? unfinished;
  const label = live ? "Thinking…" : partial ? "Thinking · incomplete" : "Thinking";
  if (summary.textContent !== label) summary.textContent = label;
  if (renderedThinking.get(body) !== reasoning) {
    const top = body.scrollTop;
    const follow = body.scrollHeight - top - body.clientHeight < 24;
    renderText(body, reasoning || (live ? "Thinking…" : ""));
    renderedThinking.set(body, reasoning);
    if (details.open) body.scrollTop = follow ? body.scrollHeight : top;
  }
}

function renderMessages(updated = null) {
  const chat = current(), msgBox = $("messages");
  const transcript = $("transcript"), previousScroll = transcript.scrollTop;
  $("empty-state").hidden = chat.messages.length > 0;
  function render(msg, node = el("article", "message " + msg.role)) {
    if (msg.role === "user") {
      const body=el("div", "message-body"); renderText(body, msg.content); node.append(body);
      const chips = el("div", "attachment-list");
      window.LMengineAttachments.render(chips, msg.attachments || [], false);
      node.append(chips); return node;
    }
    if (!node.firstElementChild) {
      node.dataset.messageId = msg.id;
      const head = el("div", "message-head");
      head.append(icon("mark"), document.createTextNode(modelName(msg.model) + (msg.ssd ? " · SSD" : "")));
      node.append(head);
    } else {
      for (const part of node.querySelectorAll(":scope > .message-body, :scope > .reply-pending, :scope > .message-meta")) part.remove();
    }
    const parts = displayParts(msg);
    const {answer,reasoning,thinking} = parts;
    updateThinking(node, msg, parts);
    const body = el("div","message-body"); renderText(body,answer); node.append(body);
    if (!answer.trim() && !msg.pending && !msg.error && !msg.stopped) {
      body.textContent = reasoning ? "The model stopped after thinking without a final answer." :
        "The model returned no text. Try a shorter prompt or the original model.";
    }
    if (!answer && !reasoning && !thinking && msg.pending) node.append(el("div","reply-pending","Waiting for first token…"));
    const meta = el("div","message-meta");
    const status = [];
    if (msg.inference?.experimental) {
      const {mode, passes, latent_steps} = msg.inference;
      status.push(({loop:"Loop", coconut:"Coconut", both:"Loop + Coconut"})[mode] + " · " +
        passes + (passes === 1 ? " pass" : " passes") + " · " + latent_steps + " latent");
    }
    if (msg.error) status.push(msg.error);
    if (msg.stopped) status.push("Stopped");
    if (msg.limited) status.push("Reached response limit");
    if (msg.usage && Number.isFinite(msg.usage.completion_tokens)) status.push(fmt.format(msg.usage.completion_tokens) + " tokens");
    if (msg.speed > 0) status.push(msg.speed.toFixed(1) + " tok/s");
    if (msg.prefill > 0) status.push(fmt.format(Math.round(msg.prefill)) + " prompt tok/s");
    if (msg.optimization) status.push(...window.LMengineParams.profileLabels(msg.optimization));
    if (msg.drafted > 0) status.push(msg.accepted + "/" + msg.drafted + " draft tokens accepted");
    else if (msg.optimization?.split("+").includes("repeat")) status.push("No drafts");
    if (msg.firstMs > 0) status.push(Math.round(msg.firstMs) + " ms to first token");
    meta.append(document.createTextNode(status.join(" · ")));
    const raw = el("button", "raw-button", "Raw"); raw.type = "button";
    raw.onclick = () => showRaw(msg); meta.append(raw);
    if (answer && !msg.pending) {
      const copy = el("button","icon-button"); copy.setAttribute("aria-label","Copy answer"); copy.append(icon("copy"));
      copy.onclick = async () => { try { await navigator.clipboard.writeText(answer); copy.textContent="Copied"; } catch { notice("Copy is unavailable in this browser."); } };
      meta.append(copy);
    }
    if (meta.textContent || meta.children.length) node.append(meta);
    return node;
  }
  // Keep the summary and its scroll container connected during token updates.
  const tail = msgBox.lastElementChild;
  if (updated && updated === chat.messages.at(-1) && updated.id === tail?.dataset.messageId) {
    render(updated, tail);
  } else {
    msgBox.replaceChildren(...chat.messages.map(msg => render(msg)));
  }
  transcript.scrollTop = followScroll ? transcript.scrollHeight : previousScroll;
}
function updateControls() {
  ssdControls();
  const stop = running.has(current().id);
  $("send").classList.toggle("is-stop", Boolean(stop));
  $("send").setAttribute("aria-label", stop ? "Stop generation" : "Send message");
  $("send").disabled = !stop && (ejecting || preloading || window.LMengineQuick?.saving() ||
    window.LMengineAttachments.isBusy(current()) ||
    (!$("prompt").value.trim() && !window.LMengineAttachments.filesFor(current()).length) ||
    !inventory.models.some(m => m.id === current().model && m.available !== false) || Boolean(inventory.unreachable));
  const selected = inventory.models.find(m => m.id === current().model);
  $("model-compatibility").textContent = selected?.reason || "";
  $("model-compatibility").hidden = !selected?.reason;
  window.LMengineQuick?.render(selected, current(), inventory, stop);
}
function fitPrompt() {
  const input = $("prompt"); input.style.height = "auto"; input.style.height = Math.min(148,input.scrollHeight) + "px";
}
function modelDefaultSystemPrompt(modelId = current()?.model) {
  return window.LMengineParams?.getModelParams("chat", modelId)?.system_prompt || "";
}
function syncSystemPromptUI({ keepInputValue = false } = {}) {
  const chat = current();
  const input = $("system-prompt");
  const modelDefault = modelDefaultSystemPrompt(chat?.model);
  const override = chat?.systemPrompt || "";
  if (!keepInputValue && document.activeElement !== input) {
    input.value = override;
  }
  input.placeholder = modelDefault.trim()
    ? `Model default: ${modelDefault}`
    : "e.g. Give clear, concise answers.";
  const badge = $("system-prompt-badge");
  if (badge) {
    if (override.trim()) {
      badge.textContent = "Custom";
      badge.hidden = false;
    } else if (modelDefault.trim()) {
      badge.textContent = "Model default";
      badge.hidden = false;
    } else {
      badge.textContent = "";
      badge.hidden = true;
    }
  }
  const status = $("system-prompt-status");
  if (status) {
    if (override.trim()) {
      status.textContent = modelDefault.trim()
        ? "Per-chat override active (overriding this model’s Parameters default). Clear to use the model default."
        : "Saved with this chat. Applied using the selected model’s message format on your next reply.";
    } else if (modelDefault.trim()) {
      status.textContent = "Using this model’s default system prompt from Parameters. Type above to override for this chat only.";
    } else {
      status.textContent = "Saved with this chat. Applied using the selected model’s message format on your next reply.";
    }
  }
}
function renderAll() {
  sidebar(); modelOptions(); syncParamsDialogModel(); telemetry();
  $("chat-title").textContent = current().title;
  $("prompt").value = current().draft || "";
  syncSystemPromptUI();
  fitPrompt(); renderMessages(); updateControls();
  window.LMengineAttachments.refresh();
}
function redraw(chat, reply) {
  if (chat.id === state.active && !drawFrame) drawFrame = requestAnimationFrame(() => {
    drawFrame = null; renderMessages(reply); telemetry();
  });
  saveSoon();
}
async function readEvents(response, receive) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  function event(text) {
    const data = text.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).trimStart()).join("\n");
    if (!data) return false;
    if (data === "[DONE]") return true;
    receive(JSON.parse(data)); return false;
  }
  try {
    for (;;) {
      const {value,done} = await reader.read();
      buffer += decoder.decode(value,{stream:!done});
      let separator;
      while ((separator = /\r?\n\r?\n/.exec(buffer))) {
        const packet = buffer.slice(0,separator.index);
        buffer = buffer.slice(separator.index + separator[0].length);
        if (event(packet)) return;
      }
      if (done) { if (buffer.trim()) event(buffer); return; }
    }
  } finally { reader.releaseLock(); }
}
async function send() {
  const chat=current();
  if (running.has(chat.id)) { running.get(chat.id).abort(); return; }
  const text=$("prompt").value.trim();
  if ((!text && !window.LMengineAttachments.filesFor(chat).length) || !chat.model ||
      window.LMengineAttachments.isBusy(chat)) return;
  if (ejecting || preloading || window.LMengineQuick?.saving()) return;
  if (chat.use_ssd && !$("ssd-budget").reportValidity()) return;
  notice("");
  const model = chat.model;
  const use_ssd = Boolean(chat.use_ssd && inventory.models.find(m => m.id === model)?.ssd?.eligibleMoE);
  const ram_budget_gb = use_ssd ? chat.ram_budget_gb : undefined;
  const attached = window.LMengineAttachments.filesFor(chat);
  if (attached.some(f => f.image) && !inventory.models.find(m => m.id === model)?.vision) {
    notice("The selected model runtime does not accept images. Select a vision model.");
    return;
  }
  if (attached.some(f => f.image) && (window.LMengineParams?.getModelParams("chat", model)?.optimization || "off") !== "off") {
    notice("Turn Optimize off to use this model’s vision encoder."); return;
  }
  const user = {id:newId(),role:"user",content:text,attachments:window.LMengineAttachments.take(chat)};
  chat.messages.push(user);
  const messages = chat.messages.filter(m => m.content || m.reasoning || m.attachments?.length).map(m => {
    if (m.role === "user") return {role:"user",content:window.LMengineAttachments.content(m)};
    const {answer,reasoning}=displayParts(m);
    return {role:"assistant",content:answer,...(reasoning ? {reasoning_content:reasoning} : {})};
  });
  const chatFormat = inventory.models.find(item => item.id === model)?.chat_format;
  const reply = {id:newId(),role:"assistant",model,chatFormat,ssd:use_ssd,content:"",reasoning:"",pending:true};
  const controller = new AbortController();
  running.set(chat.id, controller);
  if (chat.title === "New conversation" && chat.messages.length === 1) chat.title = (text || user.attachments[0].name).slice(0,64);
  chat.messages.push(reply); chat.draft=""; chat.updated=Date.now(); followScroll=true; renderAll(); save();
  let first, last;
  try {
    await settingsReady;
    const modelParams = { ...(window.LMengineParams?.getModelParams("chat", model) || {}) };
    const systemPrompt = chat.systemPrompt?.trim() ? chat.systemPrompt : (modelParams.system_prompt || "");
    delete modelParams.system_prompt;
    delete modelParams.use_ssd;
    delete modelParams.ram_budget_gb;
    if (modelParams.max_tokens === undefined) modelParams.max_tokens = 512;
    if (systemPrompt.trim()) messages.unshift({role:"system",content:systemPrompt});
    if (messages.some(turn => Array.isArray(turn.content))) {
      reply.imagePrompt = window.LMengineAttachments.describe(messages, chat.messages);
    }
    const sentAt = performance.now();
    watchLoad(model, controller);
    const response=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model,messages,use_ssd,ram_budget_gb,include_raw:true,stream:true,stream_options:{include_usage:true},...modelParams}),signal:controller.signal});
    awaitingResponse.delete(controller);
    poll();
    if (!response.ok) {
      const detail=await response.text();
      let problem; try { problem=JSON.parse(detail).error; } catch {}
      throw new Error((typeof problem==="string" ? problem : problem?.message) || detail.slice(0,300) || response.statusText);
    }
    await readEvents(response,event => {
      if (event.error) throw new Error(event.error.message || String(event.error));
      const delta=event.choices?.[0]?.delta || {};
      if (event.thinking_prefix) reply.thinkingPrefix = event.thinking_prefix;
      if (event.choices?.[0]?.finish_reason === "length") reply.limited = true;
      if (delta.content || delta.reasoning_content || delta.reasoning) {
        last=performance.now(); if (first == null) { first=last; reply.firstMs = first - sentAt; }
        reply.content+=delta.content || ""; reply.reasoning+=delta.reasoning_content || delta.reasoning || "";
      }
      if (event.inference) reply.inference=event.inference;
      if (event.optimization?.profile) reply.optimization = event.optimization.profile;
      if (event.timings?.prompt_per_second > 0) reply.prefill = event.timings.prompt_per_second;
      if (event.timings?.draft_n > 0) {
        reply.drafted = event.timings.draft_n;
        reply.accepted = event.timings.draft_n_accepted || 0;
      }
      if (event.raw) reply.raw=event.raw;
      if (event.usage) reply.usage=event.usage;
      else if (event.timings) {
        const timings = event.timings;
        reply.usage = {
          prompt_tokens: Number.isFinite(timings.prompt_n) ? timings.prompt_n + (timings.cache_n || 0) : undefined,
          completion_tokens: timings.predicted_n,
        };
      }
      if (event.timings?.predicted_per_second > 0) reply.speed=event.timings.predicted_per_second;
      redraw(chat, reply);
    });
    const count=reply.usage?.completion_tokens;
    if (!reply.speed && count > 1 && last > first) reply.speed=(count-1)*1000/(last-first);
  } catch (error) {
    if (controller.signal.aborted) reply.stopped=true;
    else { reply.error=error.message || "Generation failed"; if (state.active === chat.id) notice(reply.error); }
  } finally {
    awaitingResponse.delete(controller);
    delete reply.pending;
    running.delete(chat.id); chat.updated=Date.now();
    if (state.active === chat.id) { renderMessages(reply); telemetry(); }
    sidebar(); updateControls(); save();
    if (pollPending) await pollPending;
    poll();
  }
}
function syncParamsDialogModel() {
  if (!chatParamsEditor) return;
  const chat = current();
  const modelObj = inventory.models.find(m => m.id === chat.model) || (chat.model ? { id: chat.model, name: chat.model } : null);
  chatParamsEditor.setModel(modelObj);
}
if (window.LMengineParams && $("chat-params-mount")) {
  chatParamsEditor = window.LMengineParams.createEditor($("chat-params-mount"), {
    scope: "chat",
    onReload: watchLoad,
    onReloadEnd: controller => {
      awaitingResponse.delete(controller);
      poll();
    },
    getExtraParams: () => {
      const chat = current();
      const eligible = Boolean(inventory.models.find(m => m.id === chat.model)?.ssd?.eligibleMoE);
      const use_ssd = eligible && Boolean(chat.use_ssd);
      if (!use_ssd) return { use_ssd: null, ram_budget_gb: null };
      const budgetEl = $("ssd-budget");
      const raw = String(budgetEl?.value ?? "").trim();
      if (budgetEl?.validity?.badInput || (raw && typeof budgetEl.reportValidity === "function" && !budgetEl.reportValidity())) {
        throw new Error("RAM budget must be between 2 and 1024 GiB.");
      }
      if (raw) {
        const n = Number(raw);
        if (!Number.isFinite(n) || n < 2 || n > 1024) {
          throw new Error("RAM budget must be between 2 and 1024 GiB.");
        }
        return { use_ssd: true, ram_budget_gb: n };
      }
      return {
        use_ssd: true,
        ram_budget_gb: Number.isFinite(chat.ram_budget_gb) ? chat.ram_budget_gb : null,
      };
    },
    onApplied: () => {
      syncSystemPromptUI();
      telemetry();
      poll();
    },
  });
}
$("params-open").onclick = async () => {
  try { await window.LMengineParams?.refreshSettings(); } catch {}
  syncParamsDialogModel();
  $("params-dialog").showModal();
};
$("params-close").onclick = () => $("params-dialog").close();
window.addEventListener("lmengine-settings-changed", () => {
  syncSystemPromptUI();
  telemetry(); updateControls();
});
$("system-prompt").oninput = () => {
  current().systemPrompt = $("system-prompt").value;
  syncSystemPromptUI({ keepInputValue: true });
  saveSoon();
};
$("raw-close").onclick = () => $("raw-dialog").close();
$("new-chat").onclick = newChat;
$("open-sidebar").onclick = () => mobileSidebar(true);
$("close-sidebar").onclick = () => mobileSidebar(false);
$("scrim").onclick = () => mobileSidebar(false);
$("models").onchange = e => {
  current().model=e.target.value;
  const selected = inventory.models.find(m => m.id === e.target.value);
  if (!selected?.ssd?.eligibleMoE || selected.variant_mode) current().use_ssd=false;
  notice("");
  syncParamsDialogModel();
  syncSystemPromptUI();
  telemetry(); updateControls(); save();
};
$("ssd-toggle").onchange = e => { current().use_ssd=e.target.checked; telemetry(); updateControls(); save(); };
$("ssd-budget").oninput = e => {
  if (!e.target.value) delete current().ram_budget_gb;
  else if (e.target.validity.valid) current().ram_budget_gb=Number(e.target.value);
  saveSoon();
};
$("prompt").oninput = () => { current().draft=$("prompt").value; fitPrompt(); updateControls(); saveSoon(); };
$("prompt").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault(); if (!running.has(current().id) && !$("send").disabled) send();
  }
};
$("composer").onsubmit = e => { e.preventDefault(); send(); };
window.LMengineAttachments.init();
$("transcript").onscroll = e => {
  const t=e.currentTarget; followScroll=t.scrollHeight-t.scrollTop-t.clientHeight < 72;
};
for (const btn of document.querySelectorAll("[data-prompt]")) btn.onclick=() => {
  $("prompt").value=btn.dataset.prompt; $("prompt").dispatchEvent(new Event("input")); $("prompt").focus();
};

window.addEventListener("models-updated", poll);
let settingsReady = window.LMengineParams?.refreshSettings().then(() => { syncParamsDialogModel(); syncSystemPromptUI(); telemetry(); }).catch(() => {});
renderAll(); poll(); setInterval(poll, 2000);
