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
function modelName(id) {
  const model = inventory.models.find(m => m.id === id);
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
    select.add(new Option(inventory.status === "connecting" ? "Loading models…" : "No models available", ""));
  } else {
    for (const m of inventory.models) {
      const option = new Option(modelName(m.id) + (m.available === false ? " · Unavailable" : ""), m.id);
      option.title = m.reason || "";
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
function telemetry() {
  const chat = current();
  const model = inventory.models.find(m => m.id === chat.model);
  const worker = inventory.workers?.find(w => w.active === chat.model) || inventory;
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
  const last = [...chat.messages].reverse().find(m => m.role === "assistant" && m.model === chat.model && m.usage);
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
  const incompatible = (params?.inference_mode || "off") !== "off" || (params?.optimization || "off") !== "off";
  toggle.disabled = !eligible || !available || running.has(chat.id) || inventory.unreachable || (incompatible && !chat.use_ssd);
  toggle.checked = eligible && Boolean(chat.use_ssd);
  budget.disabled = toggle.disabled || !toggle.checked;
  if (document.activeElement !== budget) budget.value = chat.ram_budget_gb ?? "";
  $("ssd-help").textContent = !eligible ? (model?.ssd?.reason || "Available for supported MoE GGUF models.") :
    !available ? "Build the InferSSD engine to enable offload." :
    incompatible ? "Turn off inference modes and optimization before enabling SSD offload." :
    toggle.checked ? "MoE experts stream from SSD. Lower RAM use trades speed for disk reads. Applies on the next reply." :
    "Stream MoE experts from SSD to fit larger models. Enable before your next reply.";
}
let pollPending = null;
function poll() {
  if (!pollPending) pollPending = refreshInventory().finally(() => { pollPending = null; });
  return pollPending;
}
async function refreshInventory() {
  try {
    const res = await fetch("/api/models", {cache:"no-store"});
    if (!res.ok) throw new Error();
    const result = await res.json();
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
function withCodeBlocks(container,text) {
  container.replaceChildren();
  const segments = text.split("```");
  segments.forEach((part,i) => {
    if (i % 2 === 0) container.append(document.createTextNode(part));
    else {
      const content = part.replace(/^[\w+#.-]*\r?\n/, "");
      container.append(el("pre", "", content));
    }
  });
}
function cleanResponse(value) {
  let text = value || "";
  // Hide chat protocol markers while retaining normal text and code.
  text = text
    .replace(/<\|(?:im_start|start_header_id|start)\|>\s*(?:assistant|model|user|system|developer)?\s*(?:<\|end_header_id\|>)?\s*/g, "")
    .replace(/<start_of_turn>(?:model|user|system)?\s*/g, "")
    .replace(/<\|turn>(?:model|user|system)?\s*(?:<\|channel>(?:final|analysis)\s*)?/g, "")
    .replace(/<\|channel\|?>\s*(?:final|analysis|commentary|thought)\s*/g, "")
    .replace(/<\|(?:im_end|eot_id|eom_id|eot|end_of_text|begin_of_text|endoftext|end_header_id|start_header_id|im_start|start|return|call|constrain|message|end|assistant|user|system|finetune_right_pad_id)\|>/g, "")
    .replace(/<(?:end_of_turn|start_of_turn|bos|eos|s|\/s)>|<turn\|>|<channel\|>|<\|(?:turn|channel|message|end|endoftext)>|\[\/?INST\]/g, "");
  try {
    const message = JSON.parse(text);
    if (message && message.role === "assistant" && typeof message.content === "string") text = message.content;
  } catch {}
  return text;
}
function showRaw(msg) {
  const tokenInfo = Array.isArray(msg.raw?.response_token_ids)
    ? ` (${fmt.format(msg.raw.response_token_ids.length)} generated tokens)`
    : "";
  $("raw-note").textContent = msg.raw?.note || (msg.raw?.protocol ? `${msg.raw.protocol}${tokenInfo}` : "") ||
    (msg.raw ? `Complete templated prompt and raw sampled response, including special tokens${tokenInfo}.`
      : msg.pending ? "The token trace will be available when generation finishes."
        : "No token trace was saved for this reply. New replies include a Raw trace.");
  $("raw-prompt").textContent = msg.raw?.prompt ?? "Unavailable";
  $("raw-response").textContent = msg.raw?.response ?? (msg.raw?.note || "Unavailable");
  $("raw-copy").disabled = !msg.raw || (msg.raw.prompt == null && msg.raw.response == null);
  $("raw-copy").onclick = async () => {
    try { await navigator.clipboard.writeText((msg.raw.prompt || "") + (msg.raw.response || "")); }
    catch { notice("Copy is unavailable in this browser."); }
  };
  $("raw-dialog").showModal();
}
function displayParts(msg) {
  let rawText = msg.content || "";
  const extraReasoning = [];
  rawText = rawText
    .replace(/<\|channel>thought\s*([\s\S]*?)(?:<channel\|>|$)/g, (_, inner) => {
      const cleaned = cleanResponse(inner).trim();
      if (cleaned) extraReasoning.push(cleaned);
      return "";
    })
    .replace(/<\|channel\|>(?:thought|analysis)(?:\s*<\|message\|>)?\s*([\s\S]*?)(?=<\|end\|>|<\|start\|>|<\|channel\|>(?:final|commentary)|$)/g, (_, inner) => {
      const cleaned = cleanResponse(inner).trim();
      if (cleaned) extraReasoning.push(cleaned);
      return "";
    });
  const text = cleanResponse(rawText);
  const open = text.indexOf("<think>");
  if (open < 0) {
    return {
      answer: text,
      reasoning: [cleanResponse(msg.reasoning), ...extraReasoning].filter(Boolean).join("\n"),
    };
  }
  const end = text.indexOf("</think>", open + 7);
  return {
    answer: text.slice(0, open) + (end >= 0 ? text.slice(end + 8).trimStart() : ""),
    reasoning: [cleanResponse(msg.reasoning), ...extraReasoning, text.slice(open + 7, end < 0 ? undefined : end).trim()].filter(Boolean).join("\n"),
  };
}
function renderMessages() {
  const chat = current(), msgBox = $("messages");
  const transcript = $("transcript"), previousScroll = transcript.scrollTop;
  const opened = new Set([...msgBox.querySelectorAll("details[open]")].map(d => d.dataset.id));
  $("empty-state").hidden = chat.messages.length > 0;
  msgBox.replaceChildren(...chat.messages.map(msg => {
    const node = el("article", "message " + msg.role);
    if (msg.role === "user") {
      const body=el("div", "message-body"); body.textContent = msg.content; node.append(body); return node;
    }
    const head = el("div", "message-head"); head.append(icon("mark"), document.createTextNode(modelName(msg.model) + (msg.ssd ? " · SSD" : ""))); node.append(head);
    const {answer,reasoning} = displayParts(msg);
    if (reasoning) {
      const details = el("details"); details.dataset.id = msg.id; details.open = opened.has(msg.id);
      details.append(el("summary","","Reasoning"), el("div","reason-body",reasoning)); node.append(details);
    }
    const body = el("div","message-body"); withCodeBlocks(body,answer); node.append(body);
    if (!answer && !reasoning && msg.pending) node.append(el("div","reply-pending","Waiting for first token…"));
    const meta = el("div","message-meta");
    const status = [];
    if (msg.inference?.experimental) {
      const {mode, passes, latent_steps} = msg.inference;
      status.push(({loop:"Loop", coconut:"Coconut", both:"Both"})[mode] + " · " +
        passes + (passes === 1 ? " pass" : " passes") + " · " + latent_steps + " latent");
    }
    if (msg.error) status.push(msg.error);
    if (msg.stopped) status.push("Stopped");
    if (msg.limited) status.push("Reached response limit");
    if (msg.usage && Number.isFinite(msg.usage.completion_tokens)) status.push(fmt.format(msg.usage.completion_tokens) + " tokens");
    if (msg.speed > 0) status.push(msg.speed.toFixed(1) + " tok/s");
    if (msg.prefill > 0) status.push(fmt.format(Math.round(msg.prefill)) + " prompt tok/s");
    if (msg.optimization) status.push(({memory:"Q8 KV", prefill:"Tuned prefill", repeat:"N-gram drafting", basinkv:"BasinKV"})[msg.optimization]);
    if (msg.drafted > 0) status.push(msg.accepted + "/" + msg.drafted + " draft tokens accepted");
    else if (msg.optimization === "repeat") status.push("No drafts");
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
  }));
  transcript.scrollTop = followScroll ? transcript.scrollHeight : previousScroll;
}
function updateControls() {
  ssdControls();
  const stop = running.has(current().id);
  $("send").classList.toggle("is-stop", Boolean(stop));
  $("send").setAttribute("aria-label", stop ? "Stop generation" : "Send message");
  $("send").disabled = !stop && (window.LMengineQuick?.saving() || !$("prompt").value.trim() ||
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
}
function redraw(chat) {
  if (chat.id === state.active && !drawFrame) drawFrame = requestAnimationFrame(() => {
    drawFrame = null; renderMessages(); telemetry();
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
  if (!text || !chat.model) return;
  if (window.LMengineQuick?.saving()) return;
  if (chat.use_ssd && !$("ssd-budget").reportValidity()) return;
  notice("");
  const model = chat.model;
  const use_ssd = Boolean(chat.use_ssd && inventory.models.find(m => m.id === model)?.ssd?.eligibleMoE);
  const ram_budget_gb = use_ssd ? chat.ram_budget_gb : undefined;
  const user = {id:newId(),role:"user",content:text};
  chat.messages.push(user);
  const messages = chat.messages.filter(m => m.content || m.reasoning).map(m => {
    if (m.role === "user") return {role:"user",content:m.content};
    const {answer,reasoning}=displayParts(m);
    return {role:"assistant",content:answer,...(reasoning ? {reasoning_content:reasoning} : {})};
  });
  const reply = {id:newId(),role:"assistant",model,ssd:use_ssd,content:"",reasoning:"",pending:true};
  const controller = new AbortController();
  running.set(chat.id, controller);
  if (chat.title === "New conversation" && chat.messages.length === 1) chat.title = text.slice(0,64);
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
    const sentAt = performance.now();
    const response=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model,messages,use_ssd,ram_budget_gb,include_raw:true,stream:true,stream_options:{include_usage:true},...modelParams}),signal:controller.signal});
    if (!response.ok) {
      const detail=await response.text();
      let problem; try { problem=JSON.parse(detail).error; } catch {}
      throw new Error((typeof problem==="string" ? problem : problem?.message) || detail.slice(0,300) || response.statusText);
    }
    await readEvents(response,event => {
      if (event.error) throw new Error(event.error.message || String(event.error));
      const delta=event.choices?.[0]?.delta || {};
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
      redraw(chat);
    });
    const count=reply.usage?.completion_tokens;
    if (!reply.speed && count > 1 && last > first) reply.speed=(count-1)*1000/(last-first);
  } catch (error) {
    if (controller.signal.aborted) reply.stopped=true;
    else { reply.error="Generation failed"; if (state.active === chat.id) notice(error.message); }
  } finally {
    delete reply.pending;
    running.delete(chat.id); chat.updated=Date.now();
    if (state.active === chat.id) { renderMessages(); telemetry(); }
    sidebar(); updateControls(); save(); poll();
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
  if (!inventory.models.find(m => m.id === e.target.value)?.ssd?.eligibleMoE) current().use_ssd=false;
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
$("transcript").onscroll = e => {
  const t=e.currentTarget; followScroll=t.scrollHeight-t.scrollTop-t.clientHeight < 72;
};
for (const btn of document.querySelectorAll("[data-prompt]")) btn.onclick=() => {
  $("prompt").value=btn.dataset.prompt; $("prompt").dispatchEvent(new Event("input")); $("prompt").focus();
};

window.addEventListener("models-updated", poll);
const settingsReady = window.LMengineParams?.refreshSettings().then(() => { syncParamsDialogModel(); syncSystemPromptUI(); telemetry(); }).catch(() => {});
renderAll(); poll(); setInterval(poll, 2000);
