"use strict";

window.LMengineAttachments = (() => {
  const pending = new Map();
  const filesFor = chat => pending.get(chat.id) || [];
  const isBusy = chat => filesFor(chat).some(file => file.loading);
  function render(chips, files, removable, changed) {
    chips.replaceChildren();
    for (const file of files) {
      const chip = el("div", "attachment");
      if (file.image) {
        const img = el("img"); img.src = file.image; img.alt = file.name; chip.append(img);
      }
      const label = el("span", "", file.name + (file.loading ? " · Reading…" : ""));
      label.title = file.name;
      chip.append(label);
      if (removable) {
        const remove = el("button", "attachment-remove", "×");
        remove.type = "button"; remove.setAttribute("aria-label", "Remove " + file.name);
        remove.onclick = () => { files.splice(files.indexOf(file), 1); changed(); };
        chip.append(remove);
      }
      chips.append(chip);
    }
    chips.hidden = files.length === 0;
  }
  function refresh() {
    render($("attachments"), filesFor(current()), true, refresh);
    updateControls();
  }
  async function add(input) {
    const chat = current();
    let files = pending.get(chat.id);
    if (!files) pending.set(chat.id, files = []);
    for (const file of input) {
      if (files.length >= 10) { notice("Attach up to 10 files per message."); break; }
      if (!file.size || file.size > 10 * 1024 * 1024) {
        notice(file.name + " must be nonempty and under 10 MB."); continue;
      }
      if (files.reduce((n, f) => n + f.size, 0) + file.size > 20 * 1024 * 1024) {
        notice("Attachments must total less than 20 MB."); break;
      }
      const item = {name:file.name, size:file.size, loading:true};
      files.push(item);
      refresh();
      try {
        const data = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(new Error("Could not read " + file.name));
          reader.readAsDataURL(file);
        });
        if (/^image\/(png|jpeg|webp|gif)$/.test(file.type)) {
          item.image = data;
        } else {
          const response = await fetch("/api/attachments", {
            method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({name:file.name, data:data.split(",")[1]})
          });
          const result = await response.json();
          if (!response.ok) throw new Error(result.error?.message || "Could not read " + file.name);
          item.text = result.text;
        }
        item.loading = false;
      } catch (error) {
        const index = files.indexOf(item);
        if (index >= 0) files.splice(index, 1);
        if (current().id === chat.id) notice(error.message);
      }
      if (current().id === chat.id) refresh();
    }
  }
  function take(chat) {
    const files = filesFor(chat).map(({name, image, text}) => ({name, image, text}));
    pending.delete(chat.id);
    return files;
  }
  function content(message) {
    const files = message.attachments || [];
    const text = [message.content, ...files.filter(f => f.text !== undefined)
      .map(f => "\n<attachment name=" + JSON.stringify(f.name) + ">\n" + f.text + "\n</attachment>")].filter(Boolean).join("\n");
    const images = files.filter(f => f.image).map(f => ({type:"image_url", image_url:{url:f.image}}));
    return images.length ? [{type:"text",text}, ...images] : text;
  }
  function describe(messages, history) {
    const names = new Map();
    for (const turn of history) for (const file of turn.attachments || []) {
      if (file.image) names.set(file.image, file.name);
    }
    return JSON.stringify(messages, (key, value) => {
      if (value?.type === "image_url" && value.image_url?.url) {
        return "[image " + (names.get(value.image_url.url) || "attachment") + "]";
      }
      return value;
    }, 2);
  }
  function trace(chat, message) {
    if (!chat) return null;
    const index = chat.messages.findIndex(turn => turn.id === message.id);
    const history = chat.messages.slice(0, index);
    if (!history.some(turn => turn.attachments?.some(file => file.image))) return null;
    return {
      prompt: message.imagePrompt || describe(history.map(turn => ({
        role:turn.role, content:turn.role === "user" ? content(turn) : turn.content,
        ...(turn.reasoning ? {reasoning_content:turn.reasoning} : {})
      })), history),
      response: JSON.stringify({
        role:"assistant", content:message.content || "",
        ...(message.reasoning ? {reasoning_content:message.reasoning} : {})
      }, null, 2),
      note: "Message content with image filenames. This vision worker does not return a token-level trace." +
        (message.imagePrompt ? "" : " Reconstructed from saved conversation history.")
    };
  }
  function init() {
    $("attach").onclick = () => $("attachment-input").click();
    $("attachment-input").onchange = event => {
      add(Array.from(event.target.files)); event.target.value = "";
    };
    let depth = 0;
    const composer = $("composer");
    composer.addEventListener("dragenter", event => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault(); depth++; composer.classList.add("drag-over");
    });
    composer.addEventListener("dragover", event => {
      if (event.dataTransfer.types.includes("Files")) {
        event.preventDefault(); event.dataTransfer.dropEffect = "copy";
      }
    });
    composer.addEventListener("dragleave", () => {
      if (--depth <= 0) { depth = 0; composer.classList.remove("drag-over"); }
    });
    composer.addEventListener("drop", event => {
      if (!event.dataTransfer.files.length) return;
      event.preventDefault(); depth = 0; composer.classList.remove("drag-over");
      add(Array.from(event.dataTransfer.files));
    });
    $("prompt").addEventListener("paste", event => {
      const files = Array.from(event.clipboardData.files);
      if (files.length) { event.preventDefault(); add(files); }
    });
    window.addEventListener("dragover", e => { if (e.dataTransfer.types.includes("Files")) e.preventDefault(); });
    window.addEventListener("drop", e => { if (e.dataTransfer.files.length) e.preventDefault(); });
  }
  return {init, refresh, filesFor, isBusy, take, content, render, describe, trace};
})();
