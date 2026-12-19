// Basic chat Markdown, built exclusively from DOM text and allowlisted elements.
// Model output never becomes executable HTML or remote images.
(() => {
  "use strict";
  const node = (tag, text) => {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    return result;
  };
  function inline(parent, text, depth = 0) {
    if (depth > 12) { parent.append(document.createTextNode(text)); return; }
    let plain = "";
    const flush = () => { if (plain) parent.append(document.createTextNode(plain)); plain = ""; };
    for (let i = 0; i < text.length;) {
      if (text[i] === "\\" && /[\\`*_~\[\]()!#>]/.test(text[i + 1] || "")) {
        plain += text[i + 1]; i += 2; continue;
      }
      if (text[i] === "`") {
        const ticks = text.slice(i).match(/^`+/)[0];
        const end = text.indexOf(ticks, i + ticks.length);
        if (end >= 0) {
          flush(); parent.append(node("code", text.slice(i + ticks.length, end).replace(/\n/g, " ")));
          i = end + ticks.length; continue;
        }
      }
      const marker = ["***", "___", "**", "__", "~~", "*", "_"].find(m => text.startsWith(m, i));
      if (marker && !(marker.includes("_") && /\w/.test(text[i - 1] || ""))) {
        const end = text.indexOf(marker, i + marker.length);
        if (end > i + marker.length && !/\s/.test(text[i + marker.length]) && !/\s/.test(text[end - 1])) {
          flush();
          const element = node(marker === "~~" ? "del" : marker.length === 1 ? "em" : "strong");
          const target = marker.length === 3 ? node("em") : element;
          inline(target, text.slice(i + marker.length, end), depth + 1);
          if (target !== element) element.append(target);
          parent.append(element); i = end + marker.length; continue;
        }
      }
      if (text[i] === "[" && text[i - 1] !== "!") {
        const link = text.slice(i).match(/^\[([^\]\n]+)\]\(([^\s)]+)\)/);
        if (link) {
          // Reject javascript:, data:, file: and protocol-relative links.
          if (/^(?:https?:\/\/|mailto:)/i.test(link[2])) {
            flush();
            const a = node("a"); a.setAttribute("href", link[2]);
            a.setAttribute("target", "_blank"); a.setAttribute("rel", "noopener noreferrer");
            inline(a, link[1], depth + 1); parent.append(a);
            i += link[0].length; continue;
          }
        }
      }
      plain += text[i++];
    }
    flush();
  }
  const fence = line => line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
  const item = line => line.match(/^\s{0,3}([-+*]|\d+[.)])\s+(.*)$/);
  const heading = line => line.match(/^ {0,3}(#{1,6})\s+(.*)$/);
  const rule = line => /^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$/.test(line);
  const blockStart = line => !line.trim() || fence(line) || heading(line) || item(line) || rule(line) || /^ {0,3}>/.test(line);
  function blocks(parent, text, depth = 0) {
    if (depth > 12) { parent.append(node("p", text)); return; }
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    for (let i = 0; i < lines.length;) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const start = fence(line);
      if (start) {
        const content = [], marker = start[1], language = start[2].trim().split(/\s/)[0];
        i++;
        while (i < lines.length && !new RegExp("^ {0,3}" + marker[0] + "{" + marker.length + ",}\\s*$").test(lines[i])) content.push(lines[i++]);
        if (i < lines.length) i++;
        const box = node("div"); box.className = "code-block";
        const bar = node("div"); bar.className = "code-toolbar";
        bar.append(node("span", language || "Code"));
        const copy = node("button", "Copy code"); copy.type = "button";
        const source = content.join("\n");
        copy.onclick = async () => {
          try { await navigator.clipboard.writeText(source); copy.textContent = "Copied"; }
          catch { copy.textContent = "Copy unavailable"; }
        };
        bar.append(copy);
        const pre = node("pre"), code = node("code", source);
        pre.append(code); box.append(bar, pre); parent.append(box); continue;
      }
      const title = heading(line);
      if (title) {
        const h = node("h" + title[1].length); inline(h, title[2].replace(/\s+#+\s*$/, ""));
        parent.append(h); i++; continue;
      }
      if (rule(line)) { parent.append(node("hr")); i++; continue; }
      if (/^ {0,3}>/.test(line)) {
        const quoted = [];
        while (i < lines.length && /^ {0,3}>/.test(lines[i])) quoted.push(lines[i++].replace(/^ {0,3}> ?/, ""));
        const quote = node("blockquote"); blocks(quote, quoted.join("\n"), depth + 1); parent.append(quote); continue;
      }
      const first = item(line);
      if (first) {
        const ordered = /^\d/.test(first[1]);
        const list = node(ordered ? "ol" : "ul");
        if (ordered) list.setAttribute("start", String(parseInt(first[1], 10)));
        while (i < lines.length) {
          const entry = item(lines[i]);
          if (!entry || /^\d/.test(entry[1]) !== ordered) break;
          const li = node("li"); inline(li, entry[2]); list.append(li); i++;
        }
        parent.append(list); continue;
      }
      const paragraph = [line]; i++;
      while (i < lines.length && !blockStart(lines[i])) paragraph.push(lines[i++]);
      const p = node("p"); inline(p, paragraph.join("\n")); parent.append(p);
    }
  }
  function render(container, text) {
    container.replaceChildren();
    container.classList.toggle("markdown", true);
    blocks(container, text || "");
  }
  window.LMengineMarkdown = {render};
})();
