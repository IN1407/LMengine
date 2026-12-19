"""Check chat rendering and saved messages in Chromium without model weights."""
from pathlib import Path
import argparse
import re
import subprocess
import tempfile

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def check(page, url, screenshots):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    page.wait_for_function("typeof renderMessages === 'function' && !!window.LMengineMarkdown")
    text = '''# Formatted reply
Here is **bold text**, *italic text*, ***both***, ~~removed text~~ and `inline_code`.

- First item
- Second item with **bold**

3. Third step
4. Fourth step

> A quoted **note**.

```python
# A literal tag inside code stays visible.
print("<think>example</think>")
print("**literal asterisks**")
```

[Project](https://example.com) and [unsafe](javascript:alert(1))
<img src=x onerror=alert(1)> <script>alert(1)</script>
'''
    page.evaluate("""text => {
      current().messages = [{id:'formatted',role:'assistant',content:text,reasoning:'Compare **two approaches**.\\n\\n```text\\nA → B\\n```', model:''}];
      renderMessages(); save();
    }""", text)
    expect(page.locator(".message-body strong").first).to_have_text("bold text")
    expect(page.locator(".message-body em").first).to_have_text("italic text")
    expect(page.locator(".message-body h1")).to_have_text("Formatted reply")
    expect(page.locator(".message-body ul li")).to_have_count(2)
    expect(page.locator(".message-body ol")).to_have_attribute("start", "3")
    expect(page.locator(".message-body blockquote strong")).to_have_text("note")
    expect(page.locator(".message-body pre code")).to_contain_text('<think>example</think>')
    expect(page.locator(".message-body pre code")).to_contain_text('**literal asterisks**')
    expect(page.locator(".message-body a")).to_have_count(1)
    expect(page.locator("#messages img, #messages script, #messages iframe")).to_have_count(0)
    expect(page.locator(".message-body")).to_contain_text('<img src=x onerror=alert(1)>')
    block = page.locator(".thinking-block")
    assert not block.evaluate("el => el.open")
    block.locator("summary").click()
    expect(block.locator("strong")).to_have_text("two approaches")
    for suffix in ("<th", "<think>", "<think>private", "<think>private</thi", "<think>private</think>**Final**"):
        page.evaluate("""content => {
          current().messages[0].content = content;
          current().messages[0].pending = true;
          renderMessages();
        }""", suffix)
        expect(page.locator(".message-body")).not_to_contain_text("private")
        expect(page.locator(".message-body")).not_to_contain_text("<th")
        assert block.evaluate("el => el.open"), "Open thinking collapsed during update"
    block.locator("summary").click()
    page.evaluate("renderMessages()")
    assert not block.evaluate("el => el.open"), "Closed thinking reopened during update"
    cases = [
        ("<think>one</think>A<think>two</think>B", "AB", "one\n\ntwo"),
        ("Before <THINK>secret</THINK>After", "Before After", "secret"),
        ("```xml\n<think>literal</think>\n```", "```xml\n<think>literal</think>\n```", ""),
        ("`<think>literal</think>`", "`<think>literal</think>`", ""),
        ("<think>unfinished", "", "unfinished"),
        ("<|start|>assistant<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>Answer<|return|>", "Answer", "plan"),
    ]
    for content, answer, reasoning in cases:
        actual = page.evaluate("content => displayParts({content})", content)
        assert actual["answer"] == answer and actual["reasoning"] == reasoning, actual
    # A different model may produce a string that is a control marker only
    # in the previous chat template. Keep it verbatim in text and code.
    chatml = {"protocols":["chatml"], "thinking":[["<think>","</think>"]]}
    gemma = {"protocols":["channel","turn"], "thinking":[]}
    for profile, content, prefix, answer, thought in [
        (chatml, "first</think>**Done**<|im_end|>", "<think>", "**Done**", "first"),
        (gemma, "<|channel>thoughtplan<channel|><|turn>model**Done**<turn|>", "", "**Done**", "plan"),
        (gemma, "<think>literal</think>", "", "<think>literal</think>", ""),
        (chatml, "Keep [INST] and <s> in this answer", "", "Keep [INST] and <s> in this answer", ""),
        (chatml, "`<|im_end|>`", "", "`<|im_end|>`", ""),
        (chatml, '{"role":"assistant","content":"literal"}', "", '{"role":"assistant","content":"literal"}', ""),
    ]:
        actual = page.evaluate("msg => displayParts(msg)", {
            "chatFormat":profile,"content":content,"thinkingPrefix":prefix,
        })
        assert (actual["answer"],actual["reasoning"]) == (answer,thought), actual
    # Split thinking delimiters at every byte boundary as an SSE stream can do.
    page.evaluate("""() => {
      const text = '<think>private thought</think>**Final answer**';
      for (let i = 0; i <= text.length; i++) {
        const parts = displayParts({content:text.slice(0,i),pending:true});
        if (parts.answer.includes('private') || parts.answer.includes('<')) throw Error('Thinking leaked at '+i);
      }
    }""")
    # Keep incomplete code readable while generation is in flight.
    page.evaluate("""() => {
      current().messages = [{id:'open-code',role:'assistant',content:'```js\\nconst answer = 42;',pending:true}];
      renderMessages();
    }""")
    expect(page.locator("#messages pre code")).to_have_text("const answer = 42;")
    page.evaluate("""text => {
      current().messages = [{id:'done',role:'assistant',content:text,reasoning:'Compare **two approaches**. The model supplied this thinking.',pending:false}];
      renderMessages(); save();
    }""", text)
    page.locator(".message-body .code-toolbar button").click()
    assert 'print("<think>example</think>")' in page.evaluate("navigator.clipboard.readText()")
    page.reload()
    expect(page.locator(".message-body strong").first).to_have_text("bold text")
    assert not page.locator(".thinking-block").evaluate("el => el.open")
    page.locator(".thinking-block summary").click()
    if screenshots:
        page.screenshot(path=str(screenshots / "desktop.png"), full_page=True)
    for width in (320, 390, 768, 1320):
        page.set_viewport_size({"width":width,"height":900})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    if screenshots:
        page.set_viewport_size({"width":390,"height":844})
        page.screenshot(path=str(screenshots / "mobile.png"), full_page=True)
    # An older desktop process may serve HTML before it knows the new asset.
    page.route("**/markdown.js", lambda route: route.abort())
    page.reload()
    expect(page.locator(".message-body")).to_contain_text("**bold text**")
    expect(page.locator("#messages img, #messages script")).to_have_count(0)
    page.evaluate("""() => {
        current().messages.push({role:'user',content:'Still visible'});
        renderMessages();
    }""")
    expect(page.locator(".message.user")).to_contain_text("Still visible")
    assert not errors, errors
    print("Markdown, code copy, thinking separation, stream boundaries, expand/collapse, reload and responsive layout passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        command = [str(ROOT / "bin/lmengine"), "web", "--port", "0", "--backend", "cpu", "--models-dir", directory]
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as server:
            try:
                line = server.stdout.readline()
                url = re.search(r"http://127\.0\.0\.1:\d+", line)
                assert url, line
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    try:
                        context = browser.new_context(permissions=["clipboard-read", "clipboard-write"], viewport={"width":1320,"height":1000})
                        check(context.new_page(), url[0], args.screenshots)
                    finally:
                        browser.close()
            finally:
                server.terminate()
                server.wait(timeout=30)


if __name__ == "__main__":
    main()
