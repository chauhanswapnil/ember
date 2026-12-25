// Copy buttons, and which parts are done. Everything is kept in this browser.
for (const block of document.querySelectorAll(".block")) {
  const button = document.createElement("button");
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(block.querySelector("code").textContent.trimEnd());
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1200);
  });
  block.append(button);
}

const done = new Set(JSON.parse(localStorage.getItem("done") || "[]"));
function mark() {
  for (const link of document.querySelectorAll(".side .item")) {
    link.querySelector(".tick")?.remove();
    if (done.has(link.getAttribute("href"))) {
      const tick = document.createElement("span");
      tick.className = "tick";
      tick.textContent = "✓";
      tick.setAttribute("aria-label", "done");
      link.append(tick);
    }
  }
  for (const card of document.querySelectorAll(".cards a")) {
    card.classList.toggle("is-done", done.has(card.dataset.part));
  }
  const button = document.querySelector(".done");
  if (button) {
    const is = done.has(button.dataset.part);
    button.setAttribute("aria-pressed", is);
    button.textContent = is ? "Done ✓" : "Mark as done";
  }
}
document.querySelector(".done")?.addEventListener("click", event => {
  const part = event.target.dataset.part;
  if (!done.delete(part)) done.add(part);
  localStorage.setItem("done", JSON.stringify([...done]));
  mark();
});
mark();
// Opened as a file, there is no server for the other tabs.
if (location.protocol === "file:") document.querySelectorAll(".served").forEach(tab => tab.remove());
