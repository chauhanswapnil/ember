// The pictures in the beginner lessons. Each fills one <div data-visual="name">.
const el = (parent, tag, name = "", text = "") => {
  const node = document.createElement(tag);
  if (name) node.className = name;
  node.textContent = text;
  return parent.appendChild(node);
};
const button = (parent, text, action, name = "") => {
  const node = el(parent, "button", name, text);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
};
function slider(parent, label, [min, max, step, value], change, unit = v => v) {
  const row = el(parent, "label", "slider");
  el(row, "span", "", label);
  const input = el(row, "input");
  Object.assign(input, { type: "range", min, max, step });
  input.value = value;
  const output = el(row, "output", "", unit(value));
  input.addEventListener("input", () => { output.textContent = unit(Number(input.value)); change(); });
  return () => Number(input.value);
}
const svg = (parent, markup, height) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  node.setAttribute("viewBox", `0 0 680 ${height}`);
  node.innerHTML = markup; // Only ever our own drawings and numbers.
  return parent.appendChild(node);
};
const percent = p => p >= 0.095 ? `${Math.round(p * 100)}%` : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "<0.1%";
const softmax = scores => {
  const highest = Math.max(...scores), weights = scores.map(s => Math.exp(s - highest));
  const total = weights.reduce((a, b) => a + b);
  return weights.map(w => w / total);
};
const seen = text => /^\s+$/.test(text) ? text.replaceAll(" ", "␣").replaceAll("\n", "↵") : text.replaceAll("\n", "↵");
async function look(text) {
  const response = await fetch("/inspect", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
  });
  const answer = await response.json();
  if (answer.error) throw new Error(answer.error);
  return answer;
}
const OFFLINE = "This one needs the running model. Start flight/start.sh and open this page from there.";

// The best guess after "The capital of France is" within each of the 28 layers, and at the end.
// From examples/inspect.rs.
const GUESSES = [[" indeed", 0.359], [" just", 0.336], [" a", 0.454], [" only", 0.194], [" not", 0.351], [" part", 0.292], [" called", 0.359], [" a", 0.698], [" a", 0.758], [" a", 0.654], [" a", 0.599], [" a", 0.431], [",", 0.324], [" a", 0.272], ["____", 0.254], [" a", 0.285], [",", 0.348], [",", 0.4], ["____", 0.873], ["____", 0.927], ["____", 0.773], ["____", 0.69], ["____", 0.447], ["____", 0.274], ["____", 0.396], [" Paris", 0.259], [" Paris", 0.384], [" Paris", 0.257], [" Paris", 0.116]];

const VISUALS = {
  guess(box) {
    const start = "Once upon a time, there was a little";
    let text = start, busy = false;
    const said = el(box, "div", "said"), bars = el(box, "div", "bars"), note = el(box, "p");
    const controls = el(box, "div", "controls");
    button(controls, "Let it write 10 tokens", async () => {
      for (let i = 0; i < 10 && !busy; i++) if (!await add(best)) break;
    }, "main");
    button(controls, "Start again", () => { if (!busy) { text = start; run(); } });
    const own = el(controls, "input");
    own.type = "text";
    own.placeholder = "Or type your own beginning and press Enter";
    own.addEventListener("keydown", event => {
      if (event.key === "Enter" && own.value && !busy) { text = own.value; own.value = ""; run(); }
    });
    let best = "";
    const add = token => { text += token; return run(token); };
    async function run(added = "") {
      busy = true;
      said.replaceChildren(text.slice(0, text.length - added.length));
      if (added) el(said, "b", "", added);
      try {
        const { tokens } = await look(text);
        best = tokens.at(-1).next[0][0];
        bars.replaceChildren();
        for (const [token, chance] of tokens.at(-1).next) {
          const row = button(bars, "", () => busy || add(token));
          el(row, "code", "", seen(token));
          el(row, "i").style.width = `${chance * 100}%`;
          el(row, "span", "", percent(chance));
        }
        note.textContent = "These are the six likeliest. The other 151,930 share the rest.";
      } catch (problem) {
        note.textContent = problem instanceof TypeError ? OFFLINE : problem.message;
        busy = false;
        return false;
      }
      busy = false;
      return true;
    }
    run();
  },

  tokens(box) {
    const input = el(box, "input");
    input.type = "text";
    input.value = "Ember runs unbelievably small models 🔥";
    input.setAttribute("aria-label", "Text to cut into tokens");
    const pieces = el(box, "div", "pieces"), note = el(box, "p");
    let timer, latest = 0;
    async function run() {
      const mine = ++latest;
      if (!input.value) return;
      try {
        const { tokens } = await look(input.value);
        if (mine !== latest) return;
        pieces.replaceChildren();
        for (const { text, id } of tokens) el(el(pieces, "span", "", text.replaceAll(" ", "␣")), "small", "", id);
        note.textContent = `${[...input.value].length} characters became ${tokens.length} tokens. ␣ is a space, and � is part of a character.`;
      } catch (problem) { note.textContent = problem instanceof TypeError ? OFFLINE : problem.message; }
    }
    input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 350); });
    run();
  },

  map(box) {
    const words = { king: [470, 60], queen: [530, 85], prince: [440, 105], dog: [120, 70], cat: [165, 100], puppy: [90, 115],
      Paris: [160, 225], London: [220, 250], Tokyo: [120, 262], run: [480, 215], walk: [540, 240], jump: [450, 255] };
    const note = document.createElement("p");
    const drawing = svg(box, Object.entries(words).map(([w, [x, y]]) =>
      `<g data-w="${w}" style="cursor:pointer"><circle cx="${x}" cy="${y}" r="7" fill="var(--soft)"/><text x="${x + 13}" y="${y + 5}">${w}</text></g>`).join("") + '<g id="near"></g>', 300);
    box.append(note);
    const pick = word => {
      const [x, y] = words[word];
      const near = Object.entries(words).filter(([w]) => w !== word)
        .sort(([, a], [, b]) => Math.hypot(a[0] - x, a[1] - y) - Math.hypot(b[0] - x, b[1] - y)).slice(0, 2);
      drawing.querySelector("#near").innerHTML = near.map(([, p]) => `<path d="M${x} ${y}L${p[0]} ${p[1]}" stroke="var(--accent)" stroke-width="2"/>`).join("");
      drawing.querySelectorAll("circle").forEach(c => c.setAttribute("fill", c.parentNode.dataset.w === word ? "var(--accent)" : "var(--soft)"));
      note.textContent = `Nearest to "${word}": ${near.map(([w]) => w).join(" and ")}. Click another word.`;
    };
    drawing.addEventListener("click", event => { const g = event.target.closest("[data-w]"); if (g) pick(g.dataset.w); });
    pick("king");
  },

  dot(box) {
    const drawing = svg(box, "", 250), note = document.createElement("p");
    const angle = slider(box, "Turn the arrow", [0, 180, 5, 40], () => draw(), v => `${v}°`);
    box.append(note);
    const arrow = (a, colour, name) => {
      const x = 340 + Math.cos(a) * 150, y = 200 - Math.sin(a) * 150;
      return `<path d="M340 200L${x} ${y}" stroke="${colour}" stroke-width="4" stroke-linecap="round"/><circle cx="${x}" cy="${y}" r="7" fill="${colour}"/><text x="${x + (x < 340 ? -24 : 14)}" y="${y - 8}">${name}</text>`;
    };
    function draw() {
      const a = angle() * Math.PI / 180, b = [2 * Math.cos(a), 2 * Math.sin(a)].map(v => Math.round(v * 10) / 10);
      drawing.innerHTML = arrow(0, "var(--soft)", "A") + arrow(a, "var(--accent)", "B");
      const result = 2 * b[0];
      note.innerHTML = "";
      el(note, "span", "big", `A · B = 2 × ${b[0]} + 0 × ${b[1]} = ${result.toFixed(1)}`);
      el(note, "div", "", result > 2.5 ? "Very alike." : result > 0.5 ? "Somewhat alike." : result > -0.5 ? "Nothing to do with each other." : "Opposites.");
    }
    draw();
  },

  attention(box) {
    const words = ["The", "dog", "ignored", "the", "bone", "because", "it", "was", "tired"];
    const looks = { 0: [1], 1: [.3, .7], 2: [.05, .75, .2], 3: [.1, .1, .4, .4], 4: [.03, .12, .5, .15, .2],
      5: [.02, .2, .45, .03, .2, .1], 6: [.03, .62, .08, .02, .15, .04, .06], 7: [.02, .3, .05, .02, .05, .1, .36, .1],
      8: [.02, .42, .05, .01, .04, .06, .28, .08, .04] };
    const row = el(box, "div", "words"), note = el(box, "p");
    note.style.textAlign = "center";
    const buttons = words.map((word, i) => button(row, word, () => pick(i)));
    function pick(i) {
      buttons.forEach((b, j) => {
        b.style.setProperty("--heat", `${(looks[i][j] || 0) * 85}%`);
        b.setAttribute("aria-pressed", i === j);
        b.style.opacity = j > i ? .4 : 1;
      });
      const best = looks[i].indexOf(Math.max(...looks[i]));
      note.textContent = i === 0 ? "The first word can only look at itself."
        : `"${words[i]}" looks most at "${words[best]}" (${percent(looks[i][best])}).` + (i < 8 ? " Words after it are faded: it can't see them." : "");
    }
    pick(6);
  },

  softmax(box) {
    const names = ["dog", "bone", "because"], values = [10, 4, 1], bars = document.createElement("div");
    const scores = names.map((n, i) => slider(box, `Score of "${n}"`, [-3, 5, .5, [3, 1, 0][i]], () => draw()));
    bars.className = "bars";
    box.append(bars);
    const note = el(box, "p");
    function draw() {
      const shares = softmax(scores.map(s => s()));
      bars.replaceChildren();
      shares.forEach((p, i) => {
        const row = el(bars, "div");
        el(row, "span", "", names[i]).style.textAlign = "left";
        el(row, "i").style.width = `${p * 100}%`;
        el(row, "span", "", percent(p));
      });
      note.textContent = "Mix: " + shares.map((p, i) => `${p.toFixed(2)} × ${values[i]}`).join(" + ") + ` = ${shares.reduce((s, p, i) => s + p * values[i], 0).toFixed(2)}`;
    }
    draw();
  },

  layers(box) {
    const guesses = GUESSES;
    const drawing = svg(box, "", 150), said = el(box, "p", "big"), note = el(box, "p"), controls = el(box, "div", "controls");
    let at = 0, timer;
    const show = () => {
      drawing.innerHTML = guesses.map((_, i) => `<rect x="${8 + i * 23}" y="${i <= at ? 30 : 46}" width="18" height="${i <= at ? 88 : 56}" rx="5" fill="${i === at ? "var(--accent)" : i < at ? "var(--soft)" : "var(--line)"}"/>`).join("") +
        `<text x="8" y="142">layer 1</text><text x="672" y="142" text-anchor="end">end</text>`;
      const [token, chance] = guesses[at];
      said.textContent = `The capital of France is ${seen(token.trim() || token)}`;
      note.textContent = `${at === 28 ? "Final answer" : `If it stopped inside layer ${at + 1}`}: ${percent(chance)} sure of its best guess.` +
        (at < 14 ? " Early on, just common words." : at < 25 ? " It leans to filling in a blank, as in a quiz." : at < 28 ? " Paris takes the lead." : " Less sure than before, but Paris stays first.");
    };
    const stop = () => { clearInterval(timer); timer = null; };
    button(controls, "Play", () => {
      if (timer) return stop();
      if (at === 28) at = -1;
      timer = setInterval(() => { at++; show(); if (at >= 28) stop(); }, 380);
    }, "main");
    button(controls, "Back", () => { stop(); at = Math.max(0, at - 1); show(); });
    button(controls, "Next", () => { stop(); at = Math.min(28, at + 1); show(); });
    show();
  },

  temperature(box) {
    const words = ["pizza", "soup", "a salad", "rice", "nothing", "a shoe"], scores = [3.2, 2.6, 2.4, 1.6, .6, -1.5];
    const temperature = slider(box, "Temperature", [.1, 2, .1, .7], () => draw());
    const top = slider(box, "Top-p", [.1, 1, .05, 1], () => draw());
    const bars = el(box, "div", "bars"), controls = el(box, "div", "controls");
    let shares, rows;
    function draw() {
      shares = softmax(scores.map(s => s / temperature()));
      let total = 0;
      shares = shares.map(p => { const keep = total < top() - 1e-9; total += p; return keep ? p : 0; });
      total = shares.reduce((a, b) => a + b);
      shares = shares.map(p => p / total);
      bars.replaceChildren();
      rows = words.map((w, i) => {
        const row = el(bars, "div", shares[i] ? "" : "cut");
        el(row, "span", "", w).style.textAlign = "left";
        el(row, "i").style.width = `${shares[i] * 100}%`;
        el(row, "span", "", shares[i] ? percent(shares[i]) : "cut");
        return row;
      });
    }
    button(controls, "Roll 10 times", () => {
      const picked = Array.from({ length: 10 }, () => {
        let left = Math.random();
        const i = shares.findIndex(p => (left -= p) <= 0);
        return i < 0 ? 0 : i;
      });
      rows.forEach((row, i) => row.classList.toggle("hit", picked.includes(i)));
      note.textContent = `For lunch I had: ${picked.map(i => words[i]).join(", ")}.`;
    }, "main");
    const note = el(box, "p");
    draw();
  },

  cache(box) {
    const words = ["The", "cat", "sat", "on", "the", "warm", "mat", "and", "slept"];
    let count = 1, without = 1, kept = 1;
    const sides = el(box, "div", "two");
    const make = title => {
      const side = el(sides, "div");
      el(side, "b", "", title);
      const said = el(side, "div", "pieces"), note = el(side, "p");
      return { said, note };
    };
    const a = make("Without a cache"), b = make("With a cache"), controls = el(box, "div", "controls");
    const draw = () => {
      for (const [side, all] of [[a, true], [b, false]]) {
        side.said.replaceChildren();
        words.slice(0, count).forEach((w, i) => {
          const piece = el(side.said, "span", "", w), now = all || i === count - 1;
          piece.style.background = now ? "var(--accent)" : "var(--line)";
          if (now) piece.style.color = "var(--on-accent)";
        });
        side.note.textContent = `Tokens worked on so far: ${all ? without : kept}`;
      }
    };
    button(controls, "Write the next word", () => {
      if (count === words.length) return;
      count++; without += count; kept++; draw();
    }, "main");
    button(controls, "Start again", () => { count = without = kept = 1; draw(); });
    el(box, "p", "", "Coloured: worked out in this step. Grey: taken from the cache.");
    draw();
  },

  bits(box) {
    const weights = [-.92, -.61, -.33, -.08, .11, .27, .58, .87];
    const drawing = svg(box, "", 150), note = document.createElement("p");
    const bits = slider(box, "Bits per weight", [1, 8, 1, 2], () => draw(), v => `${v} bits`);
    box.append(note);
    function draw() {
      const steps = 2 ** bits() - 1, x = v => 340 + v * 310, snap = v => Math.round((v + 1) / 2 * steps) / steps * 2 - 1;
      let marks = "", error = 0;
      for (let i = 0; i <= steps; i++) marks += `<path d="M${x(i / steps * 2 - 1)} 98v${steps > 40 ? 8 : 16}" stroke="var(--soft)" stroke-width="${steps > 40 ? .6 : 2}"/>`;
      for (const w of weights) {
        error += Math.abs(w - snap(w)) / weights.length;
        marks += `<path d="M${x(w)} 40L${x(snap(w))} 98" stroke="var(--accent)" stroke-width="1.5"/><circle cx="${x(w)}" cy="34" r="6" fill="var(--accent)"/>`;
      }
      drawing.innerHTML = `<path d="M30 106H650" stroke="var(--line)" stroke-width="2"/>${marks}<text x="30" y="16">true weights</text><text x="30" y="140">values that can be stored</text>`;
      note.textContent = `${2 ** bits()} possible values. On average a weight moves by ${error.toFixed(3)}. The file is ${(16 / bits()).toFixed(bits() % 3 ? 0 : 1).replace(/\.0$/, "")} times smaller than with 16 bits.`;
    }
    draw();
  },

  fit(box) {
    const models = { "0.6B": [.596, 114688], "4B": [4.02, 147456], "9B": [9, 147456], "30B": [30, 200000] };
    let model = "9B", room = 16;
    const choices = el(box, "div", "controls");
    const names = Object.keys(models).map(n => button(choices, n, () => { model = n; draw(); }));
    const macs = [8, 16, 32].map(n => button(choices, `${n} GB Mac`, () => { room = n; draw(); }));
    const bits = slider(box, "Bits per weight", [2, 16, 1, 16], () => draw(), v => `${v} bits`);
    const context = slider(box, "Context", [1024, 65536, 1024, 8192], () => draw(), v => v.toLocaleString("en"));
    const bar = el(box, "div", "total"), note = el(box, "p");
    function draw() {
      names.forEach(b => b.setAttribute("aria-pressed", b.textContent === model));
      macs.forEach(b => b.setAttribute("aria-pressed", b.textContent === `${room} GB Mac`));
      const parts = [models[model][0] * bits() / 8, models[model][1] * context() / 1e9, 4], total = parts.reduce((a, b) => a + b);
      bar.replaceChildren();
      ["var(--accent)", "var(--number)", "var(--soft)"].forEach((colour, i) => {
        const part = el(bar, "i");
        part.style.background = colour;
        part.style.width = `${parts[i] / Math.max(room, total) * 100}%`;
      });
      note.textContent = `Weights ${parts[0].toFixed(1)} GB + cache ${parts[1].toFixed(1)} GB + about 4 GB for the system and apps = ${total.toFixed(1)} GB of ${room}. ${total <= room ? "It fits." : "It does not fit."}`;
    }
    el(box, "p", "", "Rough sums: the cache of the 9B and 30B is a guess, because each model stores it differently.").style.color = "var(--soft)";
    draw();
  },

  speed(box) {
    const size = slider(box, "Model file", [.2, 20, .1, 2.3], () => draw(), v => `${v.toFixed(1)} GB`);
    const cache = slider(box, "Cache filled", [0, 8, .1, .2], () => draw(), v => `${v.toFixed(1)} GB`);
    const speed = slider(box, "Bandwidth", [50, 800, 10, 120], () => draw(), v => `${v} GB/s`);
    const result = el(box, "p", "big"), note = el(box, "p");
    function draw() {
      const limit = speed() / (size() + cache());
      result.textContent = `At most ${limit.toFixed(limit < 10 ? 1 : 0)} tokens per second`;
      note.textContent = `${speed()} ÷ (${size().toFixed(1)} + ${cache().toFixed(1)}). ` +
        (limit < 5 ? "Slower than you read." : limit < 20 ? "About as fast as reading, or a bit faster." : "Faster than anyone reads.") + " The engines on this Mac reached between half and 85% of their limit.";
    }
    draw();
  },

  request(box) {
    const steps = ["Your browser sends the whole conversation to the server", "The server waits for its turn: one model, one reply at a time", "The text is written with marks for who said what, then cut into tokens",
      "Tokens that are in the cache already are skipped", "The rest of the prompt is read: here you wait for the first word", "One token is picked, sent to your browser and shown", "Again and again, until the model picks \"I am done\""];
    const list = el(box, "div", "steps"), controls = el(box, "div", "controls");
    const rows = steps.map((s, i) => el(list, "div", "", `${i + 1}. ${s}`));
    let at = 0;
    const draw = () => rows.forEach((r, i) => r.className = i === at ? "on" : i > at ? "off" : "");
    button(controls, "Next step", () => { at = (at + 1) % steps.length; draw(); }, "main");
    draw();
  },

  batching(box) {
    const lengths = [3, 9, 5, 4, 6, 3], colours = ["#cf3d12", "#1c7fb8", "#2f8f4e", "#a3268f", "#c28a00", "#5b62c9"];
    const controls = el(box, "div", "controls"), grid = el(box, "div", "grid"), note = el(box, "p");
    const kinds = { "One by one": 0, "Fixed groups of 3": 1, "Continuous": 2 };
    const buttons = Object.entries(kinds).map(([n, k]) => button(controls, n, () => draw(k)));
    function draw(kind) {
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === kind));
      const lanes = kind ? [0, 0, 0] : [0], bars = [];
      lengths.forEach((length, i) => {
        if (kind === 1 && i % 3 === 0) lanes.fill(Math.max(...lanes));
        const lane = kind === 1 ? i % 3 : lanes.indexOf(Math.min(...lanes));
        bars.push([lane, lanes[lane], length, i]);
        lanes[lane] += length;
      });
      const end = Math.max(...lanes);
      grid.replaceChildren();
      grid.style.gridTemplateColumns = "repeat(30, 1fr)";
      for (const [lane, start, length, person] of bars) {
        for (let i = 0; i < length; i++) {
          const cell = el(grid, "i");
          cell.style.gridArea = `${lane + 1} / ${start + i + 1}`;
          cell.style.background = colours[person];
        }
      }
      for (let lane = 0; lane < lanes.length; lane++) for (let i = 0; i < end; i++) {
        if (!bars.some(([l, s, n]) => l === lane && i >= s && i < s + n)) el(grid, "i").style.gridArea = `${lane + 1} / ${i + 1}`;
      }
      note.textContent = `Six people are done after ${end} steps.` + (kind === 1 ? " Grey squares are wasted places." : kind === 2 ? " A new person starts as soon as a place is free." : " The last person waits for everyone else.");
    }
    draw(0);
  },
};
for (const box of document.querySelectorAll("[data-visual]")) VISUALS[box.dataset.visual](box);
