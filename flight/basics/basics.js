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
    let model = "9B", room = 16, cacheBits = 16;
    const choices = el(box, "div", "controls");
    const names = Object.keys(models).map(n => button(choices, n, () => { model = n; draw(); }));
    const macs = [8, 16, 32].map(n => button(choices, `${n} GB Mac`, () => { room = n; draw(); }));
    const caches = [16, 8].map(n => button(choices, `${n}-bit cache`, () => { cacheBits = n; draw(); }));
    const bits = slider(box, "Bits per weight", [2, 16, 1, 16], () => draw(), v => `${v} bits`);
    const context = slider(box, "Context", [1024, 65536, 1024, 8192], () => draw(), v => v.toLocaleString("en"));
    const bar = el(box, "div", "total"), note = el(box, "p");
    function draw() {
      names.forEach(b => b.setAttribute("aria-pressed", b.textContent === model));
      macs.forEach(b => b.setAttribute("aria-pressed", b.textContent === `${room} GB Mac`));
      caches.forEach(b => b.setAttribute("aria-pressed", b.textContent === `${cacheBits}-bit cache`));
      // 128 numbers take 256 bytes in 16 bits, and 132 in 8 bits with their step size.
      const perToken = models[model][1] * (cacheBits === 8 ? 132 / 256 : 1);
      const parts = [models[model][0] * bits() / 8, perToken * context() / 1e9, 4], total = parts.reduce((a, b) => a + b);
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
          cell.className = "appear";
          cell.style.animationDelay = `${(start + i) * 130}ms`;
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
// A picture in steps, with buttons to play it or to move through it by hand.
function player(box, last, draw, pause = 900) {
  const controls = el(box, "div", "controls");
  let at = 0, timer = null;
  const go = step => { at = Math.max(0, Math.min(last, step)); draw(at); };
  const stop = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button(controls, "Play", () => {
    if (timer) return stop();
    if (at === last) go(0);
    play.textContent = "Pause";
    timer = setInterval(() => { go(at + 1); if (at === last) stop(); }, pause);
  }, "main");
  button(controls, "Back", () => { stop(); go(at - 1); });
  button(controls, "Next", () => { stop(); go(at + 1); });
  draw(0);
}
const boxed = (x, y, w, h, text, on, extra = "") =>
  `<g class="fade" ${extra}><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${on ? "var(--accent)" : "var(--raised)"}" stroke="${on ? "var(--accent)" : "var(--line)"}"/>` +
  `<text x="${x + w / 2}" y="${y + h / 2 + 5}" text-anchor="middle" ${on ? 'style="fill:var(--on-accent)"' : ""}>${text}</text></g>`;

Object.assign(VISUALS, {
  loop(box) {
    const words = ["The", "sun", "is", "very", "bright", "today"];
    const drawing = svg(box, "", 210), note = el(box, "p");
    const stages = ["The text so far goes in.", "The model multiplies its way through all the weights.", "Out comes a chance for every token.", "One is picked and glued to the end. Then it starts again."];
    player(box, 15, at => {
      const stage = at % 4, count = 2 + Math.floor((at + 1) / 4);
      drawing.innerHTML = [["Text", 10], ["Model", 185], ["Chances", 360], ["Pick one", 535]]
        .map(([name, x], i) => boxed(x, 70, 130, 54, name, i === stage)).join("") +
        [140, 315, 490].map(x => `<path d="M${x + 6} 97h30m-8 -6l8 6l-8 6" stroke="var(--soft)" stroke-width="2" fill="none"/>`).join("") +
        `<path d="M600 130v28H75v-26m-6 8l6 -8l6 8" stroke="var(--soft)" stroke-width="2" fill="none"/>` +
        words.slice(0, count).map((w, i) => boxed(10 + i * 92, 10, 84, 34, w, stage === 3 && i === count - 1)).join("") +
        `<text x="340" y="190" text-anchor="middle">once around = one token</text>`;
      note.textContent = stages[stage];
    });
  },

  matrix(box) {
    const table = [[2, 0, 1], [0, 3, 0], [1, 1, 1]], vector = [4, 1, 2];
    const drawing = svg(box, "", 200), note = el(box, "p");
    player(box, 3, at => {
      const cell = (x, y, v, on) => boxed(x, y, 46, 40, v, on);
      drawing.innerHTML = table.map((row, r) => row.map((v, c) => cell(60 + c * 52, 30 + r * 48, v, r === at)).join("")).join("") +
        '<text x="240" y="104" class="big">×</text>' + vector.map((v, r) => cell(275, 30 + r * 48, v, at < 3)).join("") +
        '<text x="352" y="104" class="big">=</text>' + table.map((row, r) => cell(395, 30 + r * 48, r <= at ? row.reduce((s, v, c) => s + v * vector[c], 0) : "?", r === at)).join("") +
        '<text x="60" y="192">weights</text><text x="275" y="192">vector in</text><text x="395" y="192">vector out</text>';
      note.textContent = at < 3 ? `Row ${at + 1}: ${table[at].map((v, c) => `${v}×${vector[c]}`).join(" + ")} = ${table[at].reduce((s, v, c) => s + v * vector[c], 0)}`
        : "Three numbers went in, and three new ones came out. The model does this with tables of a thousand rows and more.";
    }, 1500);
  },

  qkv(box) {
    const words = ["dog", "bone", "it"], scores = [3, 1, .5], shares = softmax(scores), xs = [70, 270, 470];
    const colours = ["#cf3d12", "#1c7fb8", "#2f8f4e"];
    const drawing = svg(box, "", 300), note = el(box, "p");
    const says = ["Three words. We follow \"it\", which wants to know what it stands for.", "Every word holds up a key, its label. \"it\" also makes a query, its question.",
      "The query is compared with each key by a dot product. A better match gives a higher score.", "Softmax turns the scores into shares. Thicker line, larger share.",
      "The values flow to \"it\" in those shares. Now \"it\" is mostly about the dog."];
    player(box, 4, at => {
      drawing.innerHTML = words.map((w, i) => {
        const x = xs[i];
        const line = at >= 2 ? `<path id="flow${i}" d="M${x + 70} 92C${x + 70} 170 340 150 340 ${215}" fill="none" stroke="${colours[i]}" opacity=".75" stroke-width="${at >= 3 ? 2 + shares[i] * 20 : 2}"/>` : "";
        const dots = at === 4 ? [0, .5, 1].map(d => `<circle r="${4 + shares[i] * 9}" fill="${colours[i]}"><animateMotion dur="1.5s" begin="${d * .5}s" repeatCount="indefinite" path="M${x + 70} 92C${x + 70} 170 340 150 340 215"/></circle>`).join("") : "";
        return line + dots + boxed(x, 10, 140, 38, w, i === 2) +
          (at >= 1 ? boxed(x, 56, 140, 32, ["key: an animal", "key: a thing", "key: a pointer"][i], false) : "") +
          (at >= 2 ? `<text x="${x + 98}" y="112" font-weight="600">${at >= 3 ? percent(shares[i]) : `score ${scores[i]}`}</text>` : "");
      }).join("") + (at >= 1 ? boxed(200, 215, 280, 38, at === 4 ? "it, now with a lot of dog" : "query: which thing gets tired?", at === 4) : "") +
        (at === 4 ? shares.map((p, i) => `<rect x="${200 + 280 * shares.slice(0, i).reduce((a, b) => a + b, 0)}" y="262" width="${280 * p}" height="14" fill="${colours[i]}"/>`).join("") : "");
      note.textContent = says[at];
    }, 2300);
  },

  path(box) {
    const words = ["The", "capital", "of", "France", "is"], drawing = svg(box, "", 290), note = el(box, "p");
    // Made-up vectors: eight numbers for each word, changed a little by each step.
    const value = (w, n, step) => { let v = Math.sin(w * 7.3 + n * 2.1); for (let s = 1; s <= step; s++) v += .55 * Math.sin(w * 1.7 + n * (s + 1.3) + s * 2.9); return Math.max(-1, Math.min(1, v / 1.5)); };
    player(box, 6, at => {
      const attention = at % 2 === 1, layer = Math.ceil(at / 2);
      drawing.innerHTML = words.map((w, i) => {
        const x = 30 + i * 130;
        return boxed(x, 10, 100, 32, w, i === 4) + Array.from({ length: 8 }, (_, n) => {
          const v = value(i, n, at);
          return `<rect x="${x}" y="${60 + n * 18}" width="100" height="15" rx="3" fill="${v > 0 ? "var(--accent)" : "var(--number)"}" opacity="${(.12 + Math.abs(v) * .88).toFixed(2)}"/>`;
        }).join("") + (attention && i < 4 ? `<path class="flow" d="M${x + 50} 212C${x + 50} ${262 - i * 8} 600 ${262 - i * 8} 600 214" fill="none" stroke="var(--accent)" stroke-width="2.5"/>` : "") +
          (at && !attention ? `<path class="flow" d="M${x + 30} 214v26h40v-24" fill="none" stroke="var(--number)" stroke-width="2.5"/>` : "");
      }).join("") + `<text x="30" y="280">${at ? `Layer ${layer}: ${attention ? "attention" : "feed-forward"}` : "Before the first layer"}</text>`;
      note.textContent = !at ? "Each column is one word's vector. Colour and strength show the numbers, which are made up here."
        : attention ? "Attention: earlier words send information to later ones. Only the lines to the last word are drawn." : "Feed-forward: every word works on its own vector. No lines between words.";
    }, 1500);
  },

  fill(box) {
    const grid = el(box, "div", "grid filling"), bar = el(box, "div", "total"), note = el(box, "p");
    grid.style.gridTemplateColumns = "repeat(32, 1fr)";
    const cells = Array.from({ length: 128 }, () => el(grid, "i"));
    const cache = el(bar, "i");
    cache.style.background = "var(--accent)";
    const says = tokens => tokens < 1500 ? "A few pages of text." : tokens < 3252 ? "Growing with every token." : tokens < 8192 ? "The cache is now larger than the 4-bit model (0.37 GB)." : "Full. The engine must now stop or forget something.";
    const tokens = slider(box, "Tokens in the chat", [0, 8192, 64, 0], () => draw(), v => v.toLocaleString("en"));
    const input = box.querySelector("input");
    let timer = null;
    const controls = el(box, "div", "controls");
    button(controls, "Fill it", () => {
      clearInterval(timer);
      input.value = 0;
      timer = setInterval(() => {
        input.value = Number(input.value) + 64;
        input.dispatchEvent(new Event("input"));
        if (Number(input.value) >= 8192) clearInterval(timer);
      }, 50);
    }, "main");
    button(controls, "Stop", () => clearInterval(timer));
    function draw() {
      cells.forEach((c, i) => c.classList.toggle("now", (i + 1) * 64 <= tokens()));
      cache.style.width = `${tokens() / 81.92}%`;
      note.textContent = `${(tokens() * 114688 / 1e9).toFixed(2)} GB of keys and values. ${says(tokens())} Each square is 64 tokens.`;
    }
    draw();
  },

  grow(box) {
    const STEP = 256, LIMIT = 8192, gigabytes = tokens => (tokens * 114688 / 1e9).toFixed(2);
    const row = title => {
      const name = el(box, "p"), grid = el(box, "div", "grid filling");
      el(name, "b", "", title);
      const size = el(name, "span");
      grid.style.gridTemplateColumns = "repeat(16, 1fr)";
      return { size, cells: Array.from({ length: LIMIT / STEP }, () => el(grid, "i")) };
    };
    const rows = [[row("All at once"), () => LIMIT], [row("As it fills, like Ember"), used => Math.max(STEP, Math.ceil(used / STEP) * STEP)]];
    el(box, "p", "", "Each square is room for 256 tokens. Filled: in use. Outlined: taken, but empty. Faint: still free for other programs.").style.color = "var(--soft)";
    const tokens = slider(box, "Tokens in the chat", [0, LIMIT, 32, 0], () => draw(), v => v.toLocaleString("en"));
    const input = box.querySelector("input"), controls = el(box, "div", "controls"), note = el(box, "p");
    let timer = null;
    button(controls, "Write a chat", () => {
      clearInterval(timer);
      input.value = 0;
      timer = setInterval(() => {
        input.value = Number(input.value) + 32;
        input.dispatchEvent(new Event("input"));
        if (Number(input.value) >= 3000) clearInterval(timer);
      }, 60);
    }, "main");
    button(controls, "Stop", () => clearInterval(timer));
    function draw() {
      const used = tokens();
      for (const [{ size, cells }, room] of rows) {
        const taken = room(used);
        size.textContent = `: ${gigabytes(taken)} GB taken`;
        cells.forEach((cell, i) => {
          const full = Math.min(1, Math.max(0, used / STEP - i)) * 100;
          cell.className = i * STEP < taken ? "taken" : "free";
          cell.style.background = `linear-gradient(90deg, var(--accent) ${full}%, transparent ${full}%)`;
        });
      }
      note.textContent = `The chat itself needs ${gigabytes(used)} GB. ` + (used === LIMIT ? "It is full, so now both ways take the same."
        : `Taking room as it fills saves ${gigabytes(LIMIT - rows[1][1](used))} GB so far.`);
    }
    draw();
  },

  phases(box) {
    const prompt = "Tell me a short story about a very small dragon".split(" "), reply = ["Once,", "a", "dragon", "lived", "in", "a", "teacup"];
    const pieces = el(box, "div", "pieces"), note = el(box, "p");
    player(box, reply.length + 1, at => {
      pieces.replaceChildren();
      prompt.forEach(w => el(pieces, "span", at === 1 ? "lit" : at ? "" : "wait", w));
      reply.slice(0, Math.max(0, at - 1)).forEach((w, i) => el(pieces, "span", i === at - 2 ? "lit" : "mine", w));
      note.textContent = !at ? "The prompt has arrived. Nothing has been read yet." : at === 1 ? "Reading: all ten tokens in one go. The weights are carried once."
        : at === 2 ? "The first token of the reply comes straight out of that reading." : `Writing: token ${at - 1}. The weights are carried once more, for this token alone. That is ${at - 1} times so far.`;
    }, 800);
  },

  picture(box) {
    const canvas = el(box, "canvas");
    canvas.width = 640; canvas.height = 220;
    canvas.style.cssText = "width:100%;border-radius:8px;display:block";
    const pen = canvas.getContext("2d", { willReadFrequently: true });
    const sky = pen.createLinearGradient(0, 0, 0, 220);
    [[0, "#1b2a5c"], [.45, "#b5507a"], [.75, "#f7a34b"], [1, "#fbe3a0"]].forEach(([at, c]) => sky.addColorStop(at, c));
    pen.fillStyle = sky; pen.fillRect(0, 0, 640, 220);
    const sun = pen.createRadialGradient(450, 130, 8, 450, 130, 100);
    sun.addColorStop(0, "#fffbe0"); sun.addColorStop(.3, "rgba(255,220,130,.8)"); sun.addColorStop(1, "rgba(255,180,90,0)");
    pen.fillStyle = sun; pen.fillRect(0, 0, 640, 220);
    ["#5b3a66", "#33244a"].forEach((c, k) => {
      pen.fillStyle = c; pen.beginPath(); pen.moveTo(0, 220);
      for (let x = 0; x <= 640; x += 4) pen.lineTo(x, 165 + k * 22 - 22 * Math.sin(x / (70 - k * 20) + k * 2) - 8 * Math.sin(x / 19));
      pen.lineTo(640, 220); pen.fill();
    });
    const original = pen.getImageData(0, 0, 640, 220);
    const bits = slider(box, "Bits per number", [1, 8, 1, 8], () => draw(), v => `${v} bits`), note = el(box, "p");
    function draw() {
      const copy = pen.createImageData(640, 220), steps = 2 ** bits() - 1;
      original.data.forEach((v, i) => { copy.data[i] = i % 4 === 3 ? 255 : Math.round(v / 255 * steps) / steps * 255; });
      pen.putImageData(copy, 0, 0);
      note.textContent = `${2 ** bits()} levels for each colour, ${Math.round(640 * 220 * 3 * bits() / 8 / 1000)} KB. ` +
        (bits() > 5 ? "You can't see a difference." : bits() > 3 ? "Look at the sky: small steps appear, but the picture is all there." : bits() > 1 ? "Clearly worse, yet you still know what it is." : "Too few. The meaning starts to go.");
    }
    draw();
  },

  rope(box) {
    const words = ["dog", "bites", "man"], drawing = svg(box, "", 170), note = document.createElement("p");
    const shift = slider(box, "Words before these", [0, 12, 1, 0], () => draw());
    box.append(note);
    function draw() {
      drawing.innerHTML = words.map((w, i) => {
        const x = 130 + i * 210, a = (shift() + i) * Math.PI / 6 - Math.PI / 2;
        return `<circle cx="${x}" cy="70" r="52" fill="var(--raised)" stroke="var(--line)" stroke-width="2"/>` +
          `<path d="M${x} 70L${x + 42 * Math.cos(a)} ${70 + 42 * Math.sin(a)}" stroke="var(--accent)" stroke-width="5" stroke-linecap="round"/>` +
          `<text x="${x}" y="148" text-anchor="middle">${w}, place ${shift() + i + 1}</text>`;
      }).join("");
      note.textContent = "Every hand turns by one hour for each place. Move the slider: all the hands turn, but the angle between two neighbours stays the same. So attention can feel how far apart two words are, wherever they stand.";
    }
    draw();
  },

  ahead(box) {
    const text = ["the", "red", "balloon", "flew", "over"], reply = ["The", "story:", "the", "red", "balloon", "flew", "away"];
    // Each step: how many tokens are certain, which guesses are shown, and whether they were checked.
    const steps = [[2, 0, "The prompt contains \"the red balloon flew over\". The model has written two tokens."],
      [3, 0, "It writes \"the\". That word was in the prompt, so perhaps the same words follow again."],
      [3, 4, "Copy the next four words from the prompt as a guess. This costs almost nothing."],
      [6, -1, "Check all four in one pass, like reading a prompt. Three are right. The fourth, \"over\", is wrong."],
      [7, 0, "Keep the right ones. The same pass also gives the correct next token, \"away\". Four tokens for the price of one."]];
    const pieces = el(box, "div", "pieces"), note = el(box, "p");
    player(box, 4, at => {
      const [sure, guesses, says] = steps[at];
      pieces.replaceChildren();
      reply.slice(0, sure).forEach((w, i) => el(pieces, "span", at === 3 && i > 2 || at === 4 && i === 6 ? "lit" : "", w));
      if (guesses > 0) text.slice(1).forEach(w => el(pieces, "span", "wait", `${w}?`));
      if (guesses < 0) el(pieces, "span", "wrong", "over");
      note.textContent = says;
    }, 2600);
  },

  carry(box) {
    const choices = el(box, "div", "controls"), drawing = svg(box, "", 170), note = el(box, "p");
    const kinds = ["Writing one token", "Reading 512 tokens"];
    const buttons = kinds.map((k, i) => button(choices, k, () => draw(i)));
    function draw(kind) {
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === kind));
      drawing.innerHTML = boxed(10, 50, 150, 70, "Memory", false) + boxed(500, 50, 170, 70, "GPU", !!kind) +
        '<path d="M170 85H490" stroke="var(--line)" stroke-width="16" stroke-linecap="round"/>' +
        Array.from({ length: 8 }, (_, i) => `<circle r="6" cy="85" fill="var(--accent)"><animate attributeName="cx" from="172" to="490" dur="2.4s" begin="${-i * .3}s" repeatCount="indefinite"/></circle>`).join("") +
        `<text x="330" y="60" text-anchor="middle">weights, 120 GB per second</text><text x="585" y="142" text-anchor="middle">${kind ? "busy all the time" : "mostly waiting"}</text>` +
        Array.from({ length: 16 }, (_, i) => `<rect x="${505 + i * 10}" y="28" width="7" height="14" rx="2" fill="${kind || i < 2 ? "var(--accent)" : "var(--line)"}"/>`).join("");
      note.textContent = kind ? "Each weight that arrives is used 512 times, once for each token. The arithmetic is now what takes the time."
        : "Each weight is used once and thrown away. The GPU has finished before the next ones arrive.";
    }
    draw(0);
  },
});
for (const box of document.querySelectorAll("[data-visual]")) VISUALS[box.dataset.visual](box);
