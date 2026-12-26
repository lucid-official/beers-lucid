"use strict";
const $ = (q, root = document) => root.querySelector(q);
const $$ = (q, root = document) => [...root.querySelectorAll(q)];
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const url = id => `/api/images/${id}`;

const NOTES = { "Beers-base": "Base", "Beers-CPT": "CPT", "Beers-SFT": "SFT" };
const DEFAULTS = {
  ask: { checkpoint: "Beers-SFT" },
  generate: { checkpoint: "Beers-SFT", steps: 75, cfg: 4, shift: 3 },
  complete: { checkpoint: "Beers-base", steps: 75, cfg: 1.5, shift: 3 },
  edit: { checkpoint: "Beers-SFT", steps: 75, cfg: 3, shift: 6, image_cfg: 1.25 },
};
const images = {};   // tab -> {image, width, height}
const busy = {};     // tab -> job id
let session = JSON.parse(localStorage.getItem("beers-edit") || "null") || { image: null, history: [] };

async function api(path, body) {
  const options = body === undefined ? {} : body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let answer;
  try { answer = await fetch(path, options); } catch { throw new Error("서버에 연결할 수 없습니다. 서버가 켜져 있는지 확인해 주세요."); }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? `설정값을 확인해 주세요: ${d.map(e => e.loc.at(-1)).join(", ")}` : `요청이 실패했습니다 (${answer.status}).`);
  }
  return data;
}

/* Settings shared by the tabs */
function range(name, text, min, max, step, value) {
  return `<label class="range">${text} <output></output><input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
}
for (const [tab, d] of Object.entries(DEFAULTS)) {
  const box = $(`#${tab} .settings`), draws = "steps" in d;
  const checkpoint = `<label>체크포인트<select name="checkpoint">${Object.entries(NOTES).map(([k, v]) => `<option value="${k}" ${k === d.checkpoint ? "selected" : ""}>${v}</option>`).join("")}</select></label>`;
  const size = `<label>크기<select name="size"><option value="256">256px</option><option value="384">384px</option><option value="512" selected>512px</option><option value="768">768px</option><option value="1024">1024px</option></select></label>`;
  const seed = `<label>시드<span class="seed"><input type="number" name="seed" value="42" min="0" max="2147483647"><button type="button" class="dice" aria-label="새 시드">새로</button></span></label>`;
  const more = draws
    ? range("steps", "스텝 수", 10, 150, 5, d.steps) + range("cfg", "설명을 따르는 정도 (cfg)", 1, 12, 0.5, d.cfg)
      + `<p class="note">색이 지나치게 진하거나 그림이 깨지면 이 값을 낮추세요.${tab === "edit" ? " 6 정도로 높이면 복잡한 배경이 사라질 수 있습니다. 작은 글자를 지키려면 크기를 1024px로 올리세요." : ""}</p>`
      + (d.image_cfg ? range("image_cfg", "원본을 지키는 정도 (image cfg)", 1, 3, 0.05, d.image_cfg) : "")
      + range("shift", "구도에 쓰는 비중 (shift)", 1, 10, 0.5, d.shift)
    : range("temperature", "답변의 다양성 (temperature)", 0, 1.5, 0.1, 0.7) + range("max_new_tokens", "최대 길이 (토큰)", 64, 2048, 64, 512);
  box.innerHTML = `<div>${checkpoint}${draws ? size : seed}</div><details><summary>세부 설정</summary><div>${more}${draws ? seed : ""}</div></details>`;
}
$$(".range").forEach(label => {
  const input = $("input", label), show = () => { $("output", label).textContent = input.name === "ratio" ? `${Math.round(input.value * 100)}%` : input.value; };
  input.addEventListener("input", show); show();
});
$$(".dice").forEach(b => b.addEventListener("click", () => {
  const input = b.previousElementSibling;
  input.value = Math.floor(Math.random() * 2147483647);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}));

function values(form) {
  const out = {};
  for (const e of form.elements) {
    if (!e.name || (e.type === "radio" && !e.checked)) continue;
    out[e.name] = e.type === "checkbox" ? e.checked : ["range", "number"].includes(e.type) || ["size", "cell"].includes(e.name) ? Number(e.value) : e.value;
  }
  return out;
}

/* Canvas */
function frame(canvas, width, height, size) {
  const k = size ? size / Math.sqrt(width * height) : 1;
  canvas.style.setProperty("--ratio", width / height);
  canvas.style.setProperty("--cols", Math.max(2, Math.round(width * k / 16)));
  canvas.style.setProperty("--rows", Math.max(2, Math.round(height * k / 16)));
}
function show(canvas, src, alt) {
  $(".empty", canvas)?.remove();
  let img = $("img", canvas);
  if (!src) { img?.remove(); return; }
  if (!img) { img = make("img"); canvas.append(img); }
  img.src = src; img.alt = alt;
}
function results(tab, id, info) {
  const box = $(`#${tab} .result`);
  box.replaceChildren(make("span", { textContent: info }), make("a", { href: `${url(id)}?download=true`, textContent: "이미지 저장" }));
  if (tab !== "edit") {
    const next = make("button", { type: "button", textContent: "이 이미지 편집하기" });
    next.onclick = () => { startSession(id); open("edit"); };
    box.append(next);
  }
}

/* Uploads */
function setImage(tab, data) {
  images[tab] = data;
  const drop = $(`#${tab} .drop`);
  $("span", drop).hidden = !!data;
  $("img", drop)?.remove();
  if (data) drop.prepend(make("img", { src: url(data.image), alt: "올린 이미지" }));
}
$$(".drop").forEach(drop => {
  const tab = drop.closest(".work").id, input = make("input", { type: "file", accept: "image/*", ariaLabel: "이미지 올리기" });
  drop.append(make("span", { textContent: "이미지를 끌어다 놓거나 눌러서 고르세요" }), input);
  const take = async file => {
    if (!file) return;
    try {
      const data = await api("/api/images", (() => { const f = new FormData(); f.append("file", file); return f; })());
      if (tab === "edit") startSession(data.image); else setImage(tab, data);
      if (tab === "complete") { $("#complete .result").replaceChildren(); show($("[data-view=result]"), null); preview(); }
      fail(tab, null);
    } catch (e) { fail(tab, e.message); }
    input.value = "";
  };
  input.onchange = () => take(input.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files[0]); };
});

/* Mask preview */
const maskOf = v => ({ image: images.complete.image, size: v.size, mode: v.mode, ratio: v.ratio, cell: v.cell, mask_seed: v.mask_seed });
let maskTimer, maskCall = 0;
function preview() {
  if (!images.complete) return;
  clearTimeout(maskTimer);
  maskTimer = setTimeout(async () => {
    const call = ++maskCall, v = values($("#complete form")), { image, width, height } = images.complete;
    $$("#complete .canvas").forEach(c => frame(c, width, height, v.size));
    show($("[data-view=original]"), url(image), "원본");
    try {
      const data = await api("/api/mask", maskOf(v));
      if (call === maskCall) { show($("[data-view=masked]"), data.preview, "가린 이미지"); fail("complete", null); }
    } catch (e) { fail("complete", e.message); }
  }, 120);
}
$("#complete form").addEventListener("input", e => {
  if (["mode", "ratio", "cell", "mask_seed", "size"].includes(e.target.name)) preview();
  $("#complete [name=cell]").disabled = $("#complete [name=mode]:checked").value !== "random";
});

/* Editing session */
function startSession(id) { session = { image: id, history: [] }; saveSession(); }
function saveSession() { localStorage.setItem("beers-edit", JSON.stringify(session)); drawSession(); }
function drawSession(at = session.history.length) {
  const canvas = $("#edit .canvas"), list = $("#edit .thread ol");
  setImage("edit", session.image ? { image: session.image } : null);
  $("#edit .drop").hidden = session.history.length > 0;
  $("#edit .thread").hidden = !session.image;
  $("#undo").disabled = !session.history.length || !!busy.edit;
  $("#reset").disabled = !!busy.edit;
  const steps = session.image ? [{ result: session.image, instruction: "원본" }, ...session.history] : [];
  list.replaceChildren(...steps.map((s, i) => {
    const b = make("button", { type: "button", title: s.instruction }, make("img", { src: url(s.result), alt: "" }), make("span", { textContent: s.instruction }));
    b.setAttribute("aria-current", i === at);
    b.onclick = () => drawSession(i);
    return make("li", {}, b);
  }));
  $("#edit .result").replaceChildren();
  if (!steps.length) { canvas.replaceChildren(make("p", { className: "empty", textContent: "이미지를 올리고 바꿀 내용을 적으세요. 이어서 적으면 결과를 계속 고칩니다." })); return; }
  const src = url(steps[at].result);
  show(canvas, src, steps[at].instruction);
  const img = $("img", canvas), fit = () => { if (img.naturalWidth) frame(canvas, img.naturalWidth, img.naturalHeight); };
  img.onload = fit; fit();
  if (at > 0) results("edit", steps[at].result, `${at}번째 편집`);
  $("#edit [name=instruction]").placeholder = session.history.length ? "이어서 바꿀 내용을 적으세요" : "하늘을 노을로 바꿔 줘";
}
$("#undo").onclick = () => { session.history.pop(); saveSession(); };
$("#reset").onclick = () => { session = { image: null, history: [] }; saveSession(); };

/* Jobs */
function fail(tab, message) {
  const box = $(`#${tab} .progress`);
  if (message) { box.hidden = false; box.replaceChildren(make("p", { className: "error", role: "alert", textContent: message })); }
  else if ($(".error", box)) box.hidden = true;
}
function setBusy(tab, job) {
  busy[tab] = job;
  $(`#${tab} .primary`).disabled = !!job;
  $(`#${tab} .stop`).hidden = !job;
  $(`#${tab} .stop`).disabled = false;
  if (tab === "edit") { $("#undo").disabled = !!job || !session.history.length; $("#reset").disabled = !!job; $("#edit .drop input").disabled = !!job; }
}
function follow(tab, job, on) {
  const box = $(`#${tab} .progress`), text = make("span"), fill = make("i"), glass = make("div", { className: "glass" }, fill);
  box.hidden = false; box.replaceChildren(text, glass);
  glass.hidden = tab === "ask";
  setBusy(tab, job);
  let began = 0;
  const source = new EventSource(`/api/jobs/${job}/events`);
  const end = () => { source.close(); setBusy(tab, null); refresh(); };
  source.onmessage = message => {
    const e = JSON.parse(message.data);
    if (e.type === "queued") text.textContent = e.ahead ? `앞에 ${e.ahead}개가 있습니다. 차례를 기다리는 중` : "시작하는 중";
    if (e.type === "loading") text.textContent = `${e.checkpoint}를 메모리에 올리는 중`;
    if (e.type === "running") { text.textContent = tab === "ask" ? "답하는 중" : "입력을 읽는 중"; refresh(); }
    if (e.type === "step") {
      began ||= Date.now();
      const rate = (Date.now() - began) / Math.max(1, e.done - 1);
      fill.style.width = `${100 * e.done / e.total}%`;
      text.textContent = `${e.done} / ${e.total} 스텝` + (e.done > 2 && e.done < e.total ? `, 약 ${Math.ceil(rate * (e.total - e.done) / 1000)}초 남음` : "");
    }
    if (e.type === "done") { box.hidden = true; end(); }
    if (e.type === "cancelled") { end(); text.textContent = "중단했습니다"; glass.hidden = true; }
    if (e.type === "failed") { end(); fail(tab, `작업이 실패했습니다. ${e.message}`); }
    on[e.type]?.(e);
  };
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) { end(); fail(tab, "작업 상태를 더 받을 수 없습니다. 서버가 다시 시작됐을 수 있으니 한 번 더 시도해 주세요."); }
    else text.textContent = "연결이 끊겨 다시 연결하는 중";
  };
}
$$(".stop").forEach(b => b.onclick = async () => {
  const tab = b.closest(".work").id;
  b.disabled = true;
  try { await api(`/api/jobs/${busy[tab]}/cancel`, {}); } catch (e) { fail(tab, e.message); }
});

const run = {
  async ask(v) {
    const { job } = await api("/api/ask", { ...v, image: images.ask.image });
    const box = $("#ask .answer"); box.textContent = "";
    follow("ask", job, { text: e => { box.textContent += e.text; }, done: () => { box.textContent = box.textContent.trim() || "(빈 답변)"; } });
  },
  async generate(v) {
    const { job } = await api("/api/generate", v), canvas = $("#generate .canvas"), [a, b] = v.aspect.split(":").map(Number);
    show(canvas, null); frame(canvas, a, b, v.size); $("#generate .result").replaceChildren();
    follow("generate", job, {
      preview: e => show(canvas, e.image, "그리는 중"),
      done: e => { frame(canvas, e.width, e.height); show(canvas, url(e.image), v.prompt); results("generate", e.image, `${e.width}×${e.height}, 시드 ${v.seed}, ${e.seconds}초`); },
    });
  },
  async complete(v) {
    const { mode, ratio, cell, mask_seed, ...rest } = v;
    const { job } = await api("/api/complete", { ...rest, masking: maskOf(v) });
    const canvas = $("[data-view=result]");
    show(canvas, null); $("#complete .result").replaceChildren();
    follow("complete", job, {
      preview: e => show(canvas, e.image, "채우는 중"),
      done: e => { show($("[data-view=original]"), url(e.original), "원본"); show($("[data-view=masked]"), url(e.masked), "가린 이미지"); show(canvas, url(e.image), v.caption); results("complete", e.image, `${e.width}×${e.height}, 시드 ${v.seed}, ${e.seconds}초`); },
    });
  },
  async edit(v) {
    const { job } = await api("/api/edit", { ...v, image: session.image, history: session.history }), canvas = $("#edit .canvas");
    follow("edit", job, {
      preview: e => show(canvas, e.image, "편집하는 중"),
      done: e => { session.history.push({ instruction: v.instruction, result: e.image }); $("#edit [name=instruction]").value = ""; saveSession(); },
      cancelled: () => drawSession(), failed: () => drawSession(),
    });
  },
};
$$("form").forEach(form => form.addEventListener("submit", async e => {
  e.preventDefault();
  const tab = form.closest(".work").id;
  if (busy[tab]) return;
  if (tab !== "generate" && !images[tab]) return fail(tab, "먼저 이미지를 올려 주세요.");
  $(".primary", form).disabled = true;
  try { await run[tab](values(form)); } catch (error) { $(".primary", form).disabled = false; fail(tab, error.message); }
}));

/* Tabs and server state */
function open(tab) {
  $$(".work").forEach(w => { w.hidden = w.id !== tab; });
  $$("nav button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === tab));
  history.replaceState(null, "", `#/${tab}`)  /* not an element id, which would scroll */;
}
$$("nav button").forEach(b => b.onclick = () => open(b.dataset.tab));
let first = true;
async function refresh() {
  try {
    const s = await api("/api/state");
    $$("[name=checkpoint]").forEach(select => {
      [...select.options].forEach(o => { o.disabled = !s.available.includes(o.value); o.textContent = NOTES[o.value] + (o.disabled ? " (내려받지 않음)" : ""); });
      if (first && select.selectedOptions[0]?.disabled) select.value = ["Beers-SFT", "Beers-CPT", "Beers-base"].find(n => s.available.includes(n)) || select.value;
    });
    first = false;
    $("#server").textContent = !s.available.length ? "가중치가 없습니다. make weights를 실행해 주세요." : s.busy ? `작업 중${s.waiting ? `, 대기 ${s.waiting}개` : ""}` : s.loaded ? `${NOTES[s.loaded]} 준비됨` : "첫 작업 때 모델을 올립니다";
  } catch (e) { $("#server").textContent = e.message; }
}
const wanted = location.hash.replace(/^#\/?/, "");
open(DEFAULTS[wanted] ? wanted : "generate");
scrollTo(0, 0);
drawSession(); refresh(); setInterval(refresh, 5000);
