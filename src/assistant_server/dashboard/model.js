// The dashboard's data layer.
//
// startDash(render) loads the data (live from /stream, or a past stretch of the log from
// /history/FROM/TO with ?history=FROM/TO), shares it as window.__dashData, then calls
// render(model, T) on every animation frame (unless ?frames=1, where a video renderer
// drives window.renderAt(seconds) frame by frame). ?t=SECONDS freezes a replay there.
//
// Names: DASH_SETTINGS.aliases ({name: shown}, the server's --alias), and those a video
// renderer gives window.dashAlias, replace whole words in every text of the data (case
// ignored), so the page never shows the names replaced.
//
// model(T) describes the most recent turn at absolute time T (seconds since epoch):
// {
//   mode, T, since, session,                     // since = seconds since the turn started
//   state: "resting"|"listening"|"thinking"|"talking", thinkingAhead,
//   heard: {text, tentative, model},
//   tts:   {status, speaking},
//   reply,
//   candidates: [{source, text, chosen}]         // what each recogniser heard, alternatives, second hearing
//   skill: {status: "building"|"saved"|"open", name, description} | null   // a custom skill on screen
// }
(function () {
  const P = new URLSearchParams(location.search);
  let data = null, offset = 0, replayStart = null;

  const lastOf = (a, f) => { for (let i = a.length - 1; i >= 0; i--) if (f(a[i])) return a[i]; return null; };
  const firstOf = (a, f) => a.find(f) || null;

  function eventsAt(turn, T) {
    const out = []; let last = 0;
    for (const e of turn.events) {
      // A cancelled speculation's elapsed_ms is that speculation's own age, not time since the
      // turn started: place it (and what follows without a time) at the previous event's time.
      const own = e.elapsed_ms != null && !/cancelled$/.test(e.stage || "");
      const ms = own ? e.elapsed_ms : last; last = ms;
      const t = turn.t + ms / 1000;
      if (t <= T) out.push({ ...e, _t: t });
    }
    return out;
  }
  const norm = s => (s || "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
  function skillAt(T) {
    const s = ((data && data.skills) || []).filter(x => x.t <= T);
    const last = s[s.length - 1];
    return last && last.status !== "closed" ? { status: last.status, name: last.name, description: last.description } : null;
  }

  function model(T) {
    const base = { mode: data ? data.mode : "live", T, since: 0, state: "resting", thinkingAhead: false,
                   heard: { text: "", tentative: false }, tts: { status: "idle" }, reply: "", skill: null, candidates: [] };
    if (!data) return base;
    base.skill = skillAt(T);
    const turns = data.turns.filter(t => t.t <= T);
    const turn = turns[turns.length - 1];
    if (!turn) return base;
    const dev = data.device.filter(d => d.t <= T);
    const evs = eventsAt(turn, T);
    const mine = dev.filter(d => d.session === turn.session);
    const cancelled = mine.find(d => d.kind === "session.cancel") ||
                      dev.find(d => d.kind === "assistant.cancelled" && d.session === turn.session) || null;
    const played = mine.find(d => d.kind === "playback.complete") || null;
    const done = lastOf(evs, e => e.stage === "done");
    const m = { ...base, since: T - turn.t, session: turn.session };

    // Listening runs from the start of the turn until the answer is committed (the capture
    // stays open after an end of speech, in case the speaker goes on), or the turn is cancelled.
    const commit = lastOf(evs, e => e.stage === "commit");
    const asrOpen = !commit && !cancelled;

    // Understanding: the rules' verdict, then the planner (its latest revision).
    const fast = lastOf(evs, e => e.stage === "nlu");
    const fastDone = !!fast && fast.state === "complete";
    const plans = evs.filter(e => e.stage === "planner");
    const rev = plans.length ? Math.max(...plans.map(e => e.revision || 0)) : 0;
    const g = plans.filter(e => (e.revision || 0) === rev);
    const planning = !!g[0] && !lastOf(g, e => e.state === "complete") && !cancelled;

    // Voice: from "preparing" to the end of playback on the device.
    const tStart = firstOf(evs, e => e.stage === "tts");
    const speaking = firstOf(evs, e => e.stage === "tts" && /speaking/i.test(e.label || ""));
    m.tts = { status: tStart ? (played ? "done" : (cancelled ? "cancelled" : "active")) : "idle",
              speaking: !!speaking && !played && !cancelled };

    // Heard: the committed request, else the newest hypothesis.
    const req = lastOf(evs, e => e.stage === "speculation.input");
    const hyps = turn.hyps.filter(h => h.ms != null && h.ms / 1000 <= m.since && h.text);
    const hyp = hyps[hyps.length - 1];
    m.heard = { text: commit && req ? req.request : (hyp ? hyp.text : (req ? req.request : "")),
                tentative: !commit, model: hyp ? hyp.model : "" };
    const reply = lastOf(evs, e => e.stage === "reply");
    m.reply = reply ? reply.label : "";
    // Transcript candidates: each recogniser's latest text (the main one first), then (once the
    // turn is done) the alternatives the planner was shown and the second hearing.
    const latest = {};
    for (const h of hyps) if (h.model) latest[h.model] = h;
    const cands = [];
    const add = (source, text) => { const t = (text || "").trim(); if (t && !cands.some(c => norm(c.text) === norm(t))) cands.push({ source, text: t }); };
    const ROLE = { qwen: "main", nemotron: "second" };
    for (const k of ["qwen", "nemotron"]) if (latest[k]) add(ROLE[k], latest[k].text);
    for (const k of Object.keys(latest)) if (!ROLE[k]) add(k, latest[k].text);
    const metrics = (done && done.metrics) || {};
    for (const a of metrics.asr_alternatives || []) add("maybe", a);
    if (metrics.asr_second_hearing) add("re-heard", metrics.asr_second_hearing);
    if (!cands.length && m.heard.text) add("main", m.heard.text);
    for (const c of cands) c.chosen = !!(commit && req && norm(c.text) === norm(req.request));
    m.candidates = cands;

    const preparing = !!tStart && !speaking && !cancelled;
    const thinking = (planning || (fast && !fastDone) || preparing) && !m.tts.speaking;
    m.state = m.tts.speaking ? "talking" : (asrOpen ? "listening" : (thinking || (!reply && !cancelled && !done) ? "thinking" : "resting"));
    m.thinkingAhead = asrOpen && planning;
    return m;
  }

  function nowT() {
    if (!data) return Date.now() / 1000;
    if (data.mode === "live") return Date.now() / 1000 + offset;
    if (P.has("t")) return data.t0 + parseFloat(P.get("t"));
    const speed = parseFloat(P.get("speed") || "1");
    return data.t0 + parseFloat(P.get("from") || "0") + (performance.now() - replayStart) / 1000 * speed;
  }

  window.fmtS = s => s == null ? "–" : (s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(1) + " s");
  window.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  function aliasing(pairs) {
    const quote = t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const rules = Object.entries(pairs || {}).map(([name, shown]) =>
      [new RegExp(`(?<![\\p{L}\\p{N}])${quote(name)}(?![\\p{L}\\p{N}])`, "giu"), shown]);
    const walk = v => {
      if (typeof v === "string") { for (const [re, shown] of rules) v = v.replace(re, shown); return v; }
      if (v && typeof v === "object") for (const k of Object.keys(v)) v[k] = walk(v[k]);
      return v;
    };
    return walk;
  }
  const given = (window.DASH_SETTINGS || {}).aliases || {};
  let alias = aliasing(given);
  window.dashAlias = pairs => { alias = aliasing({ ...given, ...pairs }); if (data) alias(data); return true; };

  window.startDash = function (render) {
    const loop = () => { render(model(nowT()), nowT()); requestAnimationFrame(loop); };
    // Frame-by-frame rendering: the renderer sets the time.
    window.renderAt = s => { render(model(data.t0 + s), data.t0 + s); return true; };
    if (P.has("history")) {
      fetch("/history/" + P.get("history")).then(r => r.json()).then(d => {
        data = alias(d); window.__dashData = d; replayStart = performance.now(); window.dashReady = true;
        if (!P.has("frames")) loop();
      });
    } else {
      const es = new EventSource("/stream");
      es.onmessage = msg => { const d = alias(JSON.parse(msg.data)); offset = d.now - Date.now() / 1000; data = d; window.__dashData = d; window.dashReady = true; };
      loop();
    }
  };
})();
