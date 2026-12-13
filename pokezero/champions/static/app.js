"use strict";

const $ = id => document.getElementById(id);
const scenes = {
  preview: "選出", preview_done: "対戦準備中", vs: "マッチアップ", command: "コマンド選択", moves: "技選択", switch: "交代",
  forced: "強制交代", animation: "ターン進行", subtitle: "字幕", history: "対戦ログ",
  result: "対戦結果", continue: "レート・順位", disconnect: "映像断", end: "終了", unknown: "画面を確認中",
};
const state = {mode: "browser", file: null, uploaded: null, last: null, fields: {}, names: {}};
let frame = null;
let frozen = null;
let rect = null;
let drag = null;
let notice = "";
let sourceActivity = "";
let screenShare = null;
let pageActive = true;
let correctionTarget = null;
let quickTarget = null;
let previewTarget = null;
let correctionBusy = false;
let partyStatus = null;
let partyLibrary = [];
let partyDraft = null;
let partyToDelete = null;
let partyBusy = false;
let battlePanelScroll = 0;
let reviewedMatch = null;
let recordingRequest = 0;
const outcomes = {win: "勝ち", loss: "負け", draw: "引き分け"};

function element(tag, label = "", css = "") {
  const node = document.createElement(tag);
  node.textContent = label;
  if (css) node.className = css;
  return node;
}

async function call(path, body, {keepalive = false} = {}) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
    keepalive,
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "アプリに接続できません");
  return result;
}

function showNotice(message) {
  notice = message;
  updateNotice();
}

function updateNotice() {
  const missing = state.last?.missing_images;
  const text = notice || (missing && `根拠画像を${missing}件保存できませんでした`) || state.last?.model_error || state.last?.team_error
    || (state.last?.ocr_error && "日本語OCRエラー · " + state.last.ocr_error);
  $("notice").textContent = text || "";
  $("notice").hidden = !text;
}

function time(ms) {
  const sec = Math.floor((ms || 0) / 1000);
  return String(Math.floor(sec / 60)).padStart(2, "0") + ":" + String(sec % 60).padStart(2, "0");
}

function showChips(id, list, missing = 0) {
  const chips = list.length ? list : Array(missing).fill(null);
  $(id).replaceChildren(...chips.map((mon, i) => element("li", mon?.name || "枠 " + (i + 1), mon ? "" : "missing")));
}

function renderPartyStatus(status, legacyTeam = []) {
  partyStatus = status;
  $("active-party").textContent = status?.active?.name || (legacyTeam.length && !status ? "登録済みパーティ" : "未選択");
  $("party-switch").disabled = !status?.count || Boolean(status.error);
  $("party-manage").disabled = !status;
  $("party-create").disabled = !status || Boolean(status.error) || partyBusy;
  $("party-switch-timing").hidden = !status?.locked;
  const selected = status?.selected;
  const next = $("next-party");
  next.hidden = !status?.pending;
  if (status?.pending) {
    next.textContent = !selected ? "次の対戦で使うパーティは未選択です"
      : selected.id === status.active?.id ? "次の対戦から「" + selected.name + "」の変更を反映します"
      : "次の対戦から「" + selected.name + "」を使います";
  }
  if (!status) feedback("party-switch", "パーティ管理を使うには起動ウィンドウを再起動してください");
  renderPartyLists();
}

function setPartySwitcher(open) {
  $("party-switcher").hidden = !open;
  $("party-switch").setAttribute("aria-expanded", String(open));
}

function renderPartyLists() {
  $("party-count").textContent = "保存したパーティ · " + partyLibrary.length + "編成";
  const choices = [];
  const cards = [];
  for (const party of partyLibrary) {
    const selected = partyStatus?.selected?.id === party.id;
    const active = partyStatus?.active?.id === party.id;
    const label = party.team.map(mon => mon.name).join("・");
    const card = element("li", "", "party-card");
    const name = element("div", "", "party-card-title");
    name.append(element("strong", party.name));
    if (active) name.append(element("span", "使用中", "party-tag"));
    if (selected && partyStatus.pending) name.append(element("span", "次の対戦", "party-tag"));
    card.append(name, element("p", party.error || label, party.error ? "party-note error" : "party-note"));

    const actions = element("div", "", "button-row");
    const edit = element("button", "編集");
    const remove = element("button", "削除…");
    edit.setAttribute("aria-label", party.name + "を編集");
    remove.setAttribute("aria-label", party.name + "を削除");
    edit.addEventListener("click", () => partyRequest("party-manager", async () => {
      const draft = await call("/api/parties?id=" + encodeURIComponent(party.id));
      openPartyEditor(draft);
    }));
    remove.addEventListener("click", () => {
      if (partyBusy) return;
      partyToDelete = party;
      $("party-delete-message").textContent = "「" + party.name + "」を一覧から削除します。";
      feedback("party-delete", "");
      showPartySection("party-delete");
      $("party-delete-title").focus();
    });
    actions.append(edit, remove);
    card.append(actions);
    cards.push(card);

    const option = element("li");
    const choose = element("button", "", "party-choice");
    choose.disabled = selected || Boolean(party.error);
    choose.append(element("strong", party.name), element("span", party.error ? "管理から編成を修正してください" : label, "party-note"));
    if (active || selected) choose.append(element("span", selected && partyStatus.pending ? "次の対戦" : "使用中", "party-tag"));
    choose.addEventListener("click", () => partyRequest("party-switch", async () => {
      const {party: status} = await call("/api/parties", {action: "select", id: party.id});
      renderPartyStatus(status);
      setPartySwitcher(false);
      $("party-switch").focus();
    }));
    option.append(choose);
    choices.push(option);
  }
  if (!cards.length) cards.push(element("li", "Showdown形式の6体を新規登録できます。", "party-note"));
  $("party-list").replaceChildren(...cards);
  $("party-choices").replaceChildren(...choices);
}

async function loadPartyLibrary() {
  const data = await call("/api/parties");
  partyLibrary = data.parties;
  renderPartyStatus(data.party);
  if (data.party.error) feedback("party-manager", data.party.error, true);
}

async function partyRequest(section, request) {
  if (partyBusy) return;
  partyBusy = true;
  const buttons = ["party-back", "party-create", "party-save", "party-cancel", "party-delete-confirm", "party-delete-cancel"];
  buttons.forEach(id => { $(id).disabled = true; });
  feedback(section, "");
  try {
    await request();
  } catch (error) {
    feedback(section, error.message, true);
  } finally {
    partyBusy = false;
    buttons.forEach(id => { $(id).disabled = false; });
    $("party-create").disabled = !partyStatus || Boolean(partyStatus.error);
  }
}

function showPartySection(section) {
  for (const id of ["party-library", "party-editor", "party-delete"]) $(id).hidden = id !== section;
}

function openPartyEditor(draft) {
  $("party-editor-title").textContent = draft.id ? "パーティを編集" : "パーティを新規登録";
  $("party-save").textContent = draft.id ? "変更を保存" : "パーティを登録";
  $("party-name").value = draft.name;
  $("party-paste").value = draft.paste;
  partyDraft = {...draft, paste: $("party-paste").value};
  feedback("party-editor", "");
  showPartySection("party-editor");
  $("party-name").focus();
}

function discardPartyDraft() {
  return !partyDraft || ($("party-name").value === partyDraft.name && $("party-paste").value === partyDraft.paste)
    || window.confirm("保存していない変更を破棄しますか？");
}

function returnToPartyLibrary() {
  partyDraft = null;
  partyToDelete = null;
  showPartySection("party-library");
  $("party-count").focus();
}

function showPartyManager(open) {
  const panel = $("battle-panel").parentElement;
  if (open) battlePanelScroll = panel.scrollTop;
  $("battle-panel").hidden = open;
  $("party-manager").hidden = !open;
  panel.scrollTop = open ? 0 : battlePanelScroll;
  $(open ? "party-manager-title" : "party-manage").focus({preventScroll: true});
}

function sameRecord(record, target) {
  return record && target && record.id === target.id && record.scene === target.scene && record.time === target.time;
}

function opponentPreview(records) {
  return records.find(item => item.scene === "preview" || item.scene === "preview_done");
}

function renderOpponent(data, preview) {
  const ready = Boolean(preview && state.fields[preview.scene]);
  $("opponent-hint").textContent = ready ? "枠を選んで認識結果を訂正" : "選出画面を読み取ると、枠を選んで訂正できます";
  [...$("foe-team").children].forEach((item, index) => {
    const button = item.firstElementChild;
    const name = data.foe_preview[index]?.name;
    button.lastElementChild.textContent = name || "未認識";
    button.setAttribute("aria-label", "相手の" + (index + 1) + "枠目を訂正（" + (name || "未認識") + "）");
    button.classList.toggle("missing", !name);
    button.disabled = !ready;
  });
}

function combatant(name, mon, hp, status, fainted, exact = false) {
  const node = element("div", "", "combatant");
  const numbers = element("p", "");
  const value = Array.isArray(hp) ? hp[0] + " / " + hp[1] : typeof hp === "number" ? (exact ? "" : "約 ") + hp + "%" : "HP —";
  const condition = fainted ? "ひんし" : status?.id === "none" ? "" : status?.name || "";
  numbers.append(element("span", fainted && !Array.isArray(hp) ? "0%" : value), element("span", condition));
  const meter = element("div", "", "meter");
  const fill = element("span", "");
  const percent = Array.isArray(hp) ? 100 * hp[0] / hp[1] : hp || 0;
  fill.style.width = percent + "%";
  meter.append(fill);
  node.append(element("p", name), element("strong", mon?.name || "未確認"), numbers, meter);
  return node;
}

function renderRanking(data) {
  const ranked = data.ranking.map((choice, index) => {
    const wrap = element("div", "", "choice");
    const description = element("div");
    description.append(element("strong", choice.label));
    if (choice.detail) description.append(element("small", choice.detail));
    wrap.append(element("span", index + 1, "num"), description, element("span", choice.kind, "kind"));
    return wrap;
  });
  let scope = "次の選択を待機中";
  if (ranked.length) {
    scope = data.partial ? "画面で確認済みの候補のみ" : "確認できた全候補の順位";
    if (data.scene === "moves" && !data.picked.length) scope = "使える技の順位 · 控えは未確認";
    if (["switch", "forced"].includes(data.scene)) scope = data.partial ? "交代先の順位 · 確認できた情報で推論" : "交代先の順位";
    if (Object.keys(data.gaps).length) scope += " · 未確認の履歴あり";
    $("ranking").replaceChildren(...ranked);
  } else if (data.switch_options?.length) {
    scope = "画面で確認した交代先";
    const list = element("ul", "", "chips switch-options");
    list.append(...data.switch_options.map(mon => element("li", mon.name)));
    $("ranking").replaceChildren(list);
    if (data.reason) $("ranking").append(element("p", data.reason, "empty"));
  } else if (data.pivot) {
    scope = data.pivot.move.name + "の交代候補";
    if (data.pivot.choices.length) {
      const list = element("ul", "", "chips");
      list.append(...data.pivot.choices.map(mon => element("li", mon.name)));
      $("ranking").replaceChildren(list, element("p", "ゲームで交代先の選択が出た場合の候補です", "empty"));
    } else {
      const message = data.picked.length ? "交代可能な控えを確認できていません" : "選出した3体を確認できていません";
      $("ranking").replaceChildren(element("p", message, "empty"));
    }
  } else {
    $("ranking").replaceChildren(element("p", data.reason || "映像を開始するとここに候補が表示されます", "empty"));
  }
  $("ranking-scope").textContent = scope;
  $("latency").textContent = ranked.length && data.latency_ms != null ? "候補取得 " + data.latency_ms + " ms" : "";
}

const logKinds = {move: "技", switch: "交代", replace: "正体", detailschange: "変化", hp: "HP", faint: "ひんし",
  critical: "急所", miss: "外れ", immune: "無効", hitcount: "命中", revive: "復活",
  stat_change: "能力", status: "状態", curestatus: "回復", ability: "特性", item: "持ち物",
  enditem: "持ち物", weather: "天候", fieldstart: "場", fieldend: "場", sidestart: "場", sideend: "場",
  capture_gap: "映像断", turn_gap: "欠落", unresolved_text: "要確認", preview: "選出"};

function hpLabel(value) {
  return value.max ? `${value.current}/${value.max}` : `${value.percent}%`;
}

function hpPercent(value) {
  return value.max ? 100 * value.current / value.max : value.percent;
}

function timelineRow(event) {
  const row = element("li", "", "timeline-row");
  row.dataset.kind = event.kind;
  if (event.side) row.dataset.side = event.side;
  const pending = event.gap_key && Object.hasOwn(state.last?.gaps || {}, event.gap_key);
  if (pending) {
    const review = element("button", "確認", "timeline-kind review-button");
    review.type = "button";
    review.addEventListener("click", () => openQuickReview(event.gap_key));
    row.append(review);
  } else {
    row.append(element("span", logKinds[event.kind] || "場", "timeline-kind"));
  }
  const body = element("div", "", "timeline-body");
  const actor = event.pokemon?.name;
  const side = event.side === "own" ? "自分" : event.side === "foe" ? "相手" : "";
  const who = actor && side ? `${side} · ${actor}` : actor || side;
  if (event.move || event.hp || event.kind === "switch" && event.previous) {
    body.append(element("span", event.kind === "switch" ? side : who, "timeline-actor"));
    if (event.move) {
      body.append(element("strong", event.move.name));
      if (event.critical) body.append(element("span", "急所", "timeline-critical"));
      if (event.outcome) body.append(element("span", logKinds[event.outcome], "timeline-result"));
      if (event.hit_count) body.append(element("span", `${event.hit_count}回命中`, "timeline-result"));
    }
    if (event.kind === "switch") body.append(element("strong", `${event.previous.name} → ${actor}`));
    if (event.hp) {
      const value = hpLabel(event.hp);
      const prefix = event.source === "estimated" ? "約" : "";
      const previousPrefix = event.hp_before_source === "estimated" ? "約" : "";
      body.append(element("strong", event.hp_before ? `${previousPrefix}${hpLabel(event.hp_before)} → ${prefix}${value}` : prefix + value));
      const meter = element("span", "", "timeline-hp");
      meter.setAttribute("aria-hidden", "true");
      const percent = hpPercent(event.hp);
      const previous = event.hp_before ? hpPercent(event.hp_before) : percent;
      meter.style.setProperty("--hp", `${Math.min(100, percent)}%`);
      meter.style.setProperty("--before", `${Math.min(100, Math.max(previous, percent))}%`);
      meter.dataset.level = percent <= 20 ? "low" : percent <= 50 ? "mid" : "high";
      body.append(meter);
    }
  } else {
    body.append(element("span", event.text.replace(/\s+/g, " ").trim()));
  }
  row.append(body);
  return row;
}

function gapRecord(key) {
  const id = key.split(":")[1]?.split(".")[0];
  return state.last?.recent.find(record => String(record.id) === id);
}

function renderTimelineReview(gaps) {
  const list = $("timeline-review");
  const items = Object.entries(gaps).reverse();
  list.hidden = !items.length;
  list.replaceChildren(...items.map(([key, message]) => {
    const row = element("li");
    const button = element("button", "", "review-button");
    button.type = "button";
    const record = gapRecord(key);
    button.append(element("strong", record ? time(record.time) : "要確認"), element("span", message.replace(/\s+/g, " ")));
    button.title = message;
    button.addEventListener("click", () => openQuickReview(key));
    row.append(button);
    return row;
  }));
}

function openQuickReview(key) {
  const message = state.last?.gaps[key];
  if (message === undefined) return;
  const record = gapRecord(key);
  const editable = key.startsWith("ocr:") && Boolean(state.fields[record?.scene]?.message);
  quickTarget = {key, record, match: state.last.recording?.id, editable};
  $("quick-context").textContent = editable && record ? `${time(record.time)} · ${message}` : message;
  const evidence = record?.evidence;
  recordingLink("quick-evidence", recordingImage(quickTarget.match, evidence), evidence);
  const moveImage = record?.readings?.find(r => r.evidence && r.evidence !== evidence)?.evidence;
  recordingLink("quick-move-evidence", recordingImage(quickTarget.match, moveImage), moveImage);
  $("quick-field").hidden = $("quick-save").hidden = !editable;
  $("quick-message").value = editable ? (record.fields.message || message) : "";
  $("quick-feedback").textContent = "";
  const dialog = $("quick-correction");
  if (!dialog.open) dialog.showModal();
  $(editable ? "quick-message" : "quick-resolve").focus({preventScroll: true});
}

async function applyQuickReview(resolve) {
  const target = quickTarget;
  if (!target || $("quick-resolve").disabled || !resolve && !target.editable) return;
  const value = $("quick-message").value.trim();
  if (!resolve && !value) {
    $("quick-feedback").textContent = "訂正する文を入力してください";
    return;
  }
  $("quick-resolve").disabled = $("quick-save").disabled = true;
  try {
    await call(resolve ? "/api/resolve" : "/api/correct", resolve ? {key: target.key, match: target.match}
      : {id: target.record.id, key: "message", value, match: target.match});
    const updated = await call("/api/state");
    render(updated);
    if (quickTarget !== target) return;
    if (Object.hasOwn(updated.gaps, target.key)) {
      $("quick-feedback").textContent = "この文からは行動を確定できませんでした";
    } else {
      $("quick-correction").close();
    }
  } catch (error) {
    if (quickTarget === target) $("quick-feedback").textContent = error.message;
  } finally {
    $("quick-resolve").disabled = $("quick-save").disabled = false;
  }
}

$("quick-correction-form").addEventListener("submit", event => {
  event.preventDefault();
  applyQuickReview(false);
});
$("quick-resolve").addEventListener("click", () => applyQuickReview(true));
$("quick-close").addEventListener("click", () => $("quick-correction").close());
$("quick-correction").addEventListener("close", () => { quickTarget = null; });

function renderEvents(data) {
  const list = $("events");
  const turns = data.timeline || [];
  const result = $("timeline-result");
  result.hidden = !["勝ち", "負け", "引き分け"].includes(data.result);
  result.textContent = result.hidden ? "" : `対戦結果　${data.result}`;
  result.dataset.result = data.result || "";
  if (!turns.length) {
    list.replaceChildren(element("li", "対戦を読み取ると表示されます", "timeline-empty"));
    return;
  }
  const top = list.scrollTop;
  list.replaceChildren(...turns.map(turn => {
    const card = element("li", "", "timeline-card");
    const header = element("div", "", "timeline-turn");
    header.append(element("h3", turn.turn > 0 ? `ターン ${turn.turn}` : turn.foe_preview ? "見せ合い" : "対戦開始"));
    if (turn.forced_switch) header.append(element("span", "強制交代"));
    const events = element("ul", "", "timeline-rows");
    events.append(...turn.events.map(timelineRow));
    if (turn.foe_preview) events.prepend(timelineRow({kind: "preview", side: "foe",
      text: turn.foe_preview.map(mon => mon?.name || "未確認").join("・")}));
    if (!events.children.length) events.append(element("li", "行動を待っています", "timeline-empty"));
    card.append(header, events);
    return card;
  }));
  list.scrollTop = top;
}

function recordingLink(id, path, name) {
  const link = $(id);
  link.hidden = !name;
  if (name) link.href = path;
  else link.removeAttribute("href");
}

function recordingImage(match, name) {
  return "/api/recording-image?id=" + encodeURIComponent(match) + "&name=" + encodeURIComponent(name);
}

function reviewedDecision() {
  return reviewedMatch?.decisions.find(decision => String(decision.id) === $("recording-decision").value);
}

function renderRecordedDecision() {
  const entry = reviewedDecision();
  $("recording-choice").hidden = !entry;
  if (!entry) return;
  recordingLink("recording-decision-image", recordingImage(reviewedMatch.id, entry.evidence), entry.evidence);
  const observed = entry.executed.map(item => item.label).join("、");
  $("recording-observed").textContent = observed ? "対戦ログからの推定 · " + observed : "実際の手は画面から未確認";
  $("recording-options").textContent = entry.actions.length
    ? (entry.actions_complete ? "選べた手" : "確認できた手（一部）") + " · " + entry.actions.length
    : "選べた手は未確認";
  const known = new Set(entry.actions.map(item => item.key));
  setOptions($("recording-action"), [["", "未確認"], ...entry.manual_options.map(item => [
    item.key, item.label + (known.has(item.key) ? "" : "（候補未確認）"),
  ])]);
  $("recording-action").value = entry.actual_action?.action?.key || "";
}

function renderRecordedOpponent(team) {
  $("recording-opponent").hidden = !team;
  if (!team) return;
  $("recording-opponent-rating").textContent = team.rating == null ? "" : `相手レート ${team.rating}`;
  const list = $("recording-opponent-roster");
  list.replaceChildren(...team.roster.map(mon => {
    const row = element("li", "", "recording-mon");
    const title = element("div", "", "recording-mon-head");
    if (mon.slot) title.append(element("span", mon.slot, "recording-mon-slot"));
    title.append(element("strong", mon.pokemon?.name || "未確認"));
    const appearance = mon.lead ? "先発" : mon.order ? `出場 ${mon.order} 番目` : mon.brought === false ? "選出外" : "出場未確認";
    if (mon.pokemon) title.append(element("span", appearance, "recording-mon-appearance"));
    row.dataset.brought = String(mon.brought);
    row.append(title);
    const details = [mon.mega?.name, mon.fainted ? "ひんし" : null,
      mon.ability && `特性 ${mon.ability.name}`, mon.item && `持ち物 ${mon.item.name}`].filter(Boolean);
    if (details.length) row.append(element("p", details.join(" · ")));
    if (mon.moves.length) row.append(element("p", mon.moves.map(move =>
      move.uses == null ? move.name : `${move.name} ${move.uses}回`).join("、")));
    return row;
  }));
  if (!list.children.length) list.append(element("li", "見せ合い・出場ともに未確認", "recording-mon"));
}

function renderRecording(data) {
  reviewedMatch = data;
  $("recording-review").hidden = !data;
  if (!data) return;
  const image = data.result?.evidence || data.observed_result?.evidence;
  recordingLink("recording-result-image", recordingImage(data.id, image), image);
  const match = encodeURIComponent(data.id);
  $("recording-text").href = "/api/recording-log?format=txt&id=" + match;
  $("recording-json").href = "/api/recording-log?format=json&id=" + match;
  $("recording-export").href = "/api/recording-export?id=" + match;
  renderRecordedOpponent(data.opponent_team);
  $("recording-result").value = data.result?.value || "";
  $("recording-result-capture").checked = false;
  $("recording-result-capture-control").hidden = data.id !== state.last?.recording?.id || !state.last?.frame;
  setOptions($("recording-decision"), data.decisions.map(entry => [
    entry.id, entry.phase === "preview" ? "選出" :
      "ターン " + entry.turn + " · " + (entry.phase === "forced" ? "強制交代" : "通常選択") + " · " + time(entry.video_ms),
  ]));
  renderRecordedDecision();
}

async function refreshRecordings(list) {
  const request = ++recordingRequest;
  try {
    if (list) {
      const matches = await call("/api/recordings");
      if (request !== recordingRequest) return;
      setOptions($("recording-match"), matches.map(match => [match.id, [
        new Date(match.started_at).toLocaleString("ja-JP"),
        match.party, outcomes[match.result?.value] || "勝敗未確認",
      ].filter(Boolean).join(" · ")]));
    }
    const id = $("recording-match").value;
    const data = id ? await call("/api/recordings?id=" + encodeURIComponent(id)) : null;
    if (request !== recordingRequest) return;
    renderRecording(data);
    feedback("recordings", data ? "" : "保存された対戦はまだありません");
  } catch (error) {
    if (request === recordingRequest) feedback("recordings", error.message, true);
  }
}

async function saveRecording(action) {
  const id = reviewedMatch?.id;
  const decision = reviewedDecision()?.id;
  if (!id || $("recording-match").value !== id || action === "choice" && !decision) return;
  const request = ++recordingRequest;
  const button = $(action === "choice" ? "recording-save-choice" : "recording-save-result");
  button.disabled = true;
  try {
    const value = $(action === "choice" ? "recording-action" : "recording-result").value || null;
    const capture = action === "result" && $("recording-result-capture").checked;
    const saved = await call("/api/recordings", {id, decision, action, value, capture});
    if (request !== recordingRequest) return;
    renderRecording(saved);
    feedback("recordings", "保存しました");
  } catch (error) {
    if (request === recordingRequest) feedback("recordings", error.message, true);
  } finally {
    button.disabled = false;
  }
}

function setPill(id, label, indicator) {
  const node = $(id);
  node.className = "pill " + indicator;
  node.replaceChildren(element("i"), document.createTextNode(label));
}

const rendered = {};
function changed(key, value, render) {
  const signature = JSON.stringify(value);
  if (rendered[key] !== signature) {
    rendered[key] = signature;
    render();
  }
}

function render(data) {
  const initial = state.last === null;
  state.last = data;
  if (initial && data.mode === "replay") sourceMode("replay", !data.running);
  $("scene").textContent = data.running || data.frame ? scenes[data.scene] : "待機中";
  $("time").textContent = time(data.video_ms);
  $("turn").textContent = "TURN " + (data.turn || "—");
  renderSource();
  $("result").textContent = data.result || "";
  $("recording-count").textContent = data.recording ? "今の試合 · " + data.recording.decisions + "件" : "";
  $("recording-result-capture-control").hidden = !reviewedMatch || reviewedMatch.id !== data.recording?.id || !data.frame;
  changed("party-status", [data.party, data.team.length], () => renderPartyStatus(data.party, data.team));
  $("calibration-summary").textContent = data.profile.scenes.length
    ? data.profile.scenes.length + "画面・" + data.profile.fields + "項目" : "未設定";
  const shiny = data.profile.catalog_shiny_icons;
  $("catalog-status").textContent = data.profile.catalog_icons
    ? "図鑑アイコン " + data.profile.catalog_icons + "種" + (shiny ? " · 色違い対応 " + shiny + "種" : "")
    : "";
  const gapCount = Object.keys(data.gaps).length;
  $("correction-summary").textContent = gapCount ? gapCount + "件の確認待ち" : "訂正待ちなし";
  $("events-meta").textContent = gapCount ? `${gapCount}件の確認待ち` : data.running ? "更新中" : "直近のターン";
  changed("pills", [data.model_loaded, data.running], () => {
    setPill("model-state", data.model_loaded ? "モデル準備完了" : "モデルを確認", data.model_loaded ? "good" : "bad");
    setPill("processing", data.running ? "PCで処理中" : "ローカル処理", data.running ? "good" : "");
  });
  if (data.frame && frame !== data.frame) {
    frame = data.frame;
    $("frame").src = "/api/frame?v=" + frame;
  } else if (!data.frame) {
    frame = null;
    $("frame").hidden = true;
    $("video-placeholder").hidden = false;
  }
  changed("ranking", [data.ranking, data.switch_options, data.pivot, data.reason, data.partial, data.latency_ms, data.scene, data.picked.length, gapCount],
    () => renderRanking(data));
  changed("combatants", [data.active, data.hp, data.status, data.fainted, data.foe_hp_exact], () => {
    $("combatants").replaceChildren(combatant("自分", data.active.own, data.hp.own, data.status.own, data.fainted?.own),
      combatant("相手", data.active.foe, data.hp.foe, data.status.foe, data.fainted?.foe, data.foe_hp_exact));
  });
  const preview = opponentPreview(data.recent);
  changed("opponent", [data.foe_preview, Boolean(preview && state.fields[preview.scene])], () => renderOpponent(data, preview));
  changed("picked", data.picked, () => showChips("picked-team", data.picked, 3));
  changed("events", [data.recording?.id, data.timeline, data.result, data.gaps], () => renderEvents(data));
  changed("timeline-review", [data.recording?.id, data.gaps], () => renderTimelineReview(data.gaps));
  changed("corrections", data.recent, () => correctionRecords(data.recent));
  changed("gaps", data.gaps, () => renderGaps(data.gaps));
  updateNotice();
}

async function poll() {
  try {
    render(await call("/api/state"));
  } catch (error) {
    showNotice(error.message);
  } finally {
    setTimeout(poll, 220);
  }
}

function sourceMode(mode, openSettings = mode === "replay") {
  state.mode = mode;
  const replay = mode === "replay";
  $("replay-mode").setAttribute("aria-pressed", String(replay));
  $("live-mode").setAttribute("aria-pressed", String(!replay));
  $("file-control").hidden = !replay;
  $("seek-control").hidden = !replay;
  $("mirror-guide").hidden = replay;
  $("source-options").open = openSettings;
  $("video-placeholder-title").textContent = replay ? "対戦の録画を再生" : "Android の映像を共有";
  $("video-placeholder-text").textContent = replay
    ? "MP4・MKV・MOV・WebM のファイルを選べます。"
    : "Tango で Screen Mirror を表示し、共有先に Tango のタブを選びます。ミラーリングのウィンドウも選べます。";
  renderSource();
}

function renderSource() {
  const data = state.last;
  const replay = state.mode === "replay";
  const busy = Boolean(sourceActivity);
  const running = Boolean(data?.running);
  const currentReplay = running && data.mode === "replay";
  const currentShare = running && data.mode === "browser";
  $("start").textContent = replay ? (currentReplay ? "最初から再生" : "録画を再生")
    : (currentShare ? "共有先を変更" : "画面共有を開始");
  $("stop").hidden = !running;
  $("pause").hidden = !currentReplay;
  $("pause").textContent = data?.paused ? "再開" : "一時停止";
  for (const id of ["start", "stop", "pause", "live-mode", "replay-mode", "seek-button"]) $(id).disabled = busy;

  let phase = "idle";
  let label = "入力待ち";
  let detail = "";
  if (busy) {
    phase = "pending";
    label = sourceActivity;
  } else if (running) {
    detail = currentReplay ? "録画ファイル" : "画面共有";
    if (data.paused) {
      label = "一時停止中";
    } else if (data.scene === "disconnect") {
      phase = "warning";
      label = "映像を確認できません";
    } else if (data.frame) {
      phase = "active";
      label = "映像を受信中";
    } else {
      phase = "pending";
      label = "映像を待っています";
    }
  } else if (["end", "disconnect"].includes(data?.scene)) {
    phase = data.scene === "disconnect" ? "warning" : "idle";
    label = data.source_message;
  }
  changed("source-status", [phase, label, detail], () => {
    $("source-status").dataset.phase = phase;
    $("source-state").textContent = label;
    $("source-detail").textContent = detail;
  });
}

function releaseShare(shared = screenShare) {
  if (!shared) return;
  if (screenShare === shared) screenShare = null;
  clearTimeout(shared.timer);
  shared.media.getTracks().forEach(track => track.stop());
  shared.video.srcObject = null;
}

function endShare(shared, message) {
  if (screenShare !== shared) return;
  releaseShare(shared);
  showNotice(message);
  call("/api/stop", {capture: shared.token}).catch(error => {
    if (!screenShare) showNotice(error.message);
  });
}

async function sendFrame(shared) {
  if (screenShare !== shared) return;
  const started = performance.now();
  const {video, canvas, token} = shared;
  if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    if (w && h) {
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      canvas.getContext("2d", {alpha: false}).drawImage(video, 0, 0, w, h);
      const jpeg = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .86));
      if (jpeg && screenShare === shared) {
        try {
          const response = await fetch("/api/browser-frame", {
            method: "POST", headers: {"Content-Type": "image/jpeg", "X-Champions-Capture": token}, body: jpeg,
          });
          if (!response.ok) throw new Error((await response.json()).error || "共有映像を取り込めません");
        } catch (error) {
          endShare(shared, error.message);
        }
      }
    }
  }
  if (screenShare === shared) shared.timer = setTimeout(() => sendFrame(shared), Math.max(0, 125 - (performance.now() - started)));
}

async function startShare(body) {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    throw new Error("画面共有に対応するWindows版のChromeまたはEdgeで開いてください");
  }
  const media = await navigator.mediaDevices.getDisplayMedia({
    video: {frameRate: {ideal: 12, max: 15}}, audio: false, selfBrowserSurface: "exclude",
  });
  const [track] = media.getVideoTracks();
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = media;
  const shared = {media, video, canvas: document.createElement("canvas"), token: null, timer: null};
  try {
    if (!pageActive || track?.readyState !== "live") throw new Error("画面共有が終了しました");
    await video.play();
    if (!pageActive || track.readyState !== "live") throw new Error("画面共有が終了しました");
    const result = await call("/api/start", body);
    shared.token = result.capture;
    releaseShare();
    if (!pageActive || track.readyState !== "live") throw new Error("画面共有が終了しました");
    screenShare = shared;
    track.addEventListener("ended", () => endShare(shared, "画面共有が終了しました"), {once: true});
    void sendFrame(shared);
  } catch (error) {
    releaseShare(shared);
    if (shared.token) await call("/api/stop", {capture: shared.token}, {keepalive: true}).catch(() => {});
    throw error;
  }
}

async function start(position = 0) {
  if (sourceActivity) return;
  showNotice("");
  const version = $("game-version").value.trim();
  if (!version) {
    showNotice("ゲームのバージョンを入力してください");
    $("source-options").open = true;
    $("game-version").focus();
    return;
  }
  const mode = state.mode;
  const body = {mode, version, start: position};
  sourceActivity = mode === "replay" ? "録画を開いています" : "共有先を選択してください";
  renderSource();
  try {
    if (mode === "replay") {
      const file = $("file").files[0];
      if (!file) {
        $("source-options").open = true;
        $("file").focus();
        throw new Error("録画ファイルを選んでください");
      }
      if (state.file !== file || !state.uploaded) {
        sourceActivity = "録画を PC に読み込み中";
        renderSource();
        const suffix = file.name.split(".").pop().toLowerCase();
        const response = await fetch("/api/upload?type=" + encodeURIComponent(suffix), {method: "POST", body: file});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        state.file = file;
        state.uploaded = result.file;
      }
      body.file = state.uploaded;
      await call("/api/start", body);
      releaseShare();
    } else {
      await startShare(body);
    }
    localStorage.setItem("game-version", body.version);
    $("source-options").open = false;
    frame = null;
  } catch (error) {
    if (pageActive) {
      showNotice(error.name === "NotAllowedError"
        ? "共有が開始されませんでした。Tango のタブかミラーリングのウィンドウを選んでください。"
        : error.message);
    }
  } finally {
    sourceActivity = "";
    renderSource();
  }
}

function setOptions(node, values) {
  const before = node.value;
  node.replaceChildren(...values.map(([key, label]) => {
    const option = element("option", label);
    option.value = key;
    return option;
  }));
  if (values.some(([key]) => String(key) === before)) node.value = before;
}

async function listNames(kind, target, isCurrent = () => true) {
  if (!state.names[kind]) state.names[kind] = await call("/api/names?kind=" + encodeURIComponent(kind));
  if (!isCurrent()) return;
  $(target).replaceChildren(...state.names[kind].map(({id, name}) => {
    const option = element("option", id);
    option.value = name;
    return option;
  }));
}

function calibrationOptions() {
  const mode = $("calibration-mode").value;
  const scene = $("calibration-scene").value;
  setOptions($("calibration-field"), Object.entries(state.fields[scene] || {}).map(([key, [, name]]) => [key, name]));
  const field = state.fields[scene]?.[$("calibration-field").value];
  $("calibration-scene-control").hidden = !["field", "anchor"].includes(mode);
  $("calibration-field-control").hidden = mode !== "field";
  $("calibration-icon-control").hidden = mode !== "icon";
  $("calibration-replace-control").hidden = mode !== "anchor";
  $("calibration-flag-control").hidden = mode !== "field" || field?.[0] !== "flag";
  $("calibration-icons-control").hidden = mode !== "field" || field?.[0] !== "species";
  if (mode === "icon") listNames("species", "species-list").catch(error => feedback("calibration", error.message, true));
}

function feedback(section, message, error = false) {
  const node = $(section + "-feedback");
  node.textContent = message;
  node.classList.toggle("error", error);
}

function selectPoint(event) {
  const bounds = $("frozen").getBoundingClientRect();
  const bound = value => Math.min(1, Math.max(0, value));
  return [bound((event.clientX - bounds.left) / bounds.width), bound((event.clientY - bounds.top) / bounds.height)];
}

function selectionPreview(point) {
  const [x, y] = point;
  rect = [Math.min(x, drag[0]), Math.min(y, drag[1]), Math.abs(x - drag[0]), Math.abs(y - drag[1])];
  const [left, top, width, height] = rect.map(v => v * 100 + "%");
  Object.assign($("rectangle").style, {left, top, width, height});
  $("rectangle").hidden = false;
  $("save-calibration").disabled = rect[2] < .005 || rect[3] < .005;
}

function correctionRecords(records) {
  setOptions($("correction-record"), records.map(record => [record.id, time(record.time) + " · " + scenes[record.scene]]));
  if (correctionTarget && !records.some(record => sameRecord(record, correctionTarget))) {
    $("correction-record").selectedIndex = -1;
    feedback("correction", "訂正対象の観測が変わりました。対象を選び直してください", true);
  }
  correctionKeys();
}

function currentCorrectionRecord() {
  return state.last?.recent.find(item => String(item.id) === $("correction-record").value);
}

function correctionKeys(preferredKey) {
  const record = currentCorrectionRecord();
  const fields = state.fields[record?.scene] || {};
  setOptions($("correction-key"), Object.entries(fields).map(([key, [, label]]) => [key, label]));
  if (preferredKey && preferredKey in fields) $("correction-key").value = preferredKey;
  updateCorrectionField(record);
}

function updateCorrectionField(record) {
  const key = $("correction-key").value;
  $("save-correction").disabled = !key || correctionBusy;
  const type = state.fields[record?.scene]?.[key]?.[0];
  const current = record?.fields[key];
  $("correction-value").placeholder = Array.isArray(current) ? current.join("/") : current !== undefined ? String(current)
    : type === "hp" || type === "pp" ? "例 24/30" : "入力または候補を選択";
  if (["species", "move", "status", "item", "ability"].includes(type)) {
    listNames(type, "correction-list", () => {
      const selected = currentCorrectionRecord();
      return state.fields[selected?.scene]?.[$("correction-key").value]?.[0] === type;
    }).catch(error => feedback("correction", error.message, true));
  } else if (type === "flag") {
    $("correction-list").replaceChildren(...["true", "false"].map(value => {
      const option = element("option");
      option.value = value;
      return option;
    }));
  } else {
    $("correction-list").replaceChildren();
  }
}

function openCorrection(record, key, value = "") {
  if (!record) return;
  correctionTarget = record;
  $("correction-record").value = String(record.id);
  correctionKeys(key);
  const input = $("correction-value");
  input.value = value;
  $("correction").open = true;
  feedback("correction", "");
  input.focus();
}

for (let slot = 1; slot <= 6; slot++) {
  const item = element("li");
  const button = element("button", "", "missing");
  button.type = "button";
  button.disabled = true;
  button.append(element("span", slot, "slot-number"), element("span", "未認識"));
  button.addEventListener("click", () => {
    const records = state.last.recent;
    previewTarget = records.find(item => sameRecord(item, previewTarget)) || opponentPreview(records);
    openCorrection(previewTarget, "foe_preview." + slot);
  });
  item.append(button);
  $("foe-team").append(item);
}

function renderGaps(gaps) {
  $("gaps").replaceChildren(...Object.entries(gaps).map(([key, message]) => {
    const li = element("li");
    const actions = element("div", "", "button-row");
    const confirm = element("button", "確認済みにする");
    confirm.addEventListener("click", () => call("/api/resolve", {key}).catch(error => feedback("correction", error.message, true)));
    if (key.startsWith("ocr:") && !key.includes(".")) {
      const edit = element("button", "文を訂正");
      edit.addEventListener("click", () => {
        const record = state.last.recent.find(item => String(item.id) === key.split(":")[1]);
        openCorrection(record, "message", message);
      });
      actions.append(edit);
    }
    actions.append(confirm);
    li.append(element("span", message), actions);
    return li;
  }));
}

$("frame").addEventListener("load", () => {
  if (!frame || frame !== state.last?.frame) return;
  $("frame").hidden = false;
  $("video-placeholder").hidden = true;
});
$("replay-mode").addEventListener("click", () => sourceMode("replay"));
$("live-mode").addEventListener("click", () => sourceMode("browser"));
$("start").addEventListener("click", () => start());
$("stop").addEventListener("click", async () => {
  if (sourceActivity) return;
  const capture = screenShare?.token;
  sourceActivity = "映像を停止しています";
  renderSource();
  showNotice("");
  releaseShare();
  try {
    await call("/api/stop", capture ? {capture} : {});
  } catch (error) {
    showNotice(error.message);
  } finally {
    sourceActivity = "";
    renderSource();
  }
});
window.addEventListener("pagehide", () => {
  pageActive = false;
  if (!screenShare) return;
  const capture = screenShare.token;
  releaseShare();
  call("/api/stop", {capture}, {keepalive: true}).catch(() => {});
});
window.addEventListener("pageshow", () => { pageActive = true; });
$("pause").addEventListener("click", () => call("/api/pause", {}).catch(error => showNotice(error.message)));
$("seek-button").addEventListener("click", () => start(Number($("seek").value)));
$("party-switch").addEventListener("click", () => {
  if (!$("party-switcher").hidden) {
    setPartySwitcher(false);
    return;
  }
  void partyRequest("party-switch", async () => {
    await loadPartyLibrary();
    if (!partyLibrary.length) {
      feedback("party-switch", "管理からパーティを登録できます");
      return;
    }
    setPartySwitcher(true);
  });
});
$("party-manage").addEventListener("click", () => {
  if (partyBusy) return;
  setPartySwitcher(false);
  showPartySection("party-library");
  showPartyManager(true);
  void partyRequest("party-manager", loadPartyLibrary);
});
$("party-back").addEventListener("click", () => {
  if (!discardPartyDraft()) return;
  partyDraft = null;
  partyToDelete = null;
  showPartyManager(false);
});
$("party-create").addEventListener("click", () => openPartyEditor({name: "", paste: ""}));
$("party-cancel").addEventListener("click", () => { if (discardPartyDraft()) returnToPartyLibrary(); });
$("party-editor").addEventListener("submit", event => {
  event.preventDefault();
  if (!partyDraft) return;
  void partyRequest("party-editor", async () => {
    const {id, revision} = partyDraft;
    const {party} = await call("/api/parties", {
      action: id ? "edit" : "create", id, revision, name: $("party-name").value, paste: $("party-paste").value,
    });
    renderPartyStatus(party);
    returnToPartyLibrary();
    feedback("party-manager", id ? "変更を保存しました" : "パーティを登録しました");
    await loadPartyLibrary().catch(error => feedback("party-manager", error.message, true));
  });
});
$("party-delete-cancel").addEventListener("click", returnToPartyLibrary);
$("party-delete-confirm").addEventListener("click", () => {
  if (!partyToDelete) return;
  void partyRequest("party-delete", async () => {
    const {id, revision} = partyToDelete;
    const {party} = await call("/api/parties", {action: "delete", id, revision});
    renderPartyStatus(party);
    returnToPartyLibrary();
    feedback("party-manager", "パーティを削除しました");
    await loadPartyLibrary().catch(error => feedback("party-manager", error.message, true));
  });
});
document.querySelectorAll("[data-open]").forEach(button => button.addEventListener("click", () => {
  const section = $(button.dataset.open);
  section.open = true;
  section.scrollIntoView({block: "start", behavior: "smooth"});
}));
["calibration-mode", "calibration-scene", "calibration-field"].forEach(id => $(id).addEventListener("change", calibrationOptions));
$("freeze").addEventListener("click", async () => {
  try {
    const raw = $("calibration-mode").value === "viewport";
    frozen = await call("/api/freeze", {raw});
    $("frozen").src = "/api/frozen?v=" + frozen.frame;
    $("frozen").hidden = false;
    $("frozen-hint").hidden = true;
    $("rectangle").hidden = true;
    $("save-calibration").disabled = true;
    rect = null;
    feedback("calibration", "読み取る場所をドラッグで囲んでください");
  } catch (error) { feedback("calibration", error.message, true); }
});
$("selection-area").addEventListener("pointerdown", event => {
  if (!frozen || $("frozen").hidden) return;
  drag = selectPoint(event);
  $("selection-area").setPointerCapture(event.pointerId);
  selectionPreview(drag);
});
$("selection-area").addEventListener("pointermove", event => { if (drag) selectionPreview(selectPoint(event)); });
$("selection-area").addEventListener("pointerup", () => { drag = null; });
$("selection-area").addEventListener("pointercancel", () => { drag = null; });
$("save-calibration").addEventListener("click", async () => {
  const mode = $("calibration-mode").value;
  const value = $(mode === "icon" ? "calibration-icon" : "calibration-flag").value;
  try {
    await call("/api/calibrate", {
      mode, value, frame: frozen.frame, rect, scene: $("calibration-scene").value,
      key: $("calibration-field").value, replace: $("calibration-replace").checked,
      icons: $("calibration-icons").checked,
    });
    feedback("calibration", "範囲を保存しました");
  } catch (error) { feedback("calibration", error.message, true); }
});
["correction-record", "correction-key"].forEach(id => $(id).addEventListener("change", () => {
  correctionTarget = currentCorrectionRecord();
  $("correction-value").value = "";
  feedback("correction", "");
  correctionKeys();
}));
$("correction-value").addEventListener("input", () => { correctionTarget = currentCorrectionRecord() || correctionTarget; });
$("save-correction").addEventListener("click", async () => {
  const record = currentCorrectionRecord();
  const key = $("correction-key").value;
  const input = $("correction-value");
  const value = input.value;
  if (!record || !key || correctionBusy) return;
  correctionTarget = record;
  correctionBusy = true;
  $("save-correction").disabled = true;
  try {
    await call("/api/correct", {id: record.id, key, value});
    if (sameRecord(currentCorrectionRecord(), record) && $("correction-key").value === key && input.value === value) {
      feedback("correction", "訂正を適用しました");
      input.value = "";
    }
  } catch (error) { feedback("correction", error.message, true); }
  finally {
    correctionBusy = false;
    updateCorrectionField(currentCorrectionRecord());
  }
});

$("game-version").value = localStorage.getItem("game-version") || "";
sourceMode("browser");
$("recordings").addEventListener("toggle", () => { if ($("recordings").open) refreshRecordings(true); });
$("recording-refresh").addEventListener("click", () => refreshRecordings(true));
$("recording-match").addEventListener("change", () => refreshRecordings(false));
$("recording-decision").addEventListener("change", renderRecordedDecision);
$("recording-save-result").addEventListener("click", () => saveRecording("result"));
$("recording-save-choice").addEventListener("click", () => saveRecording("choice"));
call("/api/fields").then(fields => {
  state.fields = fields;
  setOptions($("calibration-scene"), Object.keys(fields).map(name => [name, scenes[name]]));
  calibrationOptions();
  correctionKeys();
  if (state.last) renderOpponent(state.last, opponentPreview(state.last.recent));
}).catch(error => showNotice(error.message));
poll();
