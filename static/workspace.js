"use strict";
const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g, char => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[char]));
const labels = {OBJECT_NAME:"Название вида", LOCATION:"Место", FEATURE:"Признак", OBJECT_TYPE:"Тип объекта", MODALITY:"Формат ответа", ACTION:"Действие"};
const entityClass = entity => ({OBJECT_NAME:"object", LOCATION:"location", FEATURE:"feature"}[entity] || "other");
const sliceText = (text, start, end) => Array.from(text).slice(start, end).join("");
const percent = value => `${Math.round(Number(value || 0) * 100)}%`;
const exampleCount = count => `${count} ${count % 100 >= 11 && count % 100 <= 14 ? "примеров" : count % 10 === 1 ? "пример" : [2,3,4].includes(count % 10) ? "примера" : "примеров"}`;
let workspaceData = {categories:{}, entities:[], annotations:[], datasets:[], training_missing:[]};
let serviceStatus = {modes:[], es:false, chroma:false};
let lastResult = null, analyzing = false, annotationSpans = [], selectedSpan = null, toastTimer;
let jobId = null, jobTimer = null, trainingActive = false;
let pendingAnnotationId = null;
const titles = {analyze:"Проверка запросов", annotate:"Разметка данных", train:"Обучение моделей", storage:"Хранилище"};

async function request(path, body, method) {
  const response = await fetch(path, {method:method || (body === undefined ? "GET" : "POST"),
    headers:body === undefined ? {} : {"Content-Type":"application/json"},
    body:body === undefined ? undefined : JSON.stringify(body)});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(row => row.msg).join("; ") : data.detail;
    throw new Error(detail || `Сервер вернул ошибку ${response.status}`);
  }
  return data;
}
function message(id, text, kind = "error") {
  $(id).textContent = text; $(id).className = `notice ${kind}`; $(id).hidden = !text;
}
function toast(text) {
  $("toast").textContent = text; $("toast").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").hidden = true, 5000);
}
function navigate(page) {
  document.querySelectorAll(".page").forEach(section => section.hidden = section.id !== `page-${page}`);
  document.querySelectorAll("[data-page]").forEach(button => {
    button.classList.toggle("active", button.dataset.page === page);
    if (button.dataset.page === page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("page-crumb").textContent = titles[page];
  if (location.hash !== `#${page}`) history.replaceState(null, "", `#${page}`);
  if (page === "train") refreshWorkspace().catch(error => toast(error.message));
}
function readLocal(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function writeLocal(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* История необязательна. */ }
}
function renderRecent() {
  const rows = readLocal("baikal-recent", []);
  $("recent-queries").replaceChildren();
  if (!rows.length) $("recent-queries").innerHTML = '<p class="muted small">Пока нет запросов</p>';
  rows.slice(0, 6).forEach(text => {
    const button = document.createElement("button"); button.className = "recent-row"; button.textContent = text;
    button.onclick = () => setQuery(text); $("recent-queries").append(button);
  });
}
function setQuery(text) {
  $("ticket-text").value = text; updateQuery(); $("ticket-text").focus();
}
function updateQuery() {
  $("char-count").textContent = `${Array.from($("ticket-text").value).length} / 6000`;
  $("analyze-button").disabled = analyzing || !$("ticket-text").value.trim() || !serviceStatus.modes.includes($("mode").value);
}
function spansFromResult(result) {
  const spans = [], points = Array.from(result.text);
  const ordered = [...result.slots].sort((a,b) => {
    const rank = entity => ({OBJECT_NAME:0, LOCATION:1, FEATURE:2}[entity] ?? 3);
    return rank(a.entity) - rank(b.entity);
  });
  for (const slot of ordered) {
    let start = slot.start, end = slot.end;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > points.length || start >= end || sliceText(result.text, start, end) !== slot.raw_text) {
      if (!slot.raw_text) continue;
      const at = result.text.indexOf(slot.raw_text);
      if (at < 0) continue;
      start = Array.from(result.text.slice(0,at)).length; end = start + Array.from(slot.raw_text).length;
    }
    if (spans.some(span => start < span.end && end > span.start)) continue;
    spans.push({entity:slot.entity, start, end});
  }
  return spans.sort((a,b) => a.start - b.start);
}
function highlight(target, text, spans) {
  const fragment = document.createDocumentFragment(); let offset = 0;
  for (const span of [...spans].sort((a,b) => a.start - b.start)) {
    if (span.start < offset) continue;
    fragment.append(document.createTextNode(sliceText(text, offset, span.start)));
    const mark = document.createElement("mark"); mark.className = entityClass(span.entity);
    mark.textContent = sliceText(text,span.start,span.end); mark.title = labels[span.entity] || span.entity;
    fragment.append(mark); offset = span.end;
  }
  fragment.append(document.createTextNode(sliceText(text,offset)));
  target.replaceChildren(fragment);
}
async function analyze() {
  if (analyzing) return;
  const text = $("ticket-text").value.trim(); if (!text) return;
  analyzing = true; updateQuery(); message("analyze-error", "");
  $("analyze-button").textContent = "Модель обрабатывает…";
  // Старый результат скрывается: его нельзя перепутать с ответом на новую фразу.
  $("analysis-result").hidden = true; $("empty-result").hidden = false;
  $("empty-result").classList.add("loading");
  const started = performance.now();
  try {
    const mode = $("mode").value;
    lastResult = {...await request("/api/analyze", {text,mode}), mode};
    $("empty-result").hidden = true; $("analysis-result").hidden = false;
    $("result-class").textContent = lastResult.category || "Класс не определён";
    $("result-description").textContent = lastResult.category_description || workspaceData.categories[lastResult.category] || "";
    $("result-confidence").textContent = percent(lastResult.confidence);
    $("analysis-time").textContent = `${((performance.now() - started) / 1000).toFixed(1)} с`;
    highlight($("highlighted-text"), text, spansFromResult(lastResult));
    $("result-slots").innerHTML = lastResult.slots.map(slot => `<div class="slot-row"><span class="slot-icon ${entityClass(slot.entity)}">${slot.entity === "LOCATION" ? "◎" : "⌑"}</span><div class="slot-content"><strong>${escapeHTML(labels[slot.entity] || slot.entity)}</strong><small>${escapeHTML(slot.entity)} · ${escapeHTML(slot.raw_text || "нет фрагмента")}</small></div><div class="slot-value">${escapeHTML(slot.value)}<span class="slot-score">${percent(slot.score)}</span></div></div>`).join("") || '<p class="helper">Модель не нашла сущностей. Можно добавить их при разметке.</p>';
    const recent = readLocal("baikal-recent", []).filter(value => value !== text);
    writeLocal("baikal-recent", [text,...recent].slice(0,10)); renderRecent();
    $("save-ticket").disabled = !serviceStatus.es;
  } catch (error) { lastResult = null; message("analyze-error", error.message); }
  finally {
    analyzing = false; updateQuery(); $("analyze-button").innerHTML = 'Разобрать запрос <span aria-hidden="true">↗</span>';
    $("empty-result").classList.remove("loading");
  }
}
async function refreshStatus() {
  serviceStatus = await request("/api/status");
  $("connection-dot").className = "status-dot ok"; $("connection-label").textContent = "Сервер подключён";
  for (const option of $("mode").options) {
    option.disabled = !serviceStatus.modes.includes(option.value);
    option.title = serviceStatus.mode_errors?.[option.value] || "";
  }
  if (!serviceStatus.modes.includes($("mode").value)) $("mode").value = serviceStatus.modes.includes("2") ? "2" : serviceStatus.modes[0] || "2";
  $("model-label").textContent = serviceStatus.classifier ? `Локальная модель · ${serviceStatus.classifier.split(/[\\/]/).pop()}` : "Локальная модель недоступна";
  if (!serviceStatus.modes.length) message("analyze-error", "Не удалось загрузить модели. Проверьте журнал запуска сервера.");
  for (const [name, label] of [["es", "Elasticsearch"],["chroma","Chroma"]]) {
    $(`${name}-status`).className = `pill ${serviceStatus[name] ? "success" : "neutral"}`;
    $(`${name}-status`).textContent = `${label} · ${serviceStatus[name] ? "подключён" : "не подключён"}`;
  }
  document.querySelectorAll("[data-needs]").forEach(button => {
    button.disabled = button.dataset.needs === "both" ? !(serviceStatus.es && serviceStatus.chroma) : !serviceStatus[button.dataset.needs];
    if (button.disabled) button.title = "Подключите хранилище для этой операции";
  });
  updateQuery();
}
async function refreshWorkspace() {
  const category = $("annotation-category").value;
  workspaceData = await request("/api/workspace");
  const categoryEntries = Object.entries(workspaceData.categories).sort(([a],[b]) => Number(/^О\d+$/.test(b)) - Number(/^О\d+$/.test(a)));
  $("annotation-category").innerHTML = '<option value="">Выберите класс…</option>' + categoryEntries.map(([name,description]) => `<option value="${escapeHTML(name)}">${escapeHTML(name)}${description ? " · " + escapeHTML(description) : ""}</option>`).join("");
  if (workspaceData.categories[category] !== undefined) $("annotation-category").value = category;
  renderEntityButtons();
  $("annotation-count").textContent = exampleCount(workspaceData.annotations.length);
  const model = workspaceData.information_model;
  $("information-model-panel").hidden = !model;
  if (model) {
    $("information-model-summary").textContent = `${model.frames} категорий · ${model.entities} сущностей · ${exampleCount(model.training_phrases)} в модели. На проверке: ${exampleCount(model.pending)}.`;
    $("review-imported").disabled = !model.pending;
  }
  $("annotation-records").replaceChildren();
  if (!workspaceData.annotations.length) $("annotation-records").innerHTML = '<p class="helper">Сохранённые примеры появятся здесь. Нажмите на пример, чтобы проверить его ещё раз.</p>';
  for (const record of [...workspaceData.annotations].reverse()) {
    const button = document.createElement("button"); button.className = "record-button";
    button.append(document.createTextNode(record.text)); const meta = document.createElement("small");
    meta.textContent = `${record.category} · сущностей: ${record.spans.length}`; button.append(meta);
    button.onclick = () => loadAnnotation(record); $("annotation-records").append(button);
  }
  updateDatasets();
}
function renderEntityButtons() {
  const preferred = ["OBJECT_NAME","LOCATION","FEATURE","OBJECT_TYPE","MODALITY"];
  const available = workspaceData.frame_entities?.[$("annotation-category").value] || preferred;
  $("entity-buttons").replaceChildren();
  for (const entity of [...preferred.filter(name => available.includes(name)),...available.filter(name => !preferred.includes(name))]) {
    const button = document.createElement("button"); button.className = `entity-tag ${entityClass(entity)}`;
    button.textContent = labels[entity] || entity; button.title = entity;
    button.onmousedown = event => event.preventDefault(); button.onclick = () => addSpan(entity);
    $("entity-buttons").append(button);
  }
}
function renderAnnotation() {
  const text = $("annotation-text").value;
  highlight($("annotation-preview"),text || "Введите текст выше",annotationSpans);
  $("annotation-spans").replaceChildren();
  for (const [index, span] of annotationSpans.entries()) {
    const row = document.createElement("div"); row.className = "slot-row";
    row.innerHTML = `<span class="entity-tag ${entityClass(span.entity)}">${escapeHTML(labels[span.entity] || span.entity)}</span><div class="slot-content"><strong>${escapeHTML(sliceText(text,span.start,span.end))}</strong><small>Символы ${span.start}–${span.end}</small></div>`;
    const remove = document.createElement("button"); remove.className = "remove-span"; remove.textContent = "×"; remove.setAttribute("aria-label",`Убрать выделение ${sliceText(text,span.start,span.end)}`);
    remove.onclick = () => { annotationSpans.splice(index,1); $("reviewed").checked = false; renderAnnotation(); };
    row.append(remove); $("annotation-spans").append(row);
  }
  selectedSpan = null; $("selection-hint").textContent = "Выделите следующий фрагмент или сохраните разметку";
}
function loadAnnotation(record) {
  pendingAnnotationId = record.pending_id || null;
  $("annotation-text").value = record.text; $("annotation-category").value = record.category || "";
  annotationSpans = record.spans.map(span => ({...span})); $("reviewed").checked = false;
  $("annotation-fragment").value = ""; $("fragment-occurrence").replaceChildren();
  message("annotation-message", ""); renderAnnotation(); navigate("annotate");
  renderEntityButtons();
}
function captureSelection() {
  const selection = window.getSelection(), target = $("annotation-preview");
  if (!selection || selection.isCollapsed || !selection.rangeCount) return;
  const range = selection.getRangeAt(0);
  if (!target.contains(range.startContainer) || !target.contains(range.endContainer)) return;
  const prefix = range.cloneRange(); prefix.selectNodeContents(target); prefix.setEnd(range.startContainer, range.startOffset);
  const selected = range.toString(); const trimmed = selected.trim(); if (!trimmed) return;
  const leading = selected.length - selected.trimStart().length;
  const start = Array.from(prefix.toString()).length + Array.from(selected.slice(0,leading)).length;
  selectedSpan = {start, end:start + Array.from(trimmed).length};
  $("selection-hint").textContent = `Выделено: «${trimmed}». Выберите тип сущности.`;
}
function updateFragment() {
  const source = $("annotation-text").value, fragment = $("annotation-fragment").value.trim();
  $("fragment-occurrence").replaceChildren(); selectedSpan = null;
  if (!fragment) return;
  let at = source.indexOf(fragment), count = 0;
  while (at >= 0) {
    const start = Array.from(source.slice(0,at)).length;
    const option = new Option(`${++count}: …${source.slice(Math.max(0,at-15),at+fragment.length+15)}…`,String(start));
    $("fragment-occurrence").add(option); at = source.indexOf(fragment,at + fragment.length);
  }
  $("selection-hint").textContent = count ? "Фрагмент найден. Выберите тип сущности." : "Такой фрагмент не найден в тексте";
}
function addSpan(entity) {
  if (!selectedSpan) {
    const fragment = $("annotation-fragment").value.trim(), value = $("fragment-occurrence").value;
    if (fragment && value !== "") selectedSpan = {start:Number(value),end:Number(value)+Array.from(fragment).length};
  }
  if (!selectedSpan) { toast("Сначала выделите фрагмент или введите его в поле выбора без мыши"); return; }
  if (annotationSpans.some(span => selectedSpan.start < span.end && selectedSpan.end > span.start)) {
    toast("Это место уже размечено. Сначала уберите прежнее выделение."); return;
  }
  annotationSpans.push({...selectedSpan,entity}); annotationSpans.sort((a,b) => a.start-b.start);
  $("reviewed").checked = false; $("annotation-fragment").value = ""; $("fragment-occurrence").replaceChildren();
  renderAnnotation(); window.getSelection()?.removeAllRanges();
}
async function saveAnnotation() {
  const button = $("save-annotation"); button.disabled = true; message("annotation-message", "");
  try {
    const result = await request("/api/annotations",{text:$("annotation-text").value,category:$("annotation-category").value,spans:annotationSpans,reviewed:$("reviewed").checked,pending_id:pendingAnnotationId});
    pendingAnnotationId = null;
    message("annotation-message", result.information_model_updated ? "Пример сохранён в наборе данных и информационной модели. Веса пока не изменились." : "Проверенный пример сохранён. Веса модели пока не изменились.", "info");
    await refreshWorkspace();
  } catch (error) { message("annotation-message",error.message); }
  finally { button.disabled = false; }
}
function updateDatasets() {
  const task = $("train-task").value, previous = $("train-dataset").value;
  const datasets = workspaceData.datasets.filter(item => item.task === task);
  $("train-dataset").replaceChildren(...datasets.map(item => new Option(`${item.label} (${item.count})`, item.id)));
  if (datasets.some(item => item.id === previous)) $("train-dataset").value = previous;
  if (!datasets.length) $("train-dataset").add(new Option("Нет подходящих данных", ""));
  $("train-source").options[0].disabled = task === "cross_encoder";
  if (task === "cross_encoder") $("train-source").value = "base";
  const missing = task === "cross_encoder" ? workspaceData.cross_encoder_missing || [] : workspaceData.training_missing;
  message("training-dependencies", missing.length ? `Обучение пока недоступно: отсутствуют зависимости ${missing.join(", ")}. Установите пакет зависимостей обучения по инструкции в README.` : "", "warning");
  updateDatasetDescription();
}
function updateDatasetDescription() {
  const dataset = workspaceData.datasets.find(item => item.id === $("train-dataset").value);
  const missing = $("train-task").value === "cross_encoder" ? workspaceData.cross_encoder_missing || [] : workspaceData.training_missing;
  $("start-training").disabled = trainingActive || !dataset || dataset.count < 10 || missing.length > 0;
  $("dataset-description").textContent = dataset ? `${exampleCount(dataset.count)}. ${dataset.count < 10 ? "Для запуска нужно хотя бы 10. Добавьте примеры или выберите другой датасет." : "При запуске будет сохранена отдельная копия данных для воспроизводимости."}` : "Добавьте и проверьте примеры в разделе разметки.";
}
async function startTraining() {
  if (trainingActive) return;
  message("training-error", ""); trainingActive = true; updateDatasets();
  try {
    const job = await request("/api/training",{task:$("train-task").value,dataset_id:$("train-dataset").value,epochs:Number($("train-epochs").value),source:$("train-source").value});
    jobId = job.id; writeLocal("baikal-training", jobId); renderJob(job); scheduleJob();
  } catch (error) { trainingActive = false; updateDatasets(); message("training-error", error.message); }
}
function renderJob(job) {
  trainingActive = ["running","queued"].includes(job.status);
  const names = {queued:"Подготовка",running:"Идёт обучение",done:"Завершено",error:"Ошибка"};
  $("training-status").textContent = names[job.status] || job.status;
  $("training-status").className = `pill ${job.status === "done" ? "success" : job.status === "error" ? "error" : "running"}`;
  $("training-output").textContent = `Новая модель: ${job.output}`;
  const log = $("training-log"), nearBottom = log.scrollTop + log.clientHeight >= log.scrollHeight-50;
  log.textContent = job.logs.join("\n"); if (nearBottom) log.scrollTop = log.scrollHeight;
  updateDatasets();
}
function scheduleJob() {
  clearTimeout(jobTimer); if (trainingActive) jobTimer = setTimeout(pollJob,2000);
}
async function pollJob() {
  if (!jobId) return;
  try { renderJob(await request(`/api/training/${encodeURIComponent(jobId)}`)); scheduleJob(); }
  catch (error) {
    message("training-error",error.message); trainingActive = false; updateDatasets();
    // Не запускаем новое обучение при восстановлении сети: повторяется только чтение журнала.
    jobTimer = setTimeout(pollJob,8000);
  }
}
async function search(similar) {
  const query = $("search-query").value.trim(); if (!query) { toast("Введите текст для поиска"); return; }
  try {
    const data = await request(similar ? "/api/similar" : "/api/search",similar ? {text:query,mode:$("mode").value} : {query});
    $("search-results").replaceChildren();
    if (!data.results.length) $("search-results").textContent = "Ничего не найдено";
    for (const row of data.results) {
      const element = document.createElement("div"); element.className = "search-item";
      element.textContent = row.ticket_text || row.text || row._source?.ticket_text || "Запись";
      const details = document.createElement("pre"); details.textContent = JSON.stringify(row,null,2); element.append(details); $("search-results").append(element);
    }
  } catch (error) { $("search-results").textContent = error.message; }
}

document.querySelectorAll("[data-page]").forEach(button => button.onclick = () => navigate(button.dataset.page));
document.querySelectorAll("[data-example]").forEach(button => button.onclick = () => setQuery(button.dataset.example));
$("ticket-text").addEventListener("input", updateQuery); $("mode").addEventListener("change",updateQuery);
$("analyze-button").onclick = analyze;
document.addEventListener("keydown",event => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !$("page-analyze").hidden) {event.preventDefault(); if (!$("analyze-button").disabled) analyze();} });
$("correct-button").onclick = () => { if (lastResult) loadAnnotation({text:lastResult.text,category:lastResult.category,spans:spansFromResult(lastResult)}); };
$("download-result").onclick = () => {
  if (!lastResult) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult,null,2)],{type:"application/json"}));
  const link = document.createElement("a"); link.href = url; link.download = "query-analysis.json"; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
};
$("save-ticket").onclick = async () => {
  if (!lastResult) return;
  $("save-ticket").disabled = true;
  try { toast((await request("/api/save",{result_id:lastResult.result_id})).message); }
  catch (error) { toast(error.message); $("save-ticket").disabled = !serviceStatus.es; }
};
$("annotation-text").addEventListener("input",() => { annotationSpans = []; selectedSpan = null; $("reviewed").checked = false; $("annotation-fragment").value = ""; $("fragment-occurrence").replaceChildren(); message("annotation-message", ""); renderAnnotation(); });
$("annotation-category").addEventListener("change",() => {$("reviewed").checked = false; renderEntityButtons();});
document.addEventListener("selectionchange",captureSelection);
$("annotation-fragment").addEventListener("input",updateFragment);
$("clear-spans").onclick = () => {annotationSpans=[]; $("reviewed").checked = false; renderAnnotation();};
$("new-annotation").onclick = () => loadAnnotation({text:"",category:"",spans:[]});
$("save-annotation").onclick = saveAnnotation;
$("review-imported").onclick = async () => {
  const button = $("review-imported"); button.disabled = true;
  try {
    const data = await request("/api/information-model/pending");
    if (!data.item) {toast("Все импортированные фразы проверены"); return;}
    const item = data.item;
    loadAnnotation({...item, pending_id:item.id});
    const reasons = {missing_category:"В исходном BIO не было категории. Выберите её и проверьте выделения.",category_conflict:"Источники указывают разные категории. Выберите правильную.",annotation_conflict:"Разметка в источниках расходится. Проверьте все сущности.",invalid_bio:"Исходная BIO-разметка содержит ошибку. Разметьте фразу заново."};
    message("annotation-message",`${reasons[item.reason] || "Проверьте разметку."} Источник: ${item.sources[0]}`,"info");
  } catch (error) {toast(error.message);}
  finally {button.disabled = false;}
};
$("train-task").onchange = updateDatasets; $("train-dataset").onchange = updateDatasetDescription;
$("start-training").onclick = startTraining;
$("search-button").onclick = () => search(false); $("similar-button").onclick = () => search(true);
document.querySelectorAll("[data-api]").forEach(button => button.onclick = async () => {
  button.disabled = true;
  try { $("storage-output").textContent = JSON.stringify(await request(button.dataset.api,undefined,button.dataset.method),null,2); }
  catch (error) { $("storage-output").textContent = error.message; }
  finally { button.disabled = false; }
});
$("delete-button").onclick = async () => {
  const doc_id = $("delete-id").value.trim(); if (!doc_id) return;
  if (!confirm(`Удалить запись ${doc_id} из подключённых хранилищ?`)) return;
  try { $("storage-output").textContent = (await request("/api/delete",{doc_id})).message; }
  catch (error) { $("storage-output").textContent = error.message; }
};
async function initialize() {
  renderRecent(); updateQuery();
  const results = await Promise.allSettled([refreshStatus(),refreshWorkspace()]);
  results.forEach(result => { if (result.status === "rejected") {message("analyze-error",`Не удалось подключиться к серверу: ${result.reason.message}`); $("connection-label").textContent = "Нет связи"; $("connection-dot").className = "status-dot off";} });
  const page = location.hash.slice(1); if (titles[page]) navigate(page);
  jobId = readLocal("baikal-training", null); if (jobId) pollJob();
}
initialize();
