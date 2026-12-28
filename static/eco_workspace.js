"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const color = name => ["object","location","feature"][workspace.entities?.indexOf(name)%3] || "other";
const percent = value => `${Math.round(Number(value || 0) * 100)}%`;
const counted = (n, forms) => `${n} ${forms[n%100>=11&&n%100<=14?2:n%10===1?0:n%10>=2&&n%10<=4?1:2]}`;
const phrases = n => counted(n,["фраза","фразы","фраз"]);
const frames = n => counted(n,["фрейм","фрейма","фреймов"]);
const preparationTitles = {ner:"BIO для BERT-NER",classifier:"BERT-классификатор",cross_encoder:"Cross-Encoder",gliner:"Разметка GLiNER"};
const slotRankingTask = "cross_encoder_ranker";
const glinerTasks = {"gliner-intents":"GLiNER · намерения","gliner-slots":"GLiNER · сущности"};
const glinerPreparations = {
  "prepare-gliner-intents":["intents"],
  "prepare-gliner-slots":["slots"],
  "prepare-gliner-both":["intents","slots"]
};
const glinerFiles = {"intents.json":"Намерения", "span_automatic.json":"Сущности · автоматически", "span_reviewed.json":"Сущности · проверенные слои"};
const modelStateLabels = {compatible:"совместима, ожидает проверки",loaded:"загружена, ожидает проверки",
  ready:"проверена",unavailable:"недоступна",incompatible:"несовместима",
  load_error:"ошибка загрузки",processing_error:"ошибка обработки"};
const auditReasons = {UNKNOWN:"неизвестный слой",AMBIGUOUS:"неоднозначный слой",no_active_types:"нет активных слоёв",
  independent_test:"независимая выборка",conflicting_categories:"фраза относится к нескольким категориям",
  empty_or_too_long:"пустая или слишком длинная фраза",span_not_aligned_to_gliner_tokens:"граница внутри токена",
  too_many_active_types:"превышено число активных типов"};
const emptyWorkspace = () => ({datasets:[],preparation_jobs:[],training_datasets:[],training_missing:[]});
let workspace = emptyWorkspace();
let activeDomain = null, domainBusy = true;
let activeWorkspace = recalled("workspace") === "small-talk" ? "small-talk" : "domain";
let selectedBio = null, bioTimer, bioBusy = false, trainBusy = false, queryBusy = false;
let trainingJob = null, preferredBio = null, lastReportId = null;
let serviceStatus = {modes:[]};
let smallTalkStatus = {model_available:false};
let glinerAudit = null, lastTrainingTask = null;
let glinerGpuPrecision = "bf16";

function remember(key,value) {try {localStorage.setItem(`schema-assistant-${key}`,JSON.stringify(value));} catch {}}
function recalled(key) {try {return JSON.parse(localStorage.getItem(`schema-assistant-${key}`));} catch {return null;}}
function message(id,text,kind="error") {$(id).textContent=text; $(id).className=`notice ${kind}`; $(id).hidden=!text;}
function smallTalkWorkspace(){return activeWorkspace==="small-talk";}
function workspaceUrl(path){return smallTalkWorkspace()?"/api/small-talk"+path.slice(4):path;}
function workApi(path,body){return api(path,body,true);}
function trainingKey(){return `training-job-${smallTalkWorkspace()?"small-talk":activeDomain}`;}
function renderModelPaths(paths,labelModes={}){
  const rows=Object.entries(paths || {});
  $("analysis-models").hidden=!rows.length;
  $("analysis-model-paths").textContent=rows.map(([task,path])=>`${task}: ${path}`).concat(
    Object.entries(labelModes).map(([role,mode])=>`Метки (${role}): ${mode}`)).join("\n");
}
async function api(path,body,workspaceRequest=false) {
  const requestWorkspace=activeWorkspace;
  path=workspaceRequest?workspaceUrl(path):path;
  const response=await fetch(path,{method:body===undefined?"GET":"POST",headers:body===undefined?{}:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)});
  const data=await response.json().catch(()=>({}));
  if(workspaceRequest && requestWorkspace!==activeWorkspace)
    throw new Error("Рабочий набор изменился. Обновите данные.");
  if (!response.ok) throw new Error(Array.isArray(data.detail)?data.detail.map(item=>item.msg).join("; "):data.detail || `Ошибка сервера ${response.status}`);
  return data;
}
function navigate(page) {
  if (!["data","train","analyze"].includes(page)) page="data";
  document.querySelectorAll(".page").forEach(section=>section.hidden=section.id!==`page-${page}`);
  document.querySelectorAll("[data-page]").forEach(button=>{button.classList.toggle("active",button.dataset.page===page); if(button.dataset.page===page)button.setAttribute("aria-current","page");else button.removeAttribute("aria-current");});
  history.replaceState(null,"",`#${page}`);
}
function updateButtons() {
  for(const id of ["create-bio","prepare-classifier","prepare-cross-encoder"])$(id).disabled=domainBusy || bioBusy || !workspace.datasets[0]?.records || (id==="create-bio" && !workspace.ner_entities?.length);
  const glinerUnavailable=domainBusy || bioBusy || !workspace.datasets[0]?.records || !serviceStatus.gliner?.runtime?.ready;
  for(const [id,tasks] of Object.entries(glinerPreparations)){
    $(id).disabled=glinerUnavailable || (tasks.includes("slots") && !workspace.ner_entities?.length);
  }
  $("gliner-intent-label").disabled=glinerUnavailable;
  $("preparation-kind").disabled=bioBusy || domainBusy;
  $("workspace-select").disabled=bioBusy || trainBusy || queryBusy || domainBusy;
  $("refresh-data").disabled=bioBusy || trainBusy || domainBusy;
  const routing=$("analysis-pipeline").value;
  $("analyze-button").disabled=domainBusy || queryBusy || (routing==="small_talk" ? !smallTalkStatus.model_available : !$("analysis-classifier").value);
  $("analysis-pipeline").disabled=queryBusy || domainBusy;
  $("dialog-active").disabled=queryBusy || domainBusy;
}
async function refresh() {
  const [data,status,sharedStatus]=await Promise.all([
    workApi("/api/workspace"),api("/api/status?include_gliner=true"),
    api("/api/small-talk/status").catch(()=>({model_available:false}))
  ]);
  if(data.format!=="domain/schema.py-v1" || data.project!=="schema-assistant"){
    throw new Error("Сервер работает на прежней версии. Перезапустите сайт.");
  }
  workspace=data;
  serviceStatus=status;
  activeDomain=status.domain_id || data.domain_id;
  smallTalkStatus=sharedStatus;
  $("server-dot").className="status-dot ok"; $("server-label").textContent="Сервер подключён";
  const oldTask=$("train-task").value;
  const options=smallTalkWorkspace()?[new Option("Small Talk · Cross-Encoder","cross_encoder")]:
    [new Option("Классификатор запросов · BERT","classifier"),
     new Option("Cross-Encoder — классификация намерений","cross_encoder"),
     ...(workspace.training_datasets.some(row=>row.task===slotRankingTask)?
        [new Option("Cross-Encoder — ранжирование значений слотов",slotRankingTask)]:[]),
     ...Object.entries(glinerTasks).map(([task,label])=>new Option(label,task)),
     ...workspace.ner_entities.map(name=>new Option(`BERT-NER · ${name}`,name))];
  $("train-task").replaceChildren(...options);
  $("train-task").disabled=smallTalkWorkspace();
  const currentOption=$("train-source").querySelector('option[value="current"]');
  currentOption.textContent=smallTalkWorkspace()?"Предыдущая версия Small Talk":"Обученная модель";
  if([...$("train-task").options].some(option=>option.value===oldTask))$("train-task").value=oldTask;
  renderDataset();
  renderTraining();
  renderPreparationChoices();
  renderAnalysisAvailability();
  updateButtons();
}
function renderDataset() {
  const selected=workspace.datasets[0];
  const categories=Object.entries(selected?.categories || {});
  $("dataset-kind-title").textContent=smallTalkWorkspace()?"Категории":"Фреймы";
  $("frame-details-label").textContent=smallTalkWorkspace()?"Описания и исходные фразы":"Слоты и исходные фразы";
  $("dataset-details").textContent=!selected?"":smallTalkWorkspace()?
    `(${selected.frames}) · ${selected.records} положительных фраз · ${selected.negative_requests} предметных запросов`:
    `(${selected.frames}) · ${phrases(selected.records)}`;
  $("frame-grid").classList.toggle("small-talk",smallTalkWorkspace());
  document.querySelector(".preparation-actions").classList.toggle("small-talk",smallTalkWorkspace());
  $("create-bio").hidden=smallTalkWorkspace();
  $("prepare-classifier").hidden=smallTalkWorkspace();
  for(const id of Object.keys(glinerPreparations))$(id).hidden=smallTalkWorkspace();
  $("gliner-intent-label-field").hidden=smallTalkWorkspace();
  const glinerNote=serviceStatus.gliner?.errors?.runtime || serviceStatus.gliner?.runtime?.error || "";
  $("gliner-prep-note").textContent=glinerNote;
  $("gliner-prep-note").hidden=smallTalkWorkspace() || !glinerNote;
  $("frame-grid").innerHTML=categories.map(([name,count])=>`<li><strong>${esc(name)}</strong><span>${phrases(count)}</span></li>`).join("");
  $("frame-grid").hidden=!categories.length;
  $("frame-details").hidden=!categories.length;
  $("frame-list").replaceChildren();
  const download=$("download-schema");
  if(selected){
    download.href=workspaceUrl(`/api/datasets/${encodeURIComponent(selected.id)}/download`);
    download.removeAttribute("aria-disabled");
    if($("frame-details").open)renderFrameDetails();
  }else{
    download.removeAttribute("href");
    download.setAttribute("aria-disabled","true");
  }
}
function renderFrameDetails() {
  const target=$("frame-list");
  if(target.hasChildNodes())return;
  target.innerHTML=(workspace.datasets[0]?.frame_data || []).map(frame=>{
    const description=workspace.categories[frame.category];
    const slots=frame.slots.length?`<p class="frame-slots">${frame.slots.map(esc).join(", ")}</p>`:"";
    return `<article class="frame-item"><h3>${esc(frame.category)}${description?` · ${esc(description)}`:""}</h3>${slots}<ul>${frame.phrases.map(text=>`<li>${esc(text)}</li>`).join("")}</ul></article>`;
  }).join("");
}
function renderPreparationChoices(active=selectedBio?.kind || $("preparation-kind").value || recalled("preparation-kind")) {
  const kinds=new Set((workspace.preparation_jobs || []).map(job=>job.kind || "ner"));
  if(active && (bioBusy || selectedBio))kinds.add(active);
  const select=$("preparation-kind");
  select.replaceChildren(...[...kinds].map(kind=>new Option(preparationTitles[kind],kind)));
  if(kinds.has(active))select.value=active;
  $("preparation-picker").hidden=kinds.size<2;
}
function clearBio() {
  clearTimeout(bioTimer);selectedBio=null;bioBusy=false;lastReportId=null;
  $("bio-status").textContent="Ожидание";delete $("bio-status").dataset.state;
  $("bio-summary").textContent="";
  $("bio-log").textContent="";
  $("bio-log-details").hidden=true;
  $("bio-log-details").open=false;
  $("bio-results").hidden=true;
  glinerAudit=null;
  $("gliner-audit").open=false;
  message("bio-error","");
}
function renderReview(report) {
  const byEntity=report.report_version>=2;
  const pending=report.records.filter(row=>byEntity?row.review_entities?.length:row.needs_review);
  $("review-title").textContent=`Фразы для проверки (${pending.length})`;
  $("review-summary").textContent=byEntity?"Для каждой фразы указано, какие сущности требуют проверки.":"Эти фразы исключены из BIO-набора.";
  $("review-records").innerHTML=pending.slice(0,100).map(row=>{
    if(byEntity){
      const reasons=row.review_entities.map(name=>{
        const result=row.entity_results[name];
        let status=result.status==="UNKNOWN"?"недостаточно данных":"неоднозначная разметка";
        if(result.reference_mismatches?.length)status="расхождение с контрольной разметкой";
        return `${name}: ${status}`;
      });
      if(row.included_entities.length)reasons.push("Сохранено: "+row.included_entities.join(", "));
      return `<article class="review-item"><strong>${esc(row.category)}</strong><p>${esc(row.text)}</p><p class="review-reason">${esc(reasons.join(". "))}</p></article>`;
    }
    const reasons=[];
    if(row.unmatched_words?.length)reasons.push("Не найдены в словарях: "+row.unmatched_words.map(item=>item.text).join(", "));
    if(row.semantic_suggestions?.length)reasons.push("Возможные синонимы (требуют проверки): "+row.semantic_suggestions.map(item=>`${item.text} → ${item.alternatives.map(option=>`${option.value} [${option.entity}, близость ${option.similarity.toFixed(2)}]`).join(" / ")}`).join("; "));
    if(row.context_conflicts?.length)reasons.push("Контекстный разбор расходится со словарём: "+row.context_conflicts.map(item=>item.text).join(", "));
    if(row.ambiguities?.length)reasons.push("Неоднозначные сущности: "+row.ambiguities.map(item=>item.text).join(", "));
    if(row.overlaps?.length)reasons.push("Пересекающиеся выделения: "+row.overlaps.map(item=>item.text).join(", "));
    if(row.outside_frame_rules?.length)reasons.push("Несоответствие правилам фрейма: "+row.outside_frame_rules.map(item=>item.text).join(", "));
    if(row.conflicting_categories?.length)reasons.push("Противоречащие категории: "+row.conflicting_categories.join(", "));
    return `<article class="review-item"><strong>${esc(row.category)}</strong><p>${esc(row.text)}</p><p class="review-reason">${esc(reasons.join(". "))}</p></article>`;
  }).join("");
  if(pending.length>100)$("review-records").insertAdjacentHTML("beforeend",'<p class="helper">Остальные фразы находятся в скачиваемом отчёте.</p>');
}
async function renderBio(job) {
  selectedBio=job;bioBusy=["queued","running"].includes(job.status);
  const kind=job.kind || "ner";
  renderPreparationChoices(kind);remember("preparation-kind",kind);updateButtons();
  const entityMode=kind==="ner" && job.entity_examples!==undefined;
  const reviewCount=entityMode?job.entity_review_phrases:job.needs_review;
  const hasTrainingRows=entityMode?job.entity_examples>0:job.ready_records>0;
  const done=entityMode?(hasTrainingRows?"Наборы BIO готовы":"Нет примеров для обучения"):
    reviewCount?"Есть фразы для проверки":"Разметка готова";
  const names={queued:"Подготовка",running:"Идёт подготовка",done,error:"Ошибка"};
  $("bio-status").textContent=names[job.status] || job.status;
  $("bio-status").dataset.state=job.status;
  $("bio-summary").textContent=preparationTitles[kind];
  $("bio-log").textContent=job.logs || "";
  $("bio-log-download").href=workspaceUrl(`/api/preparations/${encodeURIComponent(job.id)}/log`);
  $("bio-log-details").hidden=!job.logs?.trim();
  $("bio-results").hidden=job.status!=="done";
  message("bio-error",job.status==="error"?job.error:"");
  $("gliner-output-field").hidden=kind!=="gliner";
  $("gliner-audit").hidden=kind!=="gliner";
  $("gliner-preparation-errors").hidden=true;
  if(job.status==="done"){
    if(kind==="gliner"){
      const select=$("gliner-output"),previous=select.value;
      const files=Object.keys(job.summary.sets);
      select.replaceChildren(...files.map(name=>new Option(`${glinerFiles[name]} · ${name}`,name)));
      if(files.includes(previous))select.value=previous;
      const errors=Object.entries(job.summary.errors || {});
      $("gliner-preparation-errors").hidden=!errors.length;
      $("gliner-preparation-errors").textContent=errors.map(([task,error])=>`${task==="intents"?"Намерения":"Сущности"}: ${error}`).join(" · ");
      $("review-panel").hidden=true;
      $("download-bio").href=workspaceUrl(`/api/preparations/${job.id}/download`);
      preferredBio=job.id;
      renderGLiNEROutput();
      return;
    }
    const ready=kind==="cross_encoder"?counted(job.ready_records,["пара","пары","пар"]):phrases(job.ready_records);
    const splits=job.summary?.splits;
    $("bio-counts").textContent=splits?
      `Пары: ${splits.train.pairs} для обучения, ${splits.validation.pairs} для валидации, ${splits.test.pairs} для теста`:entityMode?
      `В наборах сущностей: ${counted(job.entity_examples,["пример","примера","примеров"])} из ${phrases(job.ready_entity_phrases)}`:
      `В наборе: ${ready} · ${frames(job.frames)}`;
    $("bio-preview").textContent=JSON.stringify(job.preview || [],null,2);
    $("download-bio").href=workspaceUrl(`/api/preparations/${job.id}/download`);
    const filename=kind==="ner"?"annotation_report.json":kind==="classifier"?"dataset_classifier.json":"cross_encoder_dataset.json";
    $("download-report").href=workspaceUrl(`/api/preparations/${job.id}/files/${filename}`);
    $("download-report").textContent=kind==="ner"?"Скачать отчёт":"Скачать JSON";
    const stale=job.stale_dictionary || job.stale_source || job.stale_pipeline;
    message("bio-stale",stale?"Изменился источник или алгоритм подготовки. Создайте этот набор заново перед обучением.":"","warning");
    $("use-for-training").disabled=stale || !hasTrainingRows;
    $("review-panel").hidden=kind!=="ner" || !reviewCount;
    for(const format of ["csv","txt"]){
      const link=$("download-excluded-"+format);
      link.href=`/api/preparations/${job.id}/excluded?format=${format}`;
    }
    preferredBio=job.id;
    if(kind==="ner" && reviewCount && lastReportId!==job.id){
      const report=await workApi(`/api/preparations/${job.id}/report`);
      if(selectedBio?.id===job.id){renderReview(report);lastReportId=job.id;}
    }
  }
}
function renderGLiNEROutput(){
  const job=selectedBio, name=$("gliner-output").value;
  if(job?.kind!=="gliner" || !job.summary?.sets[name])return;
  const part=job.summary.sets[name];
  const stats=[`Исходных фраз: ${part.source_rows}`,`в наборе: ${part.rows}`];
  if(part.spans!==undefined)stats.push(`спанов: ${part.spans}`,`отрицательных меток: ${part.negative_labels}`);
  else stats.push(`Category.${part.label_mode}`);
  $("bio-counts").textContent=stats.join(" · ");
  $("bio-preview").textContent=JSON.stringify(job.previews?.[name] || [],null,2);
  $("download-report").href=workspaceUrl(`/api/preparations/${job.id}/files/${name}`);
  $("download-report").textContent="Скачать JSON";
  const stale=job.stale_dictionary || job.stale_source || job.stale_pipeline;
  message("bio-stale",stale?"Изменился источник или алгоритм подготовки. Создайте этот набор заново перед обучением.":"","warning");
  $("use-for-training").disabled=Boolean(stale || !part.rows);
  $("gliner-audit-note").textContent=(part.spans===undefined?"": "Неизвестные и неоднозначные слои исключены из меток записи. Полнота автоматически найденных упоминаний требует проверки. ");
  $("gliner-entity-stats").textContent=Object.entries(part.per_entity || {}).map(([entity,row])=>
    `${entity} · найдено слоёв: ${row.active_MATCHED || 0} · отсутствует: ${row.active_ABSENT || 0} · неизвестно: ${row.UNKNOWN || 0} · неоднозначно: ${row.AMBIGUOUS || 0}`).join("\n");
  if($("gliner-audit").open)loadGLiNERAudit().catch(error=>message("bio-error",error.message));
}
async function loadGLiNERAudit(){
  const id=selectedBio?.id;
  if(!id)return;
  if(glinerAudit?.id!==id){
    const report=await workApi(`/api/preparations/${id}/report`);
    if(selectedBio?.id!==id)return;
    glinerAudit={id,report};
  }
  const name=$("gliner-output").value, filter=$("gliner-audit-filter").value;
  const report=glinerAudit.report;
  const part=name==="intents.json"?report.intents:report.spans[name.replace("span_","").replace(".json","")];
  const rows=(part?.records || []).flatMap(row=>{
    const layers=Object.entries(row.layers || {}).filter(([,layer])=>layer.excluded || ["UNKNOWN","AMBIGUOUS"].includes(layer.status));
    const selected=layers.filter(([,layer])=>filter==="all" || layer.status===filter);
    const excluded=row.excluded && ["all","excluded"].includes(filter);
    if(!selected.length && !excluded)return [];
    const reasons=selected.map(([entity,layer])=>`${entity}: ${auditReasons[layer.excluded || layer.status] || layer.status}`);
    if(excluded)reasons.unshift(`Фраза исключена: ${auditReasons[row.excluded] || row.excluded}`);
    return [{text:row.text,reasons}];
  });
  $("gliner-audit-rows").innerHTML=rows.slice(0,100).map(row=>
    `<article class="review-item"><p>${esc(row.text)}</p><p class="review-reason">${esc(row.reasons.join(" · "))}</p></article>`).join("");
  const link=document.createElement("a");
  link.href=workspaceUrl(`/api/preparations/${id}/files/report.json`);
  link.textContent=`Полный отчёт JSON · записей по фильтру: ${rows.length}`;
  $("gliner-audit-rows").prepend(link);
}
async function pollBio(jobId) {
  try {
    const job=await workApi(`/api/preparations/${encodeURIComponent(jobId)}`);await renderBio(job);
    if(bioBusy)bioTimer=setTimeout(()=>pollBio(jobId),1200);else await refresh();
  }catch(error){bioBusy=false;updateButtons();message("bio-error",error.message);}
}
async function startPreparation(kind, options={}) {
  const dataset=workspace.datasets[0];
  if(bioBusy || domainBusy || !dataset)return;
  clearBio();bioBusy=true;renderPreparationChoices(kind);updateButtons();
  $("bio-status").textContent="Подготовка";
  $("bio-summary").textContent=preparationTitles[kind];
  try {const job=await workApi("/api/preparations",{kind,dataset_id:dataset.id,...options});await renderBio(job);await pollBio(job.id);}
  catch(error){bioBusy=false;updateButtons();message("bio-error",error.message);}
}
async function showPreparation() {
  clearBio();
  const kind=$("preparation-kind").value;
  const job=workspace.preparation_jobs.find(item=>(item.kind || "ner")===kind);
  if(job)await pollBio(job.id);
}
function renderTraining() {
  const previous=$("train-dataset").value,task=$("train-task").value;
  const rows=workspace.training_datasets.filter(row=>row.task===task);
  const pairTask=task==="cross_encoder" || task===slotRankingTask;
  const gliner=task in glinerTasks;
  $("gliner-train-main").hidden=$("gliner-train-options").hidden=!gliner;
  const gpuName=workspace.cuda_training?.device_name || serviceStatus.gliner?.runtime?.gpu;
  $("train-device").querySelector('option[value="cuda"]').textContent=gpuName?`GPU · ${gpuName}`:"GPU (CUDA)";
  if(gliner && !(lastTrainingTask in glinerTasks))$("train-epochs").value=5;
  if(!gliner && lastTrainingTask in glinerTasks)$("train-epochs").value=3;
  lastTrainingTask=task;
  $("train-dataset").replaceChildren(...rows.map(row=>new Option(`${row.name} · ${pairTask?counted(row.count,["пара","пары","пар"]):phrases(row.count)}`,row.id)));
  const preferred=rows.find(row=>row.bio_id===preferredBio);
  if(rows.some(row=>row.id===previous))$("train-dataset").value=previous;
  else if(preferred)$("train-dataset").value=preferred.id;
  if(!rows.length)$("train-dataset").add(new Option("Сначала подготовьте разметку",""));
  $("train-dataset").disabled=!rows.length;
  const currentAvailable=!gliner && Boolean(workspace.current_models?.[task]);
  $("train-source").querySelector('option[value="current"]').disabled=!currentAvailable;
  if(!currentAvailable)$("train-source").value="base";
  updateTrainingCount();
}
function trainingDeviceError(gliner){
  if(serviceStatus.training_device_selection!==true)
    return "На сервере загружена версия без выбора устройства. Перезапустите сервер после завершения текущего обучения.";
  const gpu=$("train-device").value==="cuda";
  if(gliner){
    const health=serviceStatus.gliner?.runtime;
    if(!health?.ready)return health?.error || "Не удалось загрузить GLiNER";
    if(gpu && !health.cuda)return "Для обучения GLiNER на GPU нужна CUDA. Устройство можно выбрать вручную.";
    if(gpu && !health.bf16 && glinerGpuPrecision==="bf16")return "GPU не поддерживает BF16. Выберите FP32.";
    return "";
  }
  if(gpu)return workspace.cuda_training?.ready?"":workspace.cuda_training?.error || "Проверка CUDA ещё не завершена";
  return workspace.training_missing.length?
    `Для CPU установите зависимости requirements.txt: ${workspace.training_missing.join(", ")}`:"";
}
function updateTrainingCount() {
  const row=workspace.training_datasets.find(item=>item.id===$("train-dataset").value);
  const notes=[];
  const gliner=$("train-task").value in glinerTasks;
  const cpu=$("train-device").value==="cpu";
  const precision=$("gliner-train-main").querySelector("select");
  precision.value=cpu?"fp32":glinerGpuPrecision;
  precision.disabled=cpu || trainBusy;
  const smoke=$("gliner-smoke");
  smoke.disabled=trainBusy;
  for(const field of document.querySelectorAll('[name="micro_batch"],[name="accumulation"]')){
    const limited=cpu && smoke.checked;
    if(limited && !field.dataset.saved){
      field.dataset.saved=field.value;
      field.value="1";
    }else if(!limited && field.dataset.saved){
      field.value=field.dataset.saved;
      delete field.dataset.saved;
    }
    field.disabled=limited || trainBusy;
  }
  $("train-device").disabled=domainBusy || trainBusy;
  const deviceError=trainingDeviceError(gliner);
  if(!gliner && row?.count<10)notes.push("Для обучения нужно хотя бы 10 записей.");
  if(row?.needs_review)notes.push(`Исключено из набора: ${phrases(row.needs_review)}.`);
  if(row?.negative_examples===0)notes.push("Подтверждённых отрицательных примеров нет.");
  $("train-count").textContent=notes.join(" ");
  $("train-count").hidden=!notes.length;
  message("training-dependencies",deviceError,"warning");
  $("start-training").disabled=domainBusy || trainBusy || !row || Boolean(deviceError) || (!gliner && row.count<10);
}
function clearTrainingJournal() {
  $("train-status").textContent="Обучение не запускалось";
  delete $("train-status").dataset.state;
  $("train-output").textContent="";
  $("train-log").textContent="";
  $("train-log-details").hidden=true;
  $("train-log-details").open=false;
  $("gliner-training-metrics").hidden=true;
}
function renderTrainingJob(job) {
  trainingJob=job.id;trainBusy=["queued","running"].includes(job.status);updateTrainingCount();updateButtons();
  $("train-status").textContent=({queued:"Подготовка",running:"Идёт обучение",done:"Завершено",error:"Ошибка"}[job.status] || job.status);
  $("train-status").dataset.state=job.status;
  $("train-output").textContent=[job.device_name && `Устройство: ${job.device_name}`,
    job.status==="done" && job.output && `Модель: ${job.output}`].filter(Boolean).join(" · ");
  $("train-log").textContent=(job.logs || []).join("\n");
  $("train-log-download").href=workspaceUrl(`/api/training/${encodeURIComponent(job.id)}/log`);
  $("train-log-details").hidden=!$("train-log").textContent.trim();
  if(job.status==="error")message("train-error",job.error || job.logs?.slice(-2).join(" ") || "Не удалось обучить модель");
  const isGLiNER=job.task in glinerTasks;
  $("gliner-training-metrics").hidden=!isGLiNER;
  if(isGLiNER){
    const phase={loading:"Загрузка модели",training:"Обучение",saving:"Сохранение модели"};
    const state=job.progress || {}, best=job.best_epoch || state.best_epoch;
    const finished=job.status==="done", smoke=Boolean(job.smoke);
    const epoch=state.current_epoch || state.epoch;
    $("gliner-training-phase").textContent=[finished?(smoke?"Техническая проба · один шаг оптимизатора":"Модель опубликована"):phase[state.phase],
      epoch?`Эпоха ${epoch} из ${smoke?1:job.epochs}`:"",
      best?`Лучшая эпоха: ${best}`:"",glinerFiles[job.dataset_file]].filter(Boolean).join(" · ");
    if(job.status==="error")message("train-error",job.logs?.slice(-2).join(" ") || "Не удалось обучить модель");
    $("gliner-f1-title").textContent=job.task==="gliner-intents"?"Macro F1":"Micro F1 · точные спаны";
    $("gliner-epoch-rows").innerHTML=(job.history || []).map(row=>`<tr><td>${esc(row.epoch)}</td>${["train_loss_per_target","validation_loss_per_target","validation_score"].map(key=>`<td>${Number(row[key]).toFixed(4)}</td>`).join("")}</tr>`).join("");
  }
}
async function pollTraining() {
  try {const job=await workApi(`/api/training/${encodeURIComponent(trainingJob)}`);renderTrainingJob(job);if(trainBusy)setTimeout(pollTraining,2000);else await refresh();}
  catch(error){trainBusy=false;updateTrainingCount();updateButtons();message("train-error",error.message);}
}
async function startTraining() {
  if($("start-training").disabled)return;
  message("train-error","");trainBusy=true;updateTrainingCount();updateButtons();
  const body={task:$("train-task").value,dataset_id:$("train-dataset").value,epochs:Number($("train-epochs").value),
    source:$("train-source").value,device:$("train-device").value};
  if(body.task in glinerTasks){
    body.gliner_options=Object.fromEntries([...document.querySelectorAll("#gliner-train-main [name], #gliner-train-options [name]")].map(field=>
      [field.name,field.tagName==="SELECT"?field.value:Number(field.value)]));
    body.gliner_options.smoke=$("gliner-smoke").checked;
    if(body.device==="cpu" && body.gliner_options.smoke){
      Object.assign(body.gliner_options,{precision:"fp32",micro_batch:1,accumulation:1});
    }
  }
  try {const job=await workApi("/api/training",body);renderTrainingJob(job);remember(trainingKey(),job.id);pollTraining();}
  catch(error){trainBusy=false;updateTrainingCount();updateButtons();message("train-error",error.message);}
}
async function restoreTraining(){
  const key=trainingKey(), id=recalled(key);
  if(!id)return;
  try{
    const job=await workApi(`/api/training/${encodeURIComponent(id)}`);
    if([...$("train-task").options].some(option=>option.value===job.task)){
      $("train-task").value=job.task;renderTraining();
      if([...$("train-dataset").options].some(option=>option.value===job.dataset_id)){
        $("train-dataset").value=job.dataset_id;updateTrainingCount();
      }
    }
    renderTrainingJob(job);
    if(trainBusy)setTimeout(pollTraining,2000);
  }catch{
    remember(key,null);
  }
}
function showAnalysis(result) {
  renderModelPaths(result.model_paths,result.label_modes);
  $("analysis-panel").hidden=false;
  $("analysis-empty").hidden=true;
  $("query-category").textContent=[result.category || "Класс не определён",result.category_description].filter(Boolean).join(" · ");
  $("query-confidence").textContent=result.result_status==="no_candidate"?"Модель не предложила категорию":
    result.score_kind==="relevance"?`Балл релевантности: ${Number(result.confidence).toFixed(3)}`:`Оценка модели: ${percent(result.confidence)}`;
  const text=result.text,points=Array.from(text),spans=[];
  const rank=entity=>workspace.entities?.indexOf(entity) ?? 0;
  for(const slot of [...result.slots].sort((a,b)=>rank(a.entity)-rank(b.entity))){
    let start=slot.start,end=slot.end;
    if(!Number.isInteger(start)||!Number.isInteger(end)||points.slice(start,end).join("")!==slot.raw_text){
      const at=slot.raw_text?text.indexOf(slot.raw_text):-1;if(at<0)continue;start=Array.from(text.slice(0,at)).length;end=start+Array.from(slot.raw_text).length;
    }
    if(!spans.some(span=>start<span.end&&end>span.start))spans.push({start,end,entity:slot.entity});
  }
  const fragment=document.createDocumentFragment();let cursor=0;
  for(const span of spans.sort((a,b)=>a.start-b.start)){fragment.append(document.createTextNode(points.slice(cursor,span.start).join("")));const mark=document.createElement("mark");mark.className=color(span.entity);mark.textContent=points.slice(span.start,span.end).join("");fragment.append(mark);cursor=span.end;}
  fragment.append(document.createTextNode(points.slice(cursor).join("")));$("query-highlight").replaceChildren(fragment);
  const methods={gliner:"GLiNER",bert:"BERT-NER",regex:"Regex",dictionary:"Словарь",rule:"Правила области"};
  const range=slot=>Number.isInteger(slot.start)&&Number.isInteger(slot.end)?`[${slot.start}, ${slot.end})`:"";
  $("query-slots").innerHTML=result.slots.map(slot=>`<div class="slot-row"><span class="entity-tag ${color(slot.entity)}">${esc(slot.entity)}</span><strong>${esc(slot.raw_text)}<small class="muted slot-origin">${esc([methods[slot.source],range(slot)].filter(Boolean).join(" · "))}</small></strong><div>${esc(slot.value)}<span class="slot-score">${percent(slot.score)}</span></div></div>`).join("");
  const valid=result.slots.filter(slot=>range(slot) && points.slice(slot.start,slot.end).join("")===slot.raw_text);
  $("query-spans").hidden=!valid.length;
  $("query-span-layers").innerHTML=valid.map(slot=>`<div class="review-item"><strong>${esc(slot.entity)} · ${range(slot)}</strong><p class="highlighted-text">${esc(points.slice(0,slot.start).join(""))}<mark class="${color(slot.entity)}">${esc(slot.raw_text)}</mark>${esc(points.slice(slot.end).join(""))}</p></div>`).join("");
}
function showRoutedAnalysis(result, routing) {
  $("analysis-route").hidden=true;
  $("small-talk-answer").hidden=true;
  $("small-talk-scores").hidden=true;
  $("small-talk-scores").open=false;
  if(routing==="domain"){showAnalysis(result);return;}
  const talk=result.small_talk;
  const scores=Object.entries(talk?.scores || {}).sort((a,b)=>b[1]-a[1]);
  $("small-talk-scores").hidden=!scores.length;
  $("small-talk-score-list").textContent=scores.map(([name,score])=>`${name} · ${score.toFixed(3)}`).join("\n");
  if(routing==="combined"){
    const reasons={active_dialog:"активный диалог",mixed:"смешанный запрос",
      multiple_segments:"несколько намерений",ambiguous:"неоднозначная оценка",
      model_missing:"Small Talk ещё не обучен",model_unavailable:"Small Talk недоступен",
      input_too_long:"Запрос превышает лимит Small Talk"};
    const destination=result.route==="small_talk"?"Small Talk":"предметная обработка";
    const note=reasons[result.reason];
    $("analysis-route").textContent=`Маршрут: ${destination}${note?` · ${note}`:""}`;
    $("analysis-route").hidden=false;
  }
  if(result.domain_result){showAnalysis(result.domain_result);return;}
  renderModelPaths({});
  $("analysis-panel").hidden=false;
  $("analysis-empty").hidden=true;
  $("query-highlight").replaceChildren();
  $("query-slots").replaceChildren();
  $("query-spans").hidden=true;
  $("query-category").textContent=result.domain_error?"Предметная модель недоступна":
    talk?.category_label || (talk?.message?"Small Talk недоступен":"Запрос отклонён как Small Talk");
  $("query-confidence").textContent=talk?.relevance==null?"":`Балл релевантности: ${talk.relevance.toFixed(3)}`;
  const answer=talk?.category==="IDENTITY" && talk.answer?"Я виртуальный помощник.":talk?.answer;
  $("small-talk-answer").textContent=result.domain_error || answer || talk?.message || "";
  $("small-talk-answer").hidden=!$("small-talk-answer").textContent;
}
function analysisPlaceholder(text) {
  $("analysis-panel").hidden=true;
  $("analysis-empty").hidden=false;
  $("analysis-note").textContent=text;
}
function renderAnalysisAvailability() {
  const routing=$("analysis-pipeline").value;
  $("subject-modes").hidden=routing==="small_talk";
  $("dialog-context").hidden=routing!=="combined";
  const errors=serviceStatus.model_errors || {};
  const gliner=serviceStatus.gliner || {};
  const classifier=$("analysis-classifier"),extractor=$("analysis-extractor");
  const oldClassifier=classifier.value,oldExtractor=extractor.value;
  const modelOption=(model,label=model.label)=>{
    const state=modelStateLabels[model.state];
    return new Option(state?`${label} · ${state}`:label,model.id);
  };
  const existing=[["2","BERT"],["ce","Cross-Encoder"]].map(([value,label])=>{
    const task=value==="2"?"classifier":"cross_encoder";
    const option=modelOption({id:value,state:serviceStatus.model_states?.[task]?.state},label);
    option.disabled=!serviceStatus.modes.includes(value);
    option.title=errors[task] || "";
    return option;
  });
  classifier.replaceChildren(...existing,...(gliner.classifiers || []).map(model=>modelOption(model)));
  const available=[...classifier.options].filter(option=>!option.disabled);
  classifier.value=available.some(option=>option.value===oldClassifier)?oldClassifier:available[0]?.value || "";
  extractor.replaceChildren(new Option("Текущий извлекатель","current"),...(gliner.extractors || []).map(model=>modelOption(model)));
  if([...extractor.options].some(option=>option.value===oldExtractor))extractor.value=oldExtractor;
  $("analysis-strategy-field").hidden=extractor.value==="current";
  const firstAvailable=available.length>0;
  const warnings=[];
  if(routing!=="small_talk"){
    for(const [task,warning] of Object.entries(serviceStatus.model_warnings || {})){
      warnings.push((({classifier:"BERT",cross_encoder:"Cross-Encoder"})[task] || task)+" — "+warning);
    }
    for(const [task,error] of Object.entries(gliner.errors || {})){
      if(error)warnings.push((task==="runtime"?"GLiNER":task)+" — "+error);
    }
    if(gliner.runtime?.error)warnings.push("GLiNER — "+gliner.runtime.error);
    if(!serviceStatus.modes.length && firstAvailable)warnings.push("Нет обученных классификаторов BERT и Cross-Encoder. Доступен GLiNER.");
  }
  if(routing==="combined" && !smallTalkStatus.model_available)warnings.push("Small Talk недоступен. Запрос обработает модель предметной области.");
  message("model-warnings",warnings.join(" "), "warning");
  if(!$("analysis-panel").hidden)return;
  if(routing==="small_talk")analysisPlaceholder(smallTalkStatus.model_available?
    `Small Talk · ${modelStateLabels[smallTalkStatus.model_state] || "ожидает проверки"}`:"Модель Small Talk ещё не обучена.");
  else if(firstAvailable)analysisPlaceholder("Ожидание запроса");
  else analysisPlaceholder(
    [errors.classifier && "BERT — "+errors.classifier,errors.cross_encoder && "Cross-Encoder — "+errors.cross_encoder]
      .filter(Boolean).join(". ") || "Для проверки сначала обучите модель.");
}
async function analyze() {
  if($("analyze-button").disabled)return;
  const mode=$("analysis-classifier").value || "2";
  const routing=$("analysis-pipeline").value;
  const text=$("query").value.trim();
  if(!text){message("analysis-error","Введите текст запроса");return;}
  queryBusy=true;
  $("subject-modes").disabled=true;
  updateButtons();
  message("analysis-error","");
  analysisPlaceholder("Проверка запроса…");
  try {
    const result=await api("/api/analyze",{text,mode,classifier:mode,extractor:$("analysis-extractor").value,
      slot_strategy:$("analysis-strategy").value,routing,dialog_active:routing==="combined" && $("dialog-active").checked});
    showRoutedAnalysis(result,routing);
  } catch(error) {
    analysisPlaceholder("Проверка не завершилась");
    message("analysis-error",error.message);
  } finally {
    queryBusy=false;
    $("subject-modes").disabled=false;
    try {
      [serviceStatus,smallTalkStatus]=await Promise.all([
        api("/api/status?include_gliner=true"),api("/api/small-talk/status")
      ]);
      renderAnalysisAvailability();
    } catch {}
    updateButtons();
  }
}
async function reloadWorkspace() {
  domainBusy=true;
  updateButtons();
  updateTrainingCount();
  message("workspace-error","");
  try {
    await refresh();
    await showPreparation();
  } catch(error) {
    message("workspace-error",error.message);
  } finally {
    domainBusy=false;
    updateButtons();
    updateTrainingCount();
  }
}
document.querySelectorAll("[data-page]").forEach(button=>button.onclick=()=>navigate(button.dataset.page));
$("create-bio").onclick=()=>startPreparation("ner");
$("prepare-classifier").onclick=()=>startPreparation("classifier");
$("prepare-cross-encoder").onclick=()=>startPreparation("cross_encoder");
for(const [id,tasks] of Object.entries(glinerPreparations)){
  $(id).onclick=()=>startPreparation("gliner",{gliner_tasks:tasks,intent_label_mode:$("gliner-intent-label").value});
}
$("gliner-output").onchange=renderGLiNEROutput;
$("gliner-audit").ontoggle=()=>{
  if($("gliner-audit").open)loadGLiNERAudit().catch(error=>message("bio-error",error.message));
};
$("gliner-audit-filter").onchange=()=>loadGLiNERAudit().catch(error=>message("bio-error",error.message));
$("preparation-kind").onchange=()=>showPreparation().catch(error=>message("bio-error",error.message));
$("refresh-data").onclick=reloadWorkspace;
$("frame-details").ontoggle=()=>{if($("frame-details").open)renderFrameDetails();};
$("use-for-training").onclick=()=>{
  preferredBio=selectedBio?.id;
  const kind=selectedBio?.kind || "ner";
  const prepared=workspace.training_datasets.filter(row=>row.bio_id===preferredBio);
  const gliner=prepared.find(row=>kind==="gliner" && row.filename===$("gliner-output").value);
  $("train-task").value=kind==="ner"?
    (prepared.find(row=>row.count>=10)?.task || prepared[0]?.task || workspace.ner_entities[0] || "classifier"):gliner?.task || kind;
  renderTraining();
  if(gliner){$("train-dataset").value=gliner.id;updateTrainingCount();}
  navigate("train");
};
$("train-task").onchange=renderTraining;
$("train-device").onchange=updateTrainingCount;
$("gliner-smoke").onchange=updateTrainingCount;
$("gliner-train-main").querySelector("select").onchange=event=>{
  glinerGpuPrecision=event.target.value;updateTrainingCount();
};
$("train-dataset").onchange=updateTrainingCount;
$("training-form").onsubmit=event=>{event.preventDefault();startTraining();};
$("analysis-form").onsubmit=event=>{event.preventDefault();analyze();};
$("analysis-classifier").onchange=updateButtons;
$("analysis-extractor").onchange=()=>{$("analysis-strategy-field").hidden=$("analysis-extractor").value==="current";};
$("analysis-pipeline").onchange=()=>{
  message("analysis-error","");
  analysisPlaceholder("Ожидание запроса");
  renderAnalysisAvailability();
  updateButtons();
};
document.addEventListener("keydown",event=>{
  if((event.ctrlKey||event.metaKey)&&event.key==="Enter"&&!$("page-analyze").hidden){
    event.preventDefault();
    analyze();
  }
});
function changeWorkspace() {
  workspace=emptyWorkspace();
  serviceStatus={modes:[]};
  smallTalkStatus={model_available:false};
  preferredBio=null;
  trainingJob=null;
  $("frame-details").open=false;
  renderDataset();
  clearBio();
  renderPreparationChoices();
  clearTrainingJournal();
  renderTraining();
  renderAnalysisAvailability();
  analysisPlaceholder("Загрузка моделей…");
  message("train-error","");
  message("analysis-error","");
  return reloadWorkspace().then(restoreTraining);
}
$("workspace-select").onchange=()=>{
  if(domainBusy || bioBusy || trainBusy || queryBusy){$("workspace-select").value=activeWorkspace;return;}
  activeWorkspace=$("workspace-select").value;
  remember("workspace",activeWorkspace);
  return changeWorkspace();
};
async function initialize(){
  $("workspace-select").value=activeWorkspace;
  navigate(location.hash.slice(1));
  await reloadWorkspace();
  await restoreTraining();
  if(!$("server-dot").classList.contains("ok")){
    $("server-dot").className="status-dot off";
    $("server-label").textContent="Нет связи";
  }
}
initialize();
