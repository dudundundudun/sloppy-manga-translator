// Run from the workspace root with node crates/miko-server/tests/reliability-ui.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ui = fs.readFileSync("web_studio.html", "utf8");
require("./retouch-bars.cjs");
for (const match of ui.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) new vm.Script(match[1]);
for (const name of ["background","content","grant"]) new vm.Script(fs.readFileSync("extension/" + name + ".js", "utf8"));
const ids = [...ui.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi,"").matchAll(/\sid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);

{
  const ctx = {};
  vm.runInNewContext(excerpt("function qualitySummary(", "function renderChapterNames("), ctx);
  assert(!ctx.qualitySummary({}).includes("undefined"));
  assert.match(ctx.qualitySummary({quality_run:{checked:0,corrected:0,review_errors:0,memory_retries:2,memory_pause:"726 МиБ"}}),/повторов после нехватки памяти 2.*726 МиБ/);
  const s = ctx.qualitySummary({recovered:1,quality_run:{checked:12,corrected:3,review_errors:0,
    memory:{starts:2,adjustments:1,min_vram_mib:0,min_ram_mib:545,below_target:6,samples:8,critical_samples:2}}});
  assert.match(s,/вычитано 12.*VRAM 0 МиБ.*6 из 8.*критических 2.*545 МиБ/);
}
function excerpt(start, end) {
  const a=ui.indexOf(start), b=ui.indexOf(end,a+1);
  assert(a>=0 && b>a,start);
  return ui.slice(a,b);
}
{
  const setup = {};
  vm.runInNewContext(excerpt("function deviceQueueText(", "function renderRustSetupData("), setup);
  const failed = setup.modelCheckText({filename:"a.onnx", present:true, checksum_ok:false, error:"повреждён"});
  assert.match(failed, /SHA-256 ошибка.*запуск —.*повреждён/);
  assert.match(setup.modelCheckText({present:true, checksum_ok:true, inference_ok:true, provider:"CPUExecutionProvider",
    fallback_reason:"CUDA unavailable"}), /запуск ✓.*CPU.*CUDA unavailable/);
  assert.match(setup.deviceQueueText({owner:"Глава",queued:["Страница","Выгрузка"]}), /Глава.*Страница.*2/);
}
// Type a key for A, then change the path, preset, port and scheme before saving.
{
  const fields = new Map();
  function getElementById(id) {
    if (!fields.has(id)) fields.set(id, {value:"", dataset:{}, style:{}});
    return fields.get(id);
  }
  const form = {URL, window:{}, document:{getElementById}};
  vm.runInNewContext(excerpt("    function providerOrigin(", "    function selectDetectedCloudModel("), form);
  const url = getElementById("inp-unsloth-url");
  const key = getElementById("inp-api-key");
  const quick = getElementById("rs-quick-api-key");
  url.value = "https://GATEWAY.example:443/v1";
  form.updateApiKeyStatusUi(true, "***", url.value);
  for (const field of [key, quick]) {
    field.value = "fake-a";
    form.bindKeyDraft(field);
  }
  url.value = "https://gateway.example/v2";
  form.syncProviderDraft();
  assert.equal(key.value,"fake-a");
  assert.equal(form.window._serverHasApiKey,true);
  url.value = "https://gateway.example:8443/v2";
  form.syncProviderDraft();
  assert.equal(key.value,"");
  assert.equal(quick.value,"");
  assert.equal(form.window._serverHasApiKey,false);
  assert.match(getElementById("api-key-saved-status").textContent,/удалится/);
  key.value = "fake-b";
  form.bindKeyDraft(key);
  form.syncProviderDraft();
  assert.equal(key.value,"fake-b");
  url.value = "http://gateway.example:8443/v2";
  form.syncProviderDraft();
  assert.equal(key.value,"");
  assert.equal(form.providerOrigin("https://key@bad.example/v1"),"");
  assert.match(excerpt("    function selectCloudProviderPreset(", "    function selectDeepSeekPreset("), /syncProviderDraft\(\)/);
}
const editor = excerpt("    let folderInspectSeq =", "    async function selectPage(")
  + excerpt("    function saveEditedPageTranslation(", "    /* ==================== VIEW MODES")
  + excerpt("    function syncInputsToCurrentBlocks(", "    function copyRomajiToTranslation(");
const noop=()=>{};
const elements = new Map();
const page = { source_path:"src/1.png",dest_path:"out/1.png",rel_path:"1.png",version:{revision:3,history:[]} };
const ctx = {
  document:{getElementById(id) {
    if (!elements.has(id)) elements.set(id,{checked:false,value:"",classList:{contains:()=>false}});
    return elements.get(id);
  }},
  selectedPage:page,currentBlocks:[{id:1,translated_text:"",is_deleted:false}],folderPages:[page],
  hasPendingUnsavedPageEdits:true,isSavingEdits:false,clientEditRevision:1,
  currentFolder:"src",targetLang:"en",popupBlockId:null,overflowMode:"shrink",pendingAutoSaveAfterCurrent:false,
  globalDefaultFont:"",globalFontScalePct:100,uiSettings:{auto_save_after_idle:false},
  idleAutoSaveTimer:0,bgPadSettleTimer:0,angleSettleTimer:0,dilateLiveTimer:0,wheelSettleTimer:0,textHistoryDebounceTimer:0,
  cancelIdleAutoSaveTimer:noop,cancelPageScopedTimers:noop,renderBlocksEditor:noop,renderPagesListItems:noop,
  sayMiko:noop,updateTranslatedImageSmoothly:noop
};
vm.runInNewContext(editor,ctx);

async function testEditor(){
  const response = (ok, version) => ({ ok, json:async()=>({detail:"conflict",saved_output_path:page.dest_path,
    version:{revision:version,history:[],missing_blocks:1},blocks:[{id:1,translated_text:"",is_deleted:false}]}) });
  ctx.fetch=async (path,{body})=>{
    assert.equal(path,"/save_edited_page");
    assert.equal(JSON.parse(body).expected_revision,3);
    assert.equal(JSON.parse(body).blocks[0].is_deleted,false);
    return response(false,4);
  };
  assert.equal(await ctx.flushPendingPageSaveBeforeLeave(),false);
  assert.equal(ctx.hasPendingUnsavedPageEdits,true);
  assert.equal(page.version.revision,3);
  assert.equal(ctx.document.getElementById("page-conflict").hidden,false);
  let resolve;
  ctx.fetch=()=>new Promise(r=>{resolve=r});
  const writing=ctx.saveEditedPageTranslation();
  ctx.clientEditRevision++;
  ctx.currentBlocks[0].translated_text="Edit during save";
  resolve(response(true,4));
  await writing;
  assert.equal(page.version.revision,4);
  assert.equal(ctx.hasPendingUnsavedPageEdits,true);
  assert.equal(ctx.currentBlocks[0].translated_text,"Edit during save");
  ctx.fetch=async (path,{body})=>{
    assert.equal(JSON.parse(body).expected_revision,4);
    return response(true,5);
  };
  assert.equal(await ctx.flushPendingPageSaveBeforeLeave(),true);
  assert.equal(ctx.hasPendingUnsavedPageEdits,false);
  assert.equal(page.version.revision,5);
  assert.equal(page.is_translated,false);
  const other={...page,source_path:"other/1.png"};
  const first=ctx.capturePageRequest();
  ctx.selectedPage=other;
  ctx.currentFolder="other";
  const current=ctx.capturePageRequest();
  const result=(revision, text)=>({version:{revision,history:[]},blocks:[{translated_text:text}]});
  assert.equal(ctx.acceptPageResponse(current,result(6,"Second")),true);
  assert.equal(ctx.acceptPageResponse(first,result(7,"First")),false);
  assert.equal(other.version.revision,6);
  assert.equal(page.blocks[0].translated_text,"First");
  const stale=ctx.capturePageRequest();
  ctx.targetLang="ru";
  assert.equal(ctx.acceptPageResponse(stale,result(8,"Wrong language")),false);
  ctx.targetLang="en";
  other.version.revision++;
  assert.equal(ctx.acceptPageResponse(stale,result(8,"Stale revision")),false);
  const edits=ctx.capturePageRequest();
  ctx.clientEditRevision++;
  assert.equal(ctx.acceptPageResponse(edits,result(8,"Stale edits")),false);
  const writes=[];
  const reports={...ctx,URLSearchParams,navigator:{clipboard:{writeText:async text=>writes.push(text)}}};
  vm.runInNewContext(excerpt("    let diagnosticsSeq =", "    async function openLogsFolderInStudio(")
      + excerpt("    async function viewChapterTranslationReport(", "    async function openChapterReportInNotepad("),reports);
  let data={report_text:"   ",anonymous_text:""};
  reports.fetch=async()=>({ok:true,json:async()=>data});
  await reports.viewChapterTranslationReport();
  await reports.copyDiagnosticsReportToClipboard(true);
  await reports.copyDiagnosticsReportToClipboard();
  assert.deepEqual(writes,[]);
  data={report_text:"run #1",anonymous_text:"anonymous"};
  await reports.viewChapterTranslationReport();
  assert.deepEqual(writes,[]);
  await reports.copyDiagnosticsReportToClipboard(true);
  await reports.copyDiagnosticsReportToClipboard();
  reports.currentFolder="moved";
  await reports.copyDiagnosticsReportToClipboard(true);
  assert.deepEqual(writes,["run #1","anonymous"]);
}

async function testChapterEditor(){
  const fields = new Map();
  function field(id){
    if (!fields.has(id)) fields.set(id,{value:"",checked:false,classList:{toggle:noop},replaceChildren:noop});
    return fields.get(id);
  }
  const book = {book_md:'version\n=== 1.png ===\n[1] "Yes"',bilingual_txt:'version\n=== 1.png ===\n[1] "はい" || "Yes"',
    bilingual_json:{version:"version",total_pages:1,total_blocks:1}};
  const changes={matches:[{page_rel_path:"1.png",page_index:1,block_id:1,before_text:"Yes",after_text:"$50"}],
    affected_pages_count:1,matches_count:1,preview_id:"preview",failed_pages:[]};
  let apply=false, posted=[],displays=0;
  const doc={
    getElementById:field,body:{append:noop},
    createElement:()=>({style:{},append:noop,remove:noop,querySelector(){return this},
      showModal(){displays++;this.returnValue=apply?"apply":"cancel";this.onclose()}})
  };
  const studio={document:doc,currentChapterBookData:{view_mode:"md"},currentFolder:"one",targetLang:"en",
    clientEditRevision:0,URLSearchParams,confirm:()=>true,sayMiko:noop,flushPendingPageSaveBeforeLeave:async()=>true,
    inspectCurrentFolder:noop,fetch:async (path,opts)=>{
      if (!opts) return {ok:true,json:async()=>book};
      const body=JSON.parse(opts.body);
      posted.push(body);
      const reply=body.dry_run ? changes : {...changes,book:{...book,book_md:book.book_md.replace("Yes","$50")},
        updated_blocks_count:1,rerendered_pages_count:1};
      return {ok:true,json:async()=>reply};
    }};
  vm.runInNewContext(excerpt("    let bookSeq =", "    async function viewChapterTranslationReport(")
    +excerpt("    let findSeq =", "    function openSettingsOnTab(")
    +excerpt("    function escapeHtml(", "    function safeCssColor("),studio);
  await studio.loadChapterBookPanel();
  const area=field("chapter-book-textarea");
  assert.equal(area.value,book.book_md);
  await studio.loadBookFile({files:[{name:"old.md",text:async()=>"outdated\n"}]});
  assert.equal(area.value,book.book_md);
  const draft=book.book_md.replace("Yes","$50");
  await studio.loadBookFile({files:[{name:"book.md",text:async()=>draft}]});
  assert.equal(area.value,draft);
  await studio.importEditedChapterBookAndRerender();
  assert.deepEqual(posted.map(x=>x.dry_run),[true]);
  apply=true;
  await studio.importEditedChapterBookAndRerender();
  assert.equal(displays,2);
  assert.deepEqual(posted.map(x=>x.dry_run),[true,true,false]);
  assert.equal(posted[2].book_text,draft);
  assert.equal(posted[2].preview_id,"preview");
  assert.equal(studio.bookChanged(),false);
  field("inp-find-text").value="Yes";
  field("inp-replace-text").value="$50";
  await studio.runFolderFindReplace(false);
  assert.match(field("find-replace-results-list").innerHTML,/\$50/);
  await studio.runFolderFindReplace(false);
  assert.deepEqual(posted.slice(3).map(x=>x.dry_run),[true,false]);
  assert.equal(posted[4].preview_id,"preview");
  let finish;
  studio.fetch=async()=>({ok:true,json:()=>new Promise(resolve=>{finish=resolve})});
  const slow=studio.loadChapterBookPanel();
  await new Promise(resolve=>setImmediate(resolve));
  studio.currentFolder="two";
  finish(book);
  await slow;
  assert.equal(area.value,draft);
}

async function testExtension(){
  const calls=[], ignored={addListener(){}};
  let handle, mode="cancel", id=0;
  const chrome = {action:{onClicked:ignored}, commands:{onCommand:ignored}, runtime:{id:"test", onMessage:{addListener(fn){handle=fn}}}};
  const fetch=async (url,options)=>{
    const endpoint=new URL(url);
    assert.equal(endpoint.pathname,"/translate/jobs");
    calls.push({id:endpoint.searchParams.get("id"),method:options.method});
    if(options.method==="POST"){
      assert.equal(options.headers["Content-Type"],"application/octet-stream");
      const b=options.body, n=new DataView(b.buffer).getUint32(0,true);
      const header=JSON.parse(new TextDecoder().decode(b.slice(4,4+n)));
      assert.equal(header.chapter_title,"漫画");
      assert.equal(header.lang,"ko");
      assert.equal(header.reading_direction,"ltr");
      assert.equal(header.image,undefined);
      assert.deepEqual([...b.slice(n+4)],[0,1,255]);
      if(mode==="cancel") return new Promise((_,reject)=>options.signal.addEventListener("abort",()=>reject(Object.assign(new Error("cancel"),{name:"AbortError"}))));
      if(mode==="lost") throw Error("POST accepted, connection lost");
    }
    return {ok:true,status:options.method==="DELETE"?204:200,headers:{get:()=>"application/json"},
      json:async()=>options.method==="POST"?{status:"running"}:{blocks_count:3}};
  };
  const bg={chrome,fetch,setTimeout,clearTimeout,AbortController,console:{error(){}},TextEncoder,atob,Blob,
    crypto:{randomUUID:()=>"fake-image-job-000"+(++id)}};
  vm.runInNewContext(fs.readFileSync("extension/background.js","utf8"),bg);
  const send=msg=>new Promise(resolve=>handle(msg,{id:"test",tab:{id:7}},resolve));
  const msg={action:"TRANSLATE_IMAGE",requestId:"img",imageBase64:"data:image/png;base64,AAH/",chapterTitle:"漫画",lang:"ko",readingDirection:"ltr"};
  const request=send(msg);
  await new Promise(resolve=>setImmediate(resolve));
  const cancel=await send({action:"CANCEL_TRANSLATE",requestId:"img"});
  assert.equal(cancel.data.cancelled,1);
  assert.equal((await request).ok,false);
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(calls.map(c=>c.method),["POST","DELETE"]);
  for(mode of ["lost","normal"]){
    calls.length=0;
    const reply=await send(msg);
    assert.equal(reply.data.blocks_count,3);
    await new Promise(resolve=>setImmediate(resolve));
    assert.deepEqual(calls.map(c=>c.method),["POST","GET","DELETE"]);
    assert.equal(new Set(calls.map(c=>c.id)).size,1);
  }
  let cancelled=false;
  const piece=new Uint8Array(1024*1024);
  const reader={read:async()=>({value:piece}),cancel:async()=>{cancelled=true},releaseLock(){}};
  await assert.rejects(bg.readLimitedImage({headers:{get:()=>null},body:{getReader:()=>reader}}),/25 МиБ/);
  assert.equal(cancelled,true);
}
async function testReadings() {
  const fields=new Map(), calls=[], alerts=[];
  const block={id:1,original_text:"東京",translated_text:"Tokyo",romaji_text:"東京"};
  let counter=1;
  const reader={
    document:{getElementById(key){if(!fields.has(key))fields.set(key,{value:"ollama::reader"});return fields.get(key);}},
    selectedPage:{source_path:"ch/1.png"},currentBlocks:[block],currentFolder:"ch",targetLang:"en",
    popupBlockId:null,clientEditRevision:0,hasPendingUnsavedPageEdits:false,showRomaji:false,
    sayMiko:msg=>alerts.push(msg),pushPageHistorySnapshot:noop,syncInputsToCurrentBlocks:noop,
    updateRomajiButtonState:noop,renderBlocksEditor:noop,capturePageRequest:()=>counter,
    pageRequestCurrent:id=>id===counter,
    fetch:async(path,{body})=>{
      assert.equal(path,"/page_romaji");
      const {use_llm}=JSON.parse(body);
      calls.push(use_llm);
      return {ok:true,json:async()=>({blocks:[{...block,romaji_source:use_llm?"local":"kana",romaji_text:use_llm?"toukyou":"東京"}],total:1,unread:use_llm?[]:[{id:1,characters:"東京"}]})};
    }
  };
  vm.runInNewContext(excerpt("    function unreadRomaji(", "    /* ==================== STEP 2: UNIVERSAL PAGE HISTORY"),reader);
  await reader.requestAiRomajiForPage(false);
  assert.match(reader.romajiCaption(block),/Остались знаки/);
  assert.match(alerts.at(-1),/Прочитано 0 из 1/);
  const late=reader.requestAiRomajiForPage(true);
  counter++;
  await late;
  assert.equal(block.romaji_text,"東京");
  await reader.requestAiRomajiForPage(true);
  assert.equal(block.romaji_text,"toukyou");
  assert.equal(block.translated_text,"Tokyo");
  assert.equal(reader.romajiCaption(block),"Локальная модель");
  assert.deepEqual(calls,[false,true,true]);
}
async function testChapterFont() {
  const requests=[];
  const form={
    currentFolder:"fixture",targetLang:"en",isJobRunning:false,overflowMode:"fit",
    flushPendingPageSaveBeforeLeave:async()=>true,inspectCurrentFolder:noop,sayMiko:noop,
    document:{getElementById:id=>({value:({"tb-font-scale-rng":"125","tb-global-font-sel":"sample.ttf"})[id]})},
    fetch:async (path,options)=>{
      requests.push([path,JSON.parse(options.body)]);
      return {ok:true,json:async()=>({failed_pages:[],skipped_pages_count:1,rerendered_pages_count:2})};
    }
  };
  vm.runInNewContext(excerpt("    async function applyToolbarFontToWholeChapter()", "    function closeChapterQaModal("),form);
  await form.applyToolbarFontToWholeChapter();
  assert.deepEqual(requests.map(([path])=>path),["/folder_render"]);
  assert.equal(requests[0][1].font_scale_pct,125);
  assert.equal(requests[0][1].default_font,"sample.ttf");
  form.flushPendingPageSaveBeforeLeave=async()=>false;
  await form.applyToolbarFontToWholeChapter();
  assert.equal(requests.length,1);
}
async function testSavedPage() {
  const selected={source_path:"src/1.png",dest_path:"out/1.png",version:{revision:8}};
  const target={source_path:"src/2.png",dest_path:"out/2.png",version:{revision:3},
    has_saved_blocks:true,is_translated:true,dest_exists:true};
  const errors=[];
  let finish;
  const data={
    document:{getElementById:()=>null},sayMiko:msg=>errors.push(msg),
    currentFolder:"src",targetLang:"en",clientEditRevision:0,hasPendingUnsavedPageEdits:false,
    selectedPage:selected,folderPages:[selected,target],navigationSeq:1,
    fetch:(path,{body})=>{
      assert.equal(path,"/page_blocks");
      assert.deepEqual(JSON.parse(body),{source_path:"src/2.png",source_dir:"src",target_lang:"en",saved_only:true});
      return new Promise(resolve=>{finish=resolve;});
    }
  };
  vm.runInNewContext(excerpt("    function samePage(", "    const latestPageRequest =")
    + excerpt("    let savedPageLoad =", "    async function selectPage("),data);
  const ok={ok:true,json:async()=>({blocks:[{id:2}],applied:{active_model:"test"},version:{revision:3,history:[]}})};
  let reading=data.loadSavedPage(target,1);
  data.navigationSeq++;
  finish(ok);
  assert.equal(await reading,false);
  reading=data.loadSavedPage(target,2);
  data.clientEditRevision++;
  finish(ok);
  assert.equal(await reading,false);
  reading=data.loadSavedPage(target,2);
  finish({ok:false,json:async()=>({detail:"source changed"})});
  assert.equal(await reading,false);
  assert.deepEqual(errors,["source changed"]);
  assert.equal(target.blocks,undefined);
  assert.equal(selected.version.revision,8);
  reading=data.loadSavedPage(target,2);
  finish(ok);
  assert.equal(await reading,true);
  assert.equal(target.blocks[0].id,2);
  assert.equal(target.applied.active_model,"test");
  assert.equal(target.is_translated,true);
}

async function testMonitor() {
  const seen=[];
  let now=0, timer, stream, requests=0, release;
  const monitor={
    pollTimer:null, folderMonitor:null, folderEventSource:null,
    setInterval:fn=>(timer=fn), clearInterval:noop, setTimeout,clearTimeout,AbortController,
    Date:{now:()=>now}, handleFolderStatusSnapshot:st=>seen.push(st.sequence),
    EventSource:class {
      constructor(url){assert.equal(url,"/folder_stream");stream=this;}
      addEventListener(event,fn){assert.equal(event,"status");this.send=st=>fn({data:JSON.stringify(st)});}
      close(){this.closed=true;}
    },
    fetch:async path=>{
      assert.equal(path,"/folder_status");
      requests++;
      const response=new Promise(resolve=>{release=resolve;});
      return {ok:true,json:()=>response};
    }
  };
  vm.runInNewContext(
    excerpt("    function monitorActivity(", "    function syncLiveMonitorExpandUi(")
    +excerpt("    function acceptsSnapshot(", "    async function reattachRunningFolderJobIfAny(")
    +excerpt("    function startFolderPolling(", "    async function pickWebSaveDirInStudio("),monitor);
  const stalled={stage:"llm",step_elapsed_sec:1200};
  const widgets=Object.fromEntries(["live-monitor-card","lm-run-badge","lm-keys-lbl","lm-stall-banner","lm-local-wait"]
    .map(id=>[id,{style:{},classList:{toggle:noop}}]));
  const dom={document:{getElementById:id=>widgets[id],querySelectorAll:()=>[]}};
  vm.runInNewContext(excerpt("    let lmUserHidden =", "    function syncActivePageRowInList("),dom);
  dom.renderLiveMonitor({status:"running",live:{stage:"memory_wait",activity:"memory_wait",memory_wait_secs:37,step_elapsed_sec:100}});
  assert.match(widgets["lm-run-badge"].textContent,/повтор через 37 с/);
  assert.equal(widgets["lm-stall-banner"].style.display,"none");
  dom.renderLiveMonitor({status:"stopped",live:{run_id:"retry",memory_paused:true}});
  assert.match(widgets["lm-run-badge"].textContent,/памяти.*сохранён/);
  const offer=widgets["miko-available-story"]={};
  dom.currentFolder="chapter";
  dom.targetLang="ru";
  const run={source_dir:"chapter",target_lang:"ru",live:{run_id:"retry"}};
  for (const status of ["partial","error","stopped"]) {
    dom.renderLiveMonitor({...run,status});
    assert.equal(offer.hidden,false);
    assert.equal(offer.chapter.folder,"chapter");
    dom.renderLiveMonitor({...run,status,target_lang:"en"});
    assert.equal(offer.hidden,true);
    assert.equal(offer.chapter,null);
  }
  dom.renderLiveMonitor({...run,status:"completed"});
  assert.equal(offer.hidden,true);
  for(const [activity,label] of [["loading_model","Подготовка модели"],["awaiting_response","Ожидание ответа модели"],
    ["received","Ответ получен"],["saving","Сохранение страниц"],["saved","Запись завершена"]]) {
    dom.renderLiveMonitor({status:"running",live:{...stalled,activity,expected_keys:3,received_keys:1}});
    assert.equal(widgets["lm-stall-banner"].style.display,"none");
    assert.equal(widgets["lm-local-wait"].hidden,activity!=="awaiting_response");
    assert(widgets["lm-run-badge"].textContent.includes(label));
    assert.match(widgets["lm-keys-lbl"].textContent,/1\/3.*20м/);
  }
  dom.renderLiveMonitor({status:"running",live:stalled});
  assert.equal(widgets["lm-stall-banner"].style.display,"block");
  // Verify compact monitor defaults (drawer collapsed), ETA, deferred chapter status, and local cloud-only hiding
  const extraIds = ["lm-total-elapsed","lm-time-row","lm-time-elapsed","lm-time-eta","lm-chapter-status","lm-model-short","lm-btn-open-output","lm-btn-cloud-only","lm-btn-toggle-expand"];
  for (const id of extraIds) widgets[id] = {style:{},classList:{toggle:noop}};
  const dom2 = {document:{getElementById:id=>widgets[id],querySelectorAll:()=>[]},currentOutputDir:"C:\\Manga\\ch01_RU"};
  vm.runInNewContext(excerpt("    let lmUserHidden =", "    function syncActivePageRowInList("),dom2);
  dom2.renderLiveMonitor({
    status:"running", done:0, total:50, elapsed_sec:3180,
    live:{
      run_id:"r1", stage:"llm", activity:"awaiting_response",
      model:"llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf",
      batch_index:3, batches_total:3, step_elapsed_sec:322,
      expected_keys:208, received_keys:0,
      chapter_phrases_total:608, chapter_phrases_done:400,
      drafted_pages:30, progress_pct:61, eta_sec:840
    }
  });
  assert.equal(widgets["lm-btn-toggle-expand"].textContent, "Управление ▾", "monitor controls drawer should start collapsed by default");
  assert.equal(widgets["lm-total-elapsed"].textContent, "61%");
  assert.match(widgets["lm-time-elapsed"].textContent, /53м/);
  assert.match(widgets["lm-time-eta"].textContent, /Осталось: ~14м/);
  assert.match(widgets["lm-chapter-status"].textContent, /Текст готов: 30 из 50 стр\./);
  assert.equal(widgets["lm-model-short"].textContent, "Модель: gemma-4-31b-it-heretic-ara.i1-Q6_K");
  assert.equal(widgets["lm-btn-cloud-only"].style.display, "none");
  assert.equal(widgets["lm-btn-open-output"].hidden, true);
  dom2.renderLiveMonitor({status:"completed", done:50, total:50, elapsed_sec:4200, live:{run_id:"r1", stage:"completed", progress_pct:100}});
  assert.equal(widgets["lm-btn-open-output"].hidden, false);
  assert.equal(widgets["lm-total-elapsed"].textContent, "100%");
  assert(ui.includes('id="btn-open-output-folder"'), "main sidebar must include open output folder button");
  assert(!ui.includes('id="lm-analysis-badge"'), "analysis badge should be removed from main monitor card");
  for(const activity of ["queued","loading_model","awaiting_response","received","saving","saved"]) {
    assert.equal(monitor.monitorActivity({...stalled,activity},true).delayed,false);
  }
  assert.equal(monitor.monitorActivity({...stalled,model:"ollama::test"},true).delayed,false);
  assert.equal(monitor.monitorActivity(stalled,true).delayed,true);
  const snap=(sequence,run_id="A")=>({sequence,live:{run_id}});
  monitor.connectFolderLiveStream("A");
  await stream.send(snap(1));
  now=4200;
  await timer();
  assert.equal(requests,0);
  now=4600;
  const pending=timer();
  await timer();
  assert.equal(requests,1);
  await stream.send(snap(3));
  release(snap(2));
  await pending;
  await stream.send(snap(3));
  await stream.send(snap(5,"old"));
  assert.deepEqual(seen,[1,3]);
  stream.onerror();
  const retry=timer();
  await Promise.resolve();
  release(snap(4));
  await retry;
  assert.deepEqual(seen,[1,3,4]);
  const previous=stream;
  monitor.connectFolderLiveStream("B");
  assert(previous.closed);
  await previous.send(snap(6));
  await stream.send(snap(1,"B"));
  assert.deepEqual(seen,[1,3,4,1]);

  // MA-05.5: sequence gap (> +1) triggers full status & index resync when no poll is pending
  let gapFetches = 0, gapInspects = 0;
  const gapCtx = {
    pollTimer:null, folderMonitor:null, folderEventSource:null,
    currentFolder:"ch_gap", targetLang:"ru",
    setInterval:noop, clearInterval:noop, setTimeout, clearTimeout, AbortController,
    Date:{now:()=>0}, handleFolderStatusSnapshot:noop,
    inspectCurrentFolder:async ()=>{ gapInspects++; },
    EventSource:class {
      constructor(){ gapCtx.stream=this; }
      addEventListener(ev,fn){ this.send=st=>fn({data:JSON.stringify(st)}); }
      close(){}
    },
    fetch:async path=>{
      assert.equal(path,"/folder_status");
      gapFetches++;
      return {ok:true,json:async()=>({sequence:5,source_dir:"ch_gap",target_lang:"ru",live:{run_id:"G"}})};
    }
  };
  vm.runInNewContext(excerpt("    function acceptsSnapshot(", "    async function reattachRunningFolderJobIfAny(")
    +excerpt("    function startFolderPolling(", "    async function pickWebSaveDirInStudio("),gapCtx);
  gapCtx.connectFolderLiveStream("G");
  await gapCtx.stream.send({sequence:1,source_dir:"ch_gap",target_lang:"ru",live:{run_id:"G"}});
  assert.equal(gapFetches, 0);
  assert.equal(gapCtx.folderMonitor.gapDetected, false);
  await gapCtx.stream.send({sequence:4,source_dir:"ch_gap",target_lang:"ru",live:{run_id:"G"}});
  assert.equal(gapCtx.folderMonitor.gapDetected, true);
  await new Promise(r=>setTimeout(r,20));
  assert.equal(gapFetches, 1, "gap must trigger /folder_status resync");
  assert.equal(gapInspects, 1, "gap must trigger full index resync");

  // MA-05.4: Live Monitor distinguishes pause_requested, paused, stopping, and stopped
  dom.renderLiveMonitor({status:"running",phase:"pause_requested",live:{run_id:"R",pause_requested:true}});
  assert.match(widgets["lm-run-badge"].textContent,/Запрошена пауза/);
  dom.renderLiveMonitor({status:"running",phase:"paused",live:{run_id:"R"}});
  assert.match(widgets["lm-run-badge"].textContent,/На паузе у границы/);
  dom.renderLiveMonitor({status:"stopped",live:{run_id:"R",memory_paused:false}});
  assert.match(widgets["lm-run-badge"].textContent,/нужен новый запуск/);

  const page={rel_path:"a.png",source_path:"a",dest_path:"b",version:{revision:1},blocks:[{translated_text:"draft"}]};
  let renders=0;
  const pages={
    selectedPage:page, folderPages:[page],currentFolder:"src",targetLang:"en",savedPageLoad:null,
    isSavingEdits:false,hasPendingUnsavedPageEdits:true,isUserTypingInTextEditor:()=>false,
    renderPagesListItems:()=>renders++,selectPage:()=>assert.fail("draft replaced")
  };
  vm.runInNewContext(excerpt("    function samePage(", "    function rememberVersion(")
    +excerpt("    function applyPublishedPages(", "    async function handleFolderStatusSnapshot("),pages);
  const update={source_dir:"src",target_lang:"en",published:[{filename:"a.png",revision:2,missing_blocks:0}]};
  pages.applyPublishedPages(update);
  pages.applyPublishedPages(update);
  assert.equal(renders,1);
  assert.equal(pages.folderPages[0].version.revision,2);
  assert.equal(pages.folderPages[0].blocks,undefined);
  assert.equal(pages.selectedPage.blocks[0].translated_text,"draft");
  assert.equal(pages.selectedPage.version.revision,1);
}

async function testFolderRecovery() {
  const widgets = {
    "btn-primary-folder":{classList:{add:noop},textContent:"Перевести всю папку",disabled:false},
    "folder-count-lbl":{textContent:"0 / 128 готово"}, "progress-fill":{style:{}}
  };
  const job = {status:"running",source_dir:"chapter",target_lang:"en",sequence:6,
    live:{run_id:"real"},done:25,total:128};
  let release, lookups=0, starts=0, inspections=0, stream;
  const tab = {
    folderMonitor:null, folderEventSource:null, pollTimer:null, folderLookupPending:false, folderStartPending:false,
    currentFolder:"chapter",targetLang:"en",selectedPage:{},folderPages:[],isJobRunning:false,jobStartedClientTs:0,
    window:{},document:{hidden:true,getElementById:id=>widgets[id] || {}},
    clearInterval:noop,setInterval:()=>1,AbortController,AbortSignal,setTimeout,clearTimeout,
    EventSource:class { constructor(){stream=this;} addEventListener(_,fn){this.send=fn;} },
    renderLiveMonitor:noop,syncActivePageRowInList:noop,applyPublishedPages:noop,sayMiko:noop,
    flushPendingPageSaveBeforeLeave:async()=>true, translationOptions:()=>({}),overflowMode:"shrink",
    inspectCurrentFolder:async opts=>{
      inspections++;
      assert.equal(opts.preserveCurrentSelection,true);
      assert.equal(tab.isJobRunning,true);
      assert.equal(widgets["folder-count-lbl"].textContent,"25 / 128 готово");
    },
    fetch:async (path,options)=>{
      if (path==="/translate_folder") {
        starts++;
        throw new Error("response lost");
      }
      assert.equal(path,"/folder_status");
      assert.equal(options.cache,"no-store");
      lookups++;
      return new Promise(resolve=>{release=st=>resolve({ok:!!st,json:async()=>st});});
    }
  };
  vm.runInNewContext(excerpt("    async function onPrimaryFolderButtonClick(", "    let folderStartPending =")
    +excerpt("    async function handleFolderStatusSnapshot(", "    /* ==================== TOOLBAR FONT STUDIO")
    +excerpt("    function acceptsSnapshot(", "    async function pickWebSaveDirInStudio("),tab);
  await tab.checkVisibleFolderJob();
  assert.equal(lookups,0);
  tab.document.hidden=false;
  const failed=tab.checkVisibleFolderJob();
  await tab.checkVisibleFolderJob();
  assert.equal(lookups,1);
  release(null);
  await failed;
  const wrong=tab.checkVisibleFolderJob();
  tab.targetLang="ru";
  release(job);
  await wrong;
  tab.targetLang="en";
  const other=tab.checkVisibleFolderJob();
  release({...job,source_dir:"other"});
  await other;
  assert.equal(tab.folderMonitor,null);
  const recover=tab.checkVisibleFolderJob();
  release(job);
  await recover;
  assert.equal(inspections,1);
  assert.match(widgets["btn-primary-folder"].textContent,/Пауза/);
  assert.equal(widgets["progress-fill"].style.width,"20%");
  await tab.checkVisibleFolderJob();
  assert.equal(lookups,4);
  assert.equal(starts,0);
  await stream.send({data:JSON.stringify({...job,sequence:5,done:0})});
  assert.equal(widgets["folder-count-lbl"].textContent,"25 / 128 готово");
  await stream.send({data:JSON.stringify({...job,sequence:7,done:26})});
  assert.equal(widgets["folder-count-lbl"].textContent,"26 / 128 готово");

  // A lost acknowledgement must be recovered with a GET, never by retrying the POST.
  tab.folderMonitor=tab.folderEventSource=null;
  tab.isJobRunning=false;
  const click=tab.onPrimaryFolderButtonClick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(lookups,5);
  release(job);
  await click;
  assert.equal(starts,1);
  assert.equal(inspections,2);
  assert.equal(tab.folderMonitor.runId,"real");
}
async function testModelCatalogAndQwen4() {
  const recSelect = excerpt('<select id="sel-recommended-pull"', "</select>");
  assert(recSelect.includes('value="qwen4:35b-a3b"'), "qwen4:35b-a3b missing from #sel-recommended-pull");
  assert(recSelect.includes('HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced:Q6_K_P'), "HauhauCS Balanced missing from #sel-recommended-pull");
  assert(recSelect.includes('gemma-4-26B-A4B-it-heretic-ara-v2-i1-GGUF:i1-Q6_K'), "ARA v2 missing from #sel-recommended-pull");
  assert(recSelect.includes('Qwen4-35B-A3B-ja-clean-Uncensored-Heretic-i1-GGUF:i1-IQ4_XS'), "Qwen4 ja-clean missing from #sel-recommended-pull");
  assert(recSelect.includes('OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF:UD-Q4_K_XL'), "Qwen4 Heretic v3 missing from #sel-recommended-pull");
  assert(!/qwen[23]/i.test(recSelect), "retired Qwen2/Qwen3 found in #sel-recommended-pull");
  const auxMarkup = excerpt('<div id="pull-aux-options-wrap"', '</div>');
  assert(/id="chk-pull-mmproj"[^>]*checked/.test(auxMarkup), "mmproj checkbox should be checked by default");
  assert(!/id="chk-pull-mtp"[^>]*checked/.test(auxMarkup), "mtp checkbox should default to unchecked on 16GB CPU-MoE");
  const fbSelect = excerpt('<select id="stack-sel-fallback"', "</select>");
  assert(!/qwen[23]/i.test(fbSelect), "retired Qwen2/Qwen3 found in #stack-sel-fallback");

  const llamaOpt = { value: "llamacpp", disabled: false };
  const ollamaOpt = { value: "ollama", disabled: false };
  const pullSel = { value: "qwen4:35b-a3b" };
  const backendSel = { value: "llamacpp", options: [llamaOpt, ollamaOpt] };
  const descBox = { innerHTML: "" };
  const auxWrap = { style: { display: "" } };
  const mmWrap = { style: { display: "" } };
  const mtpWrap = { style: { display: "" } };
  const mmLbl = { innerHTML: "" };
  const mtpLbl = { innerHTML: "" };
  const catCtx = {
    window: {},
    escapeHtml: s => String(s),
    document: {
      getElementById: id => ({
        "sel-recommended-pull": pullSel,
        "sel-pull-backend": backendSel,
        "recommended-model-desc-box": descBox,
        "pull-aux-options-wrap": auxWrap,
        "pull-mmproj-wrap": mmWrap,
        "pull-mtp-wrap": mtpWrap,
        "lbl-pull-mmproj": mmLbl,
        "lbl-pull-mtp": mtpLbl
      })[id] || null
    }
  };
  const cat = vm.runInNewContext(
    excerpt("    const FALLBACK_RECOMMENDED_MODELS_META =", "    function startPullPolling(")
      + "\n({ recommendedModelsCatalog, onRecommendedPullSelectChange });",
    catCtx
  );
  assert(!Object.keys(cat.recommendedModelsCatalog).some(k => /qwen[23]/i.test(k)));
  cat.onRecommendedPullSelectChange();
  assert.equal(llamaOpt.disabled, true);
  assert.equal(backendSel.value, "ollama");
  assert.equal(auxWrap.style.display, "none");
  assert.match(descBox.innerHTML, /0\.40\.21/);
  assert.match(descBox.innerHTML, /37 ГБ/);

  // HF Qwen4 Uncensored is VLM yet supports llama.cpp + companion mmproj
  pullSel.value = "hf.co/mradermacher/Qwen4-35B-A3B-ja-clean-Uncensored-Heretic-i1-GGUF:i1-IQ4_XS";
  backendSel.value = "llamacpp";
  cat.onRecommendedPullSelectChange();
  assert.equal(llamaOpt.disabled, false);
  assert.equal(backendSel.value, "llamacpp");
  assert.equal(auxWrap.style.display, "flex");
  assert.equal(mmWrap.style.display, "flex");
  assert.equal(mtpWrap.style.display, "none");
  assert.match(mmLbl.innerHTML, /Qwen4-35B-A3B-ja-clean-Uncensored-Heretic\.mmproj-Q8_0\.gguf/);

  // Switching HF Qwen4 to Ollama hides llama.cpp aux checkboxes and warns about ~37 GB RAM
  backendSel.value = "ollama";
  cat.onRecommendedPullSelectChange();
  assert.equal(auxWrap.style.display, "none");
  assert.match(descBox.innerHTML, /37 ГБ/);

  // HauhauCS Balanced exposes both mmproj and optional MTP in llama.cpp
  pullSel.value = "hf.co/HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced:Q6_K_P";
  backendSel.value = "llamacpp";
  cat.onRecommendedPullSelectChange();
  assert.equal(llamaOpt.disabled, false);
  assert.equal(mmWrap.style.display, "flex");
  assert.equal(mtpWrap.style.display, "flex");
  assert.match(mmLbl.innerHTML, /mmproj-Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-f16\.gguf/);
  assert.match(mtpLbl.innerHTML, /mtp-gemma-4-26B-A4B-it\.gguf/);

  // Switching to local_only must ignore deleted Qwen models cached in localStorage.
  const selModel = {
    value: "unsloth::gemini-3.8-flash",
    options: [
      { value: "auto" },
      { value: "unsloth::gemini-3.8-flash" },
      { value: "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf" }
    ],
    appendChild(opt) { this.options.push(opt); }
  };
  const routeCtx = {
    translationProfile: "eco_book",
    pipelineMode: "ultra",
    localStorage: { getItem: () => "ollama::qwen3:14b", setItem: noop },
    document: {
      createElement: () => ({}),
      getElementById: id => ({
        "sel-model": selModel,
        "stack-sel-fallback": { value: "auto", options: [{ value: "auto" }] },
        "chk-cloud-only-no-local-fallback": { checked: false },
        "chk-preflight-nsfw-split": { checked: true },
        "inp-unsloth-url": { value: "" },
        "settings-modal": { classList: { contains: () => false } }
      })[id] || null
    },
    syncTranslationProfileSelects: noop,
    normalizePipelineMode: m => m,
    pickFallbackCloudModelId: () => "unsloth::deepseek-v4-flash",
    updateDeepSeekPresetCards: noop,
    syncCloudOnlyUiState: noop,
    setSettingsDirty: noop
  };
  vm.runInNewContext(
    excerpt("    function ensureSelectHasOption(", "    async function setAiRoutingModeFromTopbar("),
    routeCtx
  );
  routeCtx.selectAiRoutingMode("local_only");
  assert.equal(selModel.value, "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf");

  // Topbar direct model selector sync & 1-click switching (local <-> cloud + live job switch)
  assert(ui.includes('id="topbar-sel-model"'), "#topbar-sel-model missing from topbar");
  const topbarOptions = [];
  const makeNode = tag => ({
    tag,
    value: "",
    label: "",
    textContent: "",
    children: [],
    appendChild(child) {
      this.children.push(child);
      if (child.tag === "option") topbarOptions.push(child);
      if (child.tag === "optgroup") child.children.forEach(c => topbarOptions.push(c));
    }
  });
  const topSel = {
    value: "auto",
    title: "",
    selectedIndex: 0,
    set innerHTML(_) { topbarOptions.length = 0; this.children = []; },
    children: [],
    get options() { return topbarOptions; },
    appendChild(child) {
      this.children.push(child);
      if (child.tag === "option") topbarOptions.push(child);
      if (child.tag === "optgroup") child.children.forEach(c => topbarOptions.push(c));
    }
  };
  const postedCalls = [];
  const topCtx = {
    translationProfile: "balanced",
    pipelineMode: "ultra",
    isJobRunning: false,
    localStorage: { setItem: noop, getItem: () => "" },
    document: {
      createElement: tag => makeNode(tag),
      getElementById: id => ({
        "topbar-sel-model": topSel,
        "sel-model": selModel,
        "chk-cloud-only-no-local-fallback": { checked: true },
        "inp-custom-model": { value: "old" },
        "inp-unsloth-url": { value: "" }
      })[id] || null
    },
    syncTranslationProfileSelects: p => { topCtx.translationProfile = p; },
    normalizePipelineMode: m => m,
    updateDeepSeekPresetCards: noop,
    syncCloudOnlyUiState: noop,
    syncTopbarAiPillUi: noop,
    loadHealth: async () => {},
    sayMiko: noop,
    fetch: async (url, opts) => {
      postedCalls.push({ url, body: JSON.parse(opts.body) });
      return { ok: true, json: async () => ({ status: "ok" }) };
    }
  };
  vm.runInNewContext(
    excerpt("    function ensureSelectHasOption(", "    async function setAiRoutingModeFromTopbar("),
    topCtx
  );
  topCtx.syncTopbarModelSelect(
    [
      { id: "llamacpp::Qwen4-35B-A3B.i1-IQ4_XS.gguf", name: "Qwen4", installed: true },
      { id: "ollama::glm-ocr:latest", name: "GLM-OCR", installed: true },
      { id: "unsloth::deepseek-v4-flash", name: "DeepSeek Flash", installed: true },
      { id: "ollama::not-installed:latest", name: "Skip", installed: false }
    ],
    "llamacpp::Qwen4-35B-A3B.i1-IQ4_XS.gguf",
    "Qwen4"
  );
  assert.equal(topSel.value, "llamacpp::Qwen4-35B-A3B.i1-IQ4_XS.gguf");
  assert(!topbarOptions.some(o => o.value.includes("glm-ocr") || o.value.includes("not-installed")));
  await topCtx.setSelectedModelFromTopbar("llamacpp::Qwen4-35B-A3B.i1-IQ4_XS.gguf");
  assert.equal(topCtx.translationProfile, "local_only");
  assert.equal(postedCalls.length, 1);
  assert.equal(postedCalls[0].url, "/settings");
  assert.equal(postedCalls[0].body.selected_model, "llamacpp::Qwen4-35B-A3B.i1-IQ4_XS.gguf");
  assert.equal(postedCalls[0].body.translation_profile, "local_only");

  topCtx.isJobRunning = true;
  await topCtx.setSelectedModelFromTopbar("unsloth::deepseek-v4-flash");
  assert.equal(topCtx.translationProfile, "eco_book");
  assert.equal(postedCalls[1].url, "/settings");
  assert.equal(postedCalls[2].url, "/folder_control");
  assert.equal(postedCalls[2].body.action, "switch_model");
  assert.equal(postedCalls[2].body.model, "unsloth::deepseek-v4-flash");

  assert(ui.includes('id="chk-fast-dict-enabled"'));
  assert(ui.includes('id="chk-jmnedict-enabled"'));
  assert(ui.includes('id="glossary-file-autoload-bar"'));
  assert(ui.includes('accept=".txt,.json,.tsv,.csv"'));
}

async function testUiAccessibilityAndModals() {
  // 1. Verify 0 unlabeled form controls, 0 unlabeled icon buttons, and keyboard roles on all choice/profile cards
  const styleEnd = ui.indexOf("</style>");
  const scriptStart = ui.indexOf("<script>");
  const htmlBody = ui.slice(styleEnd + 8, scriptStart);
  const labelRanges = [...htmlBody.matchAll(/<label\b[^>]*>([\s\S]*?)<\/label>/gi)].map(m => [m.index, m.index + m[0].length]);
  const labelFors = new Set([...htmlBody.matchAll(/<label\b[^>]*\bfor="([^"]+)"/gi)].map(m => m[1]));

  for (const m of htmlBody.matchAll(/<(input|select|textarea)\b([^>]*)>/gi)) {
    const attrs = m[2];
    if (/type\s*=\s*"(?:hidden|file)"/i.test(attrs)) continue;
    const id = (attrs.match(/\bid="([^"]+)"/i) || [])[1] || "";
    const hasAria = /\baria-label(?:ledby)?\s*=/i.test(attrs);
    const inLabel = labelRanges.some(([s, e]) => m.index >= s && m.index <= e);
    assert(hasAria || (id && labelFors.has(id)) || inLabel, `Unlabeled form control in web_studio.html: ${m[0]}`);
  }

  for (const m of htmlBody.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/gi)) {
    const attrs = m[1];
    const inner = m[2].replace(/<[^>]+>/g, "").replace(/&[a-z#0-9]+;/gi, " ").trim();
    const hasAria = /\baria-label(?:ledby)?\s*=/i.test(attrs);
    const hasWords = /[A-Za-zА-Яа-яЁё0-9]{2,}/.test(inner);
    assert(hasAria || hasWords, `Icon/symbol button missing aria-label: ${m[0]}`);
  }

  for (const m of ui.matchAll(/<div\b([^>]*\bclass="(?:[^"]*\s)?(?:choice-card|rust-profile-card)(?:\s[^"]*)?"[^>]*)>/gi)) {
    assert(/\btabindex="0"/i.test(m[1]), `Choice/profile card missing tabindex="0": ${m[0]}`);
    assert(/\brole="radio"/i.test(m[1]), `Choice/profile card missing role="radio": ${m[0]}`);
  }

  // 2. Verify unified modal stack priority & dirty settings confirmation guard
  const openSet = new Set(["settings-modal"]);
  let confirmAnswer = false, confirmCalls = 0, healthSyncCalls = 0, dirtyVal = true;
  const makeModal = id => ({
    id,
    classList: {
      contains: c => c === "open" && openSet.has(id),
      toggle: (c, v) => { if (c === "open") { if (v) openSet.add(id); else openSet.delete(id); } },
      remove: c => { if (c === "open") openSet.delete(id); }
    }
  });
  const modals = Object.fromEntries(["rust-setup-modal", "canon-editor-modal", "qa-inspector-modal", "chapter-tools-modal", "settings-modal"].map(id => [id, makeModal(id)]));
  const modalCtx = {
    Map,
    window: {
      get _settingsDirty() { return dirtyVal; },
      set _settingsDirty(v) { dirtyVal = v; },
      confirm: () => { confirmCalls++; return confirmAnswer; }
    },
    document: {
      activeElement: null,
      documentElement: {},
      getElementById: id => modals[id] || null
    },
    requestAnimationFrame: fn => fn(),
    clearSettingsSearch: noop,
    setSettingsDirty: v => { dirtyVal = Boolean(v); },
    loadHealth: (_bg, opts) => { if (opts && opts.forceFormSync) healthSyncCalls++; },
    closeRustSetupModal: () => openSet.delete("rust-setup-modal"),
    closeCanonEditorModal: () => openSet.delete("canon-editor-modal"),
    closeChapterQaModal: () => openSet.delete("qa-inspector-modal"),
    closeChapterToolsModal: () => openSet.delete("chapter-tools-modal")
  };
  vm.runInNewContext(excerpt("    let lastFocusedBeforeModal =", "    function updateDeepSeekPresetCards("), modalCtx);

  assert.equal(modalCtx.getTopmostOpenModal().id, "settings-modal");
  openSet.add("chapter-tools-modal");
  assert.equal(modalCtx.getTopmostOpenModal().id, "chapter-tools-modal");
  openSet.add("qa-inspector-modal");
  assert.equal(modalCtx.getTopmostOpenModal().id, "qa-inspector-modal");
  openSet.add("canon-editor-modal");
  assert.equal(modalCtx.getTopmostOpenModal().id, "canon-editor-modal");
  openSet.add("rust-setup-modal");
  assert.equal(modalCtx.getTopmostOpenModal().id, "rust-setup-modal");
  openSet.delete("rust-setup-modal");
  openSet.delete("canon-editor-modal");
  openSet.delete("qa-inspector-modal");
  openSet.delete("chapter-tools-modal");

  // Cancelling confirm when _settingsDirty=true keeps #settings-modal open and preserves draft
  confirmAnswer = false;
  assert.equal(modalCtx.toggleSettingsModal(false), false);
  assert.equal(confirmCalls, 1);
  assert(openSet.has("settings-modal"));
  assert.equal(dirtyVal, true);
  assert.equal(healthSyncCalls, 0);

  // Confirming discard closes #settings-modal and restores form state from loadHealth
  confirmAnswer = true;
  assert.equal(modalCtx.toggleSettingsModal(false), true);
  assert.equal(confirmCalls, 2);
  assert(!openSet.has("settings-modal"));
  assert.equal(dirtyVal, false);
  assert.equal(healthSyncCalls, 1);

  // 3. Verify PageUp/PageDown & ArrowLeft/ArrowRight navigation works even with hidden #lm-events-wrap[open]
  //    and when focus is inside #bento-left or .viewer-toolbar, while respecting text inputs & real popovers
  let keydownFn = null;
  let stepped = [];
  let holdCompareStates = [];
  let closedInlinePopup = 0;
  let realFloatingDetailsOpen = false;
  let inlinePopupOpen = false;
  const kitsuneClasses = new Set();
  const makeEl = (tag, opts = {}) => ({
    tagName: tag,
    type: opts.type || "",
    isContentEditable: Boolean(opts.editable),
    closest: sel => (opts.matches || []).some(tok => sel.includes(tok)) ? {} : null
  });
  const bodyEl = makeEl("BODY");
  const keyDoc = {
    body: bodyEl,
    activeElement: bodyEl,
    addEventListener: (ev, fn) => { if (ev === "keydown") keydownFn = fn; },
    querySelector: sel => {
      if (sel === "dialog[open]") return null;
      if (sel.includes(".topbar details[open]") && realFloatingDetailsOpen) return { open: true, querySelector: () => ({ focus: noop }) };
      return null;
    },
    getElementById: id => {
      if (id === "inline-bubble-popup") return { classList: { contains: c => c === "open" && inlinePopupOpen } };
      if (id === "kitsune-context-menu") return { classList: { contains: c => c === "open" && kitsuneClasses.has("open"), remove: c => kitsuneClasses.delete(c) } };
      return null;
    }
  };
  const keyCtx = {
    document: keyDoc,
    window: { addEventListener: noop },
    getTopmostOpenModal: () => null,
    selectedPage: { rel_path: "001.png" },
    currentBlocks: [{ id: 1 }],
    activeBlockId: null,
    selectedBlockIds: new Set(),
    isHoldCompareActive: false,
    isMaskBrushMode: false,
    isFrameEraserMode: false,
    isDrawRegionMode: false,
    uiSettings: { enable_mask_tools: false },
    setHoldCompareMode: v => holdCompareStates.push(v),
    closeInlineBubblePopup: () => { inlinePopupOpen = false; closedInlinePopup++; },
    stepFolderPage: d => stepped.push(d),
    sayMiko: noop,
    cancelActivePointerInteractions: noop
  };
  vm.runInNewContext(
    excerpt("    function getOpenFloatingDetailsPopover()", "    document.addEventListener(\"keyup\","),
    keyCtx
  );
  assert(typeof keydownFn === "function");
  const fireKey = (key, extra = {}) => {
    let prevented = false;
    keydownFn({
      key,
      code: extra.code || key,
      ctrlKey: Boolean(extra.ctrlKey),
      metaKey: Boolean(extra.metaKey),
      altKey: Boolean(extra.altKey),
      shiftKey: Boolean(extra.shiftKey),
      preventDefault: () => { prevented = true; }
    });
    return prevented;
  };

  // Even when focus is on a .page-row inside #bento-left, PageUp/PageDown and ArrowLeft/ArrowRight switch pages
  keyDoc.activeElement = makeEl("BUTTON", { matches: ["#bento-left", "button"] });
  assert.equal(fireKey("PageDown"), true);
  assert.equal(fireKey("PageUp"), true);
  assert.equal(fireKey("ArrowRight"), true);
  assert.equal(fireKey("ArrowLeft"), true);
  assert.deepEqual(stepped, [1, -1, 1, -1]);

  // Inside textarea or text input, PageUp/PageDown and Arrows do NOT switch pages
  stepped = [];
  keyDoc.activeElement = makeEl("TEXTAREA");
  assert.equal(fireKey("PageDown"), false);
  assert.equal(fireKey("ArrowRight"), false);
  keyDoc.activeElement = makeEl("INPUT", { type: "text" });
  assert.equal(fireKey("PageUp"), false);
  assert.equal(fireKey("ArrowLeft"), false);
  assert.deepEqual(stepped, []);

  // Inside a real open floating popover, page hotkeys are suppressed
  keyDoc.activeElement = bodyEl;
  realFloatingDetailsOpen = true;
  assert.equal(fireKey("PageDown"), false);
  assert.deepEqual(stepped, []);
  realFloatingDetailsOpen = false;

  // On bare canvas, Space hold-compare works and Escape closes kitsune menu / inline popup on first press
  assert.equal(fireKey(" ", { code: "Space" }), true);
  assert.deepEqual(holdCompareStates, [true]);
  kitsuneClasses.add("open");
  fireKey("Escape");
  assert(!kitsuneClasses.has("open"));
  inlinePopupOpen = true;
  fireKey("Escape");
  assert.equal(closedInlinePopup, 1);

  // 4. Verify local_only hides #cloud-gateway-panel and resetUiSettingsToDefaults is confirmed & reversible
  const cloudPanel = { style: {} };
  const localHint = { style: {} };
  const hybDetails = { style: {} };
  const modeDesc = { textContent: "" };
  const routeBtns = Object.fromEntries(["ai-route-card-cloud", "ai-route-card-hybrid", "ai-route-card-local"].map(id => [id, {
    classList: { toggle: noop },
    setAttribute: noop
  }]));
  const aiCtx = {
    translationProfile: "local_only",
    window: { _lastHealthSelectedModel: "llamacpp::gemma.gguf" },
    document: {
      getElementById: id => ({
        ...routeBtns,
        "sel-model": { value: "llamacpp::gemma.gguf" },
        "chk-cloud-only-no-local-fallback": { checked: false },
        "cloud-gateway-panel": cloudPanel,
        "local-only-models-hint": localHint,
        "ai-route-hybrid-details": hybDetails,
        "ai-route-mode-desc": modeDesc
      })[id] || null
    },
    syncTopbarAiPillUi: noop
  };
  vm.runInNewContext(
    excerpt("    function getCurrentAiRoutingMode()", "    function syncTopbarAiPillUi(")
    + excerpt("    function syncAiRoutingCardsUi()", "    function closeTopbarAiPopover("),
    aiCtx
  );
  aiCtx.syncAiRoutingCardsUi();
  assert.equal(cloudPanel.style.display, "none");
  assert.equal(localHint.style.display, "flex");
  aiCtx.translationProfile = "balanced";
  aiCtx.document.getElementById = id => ({
    ...routeBtns,
    "sel-model": { value: "unsloth::grok" },
    "chk-cloud-only-no-local-fallback": { checked: true },
    "cloud-gateway-panel": cloudPanel,
    "local-only-models-hint": localHint,
    "ai-route-hybrid-details": hybDetails,
    "ai-route-mode-desc": modeDesc
  })[id] || null;
  aiCtx.syncAiRoutingCardsUi();
  assert.equal(cloudPanel.style.display, "flex");
  assert.equal(localHint.style.display, "none");

  let resetConfirmRes = false, saveLocalCalls = 0, applyDomCalls = 0, resetDirty = false;
  const resetCtx = {
    DEFAULT_UI_SETTINGS: { dock: "right", always_show_pins: true },
    uiSettings: { dock: "floating", always_show_pins: false },
    globalDefaultFont: "CustomFont",
    globalFontScalePct: 120,
    window: { confirm: () => resetConfirmRes },
    document: { getElementById: () => ({ value: "", checked: false }) },
    saveLocalUiSettings: () => { saveLocalCalls++; },
    applyUiSettingsToDom: () => { applyDomCalls++; },
    onTextFilterModeChange: noop,
    syncToolbarFontStudioUi: noop,
    setOverflowMode: noop,
    setSettingsDirty: v => { resetDirty = Boolean(v); },
    updateSummaryChip: noop,
    sayMiko: noop
  };
  vm.runInNewContext(excerpt("    function resetUiSettingsToDefaults()", "    function toggleLeftSidebar("), resetCtx);
  resetCtx.resetUiSettingsToDefaults();
  assert.equal(resetCtx.uiSettings.dock, "floating");
  assert.equal(applyDomCalls, 0);
  resetConfirmRes = true;
  resetCtx.resetUiSettingsToDefaults();
  assert.equal(resetCtx.uiSettings.dock, "right");
  assert.equal(resetCtx.window._uiSettingsBeforeReset.dock, "floating");
  assert.equal(saveLocalCalls, 0, "resetUiSettingsToDefaults must not write localStorage before Save");
  assert.equal(resetDirty, true);

  // 5. Verify simplified Settings architecture & no unwanted DeepSeek cards/duplicates
  assert(!ui.includes('id="card-preset-flash"'));
  assert(!ui.includes('id="card-preset-pro"'));
  assert(!ui.includes('id="chk-prompts-anti-censorship"'));
  assert(ui.includes('id="chapter-tools-modal"'));
  for (const tid of ["stab-btn-ai", "stab-btn-models", "stab-btn-prompts", "stab-btn-font", "stab-btn-ui"]) {
    assert(ui.includes(`id="${tid}"`), `missing settings tab ${tid}`);
  }
  const extContent = fs.readFileSync("extension/content.js", "utf8");
  assert(!extContent.includes('id: "unsloth::deepseek-v4-flash"'));
  assert(!extContent.includes('id: "unsloth::deepseek-v4-pro"'));
  assert(extContent.includes('startsWith("llamacpp::")'));
}

{
  const fields = {};
  const ctx = {document:{getElementById:id=>fields[id]??={style:{},focus(){}}},switchSettingsTab:()=>{}};
  vm.runInNewContext(excerpt("    function syncReserveMode(", "    async function refreshResources(")
    + excerpt("    function recoveryPayload(", "    async function offerRecovery("),ctx);
  for(const value of [2048,3072,4096,5632]){
    ctx.syncReserveMode(value);
    assert.equal(ctx.readReserveMib(),value);
    assert.equal(fields["reserve-custom"].hidden,value!==5632);
  }
  fields["reserve-mib"].value="9000";
  assert.throws(()=>ctx.readReserveMib(),/8192/);
  ctx.renderResources({ts:Date.now()/1000,gpu:{free_mib:1536,total_mib:16384},pressure:"low"});
  assert.equal(fields["gpu-memory"].value,14848);
  assert.match(fields["gpu-policy"].textContent,/Мало памяти/);
  ctx.renderResources(null);
  assert.equal(fields["gpu-live"].hidden,true);
  const job={run_id:"r",request:{force_retranslate:true,selected_files:["2.png"],translation_profile:"local_only"}};
  const resume=ctx.recoveryPayload(job,false);
  assert.equal(resume.skip_existing,true);
  assert.equal(resume.force_retranslate,false);
  assert.equal(resume.translation_profile,"local_only");
  assert.deepEqual(resume.selected_files,["2.png"]);
  assert.equal(ctx.recoveryPayload(job,true).force_retranslate,true);
}

async function testMikoReadiness() {
  const fields = {}, calls = [];
  let tick, phase = 'unknown', status = 200;
  let conversation = 'c1', clipboard, current, now=0, stalled, enabled=true;
  let grant, stale=false, delayed, scopeCount=0, selected=0, consent=false, saveOk=false;
  const requests = [];
  const node = () => ({
    style:{}, classList:{toggle(){},remove(){}}, children:[], value:'', textContent:'',
    scrollTop:0,scrollHeight:80,clientHeight:80, focus(){}, remove(){},
    get firstChild(){return this.children[0];},querySelector(){return node();},
    append(...nodes){this.children.push(...nodes);},
    replaceChildren(...nodes){this.children=nodes;},
    insertBefore(child, prior){this.children.splice(this.children.indexOf(prior),0,child);}
  });
  const get = id => fields[id] ||= node();
  const el = id => get('miko-' + id);
  el('panel').showModal = () => { el('panel').open = true; };
  el('panel').close = () => { el('panel').open = false; el('panel').onclose(); };
  const context = {
    document:{getElementById:get, createElement:node}, window:{addEventListener(){}},
    TextDecoder,TextEncoder,AbortController,Date:{now:()=>now},
    navigator:{clipboard:{writeText:async text=>{clipboard=text;}}},
    crypto:require('node:crypto').webcrypto, AbortSignal,
    setTimeout(fn){tick=fn;}, clearTimeout(){tick=null;},
    async fetch(path,options) {
      calls.push(path);
      assert.equal(options.redirect,'error');
      assert.equal(options.method,'POST');
      assert.match(options.headers['X-Miko-Tab'],/^[a-f0-9]{32}$/);
      if (path==='/ai/session') return {ok:true,headers:{get:()=> 'mock-session'}};
      assert.equal(options.headers['X-Miko-Session'],'mock-session');
      if (path==='/ai/reconcile') {
        assert.equal(options.headers['X-Miko-Review'],'test-op');
        phase='stopped';
        return {ok:true};
      }
      if (path.startsWith('/ai/reading/')) {
        const p=JSON.parse(options.body);
        assert.equal(p.conversation_id,conversation);
        if (path.endsWith('/open')) {
          assert.equal(p.choice.folder_path,'LOCAL_DIR');
          conversation='scope'+(++scopeCount);
          grant={conversation_id:conversation,snapshot_id:'snap'+scopeCount,version:'v'+scopeCount,
            scope:p.choice.area.kind,language:'ru',lines:1,total:2,indexed:1,gaps:{empty:1},
            partial:true,marker:p.choice.area.page==='10.png'?'B':'A'};
          stale=false;
        } else {
          assert.deepEqual(p,{conversation_id:conversation,snapshot_id:grant.snapshot_id});
          if (stale) return {ok:false,status:412};
        }
        return {ok:true,json:async()=>grant};
      }
      if (path.startsWith('/ai/chat/')) {
        const payload=JSON.parse(options.body);
        assert.equal(payload.conversation_id,conversation);
        const result = data => ({ok:true,json:async()=>data});
        if (path.endsWith('/reset')) {
          conversation='c2';
          return result({conversation_id:conversation});
        }
        if (path.endsWith('/start')) {
          if (payload.snapshot_id) {
            assert.deepEqual(Object.keys(payload).sort(),['allow_partial','conversation_id','request_id','snapshot_id','text']);
            assert.equal(payload.snapshot_id,grant.snapshot_id);
            assert.equal(payload.allow_partial,true);
            const quote='MARK_'+grant.marker;
            const answer=result({...payload,job_id:'job_'+scopeCount,seq:2,terminal:true,phase:'done',
              text:quote,citations:[{snapshot_id:grant.snapshot_id,block:7,revision:6,
                target_lang:'ru',filename:grant.marker==='A'?'1.png':'10.png',page:grant.marker==='A'?1:3,
                kind:'translation',quote}]});
            if (payload.text==='late') return new Promise(resolve=>{delayed=()=>resolve(answer);});
            return answer;
          }
          assert.deepEqual(Object.keys(payload).sort(),['conversation_id','request_id','text']);
          requests.push(payload.request_id);
          current={conversation_id:conversation,job_id:'job'+requests.length,request_id:payload.request_id};
          if(requests.length===2) throw Error('lost response before ID');
          return result({...current,seq:1,text:'',phase:'queued'});
        }
        if (path.endsWith('/status')) {
          assert.equal(payload.request_id,current.request_id);
          if (payload.job_id) assert.equal(payload.job_id,current.job_id);
          return result({...current,seq:5,phase:'done',terminal:true,text:'Привет <b>мир</b>',
            budget:{context:4096,prompt:323,answer:1024,margin:64},omitted:1});
        }
        if (path.endsWith('/cancel')) {
          assert.deepEqual(payload,current);
          return result({...current,seq:3,phase:'cancelled',terminal:true,text:''});
        }
        assert.equal(path,'/ai/chat/stream');
        if (requests.length>=3) {
          stalled=options.signal;
          return new Promise((resolve,reject)=>stalled.addEventListener('abort',()=>reject(Error('lost heartbeat'))));
        }
        const frame = obj => 'data: '+JSON.stringify({...current,...obj})+'\r\n\r\n';
        const raw=frame({seq:2,phase:'running',delta:'Привет'})+
          frame({seq:2,delta:'повтор'})+frame({job_id:'foreign',seq:3,delta:'чужой'})+
          frame({seq:4,delta:'разрыв'})+frame({seq:6,delta:'поздно'});
        const chunks=new TextEncoder().encode(raw);
        return new Response(new ReadableStream({start(c){
          for(const byte of chunks) c.enqueue(Uint8Array.of(byte));
          c.close();
        }}));
      }
      assert.equal(path,'/ai/capabilities');
      return {ok:status===200,status,json:async()=>({
        profile:{model:'<model>.gguf',context:4096},queue:{busy:false,waiting:0},
        chat_enabled:enabled,features:{chat:enabled,reading:enabled},conversation_id:conversation,
        device:{kind:'gguf',state:phase,review:phase==='unknown'?'test-op':null}
      })};
    }
  };
  const script=ui.slice(ui.lastIndexOf('<script>')+8,ui.lastIndexOf('</script>'));
  assert(!/localStorage|sessionStorage|innerHTML/.test(script));
  vm.runInNewContext(script,context);
  assert.equal(calls.length,0);
  el('open').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(el('recover').hidden,false);
  assert.equal(el('queue').textContent,'Допуск закрыт');
  assert.match(el('model').textContent,/<model>/);
  await el('recover').onclick();
  assert.equal(el('recover').hidden,true);
  assert.equal(calls.filter(p=>p==='/ai/reconcile').length,1);
  const input=el('input');
  let scheduled=0;
  Object.assign(context,{hasPendingUnsavedPageEdits:true, idleAutoSaveTimer:null,
    saveInFlight:null, isSavingEdits:false, scheduleIdleAutoSave(){scheduled++;}});
  get('page-conflict').hidden=true;
  input.onfocus();
  assert.equal(scheduled,1);
  get('page-conflict').hidden=false;
  input.value='hello';
  input.oninput();
  assert.equal(scheduled,1,'chat typing should not repeat a refused page save');
  const enter={key:'Enter',preventDefault(){},stopPropagation(){}};
  input.oncompositionstart();
  input.onkeydown(enter);
  input.oncompositionend();
  input.onkeydown({...enter,shiftKey:true});
  input.onkeydown({...enter,isComposing:true});
  assert.equal(requests.length,0);
  input.onkeydown(enter);
  await new Promise(resolve=>setImmediate(resolve));
  const row=el('thread').children.at(-1);
  assert.equal(row.children[2].textContent,'Привет <b>мир</b>');
  assert.equal(calls.filter(p=>p==='/ai/chat/status').length,1);
  assert.equal(el('boundary').hidden,false);
  assert.match(el('budget').textContent,/323 \/ 4096/);
  const [copy,retry]=row.children[4].children;
  await copy.onclick();
  assert.equal(clipboard,'Привет <b>мир</b>');
  input.value='draft';
  await retry.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(input.value,'draft');
  assert.equal(requests.length,2);
  assert.notEqual(requests[0],requests[1]);
  assert.equal(calls.filter(p=>p==='/ai/chat/status').length,2);
  el('refresh').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  await retry.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(stalled.aborted,false);
  now+=25000;
  await tick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(stalled.aborted,true);
  assert.equal(calls.filter(p=>p==='/ai/chat/status').length,3);
  assert.equal(requests.length,3);
  assert.equal(el('stop').hidden,true);
  // A pending chat may be behind a chapter job. Closing just detaches
  // this reader, then reopening fetches status without restarting either job.
  await retry.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(el('stop').hidden,false);
  const atClose=calls.length;
  el('close').onclick();
  assert.equal(stalled.aborted,true);
  el('open').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(calls.slice(atClose),['/ai/capabilities','/ai/chat/status']);
  assert.equal(el('thread').children.at(-1).children[2].textContent,'Привет <b>мир</b>');
  await retry.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  await el('stop').onclick();
  assert.equal(el('stop').hidden,true);
  assert.equal(el('thread').children.at(-1).children[3].textContent,'Ответ остановлен');
  assert.equal(calls.filter(p=>p==='/ai/chat/cancel').length,1);
  assert(calls.every(p=>p.startsWith('/ai/')));
  await el('new').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(el('thread').children.length,1);
  assert.equal(el('empty').hidden,false);
  assert.equal(input.value,'draft');
  el('close').onclick();
  el('open').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(input.value,'draft');
  // A delayed terminal response must not enter B, even after selecting A again.
  const settle=()=>new Promise(resolve=>setImmediate(resolve));
  const pages=['1.png','2.png','10.png'].map((filename,i)=>({index:i+1,filename,version:{revision:4}}));
  Object.assign(context,{currentFolder:'LOCAL_DIR',targetLang:'ru',selectedPage:pages[0],folderPages:pages,
    currentBlocks:[{id:7}],activeBlockId:7,popupBlockId:null,navigationSeq:1,clientEditRevision:3,
    pageSavePending:()=>context.hasPendingUnsavedPageEdits,confirm:()=>consent,
    flushPendingPageSaveBeforeLeave:async()=>{context.hasPendingUnsavedPageEdits=!saveOk;return saveOk;},
    async loadSavedPage(p){assert.equal(p.blocks,null);p.blocks=[{id:7,translated_text:'MARK_A'}];p.version={revision:6};return true;},
    rememberVersion(p,version){p.version=version;},async selectPage(p){selected++;context.selectedPage=p;context.currentBlocks=p.blocks;},
    focusBlockEditorCard(id){assert.equal(id,7);},scrollMangaStageToPin(id){assert.equal(id,7);}});
  const choose=async p=>{
    context.selectedPage=p;
    el('area').value='line';
    await el('area').onchange();
    await settle();
    assert.equal(el('thread').children.length,1);
    assert.equal(el('partial').checked,false);
    assert.equal(el('send').disabled,true);
    el('partial').checked=true;
    el('partial').onchange();
  };
  await choose(pages[0]);
  assert.match(el('coverage').textContent,/несохранённые правки/);
  input.value='late';const late=el('send').onclick();
  const old=grant.snapshot_id;
  await choose(pages[2]);
  input.value='B?';await el('send').onclick();
  delayed();
  await late;await settle();
  const recorded=()=>el('thread').children.at(-1);
  assert.equal(recorded().children[2].textContent,'MARK_B');
  assert.equal(recorded().children.at(-1).firstChild.children[1].textContent,'«MARK_B»');
  await choose(pages[0]);
  assert.notEqual(grant.snapshot_id,old);
  input.value='A?';await el('send').onclick();
  assert.equal(recorded().children[2].textContent,'MARK_A');
  const link=recorded().children.at(-1).firstChild;
  input.value='draft';
  await link.onclick();
  assert.equal(selected,0);
  consent=true;
  await link.onclick();
  assert.equal(selected,0);
  assert.match(el('status').textContent,/остались/);
  stale=true;
  await tick();
  assert.equal(link.disabled,true);
  assert.equal(el('send').disabled,true);
  assert.equal(input.value,'draft');
  await el('reread').onclick();await settle();
  assert.equal(el('thread').children.length,1);
  assert.equal(input.value,'draft');
  el('partial').checked=true;
  el('partial').onchange();
  saveOk=true;
  await el('send').onclick();
  await recorded().children.at(-1).firstChild.onclick();
  assert.equal(selected,1);
  assert.equal(context.selectedPage.version.revision,6);
  el('open').onclick();await settle();
  await el('new').onclick();await settle();
  assert.equal(el('area').value,'none');
  assert.equal(el('thread').children.length,1);
  phase='oom';
  await tick();
  assert.match(el('note').textContent,/меньшую модель/);
  enabled=false;
  phase='idle';
  await tick();
  assert.equal(el('send').disabled,true);
  assert.equal(el('new').disabled,true);
  assert.match(el('note').textContent,/отключён/);
  status=409;
  await tick();
  assert.match(el('note').textContent,/Профиль изменился/);
  assert.equal(el('model').textContent,'—');
  el('close').onclick();
  assert.equal(tick,null);
}

// Exercise the real panel closure with a fresh DOM and tab secret for each client.
// Requests are intercepted before they leave this process.
async function testMikoStory() {
  const script=ui.slice(ui.lastIndexOf("<script>")+8,ui.lastIndexOf("</script>"));
  const nextTurn=()=>new Promise(resolve=>setImmediate(resolve));
  const reply=(data,status=200)=>({ok:status<400,status,json:async()=>structuredClone(data)});
  const waitForReply=()=>{
    let send;
    const promise=new Promise(resolve=>{send=resolve;});
    return {promise,send};
  };
  const tabs=new Set(), failures=[];
  function tab(name) {
    const fields={}, listeners={}, prompts=[], requests=[];
    const node=()=>({
      style:{},dataset:{},classList:{toggle(){},remove(){}},children:[],value:"",textContent:"",
      focus(){},querySelector:()=>node(),setAttribute(k,v){this[k]=v;},
      append(...children){this.children.push(...children);},replaceChildren(...children){this.children=children;}
    });
    const get=id=>fields[id] ||= node();
    const el=id=>get("miko-"+id), story=id=>el("story-"+id);
    el("panel").showModal=()=>{el("panel").open=true;};
    el("panel").close=()=>{el("panel").open=false;el("panel").onclose();};
    story("kind").value="annotation";
    story("format").value="txt";
    let conversation=name, grant=null, serial=0, active, tabId;
    const handlers={}, server={ready:false,reading:true,consent:true,partial:false,version:"v1",items:[]};
    const context={
      document:{getElementById:get,createElement:node},window:{addEventListener(type,fn){listeners[type]=fn;}},
      crypto:require("node:crypto").webcrypto, AbortSignal,clearTimeout(){},setTimeout(){return 1;},
      currentFolder:"TEST_"+name, targetLang:"ru",
      folderPages:["1.png","2.png","10.png"].map((filename,i)=>({filename,index:i+1})),
      confirm(message){prompts.push(message);return server.consent;},
      async fetch(path,options){
        try {
          assert.equal(options.method,"POST");
          assert.equal(options.mode,"same-origin");
          assert.equal(options.redirect,"error");
          if (path==="/ai/session") {
            tabId=options.headers["X-Miko-Tab"];
            assert(!tabs.has(tabId));
            tabs.add(tabId);
            return {ok:true,headers:{get:()=>name+"-secret"}};
          }
          assert.equal(options.headers["X-Miko-Tab"],tabId);
          assert.equal(options.headers["X-Miko-Session"],name+"-secret");
          if (path==="/ai/capabilities") return reply({profile:null,queue:{busy:false,waiting:0},
            chat_enabled:true,features:{chat:server.ready,reading:server.reading},conversation_id:conversation,
            device:{state:"idle"}});
          const data=JSON.parse(options.body);
          assert.equal(data.conversation_id,conversation);
          if (path==="/ai/chat/reset") {grant=null;conversation+="2";return reply({conversation_id:conversation});}
          assert(path.startsWith("/ai/story/"));
          const op=path.slice("/ai/story/".length);
          requests.push({op,data});
          if (handlers[op]) return handlers[op](data);
          if (op==="close") {
            assert.equal(data.scope_id,grant.scope_id);
            grant=null;
            return reply({closed:true});
          }
          if (op==="open") {
            assert.equal(data.boundary_page,data.through);
            assert.equal(data.expected_end,data.through ? context.folderPages.find(p=>p.filename===data.through).index : context.folderPages.length);
            assert.equal(data.folder_path,context.currentFolder);
            assert.equal(data.target_lang,context.targetLang);
            grant={scope_id:name+(++serial),conversation_id:conversation,snapshot_version:server.version,
              boundary_known:!!data.through,boundary_page:data.through,pages:data.expected_end,lines:10,
              empty_pages:server.emptyPages||0,partial:server.partial};
            return reply(grant);
          }
          assert(grant);
          if (op==="list") return reply({...grant,items:server.items});
          if (op==="get") return reply(server.items.find(item=>item.id===data.id));
          if (op==="generate" || op==="repeat") {
            assert.equal(data.scope_id,grant.scope_id);
            assert.equal(data.allow_partial,grant.partial);
            active={...data,job_id:"job"+serial,seq:1,phase:"queued"};
            if (op==="repeat") throw new Error("lost job ID");
            return reply(active);
          }
          if (op==="status" || op==="cancel") {
            assert.equal(data.request_id,active.request_id);
            if (op==="cancel") assert.equal(data.job_id,active.job_id);
            return reply({...active,seq:++active.seq,phase:op==="cancel"?"cancelled":"running",
              terminal:op==="cancel",text:"preview"});
          }
          assert.fail("unexpected operation "+op);
        } catch (error) {
          if (error.message!=="lost job ID") failures.push(error);
          throw error;
        }
      }
    };
    vm.runInNewContext(script,context);
    return {el,story,server,handlers,requests,prompts,context,listeners,
      issue:(op)=>requests.filter(r=>r.op===op),list:()=>story("listbox").children,
      open:async()=>{el("chapter-story").onclick();await nextTurn();},
      choose:async(value)=>{story("boundary").value=value;await story("boundary").onchange();},
      type:value=>{story("text").value=value;story("text").oninput();}};
  }
  const a=tab("first"), b=tab("second");
  a.el("available-story").chapter={folder:a.context.currentFolder,lang:"ru"};
  a.el("available-story").onclick();
  await nextTurn();
  assert.match(a.story("status").textContent,/только после подтверждения/);
  await b.open();
  const {el,story,server,handlers,issue,list,choose,type}=a;
  assert.equal(tabs.size,2);
  assert.equal(a.requests.length,0,"no chapter read until explicit open");
  assert.equal(story("boundary").children[0].value,"");
  assert.equal(story("open").disabled,false,"reading saved editions needs no loaded model");
  const original={id:"old",kind:"retelling",generation:1,text:"Исходный текст",expected_revision:"v1",
    total_lines:10,processed_lines:8,total_pages:3,processed_pages:2,partial:true};
  server.items=[original];
  await story("open").onclick();
  assert.equal(issue("open")[0].data.through,null);
  assert.equal(story("generate").disabled,true);
  await list()[0].onclick();
  assert.match(story("version").textContent,/8 из 10.*2 из 3/);
  assert.equal(story("text").value,original.text);
  type("Правка");
  let warned=false;
  a.listeners.beforeunload({preventDefault(){warned=true;}});
  assert(warned);
  server.consent=false;
  el("available-story").onclick();
  assert.equal(story("text").value,"Правка");
  assert.equal(issue("close").length,0);
  await choose("1.png");
  assert.equal(story("boundary").value,"");
  assert.equal(story("text").value,"Правка");
  assert.equal(story("export").disabled,true);
  const save=waitForReply();
  handlers.edit=()=>save.promise;
  const saving=story("save").onclick();
  type("Ещё правка");
  const updated={...original,id:"new",text:"Правка",generation:2};
  server.items=[updated,original];
  save.send(reply({edition:updated}));
  await saving;
  assert.equal(story("text").value,"Ещё правка");
  assert.equal(story("unsaved").hidden,false);
  assert.equal(issue("edit")[0].data.id,"old");
  server.consent=true;
  const draft={...updated,id:"draft",draft:true,text:story("text").value};
  server.items=[draft,updated];
  handlers.edit=()=>reply({data:{draft_id:draft.id,expected_revision:"v1"}},409);
  await story("save").onclick();
  assert.match(story("status").textContent,/Черновик сохранён/);
  assert.equal(story("export").disabled,true);
  assert.match(list()[0].textContent,/черновик/);
  server.version="v2";
  await story("open").onclick();
  await list()[0].onclick();
  assert.equal(story("text").value,draft.text);
  handlers.edit=()=>reply({edition:{...draft,draft:false,id:"healed",generation:3,expected_revision:"v2"}});
  await story("save").onclick();
  assert.equal(issue("edit").at(-1).data.id,draft.id);
  assert.equal(issue("edit").at(-1).data.expected_generation,2);
  assert.equal(issue("edit").at(-1).data.expected_revision,"v2");
  assert.equal(story("export").disabled,false);
  assert.equal(b.story("text").value,"");
  let done=false;
  handlers["export/prepare"]=data=>reply({status:done?"done":"ready",format:data.format,
    token:"once",target:"retelling.json",fields:["текст","заголовок"],operation_id:"op"});
  handlers.export=()=>{done=true;throw new Error("lost job ID");};
  story("format").value="json";
  await story("export").onclick();
  assert.match(a.prompts.at(-1),/retelling\.json[\s\S]*текст, заголовок/);
  assert.match(story("status").textContent,/неизвестен/);
  await story("export").onclick();
  assert.equal(issue("export").length,1);
  assert.match(story("status").textContent,/уже сохранён/);
  await list()[1].onclick();
  assert.equal(story("export").textContent,"Сверить экспорт");
  assert.equal(story("export").disabled,false);
  const promptCount=a.prompts.length;
  await story("export").onclick();
  assert.equal(issue("export/prepare").at(-1).data.expected_revision,"v1");
  assert.equal(issue("export/prepare").at(-1).data.id,updated.id);
  assert.match(story("status").textContent,/уже сохранён/);
  done=false;
  await story("export").onclick();
  assert.equal(a.prompts.length,promptCount);
  assert.equal(issue("export").length,1);
  assert.match(story("status").textContent,/актуальную версию/);
  const parent={...updated,id:"parent",expected_revision:"v2"};
  server.items=[parent,{...parent,id:"child",parent_id:parent.id,generation:3}];
  await story("list").onclick();
  await list()[0].onclick();
  assert.equal(story("export").textContent,"Сверить экспорт");
  await story("export").onclick();
  assert.equal(issue("export").length,1);
  assert.equal(a.prompts.length,promptCount);
  server.ready=true;
  await el("refresh").onclick();
  story("kind").value="annotation";story("kind").onchange();
  await story("generate").onclick();
  assert.equal(issue("generate").length,0);
  await choose("2.png");
  assert.equal(story("generate").disabled,true);
  assert.equal(story("text").value,"");
  assert.equal(list().length,0);
  handlers.open=()=>reply({},409);
  await story("open").onclick();
  assert.equal(story("repeat").disabled,true);
  assert.equal(issue("open").at(-1).data.expected_end,2);
  assert.match(story("status").textContent,/выберите границу заново/);
  delete handlers.open;
  server.items=[];
  server.partial=true;
  server.emptyPages=1;
  await story("open").onclick();
  assert.match(story("coverage").textContent,/без реплик 1.*Автозапуск пропускает/);
  server.consent=false;
  await story("generate").onclick();
  assert.equal(issue("generate").length,0);
  server.consent=true;
  await story("generate").onclick();
  assert.equal(issue("generate").length,1);
  assert.equal(story("preview").textContent,"preview");
  await story("stop").onclick();
  assert.equal(issue("cancel").length,1);
  assert.equal(story("preview").textContent,"");
  handlers.generate=data=>reply({...data,job_id:"too-large",seq:2,phase:"failed",terminal:true,error:"Limit"});
  await story("generate").onclick();
  assert.match(story("status").textContent,/Уменьшите область/);
  delete handlers.generate;
  await story("repeat").onclick();
  assert.equal(issue("repeat").length,1);
  assert.equal(issue("status").at(-1).data.request_id,issue("repeat")[0].data.request_id);
  assert.equal(story("preview").textContent,"preview");
  const delayed=waitForReply();
  handlers.status=()=>delayed.promise;
  el("close").onclick();await a.open();
  await choose("1.png");
  delayed.send(reply({...issue("repeat")[0].data,job_id:"job3",phase:"done",terminal:true,
    seq:99,text:"late",edition_id:"wrong"}));
  await nextTurn();
  assert.equal(story("text").value,"");
  assert.equal(issue("get").some(row=>row.data.id==="wrong"),false);
  delete handlers.status;
  server.items=[updated];
  await story("open").onclick();
  await list()[0].onclick();
  type("Черновик для первой главы");
  a.context.targetLang="en";
  a.context.window.mikoStoryContextChanged();
  assert.equal(story("text").value,"");
  assert.equal(story("generate").disabled,true);
  a.context.currentFolder="OTHER";
  a.context.window.mikoStoryContextChanged();
  await story("open").onclick();
  await list()[0].onclick();
  assert.equal(story("text").value,updated.text);
  a.context.currentFolder="TEST_first";a.context.targetLang="ru";
  a.context.window.mikoStoryContextChanged();
  await choose("1.png");
  await story("open").onclick();
  await list()[0].onclick();
  assert.equal(story("text").value,"Черновик для первой главы");
  a.context.folderPages=["0.png","1.png","2.png","10.png"].map((filename,i)=>({filename,index:i+1}));
  a.context.window.mikoStoryContextChanged();
  await nextTurn();
  assert.equal(story("text").value,"");
  assert.equal(story("generate").disabled,true);
  await story("open").onclick();
  assert.equal(issue("open").at(-1).data.expected_end,2);
  await list()[0].onclick();
  assert.equal(story("text").value,"Черновик для первой главы");
  await el("new").onclick();await nextTurn();
  assert.equal(story("text").value,"");
  assert.equal(story("generate").disabled,true);
  assert.equal(b.requests.length,0);
  if(failures.length) throw failures[0];
}

async function testAiRedrawManualMask() {
  const code = excerpt(
    "    /* ==================== AI REDRAW MANUAL MASK (MA-11.1) ==================== */",
    "    function attachManualDrawHandlers()"
  );
  const elems = new Map();
  const makeEl = () => ({
    classList: {
      set: new Set(),
      toggle(c, v) { if (v) this.set.add(c); else this.set.delete(c); },
      contains(c) { return this.set.has(c); },
    },
    textContent: "",
    value: "",
    disabled: false,
    hidden: true,
    style: {},
    querySelector: () => null,
    appendChild: noop,
    click: noop,
    remove: noop,
  });
  const listeners = new Map();
  let confirmResult = false;
  let blockMaskExited = 0;
  const pageObj = { source_path: "ch/01.png", filename: "01.png", rel_path: "01.png", version: { revision: 3 } };
  const rctx = {
    selectedPage: pageObj,
    currentBlocks: [],
    targetLang: "ru",
    isMaskBrushMode: true,
    isDrawRegionMode: false,
    isFrameEraserMode: false,
    toggleMaskBrushMode: (_id, state) => { if (state === false) { rctx.isMaskBrushMode = false; blockMaskExited++; } },
    toggleDrawRegionMode: noop,
    toggleFrameEraserMode: noop,
    closeInlineBubblePopup: noop,
    sayMiko: noop,
    confirm: () => confirmResult,
    URL: { createObjectURL: () => "blob:test", revokeObjectURL: noop },
    Blob,
    window: {
      addEventListener(ev, fn) { listeners.set(ev, fn); },
    },
    document: {
      hidden: false,
      getElementById(id) { if (!elems.has(id)) elems.set(id, makeEl()); return elems.get(id); },
      querySelectorAll: () => [],
      createElement: () => makeEl(),
      body: { appendChild: noop },
      addEventListener(ev, fn) { listeners.set("doc:" + ev, fn); },
    },
  };
  vm.runInNewContext(code + "\nthis.aiRedraw = aiRedraw;", rctx);

  // 1. Fractional zoom + scrolled offset + 4 corners map accurately to original pixels
  const rectFrac = { left: 112.5, top: 47.25, width: 337.5, height: 450.0 }; // 135% zoom of 250x333.33 -> 1000x800 original
  assert.equal(JSON.stringify(rctx.aiRedrawMapClientToOriginal(112.5, 47.25, rectFrac, 1000, 800)), '{"x":0,"y":0}');
  assert.equal(JSON.stringify(rctx.aiRedrawMapClientToOriginal(450.0, 47.25, rectFrac, 1000, 800)), '{"x":999,"y":0}');
  assert.equal(JSON.stringify(rctx.aiRedrawMapClientToOriginal(112.5, 497.25, rectFrac, 1000, 800)), '{"x":0,"y":799}');
  assert.equal(JSON.stringify(rctx.aiRedrawMapClientToOriginal(450.0, 497.25, rectFrac, 1000, 800)), '{"x":999,"y":799}');
  const mid = rctx.aiRedrawMapClientToOriginal(112.5 + 168.75, 47.25 + 225.0, rectFrac, 1000, 800);
  assert.equal(JSON.stringify(mid), '{"x":500,"y":400}');

  // 2. Mutual exclusion with block toggleMaskBrushMode AND works on silent page (0 blocks!)
  assert.equal(rctx.toggleAiRedrawMode(true), true);
  assert.equal(rctx.isMaskBrushMode, false);
  assert.equal(blockMaskExited, 1);

  // 3. Pointercancel & blur discard temporary points without committing
  rctx.aiRedraw.draft.naturalWidth = 400;
  rctx.aiRedraw.draft.naturalHeight = 300;
  rctx.aiRedraw.activeStroke = { id: "tmp1", tool: "brush", radius: 10, points: [{ x: 50, y: 50 }, { x: 60, y: 60 }] };
  listeners.get("pointercancel")();
  assert.equal(rctx.aiRedraw.activeStroke, null);
  assert.equal(rctx.aiRedraw.draft.strokes.length, 0);
  assert.equal(rctx.aiRedraw.draft.maskVersion, 0);

  rctx.aiRedraw.activeStroke = { id: "tmp2", tool: "brush", radius: 10, points: [{ x: 70, y: 70 }] };
  listeners.get("blur")();
  assert.equal(rctx.aiRedraw.activeStroke, null);
  assert.equal(rctx.aiRedraw.draft.strokes.length, 0);

  // 4. Committed strokes, expand rect clamping, visibility preserves draft, undo & clear
  rctx.aiRedraw.draft.strokes.push({ id: "s1", tool: "brush", radius: 12, points: [{ x: 20, y: 30 }] });
  rctx.aiRedraw.draft.maskVersion = 1;
  assert.equal(JSON.stringify(rctx.aiRedrawComputeDraftRect(rctx.aiRedraw.draft, 0)), "[8,18,33,43]");
  rctx.setAiRedrawExpand(10);
  assert.equal(JSON.stringify(rctx.aiRedrawComputeDraftRect(rctx.aiRedraw.draft, rctx.aiRedraw.expandPx)), "[0,8,43,53]");
  rctx.toggleAiRedrawMaskVisibility(false);
  assert.equal(rctx.aiRedraw.visible, false);
  assert.equal(rctx.aiRedraw.draft.strokes.length, 1);

  // 5. Revision conflict detection & draft export JSON
  pageObj.version.revision = 4;
  rctx.aiRedrawCheckRevisionConflict(pageObj);
  assert.equal(rctx.aiRedraw.draft.conflict, true);
  assert.equal(elems.get("redraw-conflict-banner").hidden, false);
  const exported = rctx.exportAiRedrawMaskDraft();
  assert.equal(exported.schema, "miko-redraw-mask-draft-v1");
  assert.equal(exported.page_revision, 3);
  assert.equal(exported.expand_px, 10);
  assert.equal(JSON.stringify(exported.rect), "[0,8,43,53]");

  // 6. Leave confirmation guard protects dirty draft when user cancels, clears when user confirms
  confirmResult = false;
  assert.equal(rctx.confirmLeaveAiRedrawMask("тесте"), false);
  assert.equal(rctx.aiRedraw.draft.strokes.length, 1);
  confirmResult = true;
  assert.equal(rctx.confirmLeaveAiRedrawMask("тесте"), true);
  assert.equal(rctx.aiRedraw.draft.strokes.length, 0);

  // 7. К21 fix: fully erased brush returns null rect (empty A), even with expandPx > 0;
  //    erased interior hole stays protected under expandPx > 0; stale job disables accept button
  rctx.aiRedraw.draft.strokes = [
    { id: "b1", tool: "brush", radius: 10, points: [{ x: 100, y: 100 }] },
    { id: "e1", tool: "erase", radius: 22, points: [{ x: 100, y: 100 }] },
  ];
  assert.equal(rctx.aiRedrawComputeDraftRect(rctx.aiRedraw.draft, 8), null);

  rctx.aiRedraw.draft.strokes = [
    { id: "b2", tool: "brush", radius: 20, points: [{ x: 100, y: 100 }] },
    { id: "e2", tool: "erase", radius: 8, points: [{ x: 100, y: 100 }] },
  ];
  const donutRect = rctx.aiRedrawComputeDraftRect(rctx.aiRedraw.draft, 6);
  assert(Array.isArray(donutRect) && donutRect.length === 4);

  // Fast methods keep prompt wrap hidden (MA-11.3: hide unsupported parameters)
  rctx.aiRedraw.methodsCatalog = [
    { id: "fast_auto", resolved_executor: "cv_laplace", resolved_executor_label: "CV Laplace", supports_prompt: false },
  ];
  rctx.document.getElementById("redraw-method-sel").value = "fast_auto";
  rctx.aiRedrawOnMethodChange();
  assert.equal(rctx.document.getElementById("redraw-prompt-wrap").hidden, true);

  // Stale invalidation disables Accept when maskVersion changes
  rctx.aiRedraw.draft.maskVersion = 5;
  rctx.aiRedraw.job = { id: "rd_1", page: "01.png", revision: 4, maskVersion: 4, stale: false, pollTimer: null };
  rctx.aiRedrawInvalidateCompareIfStale();
  assert.equal(rctx.aiRedraw.job.stale, true);
  assert.equal(rctx.document.getElementById("redraw-cmp-accept-btn").disabled, true);

  // MA-11.3 & MA-11.4 compare DOM elements present
  for (const id of [
    "redraw-method-sel", "redraw-variants-sel", "redraw-feather-rng", "redraw-preview-a-btn",
    "redraw-run-btn", "redraw-cancel-btn", "ai-redraw-compare", "redraw-cmp-orig",
    "redraw-cmp-base", "redraw-cmp-var", "redraw-cmp-mask", "redraw-confirm-card",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing MA-11 DOM element #${id}`);
  }

  // MA-12 panels, adult guard bar, R03.5 metrics/rating controls, and SFX/Upscale UI
  for (const id of [
    "redraw-btn-candidates", "redraw-btn-sfx", "redraw-btn-upscale",
    "redraw-adult-guard-bar", "redraw-chk-adult", "redraw-chk-manual", "redraw-chk-speculative",
    "redraw-speculative-badge", "redraw-r035-metrics", "redraw-auto-explain", "redraw-rate-better-btn", "redraw-rate-worse-btn",
    "ai-smart-candidates-panel", "smart-candidates-list", "smart-gallery-list", "smart-profiles-box",
    "ai-sfx-panel", "sfx-outcome-sel", "sfx-replace-controls", "sfx-bg-layer-sel", "sfx-compare-grid", "sfx-confirm-card",
    "ai-upscale-panel", "upscale-scale-sel", "upscale-corr-chk", "upscale-compare-grid", "upscale-confirm-card",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing MA-12 DOM element #${id}`);
  }

  // Adult guard bar stays hidden even on smart_reconstruct_occluded (Rule 26: zero click-bureaucracy)
  rctx.aiRedraw.methodsCatalog = [
    { id: "fast_auto", resolved_executor: "cv_laplace", resolved_executor_label: "CV", supports_prompt: false },
    { id: "smart_reconstruct_occluded", resolved_executor: "smart_local", resolved_executor_label: "Smart", supports_prompt: false, requires_adult_manual_confirm: true },
  ];
  rctx.document.getElementById("redraw-method-sel").value = "smart_reconstruct_occluded";
  rctx.aiRedrawOnMethodChange();
  assert.equal(rctx.document.getElementById("redraw-adult-guard-bar").hidden, true);
  rctx.document.getElementById("redraw-method-sel").value = "fast_auto";
  rctx.aiRedrawOnMethodChange();
  assert.equal(rctx.document.getElementById("redraw-adult-guard-bar").hidden, true);

  // SFX outcome toggle exposes Cyrillic controls ONLY for replace_russian
  rctx.document.getElementById("sfx-outcome-sel").value = "keep_japanese";
  rctx.aiSfxSyncOutcomeUi();
  assert.equal(rctx.document.getElementById("sfx-replace-controls").hidden, true);
  rctx.document.getElementById("sfx-outcome-sel").value = "remove";
  rctx.aiSfxSyncOutcomeUi();
  assert.equal(rctx.document.getElementById("sfx-replace-controls").hidden, true);
  rctx.document.getElementById("sfx-outcome-sel").value = "replace_russian";
  rctx.aiSfxSyncOutcomeUi();
  assert.equal(rctx.document.getElementById("sfx-replace-controls").hidden, false);

  // --no-ai-smart rollback hides MA-12 toolbar buttons when smart_enabled === false
  rctx.document.getElementById("redraw-method-sel").replaceChildren = noop;
  rctx.window.mikoAiBridge = {
    ensureSessionOnly: async () => ({
      conversationId: "conv-1",
      request: async () => ({
        json: async () => ({
          editor_enabled: true,
          smart_enabled: false,
          rollback_note: "Режим Smart отключён (--no-ai-smart)",
          methods: [{ id: "fast_cv", label: "Fast · CV", available: true, resolved_executor: "cv_laplace", resolved_executor_label: "CV", supports_prompt: false }],
        }),
      }),
    }),
  };
  await rctx.aiRedrawLoadMethods();
  assert.equal(rctx.aiRedraw.smartEnabled, false);
  assert.equal(rctx.document.getElementById("redraw-btn-candidates").hidden, true);
  assert.equal(rctx.document.getElementById("redraw-btn-sfx").hidden, true);
  assert.equal(rctx.document.getElementById("redraw-btn-upscale").hidden, true);

  // MA-13 Local Workflows UI DOM & rollback controls
  for (const id of [
    "miko-workflows", "miko-wf-rollback", "miko-wf-create-wrap",
    "miko-wf-chat-input", "miko-wf-chat-preview-btn",
    "miko-wf-preset", "miko-wf-lang", "miko-wf-sfx", "miko-wf-boundary",
    "miko-wf-step-p1", "miko-wf-step-p2", "miko-wf-step-p3", "miko-wf-step-p4", "miko-wf-step-p5", "miko-wf-step-p6",
    "miko-wf-opt-address", "miko-wf-opt-qa", "miko-wf-opt-memory", "miko-wf-opt-vision", "miko-wf-opt-partial", "miko-wf-opt-report",
    "miko-wf-st-annotation", "miko-wf-st-retelling", "miko-wf-st-characters", "miko-wf-st-synopsis", "miko-wf-st-timeline",
    "miko-wf-preview-btn", "miko-wf-tpl-name", "miko-wf-tpl-save-btn", "miko-wf-tpl-sel", "miko-wf-tpl-load-btn", "miko-wf-tpl-del-btn",
    "miko-wf-preview-card", "miko-wf-preview-head", "miko-wf-preview-meta", "miko-wf-preview-steps", "miko-wf-preview-unavail",
    "miko-wf-confirm-btn", "miko-wf-cancel-preview-btn",
    "miko-wf-status-card", "miko-wf-active-head", "miko-wf-active-meta", "miko-wf-steps-list",
    "miko-wf-choice-box", "miko-wf-choice-list", "miko-wf-decide-btn",
    "miko-wf-qa-links", "miko-wf-reconcile-alert", "miko-wf-repreview-wrap", "miko-wf-repreview-chk",
    "miko-wf-report-summary", "miko-wf-refresh-btn", "miko-wf-stop-btn", "miko-wf-reconcile-btn", "miko-wf-resume-btn",
    "miko-wf-list-refresh-btn", "miko-wf-list", "miko-wf-status",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing MA-13 DOM element #${id}`);
  }
  assert(ui.includes("async function wfRequest("), "Missing MA-13 wfRequest helper");
  assert(ui.includes("async function wfPreview("), "Missing MA-13 wfPreview helper");
  assert(ui.includes("async function wfConfirm("), "Missing MA-13 wfConfirm helper");
  assert(ui.includes("async function wfDecide("), "Missing MA-13 wfDecide helper");
  assert(ui.includes("async function wfReconcile("), "Missing MA-13 wfReconcile helper");
  assert(ui.includes("async function wfResume("), "Missing MA-13 wfResume helper");

  // MA-14 Optional Local ComfyUI UI DOM & rollback controls
  for (const id of [
    "miko-comfyui", "miko-cf-rollback", "miko-cf-unresolved-alert", "miko-cf-unresolved-text", "miko-cf-reconcile-btn",
    "miko-cf-config-wrap", "miko-cf-enabled", "miko-cf-host", "miko-cf-port", "miko-cf-checkpoint",
    "miko-cf-save-btn", "miko-cf-check-btn", "miko-cf-calibrate-btn", "miko-cf-probe-box",
    "miko-cf-page", "miko-cf-prompt", "miko-cf-steps", "miko-cf-cfg", "miko-cf-denoise", "miko-cf-preview-btn",
    "miko-cf-disclosure-card", "miko-cf-disclosure-head", "miko-cf-disclosure-meta", "miko-cf-disclosure-remains",
    "miko-cf-crop-img", "miko-cf-mask-img", "miko-cf-consent-chk", "miko-cf-start-btn", "miko-cf-cancel-preview-btn",
    "miko-cf-job-card", "miko-cf-job-head", "miko-cf-job-meta", "miko-cf-out-wrap", "miko-cf-out-img",
    "miko-cf-refresh-btn", "miko-cf-cancel-btn", "miko-cf-status",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing MA-14 DOM element #${id}`);
  }
  assert(ui.includes("async function cfRequest("), "Missing MA-14 cfRequest helper");
  assert(ui.includes("async function cfCheckConnection("), "Missing MA-14 cfCheckConnection helper");
  assert(ui.includes("async function cfPreviewTransfer("), "Missing MA-14 cfPreviewTransfer helper");
  assert(ui.includes("async function cfStartConfirmed("), "Missing MA-14 cfStartConfirmed helper");
  assert(ui.includes("async function cfReconcile("), "Missing MA-14 cfReconcile helper");

  // MA-15 Artist, Visual QA (7 classes), Benchmark R03.5 & Full Workflow UI controls
  for (const id of [
    "redraw-neg-prompt-inp", "redraw-denoise-inp", "redraw-vision-hint-btn",
    "redraw-artist-consent-chk", "redraw-artist-caps-note", "redraw-benchmark-btn",
    "miko-qa-vision-chk", "miko-wf-opt-artist", "miko-wf-opt-update-memory",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing MA-15 DOM element #${id}`);
  }
  assert(ui.includes("async function aiRedrawRequestVisionHint("), "Missing MA-15 aiRedrawRequestVisionHint helper");
  assert(ui.includes("async function aiRedrawRunBenchmark("), "Missing MA-15 aiRedrawRunBenchmark helper");
}

async function testMikoChatAutoRetell() {
  const script = ui.slice(ui.lastIndexOf("<script>") + 8, ui.lastIndexOf("</script>"));
  assert(!/localStorage|sessionStorage|innerHTML/.test(script));
  const fields = {};
  const node = () => ({
    style: {}, dataset: {}, classList: { toggle() {}, remove() {} }, children: [], value: "", textContent: "",
    checked: false, hidden: false, disabled: false,
    get firstChild() { return this.children[0]; },
    focus() {}, querySelector: () => node(), setAttribute(k, v) { this[k] = v; },
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
  });
  const get = id => (fields[id] ||= node());
  const el = id => get("miko-" + id);
  el("panel").showModal = () => { el("panel").open = true; };
  el("panel").close = () => { el("panel").open = false; el("panel").onclose(); };
  el("save-history").checked = true;

  const calls = [];
  let savedPayloads = [];
  let generatePayload = null;
  let chatStartCalls = 0;
  let conversation = "conv-retell-1";
  let currentJob = null;

  const context = {
    document: { getElementById: get, createElement: node },
    window: { addEventListener() {} },
    crypto: require("node:crypto").webcrypto,
    AbortController, AbortSignal, TextDecoder, TextEncoder, ReadableStream, Response,
    clearTimeout() {}, setTimeout() { return 1; },
    currentFolder: "LOCAL_CHAPTER", targetLang: "en",
    folderPages: [1, 2, 3].map(i => ({ index: i, filename: `${i}.png`, version: { revision: 2 } })),
    selectedPage: { index: 1, filename: "1.png", version: { revision: 2 } },
    currentBlocks: [{ id: 1 }], activeBlockId: 1, popupBlockId: null,
    pageSavePending: () => false, confirm: () => true,
    async fetch(path, options) {
      calls.push(path);
      if (path === "/ai/session") return { ok: true, headers: { get: () => "sec-retell" } };
      if (path === "/ai/capabilities") {
        return {
          ok: true, status: 200,
          json: async () => ({
            profile: { model: "gemma.gguf", context: 8192 },
            queue: { busy: false, waiting: 0 },
            chat_enabled: true,
            features: { chat: true, reading: true, history: true },
            conversation_id: conversation,
            device: { kind: "gguf", state: "idle", review: null },
          }),
        };
      }
      if (path === "/ai/chat/history/list") return { ok: true, status: 200, json: async () => ({ chats: [] }) };
      const body = options.body ? JSON.parse(options.body) : {};
      if (path === "/ai/chat/history/save") {
        savedPayloads.push(body);
        return { ok: true, status: 200, json: async () => ({ chat: { id: body.id, title: body.title, turns_count: body.turns.length, updated_at: 1000 } }) };
      }
      if (path === "/ai/reading/open") {
        conversation = "conv-chapter-2";
        return {
          ok: true, status: 200,
          json: async () => ({
            conversation_id: conversation, snapshot_id: "snap-ch", version: "v1",
            scope: "chapter", language: "en", lines: 724, total: 50, indexed: 48,
            gaps: { empty: 2 }, partial: false,
          }),
        };
      }
      if (path === "/ai/reading/check") {
        return { ok: true, status: 200, json: async () => ({ snapshot_id: "snap-ch", version: "v1" }) };
      }
      if (path === "/ai/story/open") {
        assert.equal(body.folder_path, "LOCAL_CHAPTER");
        assert.equal(body.target_lang, "en");
        return {
          ok: true, status: 200,
          json: async () => ({
            conversation_id: conversation, scope_id: "scope-retell-1",
            snapshot_version: "v1", pages: 50, lines: 724, partial: true,
          }),
        };
      }
      if (path === "/ai/story/generate") {
        generatePayload = body;
        currentJob = {
          conversation_id: conversation, request_id: body.request_id, job_id: "job-retell-1",
          scope_id: body.scope_id, kind: "retelling", seq: 1, phase: "queued", terminal: false, text: "",
        };
        return { ok: true, status: 202, json: async () => currentJob };
      }
      if (path === "/ai/story/stream") {
        const frame = obj => "data: " + JSON.stringify({ ...currentJob, ...obj }) + "\r\n\r\n";
        const raw =
          frame({ seq: 2, phase: "running", stage_note: "Читаю главу целиком: часть 1 из 3…", delta: "" }) +
          frame({ seq: 3, phase: "running", stage_note: "Собираю полный пересказ по всей главе…", delta: "Мизуки " }) +
          frame({ seq: 4, phase: "done", terminal: true, delta: "попадает в переделку до самого финала.", edition_id: "ed-1" });
        const chunks = new TextEncoder().encode(raw);
        return new Response(new ReadableStream({ start(c) { c.enqueue(chunks); c.close(); } }));
      }
      if (path === "/ai/story/status") {
        return {
          ok: true, status: 200,
          json: async () => ({ ...currentJob, seq: 4, phase: "done", terminal: true, text: "Мизуки попадает в переделку до самого финала.", edition_id: "ed-1" }),
        };
      }
      if (path === "/ai/chat/start") {
        chatStartCalls++;
        return {
          ok: true, status: 202,
          json: async () => ({
            conversation_id: conversation, request_id: body.request_id, job_id: "job-qa-1",
            snapshot_id: "snap-ch", seq: 2, phase: "done", terminal: true, text: "Ответ по странице 3",
            citations: [{ snapshot_id: "snap-ch", page: 3, block: 1, revision: 2, target_lang: "en", filename: "3.png", kind: "translation", quote: "test" }],
          }),
        };
      }
      assert.fail("Unexpected path in testMikoChatAutoRetell: " + path);
    },
  };

  vm.runInNewContext(script, context);
  const settle = () => new Promise(r => setImmediate(r));
  el("open").onclick();
  await settle();
  el("area").value = "chapter";
  await el("area").onchange();
  await settle();

  // 1. Russian full-retelling prompt on an EN chapter auto-routes to Story retelling with output_lang: "ru"
  el("input").value = "перескажи сюжет всей манги, про что тут";
  el("input").oninput();
  await el("send").onclick();
  await settle();
  await settle();

  assert.equal(chatStartCalls, 0, "full retelling prompt must route to Story, not partial Q&A");
  assert(generatePayload, "expected /ai/story/generate call");
  assert.equal(generatePayload.kind, "retelling");
  assert.equal(generatePayload.output_lang, "ru", "Russian question on EN chapter must request Russian output_lang");
  assert.equal(generatePayload.allow_partial, true);
  const retellTurn = el("thread").children.at(-1);
  assert.equal(retellTurn.children[2].textContent, "Мизуки попадает в переделку до самого финала.");
  assert.match(retellTurn.children[3].textContent, /Полный пересказ главы \(50 стр\. · 724 реплик\)/);
  assert.equal(savedPayloads.length, 1, "completed full retelling must be saved to chat history");
  assert.equal(savedPayloads[0].turns[0].assistant, "Мизуки попадает в переделку до самого финала.");

  // 2. Specific single-page question must stay in normal Q&A (/ai/chat/start), NOT trigger full retelling
  el("input").value = "перескажи страницу 3";
  el("input").oninput();
  await el("send").onclick();
  await settle();
  assert.equal(chatStartCalls, 1, "specific page question must stay on regular /ai/chat/start");
}

async function testMinimalMikoAndRetouchStudio() {
  for (const id of [
    "miko-tab-chat", "miko-tab-tools", "miko-scope-hint", "miko-open-retouch-btn",
    "miko-chip-1", "miko-chip-2", "miko-chip-3",
    "btn-open-retouch-studio", "retouch-studio-modal", "rst-pages-list",
    "rst-tool-rect", "rst-tool-brush", "rst-tool-erase", "rst-tool-context", "rst-clear-context-btn",
    "rst-zoom-rng", "rst-zoom-pct-lbl", "rst-zoom-fit-btn", "rst-zoom-mask-btn",
    "rst-scan-btn", "rst-auto-page-btn",
    "rst-auto-isolate-bars-chk", "rst-keep-full-rect-btn", "rst-tool-snap", "rst-mode-mosaic", "rst-mode-translucent", "rst-mode-free",
    "rst-auto-run-mode", "rst-cf-caps", "rst-auto-meta-lbl",
    "rst-eng-fast", "rst-eng-smart", "rst-eng-comfyui",
    "rst-bar-trim-wrap", "rst-trim-black-btn", "rst-trim-white-btn", "rst-smart-uncensor-chk",
    "rst-cf-opts", "rst-cf-host", "rst-cf-port", "rst-cf-ckpt", "rst-cf-check-btn", "rst-cf-save-btn",
    "rst-cf-prompt", "rst-cf-denoise", "rst-cf-tr-en-btn", "rst-cf-lora-row", "rst-cf-lora-1", "rst-cf-lora-1-w",
    "rst-run-btn", "rst-cancel-btn", "rst-result-box", "rst-apply-btn", "rst-rollback-btn",
    "rst-cmp-mode-diff", "rst-restore-brush-btn", "rst-restore-reset-btn", "rst-prev-after-canvas", "rst-prev-diff-canvas",
  ]) {
    assert(ui.includes(`id="${id}"`), `Missing minimalist Miko / Retouch Studio element #${id}`);
  }
  const rstCode = excerpt(
    "    /* ==================== RETOUCH & UNCENSOR STUDIO WINDOW ==================== */",
    "  </script>"
  );
  const map = new Map();
  const mk = () => ({
    hidden: false, disabled: false, checked: false, value: "", textContent: "", src: "", style: {},
    dataset: {}, open: false,
    children: [],
    classList: { set: new Set(), toggle(c, v) { if (v) this.set.add(c); else this.set.delete(c); } },
    setAttribute() {},
    replaceChildren() { this.children = []; },
    append(...els) { this.children.push(...els); },
    appendChild(c) { this.children.push(c); },
    close() { this.open = false; },
    scrollTo() {},
    getBoundingClientRect() { return { width: 500, height: 700, left: 0, top: 0 }; },
  });
  // Canvas subset for the rectangular ROI and pixel-mask paths. Draw a
  // synthetic page and capture the actual /start body, including tight bounds.
  const canvas = () => ({
    getContext() {
      const w = this.width;
      const rgba = this.rgba = new Uint8Array(w * this.height * 4);
      function paint(x,y,width,height,gray) {
        for (let row=y; row<y+height; row++) {
          const start=(row*w+x)*4;
          rgba.fill(gray,start,start+width*4);
        }
      }
      return {
        createImageData: (width,height) => ({data:new Uint8Array(width*height*4)}),
        putImageData: data => rgba.set(data.data),
        fillRect: (x,y,width,height) => paint(x,y,width,height,255),
        getImageData: () => ({data:rgba}),
        drawImage(src,x,y) {
          if (src.rgba) {
            for(let j=0;j<src.height;j++) for(let i=0;i<src.width;i++) {
              if(src.rgba[(j*src.width+i)*4+3]) rgba[((y+j)*w+x+i)*4+3]=255;
            }
            return;
          }
          rgba.fill(175);
          if (src.bars) {
            paint(160-x,300-y,180,4,0);
            paint(160-x,340-y,180,4,0);
          }
          paint(170-x,380-y,60,60,0);
        }
      };
    },
  });
  const rctx = {
    atob, btoa, setTimeout, clearTimeout,
    confirm: () => true,
    document: {
      createElement: tag => tag === "canvas" ? canvas() : mk(),
      getElementById: id => {
        if (id === "rst-mask-canvas") return null;
        if (!map.has(id)) map.set(id, mk());
        return map.get(id);
      },
      querySelectorAll: sel => sel === "#rst-thumbs .rst-thumb" ? (map.get("rst-thumbs")?.children || []) : [],
    },
  };
  vm.runInNewContext(rstCode + "\nthis.rstState = rstState;", rctx);
  const origPollJob = rctx.rstPollJob;
  rctx.rstState.natW = 1000;
  rctx.rstState.natH = 1400;
  rctx.rstState.shapes = [{ kind: "rect", x0: 100, y0: 200, x1: 300, y1: 450 }];
  assert.equal(JSON.stringify(rctx.rstComputeSelectionBounds(rctx.rstState.shapes, 2)), "[98,198,302,452]");

  const control = id => rctx.document.getElementById("rst-"+id);
  const state = rctx.rstState;
  const roi = {kind:"rect",x0:100,y0:200,x1:400,y1:500};
  const img = control("page-img");
  img.naturalWidth=1000;
  state.page={filename:"test.png",version:{revision:1}};
  state.shapes=[];
  const requests=[];
  rctx.rstEnsureCtx=async()=>({conversationId:"test",request:async (route,body)=>{
    requests.push({route,body});
    return {json:async()=>({job_id:"job",phase:"done"})};
  }});
  rctx.rstPollJob=async()=>{};
  assert(!ui.includes('id="rst-verify-adult"') && !ui.includes('id="rst-comfy-consent"'), "no bureaucratic checkboxes in Retouch Studio");
  await rctx.rstResolveStroke(roi,false);
  await rctx.rstStartGeneration();
  assert.equal(state.shapes.length,0,"failed detection must leave no rectangle");
  assert.equal(requests.length,0,"no automatic fallback or manual dispatch on failure");
  state.shapes=[roi];
  rctx.rstSelectionChanged();
  await rctx.rstStartGeneration();
  assert.equal(requests.length,0,"a stale solid frame cannot be sent in bars mode");
  rctx.rstClearSelection();
  img.bars=true;
  await rctx.rstResolveStroke(roi,false);
  assert.equal(control("run-btn").disabled,false,"valid bar mask enables run immediately with zero checkboxes");
  await rctx.rstStartGeneration();
  assert.equal(requests.length,1);
  const {route,body}=requests[0];
  assert.equal(route,"redraw/start");
  assert.equal(body.bars_only,true);
  assert.deepEqual(Array.from(body.explicit_mask_rect),[160,300,340,344]);
  const bytes=Buffer.from(body.explicit_mask_b64,"base64");
  assert.equal(bytes.filter(Boolean).length,1440);
  const largeMask = new Uint8Array(4194304);
  largeMask.fill(255,0,10);
  largeMask.fill(255,4194297);
  assert.equal(JSON.stringify(rctx.rstEncodeMask({data:largeMask}).runs),"[[0,10],[4194297,7]]");
  for (let i=0;i<=40000;i+=2) largeMask[600+i]=255;
  assert.equal(rctx.rstEncodeMask({data:largeMask}).tooLarge,true);
  assert(bytes.subarray(4*180,40*180).every(p=>p===0));
  rctx.rstSelectEngine("smart");
  control("smart-uncensor-chk").checked=true;
  rctx.rstSyncControlsUi();
  assert.equal(control("run-btn").disabled,false);
  state.comfyReady=true;
  rctx.rstSelectEngine("comfyui");
  rctx.rstSyncControlsUi();
  assert.equal(control("run-btn").disabled,false,"ready ComfyUI runs in 1 click without consent checkbox");
  // Photoshop-style zoom clamping (25%..800%) + pixelated class at >=200%
  rctx.rstSetZoom(10);
  assert.equal(state.zoom, 25);
  rctx.rstSetZoom(999);
  assert.equal(state.zoom, 800);
  assert(control("canvas-wrap").classList.set.has("pixelated"), "pixelated rendering enabled at >=200% zoom");
  rctx.rstSetZoom(100);
  assert(!control("canvas-wrap").classList.set.has("pixelated"), "pixelated rendering off at 100%");

  // Manual Context Panel tool ('context' / key 5) passes context_rect without polluting mask A
  rctx.rstSetTool("context");
  assert.equal(state.tool, "context");
  state.contextRect = [100, 220, 460, 480];
  state.comfyReady = true;
  rctx.rstSelectEngine("comfyui");
  rctx.rstSyncControlsUi();
  assert.equal(control("context-row").hidden, false);
  await rctx.rstStartGeneration();
  assert.equal(requests.length, 2);
  assert.deepEqual(Array.from(requests[1].body.context_rect), [100, 220, 460, 480]);
  await rctx.rstRequestVisionHint();
  assert.equal(requests.length, 3);
  assert.equal(requests[2].route, "redraw/artist/vision_hint");
  assert.deepEqual(Array.from(requests[2].body.context_rect), [100, 220, 460, 480]);
  rctx.rstClearContextRect();
  assert.equal(state.contextRect, null);
  assert.equal(control("context-row").hidden, true);
  state.comfyReady = false;
  rctx.rstSyncControlsUi();
  assert.equal(control("run-btn").disabled, true);

  // Non-SDXL checkpoints (Anima/Flux/Krea/LTX) and photoreal checkpoints are flagged & deprioritized vs Illustrious
  assert.equal(rctx.rstIsNonSdxlCheckpoint("ANIMA\\Animalka_v52.safetensors"), true);
  assert.equal(rctx.rstIsNonSdxlCheckpoint("KREA\\finepornV5INT8FP8_v5FP8.safetensors"), true);
  assert.equal(rctx.rstIsNonSdxlCheckpoint("ltx-2.3-22b-dev-fp8.safetensors"), true);
  assert.equal(rctx.rstIsNonSdxlCheckpoint("SDXL\\waiIllustriousSDXL_v170.safetensors"), false);
  assert(rctx.rstScoreSdxlCheckpoint("SDXL\\waiIllustriousSDXL_v170.safetensors") > rctx.rstScoreSdxlCheckpoint("KREA\\finepornV5INT8FP8_v5FP8.safetensors"));
  assert(rctx.rstScoreSdxlCheckpoint("SDXL\\waiIllustriousSDXL_v170.safetensors") > rctx.rstScoreSdxlCheckpoint("ILLUSTRIOUS\\animePopCute_v70f.fp16.safetensors"));

  // Badge never says "Не подключён" when ComfyUI is already reachable
  rctx.rstState.comfyReady = false;
  rctx.rstState.comfyProbe = { reachable: true, checkpoints: ["waiNSFWIllustrious_v14.safetensors"] };
  rctx.rstSyncComfyBadgeUi();
  assert.equal(rctx.document.getElementById("rst-cf-badge").textContent, "Выберите модель");

  // Bar extractor isolates thick 16px black censor bar while preserving thin 2px manga ink lineart
  const bw = 80, bh = 80;
  const rgba = new Uint8Array(bw * bh * 4).fill(245);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
  // Thin 2px ink line at y=10..11 (must NOT be masked!)
  for (let y = 10; y <= 11; y++) {
    for (let x = 5; x < 75; x++) {
      const o = (y * bw + x) * 4;
      rgba[o] = 10; rgba[o + 1] = 10; rgba[o + 2] = 10;
    }
  }
  // Thick 16px censor bar at y=40..55, x=15..65 (MUST be masked!)
  for (let y = 40; y <= 55; y++) {
    for (let x = 15; x <= 65; x++) {
      const o = (y * bw + x) * 4;
      rgba[o] = 12; rgba[o + 1] = 12; rgba[o + 2] = 12;
    }
  }
  const barRes = rctx.rstExtractBarMaskPixels(rgba, null, bw, bh, "black", 3);
  assert(barRes.count > 400, "censor bar must be extracted");
  assert.equal(barRes.data[10 * bw + 40], 0, "thin 2px manga ink outline must stay protected");
  assert.equal(barRes.data[48 * bw + 40], 255, "center of thick black censor bar must be masked");

  // Zero-VRAM RU -> EN prompt tag helper
  const enTags = rctx.rstConvertRuPromptToEnTags("рука держит пенис");
  assert.match(enTags, /hand holding/i);
  assert.match(enTags, /penis/i);
  assert.match(enTags, /uncensored/i);

  // Neural YOLOv11m-seg candidate pixel mask decoding keeps exact pixels between bars protected
  const maskBytes = new Uint8Array(10 * 10);
  maskBytes[0] = 255;
  maskBytes[99] = 255;
  const b64Mask = Buffer.from(maskBytes).toString("base64");
  rctx.atob = s => Buffer.from(s, "base64").toString("binary");
  const yolo = {id:"c_yolo_1",kind:"censor_bar",rect:[10,20,20,30],seg_mask_b64:b64Mask};
  assert.deepEqual(Array.from(rctx.rstCandidatePixels(yolo).data),Array.from(maskBytes));
  rctx.rstClearSelection();
  rctx.rstSelectCandidate({...yolo,seg_mask_b64:"YQ=="});
  assert.equal(state.shapes.length,0,"invalid segmentation never turns into a rectangle");
  img.bars=false;
  rctx.rstSelectCandidate({kind:"censor_bar",id:"cv",rect:[100,200,400,500]});
  assert.equal(state.shapes.length,0,"no pixel evidence in CV box");
  const hint=Buffer.alloc(300*300);
  hint.fill(255,100*300,104*300);
  img.bars=true;
  state.neuralDetectorReady=true;
  rctx.rstScanCandidates=async()=>{
    state.scanRevision=1;
    state.scanCandidates=[{...yolo,rect:[100,200,400,500],seg_mask_b64:hint.toString("base64")}];
    return state.scanCandidates;
  };
  await rctx.rstResolveStroke(roi,false);
  assert.equal(rctx.rstCurrentMask().nonzero,720,"neural hints select just the intersecting bar");
  // A false-positive neural hint on empty/non-bar pixels must not hide real thin bars inside the frame
  const missHint=Buffer.alloc(300*300);
  missHint.fill(255,0,30*300);
  rctx.rstClearSelection();
  state.scanRevision=1;
  state.scanCandidates=[{...yolo,rect:[100,200,400,500],seg_mask_b64:missHint.toString("base64")}];
  await rctx.rstResolveStroke(roi,false);
  assert.equal(rctx.rstCurrentMask().nonzero,1440,"non-matching neural hint falls back to geometric bars inside frame");
  const reqBeforeScan = requests.length;
  await rctx.rstSelectPageBars();
  assert.equal(requests.length, reqBeforeScan, "scanning only creates a draft");
  state.scanRevision=null;
  rctx.rstScanCandidates=async()=>{ state.maskVersion++; };
  await rctx.rstResolveStroke(roi,false);
  assert.equal(state.shapes.length,1,"discard stale scan responses");

  // RT-1: Preview & save race protection (A -> B -> resp B -> resp A, A -> B -> A, poll/error/cancel/close/page/mask)
  rctx.rstPollJob = origPollJob;
  const flush = () => new Promise(r => setImmediate(r));
  const defer = () => {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
  };
  const previewCalls = [];
  const proposeCalls = [];
  const confirmCalls = [];
  let statusResp = null;
  rctx.rstEnsureCtx = async () => ({
    conversationId: "conv-rt1",
    request: async (route, body) => {
      if (route === "redraw/preview") {
        const d = defer();
        previewCalls.push({ route, body, ...d });
        return { json: () => d.promise };
      }
      if (route === "redraw/status") {
        return { json: async () => statusResp };
      }
      if (route === "actions/propose") {
        proposeCalls.push(body);
        return { json: async () => ({ status: "ready", proposal_id: "prop-" + proposeCalls.length }) };
      }
      if (route === "actions/confirm") {
        confirmCalls.push(body);
        return { json: async () => ({ status: "done", result: { revision: 2 } }) };
      }
      if (route === "redraw/cancel") {
        return { json: async () => ({ status: "cancelled" }) };
      }
      throw new Error("Unexpected RT-1 route: " + route);
    },
  });
  const afterImg = control("prev-after-img");
  const beforeImg = control("prev-before-img");
  const applyBtn = control("apply-btn");
  const makeJob = (id = "job-rt1") => ({
    id,
    conversationId: "conv-rt1",
    page: "test.png",
    revision: 1,
    maskVersion: state.maskVersion,
    phase: "done",
    variantsRequested: 2,
    variants: [
      { variant_id: "vA", index: 0, speculative_reconstruction: false },
      { variant_id: "vB", index: 1, speculative_reconstruction: true },
    ],
    selectedVariantId: null,
    loadedVariantId: null,
    thumbCache: new Map(),
    baseLoaded: false,
    stale: false,
    pollTimer: null,
  });

  // Case 1: Select A (request in flight), then select B; B resolves first, then stale A resolves later.
  // Button must stay disabled during loading, screen must keep B, and apply must save B.
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };
  state.job = makeJob("job-race");
  afterImg.src = "";
  beforeImg.src = "";
  const selA = rctx.rstSelectVariant("vA");
  assert.equal(applyBtn.disabled, true, "RT-1: apply must be disabled while A is loading");
  await flush();
  const selB = rctx.rstSelectVariant("vB");
  assert.equal(applyBtn.disabled, true, "RT-1: apply must stay disabled while B is loading");
  await flush();
  const reqA = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vA");
  const reqBase = previewCalls.find(c => c.body.view === "base_full");
  const reqB = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vB");
  assert(reqA && reqB && reqBase, "RT-1: both variant_full and base_full requests dispatched");
  reqBase.resolve({ image_data_url: "data:image/png;base64,BASE" });
  reqB.resolve({ image_data_url: "data:image/png;base64,VB" });
  await selB;
  assert.equal(afterImg.src, "data:image/png;base64,VB", "RT-1: B rendered when B arrives");
  assert.equal(applyBtn.disabled, false, "RT-1: apply enabled once B is loaded");
  // Now late A arrives! It MUST NOT overwrite B on screen or alter saved variant!
  reqA.resolve({ image_data_url: "data:image/png;base64,VA" });
  await selA;
  assert.equal(afterImg.src, "data:image/png;base64,VB", "RT-1: late A response must not overwrite B");
  assert.equal(applyBtn.disabled, false, "RT-1: apply remains enabled for loaded B");
  await rctx.rstApplySelectedVariant();
  assert.equal(proposeCalls.length, 1, "RT-1: propose sent once");
  assert.equal(proposeCalls[0].args.variant_id, "vB", "RT-1: saved variant_id matches visible B");

  // Case 2: A -> B -> A repeat selection (all 3 in flight); stale B and first A must not overwrite second A.
  previewCalls.length = 0;
  proposeCalls.length = 0;
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };
  state.job = makeJob("job-aba");
  afterImg.src = "";
  const pA1 = rctx.rstSelectVariant("vA");
  await flush();
  const pB1 = rctx.rstSelectVariant("vB");
  await flush();
  const pA2 = rctx.rstSelectVariant("vA");
  await flush();
  const vReqs = previewCalls.filter(c => c.body.view === "variant_full");
  assert.equal(vReqs.length, 3, "RT-1: A->B->A dispatched 3 preview requests");
  previewCalls.filter(c => c.body.view === "base_full").forEach(c => c.resolve({ image_data_url: "data:image/png;base64,BASE" }));
  vReqs[2].resolve({ image_data_url: "data:image/png;base64,VA_SECOND" });
  await pA2;
  assert.equal(afterImg.src, "data:image/png;base64,VA_SECOND");
  vReqs[1].resolve({ image_data_url: "data:image/png;base64,VB_STALE" });
  vReqs[0].resolve({ image_data_url: "data:image/png;base64,VA_FIRST_STALE" });
  await Promise.all([pA1, pB1]);
  assert.equal(afterImg.src, "data:image/png;base64,VA_SECOND", "RT-1: stale B and first A must not overwrite second A");
  await rctx.rstApplySelectedVariant();
  assert.equal(proposeCalls[0].args.variant_id, "vA", "RT-1: A->B->A saves A");

  // Case 2b: Slow img.decode() keeps apply disabled until decoding completes, and page switch invalidates it.
  previewCalls.length = 0;
  proposeCalls.length = 0;
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };
  state.job = makeJob("job-decode");
  const decGate = defer();
  afterImg.decode = () => decGate.promise;
  const pDec = rctx.rstSelectVariant("vA");
  await flush();
  previewCalls.filter(c => c.body.view === "base_full").forEach(c => c.resolve({ image_data_url: "data:image/png;base64,BASE" }));
  previewCalls.find(c => c.body.view === "variant_full").resolve({ image_data_url: "data:image/png;base64,VA_DEC" });
  await flush();
  assert.equal(applyBtn.disabled, true, "RT-1: apply stays disabled while img.decode() is pending");
  // Switch page while decode is pending -> must discard when decode finishes
  state.page = { filename: "other_page.png", version: { revision: 1 } };
  decGate.resolve();
  await pDec;
  assert.equal(applyBtn.disabled, true, "RT-1: page switch during decode blocks apply");
  await rctx.rstApplySelectedVariant();
  assert.equal(proposeCalls.length, 0, "RT-1: cannot apply after page switch");
  delete afterImg.decode;
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };

  // Case 3: Polling reports phase=done while variant preview is STILL loading -> apply stays disabled until loaded.
  previewCalls.length = 0;
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };
  state.job = makeJob("job-poll");
  state.job.phase = "running";
  state.job.variants = [];
  afterImg.src = "";
  applyBtn.disabled = true;
  statusResp = {
    phase: "done",
    stale: false,
    variants: [
      { variant_id: "vA", index: 0, speculative_reconstruction: false },
      { variant_id: "vB", index: 1, speculative_reconstruction: false },
    ],
  };
  const pollP = rctx.rstPollJob();
  await flush();
  assert.equal(applyBtn.disabled, true, "RT-1: poll done must not enable apply before variant_full loads");
  const pollVarReq = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vA");
  const pollBaseReq = previewCalls.find(c => c.body.view === "base_full");
  assert(pollVarReq, "RT-1: poll triggered initial variant_full load");
  if (pollBaseReq) pollBaseReq.resolve({ image_data_url: "data:image/png;base64,BASE" });
  pollVarReq.resolve({ image_data_url: "data:image/png;base64,VA_POLL" });
  await pollP;
  assert.equal(afterImg.src, "data:image/png;base64,VA_POLL");
  assert.equal(applyBtn.disabled, false, "RT-1: apply enabled after poll's initial variant finishes loading");

  // Case 4: Load error on B keeps apply disabled (cannot save old A), retry B succeeds.
  previewCalls.length = 0;
  proposeCalls.length = 0;
  const errB = rctx.rstSelectVariant("vB");
  assert.equal(applyBtn.disabled, true, "RT-1: switching to B disables apply immediately");
  await flush();
  const errReqB = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vB");
  assert(errReqB, "RT-1: B preview dispatched");
  errReqB.reject(new Error("network fail"));
  await errB;
  assert.equal(applyBtn.disabled, true, "RT-1: failed B preview keeps apply disabled");
  await rctx.rstApplySelectedVariant();
  assert.equal(proposeCalls.length, 0, "RT-1: cannot apply when selected variant failed to load");
  const retryB = rctx.rstSelectVariant("vB");
  await flush();
  const retryReqB = previewCalls.filter(c => c.body.view === "variant_full" && c.body.variant_id === "vB").pop();
  retryReqB.resolve({ image_data_url: "data:image/png;base64,VB_RETRY" });
  await retryB;
  assert.equal(afterImg.src, "data:image/png;base64,VB_RETRY");
  assert.equal(applyBtn.disabled, false, "RT-1: retry B re-enables apply");

  // Case 5: Mask drift / page change / cancel / modal close invalidate in-flight preview and block apply.
  previewCalls.length = 0;
  proposeCalls.length = 0;
  const driftSel = rctx.rstSelectVariant("vA");
  await flush();
  const driftReq = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vA");
  state.maskVersion++;
  driftReq.resolve({ image_data_url: "data:image/png;base64,VA_DRIFT" });
  await driftSel;
  assert.notEqual(afterImg.src, "data:image/png;base64,VA_DRIFT", "RT-1: maskVersion drift discards late preview");
  assert.equal(applyBtn.disabled, true, "RT-1: maskVersion drift keeps apply disabled");
  await rctx.rstApplySelectedVariant();
  assert.equal(proposeCalls.length, 0, "RT-1: maskVersion drift blocks apply");

  // Cancel invalidates in-flight preview
  previewCalls.length = 0;
  state.job = makeJob("job-cancel");
  const cancelSel = rctx.rstSelectVariant("vA");
  await flush();
  const cancelReq = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vA");
  await rctx.rstCancelGeneration();
  cancelReq.resolve({ image_data_url: "data:image/png;base64,VA_CANCELLED" });
  await cancelSel;
  assert.notEqual(afterImg.src, "data:image/png;base64,VA_CANCELLED", "RT-1: cancel discards late preview");
  assert.equal(applyBtn.disabled, true, "RT-1: cancel keeps apply disabled");

  // Closing Retouch Studio modal invalidates finished job & in-flight preview
  previewCalls.length = 0;
  state.job = makeJob("job-close");
  const modalEl = rctx.document.getElementById("retouch-studio-modal");
  modalEl.open = true;
  const closeSel = rctx.rstSelectVariant("vA");
  await flush();
  const closeReq = previewCalls.find(c => c.body.view === "variant_full" && c.body.variant_id === "vA");
  rctx.closeRetouchStudio();
  closeReq.resolve({ image_data_url: "data:image/png;base64,VA_CLOSED" });
  await closeSel;
  assert.equal(state.job, null, "RT-1: closeRetouchStudio clears job");
  assert.notEqual(afterImg.src, "data:image/png;base64,VA_CLOSED", "RT-1: close discards late preview");
  // RT-4: Mosaic & Translucent modes set appropriate denoise defaults and send explicit censor_prep_mode
  const rt4Reqs = [];
  rctx.rstPollJob = async () => {};
  rctx.rstEnsureCtx = async () => ({
    conversationId: "conv-rt4",
    request: async (route, body) => {
      rt4Reqs.push({ route, body });
      return { json: async () => ({ job_id: "job-rt4", phase: "done" }) };
    },
  });
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 1 } };
  state.comfyReady = true;
  rctx.rstSelectEngine("comfyui");
  rctx.rstSetMode("mosaic");
  assert.equal(control("cf-denoise").value, "0.70", "RT-4: mosaic suggests denoise 0.70");
  state.shapes = [{ kind: "rect", x0: 120, y0: 220, x1: 220, y1: 320 }];
  rctx.rstSelectionChanged();
  await rctx.rstStartGeneration();
  assert.equal(rt4Reqs[0].body.censor_prep_mode, "mosaic", "RT-4: mosaic sends censor_prep_mode=mosaic");
  assert.equal(rt4Reqs[0].body.occluded_region, true, "RT-4: mosaic sets occluded_region=true");
  assert.equal(rt4Reqs[0].body.denoise, 0.7, "RT-4: mosaic sends honest denoise 0.70");

  rctx.rstSetMode("translucent");
  assert.equal(control("cf-denoise").value, "0.60", "RT-4: translucent suggests denoise 0.60");
  state.shapes = [{ kind: "rect", x0: 120, y0: 220, x1: 220, y1: 320 }];
  rctx.rstSelectionChanged();
  await rctx.rstStartGeneration();
  assert.equal(rt4Reqs[1].body.censor_prep_mode, "translucent", "RT-4: translucent sends censor_prep_mode=translucent");
  assert.equal(rt4Reqs[1].body.occluded_region, true, "RT-4: translucent sets occluded_region=true");
  assert.equal(rt4Reqs[1].body.denoise, 0.6, "RT-4: translucent sends honest denoise 0.60");

  rctx.rstSetMode("bars");
  assert.equal(control("cf-denoise").value, "0.90", "RT-4: bars restores denoise 0.90 without Fooocus");
  // P0-1: Honest denoise slider — Fooocus defaults bars to 1.00 when switching to bars, and label matches slider honestly
  state.comfyProbe = { reachable: true, has_fooocus_inpaint: true, checkpoints: ["waiIllustriousSDXL.safetensors"] };
  rctx.rstSyncDenoiseLabel();
  assert.equal(control("cf-denoise-lbl").textContent, "0.90", "P0-1: denoise label honestly matches slider (no hidden override)");
  rctx.rstSetMode("mosaic");
  assert.equal(control("cf-denoise-lbl").textContent, "0.70", "RT-5: mosaic keeps honest 0.70 label");
  rctx.rstSetMode("bars");
  assert.equal(control("cf-denoise").value, "1.00", "P0-1: switching to bars with Fooocus defaults slider to 1.00");
  assert.equal(control("cf-denoise-lbl").textContent, "1.00", "P0-1: denoise label reflects 1.00");

  // P0-1 & P0-4: Seed randomization + lock toggle + prompt clear button + page switch reset
  assert.equal(typeof rt4Reqs[0].body.seed, "number", "P0-1: Artist request includes explicit seed");
  assert(rt4Reqs[0].body.seed > 0, "P0-1: seed is positive integer");
  state.lastSeed = 777777;
  rctx.rstToggleSeedLock();
  assert.equal(state.seedLocked, true, "P0-1: seed lock enabled");
  state.shapes = [{ kind: "rect", x0: 120, y0: 220, x1: 220, y1: 320 }];
  rctx.rstSetMode("mosaic");
  state.shapes = [{ kind: "rect", x0: 120, y0: 220, x1: 220, y1: 320 }];
  rctx.rstSelectionChanged();
  await rctx.rstStartGeneration();
  assert.equal(rt4Reqs[2].body.seed, 777777, "P0-1: locked seed is reused");
  rctx.rstToggleSeedLock();
  assert.equal(state.seedLocked, false, "P0-1: seed lock toggled back off");
  control("cf-prompt").value = "manual test prompt";
  rctx.rstSyncComfyLangHint();
  assert.equal(control("cf-clear-prompt-btn").hidden, false, "P0-4: clear prompt button visible when prompt non-empty");
  rctx.rstClearComfyPrompt();
  assert.equal(control("cf-prompt").value, "", "P0-4: clear prompt resets textarea for WD14");
  assert.equal(control("cf-clear-prompt-btn").hidden, true, "P0-4: clear prompt button hidden when empty");
  rctx.rstSetMode("bars");

  // RT-6: Diff compare mode and Restore-Original partial undo strokes forwarded in actions/propose
  rctx.rstSetCompareMode("diff");
  assert.equal(control("prev-diff-card").hidden, false, "RT-6: diff card shown in diff mode");
  assert.equal(control("prev-after-card").hidden, true, "RT-6: after card hidden in diff mode");
  rctx.rstSetCompareMode("after");
  const rt6Proposes = [];
  rctx.rstEnsureCtx = async () => ({
    conversationId: "conv-rt6",
    request: async (route, body) => {
      if (route === "actions/propose") {
        rt6Proposes.push(body);
        return { json: async () => ({ status: "ready", proposal_id: "prop-rt6" }) };
      }
      if (route === "actions/confirm") return { json: async () => ({ status: "done", result: { revision: 3 } }) };
      return { json: async () => ({ pages: [] }) };
    },
  });
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 2 } };
  state.job = {
    id: "job-rt6",
    conversationId: "conv-rt6",
    page: "test.png",
    revision: 2,
    maskVersion: state.maskVersion,
    phase: "done",
    variantsRequested: 1,
    variants: [{ variant_id: "v1", index: 0, speculative_reconstruction: false }],
    selectedVariantId: "v1",
    loadedVariantId: "v1",
    selectSeq: 1,
    compareRect: [100, 100, 300, 300],
    restoreStrokes: [{ radius: 14, points: [[150, 160], [170, 165]] }],
    thumbCache: new Map(),
    baseLoaded: true,
    stale: false,
    pollTimer: null,
  };
  await rctx.rstApplySelectedVariant();
  assert.equal(rt6Proposes.length, 1, "RT-6: apply sent propose");
  assert.equal(rt6Proposes[0].args.restore_strokes.length, 1, "RT-6: restore_strokes forwarded to apply_redraw_layer");
  assert.deepEqual(rt6Proposes[0].args.restore_strokes[0].points, [[150, 160], [170, 165]]);

  // RT-8: Optional LoRA selector populates from probe and forwards loras[] in redraw/start
  state.comfyProbe = {
    reachable: true,
    checkpoints: ["SDXL\\NoobAI-XL-Vpred-1.0.safetensors"],
    loras: ["SDXL\\decensor_v2.safetensors"],
    has_model_sampling_discrete: true,
    has_lanpaint_ksampler: true,
    tile_controlnet_model: "xinsir-controlnet-tile-sdxl-1.0.safetensors",
  };
  rctx.rstSyncComfyBadgeUi("SDXL\\NoobAI-XL-Vpred-1.0.safetensors");
  assert.equal(control("cf-lora-row").hidden, false, "RT-8: LoRA row shown when ComfyUI reports LoRAs");
  control("cf-lora-1").value = "SDXL\\decensor_v2.safetensors";
  control("cf-lora-1-w").value = "0.85";
  const rt8Reqs = [];
  rctx.rstPollJob = async () => {};
  rctx.rstEnsureCtx = async () => ({
    conversationId: "conv-rt8",
    request: async (route, body) => {
      rt8Reqs.push({ route, body });
      return { json: async () => ({ job_id: "job-rt8", phase: "done" }) };
    },
  });
  state.natW = 1000;
  state.natH = 1400;
  state.page = { filename: "test.png", version: { revision: 3 } };
  state.comfyReady = true;
  rctx.rstSelectEngine("comfyui");
  rctx.rstSetMode("mosaic");
  state.shapes = [{ kind: "rect", x0: 120, y0: 220, x1: 220, y1: 320 }];
  rctx.rstSelectionChanged();
  await rctx.rstStartGeneration();
  assert.equal(rt8Reqs[0].route, "redraw/start");
  assert.equal(
    JSON.stringify(rt8Reqs[0].body.loras),
    JSON.stringify([{ name: "SDXL\\decensor_v2.safetensors", strength: 0.85 }]),
  );
}

const watchdog=setTimeout(()=>{throw Error("UI test timeout");},15000);
Promise.all([testMikoReadiness(), testMikoStory(), testMikoChatAutoRetell(), testMinimalMikoAndRetouchStudio(), testSavedPage(), testMonitor(), testFolderRecovery(), testModelCatalogAndQwen4(), testEditor(), testChapterEditor(), testChapterFont(), testReadings(), testExtension(), testUiAccessibilityAndModals(), testAiRedrawManualMask()]).then(()=>console.log("OK: Miko readiness and chat, auto full-chapter retelling, minimalist Miko & Retouch Studio, Story scopes, drafts and export, SSE and polling, folder recovery, Qwen4 catalog, draft protection, editor, AI Redraw & Smart/SFX/Upscale, kana and kanji, chapter import and render, find, reports, extension, UI accessibility, modals, syntax and unique IDs")).catch(e=>{console.error(e);process.exitCode=1}).finally(()=>clearTimeout(watchdog));
