// Run from the workspace root with node crates/miko-server/tests/reliability-ui.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ui = fs.readFileSync("web_studio.html", "utf8");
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

const watchdog=setTimeout(()=>{throw Error("UI test timeout");},15000);
Promise.all([testSavedPage(), testMonitor(), testFolderRecovery(), testModelCatalogAndQwen4(), testEditor(), testChapterEditor(), testChapterFont(), testReadings(), testExtension(), testUiAccessibilityAndModals()]).then(()=>console.log("OK: SSE and polling, folder recovery, Qwen4 catalog, draft protection, editor, kana and kanji, chapter import and render, find, reports, extension, UI accessibility, modals, syntax and unique IDs")).catch(e=>{console.error(e);process.exitCode=1}).finally(()=>clearTimeout(watchdog));
