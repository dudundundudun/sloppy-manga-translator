// Run from the workspace root with node crates/miko-server/tests/reliability-ui.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ui = fs.readFileSync("web_studio.html", "utf8");
for (const match of ui.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) new vm.Script(match[1]);
for (const name of ["background","content","grant"]) new vm.Script(fs.readFileSync("extension/" + name + ".js", "utf8"));
const ids = [...ui.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi,"").matchAll(/\sid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);

function excerpt(start, end) {
  const a=ui.indexOf(start), b=ui.indexOf(end,a+1);
  assert(a>=0 && b>a,start);
  return ui.slice(a,b);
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
  assert.equal(ctx.acceptPageResponse(other,ctx.clientEditRevision,{version:{revision:7}}),false);
  assert.equal(page.version.revision,5);
}

async function testExtension(){
  const calls = [], ignored = {addListener(){}};
  let handle;
  const chrome = {action:{onClicked:ignored}, commands:{onCommand:ignored}, runtime:{id:"test", onMessage:{addListener(fn){handle=fn}}}};
  const fetch = async (url,options)=>{
    const payload=JSON.parse(options.body);
    const path=new URL(url).pathname;
    calls.push({path,action:payload.action});
    if(path==="/translate") return new Promise((_,reject)=>options.signal.addEventListener("abort",()=>reject(Object.assign(new Error("cancel"),{name:"AbortError"}))));
    return {ok:true,headers:{get:()=>"application/json"},json:async()=>({})};
  };
  vm.runInNewContext(fs.readFileSync("extension/background.js","utf8"),{chrome,fetch,setTimeout,clearTimeout,AbortController,console:{error(){}}});
  const send=msg=>new Promise(resolve=>handle(msg,{id:"test",tab:{id:7}},resolve));

  const request=send({action:"TRANSLATE_IMAGE",requestId:"img",imageBase64:"dummy"});
  await new Promise(resolve=>setImmediate(resolve));
  const cancel=await send({action:"CANCEL_TRANSLATE",requestId:"img"});
  assert.equal(cancel.data.cancelled,1);
  assert.equal((await request).ok,false);
  await new Promise(resolve=>setImmediate(resolve));
  assert(!calls.some(c=>c.path==="/folder_control"&&c.action==="abort_request"));

}
Promise.all([testEditor(), testExtension()]).then(()=>console.log("OK: editor, extension, syntax and unique IDs")).catch(e=>{console.error(e);process.exitCode=1});
