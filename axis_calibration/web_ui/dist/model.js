import {add,sub,mul,unit,makeOrbit,orbitCamera,projectModel,canvasPixel,panOrbit,setPerspective,spatialPreview,movementGuides,pointViewInfo,pointRadiusPixels} from "/model_math.mjs";

const $=id=>document.getElementById(id), clone=value=>JSON.parse(JSON.stringify(value));
const keys=["origin","x","y","z"], colors={origin:"#e7edf5",x:"#ff666b",y:"#6cdb96",z:"#76adff"};
const canvas=$("sp-canvas"), ctx=canvas.getContext("2d");
const state={document:null,revision:0,preview:null,scene:null,orbit:null,initialOrbit:null,
  image:null,imageUrl:null,frame:null,width:0,height:0,tool:"orbit",drag:null,
  dirty:false,frameBusy:false,paused:false,saving:0,history:[],queue:Promise.resolve(),
  job:{status:"idle"},result:null,resultKey:null,pollBusy:false,
  adjustment:null,sliderAnchor:null,sliderSpan:.1,sliderCanceled:false,appearance:"solid",opacity:.12,
  hoverAxis:null,focusAxis:null};

function message(text){$("sp-message").textContent=text||"";$("sp-message").hidden=!text;}
function saved(text,pending){$("sp-save").textContent=text;$("sp-save").classList.toggle("unsaved",!!pending);}
function format(point,digits=5){return "[ "+point.map(v=>(Math.abs(v)<1e-9?0:v).toFixed(digits)).join(", ")+" ]";}
function currentSelection(){return state.adjustment?state.adjustment.document:state.document;}
function currentPreview(){return state.adjustment?state.adjustment.preview:state.preview;}
function originalPick(key){
  if(!state.document)return null;
  const source=state.document.pick_sources[key];
  if(!source)return null;
  return source.method==="gs_alpha_weighted_depth"?state.document.points_model[key]:
    source.reference_pick&&source.reference_pick.point_model;
}
function wholeModelRange(){
  const bounds=state.scene.reference_bounds_model;
  return bounds?Math.max(...sub(bounds.maximum,bounds.minimum)):state.scene.radius_model*2;
}

async function request(path,payload,binary=false){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),30000);
  try{
    const options={cache:"no-store",signal:controller.signal};
    if(payload!==undefined){options.method="POST";options.headers={"Content-Type":"application/json"};options.body=JSON.stringify(payload);}
    const response=await fetch(path,options);
    if(!response.ok){const error=await response.json();throw new Error(error.error||"服务器请求失败");}
    return binary?response:await response.json();
  }catch(error){
    if(error.name==="AbortError")throw new Error("服务器响应超时，请检查 SSH 转发后重试。");
    throw error;
  }finally{clearTimeout(timer);}
}

function receive(value){
  state.document=value.document;state.revision=value.revision;state.preview=value.preview;
  state.previewError=value.preview_error;updateTools();draw();
  if(state.result && state.result.data.mode==="spatial")$("sp-stale").hidden=false;
}

function transact(action,record=true){
  if(!state.document)return Promise.resolve();
  const task=state.queue.then(async()=>{
    state.saving++;saved("三维选点保存中…",true);updateTools();
    const previous=clone(state.document);
    try{
      const value=await action(state.document,state.revision);
      if(record){state.history.push(previous);if(state.history.length>60)state.history.shift();}
      receive(value);saved("三维选点已保存",false);return value;
    }catch(error){saved("保存失败 · 可导出备份",true);message(error.message);throw error;}
    finally{state.saving--;updateTools();}
  });
  state.queue=task.catch(()=>{});
  return task;
}

function mutate(change,record=true){
  return transact((document,revision)=>{
    const next=clone(document);change(next);next.revision=revision;
    return request("/api/model/selection",next);
  },record);
}

function selectTool(key){
  if(state.adjustment&&!state.adjustment.committing)commitAdjustment().catch(()=>{});
  if(state.tool!==key)state.sliderAnchor=null;
  state.tool=key;
  canvas.style.cursor=key==="orbit"?"grab":"crosshair";
  updateTools();draw();
}

function updateTools(){
  if(!state.document)return;
  const selection=currentSelection(),points=selection.points_model,pair=selection.axis_pair,preview=currentPreview();
  const editing=!!state.adjustment;
  const missing="xyz".split("").find(key=>!pair.includes(key));
  window.document.querySelectorAll("[data-sp-point]").forEach(button=>{
    const key=button.dataset.spPoint,point=points[key];
    button.classList.toggle("selected",state.tool===key);
    button.querySelector("strong").textContent=key==="origin"?"原点":
      key===pair[0]?key.toUpperCase()+" 主轴方向点":
      key===pair[1]?key.toUpperCase()+" 平面参考点":key.toUpperCase()+" 校验点（可选）";
    button.querySelector("[data-sp-coordinate]").textContent=point?format(point,3):
      (key===missing?"右手推导，可选校验":"未选点");
  });
  window.document.querySelectorAll("[data-sp-sign]").forEach(button=>{
    const key=button.dataset.spSign,reversed=selection.axis_signs[key]<0;
    button.textContent=reversed?"−":"+";button.classList.toggle("reversed",reversed);
    button.disabled=!points[key]||state.paused||state.saving>0||editing;
  });
  $("sp-orbit").classList.toggle("selected",state.tool==="orbit");
  if(window.document.activeElement!==$("sp-pair"))$("sp-pair").value=pair;
  $("sp-pair").disabled=state.paused||state.saving>0||editing;
  $("sp-apply").disabled=!preview||state.paused||state.saving>0||editing;
  $("sp-clear").disabled=state.tool==="orbit"||!points[state.tool]||state.saving>0||state.paused||editing;
  $("sp-undo").disabled=!state.history.length||state.saving>0||state.paused||editing;
  const point=points[state.tool];
  ["sp-x","sp-y","sp-z"].forEach((id,index)=>{
    if(window.document.activeElement!==$(id))$(id).value=point?Number(point[index].toFixed(7)):"";
    $(id).disabled=state.saving>0||state.paused||state.tool==="orbit";
  });
  updateSliders(point);
  if(window.document.activeElement!==$("sp-length"))$("sp-length").value=selection.axis_length_model===null?"":selection.axis_length_model;
  $("sp-length").disabled=state.saving>0||state.paused||editing;
  $("sp-update-position").disabled=state.saving>0||state.paused||state.tool==="orbit";
  $("sp-nearer").disabled=$("sp-farther").disabled=state.saving>0||state.paused||!point||editing;
  const source=selection.pick_sources[state.tool];
  $("sp-pick-info").textContent=editing?"正在预览三维位置，松手后自动保存。":source&&source.method==="gs_alpha_weighted_depth"?
    "GS 覆盖 "+(source.alpha*100).toFixed(1)+"% · 深度分散度 "+source.depth_std_model.toFixed(4)+
      " 模型单位。"+(source.warning||""):
    (source?"此点使用原模型 XYZ 坐标微调。":"");
  if(state.paused)$("sp-hint").textContent="正在生成验证图，三维视图稍后恢复";
  else if(state.appearance==="inspect")$("sp-hint").textContent="半透明检查 · 可旋转和用 XYZ 滑条微调 · 新选点请切回实体";
  else if(point)$("sp-hint").textContent="当前点可用右侧 XYZ 滑条微调；点击模型可重新选点，拖动可旋转";
  else if(state.tool==="orbit")$("sp-hint").textContent=preview?"坐标轴已预览，可旋转检查后应用":"拖动旋转观察，再选择右侧的原点 O";
  else if(state.tool==="origin")$("sp-hint").textContent="点击物体表面定义原点 O；拖动仍可旋转";
  else $("sp-hint").textContent="点击 "+state.tool.toUpperCase()+
    (state.tool===missing?" 校验点（可选）":" 参考点")+"；拖动仍可旋转";
  if(preview){
    const info=preview.diagnostics.axes;
    $("sp-frame-info").textContent=info.primary.toUpperCase()+" 主轴固定；"+
      info.secondary.toUpperCase()+" 参考方向正交化 "+info.secondary_correction_deg.toFixed(2)+"°；"+
      info.inferred.toUpperCase()+" 按右手规则生成。"+
      (info.check_axis_error_deg!==null?" 校验误差 "+info.check_axis_error_deg.toFixed(2)+"°。":"");
    $("sp-live").hidden=false;
    $("sp-live-values").textContent="O = "+format(preview.origin_model,7)+"\n"+
      ["x","y","z"].map(key=>"+"+key.toUpperCase()+" = "+format(preview.axes_model[key],7)).join("\n");
  }else{
    $("sp-frame-info").textContent=(state.adjustment?state.adjustment.previewError:state.previewError)||"尚未选齐参考点";
    $("sp-live").hidden=true;
  }
  $("sp-coordinate").textContent=point?state.tool.toUpperCase()+" 模型坐标 "+format(point,4):"所有选点均使用原模型坐标";
  const bounds=state.scene&&state.scene.reference_bounds_model;
  $("sp-bounds").disabled=!bounds;
  $("sp-opacity").disabled=state.appearance!=="inspect"||state.paused;
  $("sp-opacity-value").textContent=Math.round(state.opacity*100)+"%";
  $("sp-inspection-note").textContent=(state.appearance==="inspect"?
    "半透明模式可旋转并微调已有点；新选点请切回实体。":"半透明检查可观察内部位置，斜视 / 侧视 / 俯视可辅助核对。")+
    (bounds&&$("sp-bounds").checked?(points.origin?
      " O − 参考中心 C = "+format(sub(points.origin,bounds.center),3)+"（模型单位）。":
      " 黄色框与中心 C 仅为居中参考。"):"")+
    (bounds&&$("sp-bounds").checked?" 参考中心是估算值。":"");
  updateMovementHelp();
  updatePointPosition();
}

function updatePointPosition(){
  const point=state.document&&currentSelection().points_model[state.tool],bounds=state.scene&&state.scene.reference_bounds_model;
  const busy=state.saving>0||state.paused||!!state.adjustment,original=originalPick(state.tool);
  $("sp-position-info").hidden=!point;
  $("sp-restore-pick").disabled=busy||!original||!!(point&&original.every((v,i)=>Math.abs(v-point[i])<1e-10));
  $("sp-center-origin").disabled=busy||state.tool!=="origin"||!bounds;
  $("sp-whole-range").disabled=busy;
  if(!point)return;
  const info=pointViewInfo(point,bounds,state.frame&&state.frame.camera,state.width,state.height);
  $("sp-position-values").textContent="模型 XYZ = "+format(point,4)+
    (info.screen?"\n画面像素 = "+format(info.screen.slice(0,2),2):"")+
    (info.camera_z!==null?"\n点的相机深度 = "+info.camera_z.toFixed(4):"")+
    (info.reference_camera_z!==null?"\n参考中心深度 = "+info.reference_camera_z.toFixed(4):"")+
    (bounds?"\n移向中心 ΔXYZ = "+format(info.offset_to_center,4):"");
  $("sp-position-hint").textContent=bounds?
    (info.inside_reference_bounds?"当前点在参考范围内（范围为估算）。":
      "当前点在参考范围外，距 C "+info.distance_to_center.toFixed(3)+" 模型单位。")+
    " 画面上的重叠不能判断三维位置，可换侧视核对；C 为估算中心。":
    "坐标保存在原模型三维空间中，缩放只改变相机。";
}

function selectedMovementGuides(){
  const point=state.document&&currentSelection().points_model[state.tool];
  return point&&state.frame&&state.width?movementGuides(point,state.frame.camera,state.width,state.height):[];
}

function activeMovementAxis(){
  const draft=state.adjustment;
  return draft&&draft.key===state.tool&&draft.activeAxis?draft.activeAxis:state.hoverAxis||state.focusAxis;
}

function updateMovementHelp(guides=selectedMovementGuides()){
  const point=state.document&&currentSelection().points_model[state.tool],active=activeMovementAxis();
  $("sp-motion-guides").disabled=!point;
  $("sp-motion-hint").textContent=!point?"选中一个点后，查看彩色移动箭头，再对照目标位置拖动滑条。":
    !guides.length?"当前点尚未显示在画面中，可重置或调整视角后查看移动方向。":
    "滑条右移 = 正向 +，左移 = 负向 −。虚线箭头显示移动方向，悬停滑条可突出对应轴。"+
    (guides.some(guide=>guide.depth_aligned)?" ⊙ 靠近你，⊗ 远离你；沿视线的位移可换斜视确认。":"");
  ["x","y","z"].forEach(key=>{
    const guide=guides.find(value=>value.axis===key),output=$("sp-"+key+"-motion");
    output.closest(".sp-slider-row").classList.toggle("motion-active",!!point&&active===key);
    output.textContent=!point?"选点后显示移动方向":!guide?"等待当前点的三维视图":
      "右移 +"+key.toUpperCase()+"："+(guide.depth_aligned?guide.positive.depth_hint:guide.positive.screen_hint)+
      "；左移 −"+key.toUpperCase()+"："+(guide.depth_aligned?guide.negative.depth_hint:guide.negative.screen_hint);
    $("sp-"+key+"-range").title=output.textContent;
  });
}

function updateSliders(point){
  if(point&&(!state.sliderAnchor||state.sliderAnchor.key!==state.tool||
    point.some((v,i)=>Math.abs(v-state.sliderAnchor.center[i])>state.sliderSpan*1.001))){
    state.sliderAnchor={key:state.tool,center:point.slice()};
  }
  const disabled=!point||state.saving>0||state.paused||!!(state.adjustment&&state.adjustment.committing);
  ["x","y","z"].forEach((key,index)=>{
    const slider=$("sp-"+key+"-range");
    slider.disabled=disabled;
    slider.value=point?Math.round((point[index]-state.sliderAnchor.center[index])/state.sliderSpan*1000):0;
    slider.setAttribute("aria-valuetext",point?String(point[index]):"未选点");
  });
  $("sp-span").disabled=state.saving>0||state.paused||!!state.adjustment;
  $("sp-recenter").disabled=disabled||!!state.adjustment;
  $("sp-edit-target").textContent=point?
    "当前调整 "+(state.tool==="origin"?"原点 O":state.tool.toUpperCase()+" 参考点")+
    " · 沿原模型 XYZ 移动。拖动即预览，松手自动保存。":
    "先选中原点或一个参考点。滑条沿原模型 XYZ 移动，拖动即预览，松手自动保存。";
}

function adjustSlider(axis,value){
  const key=state.tool;
  if(state.sliderCanceled){updateTools();return;}
  if(!state.document||!state.document.points_model[key]||state.saving||state.paused||
    (state.adjustment&&state.adjustment.committing))return;
  if(!state.adjustment)state.adjustment={key,document:clone(state.document),committing:false};
  const draft=state.adjustment;
  const next=state.sliderAnchor.center[axis]+value*state.sliderSpan/1000;
  const delta=next-draft.document.points_model[key][axis];
  draft.activeAxis=["x","y","z"][axis];
  if(delta)draft.motionSign=Math.sign(delta);
  draft.document.points_model[key][axis]=next;
  try{draft.preview=spatialPreview(draft.document);draft.previewError=null;}
  catch(error){draft.preview=null;draft.previewError=error.message;}
  saved("拖动预览 · 松手保存",true);
  if(state.result&&state.result.data.mode==="spatial")$("sp-stale").hidden=false;
  updateTools();draw();
}

function commitAdjustment(){
  const draft=state.adjustment;
  if(!draft||draft.committing)return state.queue;
  draft.committing=true;
  const point=draft.document.points_model[draft.key].slice();
  const task=mutate(document=>{document.points_model[draft.key]=point;});
  task.then(()=>{
    if(state.adjustment===draft)state.adjustment=null;
    message("");updateTools();draw();
  }).catch(error=>{
    draft.committing=false;
    if(state.tool!==draft.key){state.tool=draft.key;state.sliderAnchor=null;}
    message(error.message+" 位置微调尚未保存，可点击“更新三维坐标”重试或导出选点。");
    updateTools();draw();
  });
  return task;
}

function cancelAdjustment(){
  if(!state.adjustment||state.adjustment.committing)return;
  state.adjustment=null;state.sliderCanceled=true;
  saved("已取消本次微调",false);updateTools();draw();
}

function resize(){
  const rect=canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;
  state.width=rect.width;state.height=rect.height;
  const ratio=window.devicePixelRatio||1;
  canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);draw();requestFrame();
}

function requestFrame(){
  if(!state.orbit||!state.width)return;
  state.dirty=true;
  if(!state.frameBusy&&!state.paused)pumpFrames();
}

function loadImage(blob){
  return new Promise((resolve,reject)=>{
    const url=URL.createObjectURL(blob),image=new Image();
    image.onload=()=>resolve({image,url});
    image.onerror=()=>{URL.revokeObjectURL(url);reject(new Error("三维图像解码失败，请重置视角重试。"));};
    image.src=url;
  });
}

async function pumpFrames(){
  if(state.frameBusy||state.paused||!state.orbit)return;
  state.frameBusy=true;
  try{
    while(state.dirty&&!state.paused){
      state.dirty=false;
      const quality=Number($("sp-quality").value),width=state.drag?Math.min(quality,640):quality;
      let renderWidth=width,renderHeight=Math.max(120,Math.round(width*state.height/state.width));
      if(renderHeight>1440){renderWidth=Math.max(120,Math.round(renderWidth*1440/renderHeight));renderHeight=1440;}
      const camera=orbitCamera(state.orbit,renderWidth,renderHeight),appearance=state.appearance,opacity=state.opacity;
      $("sp-render-state").textContent=state.image?"更新三维视角…":"加载 GS 与深度…";
      const response=await request("/api/model/render",{camera,appearance,opacity},true);
      const frameId=response.headers.get("X-Frame-Id"),actualCamera=JSON.parse(response.headers.get("X-Frame-Camera"));
      const loaded=await loadImage(await response.blob());
      if(state.imageUrl)URL.revokeObjectURL(state.imageUrl);
      state.image=loaded.image;state.imageUrl=loaded.url;
      state.frame={id:frameId,camera:actualCamera,appearance,opacity};
      $("sp-loading").hidden=true;
      $("sp-render-state").textContent=state.drag?"交互预览":appearance==="inspect"?
        "半透明检查 · "+Math.round(opacity*100)+"%":"GS 实体视图";
      draw();
      if(state.dirty)await new Promise(resolve=>setTimeout(resolve,25));
    }
  }catch(error){
    state.dirty=false;
    if(state.paused)$("sp-render-state").textContent="正在生成验证图，视图稍后恢复";
    else{
      message(error.message);$("sp-render-state").textContent="视图更新失败，可重置重试";
      if(!state.image)$("sp-loading").textContent="模型加载失败："+error.message;
    }
  }finally{
    state.frameBusy=false;
    if(state.dirty&&!state.paused)setTimeout(pumpFrames,0);
  }
}

function projected(point){return state.frame?projectModel(point,state.frame.camera,state.width,state.height):null;}
function line(start,end,color,dashed=false){
  const a=projected(start),b=projected(end);if(!a||!b)return;
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineWidth=dashed?1:2.5;
  ctx.strokeStyle=color;ctx.setLineDash(dashed?[5,5]:[]);ctx.stroke();ctx.setLineDash([]);
}
function label(point,text,color,offset=-10){
  const p=projected(point);if(!p)return;
  ctx.font="600 12px system-ui";ctx.lineWidth=3;ctx.strokeStyle="#000e";
  ctx.strokeText(text,p[0]+9,p[1]+offset);ctx.fillStyle=color;ctx.fillText(text,p[0]+9,p[1]+offset);
}
function arrow(start,end,key){
  const a=projected(start),b=projected(end);if(!a||!b)return;
  line(start,end,"#000d");line(start,end,colors[key]);
  const angle=Math.atan2(b[1]-a[1],b[0]-a[0]),size=Math.min(12,Math.hypot(b[0]-a[0],b[1]-a[1])*.3);
  ctx.beginPath();ctx.moveTo(b[0],b[1]);
  ctx.lineTo(b[0]-size*Math.cos(angle-.4),b[1]-size*Math.sin(angle-.4));
  ctx.lineTo(b[0]-size*Math.cos(angle+.4),b[1]-size*Math.sin(angle+.4));
  ctx.closePath();ctx.fillStyle=colors[key];ctx.fill();label(end,"+"+key.toUpperCase(),colors[key]);
}

function movementText(position,text,color,occupied){
  ctx.font="600 12px system-ui";ctx.textAlign="left";ctx.textBaseline="alphabetic";
  const width=ctx.measureText(text).width;
  let best=null;
  for(const offset of [[0,0],[0,18],[0,-18],[0,36],[0,-36],[-16,0],[16,0]]){
    const x=Math.max(8,Math.min(state.width-width-8,position[0]+offset[0]));
    const y=Math.max(24,Math.min(state.height-35,position[1]+offset[1]));
    const box={x,y:y-12,width:width+4,height:17};
    const overlap=occupied.reduce((sum,b)=>sum+
      Math.max(0,Math.min(x+box.width,b.x+b.width)-Math.max(x,b.x))*
      Math.max(0,Math.min(box.y+box.height,b.y+b.height)-Math.max(box.y,b.y)),0);
    const cost=overlap*100+Math.abs(offset[0])+Math.abs(offset[1]);
    if(!best||cost<best.cost)best={x,y,box,cost};
  }
  occupied.push(best.box);
  ctx.lineWidth=4;ctx.strokeStyle="#000f";ctx.strokeText(text,best.x,best.y);
  ctx.fillStyle=color;ctx.fillText(text,best.x,best.y);
}

function drawMovementGuides(guides){
  const active=activeMovementAxis(),draft=state.adjustment;
  const motion=draft&&draft.key===state.tool?draft.motionSign:0;
  const origin=guides[0].origin,occupied=[{x:origin[0]-12,y:origin[1]-27,width:44,height:39}];
  guides.forEach(guide=>{
    const color=colors[guide.axis],focused=!active||active===guide.axis;
    ctx.globalAlpha=focused?1:.3;
    if(guide.depth_aligned){
      const radius=14+guide.index*2;
      ctx.beginPath();ctx.arc(origin[0],origin[1],radius,0,Math.PI*2);
      ctx.strokeStyle=color;ctx.lineWidth=focused?2.5:1.5;ctx.setLineDash([3,4]);ctx.stroke();ctx.setLineDash([]);
      if(focused){
        const text="移 "+guide.axis.toUpperCase()+"+ "+(guide.positive.toward?"⊙":"⊗")+
          " / "+guide.axis.toUpperCase()+"− "+(guide.negative.toward?"⊙":"⊗");
        movementText([origin[0]+22,origin[1]+31],text,color,occupied);
      }
      return;
    }
    for(const sign of [1,-1]){
      const end=sign>0?guide.positive:guide.negative;
      const dx=end.delta[0],dy=end.delta[1],distance=end.length_pixels;
      const emphasized=active===guide.axis&&(!motion||motion===sign);
      ctx.globalAlpha=focused?(motion&&active===guide.axis&&motion!==sign ? .45 : 1):.3;
      ctx.beginPath();ctx.moveTo(origin[0],origin[1]);ctx.lineTo(end.screen[0],end.screen[1]);
      ctx.strokeStyle="#000e";ctx.lineWidth=emphasized?6:4;ctx.setLineDash([]);ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=emphasized?3:2;ctx.setLineDash(sign>0?[8,4]:[3,4]);ctx.stroke();ctx.setLineDash([]);
      const angle=Math.atan2(dy,dx),size=Math.min(9,distance*.4);
      ctx.beginPath();ctx.moveTo(end.screen[0],end.screen[1]);
      ctx.lineTo(end.screen[0]-size*Math.cos(angle-.45),end.screen[1]-size*Math.sin(angle-.45));
      ctx.lineTo(end.screen[0]-size*Math.cos(angle+.45),end.screen[1]-size*Math.sin(angle+.45));
      ctx.closePath();ctx.strokeStyle="#000e";ctx.lineWidth=3;ctx.stroke();ctx.fillStyle=color;ctx.fill();
      if(focused){
        const nx=dx/Math.max(1,distance),ny=dy/Math.max(1,distance);
        movementText([end.screen[0]+nx*12-(nx<-.2?42:0),end.screen[1]+ny*12],
          "移 "+guide.axis.toUpperCase()+(sign>0?"+":"−"),color,occupied);
      }
    }
  });
  ctx.globalAlpha=1;ctx.setLineDash([]);
  if(draft&&draft.key===state.tool){
    const before=state.document.points_model[draft.key],after=draft.document.points_model[draft.key];
    const p=projected(before);
    if(p&&Math.hypot(...sub(before,after))>1e-10){
      line(before,after,"#fff9",true);
      ctx.beginPath();ctx.arc(p[0],p[1],4,0,Math.PI*2);ctx.strokeStyle="#dfe9f5";ctx.lineWidth=1.5;ctx.stroke();
      movementText([p[0]-58,p[1]+24],"调整前","#c6d3e1",occupied);
    }
  }
}

function draw(){
  if(!state.width)return;
  ctx.clearRect(0,0,state.width,state.height);
  if(!state.image||!state.frame)return;
  ctx.drawImage(state.image,0,0,state.width,state.height);
  if(!state.document)return;
  const selection=currentSelection(),points=selection.points_model,preview=currentPreview();
  const guides=selectedMovementGuides(),showGuides=$("sp-motion-guides").checked&&guides.length>0;
  updateMovementHelp(guides);
  updatePointPosition();
  drawBounds(points.origin);
  ctx.globalAlpha=showGuides ? .3 : 1;
  ["x","y","z"].forEach(key=>{if(points.origin&&points[key])line(points.origin,points[key],"#b8c8d599",true);});
  if(preview){
    const frame=preview;
    ["x","y","z"].forEach(key=>arrow(frame.origin_model,add(frame.origin_model,mul(frame.axes_model[key],frame.axis_length_model)),key));
  }else if(points.origin&&points[selection.axis_pair[0]]){
    const key=selection.axis_pair[0];
    arrow(points.origin,add(points.origin,mul(sub(points[key],points.origin),selection.axis_signs[key])),key);
  }
  ctx.globalAlpha=1;
  if(showGuides)drawMovementGuides(guides);
  keys.forEach(key=>{
    const point=points[key];if(!point)return;
    const p=projected(point);if(!p)return;
    const radius=pointRadiusPixels(point,state.frame.camera,state.height,state.scene.radius_model*.012)*(state.tool===key?1.2:1);
    ctx.beginPath();ctx.arc(p[0],p[1],radius,0,Math.PI*2);
    ctx.fillStyle=key==="origin"?colors.origin:"#17212b";ctx.fill();ctx.strokeStyle=colors[key];ctx.lineWidth=2;ctx.stroke();
    label(point,key==="origin"?"O":"P"+key.toUpperCase(),colors[key],-radius-5);
  });
}

function drawBounds(origin){
  const bounds=state.scene&&state.scene.reference_bounds_model;
  if(!bounds||!$("sp-bounds").checked)return;
  const corners=Array.from({length:8},(_,i)=>[0,1,2].map(axis=>
    (i&(1<<axis))?bounds.maximum[axis]:bounds.minimum[axis]));
  for(let i=0;i<8;i++)for(let axis=0;axis<3;axis++){
    if(!(i&(1<<axis)))line(corners[i],corners[i|(1<<axis)],"#ffd17788",true);
  }
  if(origin)line(bounds.center,origin,"#ffd177aa",true);
  const p=projected(bounds.center);
  if(p){
    ctx.beginPath();ctx.moveTo(p[0]-7,p[1]);ctx.lineTo(p[0]+7,p[1]);
    ctx.moveTo(p[0],p[1]-7);ctx.lineTo(p[0],p[1]+7);
    ctx.strokeStyle="#ffd177";ctx.lineWidth=2;ctx.stroke();
    label(bounds.center,"C · 参考中心","#ffd177",19);
  }
}

function canvasPoint(event){const rect=canvas.getBoundingClientRect();return [event.clientX-rect.left,event.clientY-rect.top];}

function pick(point){
  if(!state.frame||state.tool==="orbit"||state.paused||state.saving||state.adjustment)return;
  if(state.appearance==="inspect"||state.frame.appearance==="inspect"){
    message("半透明视图用于检查和微调，请切回“实体选点”并等待画面更新后再选择表面点。");return;
  }
  const key=state.tool,frame=state.frame,pixel=canvasPixel(point,frame.camera,state.width,state.height),allowDark=$("sp-allow-dark").checked;
  message("");
  transact((document,revision)=>request("/api/model/pick",{
    key,frame_id:frame.id,pixel,revision,allow_dark:allowDark,
  })).then(value=>{
    if(!value)return;
    const source=value.document.pick_sources[key];
    if(source.warning)message(source.warning);
    // Keep the picked point selected so its sliders are immediately available.
    state.sliderAnchor=null;$("sp-edit").open=true;updateTools();
  }).catch(error=>{
    if(error.message.includes("视图已更新"))requestFrame();
  });
}

canvas.addEventListener("pointerdown",event=>{
  if(!state.orbit||state.paused)return;
  event.preventDefault();canvas.focus();
  state.drag={start:canvasPoint(event),orbit:clone(state.orbit),pan:event.button===2||event.button===1||event.shiftKey,moved:false,button:event.button};
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove",event=>{
  if(!state.drag||state.paused)return;
  const point=canvasPoint(event),drag=state.drag,dx=point[0]-drag.start[0],dy=point[1]-drag.start[1];
  if(!drag.moved&&Math.hypot(dx,dy)<4)return;
  drag.moved=true;state.orbit=clone(drag.orbit);
  if(drag.pan)panOrbit(state.orbit,dx,dy,state.height);
  else{state.orbit.yaw-=dx*.006;state.orbit.pitch=Math.max(-1.48,Math.min(1.48,state.orbit.pitch+dy*.006));}
  canvas.style.cursor="grabbing";requestFrame();
});
canvas.addEventListener("pointerup",event=>{
  if(!state.drag)return;
  const drag=state.drag;state.drag=null;
  if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);
  canvas.style.cursor=state.tool==="orbit"?"grab":"crosshair";
  if(!drag.moved&&!drag.pan&&drag.button===0)pick(canvasPoint(event));
  if(drag.moved)requestFrame();
});
canvas.addEventListener("pointercancel",()=>{state.drag=null;requestFrame();});
canvas.addEventListener("contextmenu",event=>event.preventDefault());
canvas.addEventListener("wheel",event=>{
  if(!state.orbit||state.paused)return;
  event.preventDefault();
  const delta=event.deltaY*(event.deltaMode===1?20:1);
  state.orbit.distance=Math.max(state.orbit.radius*.03,Math.min(state.orbit.radius*100,state.orbit.distance*Math.exp(delta*.0015)));
  requestFrame();
},{passive:false});

function renderJob(job){
  const wasPaused=state.paused;state.job=job;state.paused=job.status==="running";
  $("sp-job").className="job-card "+job.status;$("sp-job-message").textContent=job.message;
  $("sp-job-detail").textContent=state.paused?"服务器正在求解和渲染，选点已保存。":
    (job.status==="complete"?"坐标轴与变换已导出，可下载并查看其他视角验证图。":"三维选点会自动保存，应用后可导出坐标系并验证。");
  $("sp-job-progress").hidden=!state.paused;
  if(job.total){$("sp-job-progress").max=job.total;$("sp-job-progress").value=job.completed||0;}
  else $("sp-job-progress").removeAttribute("value");
  updateTools();
  if(wasPaused&&!state.paused)requestFrame();
}

function renderResult(result){
  state.result=result;$("sp-result-content").hidden=!result;
  if(!result){$("sp-stale").hidden=true;return;}
  const spatial=result.data.mode==="spatial";
  $("sp-stale").textContent=spatial?"当前参考点已修改，下面是上一次应用结果，请重新应用坐标轴。":
    "下面为之前的 RGB 标定结果；完成三维选点并应用后，会生成新的坐标系。";
  $("sp-stale").hidden=spatial?!result.stale:false;
  const key=result.run+":"+result.views.length;if(key===state.resultKey)return;state.resultKey=key;
  const data=result.data;
  $("sp-axis-values").textContent="O = "+format(data.origin_model,7)+"\n"+
    ["x","y","z"].map(axis=>"+"+axis.toUpperCase()+" = "+format(data.axes_model[axis],7)).join("\n");
  $("sp-transform").textContent=data.T_model_from_axis.map(row=>row.map(v=>v.toFixed(7).padStart(12)).join(" ")).join("\n");
  const downloads=$("sp-downloads");downloads.replaceChildren();
  [["result.json","坐标系 JSON"],["transforms.npz","双向变换 NPZ"],["axes.ply","坐标轴 PLY"],
    ["selection_3d.json","三维选点 JSON"],["report.txt","诊断报告"]].forEach(([file,title])=>{
    if(!result.files[file])return;
    const link=document.createElement("a");link.className="button secondary";link.textContent=title;
    link.href=result.files[file];link.download=file;downloads.appendChild(link);
  });
  const warnings=$("sp-warnings");warnings.replaceChildren();
  data.diagnostics.warnings.forEach(text=>{const p=document.createElement("p");p.textContent=text;warnings.appendChild(p);});
  const gallery=$("sp-gallery");gallery.replaceChildren();
  result.views.forEach(entry=>{
    const url=entry.files.gs_axes||entry.files.rgb_axes;if(!url)return;
    const card=document.createElement("article");card.className="verification-card";
    const a=document.createElement("a");a.href=url;a.target="_blank";a.rel="noopener";
    const image=document.createElement("img");image.src=url;image.loading="lazy";image.alt=entry.image+" 带轴验证";
    a.appendChild(image);const meta=document.createElement("div");meta.className="verification-meta";
    const text=document.createElement("span");text.textContent=entry.image+(entry.kind==="novel_orbit_pose"?" · 新相机视角":" · 采集视角");meta.appendChild(text);
    if(entry.files.comparison){const compare=document.createElement("a");compare.textContent="RGB / GS 对比 ↗";compare.href=entry.files.comparison;compare.target="_blank";compare.rel="noopener";meta.appendChild(compare);}
    card.append(a,meta);gallery.appendChild(card);
  });
  $("sp-validation-count").textContent=result.views.length+" 个视角";
}

async function poll(){
  if(state.pollBusy)return;state.pollBusy=true;
  try{const value=await request("/api/state");renderJob(value.job);renderResult(value.result);}
  catch(error){$("sp-render-state").textContent="连接暂时中断，请检查 SSH 转发";}
  finally{state.pollBusy=false;}
}

document.querySelectorAll("[data-sp-point]").forEach(button=>button.addEventListener("click",()=>selectTool(button.dataset.spPoint)));
document.querySelectorAll("[data-sp-sign]").forEach(button=>button.addEventListener("click",()=>{
  mutate(document=>{document.axis_signs[button.dataset.spSign]*=-1;}).catch(()=>{});
}));
$("sp-pair").addEventListener("change",()=>{const pair=$("sp-pair").value;mutate(document=>{document.axis_pair=pair;}).catch(()=>{});});
$("sp-length").addEventListener("change",()=>{
  const value=$("sp-length").value.trim(),length=value===""?null:Number(value);
  mutate(document=>{document.axis_length_model=length;}).catch(()=>{});
});
$("sp-clear").addEventListener("click",()=>{const key=state.tool;if(key!=="orbit")mutate(document=>{document.points_model[key]=null;}).catch(()=>{});});
$("sp-undo").addEventListener("click",()=>{
  const previous=state.history.pop();if(!previous)return;
  transact((document,revision)=>request("/api/model/selection",{...previous,revision}),false)
    .catch(()=>state.history.push(previous));
});
$("sp-orbit").addEventListener("click",()=>selectTool("orbit"));
$("sp-reset").addEventListener("click",()=>{
  if(state.initialOrbit){state.orbit=clone(state.initialOrbit);$("sp-perspective").value="original";message("");requestFrame();}
});
document.querySelectorAll("[data-view]").forEach(button=>button.addEventListener("click",()=>{
  if(!state.initialOrbit)return;
  const fov=state.orbit.fov;state.orbit=clone(state.initialOrbit);setPerspective(state.orbit,fov*180/Math.PI);
  if(button.dataset.view==="side")state.orbit.yaw=Math.PI/2;
  if(button.dataset.view==="top")state.orbit.pitch=1.48;
  if(button.dataset.view==="oblique"){state.orbit.yaw=Math.PI/5;state.orbit.pitch=Math.min(1.2,state.initialOrbit.pitch+.22);}
  requestFrame();
}));
$("sp-quality").addEventListener("change",requestFrame);
$("sp-appearance").addEventListener("change",()=>{
  state.appearance=$("sp-appearance").value;
  if(state.appearance==="inspect"&&state.scene.reference_bounds_model)$("sp-bounds").checked=true;
  message("");updateTools();draw();requestFrame();
});
$("sp-opacity").addEventListener("input",()=>{
  state.opacity=Number($("sp-opacity").value)/100;updateTools();requestFrame();
});
$("sp-perspective").addEventListener("change",()=>{
  if(!state.orbit)return;
  const value=$("sp-perspective").value;
  setPerspective(state.orbit,value==="original"?state.scene.fov_y_degrees:Number(value));requestFrame();
});
$("sp-bounds").addEventListener("change",()=>{updateTools();draw();});
$("sp-motion-guides").addEventListener("change",draw);
["x","y","z"].forEach((key,index)=>{
  const slider=$("sp-"+key+"-range"),number=$("sp-"+key),row=slider.closest(".sp-slider-row");
  row.addEventListener("pointerenter",()=>{state.hoverAxis=key;updateMovementHelp();draw();});
  row.addEventListener("pointerleave",()=>{if(state.hoverAxis===key)state.hoverAxis=null;updateMovementHelp();draw();});
  [slider,number].forEach(input=>{
    input.addEventListener("focus",()=>{state.focusAxis=key;updateMovementHelp();draw();});
    input.addEventListener("blur",()=>{if(state.focusAxis===key)state.focusAxis=null;updateMovementHelp();draw();});
  });
  slider.addEventListener("pointerdown",()=>{state.sliderCanceled=false;});
  slider.addEventListener("keydown",event=>{if(event.key!=="Escape")state.sliderCanceled=false;});
  slider.addEventListener("input",()=>adjustSlider(index,Number(slider.value)));
  ["change","pointerup","pointercancel","blur"].forEach(event=>
    slider.addEventListener(event,()=>{commitAdjustment().catch(()=>{});}));
});
$("sp-span").addEventListener("change",()=>{
  const span=Number($("sp-span").value);
  if(!Number.isFinite(span)||span<1e-9){
    message("滑条范围必须是至少 0.000000001 的模型单位长度。");$("sp-span").value=state.sliderSpan;return;
  }
  state.sliderSpan=span;state.sliderAnchor=null;message("");updateTools();
});
$("sp-recenter").addEventListener("click",()=>{state.sliderAnchor=null;updateTools();});
$("sp-whole-range").addEventListener("click",()=>{
  state.sliderSpan=Number(wholeModelRange().toPrecision(5));$("sp-span").value=state.sliderSpan;
  state.sliderAnchor=null;updateTools();
});
$("sp-restore-pick").addEventListener("click",()=>{
  const key=state.tool,point=originalPick(key);if(!point)return;
  mutate(document=>{document.points_model[key]=point.slice();}).then(()=>{
    state.sliderAnchor=null;message("已恢复原始表面拾取的三维位置。");updateTools();
  }).catch(()=>{});
});
$("sp-center-origin").addEventListener("click",()=>{
  const bounds=state.scene.reference_bounds_model;if(state.tool!=="origin"||!bounds)return;
  mutate(document=>{document.points_model.origin=bounds.center.slice();}).then(()=>{
    state.sliderAnchor=null;$("sp-bounds").checked=true;
    message("原点已放到参考中心 C。此中心为估算值，可从侧视/俯视继续校对。");updateTools();draw();
  }).catch(()=>{});
});
$("sp-update-position").addEventListener("click",()=>{
  if(state.tool==="orbit"){message("请先选中一个参考点。");return;}
  const raw=["sp-x","sp-y","sp-z"].map(id=>$(id).value.trim()),point=raw.map(Number),key=state.tool;
  if(raw.some(v=>!v)||!point.every(Number.isFinite)){message("请输入三个有效的模型 XYZ 坐标。");return;}
  if(state.adjustment){
    state.adjustment.document.points_model[key]=point;
    try{state.adjustment.preview=spatialPreview(state.adjustment.document);}
    catch(error){state.adjustment.preview=null;state.adjustment.previewError=error.message;}
    commitAdjustment().catch(()=>{});return;
  }
  mutate(document=>{document.points_model[key]=point;}).catch(()=>{});
});
function nudge(sign){
  const key=state.tool,point=state.document&&state.document.points_model[key],step=Number($("sp-step").value);
  if(!point||!state.frame){message("请先选择要微调的三维点。");return;}
  if(!Number.isFinite(step)||step<=0){message("微调步长必须为正数。");return;}
  const direction=unit(sub(point,state.frame.camera.position));
  mutate(document=>{document.points_model[key]=add(document.points_model[key],mul(direction,step*sign));}).catch(()=>{});
}
$("sp-nearer").addEventListener("click",()=>nudge(-1));
$("sp-farther").addEventListener("click",()=>nudge(1));
$("sp-export").addEventListener("click",()=>{
  if(!state.document)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(currentSelection(),null,2)+"\n"],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="axes_3d.json";document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$("sp-apply").addEventListener("click",async()=>{
  $("sp-apply").disabled=true;
  try{
    await commitAdjustment();
    await state.queue;
    const job=await request("/api/model/solve",{revision:state.revision,render:$("sp-render-enabled").checked});
    message("");renderJob(job);
    if($("sp-results").scrollIntoView)$("sp-results").scrollIntoView({behavior:"smooth",block:"start"});
  }catch(error){message(error.message);updateTools();}
});
document.addEventListener("keydown",event=>{
  if(event.key==="Escape"&&state.adjustment&&!state.adjustment.committing){
    event.preventDefault();cancelAdjustment();return;
  }
  if(!state.document||/INPUT|SELECT|TEXTAREA/.test(event.target.tagName))return;
  const key=event.key.toLowerCase();
  if(["o","x","y","z"].includes(key))selectTool(key==="o"?"origin":key);
  if(key==="escape")selectTool("orbit");
});
window.addEventListener("beforeunload",event=>{if(state.saving||state.adjustment){event.preventDefault();event.returnValue="";}});
if(window.ResizeObserver)new ResizeObserver(resize).observe($("sp-wrap"));
else window.addEventListener("resize",resize);

async function initialize(){
  try{
    const [model,server]=await Promise.all([request("/api/model/state"),request("/api/state")]);
    state.scene=model.scene;
    state.sliderSpan=Number((model.scene.radius_model*.1).toPrecision(4));$("sp-span").value=state.sliderSpan;
    receive(model);
    state.orbit=makeOrbit(model.scene);state.initialOrbit=clone(state.orbit);
    $("sp-scene").textContent=model.scene.name+" · 原模型空间";
    $("sp-title").textContent=model.scene.name+" 三维 GS 模型";
    $("sp-model-info").textContent=model.scene.gaussians.toLocaleString()+" 个高斯 · 服务器实时渲染";
    $("sp-step").value=Number((model.scene.radius_model*.003).toPrecision(3));
    renderJob(server.job);renderResult(server.result);saved("三维选点自动保存",false);
    resize();setInterval(poll,1500);
  }catch(error){
    message(error.message+" 请检查服务器和 SSH 端口转发后重试。");
    $("sp-loading").textContent="三维模型初始化失败："+error.message;
  }
}
initialize();
