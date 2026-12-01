export const add = (a,b) => a.map((v,i)=>v+b[i]);
export const sub = (a,b) => a.map((v,i)=>v-b[i]);
export const mul = (a,s) => a.map(v=>v*s);
export const dot = (a,b) => a.reduce((sum,v,i)=>sum+v*b[i],0);
export const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export const norm = a=>Math.hypot(...a);
export const unit = a=>mul(a,1/Math.max(norm(a),1e-12));
export const column = (matrix,i)=>matrix.map(row=>row[i]);

export function makeOrbit(scene) {
  const target=scene.center_model.slice(), seed=scene.seed_camera;
  const up=unit(mul(column(seed.rotation,1),-1));
  const offset=sub(seed.position,target), distance=norm(offset), outward=unit(offset);
  const pitch=Math.asin(Math.max(-.99,Math.min(.99,dot(outward,up))));
  const base=unit(sub(outward,mul(up,dot(outward,up))));
  return {target,up,base,side:unit(cross(up,base)),distance,yaw:0,pitch,
    fov:scene.fov_y_degrees*Math.PI/180,radius:scene.radius_model};
}

export function orbitCamera(orbit,width,height) {
  const horizontal=add(mul(orbit.base,Math.cos(orbit.yaw)),mul(orbit.side,Math.sin(orbit.yaw)));
  const outward=add(mul(horizontal,Math.cos(orbit.pitch)),mul(orbit.up,Math.sin(orbit.pitch)));
  const center=add(orbit.target,mul(outward,orbit.distance));
  const forward=unit(sub(orbit.target,center)), right=unit(cross(forward,orbit.up)), down=cross(forward,right);
  const rotation=[0,1,2].map(i=>[right[i],down[i],forward[i]]);
  const focal=height/(2*Math.tan(orbit.fov/2));
  return {img_name:"interactive_model",width,height,
    K:[[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1]],rotation,position:center};
}

export function projectModel(point,camera,cssWidth,cssHeight) {
  const delta=sub(point,camera.position), local=[0,1,2].map(i=>dot(delta,column(camera.rotation,i)));
  if (local[2]<=.01) return null;
  const u=camera.K[0][0]*local[0]/local[2]+camera.K[0][2];
  const v=camera.K[1][1]*local[1]/local[2]+camera.K[1][2];
  return [(u+.5)*cssWidth/camera.width,(v+.5)*cssHeight/camera.height,local[2]];
}

export function pointViewInfo(point,bounds,camera,cssWidth,cssHeight) {
  const center=bounds&&bounds.center;
  const local= camera?[0,1,2].map(i=>dot(sub(point,camera.position),column(camera.rotation,i))):null;
  const centerZ=center&&camera?dot(sub(center,camera.position),column(camera.rotation,2)):null;
  return {screen:camera?projectModel(point,camera,cssWidth,cssHeight):null,
    camera_z:local?local[2]:null,reference_camera_z:centerZ,
    offset_to_center:center?sub(center,point):null,distance_to_center:center?norm(sub(center,point)):null,
    inside_reference_bounds:bounds?point.every((v,i)=>v>=bounds.minimum[i]&&v<=bounds.maximum[i]):null};
}

export function pointRadiusPixels(point,camera,cssHeight,radiusModel) {
  const z=dot(sub(point,camera.position),column(camera.rotation,2));
  if(z<=.01)return 0;
  return Math.max(.7,Math.min(40,radiusModel*camera.K[1][1]*cssHeight/camera.height/z));
}

export function movementGuides(point,camera,cssWidth,cssHeight) {
  const origin=projectModel(point,camera,cssWidth,cssHeight);
  if(!origin||origin[0]<0||origin[0]>cssWidth||origin[1]<0||origin[1]>cssHeight)return [];
  const focal=Math.min(camera.K[0][0]*cssWidth/camera.width,camera.K[1][1]*cssHeight/camera.height);
  const pixels=Math.max(45,Math.min(85,Math.min(cssWidth,cssHeight)*.15));
  // A readable local guide, with both endpoints safely in front of the camera.
  // Its direction is the projection of the ORIGINAL model basis, independent
  // of the user's calibrated axes, their signs, and the slider's zoom/range.
  const length=Math.min(origin[2]*.2,(origin[2]-.01)*.8,pixels*origin[2]/focal);
  const names=["右","右下","下","左下","左","左上","上","右上"];
  const arrows=["→","↘","↓","↙","←","↖","↑","↗"];
  return ["x","y","z"].map((axis,index)=>{
    const endpoint=sign=>{
      const model=point.slice();model[index]+=sign*length;
      const screen=projectModel(model,camera,cssWidth,cssHeight);
      const delta=sub(screen.slice(0,2),origin.slice(0,2)),distance=norm(delta);
      const sector=((Math.round(Math.atan2(delta[1],delta[0])/(Math.PI/4))%8)+8)%8;
      const toward=sign*camera.rotation[index][2]<0;
      return {point_model:model,screen,delta,length_pixels:distance,toward,
        screen_hint:arrows[sector]+" 屏幕"+names[sector],
        depth_hint:toward?"⊙ 靠近你":"⊗ 远离你"};
    };
    const positive=endpoint(1),negative=endpoint(-1);
    return {axis,index,origin,length_model:length,positive,negative,
      depth_aligned:Math.max(positive.length_pixels,negative.length_pixels)<length*focal/origin[2]*.22};
  });
}

export function canvasPixel(point,camera,cssWidth,cssHeight) {
  return [Math.max(0,Math.min(camera.width-1,point[0]*camera.width/cssWidth-.5)),
          Math.max(0,Math.min(camera.height-1,point[1]*camera.height/cssHeight-.5))];
}

export function panOrbit(orbit,dx,dy,cssHeight) {
  const camera=orbitCamera(orbit,640,480), scale=2*orbit.distance*Math.tan(orbit.fov/2)/cssHeight;
  orbit.target=add(orbit.target,add(mul(column(camera.rotation,0),-dx*scale),
                                  mul(column(camera.rotation,1),-dy*scale)));
}

export function setPerspective(orbit,degrees) {
  const fov=degrees*Math.PI/180;
  // Preserve the size of the target plane while changing perspective strength.
  orbit.distance*=Math.tan(orbit.fov/2)/Math.tan(fov/2);
  orbit.fov=fov;
}

export function spatialPreview(document) {
  // Same Gram–Schmidt construction as solve_spatial(strict=False). A local
  // draft lets sliders move immediately without saving every pointer event.
  const points=document.points_model,pair=document.axis_pair,signs=document.axis_signs;
  const [primary,secondary]=pair,missing="xyz".split("").find(key=>!pair.includes(key));
  if(!points.origin||!points[primary]||!points[secondary])throw new Error("尚未选齐原点和两个参考点");
  const directions={},lengths={};
  for(const key of "xyz"){
    if(!points[key])continue;
    const delta=sub(points[key],points.origin),length=norm(delta);
    if(length<=1e-8)throw new Error(key.toUpperCase()+" 参考点与原点过近");
    lengths[key]=length;directions[key]=mul(delta,(signs[key]||1)/length);
  }
  const a=directions[primary],raw=directions[secondary],cosine=dot(a,raw);
  const perpendicular=sub(raw,mul(a,cosine));
  if(norm(perpendicular)<.05)throw new Error("两条参考方向接近共线，请调整参考点");
  const b=unit(perpendicular),vectors={[primary]:a,[secondary]:b};
  vectors[missing]=["xy","yz","zx"].includes(pair)?cross(a,b):cross(b,a);
  const angle=(u,v)=>Math.acos(Math.max(-1,Math.min(1,dot(u,v))))*180/Math.PI;
  return {origin_model:points.origin.slice(),axes_model:vectors,
    axis_length_model:document.axis_length_model==null?(lengths[primary]+lengths[secondary])*.5*.65:document.axis_length_model,
    diagnostics:{axes:{primary,secondary,inferred:missing,secondary_correction_deg:Math.abs(angle(a,raw)-90),
      check_axis_error_deg:directions[missing]?angle(directions[missing],vectors[missing]):null}}};
}
