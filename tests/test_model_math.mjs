import assert from "assert";
import {makeOrbit,orbitCamera,projectModel,canvasPixel,panOrbit,setPerspective,spatialPreview,movementGuides,pointViewInfo,pointRadiusPixels} from "../axis_calibration/web_ui/dist/model_math.mjs";
const close=(a,b)=>a.forEach((v,i)=>assert(Math.abs(v-b[i])<1e-8,JSON.stringify(a)+" vs "+JSON.stringify(b)));
const scene={center_model:[0,0,0],seed_camera:{position:[0,0,-6],rotation:[[1,0,0],[0,1,0],[0,0,1]]},
  fov_y_degrees:60,radius_model:2};
const orbit=makeOrbit(scene),camera=orbitCamera(orbit,640,480);
close(camera.position,[0,0,-6]);
camera.rotation.forEach((row,i)=>close(row,[0,1,2].map(j=>i===j?1:0)));
close(projectModel([0,0,0],camera,640,480).slice(0,2),[320,240]);
close(canvasPixel([320,240],camera,640,480),[319.5,239.5]);
const point=[1,.3,.2],projected=projectModel(point,camera,960,720);
const pixel=canvasPixel(projected,camera,960,720);
close(pixel,[camera.K[0][0]/6.2+319.5,camera.K[1][1]*.3/6.2+239.5]);
for(const yaw of [-3,-1,0,1,3]){
  for(const pitch of [-1.48,0,1.48]){
    const c=orbitCamera({...orbit,yaw,pitch},800,600),r=c.rotation;
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      const dot=r.reduce((sum,row)=>sum+row[i]*row[j],0);
      assert(Math.abs(dot-(i===j?1:0))<1e-9);
    }
    const det=r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])-r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])+r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]);
    assert(Math.abs(det-1)<1e-9);
    close(projectModel([0,0,0],c,800,600).slice(0,2),[400,300]);
  }
}
const panned=makeOrbit(scene);panOrbit(panned,40,20,480);
close(projectModel([0,0,0],orbitCamera(panned,640,480),640,480).slice(0,2),[360,260]);
const lens=makeOrbit(scene),planePoint=[1,.4,0],oldProjection=projectModel(planePoint,orbitCamera(lens,640,480),640,480);
setPerspective(lens,35);
close(projectModel(planePoint,orbitCamera(lens,640,480),640,480).slice(0,2),oldProjection.slice(0,2));
assert(lens.distance>6);
setPerspective(lens,60);assert(Math.abs(lens.distance-6)<1e-9);
const origin=[1.2,-.7,4.3],directions={x:[0,1,0],y:[0,0,1],z:[1,0,0]};
for(const pair of ["xy","xz","yx","yz","zx","zy"]){
  const points={origin:origin.slice(),x:null,y:null,z:null};
  for(const key of pair)points[key]=origin.map((v,i)=>v+directions[key][i]*2);
  const selection={points_model:points,axis_pair:pair,axis_signs:{x:1,y:1,z:1},axis_length_model:null};
  const before=JSON.stringify(selection),preview=spatialPreview(selection);
  for(const key of "xyz")close(preview.axes_model[key],directions[key]);
  close(preview.origin_model,origin);assert.equal(preview.axis_length_model,1.3);
  assert.equal(JSON.stringify(selection),before,"live preview must not mutate saved points");
  points[pair[1]]=points[pair[1]].map((v,i)=>v+.5*directions[pair[0]][i]);
  const skewed=spatialPreview(selection);
  for(const key of "xyz")close(skewed.axes_model[key],directions[key]);
  assert(skewed.diagnostics.axes.secondary_correction_deg>10);
}
const check={points_model:{origin:[0,0,0],x:[1,0,0],y:[.4,1,0],z:[0,0,-1]},
  axis_pair:"xy",axis_signs:{x:1,y:1,z:1},axis_length_model:2};
assert.equal(spatialPreview(check).diagnostics.axes.check_axis_error_deg,180);
check.axis_signs.x=-1;
close(spatialPreview(check).axes_model.z,[0,0,-1]);close(spatialPreview(check).axes_model.x,[-1,0,0]);
check.points_model.y=[2,0,0];assert.throws(()=>spatialPreview(check),/共线/);
console.log("3D camera geometry, adjustable perspective and six ordered live axis previews passed.");

const centerGuides=movementGuides([0,0,0],camera,640,480);
assert.equal(centerGuides.length,3);
assert.equal(centerGuides[0].positive.screen_hint,"→ 屏幕右");
assert.equal(centerGuides[0].negative.screen_hint,"← 屏幕左");
assert.equal(centerGuides[1].positive.screen_hint,"↓ 屏幕下");
assert.equal(centerGuides[1].negative.screen_hint,"↑ 屏幕上");
assert(!centerGuides[0].depth_aligned&&!centerGuides[1].depth_aligned);
assert(centerGuides[2].depth_aligned);
assert.equal(centerGuides[2].positive.depth_hint,"⊗ 远离你");
assert.equal(centerGuides[2].negative.depth_hint,"⊙ 靠近你");
const sideGuides=movementGuides([0,0,0],orbitCamera({...orbit,yaw:Math.PI/2},640,480),640,480);
assert(sideGuides[0].depth_aligned&&sideGuides[0].positive.toward);
assert.equal(sideGuides[2].positive.screen_hint,"→ 屏幕右");
for(const yaw of [-2.4,-.5,.7,2.5]){
  for(const pitch of [-1.1,.25,1.1]){
    const view=orbitCamera({...orbit,yaw,pitch},960,640),p=[.4,.3,.2],copy=JSON.stringify({view,p});
    const guides=movementGuides(p,view,900,600),screen=projectModel(p,view,900,600);
    assert.equal(guides.length,3);
    for(const guide of guides)for(const sign of [1,-1]){
      const end=sign>0?guide.positive:guide.negative;
      // The drawn tip must be a genuine displacement in exactly one ORIGINAL
      // model coordinate. A calibrated rotation or camera orbit cannot change it.
      close(end.point_model,p.map((v,i)=>v+(i===guide.index?sign*guide.length_model:0)));
      close(end.screen,projectModel(end.point_model,view,900,600));
      assert(end.screen[2]>.01);
      const small=p.slice();small[guide.index]+=sign*guide.length_model*.1;
      const actual=projectModel(small,view,900,600).map((v,i)=>v-screen[i]);
      if(end.length_pixels>1e-6){
        const cosine=(actual[0]*end.delta[0]+actual[1]*end.delta[1])/
          (Math.hypot(actual[0],actual[1])*end.length_pixels);
        assert(cosine>1-1e-10,"the drawn arrow must match actual slider movement");
      }
    }
    assert.equal(JSON.stringify({view,p}),copy,"direction overlays must not mutate points/cameras");
  }
}
const nearGuides=movementGuides([0,0,-5.9899],camera,640,480);
assert.equal(nearGuides.length,3);
for(const guide of nearGuides)assert(guide.positive.screen[2]>.01&&guide.negative.screen[2]>.01);
assert.deepEqual(movementGuides([0,0,-7],camera,640,480),[]);
assert.deepEqual(movementGuides([100,0,0],camera,640,480),[]);
console.log("Model XYZ motion arrows match positive/negative slider movement through orbit, projection, view-aligned depth and clipping.");

const bounds={minimum:[-2,-2,-2],maximum:[2,2,2],center:[0,0,0]};
const viewPoint=[.8,.3,.4],zoomOut=orbitCamera({...orbit,distance:9},640,480),zoomIn=orbitCamera({...orbit,distance:4.2},640,480);
const before=pointViewInfo(viewPoint,bounds,zoomOut,640,480),after=pointViewInfo(viewPoint,bounds,zoomIn,640,480);
assert(before.inside_reference_bounds&&after.inside_reference_bounds);
close(before.offset_to_center,viewPoint.map(v=>-v));
assert(Math.hypot(after.screen[0]-before.screen[0],after.screen[1]-before.screen[1])>30);
assert(after.camera_z<before.camera_z);
const radiusOut=pointRadiusPixels(viewPoint,zoomOut,480,.04),radiusIn=pointRadiusPixels(viewPoint,zoomIn,480,.04);
assert(radiusIn>radiusOut*1.8,"a world-space marker grows as its camera depth decreases");
close(projectModel([0,0,0],zoomIn,640,480).slice(0,2),projectModel([0,0,0],zoomOut,640,480).slice(0,2));
const distant=[886.3236367,449.5668966,1453.252324],farBefore=pointViewInfo(distant,bounds,zoomOut,640,480),
  farAfter=pointViewInfo(distant,bounds,zoomIn,640,480);
assert(!farBefore.inside_reference_bounds);
assert(Math.hypot(farBefore.screen[0]-farAfter.screen[0],farBefore.screen[1]-farAfter.screen[1])<2,
  "a distant point can stay almost fixed while a nearby model changes size");
assert(farBefore.camera_z>1000);
console.log("Zoom reprojects model-space points, world-size markers scale with depth, and distant/central points explain nearly stationary screen positions.");
