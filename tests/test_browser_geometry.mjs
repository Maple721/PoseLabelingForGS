import assert from "assert";
import {imageToScreen, screenToImage, zoomAt, clampPixel} from "../axis_calibration/web_ui/dist/geometry.mjs";

const close = (a, b) => a.forEach((value, i) => assert(Math.abs(value-b[i]) < 1e-9));
const viewport = {x: 12, y: 40, scale: .5};
close(imageToScreen([0, 0], viewport), [12.25, 40.25]);
close(screenToImage([12.25, 40.25], viewport), [0, 0]);
close(imageToScreen([799.5, 449.5], viewport), [412, 265]);
const anchor = [312, 125];
const before = screenToImage(anchor, viewport);
close(screenToImage(anchor, zoomAt(viewport, anchor, 2, .1, 10)), before);
for (const scale of [.05, .1, .75, 1, 2, 10]) {
  for (const point of [[0, 0], [799.5, 449.5], [1599, 899]]) {
    const transformed = {x: -187.3, y: 321.8, scale};
    close(screenToImage(imageToScreen(point, transformed), transformed), point);
  }
}
close(clampPixel([-5, 9000], 1600, 900), [0, 899]);
assert.strictEqual(zoomAt(viewport, anchor, 100, .1, 3).scale, 3);
console.log("Canvas coordinate, pixel-center, pan and zoom checks passed.");
