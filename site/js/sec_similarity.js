// Section "similarity" (dial 3: the matrix picks what is similar). Contract: DESIGN.md section 2; maths: docs/MATH.md
// 2.1.4, 4.3, 4.7. The shift is prose with a link into the hero; the one figure is the predictive one
// (sec_similarity_pred.js). URL key: input.
import * as E from "./engine/index.js";
import { predictiveFigure } from "./sec_similarity_pred.js";

export async function init(root, ctx) {
  await predictiveFigure(ctx, await E.loadManifest());
}
