// Section "readout" (Can the answer be read from the weights?). Contract: DESIGN.md. Maths: docs/MATH.md section 7.
// One stepped figure, readout-fig-tiling (sec_readout_tiling.js): a rectified ring tiling read from its trained W
// and M (the weights, what is read from them, the data to compare). The linear readouts live in the dropdown.
import * as ui from "./ui.js";
import { manifest } from "./sec_readout_util.js";
import { buildTiling } from "./sec_readout_tiling.js";

export async function init(root, ctx) {
  const m = await manifest();
  try { await buildTiling(ctx.slot("tiling"), ctx, m); } catch (err) {
    console.error("readout/tiling:", err);
    ctx.slot("tiling").replaceChildren(ui.h("p", { class: "sec-error", text: `This figure failed to build: ${err.message || err}` }));
  }
}
