import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

let extension;
const listeners = new Map();
const app = {
    graph: null,
    configuringGraph: false,
    registerExtension: ext => { extension = ext; },
};
const api = {
    addEventListener: (event, fn) => listeners.set(event, fn),
};
globalThis.h3GeminiTestApp = app;
globalThis.h3GeminiTestApi = api;

const source = (await readFile(new URL("../web/gemini_batch.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', "const app = globalThis.h3GeminiTestApp;")
    .replace('import { api } from "../../scripts/api.js";', "const api = globalThis.h3GeminiTestApi;");
await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

const flush = () => new Promise(resolve => queueMicrotask(resolve));
const makeWidget = (name, value) => ({
    name,
    value,
    hidden: false,
    callback() {},
    setValue(next) {
        this.value = next;
        this.callback?.(next);
    },
});

class MockGraph {
    constructor() {
        this._nodes = [];
        this.links = new Map();
        this.nextLinkId = 1;
    }
    add(node) {
        node.graph = this;
        this._nodes.push(node);
        return node;
    }
    remove(node) {
        this._nodes = this._nodes.filter(n => n !== node);
        node.graph = null;
    }
    getNodeById(id) {
        return this._nodes.find(n => n.id === id) ?? null;
    }
}

class MockNode {
    constructor(id, type) {
        this.id = id;
        this.type = type;
        this.comfyClass = type;
        this.graph = null;
        this.properties = {};
        this.size = [400, 300];
        this.inputs = [];
        this.outputs = [];
        this.widgets = [];
        this._state = { mode: 0 };
        this.dirtyCount = 0;
    }
    get mode() {
        return this._state.mode;
    }
    set mode(value) {
        this._state.mode = value;
    }
    addInput(name, type, extra = {}) {
        const slot = { name, type, link: null, ...extra };
        this.inputs.push(slot);
        return slot;
    }
    addOutput(name, type) {
        const slot = { name, type, links: [] };
        this.outputs.push(slot);
        return slot;
    }
    removeOutput(index) {
        const out = this.outputs[index];
        if (out && this.graph) {
            for (const lid of [...(out.links ?? [])]) {
                const link = this.graph.links.get(lid);
                if (link) this.graph.getNodeById(link.target_id)?.disconnectInput(link.target_slot);
            }
        }
        this.outputs.splice(index, 1);
    }
    findInputSlot(name) {
        return this.inputs.findIndex(slot => slot.name === name);
    }
    getInputLink(slot) {
        if (!this.graph) throw new Error("NullGraphError");
        const lid = this.inputs[slot]?.link;
        return lid != null ? this.graph.links.get(lid) ?? null : null;
    }
    getOutputNodes(slot) {
        const out = this.outputs[slot];
        if (!out || !this.graph) return [];
        const nodes = [];
        for (const lid of out.links ?? []) {
            const link = this.graph.links.get(lid);
            const target = link && this.graph.getNodeById(link.target_id);
            if (target) nodes.push(target);
        }
        return nodes;
    }
    connect(outSlot, target, inSlot) {
        const targetIndex = typeof inSlot === "string" ? target.findInputSlot(inSlot) : inSlot;
        if (targetIndex < 0) return null;
        if (target.inputs[targetIndex].link != null) target.disconnectInput(targetIndex);
        const id = this.graph.nextLinkId++;
        const link = {
            id,
            origin_id: this.id,
            origin_slot: outSlot,
            target_id: target.id,
            target_slot: targetIndex,
            type: this.outputs[outSlot]?.type ?? "*",
        };
        this.graph.links.set(id, link);
        this.outputs[outSlot].links ??= [];
        this.outputs[outSlot].links.push(id);
        target.inputs[targetIndex].link = id;
        this.onConnectionsChange?.(2, outSlot, true, link);
        target.onConnectionsChange?.(1, targetIndex, true, link);
        return link;
    }
    disconnectInput(slot) {
        const idx = typeof slot === "string" ? this.findInputSlot(slot) : slot;
        if (idx < 0 || !this.inputs[idx]) return false;
        const lid = this.inputs[idx].link;
        if (lid == null) return false;
        const link = this.graph.links.get(lid);
        this.inputs[idx].link = null;
        if (link) {
            const origin = this.graph.getNodeById(link.origin_id);
            if (origin?.outputs[link.origin_slot]?.links) {
                origin.outputs[link.origin_slot].links = origin.outputs[link.origin_slot].links.filter(id => id !== lid);
            }
            this.graph.links.delete(lid);
            origin?.onConnectionsChange?.(2, link.origin_slot, false, link);
            this.onConnectionsChange?.(1, idx, false, link);
        }
        return true;
    }
    arrange() {}
    computeSize() {
        return this.size;
    }
    setSize(size) {
        this.size = size;
    }
    setDirtyCanvas() {
        this.dirtyCount++;
    }
    configure(info) {
        if (info.mode != null) this.mode = info.mode;
        if (info.properties) Object.assign(this.properties, info.properties);
        this.onConfigure?.(info);
    }
}

function makeSchedule(graph, id, count = 4, loop = true, type = "H3ExperimentsFLFContinuationSchedule") {
    const node = new MockNode(id, type);
    const countWidget = makeWidget("image_count", String(count));
    const loopWidget = makeWidget("loop_all", loop);
    const sharedWidget = makeWidget("shared_prompt", false);
    node.widgets.push(countWidget, loopWidget, sharedWidget);
    const rebuildSlots = n => {
        const oldLinks = new Map(node.inputs.map(i => [i.name, i.link]));
        const keep = node.inputs.filter(i => !i.name.startsWith("image_count."));
        node.inputs = [...keep];
        for (let i = 1; i <= n; i++) {
            const name = `image_count.images.image_${i}`;
            node.addInput(name, "IMAGE", { link: oldLinks.get(name) ?? null });
        }
        for (let i = 1; i < n; i++) {
            const name = `image_count.prompt_${i}`;
            node.addInput(name, "STRING", { link: oldLinks.get(name) ?? null });
        }
        if (!node.inputs.some(i => i.name === "loop_prompt")) node.addInput("loop_prompt", "STRING");
        if (node.graph) {
            node.inputs.forEach((inp, idx) => {
                if (inp.link != null) {
                    const link = node.graph.links.get(inp.link);
                    if (link) link.target_slot = idx;
                }
            });
        }
    };
    rebuildSlots(count);
    countWidget.callback = next => rebuildSlots(Number(next));
    node.addOutput("positive", "CONDITIONING");
    node.addOutput("LATENT", "LATENT");
    node.addOutput("cycles", "INT");
    graph.add(node);
    extension.nodeCreated(node);
    return node;
}

function makeBatch(graph, id, count = 4, loop = true, type = "H3ExperimentsGeminiFLFBatch") {
    const node = new MockNode(id, type);
    const loopWidget = makeWidget("image_count.loop_all", loop);
    const sharedWidget = makeWidget("shared_prompt", "");
    let countVal = String(count);
    const syncImages = nextCount => {
        const n = Number(nextCount);
        const oldLinks = new Map(node.inputs.map(i => [i.name, i.link]));
        const keep = node.inputs.filter(i => !i.name.startsWith("image_count.images.image_"));
        node.inputs = [
            ...Array.from({ length: n }, (_, i) => {
                const name = `image_count.images.image_${i + 1}`;
                return { name, type: "IMAGE", link: oldLinks.get(name) ?? null };
            }),
            ...keep,
        ];
        if (node.graph) {
            node.inputs.forEach((inp, idx) => {
                if (inp.link != null) {
                    const link = node.graph.links.get(inp.link);
                    if (link) link.target_slot = idx;
                }
            });
        }
    };
    const countWidget = {
        name: "image_count",
        hidden: false,
        get value() { return countVal; },
        set value(next) {
            countVal = String(next);
            syncImages(countVal);
        },
        callback() {},
        setValue(next) {
            this.value = next;
            this.callback?.(this.value);
        },
    };
    node.widgets.push(countWidget, loopWidget, sharedWidget);
    syncImages(count);
    node.addInput("shared_prompt", "STRING");
    node.addInput("user_guidance", "H3_USER_GUIDANCE,STRING");
    for (let i = 1; i <= count; i++) node.addOutput(`prompt_${i}`, "STRING");
    graph.add(node);
    extension.nodeCreated(node);
    return node;
}

function makeGuidance(graph, id, count = 2, loop = false, shared = true) {
    const node = new MockNode(id, "H3ExperimentsGeminiUserGuidance");
    const sharedWidget = makeWidget("shared_guidance", shared);
    const sharedText = makeWidget("shared_guidance_text", "");
    const loopWidget = makeWidget("loop_all", loop);
    const loopText = makeWidget("loop_guidance", "");
    let countVal = String(count);
    const syncPairs = nextCount => {
        const n = Number(nextCount);
        const idx = node.widgets.indexOf(countWidget);
        node.widgets = node.widgets.filter(w => !/^image_count\.guidance_\d+$/.test(w.name));
        const pairWidgets = Array.from({ length: Math.max(0, n - 1) }, (_, i) =>
            makeWidget(`image_count.guidance_${i + 1}`, "")
        );
        const insertAt = idx >= 0 ? node.widgets.indexOf(countWidget) + 1 : node.widgets.length;
        node.widgets.splice(insertAt, 0, ...pairWidgets);
    };
    const countWidget = {
        name: "image_count",
        hidden: false,
        get value() { return countVal; },
        set value(next) {
            countVal = String(next);
            syncPairs(countVal);
        },
        callback() {},
        setValue(next) {
            this.value = next;
            this.callback?.(this.value);
        },
    };
    node.widgets.push(sharedWidget, sharedText, countWidget);
    syncPairs(count);
    node.widgets.push(loopWidget, loopText);
    node.addOutput("user_guidance", "H3_USER_GUIDANCE");
    if (graph) graph.add(node);
    extension.nodeCreated(node);
    return node;
}

function makeImage(graph, id) {
    const node = new MockNode(id, "LoadImage");
    node.addOutput("IMAGE", "IMAGE");
    graph.add(node);
    return node;
}

function promptLinks(schedule) {
    return schedule.inputs
        .filter(i => i.name === "loop_prompt" || i.name.startsWith("image_count.prompt_"))
        .map(i => [i.name, schedule.getInputLink(schedule.findInputSlot(i.name))?.origin_id ?? null]);
}

function imageLinks(node) {
    return node.inputs
        .filter(i => i.name.startsWith("image_count.images.image_"))
        .map(i => [i.name, node.getInputLink(node.findInputSlot(i.name))?.origin_id ?? null]);
}

test("bypassing Gemini batch disconnects FLF prompts while keeping images, and unbypassing reconnects them", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 233, 4, true);
    const batch = makeBatch(graph, 334, 4, true);
    const imgs = [1, 2, 3, 4].map(i => makeImage(graph, 350 + i));
    imgs.forEach((img, i) => img.connect(0, schedule, `image_count.images.image_${i + 1}`));

    // Attach via cycles gesture.
    const cyclesIdx = batch.findInputSlot("cycles");
    assert.equal(batch.onConnectInput(cyclesIdx, "INT", schedule.outputs[2], schedule, 2), false);
    await flush();

    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 334],
        ["image_count.prompt_2", 334],
        ["image_count.prompt_3", 334],
        ["loop_prompt", 334],
    ]);
    assert.deepEqual(imageLinks(batch), [
        ["image_count.images.image_1", 351],
        ["image_count.images.image_2", 352],
        ["image_count.images.image_3", 353],
        ["image_count.images.image_4", 354],
    ]);
    assert.equal(batch.properties.h3_flf_schedule_id, 233);
    assert.equal(batch.inputs[cyclesIdx].label, "FLF #233 · 4 images · 4 pairs · loop");

    // Bypass batch (mode = 4, same path as Ctrl+B and Bypass Group Nodes).
    batch.mode = 4;
    await flush();

    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["image_count.prompt_3", null],
        ["loop_prompt", null],
    ]);
    // Image mirrors stay intact while bypassed.
    assert.deepEqual(imageLinks(batch), [
        ["image_count.images.image_1", 351],
        ["image_count.images.image_2", 352],
        ["image_count.images.image_3", 353],
        ["image_count.images.image_4", 354],
    ]);
    assert.equal(batch.properties.h3_flf_paused, true);
    assert.equal(batch.inputs[cyclesIdx].label, "FLF #233 · 4 images · 4 pairs · loop · bypassed");

    // Enabling shared_prompt while Gemini is bypassed is allowed, then cleared when Gemini turns back on.
    schedule.widgets.find(w => w.name === "shared_prompt").setValue(true);
    assert.equal(schedule.widgets.find(w => w.name === "shared_prompt").value, true);

    // Unbypass batch (mode = 0, same path as Ctrl+B and Set Group Nodes to Always).
    batch.mode = 0;
    await flush();

    assert.equal(schedule.widgets.find(w => w.name === "shared_prompt").value, false);
    assert.equal(batch.properties.h3_flf_paused, undefined);
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 334],
        ["image_count.prompt_2", 334],
        ["image_count.prompt_3", 334],
        ["loop_prompt", 334],
    ]);
    assert.equal(batch.inputs[cyclesIdx].label, "FLF #233 · 4 images · 4 pairs · loop");
});

test("muted mode (2) and schedule edits while bypassed stay disconnected until reactivated", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 10, 3, true);
    const batch = makeBatch(graph, 20, 3, true);
    const img1 = makeImage(graph, 101);
    const img2 = makeImage(graph, 102);
    const img3 = makeImage(graph, 103);
    const imgNew = makeImage(graph, 104);
    img1.connect(0, schedule, "image_count.images.image_1");
    img2.connect(0, schedule, "image_count.images.image_2");
    img3.connect(0, schedule, "image_count.images.image_3");

    batch.onConnectInput(batch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();

    // Mute (mode = 2) disconnects prompts too.
    batch.mode = 2;
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["loop_prompt", null],
    ]);
    assert.match(batch.inputs.find(i => i.name === "cycles").label, /· muted$/);

    // Swap image 2 and turn off loop_all on schedule while batch is muted.
    imgNew.connect(0, schedule, "image_count.images.image_2");
    schedule.widgets.find(w => w.name === "loop_all").setValue(false);
    await flush();

    // Prompts remain disconnected, but image 2 mirror and loop_all stay synced.
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["loop_prompt", null],
    ]);
    assert.equal(batch.getInputLink(batch.findInputSlot("image_count.images.image_2"))?.origin_id, 104);
    assert.equal(batch.outputs.length, 2);

    // Reactivate -> reconnects only prompt_1 and prompt_2 (loop_all is false).
    batch.mode = 0;
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 20],
        ["image_count.prompt_2", 20],
        ["loop_prompt", null],
    ]);
});

test("reloading a bypassed workflow preserves link target and self-heals legacy bypassed prompt links", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 50, 3, false);
    const batch = makeBatch(graph, 60, 3, false);

    // Simulate reload of a saved bypassed workflow (disconnected prompts + saved schedule id).
    app.configuringGraph = true;
    batch.configure({
        mode: 4,
        properties: { h3_flf_sync: true, h3_flf_schedule_id: 50, h3_flf_paused: true },
    });
    app.configuringGraph = false;
    await flush();

    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["loop_prompt", null],
    ]);
    assert.match(batch.inputs.find(i => i.name === "cycles").label, /FLF #50.*bypassed/);

    // Unbypassing after reload reconnects prompts cleanly.
    batch.mode = 0;
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 60],
        ["image_count.prompt_2", 60],
        ["loop_prompt", null],
    ]);

    // Simulate loading a legacy workflow saved bypassed WITH prompt links still attached.
    const graph2 = new MockGraph();
    app.graph = graph2;
    const schedule2 = makeSchedule(graph2, 70, 3, false);
    const batch2 = makeBatch(graph2, 80, 3, false);
    batch2.connect(0, schedule2, "image_count.prompt_1");
    batch2.connect(1, schedule2, "image_count.prompt_2");
    app.configuringGraph = true;
    batch2.configure({ mode: 4, properties: { h3_flf_sync: true } });
    app.configuringGraph = false;
    await flush();

    assert.equal(batch2.properties.h3_flf_schedule_id, 70);
    assert.equal(batch2.properties.h3_flf_paused, true);
    assert.deepEqual(promptLinks(schedule2), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["loop_prompt", null],
    ]);
});

test("manual disconnect of prompt_1 while active still detaches cleanly without snapping back", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 90, 3, false);
    const batch = makeBatch(graph, 91, 3, false);

    batch.onConnectInput(batch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();
    assert.equal(batch.properties.h3_flf_schedule_id, 90);

    // Manually disconnect prompt_1 while active.
    schedule.disconnectInput("image_count.prompt_1");
    await flush();

    assert.equal(batch.properties.h3_flf_schedule_id, undefined);
    assert.equal(batch.inputs.find(i => i.name === "cycles").label, "Drop FLF cycles here");
    assert.equal(batch.widgets.find(w => w.name === "image_count").hidden, false);

    // Bypassing and unbypassing a detached batch does NOT hijack the old schedule.
    batch.mode = 4;
    await flush();
    batch.mode = 0;
    await flush();
    assert.equal(schedule.getInputLink(schedule.findInputSlot("image_count.prompt_1")), null);
});

test("H3ExperimentsGeminiFLFBatchAPI shares FLF sync, bypass auto-disconnect, and token status footer", async () => {
    extension.setup();
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 410, 3, true);
    const batch = new MockNode(420, "H3ExperimentsGeminiFLFBatchAPI");
    batch.widgets.push(
        makeWidget("image_count", "3"),
        makeWidget("image_count.loop_all", true),
        makeWidget("shared_prompt", ""),
    );
    for (let i = 1; i <= 3; i++) batch.addInput(`image_count.images.image_${i}`, "IMAGE");
    batch.addInput("shared_prompt", "STRING");
    for (let i = 1; i <= 3; i++) batch.addOutput(`prompt_${i}`, "STRING");
    graph.add(batch);
    extension.nodeCreated(batch);

    batch.onConnectInput(batch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 420],
        ["image_count.prompt_2", 420],
        ["loop_prompt", 420],
    ]);

    // Bypass disconnects prompts; unbypass reconnects them.
    batch.mode = 4;
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", null],
        ["image_count.prompt_2", null],
        ["loop_prompt", null],
    ]);
    batch.mode = 0;
    await flush();
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 420],
        ["image_count.prompt_2", 420],
        ["loop_prompt", 420],
    ]);

    // Executed and execution_cached events format API-key token totals instead of Comfy credits.
    listeners.get("executed")({
        detail: {
            display_node: 420,
            output: { h3_gemini_status: [{ cached: 1, generated: 2, tokens: 12480, billing: "api_key" }] },
        },
    });
    assert.match(batch.h3GeminiStatus, /1 cached · 2 generated · 12,?480 tokens \(API key\)/);

    listeners.get("execution_cached")({ detail: { nodes: [420] } });
    assert.equal(batch.h3GeminiStatus, "3 cached · 0 generated · 0 tokens (API key)");
});

test("newly created batch node shrinks from 100-output initial height before graph.add", () => {
    for (const type of ["H3ExperimentsGeminiFLFBatch", "H3ExperimentsGeminiFLFBatchAPI"]) {
        const batch = new MockNode(500, type);
        batch.size = [400, 2236];
        batch.widgets.push(
            makeWidget("image_count", "2"),
            makeWidget("image_count.loop_all", false),
            makeWidget("shared_prompt", ""),
        );
        batch.addInput("image_count.images.image_1", "IMAGE");
        batch.addInput("image_count.images.image_2", "IMAGE");
        batch.addInput("shared_prompt", "STRING");
        for (let i = 1; i <= 100; i++) batch.addOutput(`prompt_${i}`, "STRING");
        batch.computeSize = function () {
            const promptHeight = this.widgets.find(w => w.name === "shared_prompt")?.computeLayoutSize?.().minHeight ?? 100;
            const rowsHeight = this.widgets.find(w => w.name === "h3_gemini_pairs")?.computeSize?.()[1] ?? 0;
            return [300, 218 + promptHeight + rowsHeight];
        };

        // Real ComfyUI runs nodeCreated before graph.add(node), so batch.graph is null here.
        assert.equal(batch.graph, null);
        extension.nodeCreated(batch);

        assert.equal(batch.outputs.length, 1);
        assert.equal(batch.size[0], 400);
        assert.equal(batch.size[1], 404);
    }
});

test("dropping FLF cycles onto API batch replaces a bypassed Partner batch and copies shared_prompt", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 610, 3, true);
    const gold = makeBatch(graph, 620, 3, true);
    const promptSrc = new MockNode(625, "H3ExperimentsPromptSelector");
    promptSrc.addOutput("STRING", "STRING");
    graph.add(promptSrc);
    promptSrc.connect(0, gold, "shared_prompt");

    gold.onConnectInput(gold.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();
    gold.mode = 4;
    await flush();
    assert.equal(gold.properties.h3_flf_paused, true);

    const apiBatch = new MockNode(630, "H3ExperimentsGeminiFLFBatchAPI");
    apiBatch.widgets.push(
        makeWidget("image_count", "2"),
        makeWidget("image_count.loop_all", false),
        makeWidget("shared_prompt", ""),
    );
    for (let i = 1; i <= 3; i++) apiBatch.addInput(`image_count.images.image_${i}`, "IMAGE");
    apiBatch.addInput("shared_prompt", "STRING");
    for (let i = 1; i <= 3; i++) apiBatch.addOutput(`prompt_${i}`, "STRING");
    graph.add(apiBatch);
    extension.nodeCreated(apiBatch);

    apiBatch.onConnectInput(apiBatch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();

    assert.equal(apiBatch.getInputLink(apiBatch.findInputSlot("shared_prompt"))?.origin_id, 625);
    assert.equal(apiBatch.widgets.find(w => w.name === "image_count").hidden, true);
    assert.equal(apiBatch.widgets.find(w => w.name === "image_count.loop_all").hidden, true);
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 630],
        ["image_count.prompt_2", 630],
        ["loop_prompt", 630],
    ]);
    assert.equal(gold.properties.h3_flf_paused, undefined);
    assert.equal(gold.inputs.find(i => i.name === "cycles").label, "Drop FLF cycles here");
});

test("H3ExperimentsGeminiUserGuidance toggles shared/individual boxes and auto-syncs through Gemini Batch", async () => {
    // Creation before graph.add works cleanly in standalone shared mode.
    const standalone = makeGuidance(null, 700, 2, false, true);
    assert.equal(standalone.widgets.find(w => w.name === "shared_guidance_text").hidden, false);
    assert.equal(standalone.widgets.find(w => w.name === "image_count.guidance_1").hidden, true);
    assert.equal(standalone.widgets.find(w => w.name === "loop_guidance").hidden, true);
    assert.equal(standalone.widgets.find(w => w.name === "image_count").hidden, false);
    assert.equal(standalone.widgets.find(w => w.name === "loop_all").hidden, false);

    // Connect to an FLF-synced Gemini API batch and verify automatic count + loop sync.
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 710, 4, true);
    const batch = makeBatch(graph, 720, 2, false, "H3ExperimentsGeminiFLFBatchAPI");
    const guidance = makeGuidance(graph, 730, 2, false, true);

    batch.onConnectInput(batch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();
    guidance.connect(0, batch, "user_guidance");
    await flush();

    assert.equal(guidance.widgets.find(w => w.name === "image_count").value, "4");
    assert.equal(guidance.widgets.find(w => w.name === "loop_all").value, true);
    assert.equal(guidance.widgets.find(w => w.name === "image_count").hidden, true);
    assert.equal(guidance.widgets.find(w => w.name === "loop_all").hidden, true);
    assert.equal(guidance.widgets.find(w => w.name === "shared_guidance_text").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_1").hidden, true);

    // Switch to individual mode -> shows 3 pair boxes + loop box, hides shared box.
    guidance.widgets.find(w => w.name === "shared_guidance").setValue(false);
    assert.equal(guidance.widgets.find(w => w.name === "shared_guidance_text").hidden, true);
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_1").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_2").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_3").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "loop_guidance").hidden, false);

    // Type values and verify they survive schedule count/loop changes and shared/individual toggles.
    guidance.widgets.find(w => w.name === "image_count.guidance_1").setValue("Crane up");
    guidance.widgets.find(w => w.name === "loop_guidance").setValue("Pull back home");

    schedule.widgets.find(w => w.name === "image_count").setValue("5");
    schedule.widgets.find(w => w.name === "loop_all").setValue(false);
    await flush();

    assert.equal(guidance.widgets.find(w => w.name === "image_count").value, "5");
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_1").value, "Crane up");
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_4").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "loop_guidance").hidden, true);

    // Re-enabling loop restores saved loop_guidance text.
    schedule.widgets.find(w => w.name === "loop_all").setValue(true);
    await flush();
    assert.equal(guidance.widgets.find(w => w.name === "loop_guidance").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "loop_guidance").value, "Pull back home");

    // Disconnecting restores standalone controls while keeping typed guidance intact.
    batch.disconnectInput("user_guidance");
    await flush();
    assert.equal(guidance.widgets.find(w => w.name === "image_count").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "loop_all").hidden, false);
    assert.equal(guidance.widgets.find(w => w.name === "image_count.guidance_1").value, "Crane up");

    // Batch arrange positions user_guidance cleanly below cycles without overlap.
    batch.arrange();
    assert.deepEqual(batch.inputs.find(i => i.name === "cycles").pos, [10, 14]);
    assert.deepEqual(batch.inputs.find(i => i.name === "user_guidance").pos, [10, 34]);
    assert.equal(batch.widgets_start_y, 48);
});

test("H3ExperimentsGeminiUserGuidance serializes and restores canonical widget order", async () => {
    class GuidanceProto extends MockNode {}
    await extension.beforeRegisterNodeDef(GuidanceProto, { name: "H3ExperimentsGeminiUserGuidance" });

    const node = new GuidanceProto(800, "H3ExperimentsGeminiUserGuidance");
    const sharedWidget = makeWidget("shared_guidance", false);
    const sharedText = makeWidget("shared_guidance_text", "shared text");
    const loopWidget = makeWidget("loop_all", true);
    const loopText = makeWidget("loop_guidance", "loop text");
    let countVal = "3";
    const syncPairs = nextCount => {
        const n = Number(nextCount);
        const idx = node.widgets.indexOf(countWidget);
        node.widgets = node.widgets.filter(w => !/^image_count\.guidance_\d+$/.test(w.name));
        const pairWidgets = Array.from({ length: Math.max(0, n - 1) }, (_, i) =>
            makeWidget(`image_count.guidance_${i + 1}`, "")
        );
        const insertAt = idx >= 0 ? node.widgets.indexOf(countWidget) + 1 : node.widgets.length;
        node.widgets.splice(insertAt, 0, ...pairWidgets);
    };
    const countWidget = {
        name: "image_count",
        hidden: false,
        get value() { return countVal; },
        set value(next) {
            countVal = String(next);
            syncPairs(countVal);
        },
        callback() {},
    };
    node.widgets.push(sharedWidget, sharedText, countWidget);
    syncPairs(3);
    node.widgets.find(w => w.name === "image_count.guidance_1").value = "pair 1";
    node.widgets.find(w => w.name === "image_count.guidance_2").value = "pair 2";
    node.widgets.push(loopWidget, loopText);
    node.addOutput("user_guidance", "H3_USER_GUIDANCE");
    extension.nodeCreated(node);

    const saved = {};
    node.onSerialize(saved);
    assert.deepEqual(saved.widgets_values, [
        false,
        "shared text",
        "3",
        "pair 1",
        "pair 2",
        true,
        "loop text",
    ]);

    // Configure restores schema order before applying saved values.
    node.configure({ properties: {} });
    assert.deepEqual(
        node.widgets.map(w => w.name),
        ["shared_guidance", "shared_guidance_text", "image_count", "image_count.guidance_1", "image_count.guidance_2", "loop_all", "loop_guidance"],
    );
});

test("H3ExperimentsVideoFlowSchedule auto-syncs clips, prompts, and user guidance through Gemini API batch", async () => {
    const graph = new MockGraph();
    app.graph = graph;
    const schedule = makeSchedule(graph, 910, 3, false, "H3ExperimentsVideoFlowSchedule");
    const batch = makeBatch(graph, 920, 2, false, "H3ExperimentsGeminiFLFBatchAPI");
    const guidance = makeGuidance(graph, 930, 2, false, false);
    const clips = [1, 2, 3].map(i => makeImage(graph, 950 + i));
    clips.forEach((clip, i) => clip.connect(0, schedule, `image_count.images.image_${i + 1}`));

    guidance.connect(0, batch, "user_guidance");
    batch.onConnectInput(batch.findInputSlot("cycles"), "INT", schedule.outputs[2], schedule, 2);
    await flush();

    assert.equal(batch.inputs.find(i => i.name === "cycles").label, "VideoFlow #910 · 3 clips · 2 pairs");
    assert.deepEqual(imageLinks(batch), [
        ["image_count.images.image_1", 951],
        ["image_count.images.image_2", 952],
        ["image_count.images.image_3", 953],
    ]);
    assert.deepEqual(promptLinks(schedule), [
        ["image_count.prompt_1", 920],
        ["image_count.prompt_2", 920],
        ["loop_prompt", null],
    ]);
    assert.equal(guidance.widgets.find(w => w.name === "image_count").value, "3");
    assert.equal(guidance.widgets.find(w => w.name === "loop_all").value, false);

    // Turning on loop_all cascades from VideoFlowSchedule -> Gemini Batch -> User Guidance.
    schedule.widgets.find(w => w.name === "loop_all").setValue(true);
    await flush();
    assert.equal(batch.inputs.find(i => i.name === "cycles").label, "VideoFlow #910 · 3 clips · 3 pairs · loop");
    assert.equal(schedule.getInputLink(schedule.findInputSlot("loop_prompt"))?.origin_id, 920);
    assert.equal(guidance.widgets.find(w => w.name === "loop_all").value, true);
    assert.equal(guidance.widgets.find(w => w.name === "loop_guidance").hidden, false);

    // Bypassing Gemini batch disconnects video flow prompts and unbypassing reconnects them.
    batch.mode = 4;
    await flush();
    assert.equal(schedule.getInputLink(schedule.findInputSlot("image_count.prompt_1")), null);
    batch.mode = 0;
    await flush();
    assert.equal(schedule.getInputLink(schedule.findInputSlot("image_count.prompt_1"))?.origin_id, 920);
});
