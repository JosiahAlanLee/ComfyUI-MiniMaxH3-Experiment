import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

let extension;
globalThis.h3LoopApp = {registerExtension: e => extension = e};
const source = (await readFile(new URL("../web/flf_chain.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', 'const app = globalThis.h3LoopApp;');
await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

const names = count => ["width", "height", "length", "image_count",
    ...Array.from({length: count - 1}, (_, i) => `image_count.prompt_${i + 1}`),
    "image_count.reanchor_junction", "shared_prompt", "shared_prompt_text", "loop_all", "loop_prompt",
    "shared_audio_prompt", "trigger_word"];
const widget = (name, value) => ({name, value, callback() {}, setValue(value) {this.value = value; this.callback(value);}});

class Chain {
    constructor() {
        this.properties = {};
        this.size = [520, 100];
        this.widgets = names(3).map(name => widget(name, name === "image_count" ? "3" :
            ["loop_all", "shared_prompt", "image_count.reanchor_junction"].includes(name) ? false : ""));
        this.inputs = [1, 2, 3].map(i => ({name: `image_count.images.image_${i}`}));
        this.widgets.find(w => w.name === "image_count").callback = count => {
            const old = this.widgets;
            this.widgets = names(Number(count)).map(name => old.find(w => w.name === name) ?? widget(name, ""));
        };
        this.onNodeCreated();
    }
    setDirtyCanvas() {}
    computeSize() {return this.size;}
    setSize(size) {this.size = size;}
    configure(info) {
        // Simulate native positional loading, including older files without appended optional fields.
        info.widgets_values.forEach((value, index) => this.widgets[index].value = value);
        this.onConfigure();
    }
}
await extension.beforeRegisterNodeDef(Chain, {name: "H3ExperimentsFLFContinuationSchedule"});
const field = (node, name) => node.widgets.find(w => w.name === name);

test("loop controls and closing prompt follow toggle/shared state without losing drafts", async () => {
    const node = new Chain();
    assert.equal(node.widgets.indexOf(field(node, "loop_all")), node.widgets.indexOf(field(node, "shared_prompt")) + 1);
    assert.equal(field(node, "loop_prompt").hidden, true);
    field(node, "loop_all").setValue(true);
    assert.equal(field(node, "loop_prompt").hidden, false);
    const lastHeader = node.widgets.findIndex(w => w.name === "h3_flf_image_3");
    assert.equal(node.widgets[lastHeader + 1].name, "loop_prompt");
    field(node, "loop_prompt").setValue("return to the opening movement");
    field(node, "image_count.prompt_1").setValue("first draft");
    field(node, "shared_prompt").setValue(true);
    assert.equal(field(node, "loop_prompt").hidden, true);
    assert.equal(field(node, "shared_prompt_text").hidden, false);
    field(node, "shared_prompt").setValue(false);
    field(node, "loop_all").setValue(false);
    field(node, "loop_all").setValue(true);
    assert.equal(field(node, "loop_prompt").value, "return to the opening movement");
    field(node, "image_count").setValue("4");
    await new Promise(resolve => queueMicrotask(resolve));
    assert.equal(field(node, "loop_all").value, true);
    assert.equal(field(node, "loop_prompt").value, "return to the opening movement");
    assert.equal(field(node, "image_count.reanchor_junction").value, false);
});

test("new and legacy workflows restore using schema order", async () => {
    const node = new Chain();
    assert.equal(
        node.widgets.indexOf(field(node, "trigger_word")) + 1,
        node.widgets.indexOf(field(node, "shared_prompt_text")),
    );
    assert.equal(
        node.widgets.indexOf(field(node, "shared_prompt_text")) + 1,
        node.widgets.indexOf(field(node, "shared_audio_prompt")),
    );
    field(node, "shared_prompt").setValue(true);
    assert.equal(field(node, "shared_prompt_text").hidden, false);
    assert.equal(
        node.widgets.indexOf(field(node, "trigger_word")) + 1,
        node.widgets.indexOf(field(node, "shared_prompt_text")),
    );
    field(node, "shared_prompt").setValue(false);
    field(node, "loop_all").setValue(true);
    field(node, "loop_prompt").setValue("closing draft");
    field(node, "shared_audio_prompt").setValue("driving retro synth groove");
    field(node, "trigger_word").setValue("AnimateDiff, ");
    const info = {};
    node.onSerialize(info);
    assert.equal(info.widgets_values.at(-4), true);
    assert.equal(info.widgets_values.at(-3), "closing draft");
    assert.equal(info.widgets_values.at(-2), "driving retro synth groove");
    assert.equal(info.widgets_values.at(-1), "AnimateDiff, ");
    const restored = new Chain();
    restored.configure(info);
    await new Promise(resolve => queueMicrotask(resolve));
    assert.equal(field(restored, "loop_all").value, true);
    assert.equal(field(restored, "loop_prompt").hidden, false);
    assert.equal(field(restored, "loop_prompt").value, "closing draft");
    assert.equal(field(restored, "shared_audio_prompt").value, "driving retro synth groove");
    assert.equal(field(restored, "trigger_word").value, "AnimateDiff, ");
    // Pre-trigger_word audio workflow preserves shared_audio_prompt untouched
    const preTrigger = new Chain();
    preTrigger.configure({widgets_values: info.widgets_values.slice(0, -1)});
    await new Promise(resolve => queueMicrotask(resolve));
    assert.equal(field(preTrigger, "shared_audio_prompt").value, "driving retro synth groove");
    assert.equal(field(preTrigger, "trigger_word").value, "");
    // Older pre-loop workflow restores defaults cleanly
    const legacy = new Chain();
    legacy.configure({widgets_values: info.widgets_values.slice(0, -4)});
    await new Promise(resolve => queueMicrotask(resolve));
    assert.equal(field(legacy, "loop_all").value, false);
    assert.equal(field(legacy, "loop_prompt").hidden, true);
    assert.equal(field(legacy, "shared_audio_prompt").value, "");
    assert.equal(field(legacy, "trigger_word").value, "");
});

test("wired prompt slots serialize empty so bypassed upstream nodes never leak hidden stale text", async () => {
    const node = new Chain();
    field(node, "loop_all").setValue(true);
    field(node, "image_count.prompt_1").setValue("stale hidden text");
    field(node, "image_count.prompt_2").setValue("visible manual text");
    field(node, "loop_prompt").setValue("stale loop text");
    node.inputs.push(
        {name: "image_count.prompt_1", link: 220},
        {name: "image_count.prompt_2", link: null},
        {name: "loop_prompt", link: 307},
    );
    assert.equal(field(node, "image_count.prompt_1").serializeValue(), "");
    assert.equal(field(node, "image_count.prompt_2").serializeValue(), "visible manual text");
    assert.equal(field(node, "loop_prompt").serializeValue(), "");
    // Disconnecting restores the visible draft value on serializeValue.
    node.inputs.find(i => i.name === "image_count.prompt_1").link = null;
    assert.equal(field(node, "image_count.prompt_1").serializeValue(), "stale hidden text");
});
