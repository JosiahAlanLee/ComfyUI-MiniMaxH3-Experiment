import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

globalThis.h3Extensions = [];
const source = (await readFile(new URL("../web/frame_controls.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', 'const app = {registerExtension: e => globalThis.h3Extensions.push(e)};');
const controlsURL = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const { tailBoundaries, headBoundaries, connectorHeadBoundaries, connectorTailBoundaries, nearest, steppedWidget } = await import(controlsURL);

test("tail arrows visit every boundary in both directions; typed values use nearest", () => {
    const allowed = [0, 4, 5, 9, 13, 17, 21, 22, 26, 30, 34, 38, 39];
    assert.deepEqual(tailBoundaries(39), allowed);
    const node = {pos:[0,0],size:[300,100],setDirtyCanvas(){}};
    const widget = {value:0, callback(){}, onClick(){}, setValue(value){this.value=value;this.callback(value);}};
    steppedWidget(node, widget, value => nearest(value, allowed), (value, direction) => direction > 0
        ? allowed.find(v=>v>value) ?? allowed.at(-1) : allowed.findLast(v=>v<value) ?? 0);
    for (const expected of allowed.slice(1)) {
        widget.onClick({e:{canvasX:290}});
        assert.equal(widget.value, expected);
    }
    for (const expected of allowed.slice(0,-1).reverse()) {
        widget.decrementValue({});
        assert.equal(widget.value, expected);
    }
    for (const [input,expected] of [[1,0],[3,4],[6,5],[7,5],[8,9],[20,21],[999,39]]) {
        widget.setValue(input);
        assert.equal(widget.value, expected);
    }
    assert.equal(tailBoundaries(90).at(-1),90);
    assert.ok(tailBoundaries(90).includes(51));
});

test("motion controls step through signed 17-frame groups", async () => {
    const node = {widgets:[{name:'endpoint_inset_frames',value:0,options:{},onClick(){},
        setValue(value){this.value=value;this.callback(value);}}],setDirtyCanvas(){}};
    function Motion(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Motion,{name:'H3ExperimentsFLFMotionContinuity'});
    Motion.prototype.onNodeCreated.call(node);
    const widget=node.widgets[0];
    widget.decrementValue({}); assert.equal(widget.value,-17);
    widget.decrementValue({}); assert.equal(widget.value,-34);
    widget.incrementValue({}); assert.equal(widget.value,-17);
    for(const [input,expected] of [[-9,-17],[-8,0],[26,34],[9999,9996],[-9999,-9996]]) {
        widget.setValue(input); assert.equal(widget.value,expected);
    }
});

for (const name of ["H3ExperimentsPrepareBridge", "H3ExperimentsLatentBridgeChainSampler", "H3ExperimentsSegmentChainSampler"])
test(`${name}: context controls snap independently and cap editable frames`, async () => {
    assert.deepEqual(headBoundaries(39), [0, 1, 5, 9, 13, 17, 18, 22, 26, 30, 34, 35, 39]);
    const widget = (name, value, min) => ({name, value, options: {min, max: 90}, onClick(){},
        setValue(value){ this.value = value; this.callback(value); }});
    const node = {widgets: [widget("editable_tail", 17, 0), widget("editable_head", 17, 0),
                            widget("context_a_frames", 39, 39), widget("context_b_frames", 39, 0)],
        pos: [0, 0], size: [300, 100], setDirtyCanvas(){}};
    function Bridge(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Bridge, {name});
    Bridge.prototype.onNodeCreated.call(node);
    const [tail, head, contextA, contextB] = node.widgets;
    tail.incrementValue({});
    head.incrementValue({});
    assert.deepEqual([tail.value, head.value], [21, 18]);
    contextA.decrementValue({});
    assert.equal(contextA.value, 39);
    contextA.onClick({e: {canvasX: 290}});
    assert.deepEqual([contextA.value, contextB.value], [90, 39]);
    head.setValue(70);
    assert.equal(head.value, 39);
    assert.equal(contextB.value, 39);
    contextB.setValue(68);
    assert.equal(contextB.value, 90);
    for (const [control, allowed] of [[tail, tailBoundaries(90)], [head, headBoundaries(90)]]) {
        control.setValue(39);
        for (const next of allowed.filter(value => value > 39)) {
            control.onClick({e: {canvasX: 290}});
            assert.equal(control.value, next);
        }
        control.incrementValue({});
        assert.equal(control.value, 90);
        for (const prev of allowed.slice(0, -1).reverse()) {
            control.decrementValue({});
            assert.equal(control.value, prev);
        }
    }
    tail.value = 61;
    head.value = 79;
    contextA.value = 82;
    node.onConfigure();
    assert.deepEqual([tail.value, head.value, contextA.value, contextB.value], [60, 77, 90, 90]);
    contextB.decrementValue({});
    assert.deepEqual([tail.value, head.value, contextA.value, contextB.value], [60, 39, 90, 39]);
    contextB.decrementValue({});
    assert.deepEqual([tail.value, head.value, contextA.value, contextB.value], [60, 39, 90, 0]);
    head.incrementValue({});
    assert.equal(head.value, 43);
    head.setValue(90);
    contextB.decrementValue({});
    assert.deepEqual([head.value, contextB.value], [90, 0]);
    head.value = 61;
    node.onConfigure();
    assert.deepEqual([head.value, contextB.value], [60, 0]);
    contextB.incrementValue({});
    assert.deepEqual([head.value, contextB.value], [39, 39]);
    contextB.incrementValue({});
    assert.equal(contextB.value, 90);
    contextB.setValue(12);
    assert.equal(contextB.value, 0);
    head.setValue(77);
    node.inputs = [{name: "context_b_frames", link: 5}];
    contextB.value = 39;
    node.onConfigure();
    assert.equal(head.value, 77);
});

for (const name of ["H3ExperimentsPrepareAVSeamRefinement", "H3ExperimentsFLFSeamChainSampler"])
test(`${name}: source and connector phases snap independently`, async () => {
    assert.deepEqual(connectorHeadBoundaries(34), [0,4,8,12,13,17,21,25,29,30,34]);
    assert.deepEqual(connectorTailBoundaries(34), [0,4,8,12,16,17,21,25,29,33,34]);
    const widget = (name, value, min=0) => ({name, value, options:{min,max:90},onClick(){},
        setValue(value){this.value=value;this.callback(value);}});
    const node = {widgets:[widget('editable_a_tail',17),widget('editable_c_head',17),
        widget('editable_c_tail',17),widget('editable_b_head',17),
        widget('context_a_frames',39,39),widget('context_b_frames',39,39)],
        pos:[0,0],size:[300,100],setDirtyCanvas(){}};
    function Refine(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Refine,{name});
    Refine.prototype.onNodeCreated.call(node);
    const [a,ch,ct,b,ac,bc]=node.widgets;
    bc.decrementValue({});assert.equal(bc.value,39);
    ch.setValue(90);ct.setValue(90);
    assert.deepEqual([ch.value,ct.value],[89,89]);
    ac.incrementValue({});a.setValue(90);b.setValue(90);
    assert.deepEqual([a.value,b.value,ac.value,bc.value],[90,39,90,39]);
    for(const [control,allowed] of [[ch,connectorHeadBoundaries(90)],[ct,connectorTailBoundaries(90)]]) {
        control.setValue(0);
        for(const value of allowed.slice(1)){control.onClick({e:{canvasX:290}});assert.equal(control.value,value);}
        for(const value of allowed.slice(0,-1).reverse()){control.decrementValue({});assert.equal(control.value,value);}
    }
    ch.value=14;ct.value=14;node.onConfigure();
    assert.deepEqual([ch.value,ct.value],[13,12]);
});

test("sampler loads old values without shifting the profile or retaining retired inputs", async () => {
    const names = ["cycles", "context_frames", "mask_playback", "save_checkpoints", "checkpoint_prefix",
        "editable_tail_frames", "editable_tail_profile"];
    class Sampler {
        constructor() {
            this.widgets = names.map((name, i) => ({name, value: [2, 39, "loop", true, "default", 0, "flat"][i]}));
            this.inputs = [];
            this.removed = [];
        }
        configure(info) {
            this.inputs = structuredClone(info.inputs ?? []);
            info.widgets_values.forEach((value, index) => this.widgets[index].value = value);
        }
        removeInput(index) { this.removed.push(this.inputs[index].name); this.inputs.splice(index, 1); }
    }
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Sampler, {name: "H3ExperimentsContinuationSampler"});
    const base = [5, 39, "hold", false, "my_saved_prefix", 22];
    for (const profile of ["flat", "ramp"]) {
        for (const strength of [0, .5, 1]) {
            for (const clock of ["global", "window_local"]) {
                const node = new Sampler();
                const saved = {widgets_values: [...base, strength, profile, clock]};
                const original = structuredClone(saved);
                node.configure(saved);
                assert.deepEqual(node.widgets.map(w => w.value), [...base, profile]);
                assert.deepEqual(saved, original);
                const reloaded = new Sampler();
                reloaded.configure({widgets_values: node.widgets.map(w => w.value)});
                assert.deepEqual(reloaded.widgets, node.widgets);
            }
        }
    }
    for (const values of [[...base, .5], [...base, 1, "ramp"], base.slice(0, 5)]) {
        const node = new Sampler();
        node.configure({widgets_values: values});
        assert.equal(node.widgets[5].value, values[5] ?? 0);
        assert.equal(node.widgets[6].value, values[7] ?? "flat");
    }
    const linked = new Sampler();
    linked.configure({widgets_values: [...base, null, "ramp", null], inputs: [
        {name: "guider", link: 20}, {name: "editable_tail_strength", link: 21},
        {name: "editable_tail_profile", link: 22}, {name: "model_clock", link: 23},
        {name: "cycles", link: 24},
    ]});
    assert.deepEqual(linked.inputs, [{name: "guider", link: 20}, {name: "editable_tail_profile", link: 22}, {name: "cycles", link: 24}]);
    assert.deepEqual(linked.removed, ["model_clock", "editable_tail_strength"]);
    assert.equal(linked.widgets[6].value, "ramp");
});

test("video length fields stay synchronized after edits, arrows, and reload", async () => {
    const source = (await readFile(new URL("../web/video_length.js", import.meta.url), "utf8"))
        .replace('import { app } from "../../scripts/app.js";', 'const app = {registerExtension: e => globalThis.h3Extensions.push(e)};')
        .replace('"./frame_controls.js"', JSON.stringify(controlsURL));
    await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
    const widget = (name,value,callback=()=>{},options={}) => ({name,value,callback,options,onClick(){},
        setValue(value){this.value=value;this.callback(value);}});
    const node = {widgets:[widget('frames',107)],inputs:[],size:[280,100],setDirtyCanvas(){},
        computeSize(){return this.size},setSize(size){this.size=size},
        addWidget(type,name,value,callback,options){const w=widget(name,value,callback,options);this.widgets.push(w);return w;}};
    function Length(){}
    await globalThis.h3Extensions.find(e=>e.name==='H3Experiments.VideoLength')
        .beforeRegisterNodeDef(Length,{name:'H3ExperimentsVideoLength'});
    Length.prototype.onNodeCreated.call(node);
    const [frames,seconds]=node.widgets;
    for(const [input,expected] of [[5,124],[15,362],[0,5],[12.5,294]]){
        seconds.setValue(input);assert.equal(frames.value,expected);assert.equal(seconds.value,expected/24);
    }
    frames.setValue(300);assert.equal(frames.value,294);assert.equal(seconds.value,12.25);
    frames.incrementValue({});assert.equal(frames.value,311);assert.equal(seconds.value,311/24);
    seconds.decrementValue({});assert.equal(frames.value,294);assert.equal(seconds.value,12.25);
    frames.value=107;seconds.value=0;node.onConfigure();assert.equal(seconds.value,107/24);
    node.inputs=[{name:'frames',link:1}];node.onConnectionsChange();await new Promise(queueMicrotask);
    assert.equal(seconds.disabled,true);
    node.onExecuted({h3_video_length:[124,124/24]});assert.equal(seconds.value,124/24);
});

test("flow continuation sampler steps locked_frames through H3 token boundaries capped by context_frames", async () => {
    const widget = (name, value, min = 0) => ({name, value, options: {min, max: 9999}, onClick(){},
        setValue(value){ this.value = value; this.callback(value); }});
    const node = {widgets: [widget("context_frames", 22, 5), widget("locked_frames", 5, 0)],
        pos: [0, 0], size: [300, 100], inputs: [], setDirtyCanvas(){}};
    function FlowSampler(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(FlowSampler, {name: "H3ExperimentsFlowContinuationSampler"});
    FlowSampler.prototype.onNodeCreated.call(node);
    const [context, locked] = node.widgets;
    // Step locked_frames up through every valid boundary inside context=22
    locked.setValue(0);
    for (const expected of [1, 5, 9, 13, 17, 18, 22]) {
        locked.onClick({e: {canvasX: 290}});
        assert.equal(locked.value, expected);
    }
    // At upper cap (22), increment stays clamped at 22
    locked.incrementValue({});
    assert.equal(locked.value, 22);
    // Decrement visits every boundary back down to 0
    for (const expected of [18, 17, 13, 9, 5, 1, 0]) {
        locked.decrementValue({});
        assert.equal(locked.value, expected);
    }
    // Typed intermediate values snap identically to Python fit_locked_prefix (ties break lower)
    for (const [input, expected] of [[2, 1], [3, 1], [4, 5], [6, 5], [7, 5], [8, 9], [10, 9], [11, 9], [12, 13], [20, 18], [50, 22]]) {
        locked.setValue(input);
        assert.equal(locked.value, expected);
    }
    // Stepping context_frames up to 39 unlocks 26, 30, 34, 35, 39; stepping back to 22 clamps locked_frames cleanly
    context.incrementValue({});
    assert.equal(context.value, 39);
    locked.setValue(30);
    assert.equal(locked.value, 30);
    locked.incrementValue({});
    assert.equal(locked.value, 34);
    context.decrementValue({});
    assert.deepEqual([context.value, locked.value], [22, 22]);
    // Reloading a saved workflow snaps unaligned values cleanly
    context.value = 38;
    locked.value = 10;
    node.onConfigure();
    assert.deepEqual([context.value, locked.value], [39, 9]);
    // Linked context_frames lifts the local cap so higher valid boundaries remain selectable
    node.inputs = [{name: "context_frames", link: 42}];
    context.value = 22;
    locked.setValue(35);
    assert.equal(locked.value, 35);
});

test("flow bridge sampler snaps window_frames, context_frames, and locked_frames together", async () => {
    const widget = (name, value, min = 0) => ({name, value, options: {min, max: 9999}, onClick(){},
        setValue(value){ this.value = value; this.callback(value); }});
    const node = {widgets: [widget("window_frames", 73, 22), widget("context_frames", 22, 5), widget("locked_frames", 5, 0)],
        pos: [0, 0], size: [300, 100], inputs: [], setDirtyCanvas(){}};
    function FlowBridge(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(FlowBridge, {name: "H3ExperimentsFlowBridgeSampler"});
    FlowBridge.prototype.onNodeCreated.call(node);
    const [win, context, locked] = node.widgets;
    // window_frames minimum for context=22 is 2*22+12 = 56
    win.decrementValue({});
    assert.equal(win.value, 56);
    win.decrementValue({});
    assert.equal(win.value, 56);
    win.incrementValue({});
    assert.equal(win.value, 73);
    // Raising context to 39 raises window minimum to 2*39+12 = 90
    context.incrementValue({});
    assert.equal(context.value, 39);
    assert.equal(win.value, 90);
    // locked_frames snaps through valid boundaries
    locked.setValue(6);
    assert.equal(locked.value, 5);
    locked.incrementValue({});
    assert.equal(locked.value, 9);
});

test("video flow sampler snaps context_frames and locked_frames through valid H3 boundaries", async () => {
    const widget = (name, value, min = 0) => ({name, value, options: {min, max: 9999}, onClick(){},
        setValue(value){ this.value = value; this.callback(value); }});
    const node = {widgets: [widget("context_frames", 22, 5), widget("locked_frames", 5, 0)],
        pos: [0, 0], size: [300, 100], inputs: [], setDirtyCanvas(){}};
    function VideoFlowSampler(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(VideoFlowSampler, {name: "H3ExperimentsVideoFlowSampler"});
    VideoFlowSampler.prototype.onNodeCreated.call(node);
    const [context, locked] = node.widgets;
    context.incrementValue({});
    assert.equal(context.value, 39);
    locked.setValue(25);
    assert.equal(locked.value, 26);
    context.decrementValue({});
    assert.deepEqual([context.value, locked.value], [22, 22]);
});
