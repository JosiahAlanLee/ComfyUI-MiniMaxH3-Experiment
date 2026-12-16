import { app } from "../../scripts/app.js";

function frameBoundaries(context, spans) {
    const values = [0];
    for (let i = 0; values.at(-1) < context; i++) {
        values.push(Math.min(context, values.at(-1) + spans[i % spans.length]));
    }
    return values;
}

export function tailBoundaries(context) {
    return frameBoundaries(context, [4, 1, 4, 4, 4]);
}

export function headBoundaries(context) {
    return frameBoundaries(context, [1, 4, 4, 4, 4]);
}

export function connectorHeadBoundaries(limit) {
    return frameBoundaries(limit + 17, [4, 4, 4, 1, 4]).filter(value => value <= limit);
}

export function connectorTailBoundaries(limit) {
    return frameBoundaries(limit + 17, [4, 4, 4, 4, 1]).filter(value => value <= limit);
}

export function nearest(value, values) {
    return values.reduce((best, candidate) =>
        Math.abs(candidate - value) < Math.abs(best - value) ? candidate : best);
}

export function steppedWidget(node, widget, snap, adjacent, changed = () => {}) {
    const callback = widget.callback;
    widget.callback = function (value, ...args) {
        callback?.call(this, value, ...args);
        this.value = snap(value);
        changed(this.value);
        node.setDirtyCanvas(true, true);
    };
    widget.incrementValue = function (options) { this.setValue(adjacent(this.value, 1), options); };
    widget.decrementValue = function (options) { this.setValue(adjacent(this.value, -1), options); };
    const click = widget.onClick;
    widget.onClick = function (options) {
        const x = options.e.canvasX - node.pos[0];
        const direction = x < 40 ? -1 : x > (this.width || node.size[0]) - 40 ? 1 : 0;
        if (direction) this.setValue(adjacent(this.value, direction), options);
        else click.call(this, options);
    };
}

function steppedBoundaries(node, widget, values, changed) {
    steppedWidget(node, widget, value => nearest(value, values()), (value, direction) => {
        const allowed = values();
        return direction > 0 ? allowed.find(v => v > value) ?? allowed.at(-1)
            : allowed.findLast(v => v < value) ?? allowed[0];
    }, changed);
}

app.registerExtension({
    name: "H3Experiments.FrameControls",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["H3ExperimentsContinuationSampler", "H3ExperimentsFlowContinuationSampler", "H3ExperimentsFlowBridgeSampler", "H3ExperimentsVideoFlowSampler", "H3ExperimentsFLFMotionContinuity",
            "H3ExperimentsPrepareBridge", "H3ExperimentsPrepareAVSeamRefinement",
            "H3ExperimentsFLFSeamChainSampler", "H3ExperimentsLatentBridgeChainSampler", "H3ExperimentsSegmentChainSampler"].includes(nodeData.name)) return;
        if (nodeData.name === "H3ExperimentsContinuationSampler") {
            const configure = nodeType.prototype.configure;
            nodeType.prototype.configure = function (info) {
                const values = info.widgets_values;
                // Old order ended with tail frames, strength, profile, model clock.
                const retiredInput = info.inputs?.some(input => ["editable_tail_strength", "model_clock"].includes(input.name));
                if (Array.isArray(values) && (values.length > 7 || typeof values[6] === "number" || (values.length === 7 && retiredInput))) {
                    info = {...info, widgets_values: [...values.slice(0, 6), values[7] ?? "flat"]};
                }
                const result = configure.call(this, info);
                for (let index = (this.inputs?.length ?? 0) - 1; index >= 0; index--) {
                    if (["editable_tail_strength", "model_clock"].includes(this.inputs[index].name)) this.removeInput(index);
                }
                return result;
            };
        }
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            if (nodeData.name === "H3ExperimentsFLFMotionContinuity") {
                const widget = this.widgets.find(w => w.name === "endpoint_inset_frames");
                const snap = value => Math.max(-9996, Math.min(9996, Math.sign(value) * Math.floor(Math.abs(value) / 17 + .5) * 17)) || 0;
                widget.options.step = 170;
                widget.options.step2 = 17;
                steppedWidget(this, widget, snap, (value, direction) => snap(
                    (direction > 0 ? Math.floor(value / 17) + 1 : Math.ceil(value / 17) - 1) * 17));
            } else if (["H3ExperimentsPrepareBridge", "H3ExperimentsPrepareAVSeamRefinement",
                "H3ExperimentsFLFSeamChainSampler", "H3ExperimentsLatentBridgeChainSampler", "H3ExperimentsSegmentChainSampler"].includes(nodeData.name)) {
                const refinement = ["H3ExperimentsPrepareAVSeamRefinement", "H3ExperimentsFLFSeamChainSampler"].includes(nodeData.name);
                const sides = [["context_a_frames", refinement ? "editable_a_tail" : "editable_tail", tailBoundaries],
                               ["context_b_frames", refinement ? "editable_b_head" : "editable_head", headBoundaries]];
                const restore = sides.map(([contextId, editId, boundaries]) => {
                    const context = this.widgets.find(w => w.name === contextId);
                    const edit = this.widgets.find(w => w.name === editId);
                    const contexts = !refinement && contextId === "context_b_frames" ? [0, 39, 90] : [39, 90];
                    const allowed = () => boundaries(this.inputs?.some(i => i.name === contextId && i.link != null)
                        ? contexts.at(-1) : nearest(context.value, contexts) || contexts.at(-1));
                    const syncEdit = () => {
                        if (Number.isFinite(edit.value)) edit.value = nearest(edit.value, allowed());
                    };
                    steppedBoundaries(this, context, () => contexts, syncEdit);
                    steppedBoundaries(this, edit, allowed);
                    return () => {
                        if (Number.isFinite(context.value)) context.value = nearest(context.value, contexts);
                        syncEdit();
                    };
                });
                if (refinement) {
                    for (const [name, boundaries] of [["editable_c_head", connectorHeadBoundaries],
                                                      ["editable_c_tail", connectorTailBoundaries]]) {
                        const widget = this.widgets.find(w => w.name === name);
                        const allowed = boundaries(widget.options.max);
                        steppedBoundaries(this, widget, () => allowed);
                        restore.push(() => {
                            if (Number.isFinite(widget.value)) widget.value = nearest(widget.value, allowed);
                        });
                    }
                }
                const configured = this.onConfigure;
                this.onConfigure = function (...args) {
                    const result = configured?.apply(this, args);
                    for (const update of restore) update();
                    return result;
                };
                const inset = this.widgets.find(w => w.name === "endpoint_inset_frames");
                if (inset) {
                    const snap = value => Math.max(-9996, Math.min(9996, Math.sign(value) * Math.floor(Math.abs(value) / 17 + .5) * 17)) || 0;
                    steppedWidget(this, inset, snap, (value, direction) => snap(
                        (direction > 0 ? Math.floor(value / 17) + 1 : Math.ceil(value / 17) - 1) * 17));
                }
            } else if (["H3ExperimentsFlowContinuationSampler", "H3ExperimentsFlowBridgeSampler", "H3ExperimentsVideoFlowSampler"].includes(nodeData.name)) {
                const windowWidget = this.widgets.find(w => w.name === "window_frames");
                const context = this.widgets.find(w => w.name === "context_frames");
                const locked = this.widgets.find(w => w.name === "locked_frames");
                const snapContext = value => Math.min(9984, 5 + 17 * Math.max(0, Math.floor((value - 5) / 17 + .5)));
                const snapWindow = value => {
                    const minWin = 2 * snapContext(context.value) + 12;
                    return Math.min(3592, Math.max(minWin, 5 + 17 * Math.max(1, Math.floor((value - 5) / 17 + .5))));
                };
                const values = () => headBoundaries(this.inputs?.some(i => i.name === "context_frames" && i.link != null)
                    ? 9984 : snapContext(context.value));
                const syncLocked = () => {
                    if (windowWidget && Number.isFinite(windowWidget.value)) windowWidget.value = snapWindow(windowWidget.value);
                    if (Number.isFinite(locked.value)) locked.value = nearest(locked.value, values());
                };
                if (windowWidget) {
                    windowWidget.options.step = 170;
                    windowWidget.options.step2 = 17;
                    steppedWidget(this, windowWidget, snapWindow, (value, direction) => snapWindow(value + direction * 17));
                }
                context.options.step = 170;
                context.options.step2 = 17;
                steppedWidget(this, context, snapContext, (value, direction) => snapContext(value + direction * 17), syncLocked);
                steppedBoundaries(this, locked, values);
                const configured = this.onConfigure;
                this.onConfigure = function (...args) {
                    const res = configured?.apply(this, args);
                    if (Number.isFinite(context.value)) context.value = snapContext(context.value);
                    syncLocked();
                    return res;
                };
            } else {
                const widget = this.widgets.find(w => w.name === "editable_tail_frames");
                const context = this.widgets.find(w => w.name === "context_frames");
                const values = () => tailBoundaries(this.inputs?.some(i => i.name === "context_frames" && i.link != null)
                    ? 9999 : 39 + Math.max(0, Math.floor((context.value - 39) / 51)) * 51);
                steppedBoundaries(this, widget, values);
                const contextChanged = context.callback;
                context.callback = function (...args) {
                    const result = contextChanged?.apply(this, args);
                    if (widget.value > values().at(-1)) widget.value = values().at(-1);
                    return result;
                };
            }
            return result;
        };
    },
});
