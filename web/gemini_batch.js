import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const BATCH = "H3ExperimentsGeminiFLFBatch";
const BATCH_API = "H3ExperimentsGeminiFLFBatchAPI";
const GUIDANCE = "H3ExperimentsGeminiUserGuidance";
const isBatchType = type => type === BATCH || type === BATCH_API;
const isBatchNode = node => isBatchType(node?.comfyClass) || isBatchType(node?.type);
const isGuidanceNode = node => node?.comfyClass === GUIDANCE || node?.type === GUIDANCE;
const FLF = "H3ExperimentsFLFContinuationSchedule";
const VIDEO_FLOW = "H3ExperimentsVideoFlowSchedule";
const isScheduleType = type => type === FLF || type === VIDEO_FLOW;
const isScheduleNode = node => isScheduleType(node?.comfyClass) || isScheduleType(node?.type);
const imageName = i => `image_count.images.image_${i}`;
const promptName = i => `image_count.prompt_${i}`;
const isPromptSlot = name => name === "loop_prompt" || /^image_count\.prompt_\d+$/.test(name);
const guidanceSlotName = /^(image_count\.guidance_\d+|loop_guidance)$/;
const isInactive = node => node.mode === 2 || node.mode === 4;
const widget = (node, name) => node.widgets.find(w => w.name === name);

function batchById(id) {
    if (id == null) return;
    const node = app.graph?.getNodeById(id);
    if (isBatchNode(node)) return node;
}

function showStatus(batch, status) {
    batch.h3GeminiStatus = status;
    batch.setDirtyCanvas(true, false);
}

function source(node, name) {
    if (!node?.graph) return null;
    const slot = node.findInputSlot(name);
    return slot < 0 ? null : node.getInputLink(slot);
}

function wire(from, output, to, name) {
    const slot = to.findInputSlot(name);
    if (slot < 0) return;
    const old = to.getInputLink(slot);
    if (old?.origin_id === from.id && old.origin_slot === output) return;
    from.connect(output, to, slot);
}

function mirror(schedule, name, batch, target = name) {
    const link = source(schedule, name);
    const upstream = link && schedule.graph.getNodeById(link.origin_id);
    if (upstream) wire(upstream, link.origin_slot, batch, target);
    else if (source(batch, target)) batch.disconnectInput(batch.findInputSlot(target));
}

// Keep the controls and the single prompt above the paired sockets, like FLF.
function layoutPairs(batch) {
    const hasGuidanceInput = () => batch.inputs.some(i => i.name === "user_guidance");
    batch.widgets_start_y = hasGuidanceInput() ? 48 : 28;
    const prompt = widget(batch, "shared_prompt");
    prompt.computeLayoutSize = () => source(batch, "shared_prompt")
        ? { minHeight: 26, maxHeight: 26 } : { minHeight: 100, maxHeight: 180 };
    const rowHeight = 24;
    const count = () => Number(widget(batch, "image_count").value);
    const rows = {
        type: "h3_gemini_pairs", name: "h3_gemini_pairs",
        serialize: false, options: { serialize: false },
        computeSize: () => [0, rowHeight * count() + 38],
        draw(ctx, node, width, y) {
            ctx.save();
            if (source(node, "shared_prompt")) {
                ctx.fillStyle = "#f1e7d4";
                ctx.font = "13px sans-serif";
                ctx.fillText("Shared prompt", 22, prompt.y + 15);
            }
            ctx.strokeStyle = "#ffffff26";
            for (let i = 0; i <= count(); i++) {
                const top = y + 6 + i * rowHeight;
                ctx.beginPath();
                ctx.moveTo(12, top);
                ctx.lineTo(width - 12, top);
                ctx.stroke();
            }
            ctx.fillStyle = node.h3GeminiStatus ? "#f1e7d4" : "#aaa";
            ctx.font = "13px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(node.h3GeminiStatus || "Waiting for results", width / 2, y + rowHeight * count() + 26, width - 24);
            ctx.restore();
        },
    };
    batch.widgets.push(rows);
    const arrange = batch.arrange;
    batch.arrange = function () {
        this.widgets_start_y = hasGuidanceInput() ? 48 : 28;
        arrange.call(this);
        let changed = false;
        function position(slot, x, y) {
            if (!slot || (slot.pos?.[0] === x && slot.pos?.[1] === y)) return;
            slot.pos = [x, y];
            changed = true;
        }
        position(this.inputs.find(i => i.name === "cycles"), 10, 14);
        position(this.inputs.find(i => i.name === "user_guidance"), 10, 34);
        for (let i = 0; i < count(); i++) {
            const y = rows.y + 6 + (i + 0.5) * rowHeight;
            position(this.inputs.find(slot => slot.name === imageName(i + 1)), 10, y);
            position(this.outputs[i], this.size[0] - 10, y);
        }
        if (changed) arrange.call(this);
    };
}

function resize(batch, count, loop) {
    const cycles = count - 1 + Number(loop);
    while (batch.outputs.length > cycles) batch.removeOutput(batch.outputs.length - 1);
    while (batch.outputs.length < cycles) batch.addOutput(`prompt_${batch.outputs.length + 1}`, "STRING");
    for (let i = 1; i <= count; i++) {
        const input = batch.inputs.find(slot => slot.name === imageName(i));
        if (input) input.label = `Image ${i}`;
        if (i <= cycles) batch.outputs[i - 1].label = `${i} → ${i === count ? 1 : i + 1}`;
    }
    batch.setSize([Math.max(400, batch.size[0]), batch.computeSize()[1]]);
    batch.setDirtyCanvas(true, true);
}

function disconnectPrompts(batch, schedule) {
    let changed = false;
    for (const input of schedule.inputs ?? []) {
        if (!isPromptSlot(input.name)) continue;
        if (source(schedule, input.name)?.origin_id === batch.id) {
            schedule.disconnectInput(schedule.findInputSlot(input.name));
            changed = true;
        }
    }
    if (changed) schedule.setDirtyCanvas?.(true, true);
}

function linkedSchedule(batch) {
    if (!batch.properties.h3_flf_sync || !batch.graph) return;
    const wired = batch.getOutputNodes(0)?.find(node => isScheduleNode(node) &&
        source(node, promptName(1))?.origin_id === batch.id);
    if (wired) {
        batch.properties.h3_flf_schedule_id = wired.id;
        return wired;
    }
    if (!batch.properties.h3_flf_paused && !isInactive(batch)) {
        delete batch.properties.h3_flf_schedule_id;
        return;
    }
    const savedId = batch.properties.h3_flf_schedule_id;
    const saved = savedId != null && batch.graph.getNodeById(savedId);
    const current = isScheduleNode(saved) ? source(saved, promptName(1)) : null;
    if (isScheduleNode(saved) && (!current || current.origin_id === batch.id)) return saved;
    delete batch.properties.h3_flf_paused;
    delete batch.properties.h3_flf_schedule_id;
}

function scheduleBatch(schedule) {
    if (!schedule.graph) return;
    const link = source(schedule, promptName(1));
    const wired = link && schedule.graph.getNodeById(link.origin_id);
    if (isBatchNode(wired) && wired.properties.h3_flf_sync) return wired;
    const nodes = schedule.graph._nodes ?? schedule.graph.nodes ?? [];
    return nodes.find(node => isBatchNode(node) &&
        node.properties?.h3_flf_sync &&
        node.properties?.h3_flf_paused &&
        String(node.properties?.h3_flf_schedule_id) === String(schedule.id));
}

function watchMode(batch, onChange) {
    let proto = batch;
    let desc;
    while (proto && !(desc = Object.getOwnPropertyDescriptor(proto, "mode"))) {
        proto = Object.getPrototypeOf(proto);
    }
    if (desc && !desc.configurable) return;
    let fallback = batch.mode ?? 0;
    const get = desc?.get ? function () { return desc.get.call(this); } : () => fallback;
    const set = desc?.set ? function (value) { desc.set.call(this, value); } : value => { fallback = value; };
    Object.defineProperty(batch, "mode", {
        configurable: true,
        enumerable: desc?.enumerable ?? true,
        get,
        set(value) {
            const prev = get.call(this);
            set.call(this, value);
            if (prev !== value) onChange(this, value, prev);
        },
    });
}

function refresh(batch, schedule = linkedSchedule(batch)) {
    const countWidget = widget(batch, "image_count");
    const count = Number(schedule ? widget(schedule, "image_count").value : countWidget.value);
    if (Number(countWidget.value) !== count) countWidget.value = String(count);
    const loopWidget = widget(batch, "image_count.loop_all");
    if (schedule) loopWidget.value = widget(schedule, "loop_all").value;
    const loop = loopWidget.value === true;
    batch.h3Loop = loop;
    countWidget.hidden = loopWidget.hidden = Boolean(schedule);
    loopWidget.label = "loop all";
    // The DynamicCombo replaces this toggle on every count change.
    if (!loopWidget.h3Callback) {
        const callback = loopWidget.callback;
        loopWidget.callback = function () {
            const result = callback?.apply(this, arguments);
            refresh(batch);
            return result;
        };
        loopWidget.h3Callback = true;
    }
    const gesture = batch.inputs.find(slot => slot.name === "cycles");
    const cycles = count - 1 + Number(loop);
    const inactive = isInactive(batch);
    const state = batch.mode === 4 ? " · bypassed" : batch.mode === 2 ? " · muted" : "";
    const scheduleKind = schedule && (schedule.comfyClass === VIDEO_FLOW || schedule.type === VIDEO_FLOW)
        ? "VideoFlow"
        : "FLF";
    const itemWord = scheduleKind === "VideoFlow" ? "clips" : "images";
    gesture.label = schedule
        ? `${scheduleKind} #${schedule.id} · ${count} ${itemWord} · ${cycles} pair${cycles === 1 ? "" : "s"}${loop ? " · loop" : ""}${state}`
        : "Drop FLF cycles here";
    resize(batch, count, loop);
    syncConnectedGuidance(batch);
    if (!schedule) return;
    for (let i = 1; i <= count; i++) {
        mirror(schedule, imageName(i), batch);
    }
    if (inactive) {
        batch.properties.h3_flf_paused = true;
        disconnectPrompts(batch, schedule);
        return;
    }
    if (batch.properties.h3_flf_paused) {
        delete batch.properties.h3_flf_paused;
        const shared = widget(schedule, "shared_prompt");
        if (shared?.value) {
            shared.value = false;
            shared.callback?.(false);
        }
    }
    for (let i = 1; i < count; i++) wire(batch, i - 1, schedule, promptName(i));
    if (loop) wire(batch, count - 1, schedule, "loop_prompt");
    schedule.setDirtyCanvas?.(true, true);
}

function attach(batch, schedule) {
    if (!batch.graph || schedule.graph !== batch.graph) return;
    const old = linkedSchedule(batch);
    if (old && old !== schedule) disconnectPrompts(batch, old);
    const previous = source(schedule, promptName(1));
    const gemini = (previous && schedule.graph.getNodeById(previous.origin_id)) || scheduleBatch(schedule);
    if (!source(batch, "shared_prompt") && !widget(batch, "shared_prompt").value) {
        if (gemini?.type === "GeminiNodeV3" && source(gemini, "model.prompt")) {
            mirror(gemini, "model.prompt", batch, "shared_prompt");
        } else if (isBatchNode(gemini) && gemini !== batch) {
            if (source(gemini, "shared_prompt")) mirror(gemini, "shared_prompt", batch, "shared_prompt");
            else if (widget(gemini, "shared_prompt")?.value) widget(batch, "shared_prompt").value = widget(gemini, "shared_prompt").value;
        }
    }
    if (!source(batch, "user_guidance") && isBatchNode(gemini) && gemini !== batch && source(gemini, "user_guidance")) {
        mirror(gemini, "user_guidance", batch, "user_guidance");
    }
    if (isBatchNode(gemini) && gemini !== batch) {
        delete gemini.properties.h3_flf_paused;
        delete gemini.properties.h3_flf_schedule_id;
    }
    const shared = widget(schedule, "shared_prompt");
    if (shared.value && !isInactive(batch)) {
        shared.value = false;
        shared.callback?.(false);
    }
    if (!widget(schedule, "loop_all").value) {
        const closing = source(schedule, "loop_prompt");
        if (closing && schedule.graph.getNodeById(closing.origin_id)?.type === "GeminiNodeV3") {
            schedule.disconnectInput(schedule.findInputSlot("loop_prompt"));
        }
    }
    batch.properties.h3_flf_sync = true;
    batch.properties.h3_flf_schedule_id = schedule.id;
    if (isInactive(batch)) batch.properties.h3_flf_paused = true;
    else delete batch.properties.h3_flf_paused;
    refresh(batch, schedule);
    if (isBatchNode(gemini) && gemini !== batch) refresh(gemini);
}

// FLF already depends on these strings. Treat the reverse drag as a wiring
// gesture only. The first forward prompt link (or saved schedule id while bypassed)
// identifies the schedule on reload.
function setupBatch(batch) {
    batch.addInput("cycles", "INT", { tooltip: "Drop FLF cycles here to sync images and wire the motion prompts." });
    layoutPairs(batch);
    const original = batch.onConnectInput;
    batch.onConnectInput = function (index, type, output, from, slot) {
        if (this.inputs[index]?.name !== "cycles") return original?.apply(this, arguments) ?? true;
        if (isScheduleNode(from) && slot === 2) queueMicrotask(() => attach(this, from));
        return false;
    };
    const count = widget(batch, "image_count");
    const change = count.callback;
    count.callback = function () {
        const result = change?.apply(this, arguments);
        widget(batch, "image_count.loop_all").value = batch.h3Loop;
        refresh(batch);
        return result;
    };
    const load = batch.configure;
    if (typeof load === "function") {
        batch.configure = function () {
            this.h3Configuring = true;
            try {
                return load.apply(this, arguments);
            } finally {
                this.h3Configuring = false;
            }
        };
    }
    const configure = batch.onConfigure;
    batch.onConfigure = function () {
        const result = configure?.apply(this, arguments);
        queueMicrotask(() => refresh(this));
        return result;
    };
    const connections = batch.onConnectionsChange;
    batch.onConnectionsChange = function (side, slot) {
        const result = connections?.apply(this, arguments);
        const slotName = this.inputs[slot]?.name;
        if ((side === 2 && slot === 0) || (side === 1 && (slotName === "shared_prompt" || slotName === "user_guidance"))) {
            queueMicrotask(() => refresh(this));
        }
        return result;
    };
    watchMode(batch, () => {
        if (batch.h3Configuring || app.configuringGraph) return;
        refresh(batch);
    });
    refresh(batch);
}

function watchSchedule(schedule) {
    let pending = false;
    function scheduleRefresh() {
        if (pending) return;
        pending = true;
        queueMicrotask(() => {
            pending = false;
            const batch = scheduleBatch(schedule);
            if (batch) refresh(batch, schedule);
        });
    }
    for (const name of ["image_count", "loop_all"]) {
        const control = widget(schedule, name);
        const callback = control.callback;
        control.callback = function () {
            const result = callback?.apply(this, arguments);
            scheduleRefresh();
            return result;
        };
    }
    const connections = schedule.onConnectionsChange;
    schedule.onConnectionsChange = function (side, slot) {
        const result = connections?.apply(this, arguments);
        if (side === 1 && this.inputs[slot]?.type === "IMAGE") scheduleRefresh();
        return result;
    };
}

function guidanceWidgetNames(count) {
    return [
        "shared_guidance",
        "shared_guidance_text",
        "image_count",
        ...Array.from({ length: Math.max(0, count - 1) }, (_, i) => `image_count.guidance_${i + 1}`),
        "loop_all",
        "loop_guidance",
    ];
}

function rememberGuidanceTexts(node) {
    const saved = node.properties.h3_guidance_texts ??= {};
    for (const w of node.widgets ?? []) {
        if (guidanceSlotName.test(w.name)) saved[w.name] = w.value;
    }
}

function linkedBatch(guidance) {
    if (!guidance?.graph) return null;
    const targets = guidance.getOutputNodes?.(0) ?? [];
    const batches = targets.filter(target =>
        isBatchNode(target) && source(target, "user_guidance")?.origin_id === guidance.id
    );
    if (!batches.length) return null;
    return batches.find(node => !isInactive(node)) ?? batches[0];
}

function syncConnectedGuidance(batch) {
    if (!batch?.graph) return;
    const link = source(batch, "user_guidance");
    const upstream = link && batch.graph.getNodeById(link.origin_id);
    if (isGuidanceNode(upstream)) refreshGuidance(upstream);
}

function makeGuidanceSectionHeader(name, text) {
    return {
        type: "h3_guidance_header",
        name,
        serialize: false,
        options: { serialize: false },
        computeSize: width => [width, 26],
        draw(ctx, _node, width, y) {
            ctx.save();
            ctx.strokeStyle = "#5e777f";
            ctx.beginPath();
            ctx.moveTo(12, y + 4);
            ctx.lineTo(width - 12, y + 4);
            ctx.stroke();
            ctx.fillStyle = "#d3e7ec";
            ctx.font = "bold 12px sans-serif";
            ctx.fillText(text, 14, y + 20);
            ctx.restore();
        },
    };
}

function refreshGuidance(node, batch = linkedBatch(node)) {
    if (!node?.widgets || node.h3GuidanceRefreshing) return;
    node.h3GuidanceRefreshing = true;
    try {
        rememberGuidanceTexts(node);
        node.widgets = node.widgets.filter(w => w.type !== "h3_guidance_banner" && w.type !== "h3_guidance_header");

        const sharedWidget = widget(node, "shared_guidance");
        const sharedText = widget(node, "shared_guidance_text");
        const countWidget = widget(node, "image_count");
        const loopWidget = widget(node, "loop_all");
        const loopText = widget(node, "loop_guidance");
        if (!sharedWidget || !countWidget || !loopWidget) return;

        const targetCount = Number(batch ? widget(batch, "image_count")?.value ?? countWidget.value : countWidget.value);
        if (Number(countWidget.value) !== targetCount) countWidget.value = String(targetCount);
        if (batch) loopWidget.value = widget(batch, "image_count.loop_all")?.value === true;

        const count = Number(countWidget.value);
        const loop = loopWidget.value === true;
        const useShared = sharedWidget.value === true;
        const cycles = count - 1 + Number(loop);

        countWidget.hidden = loopWidget.hidden = Boolean(batch);

        const bannerText = batch
            ? `Synced with Gemini #${batch.id} · ${count} images · ${cycles} pair${cycles === 1 ? "" : "s"}${loop ? " · loop" : ""}`
            : `Standalone · ${count} images · ${cycles} pair${cycles === 1 ? "" : "s"}${loop ? " · loop" : ""}`;
        const banner = {
            type: "h3_guidance_banner",
            name: "h3_guidance_banner",
            serialize: false,
            options: { serialize: false },
            computeSize: width => [width, 22],
            draw(ctx, _node, width, y) {
                ctx.save();
                ctx.fillStyle = batch ? "#d3e7ec" : "#aaa";
                ctx.font = "12px sans-serif";
                ctx.fillText(bannerText, 14, y + 15, width - 28);
                ctx.restore();
            },
        };

        const saved = node.properties.h3_guidance_texts ??= {};
        const pairWidgets = [];
        for (let i = 1; i < count; i++) {
            const w = widget(node, `image_count.guidance_${i}`);
            if (!w) continue;
            if (Object.hasOwn(saved, w.name)) w.value = saved[w.name];
            if (!w.h3GuidanceCallback) {
                const cb = w.callback;
                w.callback = function (value) {
                    (node.properties.h3_guidance_texts ??= {})[w.name] = value;
                    return cb?.apply(this, arguments);
                };
                w.h3GuidanceCallback = true;
            }
            w.hidden = useShared;
            w.computeLayoutSize = () => ({ minHeight: 84, maxHeight: 150 });
            pairWidgets.push({ index: i, widget: w });
        }

        if (loopText) {
            if (Object.hasOwn(saved, loopText.name)) loopText.value = saved[loopText.name];
            if (!loopText.h3GuidanceCallback) {
                const cb = loopText.callback;
                loopText.callback = function (value) {
                    (node.properties.h3_guidance_texts ??= {})[loopText.name] = value;
                    return cb?.apply(this, arguments);
                };
                loopText.h3GuidanceCallback = true;
            }
            loopText.hidden = useShared || !loop;
            loopText.computeLayoutSize = () => ({ minHeight: 84, maxHeight: 150 });
        }

        if (sharedText) {
            sharedText.hidden = !useShared;
            sharedText.computeLayoutSize = () => ({ minHeight: 110, maxHeight: 180 });
        }

        const managed = new Set([
            sharedWidget, sharedText, countWidget, loopWidget, loopText,
            ...pairWidgets.map(entry => entry.widget),
        ].filter(Boolean));
        const rest = node.widgets.filter(w => !managed.has(w));
        const next = [banner, sharedWidget, countWidget, loopWidget];
        if (sharedText) {
            if (useShared) {
                next.push(makeGuidanceSectionHeader(
                    "h3_guidance_header_shared",
                    `SHARED USER GUIDANCE  /  All ${cycles} pair${cycles === 1 ? "" : "s"}`,
                ));
            }
            next.push(sharedText);
        }
        for (const { index, widget: pairWidget } of pairWidgets) {
            if (!useShared) {
                next.push(makeGuidanceSectionHeader(
                    `h3_guidance_header_${index}`,
                    `IMAGE ${index} → ${index + 1}  /  User guidance`,
                ));
            }
            next.push(pairWidget);
        }
        if (loopText) {
            if (!useShared && loop) {
                next.push(makeGuidanceSectionHeader(
                    "h3_guidance_header_loop",
                    `IMAGE ${count} → 1  /  Loop user guidance`,
                ));
            }
            next.push(loopText);
        }
        next.push(...rest);
        node.widgets = next;

        node.widgets_start_y = 28;
        node.setSize([Math.max(440, node.size[0]), node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    } finally {
        node.h3GuidanceRefreshing = false;
    }
}

function setupGuidance(node) {
    const sharedWidget = widget(node, "shared_guidance");
    if (sharedWidget) {
        const cb = sharedWidget.callback;
        sharedWidget.callback = function () {
            const result = cb?.apply(this, arguments);
            refreshGuidance(node);
            return result;
        };
    }
    const countWidget = widget(node, "image_count");
    if (countWidget) {
        const cb = countWidget.callback;
        countWidget.callback = function () {
            rememberGuidanceTexts(node);
            const result = cb?.apply(this, arguments);
            queueMicrotask(() => refreshGuidance(node));
            return result;
        };
    }
    const loopWidget = widget(node, "loop_all");
    if (loopWidget) {
        const cb = loopWidget.callback;
        loopWidget.callback = function () {
            const result = cb?.apply(this, arguments);
            refreshGuidance(node);
            return result;
        };
    }
    const onConfigure = node.onConfigure;
    node.onConfigure = function () {
        const result = onConfigure?.apply(this, arguments);
        rememberGuidanceTexts(this);
        queueMicrotask(() => refreshGuidance(this));
        return result;
    };
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function (side, slot) {
        const result = connections?.apply(this, arguments);
        if (side === 2 && slot === 0) queueMicrotask(() => refreshGuidance(this));
        return result;
    };
    refreshGuidance(node);
}

app.registerExtension({
    name: "H3Experiments.GeminiFLFBatch",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== GUIDANCE) return;
        const restore = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const countWidget = widget(this, "image_count");
            if (countWidget) {
                const names = guidanceWidgetNames(Number(countWidget.value));
                this.widgets = names.map(name => widget(this, name)).filter(Boolean);
            }
            return restore?.call(this, info);
        };
        const serialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            serialize?.apply(this, arguments);
            const countWidget = widget(this, "image_count");
            if (!countWidget) return;
            const names = guidanceWidgetNames(Number(countWidget.value));
            info.widgets_values = names
                .map(name => widget(this, name))
                .filter(Boolean)
                .map(w => w.value);
        };
    },
    setup() {
        api.addEventListener("executing", ({ detail }) => {
            const batch = batchById(detail);
            if (batch) showStatus(batch, null);
        });
        api.addEventListener("executed", ({ detail }) => {
            const status = detail.output?.h3_gemini_status?.[0];
            if (!status) return;
            const batch = batchById(detail.display_node);
            if (!batch) return;
            const usage = status.billing === "api_key"
                ? `${status.tokens == null ? "tokens unavailable" : `${Number(status.tokens).toLocaleString()} tokens`} (API key)`
                : (status.credits == null ? "credits unavailable" : `${status.credits} credits`);
            showStatus(batch, `${status.cached} cached · ${status.generated} generated · ${usage}`);
        });
        // A full cache hit skips expansion, including the internal results node.
        api.addEventListener("execution_cached", ({ detail }) => {
            for (const id of detail.nodes) {
                const batch = batchById(id);
                if (!batch) continue;
                const suffix = (batch.comfyClass === BATCH_API || batch.type === BATCH_API)
                    ? "0 tokens (API key)"
                    : "0.00 credits";
                showStatus(batch, `${batch.outputs.length} cached · 0 generated · ${suffix}`);
            }
        });
    },
    nodeCreated(node) {
        if (isBatchType(node.comfyClass)) setupBatch(node);
        if (isGuidanceNode(node)) setupGuidance(node);
        if (isScheduleType(node.comfyClass)) watchSchedule(node);
    },
});
