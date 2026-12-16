import { app } from "../../scripts/app.js";

const FLF_SCHEDULE = "H3ExperimentsFLFContinuationSchedule";
const VIDEO_FLOW_SCHEDULE = "H3ExperimentsVideoFlowSchedule";
const isVideoFlowNode = node => node?.comfyClass === VIDEO_FLOW_SCHEDULE || node?.type === VIDEO_FLOW_SCHEDULE;
const promptName = /^(image_count\.prompt_\d+|loop_prompt)$/;

function snapLength(value, fallback = 56) {
    const n = Number(value);
    const base = Number.isFinite(n) ? n : fallback;
    return Math.min(3600, 5 + 17 * Math.max(0, Math.floor((base - 5) / 17 + 0.5)));
}

function widgetNames(count, videoFlow = false) {
    const names = ["width", "height", "length", "image_count",
        ...Array.from({ length: count - 1 }, (_, i) => `image_count.prompt_${i + 1}`),
        "image_count.reanchor_junction", "shared_prompt", "shared_prompt_text", "loop_all", "loop_prompt",
        "shared_audio_prompt", "trigger_word", "custom_lengths", "custom_lengths_json"];
    if (videoFlow) names.push("missing_audio");
    return names;
}

function rememberPrompts(node) {
    const saved = node.properties.h3_flf_prompts ??= {};
    for (const widget of node.widgets.filter(widget => promptName.test(widget.name))) {
        saved[widget.name] = widget.value;
    }
}

function hydrateLengths(node) {
    const raw = node.widgets.find(widget => widget.name === "custom_lengths_json")?.value;
    if (!raw || typeof raw !== "string" || !raw.trim()) return;
    try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            const saved = node.properties.h3_flf_lengths ??= {};
            for (const [key, value] of Object.entries(parsed)) {
                saved[key] = snapLength(value);
            }
        }
    } catch {
        // Ignore malformed legacy string; rebuildSections will rewrite valid JSON.
    }
}

function syncCustomLengthsJson(node) {
    const jsonWidget = node.widgets.find(widget => widget.name === "custom_lengths_json");
    if (!jsonWidget) return;
    const count = Number(node.widgets.find(widget => widget.name === "image_count")?.value ?? 2);
    const useLoop = node.widgets.find(widget => widget.name === "loop_all")?.value === true;
    const defaultLen = snapLength(node.widgets.find(widget => widget.name === "length")?.value ?? 56);
    const saved = node.properties.h3_flf_lengths ??= {};
    const payload = {};
    for (let index = 1; index < count; index++) {
        const key = String(index);
        payload[key] = Object.hasOwn(saved, key) ? snapLength(saved[key], defaultLen) : defaultLen;
    }
    if (useLoop) {
        payload.loop = Object.hasOwn(saved, "loop") ? snapLength(saved.loop, defaultLen) : defaultLen;
    }
    jsonWidget.value = JSON.stringify(payload);
}

function getTransitionLengthWidget(node, key, label, initialValue) {
    const cache = node.h3FLFLengthWidgets ??= {};
    let lengthWidget = cache[key];
    if (!lengthWidget) {
        const name = `h3_flf_length_${key}`;
        const onChange = value => {
            const snapped = snapLength(value);
            lengthWidget.value = snapped;
            (node.properties.h3_flf_lengths ??= {})[key] = snapped;
            syncCustomLengthsJson(node);
            node.setDirtyCanvas(true, true);
        };
        const options = { min: 5, max: 3600, step: 170, step2: 17, precision: 0, serialize: false };
        if (typeof node.addWidget === "function") {
            lengthWidget = node.addWidget("number", name, initialValue, onChange, options);
            const idx = node.widgets.indexOf(lengthWidget);
            if (idx >= 0) node.widgets.splice(idx, 1);
            const stepTo = (next, opts) => {
                if (opts && typeof lengthWidget.setValue === "function") lengthWidget.setValue(next, opts);
                else onChange(next);
            };
            lengthWidget.incrementValue = opts => stepTo(snapLength(lengthWidget.value + 17), opts);
            lengthWidget.decrementValue = opts => stepTo(snapLength(lengthWidget.value - 17), opts);
            const click = lengthWidget.onClick;
            if (typeof click === "function") {
                lengthWidget.onClick = function (opts) {
                    const x = opts.e.canvasX - node.pos[0];
                    const dir = x < 40 ? -1 : x > (this.width || node.size[0]) - 40 ? 1 : 0;
                    if (dir) stepTo(snapLength(this.value + dir * 17), opts);
                    else click.call(this, opts);
                };
            }
        } else {
            lengthWidget = {
                type: "number", name, label, value: initialValue, options,
                callback: onChange,
                setValue(next) { onChange(next); },
            };
        }
        lengthWidget.serialize = false;
        lengthWidget.h3FLFLengthWidget = true;
        cache[key] = lengthWidget;
    }
    lengthWidget.label = label;
    lengthWidget.value = initialValue;
    lengthWidget.hidden = false;
    return lengthWidget;
}

function rebuildSections(node) {
    node.widgets = node.widgets.filter(widget => widget.type !== "h3_flf_header" && !widget.h3FLFLengthWidget);
    const globalLength = node.widgets.find(widget => widget.name === "length");
    const shared = node.widgets.find(widget => widget.name === "shared_prompt");
    const sharedText = node.widgets.find(widget => widget.name === "shared_prompt_text");
    const triggerWord = node.widgets.find(widget => widget.name === "trigger_word");
    const sharedAudio = node.widgets.find(widget => widget.name === "shared_audio_prompt");
    const loop = node.widgets.find(widget => widget.name === "loop_all");
    const customLengths = node.widgets.find(widget => widget.name === "custom_lengths");
    const customLengthsJson = node.widgets.find(widget => widget.name === "custom_lengths_json");
    const missingAudio = node.widgets.find(widget => widget.name === "missing_audio");
    const videoFlow = isVideoFlowNode(node);
    const useLoop = loop?.value === true;
    const useShared = shared?.value === true;
    const useCustomLengths = customLengths?.value === true;
    if (globalLength) {
        globalLength.hidden = useCustomLengths;
    }
    if (customLengthsJson) {
        customLengthsJson.hidden = true;
    }
    if (sharedText) {
        sharedText.hidden = !useShared;
        sharedText.computeLayoutSize = () => ({ minHeight: 140, maxHeight: 200 });
    }
    if (triggerWord) {
        triggerWord.hidden = false;
    }
    if (sharedAudio) {
        sharedAudio.hidden = false;
        sharedAudio.computeLayoutSize = () => ({ minHeight: 72, maxHeight: 110 });
    }
    const reanchor = node.widgets.find(widget => widget.name === "image_count.reanchor_junction");
    if (reanchor) {
        if (Object.hasOwn(node.properties, "h3_flf_reanchor_junction")) {
            reanchor.value = node.properties.h3_flf_reanchor_junction;
        } else node.properties.h3_flf_reanchor_junction = reanchor.value;
        if (!reanchor.h3FLFCallback) {
            const callback = reanchor.callback;
            reanchor.callback = function (value) {
                node.properties.h3_flf_reanchor_junction = value;
                return callback?.apply(this, arguments);
            };
            reanchor.h3FLFCallback = true;
        }
    }
    const saved = node.properties.h3_flf_prompts ??= {};
    const savedLengths = node.properties.h3_flf_lengths ??= {};
    const defaultLen = snapLength(globalLength?.value ?? 56);
    const count = Number(node.widgets.find(widget => widget.name === "image_count").value);
    const controls = [reanchor, shared, loop, customLengths, customLengthsJson, missingAudio, triggerWord, sharedText, sharedAudio].filter(Boolean);
    const prompts = node.widgets.filter(widget => promptName.test(widget.name));
    node.widgets = node.widgets.filter(widget => !controls.includes(widget) && !prompts.includes(widget));
    node.widgets.push(...controls);
    for (let index = 1; index <= count; index++) {
        const prompt = prompts.find(widget => widget.name === (index === count ? "loop_prompt" : `image_count.prompt_${index}`));
        if (prompt) {
            if (Object.hasOwn(saved, prompt.name)) prompt.value = saved[prompt.name];
            if (!prompt.h3FLFCallback) {
                const callback = prompt.callback;
                prompt.callback = function (value) {
                    node.properties.h3_flf_prompts[prompt.name] = value;
                    return callback?.apply(this, arguments);
                };
                prompt.h3FLFCallback = true;
            }
            if (!prompt.h3FLFSerialize) {
                prompt.serializeValue = () => {
                    const slot = node.inputs?.find(input => input.name === prompt.name);
                    return slot?.link != null ? "" : prompt.value;
                };
                prompt.h3FLFSerialize = true;
            }
            prompt.hidden = useShared || (index === count && !useLoop);
            prompt.computeLayoutSize = () => ({ minHeight: 140, maxHeight: 200 });
        }
        const header = {
            type: "h3_flf_header", name: `h3_flf_image_${index}`, index,
            serialize: false, options: { serialize: false },
            computeSize: width => [width, videoFlow ? 76 : 55],
            draw(ctx, _node, width, y) {
                ctx.save();
                ctx.strokeStyle = "#5e777f";
                ctx.beginPath(); ctx.moveTo(12, y + 3); ctx.lineTo(width - 12, y + 3); ctx.stroke();
                ctx.fillStyle = "#d3e7ec";
                ctx.font = "bold 13px sans-serif";
                const next = index < count ? index + 1 : 1;
                const heading = videoFlow
                    ? (index < count || useLoop
                        ? `CLIP ${index}  /  ${useShared ? "Shared bridge to" : "Bridge to"} clip ${next}`
                        : `CLIP ${index}  /  Final clip`)
                    : (index < count || useLoop
                        ? `IMAGE ${index}  /  ${useShared ? "Shared motion to" : "Motion to"} image ${next}`
                        : `IMAGE ${index}  /  Final endpoint`);
                ctx.fillText(heading, 14, y + 21);
                ctx.restore();
            },
        };
        node.widgets.push(header);
        if (useCustomLengths && (index < count || useLoop)) {
            const key = index === count ? "loop" : String(index);
            const val = Object.hasOwn(savedLengths, key) ? snapLength(savedLengths[key], defaultLen) : defaultLen;
            const label = index === count ? `Loop length (${count} → 1)` : `Length (${index} → ${index + 1})`;
            node.widgets.push(getTransitionLengthWidget(node, key, label, val));
        }
        if (prompt) node.widgets.push(prompt);
    }
    if (useCustomLengths) syncCustomLengthsJson(node);
    node.widgets_start_y = videoFlow ? 100 : 80;
    node.setSize([Math.max(520, node.size[0]), node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "H3Experiments.FLFChain",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (![FLF_SCHEDULE, VIDEO_FLOW_SCHEDULE].includes(nodeData.name)) return;
        const videoFlow = nodeData.name === VIDEO_FLOW_SCHEDULE;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const count = this.widgets.find(widget => widget.name === "image_count");
            const callback = count.callback;
            count.callback = (...args) => {
                const reanchor = this.properties.h3_flf_reanchor_junction;
                const result = callback?.apply(count, args);
                queueMicrotask(() => {
                    this.properties.h3_flf_reanchor_junction = reanchor;
                    rebuildSections(this);
                });
                return result;
            };
            for (const control of this.widgets.filter(widget => ["shared_prompt", "loop_all", "custom_lengths"].includes(widget.name))) {
                const callback = control.callback;
                control.callback = (...args) => {
                    rememberPrompts(this);
                    const result = callback?.apply(control, args);
                    rebuildSections(this);
                    return result;
                };
            }
            rebuildSections(this);
            return result;
        };
        const restore = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            // DynamicCombo restores positional values in schema order, not visual order.
            const names = widgetNames(Number(this.widgets.find(widget => widget.name === "image_count").value), videoFlow);
            this.widgets = names.map(name => this.widgets.find(widget => widget.name === name)).filter(Boolean);
            return restore.call(this, info);
        };
        const serialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            serialize?.apply(this, arguments);
            if (this.widgets.find(widget => widget.name === "custom_lengths")?.value === true) {
                syncCustomLengthsJson(this);
            }
            const count = Number(this.widgets.find(widget => widget.name === "image_count").value);
            info.widgets_values = widgetNames(count, videoFlow)
                .map(name => this.widgets.find(widget => widget.name === name))
                .filter(Boolean)
                .map(widget => widget.value);
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configure?.apply(this, arguments);
            rememberPrompts(this);
            hydrateLengths(this);
            const reanchor = this.widgets.find(widget => widget.name === "image_count.reanchor_junction");
            if (reanchor) this.properties.h3_flf_reanchor_junction = reanchor.value;
            queueMicrotask(() => rebuildSections(this));
            return result;
        };
        const arrange = nodeType.prototype.arrange;
        nodeType.prototype.arrange = function () {
            arrange.apply(this, arguments);
            let changed = false;
            for (const header of this.widgets.filter(widget => widget.type === "h3_flf_header")) {
                const input = this.inputs.find(slot => slot.name === `image_count.images.image_${header.index}`);
                if (input) {
                    const y = header.y + 38;
                    if (input.pos?.[0] !== 10 || input.pos?.[1] !== y) {
                        input.pos = [10, y];
                        changed = true;
                    }
                    input.label = videoFlow ? `Clip ${header.index} (video / image)` : `Image ${header.index}`;
                }
                if (videoFlow) {
                    const audioInput = this.inputs.find(slot => slot.name === `image_count.audio_${header.index}`);
                    if (audioInput) {
                        const ay = header.y + 58;
                        if (audioInput.pos?.[0] !== 10 || audioInput.pos?.[1] !== ay) {
                            audioInput.pos = [10, ay];
                            changed = true;
                        }
                        audioInput.label = `Audio ${header.index} (optional)`;
                    }
                }
            }
            if (changed) arrange.apply(this, arguments);
        };
    },
});
