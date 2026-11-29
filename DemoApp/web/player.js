const root = new URL("./", document.baseURI);
const methods = new Set([
    "createBuffer", "createHeaps", "createReadback", "destroyBuffer", "writeBuffer",
    "readBuffer", "readMapped", "createPipeline", "createComputePipelines", "createRenderPipeline",
    "createAttachment", "createTexture", "uploadTexture", "retireTextures", "record", "forget",
    "submit", "replay", "finish",
]);
let executorPromise;
let cachePromise;

function executor() {
    const { executor } = document.querySelector("[data-executor]").dataset;
    executorPromise ??= import(new URL(executor, root).href);
    return executorPromise;
}

async function loadAsset(path, signal) {
    signal.throwIfAborted();
    const url = new URL(path, root);
    // Content-addressed files can remain cached across page deployments.
    cachePromise ??= globalThis.caches?.open(new URL("store/", root).href).catch(() => null);
    const cache = await cachePromise;
    const cached = await cache?.match(url).catch(() => null);
    if (cached) return cached;
    const response = await fetch(url, { signal, cache: "force-cache" });
    if (!response.ok) throw new Error(`${path} failed to load (HTTP ${response.status})`);
    if (cache) void cache.put(url, response.clone()).catch(() => {});
    return response;
}

function imageFit(bitmap, width, height) {
    const scale = Math.min(width / bitmap.width, height / bitmap.height);
    const w = scale * bitmap.width, h = scale * bitmap.height;
    return [(width - w) / 2, (height - h) / 2, w, h];
}

function imageBytes(bitmap, { width, height, channels, xfirst }) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    // Fit the input into the demo's fixed tensor shape without stretching it.
    context.drawImage(bitmap, ...imageFit(bitmap, width, height));
    const rgba = context.getImageData(0, 0, width, height).data;
    const data = new Float32Array(width * height * channels);
    for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++) {
            const src = 4 * (y * width + x);
            const dst = channels * (xfirst ? y * width + x : x * height + y);
            for (let c = 0; c < channels; c++) data[dst + c] = rgba[src + c] / 255;
        }
    }
    return new Uint8Array(data.buffer);
}

async function materialize(value, signal, bitmap) {
    if (Array.isArray(value)) return Promise.all(value.map(item => materialize(item, signal, bitmap)));
    if (value === null || typeof value !== "object") return value;
    if (value.file && value.encoding) {
        if (value.prompt) return value;
        if (value.input && bitmap) return imageBytes(bitmap, value.input);
        let response = await loadAsset(value.file, signal);
        if (value.gzip) response = new Response(response.body.pipeThrough(new DecompressionStream("gzip")));
        return value.encoding === "wgsl" ? response.text() : new Uint8Array(await response.arrayBuffer());
    }
    return Object.fromEntries(await Promise.all(Object.entries(value).map(async ([key, item]) =>
        [key, await materialize(item, signal, bitmap)])));
}

function float16(bits) {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >> 10) & 31;
    const fraction = bits & 1023;
    if (exponent === 0) return sign * fraction * 2 ** -24;
    if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
    return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function floatValues(bytes, bytesPerChannel) {
    return bytesPerChannel === 2
        ? Float32Array.from(new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2), float16)
        : new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function paint(canvas, bytes, { width, height, channels, bytes_per_channel, xfirst, display }, bitmap) {
    const length = width * height * channels;
    if (bytes?.byteLength !== length * bytes_per_channel) throw new Error("Unexpected output image size");
    const surface = display ? document.createElement("canvas") : canvas;
    surface.width = width;
    surface.height = height;
    const values = floatValues(bytes, bytes_per_channel);
    const context = surface.getContext("2d");
    const image = context.createImageData(width, height);
    let lo = Infinity, hi = -Infinity;
    if (channels === 1) {
        for (const value of values) {
            if (Number.isFinite(value)) {
                lo = Math.min(lo, value);
                hi = Math.max(hi, value);
            }
        }
    }
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const src = channels * (xfirst ? y * width + x : x * height + y);
            const dst = 4 * (y * width + x);
            if (channels === 1) {
                const gray = 255 * (values[src] - lo) / Math.max(1e-7, hi - lo);
                for (let c = 0; c < 3; c++) image.data[dst + c] = gray;
            } else {
                for (let c = 0; c < 3; c++) image.data[dst + c] = 255 * values[src + c];
            }
            image.data[dst + 3] = channels === 4 ? 255 * values[src + 3] : 255;
        }
    }
    context.putImageData(image, 0, 0);
    if (display) {
        const [w, h] = display;
        const [x, y, dw, dh] = bitmap ? imageFit(bitmap, w, h) : [0, 0, w, h];
        canvas.width = Math.max(1, Math.round(dw));
        canvas.height = Math.max(1, Math.round(dh));
        canvas.getContext("2d").drawImage(surface, x * width / w, y * height / h,
            dw * width / w, dh * height / h, 0, 0, canvas.width, canvas.height);
    }
    canvas.hidden = false;
}

function choosePoint(poster, signal) {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
        function clear() {
            poster.removeEventListener("click", click);
            signal.removeEventListener("abort", abort);
            poster.classList.remove("point-select");
        }
        function abort() {
            clear();
            reject(signal.reason);
        }
        function click(event) {
            const rect = poster.getBoundingClientRect();
            const [x, y, w, h] = imageFit(
                { width: poster.naturalWidth, height: poster.naturalHeight }, rect.width, rect.height);
            const u = (event.clientX - rect.left - x) / w, v = (event.clientY - rect.top - y) / h;
            if (u < 0 || v < 0 || u > 1 || v > 1) return;
            clear();
            resolve([u, v]);
        }
        poster.classList.add("point-select");
        poster.addEventListener("click", click);
        signal.addEventListener("abort", abort, { once: true });
    });
}

function maskPrompt(point, bitmap, {res, points, width, height}) {
    const [x, y, w, h] = bitmap ? imageFit(bitmap, width, height) : [0, 0, width, height];
    const coordinates = new Float32Array(2 * points);
    coordinates[0] = res * (x + point[0] * w) / width;
    coordinates[1] = res * (y + point[1] * h) / height;
    const labels = new Int32Array(points).fill(-1);
    labels[0] = 1;
    return { coordinates: new Uint8Array(coordinates.buffer), labels: new Uint8Array(labels.buffer) };
}

function paintMask(canvas, poster, values, shape, selection, point, bounds) {
    const { width, height } = shape;
    const mask = document.createElement("canvas");
    mask.width = width;
    mask.height = height;
    const raw = mask.getContext("2d");
    const image = raw.createImageData(width, height);
    const offset = width * height * selection;
    const tint = [95, 232, 172, 130];
    for (let i = 0; i < width * height; i++) {
        if (values[offset + i] <= 0) continue;
        image.data.set(tint, 4 * i);
    }
    raw.putImageData(image, 0, 0);
    const scale = Math.min(1, 640 / Math.max(poster.naturalWidth, poster.naturalHeight));
    canvas.width = Math.max(1, Math.round(poster.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(poster.naturalHeight * scale));
    const context = canvas.getContext("2d");
    const [x, y, w, h] = bounds;
    context.drawImage(mask, x * width, y * height, w * width, h * height, 0, 0, canvas.width, canvas.height);
    context.beginPath();
    context.arc(point[0] * canvas.width, point[1] * canvas.height, 5, 0, 2 * Math.PI);
    context.fillStyle = "#fff";
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = "#10271e";
    context.stroke();
    canvas.hidden = false;
}

function loadSteps(steps, signal, bitmap, repeatFrom, repeatTo) {
    const pending = new Map();
    let next = 0;
    return async index => {
        // Read ahead while keeping uploads and GPU commands in capture order.
        while (next < Math.min(steps.length, index + 8)) {
            const step = steps[next];
            if (!["frame", "repeat", "prompt", "scores", "masks"].includes(step.name)) {
                pending.set(next, materialize(step.args, signal, bitmap).then(
                    args => ({ args }), error => ({ error })));
            }
            next++;
        }
        const { args, error } = await pending.get(index);
        if (index < repeatFrom || index >= repeatTo) pending.delete(index);
        if (error) throw error;
        return args;
    };
}

let active;
const yieldToPage = () => new Promise(resolve => setTimeout(resolve, 0));

class WebGPUDeviceLost extends Error {}

async function runDemo(card, stopSignal, retry = false) {
    const status = card.querySelector("[role=status]");
    const canvas = card.querySelector("canvas");
    const poster = card.querySelector("img");
    const compare = card.querySelector("[data-compare]");
    const masks = card.querySelector("[data-mask]");
    const file = card.querySelector("input[type=file]")?.files[0];
    const lost = new AbortController();
    const signal = AbortSignal.any([stopSignal, lost.signal]);
    let bitmap, webgpu, id, unwatchDevice;
    let phase = "opening the device";
    const release = () => {
        if (id === undefined) return;
        const closing = id;
        id = undefined;
        unwatchDevice?.();
        webgpu.close(closing, !signal.aborted);
    };
    stopSignal.addEventListener("abort", release, { once: true });
    try {
        status.textContent = retry ? "WebGPU device lost. Restarting…" : "Loading WebGPU…";
        const response = await fetch(new URL(card.dataset.manifest, root), { signal, cache: "no-cache" });
        if (!response.ok) throw new Error(`Demo download failed (HTTP ${response.status})`);
        const capture = await response.json();
        if (capture.version !== 1) throw new Error("Unsupported demo export version");
        if (file) bitmap = await createImageBitmap(file);
        webgpu = await executor();
        signal.throwIfAborted();
        const required = capture.features;
        const info = await webgpu.open(undefined, required, 1, true);
        id = info.id;
        unwatchDevice = webgpu.watchDeviceLoss(id, details => {
            const message = details.message ? ` ${details.message}` : "";
            lost.abort(new WebGPUDeviceLost(`WebGPU device lost during ${phase}.${message}`));
        });
        signal.throwIfAborted();
        const missing = required.filter(feature => !info.features.includes(feature));
        if (missing.length) throw new Error(`GPU features required by this demo: ${missing.join(", ")}`);
        status.textContent = "Loading shaders and model data…";
        const repeatTo = capture.steps.findIndex(step => step.name === "repeat");
        const repeatFrom = capture.steps[repeatTo]?.args.start ?? 0;
        const loadStep = loadSteps(capture.steps, signal, bitmap, repeatFrom, repeatTo);
        let lastRead, lastSamples, sampleOffset = 0;
        let point, prompt, maskBounds, scores;
        let queued = 0;
        if (masks) {
            await poster.decode();
            masks.parentElement.hidden = true;
            canvas.hidden = true;
        }
        for (let index = 0; index < capture.steps.length; index++) {
            signal.throwIfAborted();
            const step = capture.steps[index];
            if (step.name === "prompt") {
                phase = "waiting for a click";
                status.textContent = "Click the image to select an object.";
                point = await choosePoint(poster, signal);
                prompt = maskPrompt(point, bitmap, step.args);
                const { width, height } = step.args;
                const [x, y, w, h] = bitmap ? imageFit(bitmap, width, height) : [0, 0, width, height];
                maskBounds = [x / width, y / height, w / width, h / height];
                status.textContent = "Finding masks…";
                continue;
            }
            if (step.name === "scores") {
                scores = floatValues(lastRead, step.args.bytes_per_channel);
                continue;
            }
            if (step.name === "masks") {
                const values = floatValues(lastRead, step.args.bytes_per_channel);
                const selectedPoint = point, selectedBounds = maskBounds;
                const draw = () => paintMask(canvas, poster, values, step.args, Number(masks.value), selectedPoint, selectedBounds);
                const candidates = scores.subarray(0, step.args.count);
                masks.value = String(candidates.indexOf(Math.max(...candidates)));
                masks.onchange = draw;
                masks.disabled = false;
                masks.parentElement.hidden = false;
                draw();
                await yieldToPage();
                continue;
            }
            if (step.name === "repeat") {
                if (repeatFrom < 0 || repeatFrom >= index) throw new Error("Invalid capture loop");
                sampleOffset += step.args.samples;
                index = repeatFrom - 1;
                continue;
            }
            if (step.name === "frame") {
                paint(canvas, lastRead, step.args, bitmap);
                poster.hidden = true;
                if (compare) {
                    compare.hidden = false;
                    compare.textContent = "Show input";
                }
                lastSamples = step.args.samples == null ? lastSamples : step.args.samples + sampleOffset;
                status.textContent = lastSamples === undefined ? "Running…" : `${lastSamples} samples per pixel`;
                await yieldToPage();
                continue;
            }
            if (!methods.has(step.name)) throw new Error(`Unsupported GPU command ${step.name}`);
            let args = await loadStep(index);
            if (step.name === "submit" && prompt) {
                const [commands, ...rest] = args;
                args = [commands.map(command => command.data?.prompt
                    ? {...command, data: prompt[command.data.prompt]} : command), ...rest];
            }
            signal.throwIfAborted();
            phase = step.name;
            const result = await webgpu[step.name](id, ...args);
            signal.throwIfAborted();
            if (step.name === "readBuffer" || step.name === "readMapped") {
                if (result.word) throw new Error("A GPU kernel reported an error");
                lastRead = result.bytes ?? result;
            }
            if (step.name === "finish" && result) throw new Error("A GPU kernel reported an error");
            if (["finish", "readBuffer", "readMapped"].includes(step.name)) queued = 0;
            if (["submit", "replay"].includes(step.name) && ++queued === 8) {
                // GPU work and staging allocations can accumulate while the host
                // replays commands much faster than a small GPU can finish them.
                if (await webgpu.finish(id)) throw new Error("A GPU kernel reported an error");
                queued = 0;
            }
            if (step.name === "createPipeline" || step.name === "createComputePipelines" || step.name === "createRenderPipeline") {
                for (const reply of Array.isArray(result) ? result : [result]) {
                    if (!reply.ok) throw new Error(reply.messages?.map(m => m.message).join("\n") || "Could not build a WebGPU pipeline");
                }
            }
            if (index % 16 === 15) await yieldToPage();
        }
        signal.throwIfAborted();
        phase = "finishing GPU work";
        if (await webgpu.finish(id)) throw new Error("A GPU kernel reported an error");
        signal.throwIfAborted();
        status.textContent = lastSamples === undefined ? "Complete" : `Complete · ${lastSamples} samples per pixel`;
    } catch (error) {
        // Some implementations reject the readback just before resolving
        // device.lost. Let the loss notification supply its own message.
        if (error.name === "AbortError" && !signal.aborted) await yieldToPage();
        signal.throwIfAborted();
        if (/\bdevice\]? (?:is |was )?lost\b|instance dropped error in getCompilationInfo/i.test(error.message)) {
            lost.abort(new WebGPUDeviceLost(`WebGPU device lost during ${phase}. ${error.message}`));
            signal.throwIfAborted();
        }
        throw error;
    } finally {
        stopSignal.removeEventListener("abort", release);
        bitmap?.close();
        release();
    }
}

for (const card of document.querySelectorAll("[data-manifest]")) {
    const start = card.querySelector("[data-start]");
    const stop = card.querySelector("[data-stop]");
    const status = card.querySelector("[role=status]");
    const poster = card.querySelector("img");
    const canvas = card.querySelector("canvas");
    const compare = card.querySelector("[data-compare]");
    const masks = card.querySelector("[data-mask]");
    const upload = card.querySelector("input[type=file]");
    if (upload) {
        const original = poster.src;
        let local;
        upload.addEventListener("change", () => {
            if (local) URL.revokeObjectURL(local);
            local = upload.files[0] ? URL.createObjectURL(upload.files[0]) : undefined;
            poster.src = local ?? original;
            poster.hidden = false;
            canvas.hidden = true;
            if (compare) compare.hidden = true;
            if (masks) {
                masks.onchange = null;
                masks.parentElement.hidden = true;
            }
        });
    }
    compare?.addEventListener("click", () => {
        poster.hidden = !poster.hidden;
        canvas.hidden = !poster.hidden;
        compare.textContent = poster.hidden ? "Show input" : "Show result";
    });
    if (!navigator.gpu) {
        start.disabled = true;
        status.textContent = "WebGPU is unavailable in this browser.";
        continue;
    }
    start.addEventListener("click", async () => {
        if (active) return;
        const controller = new AbortController();
        active = controller;
        for (const button of document.querySelectorAll("[data-start]")) button.disabled = true;
        if (upload) upload.disabled = true;
        stop.disabled = false;
        try {
            try {
                await runDemo(card, controller.signal);
            } catch (error) {
                if (!(error instanceof WebGPUDeviceLost) || controller.signal.aborted) throw error;
                await runDemo(card, controller.signal, true);
            }
        } catch (error) {
            status.textContent = controller.signal.aborted ? "Stopped" : error.message;
        } finally {
            active = undefined;
            if (upload) upload.disabled = false;
            stop.disabled = true;
            for (const button of document.querySelectorAll("[data-start]")) button.disabled = false;
        }
    });
    stop.addEventListener("click", () => {
        stop.disabled = true;
        status.textContent = "Stopping…";
        active?.abort();
    });
}

addEventListener("pagehide", () => active?.abort());
