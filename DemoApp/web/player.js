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
    executorPromise ??= import(new URL("mantle-executor.js", root).href);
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

function imageBytes(bitmap, { width, height, channels, xfirst }) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    // Fit the input into the demo's fixed tensor shape without stretching it.
    const scale = Math.min(width / bitmap.width, height / bitmap.height);
    const w = scale * bitmap.width, h = scale * bitmap.height;
    context.drawImage(bitmap, (width - w) / 2, (height - h) / 2, w, h);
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

function paint(canvas, bytes, { width, height, channels, bytes_per_channel, xfirst }) {
    const length = width * height * channels;
    if (bytes?.byteLength !== length * bytes_per_channel) throw new Error("Unexpected output image size");
    canvas.width = width;
    canvas.height = height;
    const values = bytes_per_channel === 2
        ? Float32Array.from(new Uint16Array(bytes.buffer, bytes.byteOffset, length), float16)
        : new Float32Array(bytes.buffer, bytes.byteOffset, length);
    const context = canvas.getContext("2d");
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
    canvas.hidden = false;
}

function loadSteps(steps, signal, bitmap) {
    const pending = new Map();
    let next = 0;
    return async index => {
        // Read ahead while keeping uploads and GPU commands in capture order.
        while (next < Math.min(steps.length, index + 8)) {
            const step = steps[next];
            if (step.name !== "frame") {
                pending.set(next, materialize(step.args, signal, bitmap).then(
                    args => ({ args }), error => ({ error })));
            }
            next++;
        }
        const { args, error } = await pending.get(index);
        pending.delete(index);
        if (error) throw error;
        return args;
    };
}

let active;
const yieldToPage = () => new Promise(resolve => setTimeout(resolve, 0));

async function runDemo(card, signal) {
    const status = card.querySelector("[role=status]");
    const canvas = card.querySelector("canvas");
    const poster = card.querySelector("img");
    const file = card.querySelector("input[type=file]")?.files[0];
    let bitmap, webgpu, id;
    const release = () => {
        if (id === undefined) return;
        webgpu.close(id, !signal.aborted);
        id = undefined;
    };
    signal.addEventListener("abort", release, { once: true });
    try {
        status.textContent = "Loading WebGPU…";
        const response = await fetch(new URL(card.dataset.manifest, root), { signal });
        if (!response.ok) throw new Error(`Demo download failed (HTTP ${response.status})`);
        const capture = await response.json();
        if (capture.version !== 1) throw new Error("Unsupported demo export version");
        if (file) bitmap = await createImageBitmap(file);
        webgpu = await executor();
        signal.throwIfAborted();
        const required = capture.features;
        const info = await webgpu.open("high-performance", required, 1);
        id = info.id;
        const missing = required.filter(feature => !info.features.includes(feature));
        if (missing.length) throw new Error(`GPU features required by this demo: ${missing.join(", ")}`);
        status.textContent = "Loading shaders and model data…";
        const loadStep = loadSteps(capture.steps, signal, bitmap);
        let lastRead, lastSamples;
        for (const [index, step] of capture.steps.entries()) {
            signal.throwIfAborted();
            if (step.name === "frame") {
                paint(canvas, lastRead, step.args);
                poster.hidden = true;
                lastSamples = step.args.samples ?? lastSamples;
                status.textContent = lastSamples === undefined ? "Running…" : `${lastSamples} samples per pixel`;
                await yieldToPage();
                continue;
            }
            if (!methods.has(step.name)) throw new Error(`Unsupported GPU command ${step.name}`);
            const args = await loadStep(index);
            signal.throwIfAborted();
            const result = await webgpu[step.name](id, ...args);
            signal.throwIfAborted();
            if (step.name === "readBuffer" || step.name === "readMapped") {
                if (result.word) throw new Error("A GPU kernel reported an error");
                lastRead = result.bytes ?? result;
            }
            if (step.name === "finish" && result) throw new Error("A GPU kernel reported an error");
            if (step.name === "createPipeline" || step.name === "createComputePipelines" || step.name === "createRenderPipeline") {
                for (const reply of Array.isArray(result) ? result : [result]) {
                    if (!reply.ok) throw new Error(reply.messages?.map(m => m.message).join("\n") || "Could not build a WebGPU pipeline");
                }
            }
            if (index % 16 === 15) await yieldToPage();
        }
        signal.throwIfAborted();
        if (await webgpu.finish(id)) throw new Error("A GPU kernel reported an error");
        signal.throwIfAborted();
        status.textContent = lastSamples === undefined ? "Complete" : `Complete · ${lastSamples} samples per pixel`;
    } finally {
        signal.removeEventListener("abort", release);
        bitmap?.close();
        release();
    }
}

for (const card of document.querySelectorAll("[data-manifest]")) {
    const start = card.querySelector("[data-start]");
    const stop = card.querySelector("[data-stop]");
    const status = card.querySelector("[role=status]");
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
        stop.disabled = false;
        try {
            await runDemo(card, controller.signal);
        } catch (error) {
            status.textContent = controller.signal.aborted ? "Stopped" : error.message;
        } finally {
            active = undefined;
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
