const root = new URL(document.querySelector("[data-executor]")?.dataset.assetRoot ?? "./", document.baseURI);
const methods = new Set([
    "createBuffer", "createHeaps", "createReadback", "destroyBuffer", "writeBuffer",
    "readBuffer", "readMapped", "createPipeline", "createComputePipelines", "createRenderPipeline",
    "bindComputePipelines",
    "createAttachment", "createTexture", "uploadTexture", "retireTextures", "record", "forget",
    "submit", "replay", "runGraph", "finish",
]);
const submissionMethods = new Set(["submit", "replay", "runGraph"]);
let executorPromise;
let cachePromise;
const archivesByRun = new WeakMap();
const pipelineMethods = new Set(["createPipeline", "createComputePipelines", "createRenderPipeline"]);
const retryableStatuses = new Set([429, 500, 502, 503, 504]);

function executor() {
    const { executor } = document.querySelector("[data-executor]").dataset;
    executorPromise ??= import(new URL(executor, document.baseURI).href);
    return executorPromise;
}

async function fetchDemoFile(url, options) {
    const { signal } = options;
    let response = await fetch(url, options);
    for (const backoff of [500, 1000, 2000]) {
        if (!retryableStatuses.has(response.status)) break;
        const retryAfter = response.headers.get("Retry-After");
        const retryDelay = retryAfter === null ? 0 : /^\d+$/.test(retryAfter)
            ? Number(retryAfter) * 1000 : Date.parse(retryAfter) - Date.now();
        if (retryDelay > 30000) break;
        await response.body?.cancel();
        signal.throwIfAborted();
        await new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                signal.removeEventListener("abort", abort);
                resolve();
            }, Math.max(backoff, retryDelay || 0));
            function abort() {
                clearTimeout(timer);
                reject(signal.reason);
            }
            signal.addEventListener("abort", abort, { once: true });
        });
        // Ignore a transient response that the browser may have cached.
        const cache = options.cache === "no-store" ? "no-store" : "reload";
        response = await fetch(url, { ...options, cache });
    }
    return response;
}

async function tarMember(file, archive) {
    const decoder = new TextDecoder();
    const field = bytes => decoder.decode(bytes).replace(/\0.*$/s, "").trim();
    for (let offset = 0; offset + 512 <= file.size;) {
        const header = new Uint8Array(await file.slice(offset, offset + 512).arrayBuffer());
        const name = field(header.subarray(0, 100));
        if (!name) break;
        const size = field(header.subarray(124, 136));
        if (!/^[0-7]+$/.test(size)) break;
        const length = Number.parseInt(size, 8);
        const start = offset + 512;
        if (!Number.isSafeInteger(length) || start + length > file.size) break;
        if (name.replace(/^\.\//, "") === archive.member &&
            length === archive.member_size && [0, 48].includes(header[156])) {
            return { file, start, length };
        }
        offset = start + Math.ceil(length / 512) * 512;
    }
    return null;
}

async function openWeightArchive(url, archive, signal) {
    if (!navigator.storage?.getDirectory || typeof globalThis.FileSystemFileHandle?.prototype.createWritable !== "function") {
        throw new Error("This browser cannot store the FLUX model. Open the demo in a browser with local file storage.");
    }
    const directory = await navigator.storage.getDirectory();
    const name = archive.sha256 + ".tar";
    const open = async () => {
        signal.throwIfAborted();
        const entry = await directory.getFileHandle(name, { create: true });
        const cached = await tarMember(await entry.getFile(), archive);
        if (cached) return cached;

        const response = await fetchDemoFile(new URL(url, root), { signal, cache: "no-store" });
        if (!response.ok || !response.body) {
            await response.body?.cancel();
            throw new Error(`Model archive download failed (HTTP ${response.status})`);
        }
        try {
            const writable = await entry.createWritable();
            await response.body.pipeThrough(new DecompressionStream("gzip")).pipeTo(writable, { signal });
        } catch (error) {
            if (!response.body.locked) await response.body.cancel().catch(() => {});
            if (error.name === "QuotaExceededError") {
                throw new Error("The browser needs more free storage for the FLUX weights (about 7.6 GB).");
            }
            throw error;
        }
        const part = await tarMember(await entry.getFile(), archive);
        if (!part) throw new Error(`The model archive is missing ${archive.member}.`);
        return part;
    };
    return navigator.locks ? navigator.locks.request(name, { signal }, open) : open();
}

async function weightBytes({ url, start, size, archive }, signal) {
    if (archive) {
        // Share each decompression within a run. Aborting a write leaves the previous file intact.
        if (!archivesByRun.has(signal)) archivesByRun.set(signal, new Map());
        const pending = archivesByRun.get(signal);
        if (!pending.has(url)) pending.set(url, openWeightArchive(url, archive, signal));
        const part = await pending.get(url);
        signal.throwIfAborted();
        if (start + size > part.length) throw new Error("Invalid model weight offset");
        return part.file.slice(part.start + start, part.start + start + size).arrayBuffer();
    }
    const last = start + size - 1;
    const response = await fetchDemoFile(new URL(url, root), {
        signal, cache: "no-store", headers: { Range: `bytes=${start}-${last}` },
    });
    if (response.status !== 206 || !response.headers.get("Content-Range")?.startsWith(`bytes ${start}-${last}/`)) {
        await response.body?.cancel();
        throw new Error(`Model weight download failed (HTTP ${response.status})`);
    }
    return response.arrayBuffer();
}

async function loadAsset({ file, range }, signal) {
    signal.throwIfAborted();
    const url = new URL(file, root);
    // Content-addressed files can remain cached across page deployments.
    cachePromise ??= globalThis.caches?.open(new URL("store/", root).href).catch(() => null);
    const cache = range?.archive ? null : await cachePromise;
    const cached = await cache?.match(url).catch(() => null);
    if (cached) return cached;
    if (range) {
        const bytes = await weightBytes(range, signal);
        const digest = await crypto.subtle.digest("SHA-256", bytes);
        const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
        if (bytes.byteLength !== range.size || file !== `store/${hex}.bin`) throw new Error("Model weight checksum mismatch");
        const asset = new Response(bytes);
        if (cache) await cache.put(url, asset.clone()).catch(() => {});
        return asset;
    }
    const response = await fetchDemoFile(url, { signal, cache: "force-cache" });
    if (!response.ok) throw new Error(`${file} failed to load (HTTP ${response.status})`);
    if (cache) void cache.put(url, response.clone()).catch(() => {});
    return response;
}

function imageFit(bitmap, width, height) {
    const scale = Math.min(width / bitmap.width, height / bitmap.height);
    const w = scale * bitmap.width, h = scale * bitmap.height;
    return [(width - w) / 2, (height - h) / 2, w, h];
}

function imageBytes(bitmap, { width, height, channels, xfirst }, inputRect) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(bitmap, ...inputRect(bitmap, width, height));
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

async function materialize(value, signal, bitmap, inputRect, onAsset) {
    if (Array.isArray(value)) return Promise.all(value.map(item => materialize(item, signal, bitmap, inputRect, onAsset)));
    if (value === null || typeof value !== "object") return value;
    if (value.file && value.encoding) {
        if (value.prompt) return value;
        if (value.input && bitmap) return imageBytes(bitmap, value.input, inputRect);
        // Captures use the SHA-256 of zero bytes for empty argument uploads.
        if (value.encoding === "bin" &&
            value.file === "store/e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.bin") {
            return new Uint8Array();
        }
        onAsset(value.range ? "weights" : "assets");
        let response = await loadAsset(value, signal);
        if (value.gzip) response = new Response(response.body.pipeThrough(new DecompressionStream("gzip")));
        return value.encoding === "wgsl" || value.encoding === "json"
            ? response.text() : new Uint8Array(await response.arrayBuffer());
    }
    return Object.fromEntries(await Promise.all(Object.entries(value).map(async ([key, item]) =>
        [key, await materialize(item, signal, bitmap, inputRect, onAsset)])));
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

function choosePoints(card, points, limit, signal) {
    signal.throwIfAborted();
    const poster = card.querySelector("img");
    const controls = card.querySelector("[data-points]");
    const exclude = controls.querySelector("[data-negative-point]");
    const undo = controls.querySelector("[data-undo-point]");
    const reset = controls.querySelector("[data-clear-points]");
    const masks = card.querySelector("[data-mask]");
    return new Promise((resolve, reject) => {
        function clear() {
            poster.removeEventListener("click", click);
            undo.removeEventListener("click", removePoint);
            reset.removeEventListener("click", resetPoints);
            signal.removeEventListener("abort", abort);
            poster.classList.remove("point-select");
            undo.disabled = reset.disabled = true;
        }
        function abort() {
            clear();
            reject(signal.reason);
        }
        function submit() {
            if (!points.length) {
                card.querySelector("canvas").hidden = true;
                masks.parentElement.hidden = true;
                masks.onchange = null;
                undo.disabled = reset.disabled = true;
                showStatus(card, "Click the image to select an object.");
                return;
            }
            clear();
            resolve(points.slice());
        }
        function removePoint() {
            points.pop();
            submit();
        }
        function resetPoints() {
            points.length = 0;
            submit();
        }
        function click(event) {
            const rect = poster.getBoundingClientRect();
            const [x, y, w, h] = imageFit(
                { width: poster.naturalWidth, height: poster.naturalHeight }, rect.width, rect.height);
            const u = (event.clientX - rect.left - x) / w, v = (event.clientY - rect.top - y) / h;
            if (u < 0 || v < 0 || u > 1 || v > 1) return;
            if (limit === 1) points.length = 0;
            if (points.length === limit) {
                showStatus(card, `Up to ${limit} points. Undo or clear a point to add another.`);
                return;
            }
            points.push({ u, v, label: limit > 1 && (exclude.checked || event.shiftKey) ? 0 : 1 });
            submit();
        }
        controls.hidden = limit === 1;
        undo.disabled = reset.disabled = !points.length;
        poster.classList.add("point-select");
        poster.addEventListener("click", click);
        undo.addEventListener("click", removePoint);
        reset.addEventListener("click", resetPoints);
        signal.addEventListener("abort", abort, { once: true });
    });
}

function maskPrompt(points, res, count) {
    const coordinates = new Float32Array(2 * count);
    const labels = new Int32Array(count).fill(-1);
    points.forEach(({ u, v, label }, index) => {
        coordinates[2 * index] = res * u;
        coordinates[2 * index + 1] = res * v;
        labels[index] = label;
    });
    return { coordinates: new Uint8Array(coordinates.buffer), labels: new Uint8Array(labels.buffer) };
}

function paintMask(canvas, poster, values, shape, selection, points) {
    const { width, height } = shape;
    const scale = Math.min(1, 640 / Math.max(poster.naturalWidth, poster.naturalHeight));
    canvas.width = Math.max(1, Math.round(poster.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(poster.naturalHeight * scale));
    const context = canvas.getContext("2d");
    const image = context.createImageData(canvas.width, canvas.height);
    const offset = width * height * selection;
    const tint = [95, 232, 172, 130];
    // Match SAM 2 postprocessing: bilinear interpolation of logits at pixel
    // centers (align_corners=false), followed by the zero threshold.
    const position = (i, size, display) => Math.max(0, Math.min(size - 1, (i + 0.5) * size / display - 0.5));
    const columns = Array.from({ length: canvas.width }, (_, x) => {
        const u = position(x, width, canvas.width), left = Math.floor(u);
        return [left, Math.min(left + 1, width - 1), u - left];
    });
    for (let y = 0; y < canvas.height; y++) {
        const v = position(y, height, canvas.height), row = Math.floor(v);
        const top = offset + row * width;
        const bottom = offset + Math.min(row + 1, height - 1) * width;
        const dy = v - row;
        for (let x = 0; x < canvas.width; x++) {
            const [left, right, dx] = columns[x];
            const a = values[top + left] * (1 - dx) + values[top + right] * dx;
            const b = values[bottom + left] * (1 - dx) + values[bottom + right] * dx;
            if (a * (1 - dy) + b * dy > 0) image.data.set(tint, 4 * (y * canvas.width + x));
        }
    }
    context.putImageData(image, 0, 0);
    context.lineWidth = 2;
    context.strokeStyle = "#10271e";
    for (const { u, v, label } of points) {
        context.beginPath();
        context.arc(u * canvas.width, v * canvas.height, 5, 0, 2 * Math.PI);
        context.fillStyle = label ? "#fff" : "#ff9e96";
        context.fill();
        context.stroke();
    }
    canvas.hidden = false;
}

function loadSteps(steps, signal, bitmap, repeatFrom, repeatTo, inputRect, setupEnd) {
    const pending = new Map();
    let next = 0;
    return async (index, onDownload) => {
        // Read ahead while keeping uploads and GPU commands in capture order.
        // Defer scene and weight downloads until the compiler check finishes.
        const available = index < setupEnd ? setupEnd : steps.length;
        while (next < Math.min(available, index + 8)) {
            const step = steps[next];
            if (methods.has(step.name)) {
                const entry = { asset: null, ready: false };
                entry.result = materialize(step.args, signal, bitmap, inputRect, kind => {
                    if (entry.asset !== "weights") entry.asset = kind;
                }).then(args => ({ args }), error => ({ error })).then(result => {
                    entry.ready = true;
                    return result;
                });
                pending.set(next, entry);
            }
            next++;
        }
        const entry = pending.get(index);
        if (entry.asset && !entry.ready) onDownload?.(entry.asset);
        const { args, error } = await entry.result;
        if (index < repeatFrom || index >= repeatTo) pending.delete(index);
        if (error) throw error;
        return args;
    };
}

let active;
let running;
let hikariRuntime;
let handoff = Promise.resolve();
const pageOptions = document.querySelector("[data-executor]").dataset;
const features = (pageOptions.features ?? "").split(" ").filter(Boolean);
const compilerChecks = JSON.parse(pageOptions.compilerChecks ?? "{}");
const yieldToPage = () => new Promise(resolve => setTimeout(resolve, 0));

class WebGPUDeviceLost extends Error {}

// GPU promises cannot be cancelled by WebGPU. Stop waiting on them when the
// run ends, while still observing their eventual result.
function waitForGPU(result, signal, abandoned) {
    if (!result?.then) return result;
    let abort;
    return new Promise((resolve, reject) => {
        abort = () => {
            abandoned?.();
            reject(signal.reason);
        };
        result.then(resolve, reject);
        signal.addEventListener("abort", abort, { once: true });
        if (signal.aborted) abort();
    }).finally(() => signal.removeEventListener("abort", abort));
}

function showStatus(card, message, busy = false) {
    const status = card.querySelector("[role=status]");
    if (status.textContent !== message) status.textContent = message;
    card.querySelector(".spinner").hidden = !busy;
}

function studioCamera(card, { eye, target, fov, min_eye_radius = 0, camera_exclusion_box }, signal) {
    const surface = card.querySelector(".image");
    const reset = card.querySelector("[data-camera-reset]");
    const pointers = new Map();
    const dx = eye[0] - target[0], dy = eye[1] - target[1], dz = eye[2] - target[2];
    const initial = { target, distance: Math.hypot(dx, dy, dz),
        yaw: Math.atan2(dx, -dy), pitch: Math.atan2(dz, Math.hypot(dx, dy)) };
    let pose = initial;
    let revision = 0, changedAt = -Infinity;
    const listen = (node, name, callback, options) =>
        node.addEventListener(name, callback, { ...options, signal });
    const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
    const halfFov = Math.tan(fov * Math.PI / 360);
    const basis = ({ yaw, pitch }) => {
        const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
        return [[cy, sy, 0], [-sy * sp, cy * sp, cp], [sy * cp, -cy * cp, sp]];
    };
    function setPose(next) {
        pose = next;
        revision++;
        changedAt = performance.now();
    }
    function move(x, y, pan, zoom = 1) {
        const height = surface.clientHeight;
        const distance = clamp(pose.distance * zoom, Math.max(1, min_eye_radius), 60);
        const yaw = pose.yaw - (pan ? 0 : 2 * Math.PI * x / height);
        const pitch = clamp(pose.pitch + (pan ? 0 : Math.PI * y / height), -1.48, 1.48);
        let center = pose.target;
        if (pan && (x || y)) {
            const [right, up] = basis(pose);
            const scale = 2 * pose.distance * halfFov / height;
            center = center.map((v, i) => v + scale * (y * up[i] - x * right[i]));
        }
        if (center === pose.target && distance === pose.distance && yaw === pose.yaw && pitch === pose.pitch) return;
        const next = { target: center, yaw, pitch, distance };
        // The capture starts rays outside the volume and records that medium.
        if (min_eye_radius > 0 || camera_exclusion_box) {
            const back = basis(next)[2];
            const position = center.map((v, i) => v + distance * back[i]);
            if (Math.hypot(...position) < min_eye_radius) return;
            if (camera_exclusion_box) {
                const [lo, hi] = camera_exclusion_box;
                if (position.every((v, i) => lo[i] <= v && v <= hi[i])) return;
            }
        }
        setPose(next);
    }
    const resetPose = () => { if (pose !== initial) setPose(initial); };
    listen(reset, "click", resetPose);
    listen(surface, "dblclick", resetPose);
    listen(surface, "contextmenu", e => e.preventDefault());
    listen(surface, "wheel", e => {
        e.preventDefault();
        const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? surface.clientHeight : 1;
        move(0, 0, false, Math.exp(e.deltaY * scale * 0.0015));
    }, { passive: false });
    listen(surface, "pointerdown", e => {
        if (e.button !== 0 && e.button !== 2) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.button === 2 });
        surface.setPointerCapture(e.pointerId);
        surface.classList.add("camera-dragging");
    });
    listen(surface, "pointermove", e => {
        const before = pointers.get(e.pointerId);
        if (!before) return;
        const current = { ...before, x: e.clientX, y: e.clientY };
        pointers.set(e.pointerId, current);
        const x = current.x - before.x, y = current.y - before.y;
        if (pointers.size > 1 && e.pointerType === "touch") {
            const [, other] = [...pointers].find(([id]) => id !== e.pointerId);
            const separation = p => Math.max(1, Math.hypot(p.x - other.x, p.y - other.y));
            move(x / 2, y / 2, true, separation(before) / separation(current));
        } else {
            move(x, y, before.pan || e.shiftKey);
        }
    });
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
        listen(surface, name, e => {
            pointers.delete(e.pointerId);
            if (!pointers.size) surface.classList.remove("camera-dragging");
        });
    }
    surface.classList.add("camera-active");
    reset.disabled = false;
    signal.addEventListener("abort", () => {
        surface.classList.remove("camera-active", "camera-dragging");
        reset.disabled = true;
        for (const id of pointers.keys()) {
            if (surface.hasPointerCapture(id)) surface.releasePointerCapture(id);
        }
        pointers.clear();
    }, { once: true });

    return {
        get revision() { return revision; },
        get settled() { return performance.now() - changedAt >= 160; },
        write(bytes, matrices) {
            if (pose === initial) return bytes;
            const [right, up, back] = basis(pose);
            const position = pose.target.map((v, i) => v + pose.distance * back[i]);
            const negativeDot = axis => -axis.reduce((sum, v, i) => sum + v * position[i], 0);
            const data = bytes.slice();
            // Hikari stores camera-to-world and its inverse in column-major order.
            new Float32Array(data.buffer, matrices.world, 16).set([
                ...right, 0, ...up, 0, ...back, 0, ...position, 1,
            ]);
            new Float32Array(data.buffer, matrices.view, 16).set([
                right[0], up[0], back[0], 0, right[1], up[1], back[1], 0,
                right[2], up[2], back[2], 0, negativeDot(right), negativeDot(up), negativeDot(back), 1,
            ]);
            return data;
        },
    };
}

function hikariDenoiseInterval(config, steps) {
    let tiles = config.denoise_tiles;
    if (tiles === undefined) {
        // Older exports omit the tile count. Each HDR input pass starts a tile.
        const recordings = new Map(steps.filter(step => step.name === "record").map(step => step.args));
        tiles = 0;
        for (const step of steps.slice(config.denoise, config.last)) {
            const ids = step.name === "runGraph" ? step.args[0].batches.flat() :
                step.name === "replay" ? step.args[0] : [];
            for (const id of ids) {
                for (const command of recordings.get(id) ?? []) {
                    if (command.name === "OIDN hdr input") tiles++;
                }
            }
        }
    }
    return tiles === 1 ? 1 : 10;
}

async function runHikari(card, camera, config, steps, loadStep, execute, signal) {
    const canvas = card.querySelector("canvas");
    const poster = card.querySelector("img");
    const { reset, sample, guides, preview, denoise, last, motion } = config;
    const play = async (first, end, revision, samples, moving = false) => {
        // A short preview can finish while the pointer is still moving.
        // Full-resolution work belongs to one camera revision only.
        const current = () => !signal.aborted && (moving || camera.revision === revision);
        let bytes;
        for (let index = first; index < end; index++) {
            signal.throwIfAborted();
            if (!current()) return false;
            const step = steps[index];
            if (step.name === "frame") {
                paint(canvas, bytes, step.args);
                poster.hidden = true;
                showStatus(card, moving ? "Camera preview" : `${samples} samples per pixel`);
                continue;
            }
            let args = await loadStep(index);
            if (!current()) return false;
            const view = moving ? motion : config;
            if (index === view.reset) {
                const [[upload], ...rest] = args;
                args = [[{ ...upload, data: camera.write(upload.data, view.matrices) }], ...rest];
            }
            bytes = await execute(step, args, current) ?? bytes;
        }
        return current();
    };
    let samples = config.initial_samples ?? 0;
    let revision = samples ? 0 : -1;
    let previewRevision = 0;
    const firstDenoise = config.first_denoise_samples ?? 4;
    const denoiseEvery = hikariDenoiseInterval(config, steps);
    let nextDenoise = samples ? samples + denoiseEvery : firstDenoise;
    while (true) {
        signal.throwIfAborted();
        const target = camera.revision;
        if (motion && revision !== target && target > 0) {
            if (previewRevision !== target) {
                previewRevision = target;
                await play(motion.reset, motion.last, target, 1, true);
                await yieldToPage();
                continue;
            }
            if (!camera.settled) {
                await yieldToPage();
                continue;
            }
        }
        if (revision !== target) {
            if (target > 0 && !motion) showStatus(card, "Moving camera…");
            samples = 0;
            nextDenoise = firstDenoise;
            if (!await play(reset, sample, target)) continue;
            revision = target;
        }
        if (samples < nextDenoise) {
            if (!await play(sample, guides, revision)) continue;
            samples++;
            if (samples === 1 && revision > 0) {
                await play(preview, denoise, revision, samples);
            }
        } else if (camera.settled) {
            if (nextDenoise === firstDenoise && !await play(guides, preview, revision)) continue;
            if (!await play(denoise, last, revision, samples)) continue;
            nextDenoise += denoiseEvery;
        }
        // Let pointer events replace the view between samples, including when
        // the queue is waiting for the camera to settle before denoising.
        await yieldToPage();
    }
}

function appendAnswerInline(parent, text) {
    const inline = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
    let start = 0;
    for (const match of text.matchAll(inline)) {
        parent.append(text.slice(start, match.index));
        const element = document.createElement(match[1] ? "code" : match[2] ? "strong" : match[3] ? "em" : "a");
        element.textContent = match[1] ?? match[2] ?? match[3] ?? match[4];
        if (match[5]) element.href = match[5];
        parent.append(element);
        start = match.index + match[0].length;
    }
    parent.append(text.slice(start));
}

function renderTextAnswer(output, text) {
    const fragment = document.createDocumentFragment();
    const lines = text.split(/\r?\n/);
    const listItem = /^\s*(?:(\d+)\. |[-+*] )(.*)$/;
    for (let i = 0; i < lines.length;) {
        const line = lines[i++];
        if (!line.trim()) continue;
        if (line.startsWith("```")) {
            const body = [];
            while (i < lines.length && !lines[i].startsWith("```")) body.push(lines[i++]);
            if (i < lines.length) i++;
            const pre = document.createElement("pre");
            const code = document.createElement("code");
            pre.dataset.language = line.slice(3).trim().toLowerCase();
            code.textContent = body.join("\n");
            pre.append(code);
            fragment.append(pre);
            continue;
        }
        const heading = /^(#{1,6})\s+(.+)$/.exec(line);
        if (heading) {
            const element = document.createElement("h" + Math.min(heading[1].length + 2, 6));
            appendAnswerInline(element, heading[2]);
            fragment.append(element);
            continue;
        }
        const item = listItem.exec(line);
        if (item) {
            const ordered = item[1] !== undefined;
            const list = document.createElement(ordered ? "ol" : "ul");
            if (ordered) list.start = Number(item[1]);
            let entry = item;
            while (entry && (entry[1] !== undefined) === ordered) {
                const element = document.createElement("li");
                appendAnswerInline(element, entry[2]);
                list.append(element);
                entry = listItem.exec(lines[i] ?? "");
                if (entry && (entry[1] !== undefined) === ordered) i++;
            }
            fragment.append(list);
            continue;
        }
        const paragraph = document.createElement("p");
        appendAnswerInline(paragraph, line);
        while (i < lines.length && lines[i].trim() && !/^(?:```|#{1,6}\s)/.test(lines[i]) &&
                !listItem.test(lines[i])) {
            paragraph.append("\n");
            appendAnswerInline(paragraph, lines[i++]);
        }
        fragment.append(paragraph);
    }
    output.replaceChildren(fragment);
}

function showDocumentationSources(card, sources) {
    const container = card.querySelector("[data-docs-sources]");
    if (!container) return;
    container.replaceChildren();
    if (!sources.length) return;
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Documentation excerpts";
    const list = document.createElement("ol");
    for (const { path, heading, text, url } of sources) {
        const item = document.createElement("li");
        const link = document.createElement("a");
        const destination = new URL(url, root);
        if (destination.protocol === "https:" || destination.protocol === "http:") link.href = destination.href;
        link.textContent = heading ? path + " · " + heading : path;
        const passage = document.createElement("p");
        passage.textContent = text;
        item.append(link, passage);
        list.append(item);
    }
    details.append(summary, list);
    container.append(details);
}

async function runText(card, config, prompt, steps, loadStep, execute, signal) {
    const output = card.querySelector("[data-text-output]");
    const decoder = new TextDecoder();
    const { tokenizer, ids } = prompt;
    const prefixTokens = config.prefix_tokens ?? 0;
    let position = prefixTokens;
    const stepTokens = async (plan, tokens, readResult) => {
        let bytes;
        for (let index = plan.start; index < plan.last; index++) {
            signal.throwIfAborted();
            const step = steps[index];
            if (!readResult && step.name === "readBuffer") continue;
            let args = await loadStep(index);
            if (index === plan.start || index === plan.position) {
                const [[upload], ...rest] = args;
                const values = index === plan.start ? tokens : [position];
                const padded = index === plan.start && plan.padded;
                const data = new Uint8Array(4 * (padded ? plan.tokens + 1 : values.length));
                const view = new DataView(data.buffer);
                values.forEach((value, i) => view.setInt32(4 * i, value, true));
                if (padded) view.setInt32(4 * plan.tokens, values.length, true);
                args = [[{ ...upload, data }], ...rest];
            }
            bytes = await execute(step, args) ?? bytes;
        }
        position += tokens.length;
        if (bytes) return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getInt32(0, true);
    };
    output.textContent = "";
    output.hidden = false;
    showDocumentationSources(card, []);
    showStatus(card, "Reading prompt…", true);
    let token;
    for (let i = 0; i < ids.length;) {
        const remaining = ids.length - i;
        const covering = remaining > 16 ?
            config.prefill?.findLast(plan => plan.padded && plan.tokens >= remaining) : undefined;
        const plan = covering ?? config.prefill?.find(plan => plan.tokens <= remaining) ?? config;
        const end = i + Math.min(plan.tokens ?? 1, remaining);
        token = await stepTokens(plan, ids.slice(i, end), end === ids.length);
        i = end;
        await yieldToPage();
    }
    const limit = Math.min(prefixTokens ? 256 : 128, config.context - prefixTokens - ids.length);
    showStatus(card, "Generating…", true);
    for (let count = 0; count < limit && token !== config.eos && !tokenizer.stop.has(token); count++) {
        output.textContent += decoder.decode(tokenizer.bytes(token), { stream: true });
        if (count + 1 < limit) token = await stepTokens(config, [token], true);
        await yieldToPage();
    }
    renderTextAnswer(output, output.textContent + decoder.decode());
    showDocumentationSources(card, prompt.sources ?? []);
    showStatus(card, "Complete");
}

function waitForPrompt(card, signal, readPrompt) {
    signal.throwIfAborted();
    const button = card.querySelector("[data-generate]");
    const input = card.querySelector("[data-text-prompt]");
    button.hidden = false;
    button.disabled = false;
    input.disabled = false;
    let cleanup;
    return new Promise((resolve, reject) => {
        const stopped = () => reject(signal.reason);
        const generate = () => {
            try {
                const prompt = readPrompt();
                showStatus(card, "Reading prompt…", true);
                resolve(prompt);
            } catch (error) {
                showStatus(card, error.message);
            }
        };
        button.addEventListener("click", generate, { signal });
        signal.addEventListener("abort", stopped, { once: true });
        // A ready prompt gets a new listener on each generation.
        cleanup = () => {
            button.removeEventListener("click", generate);
            signal.removeEventListener("abort", stopped);
        };
    }).finally(() => {
        cleanup();
        button.disabled = true;
        input.disabled = true;
    });
}

function readPromptText(card) {
    const text = card.querySelector("[data-text-prompt]").value.trim();
    if (!text) throw new Error("Enter a prompt.");
    return text;
}

class ResidentHeapError extends Error {}

function pipelineError(reply) {
    const message = reply.messages?.map(entry => entry.message).join("\n") ||
        reply.sourceError || "Could not build a WebGPU pipeline";
    // Older WebKit shader translators qualify the result of atomic compare
    // exchange with a thread address space that Metal rejects.
    if (message.includes("__atomic_compare_exchange_result") &&
        message.includes("field may not be qualified with an address space")) {
        console.warn("WebGPU pipeline compilation failed", message);
        return new Error("This browser’s WebGPU compiler rejected an atomic shader. Update the browser or open the demo in another WebGPU browser.");
    }
    return new Error(message);
}

async function loadCapture(manifest, signal, adapter) {
    async function read(name) {
        const response = await fetchDemoFile(new URL(name, root), { signal, cache: "no-cache" });
        if (!response.ok) throw new Error(`Demo download failed (HTTP ${response.status})`);
        const capture = await response.json();
        if (capture.version !== 1) throw new Error("Unsupported demo export version");
        return { capture, compilerCheck: compilerChecks[name] };
    }

    const result = await read(manifest);
    const { capture } = result;
    if (!capture.adapter_variants?.length) return result;
    if (adapter === undefined) adapter = await waitForGPU(navigator.gpu.requestAdapter(), signal);
    if (!adapter) return result;
    const alternate = capture.adapter_variants.find(({ subgroup, limits = {} }) =>
        (subgroup === undefined || adapter.info?.subgroupMaxSize === subgroup) &&
        Object.entries(limits).every(([name, value]) => adapter.limits[name] >= value));
    return alternate ? read(alternate.file) : result;
}

function collectGateKinds(value, kinds) {
    if (value === null || typeof value !== "object") return;
    if (value.gate !== undefined) kinds.add(value.counter === undefined ? "predicate" : "counted");
    for (const child of Object.values(value)) collectGateKinds(child, kinds);
}

function registerHikariPipelines(step, heaps, descriptors) {
    const requests = step.name === "createPipeline" ? [step.args] :
        step.args[0].map(([slot, , shader]) => [slot, shader, "main"]);
    return requests.map(([slot, shader, entry]) => {
        const key = JSON.stringify([heaps, entry, shader.file]);
        if (!descriptors.has(key)) descriptors.set(key, { key, heaps, entry, shader });
        return [slot, key];
    });
}

async function loadHikariRuntime(card, signal) {
    const manifests = [...new Set([card.dataset.manifest,
        ...Array.from(card.querySelectorAll("[data-hikari-scene] option"), option => option.value)])];
    const adapter = await waitForGPU(navigator.gpu.requestAdapter(), signal);
    const scenes = new Map(await Promise.all(manifests.map(async name =>
        [name, await loadCapture(name, signal, adapter)])));
    const descriptors = new Map();
    const limits = {};
    const requiredFeatures = new Set();
    let subgroup;
    const requireLimit = (name, value) => { limits[name] = Math.max(limits[name] ?? 0, value); };
    for (const [name, scene] of scenes) {
        const { capture, compilerCheck } = scene;
        const heap = capture.steps.find(step => step.name === "createHeaps");
        if (!heap) throw new Error("Missing heap layout for " + name);
        const [ids, size, gateShaders] = heap.args;
        const heaps = ids.length;
        requireLimit("maxBufferSize", size);
        requireLimit("maxStorageBufferBindingSize", size);
        for (const [limit, value] of Object.entries(capture.requirements?.limits ?? {})) {
            requireLimit(limit, value);
        }
        for (const feature of capture.features) requiredFeatures.add(feature);
        if (capture.requirements?.subgroup) {
            if (subgroup && subgroup !== capture.requirements.subgroup) {
                throw new Error("The Hikari scenes require different WebGPU subgroup sizes");
            }
            subgroup = capture.requirements.subgroup;
        }
        // Check a small shader before requesting the larger shader assets.
        if (compilerCheck) registerHikariPipelines(compilerCheck, heaps, descriptors);
        const kinds = new Set();
        collectGateKinds(capture.steps, kinds);
        requireLimit("maxStorageBuffersPerShaderStage", heaps + (kinds.has("counted") ? 2 : 1));
        const gates = {};
        for (const gate of kinds) {
            const shader = gateShaders?.[gate];
            const key = JSON.stringify([heaps, gate, shader?.file ?? null]);
            if (!descriptors.has(key)) descriptors.set(key, { key, heaps, entry: "main", shader, gate });
            gates[gate] = key;
        }
        capture.steps = capture.steps.map(step => {
            if (step === heap) return { ...step, args: [ids, size, null, gates] };
            if (step.name === "createPipeline" || step.name === "createComputePipelines") {
                return { name: "bindComputePipelines", args: [registerHikariPipelines(step, heaps, descriptors)] };
            }
            if (step.name === "createRenderPipeline") {
                throw new Error("Hikari's compute runtime does not include raster pipelines");
            }
            return step;
        });
        scene.compilerCheck = undefined;
    }
    return { scenes, descriptors: [...descriptors.values()],
             required: { limits, features: [...requiredFeatures], subgroup }, library: null };
}

async function runDemo(card, stopSignal, {
    manifest = card.dataset.manifest, notice = "Downloading demo…", resident = false, recovering = false,
} = {}) {
    const canvas = card.querySelector("canvas");
    const poster = card.querySelector("img");
    const compare = card.querySelector("[data-compare]");
    const masks = card.querySelector("[data-mask]");
    const file = card.querySelector("input[type=file]")?.files[0];
    const lost = new AbortController();
    const cleanup = new AbortController();
    const signal = AbortSignal.any([stopSignal, lost.signal, cleanup.signal]);
    let bitmap, webgpu, id, unwatchDevice;
    let phase = "opening the device";
    let queued = 0;
    let interruptedWork;
    const awaitGPU = operation => waitForGPU(operation, signal, () => { interruptedWork = operation; });
    try {
        showStatus(card, notice, true);
        const hikari = card.id === "hikari" ? (hikariRuntime ??= await loadHikariRuntime(card, signal)) : null;
        const scene = hikari ? hikari.scenes.get(manifest) : await loadCapture(manifest, signal);
        if (!scene) throw new Error("Missing scene in the prepared Hikari runtime: " + manifest);
        const { capture, compilerCheck } = scene;
        const textConfig = capture.steps.find(step => step.name === "text")?.args;
        const fluxConfig = capture.steps.find(step => step.name === "fluxConfig")?.args;
        let textPrompt, readTextPrompt;
        if (textConfig) {
            const { tokenizer: moduleURL, docsSearch, docsIndex } = document.querySelector("[data-executor]").dataset;
            const [{ qwenTokenizer }, json] = await Promise.all([
                import(new URL(moduleURL, document.baseURI).href),
                materialize(textConfig.tokenizer, signal, null, null, () => {})
            ]);
            const tokenizer = qwenTokenizer(JSON.parse(json));
            let search, packDocsPrompt;
            if (docsIndex) {
                showStatus(card, "Loading documentation…", true);
                const [docs, index] = await Promise.all([
                    import(new URL(docsSearch, root).href),
                    fetchDemoFile(new URL(docsIndex, root), { signal }),
                ]);
                if (!index.ok) throw new Error(`The documentation index failed to load (HTTP ${index.status}).`);
                search = docs.indexPassages((await index.json()).passages);
                packDocsPrompt = docs.packDocsPrompt;
            }
            readTextPrompt = () => {
                const question = readPromptText(card);
                if (search) {
                    const { ids, sources } = packDocsPrompt(question, search(question).slice(0, 10), tokenizer, {
                        budget: textConfig.context - 96, limit: 5,
                    });
                    if (!sources.length) {
                        throw new Error("No matching excerpt fits the context. Try a more specific Makie question.");
                    }
                    return { tokenizer, ids, sources };
                }
                const ids = tokenizer.prompt(question);
                if (ids.length + (textConfig.prefix_tokens ?? 0) >= textConfig.context) {
                    throw new Error("Shorten the prompt to fit the model’s context.");
                }
                return { tokenizer, ids };
            };
            textPrompt = readTextPrompt();
        }
        if (file) bitmap = await createImageBitmap(file);
        webgpu = await executor();
        signal.throwIfAborted();
        showStatus(card, "Opening WebGPU…", true);
        const { requirements } = capture;
        const heapIndex = capture.steps.findIndex(step => step.name === "createHeaps");
        const heaps = capture.steps[heapIndex]?.args;
        const limits = { ...requirements?.limits };
        if (heaps) {
            limits.maxBufferSize = limits.maxStorageBufferBindingSize = heaps[1];
            limits.maxStorageBuffersPerShaderStage = heaps[0].length + 1;
        }
        const opening = webgpu.open(undefined, features, 1, hikari ? true : capture.portable_compute ?? !requirements, hikari?.required ?? {
            features: capture.features, limits, subgroup: requirements?.subgroup,
        }).then(info => {
            if (signal.aborted) webgpu.close(info.id, false);
            else id = info.id;
            return info;
        });
        const info = await waitForGPU(opening, signal);
        unwatchDevice = webgpu.watchDeviceLoss(id, details => {
            const message = details.message ? ` ${details.message}` : "";
            lost.abort(new WebGPUDeviceLost(`WebGPU device lost during ${phase}.${message}`));
        });
        signal.throwIfAborted();
        if (requirements?.subgroup && info.subgroupSize !== requirements.subgroup) {
            throw new Error(`This model requires ${requirements.subgroup}-lane WebGPU subgroups.`);
        }
        if (hikari && !webgpu.reuseComputeLibrary(id, hikari.library)) {
            phase = "preparing Hikari shaders";
            let compiled = 0;
            const total = hikari.descriptors.length;
            showStatus(card, `Compiling Hikari shaders… 0/${total}`, true);
            const result = await awaitGPU(webgpu.prepareComputeLibrary(id, hikari.descriptors, async shader => {
                signal.throwIfAborted();
                const source = await materialize(shader, signal, null, null,
                    () => showStatus(card, `Loading Hikari shaders… ${compiled}/${total}`, true));
                signal.throwIfAborted();
                showStatus(card, `Compiling Hikari shaders… ${compiled}/${total}`, true);
                return source;
            }, count => { compiled = count; }));
            if (result.failure) throw pipelineError(result.failure);
            hikari.library = result.library;
            signal.throwIfAborted();
        }
        const repeatTo = capture.steps.findIndex(step => step.name === "repeat");
        const fluxStart = capture.steps.findIndex(step => step.name === "fluxNext") + 1;
        const fluxEnd = capture.steps.findLastIndex(step => step.name === "fluxNext");
        const maskStart = capture.steps.findIndex(step => step.name === "prompt");
        const maskEnd = capture.steps.findLastIndex(step => step.name === "masks") + 1;
        const cameraConfig = capture.steps.find(step => step.name === "camera")?.args;
        const repeatFrom = cameraConfig?.reset ?? textConfig?.start ??
            (maskStart >= 0 ? maskStart : fluxStart || (capture.steps[repeatTo]?.args.start ?? 0));
        // SAM 2's image predictor resizes to a square. Its normalized clicks
        // and mask output cover the entire source image, even for wide uploads.
        const inputRect = masks ? (_, width, height) => [0, 0, width, height] : imageFit;
        const loadStep = loadSteps(capture.steps, signal, bitmap, repeatFrom,
            cameraConfig?.motion?.last ?? cameraConfig?.last ?? textConfig?.prefill?.at(-1)?.last ?? textConfig?.last ??
                (maskEnd || (fluxStart ? fluxEnd : repeatTo)), inputRect, compilerCheck ? heapIndex + 1 : 0);
        const settingUp = cameraConfig ? "Setting up scene…" : "Setting up model…";
        const downloading = kind => showStatus(card,
            kind === "weights" ? "Loading model weights…" : "Loading shaders and data…", true);
        showStatus(card, settingUp, true);
        let lastRead, lastSamples, camera, sampleOffset = 0;
        let flux, fluxStatus, prepareFluxPrompt;
        let hasFrame = false;
        const points = [];
        let selectedPoints, prompt, scores;
        let promptIndex, promptLimit;
        const stillRunning = () => !signal.aborted;
        const replayWindow = cameraConfig && recovering ? 1 : cameraConfig?.motion ? 2 : 8;
        let preparedGraphs = new WeakMap();
        async function execute(step, args, shouldContinue) {
            if (!methods.has(step.name)) throw new Error(`Unsupported GPU command ${step.name}`);
            signal.throwIfAborted();
            phase = step.name;
            const submissions = submissionMethods.has(step.name);
            if (submissions) queued++;
            let operation;
            if (submissions && webgpu.prepareGraph) {
                let graph = preparedGraphs.get(args);
                if (!graph) {
                    const description = step.name === "runGraph" ? args[0] : webgpu.submissionGraph(step.name, args);
                    graph = webgpu.prepareGraph(id, description);
                    preparedGraphs.set(args, graph);
                }
                const options = cameraConfig ? {
                    batchesPerFence: replayWindow, shouldContinue: shouldContinue ?? stillRunning,
                    maxCommands: !recovering && camera?.settled ? 32 : 16,
                } : step.name === "submit" ? { maxCommands: Infinity } : undefined;
                operation = webgpu.callGraph(graph, [], options);
            } else {
                operation = webgpu[step.name](id, ...args);
                if (step.name === "record" || step.name === "forget") preparedGraphs = new WeakMap();
            }
            const result = await awaitGPU(operation);
            signal.throwIfAborted();
            if (["finish", "readBuffer", "readMapped"].includes(step.name)) queued = 0;
            if (submissions && queued === replayWindow) {
                // Bound GPU work and staging allocations on smaller devices.
                if (await awaitGPU(webgpu.finish(id))) throw new Error("A GPU kernel reported an error");
                queued = 0;
            }
            if (pipelineMethods.has(step.name)) {
                for (const reply of Array.isArray(result) ? result : [result]) {
                    if (!reply.ok) throw pipelineError(reply);
                }
            }
            if (step.name === "readBuffer" || step.name === "readMapped") {
                if (result.word) throw new Error("A GPU kernel reported an error");
                return result.bytes ?? result;
            }
            if (step.name === "finish" && result) throw new Error("A GPU kernel reported an error");
        }
        if (masks) {
            await poster.decode();
            masks.parentElement.hidden = true;
            canvas.hidden = true;
        }
        for (let index = 0; index < capture.steps.length; index++) {
            signal.throwIfAborted();
            const step = capture.steps[index];
            if (step.name === "fluxConfig") {
                const { tokenizer, fluxModule } = document.querySelector("[data-executor]").dataset;
                const load = value => materialize(value, signal, null, null, downloading);
                const [{ qwenTokenizer }, { fluxInputs }, json] = await Promise.all([
                    import(new URL(tokenizer, root).href), import(new URL(fluxModule, root).href),
                    load(fluxConfig.tokenizer),
                ]);
                const tokens = qwenTokenizer(JSON.parse(json));
                prepareFluxPrompt = text => fluxInputs(fluxConfig, text, tokens, load, float16);
                flux = await prepareFluxPrompt(readPromptText(card));
                continue;
            }
            if (step.name === "fluxNext") {
                showStatus(card, "Complete");
                const next = await waitForPrompt(card, signal, () => readPromptText(card));
                flux = await prepareFluxPrompt(next);
                fluxStatus = undefined;
                index = fluxStart - 1;
                continue;
            }
            if (step.name === "fluxStatus") {
                fluxStatus = step.args;
                showStatus(card, fluxStatus, true);
                continue;
            }
            if (step.name === "fluxOutput") {
                const pixels = flux.read(step.args, lastRead);
                if (pixels) {
                    const { size } = fluxConfig;
                    paint(canvas, pixels, { width: size, height: size, channels: 3, bytes_per_channel: 4, xfirst: true });
                    poster.hidden = true;
                    if (compare) {
                        compare.hidden = true;
                    }
                    hasFrame = true;
                }
                continue;
            }
            if (step.name === "camera") {
                if (!cameraConfig.initial_samples) showStatus(card, "Tracing first samples…", true);
                await runHikari(card, camera, cameraConfig, capture.steps, loadStep, execute, signal);
                return;
            }
            if (step.name === "text") {
                const reset = await Promise.all((textConfig.reset ?? []).map(async i => {
                    const command = capture.steps[i];
                    return [command, await materialize(command.args, signal, null, null, () => {})];
                }));
                for (;;) {
                    await runText(card, textConfig, textPrompt, capture.steps, loadStep, execute, signal);
                    if (!textConfig.reset) return;
                    textPrompt = await waitForPrompt(card, signal, readTextPrompt);
                    for (const [command, args] of reset) await execute(command, args);
                }
            }
            if (step.name === "prompt") {
                phase = "waiting for a click";
                promptIndex = index;
                const { res, points: count, variants } = step.args;
                promptLimit = variants ? count : 1;
                showStatus(card, points.length && promptLimit > 1
                    ? `${points.length} of ${promptLimit} points. Click to refine the mask.`
                    : "Click the image to select an object.");
                selectedPoints = await choosePoints(card, points, promptLimit, signal);
                prompt = maskPrompt(selectedPoints, res, variants ? selectedPoints.length : count);
                if (variants) index = variants[selectedPoints.length - 1] - 1;
                showStatus(card, "Finding masks…", true);
                continue;
            }
            if (step.name === "scores") {
                scores = floatValues(lastRead, step.args.bytes_per_channel);
                continue;
            }
            if (step.name === "masks") {
                const values = floatValues(lastRead, step.args.bytes_per_channel);
                const drawnPoints = selectedPoints;
                const draw = () => paintMask(canvas, poster, values, step.args, Number(masks.value), drawnPoints);
                const candidates = scores.subarray(0, step.args.count);
                masks.value = String(candidates.indexOf(Math.max(...candidates)));
                masks.onchange = draw;
                masks.disabled = false;
                masks.parentElement.hidden = false;
                draw();
                showStatus(card, "Mask ready");
                await yieldToPage();
                index = promptIndex - 1;
                continue;
            }
            if (step.name === "repeat") {
                if (repeatFrom < 0 || repeatFrom >= index) throw new Error("Invalid capture loop");
                sampleOffset += step.args.samples;
                index = repeatFrom - 1;
                continue;
            }
            if (step.name === "frame") {
                // A drag can arrive while the denoiser for the original view is compiling.
                if (camera?.revision) continue;
                paint(canvas, lastRead, step.args, bitmap);
                poster.hidden = true;
                hasFrame = true;
                if (cameraConfig) camera ??= studioCamera(card, cameraConfig, signal);
                if (compare) {
                    compare.hidden = false;
                    compare.textContent = "Show input";
                }
                lastSamples = step.args.samples == null ? lastSamples : step.args.samples + sampleOffset;
                showStatus(card, lastSamples === undefined ? "Running…" : `${lastSamples} samples per pixel`);
                await yieldToPage();
                continue;
            }
            if (!methods.has(step.name)) throw new Error(`Unsupported GPU command ${step.name}`);
            let args = await loadStep(index, downloading);
            if (pipelineMethods.has(step.name)) {
                showStatus(card, "Compiling shaders…", true);
            } else if (prompt) {
                showStatus(card, "Finding masks…", true);
            } else if (step.name === "readBuffer" && capture.steps[index + 1]?.name === "frame") {
                showStatus(card, cameraConfig ? "Tracing samples…" : "Running model…", true);
            } else if (!hasFrame) {
                showStatus(card, fluxStatus ?? settingUp, true);
            }
            if (step.name === "submit" && prompt) {
                const [commands, ...rest] = args;
                args = [commands.map(command => command.data?.prompt
                    ? {...command, data: prompt[command.data.prompt]} : command), ...rest];
            }
            if (step.name === "submit" && flux && args[0].some(command => command.data?.prompt)) {
                const [commands, ...rest] = args;
                args = [await Promise.all(commands.map(async command => command.data?.prompt
                    ? {...command, data: await flux.upload(command.data.prompt)} : command)), ...rest];
                if (fluxStatus) showStatus(card, fluxStatus, true);
            }
            lastRead = await execute(step, args) ?? lastRead;
            if (resident && step.name === "createHeaps") await awaitGPU(webgpu.finish(id));
            if (compilerCheck && index === heapIndex) {
                showStatus(card, "Checking WebGPU shaders…", true);
                const args = await materialize(compilerCheck.args, signal, null, null, () => {});
                await execute(compilerCheck, args);
            }
            if (index % 16 === 15) await yieldToPage();
        }
        signal.throwIfAborted();
        phase = "finishing GPU work";
        if (await awaitGPU(webgpu.finish(id))) throw new Error("A GPU kernel reported an error");
        queued = 0;
        signal.throwIfAborted();
        showStatus(card, lastSamples === undefined ? "Complete" : `Complete · ${lastSamples} samples per pixel`);
    } catch (error) {
        // Some implementations reject the readback just before resolving
        // device.lost. Let the loss notification supply its own message.
        if (error.name === "AbortError" && !signal.aborted) await yieldToPage();
        signal.throwIfAborted();
        if (/\bdevice\]? (?:is |was )?lost\b|VK_ERROR_DEVICE_LOST|instance dropped error in getCompilationInfo/i.test(error.message)) {
            lost.abort(new WebGPUDeviceLost(`WebGPU device lost during ${phase}. ${error.message}`));
            signal.throwIfAborted();
        }
        if (resident && phase === "createHeaps") throw new ResidentHeapError(error.message);
        throw error;
    } finally {
        cleanup.abort();
        bitmap?.close();
        if (id !== undefined) {
            // A stop can interrupt the wait while a readback or bounded batch
            // is still using the scene's buffers. Drain it before releasing them.
            if (!lost.signal.aborted) {
                try {
                    const drain = AbortSignal.any([lost.signal, AbortSignal.timeout(5000)]);
                    if (interruptedWork) await waitForGPU(interruptedWork, drain);
                    await waitForGPU(webgpu.finish(id), drain);
                } catch (error) {
                    lost.abort(error);
                    if (!stopSignal.aborted) console.error("WebGPU cleanup failed", error);
                }
            }
            unwatchDevice?.();
            webgpu.close(id, !lost.signal.aborted);
        }
    }
}

async function runSelectedDemo(card, signal) {
    if (card.id !== "hikari") hikariRuntime = undefined;
    let resident = card.dataset.residentManifest;
    let notice;
    let recovered = false;
    for (;;) {
        try {
            await runDemo(card, signal, {
                manifest: resident || card.dataset.manifest, resident: !!resident, notice, recovering: recovered,
            });
            if (card.id !== "flux-klein") return;
            await waitForPrompt(card, signal, () => readPromptText(card));
            notice = undefined;
        } catch (error) {
            signal.throwIfAborted();
            if (resident && (error instanceof WebGPUDeviceLost || error instanceof ResidentHeapError ||
                /out[ -]?of[ -]?memory|allocation failed|failed to allocate|could not allocate|unable to allocate|no webgpu adapter could run/i.test(error.message))) {
                resident = "";
                notice = "GPU memory is limited. Using staged FLUX…";
            } else if (error instanceof WebGPUDeviceLost && !recovered) {
                recovered = true;
                notice = "The GPU reset. Restarting the demo…";
            } else if (error instanceof WebGPUDeviceLost && card.id === "hikari") {
                console.error(error);
                throw new Error("The GPU reset again while rendering. Press Start to retry or choose another scene.");
            } else {
                throw error;
            }
        }
    }
}

const unavailableReason = globalThis.isSecureContext
    ? "This browser does not expose WebGPU. Check that the browser supports WebGPU and graphics acceleration is enabled."
    : "WebGPU requires a secure connection. Open this page over HTTPS.";
for (const card of document.querySelectorAll("[data-manifest]")) {
    const toggle = card.querySelector("[data-toggle]");
    const poster = card.querySelector("img");
    const canvas = card.querySelector("canvas");
    const compare = card.querySelector("[data-compare]");
    const masks = card.querySelector("[data-mask]");
    const upload = card.querySelector("input[type=file]");
    const textPrompt = card.querySelector("[data-text-prompt]");
    const scene = card.querySelector("[data-hikari-scene]");
    const picker = scene ?? card.querySelector("[data-text-model]");
    const source = card.querySelector("[data-model-source]");
    picker?.addEventListener("change", () => {
        const option = picker.selectedOptions[0];
        card.dataset.manifest = option.value;
        if (scene) {
            poster.src = option.dataset.poster;
            poster.alt = option.textContent + " preview";
            poster.hidden = false;
            canvas.hidden = true;
        } else {
            const output = card.querySelector("[data-text-output]");
            output.textContent = "";
            output.hidden = true;
            showDocumentationSources(card, []);
        }
        card.querySelector("p[data-detail]").textContent = option.dataset.detail;
        card.querySelector("p[data-resources]").textContent = option.dataset.resources;
        source.href = option.dataset.source ?? "";
        source.hidden = !option.dataset.source;
        showStatus(card, navigator.gpu ? "Ready" : unavailableReason);
    });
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
        toggle.disabled = true;
        showStatus(card, unavailableReason);
        continue;
    }
    function setRunning(value) {
        toggle.dataset.running = String(value);
        toggle.textContent = value ? "Stop" : toggle.dataset.startLabel ?? "Start";
        if (upload) upload.disabled = value;
        if (picker) picker.disabled = value;
        if (textPrompt) textPrompt.disabled = value;
        if (!value) {
            const generate = card.querySelector("[data-generate]");
            if (generate) generate.hidden = true;
        }
    }
    toggle.addEventListener("click", () => {
        if (active?.card === card) {
            showStatus(card, "Stopping…", true);
            active.controller.abort("Stopped");
            active = undefined;
            return;
        }
        active?.controller.abort(active === running ? "Paused" : "Stopped");
        const controller = new AbortController();
        const request = { card, controller };
        active = request;
        setRunning(true);
        if (running) showStatus(card, "Waiting for the previous demo…", true);
        handoff = handoff.then(async () => {
            try {
                controller.signal.throwIfAborted();
                running = request;
                await runSelectedDemo(card, controller.signal);
            } catch (error) {
                if (active?.card !== card || active === request) {
                    showStatus(card, controller.signal.aborted ? controller.signal.reason : error.message);
                }
            } finally {
                if (running === request) running = undefined;
                if (active === request) active = undefined;
                if (active?.card !== card) setRunning(false);
            }
        });
    });
}

addEventListener("pagehide", () => active?.controller.abort("Stopped"));
