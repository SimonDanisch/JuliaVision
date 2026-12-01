function halfReader(words) {
    return new Uint16Array(words.buffer, words.byteOffset, words.byteLength / 2);
}

function halfConverter() {
    const word = new Uint32Array(1);
    const float = new Float32Array(word.buffer);
    const half = value => {
        float[0] = value;
        const bits = word[0];
        const sign = (bits >>> 16) & 0x8000;
        const exponent = ((bits >>> 23) & 255) - 112;
        const mantissa = bits & 0x7fffff;
        if (exponent === 143 && mantissa) return sign | 0x7e00;
        if (exponent >= 31) return sign | 0x7c00;
        if (exponent < -10) return sign;
        if (exponent > 0) {
            return sign | ((exponent << 10) + ((mantissa + 0xfff + ((mantissa >>> 13) & 1)) >>> 13));
        }
        const shifted = mantissa | 0x800000;
        const shift = 14 - exponent;
        return sign | ((shifted + (1 << (shift - 1)) - 1 + ((shifted >>> shift) & 1)) >>> shift);
    };
    const fromBfloat = bits => {
        word[0] = bits << 16;
        return half(float[0]);
    };
    return { half, fromBfloat };
}

export async function fluxInputs(config, prompt, tokenizer, load, readHalf) {
    const { text_tokens, hidden, pad_token, embedding, rows_per_block, vocab,
        schedule, size, channels, mean, std } = config;
    const ids = tokenizer.prompt(prompt).slice(0, text_tokens);
    if (ids.some(id => !Number.isInteger(id) || id < 0 || id >= vocab)) {
        throw new Error("The FLUX tokenizer returned an invalid token.");
    }
    const mask = new Uint16Array(text_tokens * text_tokens).fill(0xfc00);
    for (let q = 0; q < text_tokens; q++) {
        mask.fill(0, q * text_tokens, q * text_tokens + Math.min(q + 1, ids.length));
    }
    const { half, fromBfloat } = halfConverter();
    const noise = halfReader(await load(config.noise)).slice();
    const side = size / 16;
    const bytes = array => new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    let condition, embedded, step = 0;
    return {
        async upload(key) {
            if (key === "mask") return bytes(mask);
            if (key === "latent") return bytes(noise);
            if (key === "condition") return condition;
            if (key === "tokens") {
                if (embedded) return bytes(embedded);
                const padded = Array.from({ length: text_tokens }, (_, p) => ids[p] ?? pad_token);
                const positions = new Map();
                for (const [p, token] of padded.entries()) {
                    const block = Math.floor(token / rows_per_block);
                    if (!positions.has(block)) positions.set(block, []);
                    positions.get(block).push([p, (token % rows_per_block) * hidden]);
                }
                embedded = new Uint16Array(text_tokens * hidden);
                // Load only blocks used by this prompt, keeping at most one block in memory.
                for (const [block, positionsInBlock] of positions) {
                    const source = halfReader(await load(embedding[block]));
                    for (const [p, start] of positionsInBlock) {
                        for (let i = 0; i < hidden; i++) embedded[p * hidden + i] = fromBfloat(source[start + i]);
                    }
                }
                return bytes(embedded);
            }
            if (key === "grid") {
                const grid = new Float32Array(noise.length);
                const width = 2 * side;
                for (let y = 0; y < side; y++) {
                    for (let x = 0; x < side; x++) {
                        const token = (y * side + x) * channels;
                        for (let k = 0; k < channels; k++) {
                            const i = 2 * x + (k & 1) + width * (2 * y + ((k >> 1) & 1) + width * (k >> 2));
                            grid[i] = Math.fround(readHalf(noise[token + k]) * std[k]) + mean[k];
                        }
                    }
                }
                return bytes(grid);
            }
            throw new Error(`Unknown FLUX input ${key}`);
        },
        read(key, data) {
            if (key === "condition") {
                condition = data;
                embedded = undefined;
            } else if (key === "velocity") {
                const v = halfReader(data);
                if (v.length !== noise.length) throw new Error("Unexpected FLUX prediction size");
                const dt = readHalf(half(Math.fround(schedule[step + 1] - schedule[step])));
                for (let i = 0; i < noise.length; i++) {
                    const product = readHalf(half(dt * readHalf(v[i])));
                    noise[i] = half(Math.fround(readHalf(noise[i]) + product));
                }
                step++;
            } else if (key === "image") {
                const n = size * size;
                const planar = new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
                if (planar.length !== n * 3) throw new Error("Unexpected FLUX image size");
                const rgb = new Float32Array(planar.length);
                for (let i = 0; i < n; i++) {
                    for (let c = 0; c < 3; c++) rgb[3 * i + c] = planar[c * n + i] * 0.5 + 0.5;
                }
                return bytes(rgb);
            } else {
                throw new Error(`Unknown FLUX output ${key}`);
            }
        },
    };
}
