// QwenText's NFC and Qwen byte-level BPE for the text-only chat template.
const split = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const legacySplit = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export function qwenTokenizer({ model, added_tokens, normalize = true, legacy_split = false }) {
    const ids = new Map(Object.entries(model.vocab));
    const tokens = [];
    const stop = new Set();
    const special = new Set();
    for (const [text, id] of ids) tokens[id] = text;
    for (const { content, id, special: hidden } of added_tokens) {
        ids.set(content, id);
        tokens[id] = content;
        if (hidden) special.add(id);
        if (content === "<|im_end|>" || content === "<|endoftext|>") stop.add(id);
    }
    const ranks = new Map(model.merges.map((merge, rank) =>
        [Array.isArray(merge) ? merge.join(" ") : merge, rank]));
    const byteToChar = [];
    const charToByte = new Map();
    let extra = 256;
    for (let b = 0; b < 256; b++) {
        const printable = (33 <= b && b <= 126) || (161 <= b && b <= 172) || b >= 174;
        const c = String.fromCharCode(printable ? b : extra++);
        byteToChar[b] = c;
        charToByte.set(c, b);
    }
    const encoder = new TextEncoder();
    function encode(text) {
        const result = [];
        for (const [part] of (normalize ? text.normalize("NFC") : text).matchAll(legacy_split ? legacySplit : split)) {
            const symbols = Array.from(encoder.encode(part), b => byteToChar[b]);
            while (symbols.length > 1) {
                let best = Infinity, left = -1;
                for (let i = 0; i < symbols.length - 1; i++) {
                    const rank = ranks.get(symbols[i] + " " + symbols[i + 1]) ?? Infinity;
                    if (rank < best) {
                        best = rank;
                        left = i;
                    }
                }
                if (left === -1) break;
                symbols.splice(left, 2, symbols[left] + symbols[left + 1]);
            }
            for (const symbol of symbols) result.push(ids.get(symbol));
        }
        return result;
    }
    return {
        prompt(text) {
            return [ids.get("<|im_start|>"), ...encode("user\n" + text.trim()), ids.get("<|im_end|>"),
                ...encode("\n"), ids.get("<|im_start|>"), ...encode("assistant\n"),
                ids.get("<think>"), ...encode("\n\n"), ids.get("</think>"), ...encode("\n\n")];
        },
        stop,
        bytes(id) {
            if (!tokens[id] || special.has(id)) return new Uint8Array();
            const bytes = [];
            for (const c of tokens[id]) {
                if (charToByte.has(c)) bytes.push(charToByte.get(c));
                else bytes.push(...encoder.encode(c));
            }
            return Uint8Array.from(bytes);
        },
    };
}
