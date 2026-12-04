const stopWords = new Set("a about according after along also an and are as both by call can do does each for from given have how i in into is it my of on only or should so than the them there this to use was what when where which who with would you your makie makiejl".split(" "));

function words(text) {
    return text.replace(/([a-z])([A-Z])/g, "$1 $2")
        .toLowerCase().match(/[\p{L}\p{N}_!]+/gu)?.filter(word => !stopWords.has(word) && word.length > 1) ?? [];
}

export function indexPassages(passages) {
    const frequency = new Map();
    const chunks = passages.map(passage => {
        const terms = words(passage.path + " " + passage.heading + " " + passage.text);
        const counts = new Map();
        for (const word of terms) counts.set(word, (counts.get(word) ?? 0) + 1);
        for (const word of counts.keys()) frequency.set(word, (frequency.get(word) ?? 0) + 1);
        return { passage, counts, length: terms.length };
    });
    const average = chunks.reduce((sum, chunk) => sum + chunk.length, 0) / chunks.length;
    return question => {
        const terms = [...new Set(words(question))];
        return chunks.map(chunk => {
            let score = 0;
            for (const word of terms) {
                const count = chunk.counts.get(word) ?? 0;
                if (!count) continue;
                const documents = frequency.get(word);
                score += Math.log(1 + (chunks.length - documents + 0.5) / (documents + 0.5)) *
                    (2.2 * count) / (count + 1.2 * (0.25 + 0.75 * chunk.length / average));
            }
            return { ...chunk.passage, score };
        }).filter(chunk => chunk.score > 0).sort((a, b) => b.score - a.score);
    };
}

export function packDocsPrompt(question, candidates, tokenizer, { budget, limit }) {
    const stringify = sources =>
        "Answer the question using only the Makie documentation below. Be precise and use at most 45 words. " +
        "Cite excerpt numbers like [1]. If the docs don't answer, say so.\n\n" +
        sources.map(({ text }, i) => "[" + (i + 1) + "] " + text).join("\n\n") +
        "\n\nQuestion: " + question;
    const sources = [];
    for (const candidate of candidates) {
        if (tokenizer.prompt(stringify([...sources, candidate])).length <= budget) sources.push(candidate);
        if (sources.length === limit) break;
    }
    const prompt = stringify(sources);
    return { prompt, ids: tokenizer.prompt(prompt), sources };
}
