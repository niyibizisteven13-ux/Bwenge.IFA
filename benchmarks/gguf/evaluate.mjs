import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { readFile, writeFile } from "node:fs/promises";
import { getLlama, LlamaChatSession } from "node-llama-cpp";

const [modelPath, outputPath, rwTranslator] = process.argv.slice(2);
if (!modelPath || !outputPath) throw new Error("Usage: node evaluate.mjs MODEL.gguf OUTPUT.json");

async function fixture(path) {
    return JSON.parse(await readFile(new URL(path, import.meta.url), "utf8"));
}

const development = (await fixture("../trilingual/short_answer_dev.json")).stock;
const previous = (await fixture("../trilingual/short_answer_fresh.json")).filter(row => row.model === "stock");
const fresh = await fixture("new_questions.json");
const cases = [
    ...development.map(({language, task, messages, expected}) => ({set: "development", language, task, messages, expected})),
    ...previous.map(({language, question, expected}) => ({set: "prior_holdout", language, messages: [{role: "user", content: question}], expected})),
    ...fresh.map(([language, task, question, expected]) => ({set: "new", language, task, messages: [{role: "user", content: question}], expected}))
];
function normalize(s) {
    return s.normalize("NFC").trim().replace(/\.+$/, "").replace(/\s+/gu, "").toLowerCase();
}
const selected = rwTranslator ? cases.filter(item => item.language === "rw") : cases;
const translations = new Map();
if (rwTranslator) {
    const texts = [...new Set(selected.flatMap(item => item.messages.map(m => m.content)))];
    const raw = execFileSync("python", [fileURLToPath(new URL("translate_prompts.py", import.meta.url)), rwTranslator],
        {input: JSON.stringify(texts), encoding: "utf8"});
    JSON.parse(raw).forEach((text, i) => translations.set(texts[i], text));
}
const llama = await getLlama({gpu: false});
const model = await llama.loadModel({modelPath});
const ctx = await model.createContext({contextSize: 1024, threads: 4});
const results = [];
for (const item of selected) {
    const messages = item.messages.map(m => ({...m, content: translations.get(m.content) ?? m.content}));
    const sequence = ctx.getSequence();
    const session = new LlamaChatSession({contextSequence: sequence});
    session.setChatHistory(messages.slice(0, -1).map(m => m.role === "user"
        ? {type: "user", text: m.content} : {type: "model", response: [m.content]}));
    const actual = await session.prompt(messages.at(-1).content, {temperature: 0, maxTokens: 32, seed: 1337});
    results.push({...item, ...(rwTranslator ? {translatedMessages: messages} : {}), actual, correct: normalize(actual) === normalize(item.expected)});
    console.log(item.set, item.language, results.length, JSON.stringify(actual));
    session.dispose();
    sequence.dispose();
}
await writeFile(outputPath, JSON.stringify({model: model.fileInfo.metadata.general?.name, results}, null, 2), {flag: "wx"});
await llama.dispose();
