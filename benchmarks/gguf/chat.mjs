import { execFileSync } from "node:child_process";
import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { fileURLToPath } from "node:url";
import { getLlama, LlamaChatSession } from "node-llama-cpp";

const [modelPath, ...questionWords] = process.argv.slice(2);
if (!modelPath) throw new Error("Usage: node chat.mjs MODEL.gguf [question]");
const translator = process.env.BWENGE_RW_TRANSLATOR;
function translate(text, source, target) {
    const raw = execFileSync("python", [fileURLToPath(new URL("translate_prompts.py", import.meta.url)), translator, source, target],
        {input: JSON.stringify([text]), encoding: "utf8", env: {...process.env, UCX_VFS_ENABLE: "n"}});
    return JSON.parse(raw)[0];
}

const llama = await getLlama({gpu: false});
const terminal = createInterface({input: stdin, output: stdout});
try {
    const model = await llama.loadModel({modelPath});
    const context = await model.createContext({contextSize: 2048, threads: 4});
    const session = new LlamaChatSession({contextSequence: context.getSequence()});
    for (;;) {
        const question = questionWords.length ? questionWords.join(" ").trim() : (await terminal.question("You (/exit to quit)> ")).trim();
        if (question === "/exit" || (!question && questionWords.length)) break;
        if (!question) continue;
        const prompt = translator ? translate(question, "kin_Latn", "eng_Latn") : question;
        const answer = await session.prompt(prompt, {temperature: 0, maxTokens: 256});
        const shown = translator && /\p{L}{2}/u.test(answer) ? translate(answer, "eng_Latn", "kin_Latn") : answer;
        stdout.write(shown + "\n");
        if (questionWords.length) break;
    }
} finally {
    terminal.close();
    await llama.dispose();
}
