import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsDir = path.join(root, "models");
const tinyBrainPath = path.join(root, "ifa_blueprint", "ifa_tiny_brain.json");
const cpuBrainPath = path.join(root, "models", "ifa_brain_v1", "tiny_brain.json");

fs.mkdirSync(modelsDir, { recursive: true });

const files = fs.readdirSync(modelsDir)
  .filter(file => !file.startsWith(".") && file.toLowerCase() !== "readme.md")
  .filter(file => fs.statSync(path.join(modelsDir, file)).isFile())
  .map(file => {
    const fullPath = path.join(modelsDir, file);
    const stat = fs.statSync(fullPath);
    return {
      name: file,
      path: path.relative(root, fullPath),
      sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
      type: file.toLowerCase().endsWith(".gguf") ? "gguf" : "other"
    };
  });

for (const version of ["v8", "v7", "v6", "v5", "v4", "v3", "v2", "v1", "v0"]) {
  const neuralBrainPath = path.join(root, "models", `ifa_neural_engine_${version}`);
  if (fs.existsSync(path.join(neuralBrainPath, "model.pt")) && fs.existsSync(path.join(neuralBrainPath, "tokenizer.json"))) {
    const stat = fs.statSync(path.join(neuralBrainPath, "model.pt"));
    files.push({
      name: `ifa_neural_engine_${version}`,
      path: path.relative(root, neuralBrainPath),
      sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
      type: "neural-checkpoint"
    });
  }
}

for (const version of ["v3", "v2", "v1", "base"]) {
  const gpt2Path = path.join(root, "models", `ifa_gpt2_${version}`);
  if (fs.existsSync(path.join(gpt2Path, "config.json"))) {
    const modelFile = ["model.safetensors", "pytorch_model.bin"].find(file => fs.existsSync(path.join(gpt2Path, file)));
    const stat = modelFile ? fs.statSync(path.join(gpt2Path, modelFile)) : { size: 0 };
    files.push({
      name: `ifa_gpt2_${version}`,
      path: path.relative(root, gpt2Path),
      sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
      type: "gpt2-checkpoint"
    });
  }
}

if (fs.existsSync(tinyBrainPath)) {
  const stat = fs.statSync(tinyBrainPath);
  files.push({
    name: "ifa_tiny_brain.json",
    path: path.relative(root, tinyBrainPath),
    sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
    type: "tiny-brain"
  });
}

if (fs.existsSync(cpuBrainPath)) {
  const stat = fs.statSync(cpuBrainPath);
  files.push({
    name: "tiny_brain.json",
    path: path.relative(root, cpuBrainPath),
    sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
    type: "tiny-brain"
  });
}

console.log(JSON.stringify({
  mode: "CPU self-contained",
  activePath: files.find(file => file.type === "gpt2-checkpoint")?.path || files.find(file => file.type === "neural-checkpoint")?.path || files.find(file => file.type === "gguf")?.path || files.find(file => file.type === "tiny-brain")?.path || null,
  files
}, null, 2));
