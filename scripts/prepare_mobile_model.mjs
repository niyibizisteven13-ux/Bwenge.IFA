import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

function readArgs(argv) {
  const args = {};
  for (let index = 0; index < argv.length; index += 1) {
    const part = argv[index];
    if (!part.startsWith("--")) continue;
    const key = part.slice(2);
    const next = argv[index + 1];
    if (!next || next.startsWith("--")) {
      args[key] = true;
    } else {
      args[key] = next;
      index += 1;
    }
  }
  return args;
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  const stream = fs.createReadStream(filePath);
  return new Promise((resolve, reject) => {
    stream.on("data", chunk => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(hash.digest("hex")));
  });
}

function humanSize(bytes) {
  const gb = bytes / 1024 / 1024 / 1024;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

const args = readArgs(process.argv.slice(2));
const modelArg = args.model || args.file;

if (!modelArg) {
  console.error("Usage: npm run mobile:model -- --model C:\\path\\model.gguf --name qwen2.5-1.5b [--copy]");
  process.exit(1);
}

const sourcePath = path.resolve(String(modelArg));
if (!fs.existsSync(sourcePath)) {
  console.error(`Model file not found: ${sourcePath}`);
  process.exit(1);
}

if (path.extname(sourcePath).toLowerCase() !== ".gguf") {
  console.error("Mobile model must be a .gguf file.");
  process.exit(1);
}

const root = process.cwd();
const mobileModelDir = path.join(root, "models", "mobile");
fs.mkdirSync(mobileModelDir, { recursive: true });

const stat = fs.statSync(sourcePath);
const name = String(args.name || path.basename(sourcePath, ".gguf"));
const shouldCopy = Boolean(args.copy);
const targetPath = shouldCopy ? path.join(mobileModelDir, path.basename(sourcePath)) : sourcePath;

if (shouldCopy && sourcePath !== targetPath) {
  fs.copyFileSync(sourcePath, targetPath);
}

const hash = await sha256File(targetPath);
const manifest = {
  name,
  fileName: path.basename(targetPath),
  path: targetPath,
  sha256: hash,
  sizeBytes: stat.size,
  sizeHuman: humanSize(stat.size),
  format: "gguf",
  recommended: {
    contextSize: Number(args.context || 2048),
    threads: Number(args.threads || 4),
    temperature: Number(args.temperature || 0.7),
    topP: Number(args.topP || 0.9),
    maxTokens: Number(args.maxTokens || 768)
  },
  mobileNotes: [
    "Do not bundle this file directly into the production app package.",
    "Store it in app-private Documents/files storage or import it after install.",
    "Start with 4 threads and reduce to 2 if the phone overheats."
  ],
  createdAt: new Date().toISOString()
};

const manifestPath = path.join(mobileModelDir, "mobile-model-manifest.json");
fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);

console.log(`Mobile model manifest written: ${manifestPath}`);
console.log(`Model: ${manifest.name}`);
console.log(`Size: ${manifest.sizeHuman}`);
console.log(`SHA256: ${manifest.sha256}`);
if (!shouldCopy) {
  console.log("Model was not copied. Use --copy only for local testing, not production app bundling.");
}
