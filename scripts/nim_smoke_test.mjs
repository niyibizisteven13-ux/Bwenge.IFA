const endpoint = process.env.NVIDIA_NIM_BASE_URL
  ? `${process.env.NVIDIA_NIM_BASE_URL.replace(/\/$/, "")}/v1/chat/completions`.replace(/\/v1\/chat\/completions\/v1\/chat\/completions$/, "/v1/chat/completions")
  : "http://127.0.0.1:8000/v1/chat/completions";

const model = process.env.NVIDIA_NIM_MODEL || "stepfun-ai/Step-3.7-Flash";
const prompt = process.argv.slice(2).join(" ") || "Explain photosynthesis in two sentences.";

const response = await fetch(endpoint, {
  method: "POST",
  headers: {
    Accept: "application/json",
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    model,
    messages: [{ role: "user", content: prompt }],
    max_tokens: 256,
    temperature: 0.2
  })
});

if (!response.ok) {
  console.error(`NIM request failed: ${response.status} ${response.statusText}`);
  console.error(await response.text());
  process.exit(1);
}

const data = await response.json();
console.log(data?.choices?.[0]?.message?.content || JSON.stringify(data, null, 2));
