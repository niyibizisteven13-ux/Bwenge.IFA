const statusEl = document.getElementById("status");
const backendUrl = "http://localhost:4580/api/browser/research";

document.getElementById("sendBtn").addEventListener("click", async () => {
  statusEl.innerText = "Reading page...";
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: () => document.body.innerText
  }, async (results) => {
    try {
      const pageText = results?.[0]?.result || "";
      statusEl.innerText = "Sending to Esoko...";

      const response = await fetch(backendUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: tab.url,
          title: tab.title,
          text: pageText
        })
      });

      if (!response.ok) {
        throw new Error(`Backend returned ${response.status}`);
      }

      statusEl.innerText = "Sent to Esoko.";
    } catch (error) {
      statusEl.innerText = `Error: ${error.message}`;
    }
  });
});
