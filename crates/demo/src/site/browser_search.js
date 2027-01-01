// Searches in this browser. The work happens in a worker, so the page never
// freezes.
const FAILED = "The search engine couldn't load. Please reload the page, or try a newer browser.";

const worker = new Worker("worker.js");
const examples = fetch("examples.json").then(response => response.json()).catch(() => ({}));
const pending = []; // searches the worker has yet to answer, oldest first
let state = "loading";

export function start(report) {
  worker.onmessage = ({ data }) => {
    if (data.results) {
      pending.shift().resolve(data.results);
    } else if (data.ready) {
      state = "ready";
      report("");
    } else {
      const [received, total] = [data.received, data.total].map(bytes => (bytes / 1e6).toFixed(0));
      report(`Loading the search engine: ${received} of ${total} MB`);
    }
  };
  worker.onerror = () => {
    state = "failed";
    report(FAILED);
    for (const search of pending.splice(0)) search.reject(new Error(FAILED));
  };
}

export async function search(query) {
  if (state !== "ready") {
    const hits = (await examples)[query];
    if (hits) return { hits, saved: true };
  }
  if (state === "failed") throw new Error(FAILED);
  return new Promise((resolve, reject) => {
    pending.push({ resolve, reject });
    worker.postMessage(query);
  });
}
