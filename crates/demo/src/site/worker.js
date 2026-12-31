// Loads the search engine, then answers one search per message.
let received = 0;
let total = 0;

// Keeps downloads for the next visit. Browsers may not allow it, for example in
// a private window, and then every visit downloads again.
const cache = self.caches?.open("hopscotch").catch(() => null);

async function fetchOnce(url) {
  const saved = await cache;
  const found = await saved?.match(url).catch(() => null);
  if (found) return found;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  saved?.put(url, response.clone()).catch(() => {});
  return response;
}

async function download({ name, version }) {
  const response = await fetchOnce(`${name}?${version}`);
  const count = new TransformStream({
    transform(chunk, controller) {
      received += chunk.length;
      postMessage({ received, total });
      controller.enqueue(chunk);
    },
  });
  const bytes = response.body.pipeThrough(count).pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(bytes).arrayBuffer());
}

async function forgetOldVersions(files) {
  const current = files.map(({ version }) => "?" + version);
  const saved = await cache;
  for (const request of await saved?.keys() ?? []) {
    if (!current.includes(new URL(request.url).search)) await saved.delete(request);
  }
}

async function load() {
  const files = await (await fetch("files.json")).json();
  forgetOldVersions(files).catch(() => {});
  total = files.reduce((sum, { size }) => sum + size, 0);
  const [code, vocab, model, index, text] = await Promise.all(files.map(download));
  const { instance } = await WebAssembly.instantiate(code);
  const engine = instance.exports;
  const give = bytes => {
    const address = engine.input(bytes.length);
    new Uint8Array(engine.memory.buffer).set(bytes, address);
  };
  give(vocab);
  engine.set_vocab();
  give(model);
  engine.set_model();
  give(index);
  engine.start();
  const lines = new TextDecoder().decode(text).trimEnd().split("\n");
  const sentences = lines.map(line => line.split("\t"));

  return query => {
    const start = performance.now();
    give(new TextEncoder().encode(query));
    engine.embed();
    const embedded = performance.now();
    const count = engine.search();
    const searched = performance.now();
    const found = new DataView(engine.memory.buffer, engine.hits(), count * 8);
    const hits = Array.from({ length: count }, (_, i) => {
      const [id, text] = sentences[found.getUint32(i * 8, true)];
      return { tatoeba_id: Number(id), text, similarity: found.getFloat32(i * 8 + 4, true) };
    });
    return { hits, embed_ms: embedded - start, search_ms: searched - embedded };
  };
}

// Reaches the page as the worker's error event.
const fail = error => setTimeout(() => { throw error; });

const loaded = load();
loaded.then(() => postMessage({ ready: true })).catch(fail);
onmessage = ({ data }) => {
  loaded.then(search => postMessage({ results: search(data) })).catch(fail);
};
