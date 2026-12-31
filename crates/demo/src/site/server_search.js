// The server is ready before it answers, so there is nothing to load.
export function start() {}

export async function search(query) {
  let response;
  try {
    response = await fetch("/api/search?" + new URLSearchParams({ q: query }));
  } catch {
    throw new Error("The server can't be reached. Please try again.");
  }
  const body = await response.json();
  if (!response.ok) throw new Error(body.error);
  return body;
}
