const form = document.getElementById("lookup-form");
const query = document.getElementById("query");
const submit = document.getElementById("submit");
const status = document.getElementById("status");
const evidence = document.getElementById("evidence");
const examples = [...document.querySelectorAll("[data-query]")];

function sourceCard(citation) {
  const card = document.createElement("li");
  card.className = "source";
  const title = document.createElement("p");
  title.className = "source-title";
  title.textContent = citation.title;
  const metadata = document.createElement("p");
  metadata.className = "source-note";
  metadata.textContent = `${citation.source_id} · revision ${citation.revision}`;
  const open = document.createElement("button");
  open.type = "button";
  open.className = "source-button";
  open.textContent = "Open source";
  const preview = document.createElement("div");
  preview.setAttribute("aria-live", "polite");
  open.addEventListener("click", async () => {
    open.disabled = true;
    try {
      const response = await fetch(citation.href);
      if (!response.ok) throw new Error("Source unavailable");
      const source = await response.json();
      const quote = document.createElement("blockquote");
      quote.textContent = source.excerpt;
      preview.replaceChildren(quote);
      open.hidden = true;
    } catch {
      preview.textContent = "The source could not be opened. Try again.";
    } finally {
      open.disabled = false;
    }
  });
  card.append(title, metadata, open, preview);
  return card;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled) return;
  const question = query.value.trim();
  if (question.length < 3) {
    status.textContent = "Enter at least three characters.";
    query.focus();
    return;
  }
  for (const button of [submit, ...examples]) button.disabled = true;
  evidence.replaceChildren();
  status.textContent = "Searching the library…";
  try {
    const response = await fetch("/v1/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({query: question}),
    });
    if (!response.ok) throw new Error("Lookup failed");
    const result = await response.json();
    const sources = document.createElement("ul");
    sources.className = "sources";
    if (result.status === "answered") {
      status.textContent = "Quoted from the cited record.";
      if (result.generated_answer) {
        status.textContent = "Quotes verified in the cited record. The summary below them is not.";
        for (const text of result.quotes ?? []) {
          const quote = document.createElement("blockquote");
          quote.textContent = text;
          evidence.append(quote);
        }
        const note = document.createElement("p");
        note.className = "source-note";
        note.textContent = `Unverified model summary: ${result.generated_answer}`;
        evidence.append(note);
      } else if (result.answer_span) {
        const span = document.createElement("p");
        span.className = "source-title";
        span.textContent = result.answer_span;
        evidence.append(span);
      }
      if (!result.generated_answer) {
        const quote = document.createElement("blockquote");
        quote.textContent = result.evidence;
        evidence.append(quote);
      }
      sources.append(sourceCard(result.citation));
    } else if (result.reason === "generator_unavailable") {
      status.textContent = "The answer model is unavailable. Review these related records.";
      for (const citation of result.related_sources ?? []) sources.append(sourceCard(citation));
    } else if (result.reason === "action_requested") {
      status.textContent = "This action request needs a person to review it. Ask how to do it to look up the procedure.";
    } else {
      status.textContent = result.related_sources?.length
        ? "The copilot abstained. Review these related records or rephrase the question."
        : "No matching record was found. Try using the report name or record type.";
      for (const citation of result.related_sources ?? []) sources.append(sourceCard(citation));
    }
    if (sources.childElementCount) evidence.append(sources);
  } catch {
    status.textContent = "The library could not be searched. Try again.";
  } finally {
    for (const button of [submit, ...examples]) button.disabled = false;
  }
});

for (const button of examples) {
  button.addEventListener("click", () => {
    query.value = button.dataset.query;
    form.requestSubmit();
  });
}
