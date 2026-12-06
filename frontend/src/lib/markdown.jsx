// Minimal, dependency-free Markdown -> React renderer.
// Supports the subset the clinical LLM actually emits: headings (### / ## / #),
// bold (**text**), italic (_text_), `code`, bulleted (- item) and numbered (1. item) lists,
// horizontal rules (---), and
// paragraphs. Deliberately avoids dangerouslySetInnerHTML.

function renderInline(text, keyPrefix) {
  // Italic only for _text_ standing alone, so snake_case words stay as they are.
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`\n]+`|(?<![\w])_[^_\n]+_(?![\w]))/g).filter(Boolean);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={`${keyPrefix}-${i}`}>{part.slice(2, -2)}</strong>;
    }
    if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={`${keyPrefix}-${i}`} className="rounded bg-slate-bg px-1 py-0.5 text-[0.9em]">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.length > 2 && part.startsWith("_") && part.endsWith("_")) {
      return <em key={`${keyPrefix}-${i}`}>{part.slice(1, -1)}</em>;
    }
    return <span key={`${keyPrefix}-${i}`}>{part}</span>;
  });
}

export function Markdown({ text, className }) {
  if (!text) return null;
  const lines = text.replace(/\r\n/g, "\n").split("\n");

  const blocks = [];
  let listBuffer = [];
  let listOrdered = false;
  let listStart = 1;

  const flushList = (key) => {
    if (listBuffer.length) {
      const items = listBuffer.map((item, i) => <li key={i}>{renderInline(item, `li-${key}-${i}`)}</li>);
      blocks.push(
        listOrdered ? (
          <ol key={`ol-${key}`} start={listStart} className="list-decimal pl-5 space-y-1 my-2">
            {items}
          </ol>
        ) : (
          <ul key={`ul-${key}`} className="list-disc pl-5 space-y-1 my-2">
            {items}
          </ul>
        )
      );
      listBuffer = [];
    }
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();

    if (trimmed === "") {
      flushList(idx);
      return;
    }
    if (/^---+$/.test(trimmed)) {
      flushList(idx);
      blocks.push(<hr key={`hr-${idx}`} className="my-3 border-slate-border" />);
      return;
    }
    const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      flushList(idx);
      const level = heading[1].length;
      const content = heading[2];
      const sizes = {
        1: "text-lg font-bold mt-3 mb-1",
        2: "text-base font-bold mt-3 mb-1",
        3: "text-[15px] font-semibold mt-3 mb-1 text-clinical-teal-dark",
        4: "text-sm font-semibold mt-2 mb-1",
      };
      blocks.push(
        <div key={`h-${idx}`} className={sizes[level] || sizes[4]}>
          {renderInline(content, `h-${idx}`)}
        </div>
      );
      return;
    }
    const listItem = trimmed.match(/^[-*\u2022]\s+(.*)$/);
    const numbered = trimmed.match(/^(\d{1,3})[.)]\s+(.*)$/);
    if (listItem || numbered) {
      const ordered = Boolean(numbered);
      if (listBuffer.length && ordered !== listOrdered) flushList(idx);
      if (!listBuffer.length) {
        listOrdered = ordered;
        listStart = ordered ? Number(numbered[1]) : 1;
      }
      listBuffer.push(ordered ? numbered[2] : listItem[1]);
      return;
    }

    flushList(idx);
    blocks.push(
      <p key={`p-${idx}`} className="my-1 leading-relaxed">
        {renderInline(trimmed, `p-${idx}`)}
      </p>
    );
  });
  flushList("end");

  return <div className={className}>{blocks}</div>;
}
