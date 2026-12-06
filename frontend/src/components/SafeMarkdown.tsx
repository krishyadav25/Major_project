import React from "react";
import { parseSafeInlineSegments, parseSafeMarkdownBlocks } from "../utils/sanitize";

interface SafeMarkdownProps {
  text: string;
  onCitationClick?: (citationId: string) => void;
}

export const SafeMarkdown: React.FC<SafeMarkdownProps> = ({ text, onCitationClick }) => {
  const blocks = parseSafeMarkdownBlocks(text);

  const renderLine = (line: string, lineIdx: number) => {
    const segments = parseSafeInlineSegments(line);
    return (
      <React.Fragment key={lineIdx}>
        {segments.map((seg, segIdx) => {
          if (seg.type === "bold") {
            return (
              <strong key={segIdx} className="font-semibold text-slate-950 dark:text-white">
                {seg.value}
              </strong>
            );
          }
          if (seg.type === "code") {
            return (
              <code
                key={segIdx}
                className="rounded bg-slate-200/80 px-1 py-0.5 font-mono text-xs dark:bg-slate-800"
              >
                {seg.value}
              </code>
            );
          }
          if (seg.type === "citation" && seg.citationId) {
            return (
              <button
                key={segIdx}
                type="button"
                onClick={() => onCitationClick?.(seg.citationId!)}
                className="mx-0.5 inline-flex items-center rounded bg-civic-100 px-1.5 py-0.5 font-mono text-xs font-semibold text-civic-800 transition hover:bg-civic-600 hover:text-white dark:bg-civic-800/80 dark:text-civic-100 dark:hover:bg-civic-600"
                title={`Jump to source ${seg.citationId}`}
              >
                {seg.value}
              </button>
            );
          }
          return <React.Fragment key={segIdx}>{seg.value}</React.Fragment>;
        })}
      </React.Fragment>
    );
  };

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-slate-800 dark:text-slate-200">
      {blocks.map((block, bIdx) =>
        block.type === "list" ? (
          <ul key={bIdx} className="list-disc space-y-1.5 pl-5">
            {block.lines.map((line, lIdx) => (
              <li key={lIdx}>{renderLine(line, lIdx)}</li>
            ))}
          </ul>
        ) : (
          <p key={bIdx}>
            {block.lines.map((line, lIdx) => (
              <React.Fragment key={lIdx}>
                {lIdx > 0 && <br />}
                {renderLine(line, lIdx)}
              </React.Fragment>
            ))}
          </p>
        ),
      )}
    </div>
  );
};
