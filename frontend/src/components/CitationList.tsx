import React from "react";
import { ExternalLink, FileText } from "lucide-react";
import type { SourceCitation } from "../types/api";
import { sanitizeExternalUrl } from "../utils/sanitize";

interface CitationListProps {
  messageId: string;
  citations: SourceCitation[];
  highlightedCitationId: string | null;
  title: string;
  openLinkLabel: string;
}

export const CitationList: React.FC<CitationListProps> = ({
  messageId,
  citations,
  highlightedCitationId,
  title,
  openLinkLabel,
}) => {
  if (citations.length === 0) {
    return null;
  }

  return (
    <section aria-label={title} className="mt-3 border-t border-slate-200 pt-3 dark:border-slate-800">
      <h4 className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
        <FileText className="h-3.5 w-3.5" aria-hidden="true" />
        {title} ({citations.length})
      </h4>
      <div className="grid gap-2 sm:grid-cols-2">
        {citations.map((cit) => {
          const safeHref = sanitizeExternalUrl(cit.source_url);
          const isHighlighted = highlightedCitationId === cit.citation_id;
          return (
            <div
              key={`${messageId}-${cit.citation_id}-${cit.page_number ?? 0}`}
              id={`cit-msg-${messageId}-${cit.citation_id}`}
              className={`rounded-md border p-2.5 text-xs transition ${
                isHighlighted
                  ? "border-civic-600 bg-civic-50 ring-2 ring-civic-600/30 dark:border-civic-500 dark:bg-civic-900/40"
                  : "border-slate-200 bg-slate-50/80 dark:border-slate-800 dark:bg-slate-900/60"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <span className="rounded bg-civic-100 px-1.5 py-0.5 font-mono text-[11px] font-bold text-civic-800 dark:bg-civic-800 dark:text-civic-100">
                  {cit.citation_id}
                </span>
                {cit.page_number !== null && (
                  <span className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                    Page {cit.page_number}
                  </span>
                )}
              </div>

              <p className="mt-1.5 font-medium text-slate-900 dark:text-slate-100">
                {cit.document_title || cit.citation_label}
              </p>

              <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
                {cit.citation_label}
              </p>

              {safeHref && (
                <a
                  href={safeHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-1.5 inline-flex items-center gap-1 font-medium text-civic-700 hover:underline dark:text-blue-300"
                >
                  {openLinkLabel}
                  <ExternalLink className="h-3 w-3" aria-hidden="true" />
                </a>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
};
