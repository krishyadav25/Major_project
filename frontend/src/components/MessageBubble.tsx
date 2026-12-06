import React, { useState } from "react";
import { AlertCircle, AlertTriangle, HelpCircle, Volume2, VolumeX } from "lucide-react";
import type { UiCopy } from "../i18n/translations";
import type { ChatTurnMessage, EvidenceSufficiencyStatus, ResponseStatus } from "../types/api";
import { CitationList } from "./CitationList";
import { EligibilityBadgeCard } from "./EligibilityBadgeCard";
import { SafeMarkdown } from "./SafeMarkdown";

interface MessageBubbleProps {
  message: ChatTurnMessage;
  copy: UiCopy;
  speechSupported: boolean;
  isSpeakingThis: boolean;
  onSpeak: (msgId: string, text: string, lang: string) => void;
  onStopSpeaking: () => void;
}

const STATUS_STYLE: Record<ResponseStatus, { label: string; cls: string }> = {
  answered: {
    label: "Answered",
    cls: "bg-emerald-100 text-emerald-900 dark:bg-emerald-950 dark:text-emerald-200",
  },
  partial_answer: {
    label: "Partial Answer",
    cls: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
  },
  eligible: {
    label: "Eligible (Info)",
    cls: "bg-emerald-100 text-emerald-900 dark:bg-emerald-950 dark:text-emerald-200",
  },
  not_eligible: {
    label: "Not Eligible (Info)",
    cls: "bg-rose-100 text-rose-900 dark:bg-rose-950 dark:text-rose-200",
  },
  need_more_information: {
    label: "Clarification Needed",
    cls: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
  },
  insufficient_evidence: {
    label: "Insufficient Evidence",
    cls: "bg-slate-200 text-slate-900 dark:bg-slate-800 dark:text-slate-100",
  },
  conflicting_evidence: {
    label: "Conflicting Evidence",
    cls: "bg-orange-100 text-orange-950 dark:bg-orange-950 dark:text-orange-200",
  },
  unsupported_scheme: {
    label: "Unsupported Scheme",
    cls: "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200",
  },
  ambiguous_scheme: {
    label: "Ambiguous Scheme",
    cls: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
  },
  technical_fallback: {
    label: "Technical Fallback",
    cls: "bg-rose-100 text-rose-900 dark:bg-rose-950 dark:text-rose-200",
  },
};

const SUFFICIENCY_LABEL: Record<EvidenceSufficiencyStatus, string> = {
  sufficient: "Sufficiency: Sufficient",
  partial: "Sufficiency: Partial",
  insufficient: "Sufficiency: Insufficient",
  conflict: "Sufficiency: Conflict",
  not_applicable: "Sufficiency: N/A",
};

export const MessageBubble: React.FC<MessageBubbleProps> = ({
  message,
  copy,
  speechSupported,
  isSpeakingThis,
  onSpeak,
  onStopSpeaking,
}) => {
  const [highlightedCit, setHighlightedCit] = useState<string | null>(null);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-civic-700 px-4 py-3 text-sm text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        </div>
      </div>
    );
  }

  if (message.role === "system_error") {
    return (
      <div role="alert" className="flex justify-start">
        <div className="max-w-[90%] rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900 shadow-sm dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-100 sm:max-w-[82%]">
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-semibold">Request Error</p>
              <p className="mt-0.5 text-xs">{message.content}</p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const res = message.response!;
  const stMeta = STATUS_STYLE[res.response_status];

  const handleCitationClick = (citId: string) => {
    setHighlightedCit(citId);
    const el = document.getElementById(`cit-msg-${message.id}-${citId}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  return (
    <article
      aria-label="Assistant response"
      className="flex justify-start"
    >
      <div className="w-full max-w-[96%] rounded-2xl rounded-tl-sm border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:max-w-[88%]">
        {/* Top Metadata & Speech Controls */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5 dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${stMeta.cls}`}>
              {stMeta.label}
            </span>
            <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {SUFFICIENCY_LABEL[res.evidence_sufficiency]}
            </span>
            {res.primary_scheme && (
              <span className="rounded bg-civic-50 px-2 py-0.5 text-xs font-medium text-civic-800 dark:bg-civic-900/50 dark:text-civic-100">
                {res.primary_scheme}
              </span>
            )}
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {res.language} • {Math.round(res.processing_latency_ms)} ms
            </span>
          </div>

          <div className="flex items-center gap-1">
            {speechSupported && (
              <button
                type="button"
                onClick={() =>
                  isSpeakingThis
                    ? onStopSpeaking()
                    : onSpeak(message.id, res.answer_text, res.language)
                }
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                aria-label={isSpeakingThis ? copy.stopSpeaking : copy.speakAnswer}
              >
                {isSpeakingThis ? (
                  <>
                    <VolumeX className="h-3.5 w-3.5 text-rose-600" aria-hidden="true" />
                    <span>{copy.stopSpeaking}</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{copy.speakAnswer}</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* Main Grounded Answer Body */}
        <SafeMarkdown text={res.answer_text} onCitationClick={handleCitationClick} />

        {/* Clarification Questions Callout */}
        {res.clarification_questions.length > 0 && (
          <div className="mt-3 rounded-lg border border-amber-300 bg-amber-50/70 p-3 text-xs dark:border-amber-800 dark:bg-amber-950/40">
            <h4 className="mb-1.5 flex items-center gap-1.5 font-semibold text-amber-950 dark:text-amber-200">
              <HelpCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
              {copy.clarificationsTitle}
            </h4>
            <ul className="list-disc space-y-1 pl-5 text-amber-900 dark:text-amber-100">
              {res.clarification_questions.map((q, idx) => (
                <li key={idx}>{q}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Deterministic Eligibility Breakdown */}
        {res.eligibility_assessment && (
          <EligibilityBadgeCard
            assessment={res.eligibility_assessment}
            rulesLabel={copy.rulesBreakdownTitle}
          />
        )}

        {/* Unresolved / Conflicting Items */}
        {res.unresolved_items.length > 0 && (
          <div className="mt-3 rounded-lg border border-orange-200 bg-orange-50/70 p-3 text-xs dark:border-orange-900/70 dark:bg-orange-950/30">
            <h4 className="mb-1 flex items-center gap-1.5 font-semibold text-orange-950 dark:text-orange-200">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              {copy.unresolvedTitle}
            </h4>
            <ul className="list-disc space-y-1 pl-5 text-orange-900 dark:text-orange-100">
              {res.unresolved_items.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Warnings */}
        {res.warnings.length > 0 && (
          <div className="mt-2.5 rounded-md border border-rose-200 bg-rose-50/60 p-2.5 text-xs text-rose-900 dark:border-rose-900/70 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-semibold">{copy.warningsTitle}: </span>
            {res.warnings.join(" ")}
          </div>
        )}

        {/* Source Citation Cards */}
        <CitationList
          messageId={message.id}
          citations={res.source_citations}
          highlightedCitationId={highlightedCit}
          title={copy.citationsTitle}
          openLinkLabel={copy.openOfficialSource}
        />

        {/* Mandatory Non-Official Disclaimer */}
        <p className="mt-3 border-t border-slate-100 pt-2 text-[11px] italic text-slate-500 dark:border-slate-800 dark:text-slate-400">
          {res.disclaimer}
        </p>
      </div>
    </article>
  );
};
