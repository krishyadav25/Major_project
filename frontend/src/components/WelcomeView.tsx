import React from "react";
import { BookOpen, ExternalLink, MessageSquarePlus, Shield } from "lucide-react";
import { SUGGESTED_QUESTIONS, type UiCopy } from "../i18n/translations";
import type { SchemeSummary } from "../types/api";
import { sanitizeExternalUrl } from "../utils/sanitize";

interface WelcomeViewProps {
  copy: UiCopy;
  schemes: SchemeSummary[];
  isLoading: boolean;
  onSelectQuestion: (question: string) => void;
}

const FALLBACK_SCHEMES: SchemeSummary[] = [
  {
    scheme_id: "PM-Kisan",
    display_name: "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
    hindi_name: "प्रधानमंत्री किसान सम्मान निधि योजना",
    ministry: "Ministry of Agriculture & Farmers Welfare",
    official_portal: "https://pmkisan.gov.in/",
    corpus_supported: true,
    document_count: 2,
    ruleset_completeness: "conditional_verified",
  },
  {
    scheme_id: "Ayushman Bharat",
    display_name: "Ayushman Bharat - PM Jan Arogya Yojana (AB PM-JAY)",
    hindi_name: "आयुष्मान भारत - प्रधानमंत्री जन आरोग्य योजना",
    ministry: "National Health Authority (Ministry of Health & Family Welfare)",
    official_portal: "https://pmjay.gov.in/",
    corpus_supported: true,
    document_count: 2,
    ruleset_completeness: "partial_verified",
  },
  {
    scheme_id: "PM Mudra Yojana",
    display_name: "Pradhan Mantri MUDRA Yojana (PMMY)",
    hindi_name: "प्रधानमंत्री मुद्रा योजना",
    ministry: "Department of Financial Services (Ministry of Finance)",
    official_portal: "https://www.mudra.org.in/",
    corpus_supported: true,
    document_count: 3,
    ruleset_completeness: "incomplete_lender_appraisal",
  },
  {
    scheme_id: "PMAY-G",
    display_name: "Pradhan Mantri Awaas Yojana - Gramin (PMAY-G)",
    hindi_name: "प्रधानमंत्री आवास योजना - ग्रामीण",
    ministry: "Ministry of Rural Development",
    official_portal: "https://pmayg.nic.in/",
    corpus_supported: true,
    document_count: 2,
    ruleset_completeness: "incomplete_due_to_updates",
  },
  {
    scheme_id: "Sukanya Samriddhi Yojana",
    display_name: "Sukanya Samriddhi Account Scheme (SSY)",
    hindi_name: "सुकन्या समृद्धि योजना",
    ministry: "Department of Economic Affairs (Ministry of Finance)",
    official_portal: "https://www.nsiindia.gov.in/",
    corpus_supported: true,
    document_count: 2,
    ruleset_completeness: "conditional_verified",
  },
];

export const WelcomeView: React.FC<WelcomeViewProps> = ({
  copy,
  schemes,
  isLoading,
  onSelectQuestion,
}) => {
  const supportedSchemes =
    schemes.length > 0
      ? schemes.filter((s) => s.corpus_supported)
      : FALLBACK_SCHEMES;

  return (
    <div className="space-y-6 py-2">
      {/* Hero Banner */}
      <section className="rounded-2xl border border-civic-100 bg-gradient-to-br from-white to-civic-50/80 p-5 shadow-sm dark:border-slate-800 dark:from-slate-900 dark:to-slate-900/70">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 rounded-xl bg-civic-700 p-2 text-white">
            <Shield className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              {copy.welcomeTitle}
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
              {copy.welcomeLead}
            </p>
            <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
              {copy.privacyNotice}
            </p>
          </div>
        </div>
      </section>

      {/* Supported 5 Scheme Cards */}
      <section aria-label={copy.supportedSchemesTitle}>
        <h3 className="mb-3 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          <BookOpen className="h-4 w-4" aria-hidden="true" />
          {copy.supportedSchemesTitle}
        </h3>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {supportedSchemes.map((scheme) => {
            const safePortal = sanitizeExternalUrl(scheme.official_portal);
            return (
              <div
                key={scheme.scheme_id}
                className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm transition hover:border-civic-600/50 dark:border-slate-800 dark:bg-slate-900"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="rounded bg-civic-50 px-2 py-0.5 font-mono text-[11px] font-bold text-civic-800 dark:bg-civic-900/60 dark:text-civic-100">
                      {scheme.scheme_id}
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      {scheme.document_count} {copy.docsCountSuffix}
                    </span>
                  </div>
                  <h4 className="mt-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {scheme.display_name}
                  </h4>
                  {scheme.hindi_name && (
                    <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
                      {scheme.hindi_name}
                    </p>
                  )}
                  <p className="mt-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                    {scheme.ministry}
                  </p>
                </div>

                <div className="mt-3 flex items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] dark:border-slate-800">
                  {scheme.ruleset_completeness && (
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                      {scheme.ruleset_completeness}
                    </span>
                  )}
                  {safePortal && (
                    <a
                      href={safePortal}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-medium text-civic-700 hover:underline dark:text-blue-300"
                    >
                      Portal
                      <ExternalLink className="h-3 w-3" aria-hidden="true" />
                    </a>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Multilingual Suggested Questions */}
      <section aria-label={copy.suggestedTitle}>
        <h3 className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          <MessageSquarePlus className="h-4 w-4" aria-hidden="true" />
          {copy.suggestedTitle}
        </h3>
        <div className="grid gap-2 sm:grid-cols-2">
          {SUGGESTED_QUESTIONS.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={isLoading}
              onClick={() => onSelectQuestion(item.text)}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-left text-xs transition hover:border-civic-600 hover:bg-civic-50/40 disabled:opacity-50 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-civic-500 dark:hover:bg-slate-800/70"
            >
              <span className="mb-1 inline-block rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                {item.schemeTag}
              </span>
              <p className="font-medium text-slate-800 dark:text-slate-100">{item.text}</p>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
