import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, HelpCircle, ShieldAlert, XCircle } from "lucide-react";
import type { EligibilityAssessment, EligibilityOutcome } from "../types/api";

interface EligibilityBadgeCardProps {
  assessment: EligibilityAssessment;
  rulesLabel: string;
}

const OUTCOME_META: Record<
  EligibilityOutcome,
  { badgeClass: string; borderClass: string; label: string; Icon: React.ElementType }
> = {
  ELIGIBLE: {
    badgeClass: "bg-emerald-100 text-emerald-900 dark:bg-emerald-900/50 dark:text-emerald-200",
    borderClass: "border-emerald-300 bg-emerald-50/70 dark:border-emerald-800 dark:bg-emerald-950/30",
    label: "ELIGIBLE (Informational)",
    Icon: CheckCircle2,
  },
  NOT_ELIGIBLE: {
    badgeClass: "bg-rose-100 text-rose-900 dark:bg-rose-900/50 dark:text-rose-200",
    borderClass: "border-rose-300 bg-rose-50/70 dark:border-rose-800 dark:bg-rose-950/30",
    label: "NOT ELIGIBLE (Informational)",
    Icon: XCircle,
  },
  NEED_MORE_INFORMATION: {
    badgeClass: "bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-200",
    borderClass: "border-amber-300 bg-amber-50/70 dark:border-amber-800 dark:bg-amber-950/30",
    label: "NEED MORE INFORMATION",
    Icon: HelpCircle,
  },
  INSUFFICIENT_EVIDENCE: {
    badgeClass: "bg-slate-200 text-slate-900 dark:bg-slate-800 dark:text-slate-100",
    borderClass: "border-slate-300 bg-slate-100/80 dark:border-slate-700 dark:bg-slate-900/60",
    label: "INSUFFICIENT EVIDENCE (Unverified Verdict Blocked)",
    Icon: ShieldAlert,
  },
};

export const EligibilityBadgeCard: React.FC<EligibilityBadgeCardProps> = ({
  assessment,
  rulesLabel,
}) => {
  const [expanded, setExpanded] = useState(false);
  const meta = OUTCOME_META[assessment.outcome];
  const Icon = meta.Icon;

  return (
    <section
      aria-label="Eligibility assessment summary"
      className={`mt-3 rounded-lg border p-3.5 ${meta.borderClass}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${meta.badgeClass}`}>
            {meta.label}
          </span>
          <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
            {assessment.scheme_id}
          </span>
        </div>
        <span className="rounded bg-white/80 px-2 py-0.5 font-mono text-[11px] text-slate-600 dark:bg-slate-950/60 dark:text-slate-400">
          ruleset: {assessment.ruleset_completeness}
        </span>
      </div>

      <p className="mt-2 text-xs text-slate-800 dark:text-slate-200">{assessment.summary_reason}</p>

      {assessment.missing_applicant_fields.length > 0 && (
        <div className="mt-2 text-xs text-slate-700 dark:text-slate-300">
          <span className="font-semibold">Missing details: </span>
          <span>{assessment.missing_applicant_fields.join(", ")}</span>
        </div>
      )}

      {assessment.unverified_rules.length > 0 && (
        <div className="mt-2 flex items-start gap-1.5 rounded bg-amber-100/70 p-2 text-xs text-amber-950 dark:bg-amber-950/50 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>
            Unverified / modified official rules blocking automatic approval:{" "}
            {assessment.unverified_rules.join(", ")}
          </span>
        </div>
      )}

      {assessment.rule_evaluations.length > 0 && (
        <div className="mt-2.5 border-t border-slate-200/80 pt-2 dark:border-slate-700/80">
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            className="inline-flex items-center gap-1 text-xs font-semibold text-civic-700 hover:underline dark:text-civic-100"
            aria-expanded={expanded}
          >
            {rulesLabel} ({assessment.rule_evaluations.length})
            {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>

          {expanded && (
            <ul className="mt-2 space-y-2">
              {assessment.rule_evaluations.map((rule) => (
                <li
                  key={rule.rule_id}
                  className="rounded border border-slate-200 bg-white/90 p-2.5 text-xs dark:border-slate-800 dark:bg-slate-950/70"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">
                      {rule.rule_id}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-bold uppercase ${
                        rule.status === "pass"
                          ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200"
                          : rule.status === "fail"
                            ? "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-200"
                            : "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-200"
                      }`}
                    >
                      {rule.status}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-700 dark:text-slate-300">{rule.description}</p>
                  <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                    {rule.reason} • {rule.source_citation}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
};
