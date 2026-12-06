export type UiLanguage = "en" | "hi" | "hinglish";

export interface SuggestedPromptItem {
  id: string;
  schemeTag: string;
  language: UiLanguage;
  text: string;
}

export const SUGGESTED_QUESTIONS: SuggestedPromptItem[] = [
  {
    id: "pmk_en",
    schemeTag: "PM-Kisan",
    language: "en",
    text: "What is the annual assistance amount under PM-Kisan?",
  },
  {
    id: "pmk_hi",
    schemeTag: "पीएम-किसान",
    language: "hi",
    text: "पीएम किसान योजना में कितना पैसा मिलता है?",
  },
  {
    id: "ssy_hg",
    schemeTag: "SSY Hinglish",
    language: "hinglish",
    text: "Meri 7 saal ki beti hai aur parivar mein 0 Sukanya accounts hain. Kya SSY khata khol sakte hain?",
  },
  {
    id: "pmayg_en",
    schemeTag: "PMAY-G",
    language: "en",
    text: "What unit assistance is provided under PMAY-Gramin?",
  },
  {
    id: "pmjay_70",
    schemeTag: "Ayushman Bharat",
    language: "en",
    text: "I am 72 years old. Am I eligible for Ayushman Bharat Vay Vandana coverage?",
  },
];

export interface UiCopy {
  appTitle: string;
  appSubtitle: string;
  affiliationNotice: string;
  privacyNotice: string;
  newChat: string;
  resetSession: string;
  retryReadiness: string;
  statusReady: string;
  statusDegraded: string;
  statusOffline: string;
  statusChecking: string;
  kbReadyLabel: string;
  ollamaReadyLabel: string;
  welcomeTitle: string;
  welcomeLead: string;
  supportedSchemesTitle: string;
  suggestedTitle: string;
  inputPlaceholder: string;
  sendButton: string;
  processingTitle: string;
  processingNote: string;
  voiceStart: string;
  voiceStop: string;
  voiceListening: string;
  voiceUnsupported: string;
  voicePrivacyNotice: string;
  speakAnswer: string;
  stopSpeaking: string;
  citationsTitle: string;
  clarificationsTitle: string;
  unresolvedTitle: string;
  warningsTitle: string;
  limitationsTitle: string;
  rulesBreakdownTitle: string;
  openOfficialSource: string;
  sessionActiveLabel: string;
  themeLight: string;
  themeDark: string;
  docsCountSuffix: string;
}

export const UI_COPY: Record<UiLanguage, UiCopy> = {
  en: {
    appTitle: "Yojana Evidence Assistant",
    appSubtitle: "Adapted Reasoning RAG — Verified Official Scheme Lookup & Eligibility Check",
    affiliationNotice:
      "Independent academic research assistant. Not an official Government of India portal.",
    privacyNotice:
      "Conversation state is kept in memory only and cleared on reset. Never enter Aadhaar or bank account numbers.",
    newChat: "New Chat",
    resetSession: "Reset Session",
    retryReadiness: "Refresh Status",
    statusReady: "Backend Ready",
    statusDegraded: "Degraded Mode",
    statusOffline: "Backend Unreachable",
    statusChecking: "Checking Status...",
    kbReadyLabel: "Official KB",
    ollamaReadyLabel: "Local LLM",
    welcomeTitle: "Ask about Indian Welfare Schemes with Verified Official Citations",
    welcomeLead:
      "Every answer separates confirmed official rules and citations from unresolved gaps — refusing cleanly rather than guessing when documentary evidence is insufficient.",
    supportedSchemesTitle: "Knowledge-Base Coverage (5 Verified Central Schemes)",
    suggestedTitle: "Try a Question (English, Hindi, or Hinglish)",
    inputPlaceholder:
      "Ask in English, हिन्दी, or Hinglish (e.g., PM-Kisan, Ayushman Bharat, Mudra, PMAY-G, Sukanya Samriddhi)...",
    sendButton: "Send",
    processingTitle: "Verifying claims against official documents...",
    processingNote:
      "Running local BGE-M3 retrieval, Qwen2.5-3B reasoning, and deterministic rules (CPU inference typically takes 30–90s; elapsed time shown honestly).",
    voiceStart: "Voice Input",
    voiceStop: "Stop Listening",
    voiceListening: "Listening...",
    voiceUnsupported: "Browser voice recognition unavailable",
    voicePrivacyNotice:
      "Browser speech recognition may use browser/cloud speech services (not strictly offline); transcript stays editable before sending.",
    speakAnswer: "Read Aloud",
    stopSpeaking: "Stop Speech",
    citationsTitle: "Verified Official Sources",
    clarificationsTitle: "Clarification Needed to Continue",
    unresolvedTitle: "Unresolved Points & Conflicting Evidence Notes",
    warningsTitle: "System Warnings",
    limitationsTitle: "Ruleset Scope Limitations",
    rulesBreakdownTitle: "Rule-by-Rule Evaluation",
    openOfficialSource: "Official Document",
    sessionActiveLabel: "Session",
    themeLight: "Light",
    themeDark: "Dark",
    docsCountSuffix: "official PDFs",
  },
  hi: {
    appTitle: "योजना साक्ष्य सहायक",
    appSubtitle: "Adapted Reasoning RAG — सत्यापित सरकारी दस्तावेज एवं पात्रता जांच",
    affiliationNotice:
      "यह एक स्वतंत्र शैक्षणिक शोध सहायक है, भारत सरकार का आधिकारिक पोर्टल नहीं है।",
    privacyNotice:
      "सत्र केवल अस्थायी मेमोरी में रहता है। कृपया आधार संख्या या बैंक खाता विवरण साझा न करें।",
    newChat: "नई बातचीत",
    resetSession: "सत्र रीसेट",
    retryReadiness: "स्थिति जांचें",
    statusReady: "बैकएंड तैयार",
    statusDegraded: "सीमित स्थिति",
    statusOffline: "बैकएंड अनुपलब्ध",
    statusChecking: "जांच जारी...",
    kbReadyLabel: "दस्तावेज कोष",
    ollamaReadyLabel: "लोकल मॉडल",
    welcomeTitle: "सत्यापित सरकारी प्रमाणों के साथ योजनाओं के बारे में पूछें",
    welcomeLead:
      "हर उत्तर में सत्यापित नियम और असत्यापित/अपूर्ण बिंदु स्पष्ट रूप से अलग दिखाए जाते हैं; पर्याप्त साक्ष्य न होने पर सिस्टम अनुमान नहीं लगाता।",
    supportedSchemesTitle: "सत्यापित योजनाएं (5 केंद्रीय योजनाएं)",
    suggestedTitle: "उदाहरण प्रश्न (English, हिन्दी या Hinglish)",
    inputPlaceholder:
      "English, हिन्दी या Hinglish में अपना प्रश्न लिखें (जैसे पीएम-किसान, आयुष्मान, मुद्रा, सुकन्या समृद्धि)...",
    sendButton: "भेजें",
    processingTitle: "आधिकारिक दस्तावेजों से साक्ष्य सत्यापित किए जा रहे हैं...",
    processingNote:
      "लोकल CPU पर BGE-M3 खोज और Qwen2.5-3B जांच में 30–90 सेकंड लग सकते हैं।",
    voiceStart: "बोलकर लिखें",
    voiceStop: "रिकॉर्डिंग रोकें",
    voiceListening: "सुन रहा है...",
    voiceUnsupported: "इस ब्राउज़र में वॉइस इनपुट उपलब्ध नहीं है",
    voicePrivacyNotice:
      "ब्राउज़र की वॉइस पहचान ऑनलाइन सेवा का उपयोग कर सकती है (पूर्णतः ऑफलाइन नहीं); भेजने से पहले आप पाठ सुधार सकते हैं।",
    speakAnswer: "सुनें",
    stopSpeaking: "रोकें",
    citationsTitle: "सत्यापित आधिकारिक स्रोत",
    clarificationsTitle: "जांच आगे बढ़ाने के लिए आवश्यक जानकारी",
    unresolvedTitle: "असत्यापित / अपूर्ण बिंदु एवं विरोधाभास",
    warningsTitle: "सिस्टम चेतावनियां",
    limitationsTitle: "नियमों की सीमाएं",
    rulesBreakdownTitle: "नियम-वार जांच विवरण",
    openOfficialSource: "आधिकारिक दस्तावेज",
    sessionActiveLabel: "सत्र",
    themeLight: "हल्का",
    themeDark: "गहरा",
    docsCountSuffix: "आधिकारिक PDF",
  },
  hinglish: {
    appTitle: "Yojana Evidence Assistant",
    appSubtitle: "Adapted Reasoning RAG — Verified Official Rules & Eligibility Helper",
    affiliationNotice:
      "Yeh ek academic research assistant hai, Bharat Sarkar ka official portal nahi hai.",
    privacyNotice:
      "Chat data sirf session memory mein rehta hai aur reset par clear ho jata hai. Aadhaar ya bank details mat daalein.",
    newChat: "New Chat",
    resetSession: "Reset Session",
    retryReadiness: "Status Refresh",
    statusReady: "Backend Ready",
    statusDegraded: "Degraded Mode",
    statusOffline: "Backend Offline",
    statusChecking: "Checking...",
    kbReadyLabel: "Official KB",
    ollamaReadyLabel: "Local LLM",
    welcomeTitle: "Verified Sarkari Citations ke Saath Scheme Jankari Payein",
    welcomeLead:
      "Har jawab verified evidence aur unresolved points ko alag dikhata hai — bina pakke saboot ke kabhi guess nahi karta.",
    supportedSchemesTitle: "Verified Schemes (5 Central Govt Schemes)",
    suggestedTitle: "Sample Questions Try Karein (EN / HI / Hinglish)",
    inputPlaceholder:
      "English, Hindi ya Hinglish mein poochein (e.g., PM-Kisan, Ayushman Bharat, Mudra, PMAY-G, Sukanya)...",
    sendButton: "Send",
    processingTitle: "Official documents aur eligibility rules check ho rahe hain...",
    processingNote:
      "Local CPU par BGE-M3 aur Qwen2.5-3B run hone mein 30–90 seconds lag sakte hain.",
    voiceStart: "Mic Input",
    voiceStop: "Stop Mic",
    voiceListening: "Sun raha hai...",
    voiceUnsupported: "Browser voice recognition supported nahi hai",
    voicePrivacyNotice:
      "Browser speech recognition cloud service use kar sakti hai (strictly offline nahi); send karne se pehle transcript edit kar sakte hain.",
    speakAnswer: "Sunayein",
    stopSpeaking: "Band Karein",
    citationsTitle: "Verified Official Citations",
    clarificationsTitle: "Eligibility Check ke Liye Zaroori Sawal",
    unresolvedTitle: "Unresolved Points aur Conflicts",
    warningsTitle: "Warnings",
    limitationsTitle: "Coverage Limitations",
    rulesBreakdownTitle: "Rule-by-Rule Evaluation",
    openOfficialSource: "Official PDF",
    sessionActiveLabel: "Session",
    themeLight: "Light",
    themeDark: "Dark",
    docsCountSuffix: "official PDFs",
  },
};
