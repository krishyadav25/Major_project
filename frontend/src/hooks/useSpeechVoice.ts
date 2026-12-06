import { useCallback, useEffect, useRef, useState } from "react";

export type VoiceRecognitionLang = "en-IN" | "hi-IN";

interface BrowserSpeechRecognitionEvent {
  results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal?: boolean }>;
}

interface BrowserSpeechRecognitionErrorEvent {
  error: string;
}

interface BrowserSpeechRecognition {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((ev: BrowserSpeechRecognitionEvent) => void) | null;
  onerror: ((ev: BrowserSpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionCtor = new () => BrowserSpeechRecognition;

interface WindowWithSpeech extends Window {
  SpeechRecognition?: SpeechRecognitionCtor;
  webkitSpeechRecognition?: SpeechRecognitionCtor;
}

export interface SpeechCapability {
  recognitionSupported: boolean;
  synthesisSupported: boolean;
}

export function detectBrowserSpeechSupport(): SpeechCapability {
  if (typeof window === "undefined") {
    return { recognitionSupported: false, synthesisSupported: false };
  }
  const win = window as WindowWithSpeech;
  const recognitionSupported = Boolean(win.SpeechRecognition || win.webkitSpeechRecognition);
  const synthesisSupported =
    "speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined";
  return { recognitionSupported, synthesisSupported };
}

export function useSpeechVoice(onTranscript: (text: string) => void) {
  const [support] = useState<SpeechCapability>(() => detectBrowserSpeechSupport());
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const [voiceLang, setVoiceLang] = useState<VoiceRecognitionLang>("en-IN");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);

  const stopListening = useCallback(() => {
    try {
      recognitionRef.current?.stop();
    } catch {
      // Ignore already-stopped instance
    }
    setIsListening(false);
  }, []);

  const stopSpeaking = useCallback(() => {
    if (support.synthesisSupported) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
    setSpeakingMessageId(null);
  }, [support.synthesisSupported]);

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.abort();
      } catch {
        // Ignore cleanup errors
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const startListening = useCallback(() => {
    if (!support.recognitionSupported) {
      setVoiceError("Browser speech recognition is not available in this browser.");
      return;
    }

    setVoiceError(null);
    const win = window as WindowWithSpeech;
    const Ctor = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!Ctor) {
      setVoiceError("Speech recognition interface unavailable.");
      return;
    }

    try {
      recognitionRef.current?.abort();
    } catch {
      // Ignore
    }

    const recognition = new Ctor();
    recognition.lang = voiceLang;
    recognition.interimResults = true;
    recognition.continuous = false;

    recognition.onresult = (event) => {
      const parts: string[] = [];
      for (let i = 0; i < event.results.length; i += 1) {
        const item = event.results[i]?.[0]?.transcript;
        if (item) {
          parts.push(item.trim());
        }
      }
      const joined = parts.join(" ").trim();
      if (joined) {
        onTranscript(joined);
      }
    };

    recognition.onerror = (event) => {
      const map: Record<string, string> = {
        "not-allowed": "Microphone permission denied. Enable mic access in browser settings.",
        "service-not-allowed": "Speech service blocked by browser policy.",
        "no-speech": "No speech detected. Try speaking closer to the microphone.",
        "audio-capture": "No working microphone device was detected.",
        network: "Browser speech service network error occurred.",
      };
      setVoiceError(map[event.error] ?? `Speech recognition stopped (${event.error}).`);
      setIsListening(false);
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
      setIsListening(true);
    } catch {
      setVoiceError("Unable to start microphone capture.");
      setIsListening(false);
    }
  }, [onTranscript, support.recognitionSupported, voiceLang]);

  const speakText = useCallback(
    (messageId: string, text: string, langCode: string) => {
      if (!support.synthesisSupported) {
        setVoiceError("Browser text-to-speech synthesis is unavailable.");
        return;
      }
      setVoiceError(null);
      window.speechSynthesis.cancel();

      const cleaned = text.replace(/\[CIT-\d+\]/g, "").trim();
      if (!cleaned) {
        return;
      }

      const utterance = new SpeechSynthesisUtterance(cleaned);
      utterance.lang = langCode === "hi" ? "hi-IN" : "en-IN";
      utterance.onend = () => {
        setIsSpeaking(false);
        setSpeakingMessageId(null);
      };
      utterance.onerror = () => {
        setIsSpeaking(false);
        setSpeakingMessageId(null);
      };

      setIsSpeaking(true);
      setSpeakingMessageId(messageId);
      window.speechSynthesis.speak(utterance);
    },
    [support.synthesisSupported],
  );

  return {
    support,
    isListening,
    isSpeaking,
    speakingMessageId,
    voiceLang,
    voiceError,
    setVoiceLang,
    startListening,
    stopListening,
    speakText,
    stopSpeaking,
  };
}
