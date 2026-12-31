// @ts-check
/** Every word on the call page, in both languages. */

/** @typedef {"ar" | "en"} Language */

export const TEXT = {
  en: {
    dir: "ltr",
    title: "Talk to Alat",
    intro: "Ask about our sectors, partnerships, careers and news, in Arabic or English.",
    start: "Start talking",
    again: "Start a new conversation",
    recorded: "Conversations are recorded so Alat can improve its answers.",
    switchTo: "العربية",
    settings: "Settings",
    dashboard: "Dashboard",
    signOut: "Sign out",
    mute: "Mute",
    unmute: "Unmute",
    end: "End",
    conversation: "Conversation",
    you: "You",
    interrupted: "You interrupted here",
    askLabel: "Type a question",
    send: "Send",
    tryAsking: "Or start with a question",
    openPage: "Open page",
    newTab: "opens in a new tab",
    suggestions: [
      "What does Alat make?",
      "How do I apply for a job?",
      "How can my company partner with Alat?",
      "What are you building with Lenovo?",
      "How do I become a supplier?",
    ],
    state: {
      connecting: () => "Connecting",
      listening: () => "Go ahead, I'm listening",
      "user-speaking": () => "Listening to you",
      processing: () => "One moment",
      "ai-speaking": (/** @type {string} */ name) => `${name} is speaking`,
      muted: () => "Your microphone is muted",
      typing: () => "Type your question",
    },
    ended: { visitor: "Conversation ended", farewell: "Conversation ended", time_limit: "This conversation reached its time limit" },
    errors: {
      unreachable: "The assistant can't be reached. Check your connection and try again.",
      dropped: "The connection was lost. Start again to continue.",
      busy: "All lines are busy. Try again in a few minutes.",
      "not-allowed": "Your access has expired. Reload the page and sign in again.",
    },
    micBlocked: "The microphone is blocked, so type your questions. To talk, allow the microphone for this page and start again.",
    voiceFailed: {
      browser:
        "Your browser couldn't connect to the voice service, which only works inside Saudi Arabia, so replies appear as text. If you use a VPN, turn it off.",
      server: "The voice isn't working right now, so replies appear as text.",
    },
    missingKeys: (/** @type {string} */ keys) => `Calls won't work until these are set in .env: ${keys}`,
    voice: "Assistant's voice",
    voiceHint: "The assistant introduces itself by this name.",
    microphone: "Microphone",
    microphoneHint: "Used from your next conversation.",
    speaker: "Speaker",
    systemDefault: "System default",
    gate: "Ignore background noise",
    gateHint: "Sounds quieter than this level are not sent.",
    gateOff: "Off",
    done: "Done",
  },
  ar: {
    dir: "rtl",
    title: "تحدث مع آلات",
    intro: "اسأل عن قطاعاتنا وشراكاتنا والوظائف والأخبار، بالعربية أو الإنجليزية.",
    start: "ابدأ الحديث",
    again: "ابدأ محادثة جديدة",
    recorded: "تُسجَّل المحادثات لتحسين إجابات آلات.",
    switchTo: "English",
    settings: "الإعدادات",
    dashboard: "لوحة المتابعة",
    signOut: "تسجيل الخروج",
    mute: "كتم الصوت",
    unmute: "إلغاء الكتم",
    end: "إنهاء",
    conversation: "المحادثة",
    you: "أنت",
    interrupted: "قاطعت هنا",
    askLabel: "اكتب سؤالك",
    send: "إرسال",
    tryAsking: "أو ابدأ بسؤال",
    openPage: "افتح الصفحة",
    newTab: "تفتح في تبويب جديد",
    suggestions: [
      "ماذا تصنع آلات؟",
      "كيف أقدّم على وظيفة؟",
      "كيف تصبح شركتي شريكاً لآلات؟",
      "ما مشروعكم مع لينوفو؟",
      "كيف أسجّل كمورّد؟",
    ],
    state: {
      connecting: () => "جارٍ الاتصال",
      listening: () => "تفضل، أسمعك",
      "user-speaking": () => "أستمع إليك",
      processing: () => "لحظة من فضلك",
      "ai-speaking": (/** @type {string} */ name, /** @type {boolean} */ female) => `${name} ${female ? "تتحدث" : "يتحدث"}`,
      muted: () => "الميكروفون مكتوم",
      typing: () => "اكتب سؤالك",
    },
    ended: { visitor: "انتهت المحادثة", farewell: "انتهت المحادثة", time_limit: "وصلت المحادثة إلى حدها الزمني" },
    errors: {
      unreachable: "تعذّر الوصول إلى المساعد. تحقق من اتصالك ثم حاول مجدداً.",
      dropped: "انقطع الاتصال. ابدأ من جديد للمتابعة.",
      busy: "جميع الخطوط مشغولة. حاول بعد بضع دقائق.",
      "not-allowed": "انتهت صلاحية الدخول. حدّث الصفحة وسجّل الدخول مجدداً.",
    },
    micBlocked: "الميكروفون محظور، فاكتب أسئلتك. للحديث، اسمح للصفحة باستخدام الميكروفون ثم ابدأ من جديد.",
    voiceFailed: {
      browser:
        "تعذّر على متصفحك الاتصال بخدمة الصوت، وهي تعمل داخل السعودية فقط، لذلك تظهر الردود مكتوبة. إذا كنت تستخدم VPN فأوقفه.",
      server: "الصوت لا يعمل حالياً، لذلك تظهر الردود مكتوبة.",
    },
    missingKeys: (/** @type {string} */ keys) => `لن تعمل المحادثات حتى تُضبط هذه المفاتيح في ملف ‎.env: ${keys}`,
    voice: "صوت المساعد",
    voiceHint: "يعرّف المساعد بنفسه بهذا الاسم.",
    microphone: "الميكروفون",
    microphoneHint: "يُستخدم من المحادثة القادمة.",
    speaker: "السماعة",
    systemDefault: "الجهاز الافتراضي",
    gate: "تجاهل ضوضاء المكان",
    gateHint: "لا تُرسل الأصوات الأخفض من هذا المستوى.",
    gateOff: "معطّل",
    done: "تم",
  },
};

/** The language to open in: the link's, then the last one chosen, then the server's.
 *  @param {string} [fallback] @returns {Language} */
export function initialLanguage(fallback = "ar") {
  const asked = new URLSearchParams(location.search).get("lang") || read("alat.language", "") || fallback;
  return asked === "en" ? "en" : "ar";
}

/** localStorage, which throws in some private windows and embedded frames.
 *  @param {string} key @param {string} fallback */
export function read(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

/** @param {string} key @param {string} value */
export function write(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* The choice lasts for this visit only. */
  }
}
