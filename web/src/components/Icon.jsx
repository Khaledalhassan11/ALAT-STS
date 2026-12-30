// @ts-check
const PATHS = {
  mic: "M12 3a3 3 0 0 0-3 3v5a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM6 11a6 6 0 0 0 12 0M12 17v4",
  micOff: "M9 9v2a3 3 0 0 0 4.6 2.5M15 10V6a3 3 0 0 0-5.7-1.3M6 11a6 6 0 0 0 9.4 4.9M18 11a6 6 0 0 1-.6 2.6M12 17v4M4 4l16 16",
  end: "M6 6l12 12M18 6L6 18",
  settings: "M4 7h9M17 7h3M4 17h3M11 17h9M13 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0M7 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
  dashboard: "M5 20V11M12 20V4M19 20v-6",
  signOut: "M10 20H5V4h5M14 8l4 4-4 4M18 12H9",
  external: "M10 5H5v14h14v-5M14 4h6v6M20 4l-9 9",
};

/** @param {{ name: keyof typeof PATHS, className?: string }} props */
export function Icon({ name, className = "h-5 w-5" }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden className={`shrink-0 ${className}`} fill="none" stroke="currentColor"
         strokeWidth="1.8" strokeLinecap="square" strokeLinejoin="miter">
      <path d={PATHS[name]} />
    </svg>
  );
}
