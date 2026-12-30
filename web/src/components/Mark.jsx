// @ts-check
/** The voice of the page: the chevron of the logo's A, layered into a diamond.
 *  The upper half opens when Alat speaks, the lower half when the visitor does. */

const BAND = 15;
const FIRST = 76;
const STEP = 29;

// From the centre outwards, each layer sinking further into the navy.
const TEAL = ["#09dac5", "#09b5a7", "#088f8a", "#076a6d", "#064851"];
const SAND = ["#d9c59a", "#b5a786", "#918a72", "#6c6d5f", "#46524f"];
const REST = ["#175063", "#144658", "#113c4d", "#0d3343", "#0a2a39"];

/** @param {number} r @param {1 | -1} side */
function chevron(r, side) {
  const inner = r - BAND;
  return `M${-r} 0L0 ${-r * side}L${r} 0H${inner}L0 ${-inner * side}L${-inner} 0Z`;
}

/** @param {{ state: import("../lib/useCall.js").CallState, className?: string }} props */
export function Mark({ state, className = "" }) {
  const visitor = state === "listening" || state === "user-speaking";
  const quiet = state === "ended" || state === "error";
  return (
    <svg viewBox="-236 -236 472 472" aria-hidden className={`mark ${className}`} data-state={state}>
      {TEAL.map((teal, i) => {
        const style = /** @type {any} */ ({
          "--ring": i + 1,
          "--alat": teal,
          "--visitor": SAND[i],
          "--rest": REST[i],
          "--lift": `calc((${Array.from({ length: i + 1 }, (_, b) => `var(--bar${b}, 0)`).join(" + ")}) * 15px)`,
        });
        const r = FIRST + i * STEP;
        return (
          <g key={teal} style={style}>
            <path className="up" d={chevron(r, 1)} />
            <path className="down" d={chevron(r, -1)} />
          </g>
        );
      })}
      <path
        d="M0 -46L46 0L0 46L-46 0Z"
        fill={quiet ? REST[0] : visitor ? SAND[0] : TEAL[0]}
        style={/** @type {any} */ ({ "--ring": 0 })}
      />
      {state === "idle" && (
        <g fill="none" stroke="#031b27" strokeWidth="4" strokeLinecap="round">
          <rect x="-6.5" y="-19" width="13" height="23" rx="6.5" fill="#031b27" stroke="none" />
          <path d="M-13 -3a13 13 0 0 0 26 0M0 10v8" style={{ animation: "none", transition: "none" }} />
        </g>
      )}
    </svg>
  );
}

/** The logo's A on its own, which signs what the assistant says.
 *  @param {{ className?: string }} props */
export function Chevron({ className = "" }) {
  return (
    <svg viewBox="0 0 29 20" aria-hidden className={className} fill="currentColor">
      <path d="M14.4445 1.04157L0.75 14.4792L5.31611 18.9547L9.87838 14.4792L14.4445 10L19.0106 14.4792L23.5729 18.9547L28.139 14.4792L14.4445 1.04157Z" />
      <path d="M14.4445 18.9547L19.0106 14.4792H9.87838L14.4445 18.9547Z" />
    </svg>
  );
}
