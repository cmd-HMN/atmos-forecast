import { useEffect, useState, type CSSProperties } from "react";

interface WindowFacade {
  xStart: number;
  yStart: number;
  cols: number;
  rows: number;
}

interface WindowLight {
  x: number;
  y: number;
  mode: "steady" | "switch";
  style: CSSProperties;
  slot?: number;
  initiallyOn?: boolean;
}

const WINDOW_WIDTH = 3.5;
const WINDOW_HEIGHT = 5.5;
const COL_STEP = 7;
const ROW_STEP = 9;

// Grids aligned with the aw-sky-windows pattern on each visible facade.
const WINDOW_FACADES: WindowFacade[] = [
  { xStart: 1.5, yStart: 163.5, cols: 8, rows: 4 }, // foreground left block
  { xStart: 106.5, yStart: 64.5, cols: 3, rows: 5 }, // left-center tower (above roof)
  { xStart: 183.5, yStart: 100.5, cols: 4, rows: 11 }, // right block
  { xStart: 211.5, yStart: 73.5, cols: 3, rows: 7 }, // tall right tower (above lower block)
  { xStart: 232.5, yStart: 136.5, cols: 5, rows: 7 }, // back right block
  { xStart: 211.5, yStart: 145.5, cols: 3, rows: 6 }, // right lower block
];

/** Deterministic seeded PRNG so window lights are stable across renders. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function createWindowLights(): WindowLight[] {
  const random = mulberry32(0x5eeda11);
  const lights: WindowLight[] = [];
  let slot = 0;
  for (const facade of WINDOW_FACADES) {
    for (let col = 0; col < facade.cols; col += 1) {
      for (let row = 0; row < facade.rows; row += 1) {
        const roll = random();
        // Roughly a third of the rooms stay dark.
        if (roll < 0.34) continue;
        const x = facade.xStart + col * COL_STEP;
        const y = facade.yStart + row * ROW_STEP;
        if (roll < 0.64) {
          // Steady lights: on, never switch.
          const opacity = 0.28 + random() * 0.5;
          lights.push({
            x,
            y,
            mode: "steady",
            style: { "--win-opacity": opacity.toFixed(2) } as CSSProperties,
          });
        } else {
          // Switchable lights: toggled occasionally by the timer below.
          const opacity = 0.55 + random() * 0.4;
          lights.push({
            x,
            y,
            mode: "switch",
            slot: slot++,
            initiallyOn: random() < 0.5,
            style: { "--win-on": opacity.toFixed(2) } as CSSProperties,
          });
        }
      }
    }
  }
  return lights;
}

const WINDOW_LIGHTS = createWindowLights();
const SWITCH_SLOTS = WINDOW_LIGHTS.filter(
  (light) => light.mode === "switch",
).map((light) => light.slot as number);

export function Skyline() {
  const [litSlots, setLitSlots] = useState<Set<number>>(
    () =>
      new Set(
        WINDOW_LIGHTS.filter(
          (light) => light.mode === "switch" && light.initiallyOn,
        ).map((light) => light.slot as number),
      ),
  );

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let timer: number | undefined;
    let cancelled = false;
    const random = mulberry32(0x9e3779b9);

    const schedule = () => {
      timer = window.setTimeout(
        () => {
          if (cancelled) return;
          const toggleCount = 2 + Math.floor(random() * 3);
          const toggles: number[] = [];
          let attempts = 0;
          while (toggles.length < toggleCount && attempts < 24) {
            attempts += 1;
            const slot =
              SWITCH_SLOTS[Math.floor(random() * SWITCH_SLOTS.length)];
            if (slot === undefined || toggles.includes(slot)) continue;
            toggles.push(slot);
          }
          setLitSlots((current) => {
            const next = new Set(current);
            for (const slot of toggles) {
              if (next.has(slot)) next.delete(slot);
              else next.add(slot);
            }
            return next;
          });
          schedule();
        },
        2200 + random() * 2800,
      );
    };
    schedule();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  return (
    <div className="skyline" aria-hidden="true">
      <svg viewBox="0 0 320 300" preserveAspectRatio="xMidYMax meet">
        <defs>
          <pattern
            id="aw-sky-windows"
            width="7"
            height="9"
            patternUnits="userSpaceOnUse"
          >
            <rect
              x="1.5"
              y="1.5"
              width="3.5"
              height="5.5"
              fill="#1e293b"
              opacity="0.5"
            />
          </pattern>
          <pattern
            id="aw-sky-stripes"
            width="8"
            height="7"
            patternUnits="userSpaceOnUse"
          >
            <rect
              x="0"
              y="1.5"
              width="8"
              height="3"
              fill="#334155"
              opacity="0.45"
            />
          </pattern>
          <pattern
            id="aw-sky-bars"
            width="6"
            height="10"
            patternUnits="userSpaceOnUse"
          >
            <rect
              x="0"
              y="2"
              width="6"
              height="2"
              fill="#cbd5e1"
              opacity="0.35"
            />
          </pattern>
        </defs>

        <g transform="translate(-40 0) scale(1.55)">
          <circle cx="190" cy="78" r="40" fill="#cbd5e1" opacity="0.28" />

          {/* back skyline */}
          <rect x="0" y="128" width="44" height="72" fill="#334155" />
          <rect x="26" y="98" width="22" height="102" fill="#475569" />
          <rect x="26" y="98" width="22" height="102" fill="url(#aw-sky-bars)" />

          {/* left-center tall tower, rising behind the mid-rise */}
          <rect x="113" y="34" width="2" height="28" fill="#64748b" />
          <rect x="109" y="46" width="10" height="16" fill="#64748b" />
          <rect x="103" y="62" width="22" height="138" fill="#475569" />
          <rect x="103" y="62" width="22" height="138" fill="url(#aw-sky-windows)" />
          <rect x="103" y="62" width="5" height="138" fill="#334155" opacity="0.5" />

          {/* right-center tall tower with spire */}
          <rect x="220" y="22" width="2" height="34" fill="#64748b" />
          <rect x="215" y="44" width="12" height="12" fill="#64748b" />
          <rect x="210" y="56" width="22" height="12" fill="#475569" />
          <rect x="207" y="68" width="28" height="132" fill="#475569" />
          <rect x="207" y="68" width="28" height="132" fill="url(#aw-sky-windows)" />
          <rect x="226" y="68" width="9" height="132" fill="#334155" opacity="0.5" />
          <rect x="212" y="60" width="18" height="2" fill="#334155" opacity="0.55" />
          <rect x="209" y="101" width="24" height="2" fill="#334155" opacity="0.4" />

          <rect x="230" y="132" width="34" height="68" fill="#334155" />
          <rect x="230" y="132" width="34" height="68" fill="url(#aw-sky-windows)" />

          {/* tall art-deco tower */}
          <rect x="72" y="0" width="3" height="32" fill="#94a3b8" />
          <rect x="68" y="30" width="12" height="12" fill="#94a3b8" />
          <rect x="63" y="42" width="22" height="14" fill="#94a3b8" />
          <polygon points="57,56 85,56 91,72 57,72" fill="#94a3b8" />
          <polygon points="74,56 85,56 91,72 74,72" fill="#64748b" />
          <rect x="50" y="72" width="27" height="128" fill="#94a3b8" />
          <rect x="77" y="72" width="24" height="128" fill="#64748b" />
          <rect x="56" y="76" width="3" height="118" fill="#1e293b" opacity="0.4" />
          <rect x="63" y="76" width="3" height="118" fill="#1e293b" opacity="0.4" />
          <rect x="70" y="76" width="3" height="118" fill="#1e293b" opacity="0.4" />
          <rect x="77" y="72" width="2" height="128" fill="#94a3b8" />
          <rect x="84" y="76" width="3" height="118" fill="#1e293b" opacity="0.45" />
          <rect x="91" y="76" width="3" height="118" fill="#1e293b" opacity="0.45" />
          <rect x="67" y="46" width="14" height="2" fill="#475569" opacity="0.7" />
          <rect x="62" y="60" width="24" height="2" fill="#475569" opacity="0.5" />

          {/* mid-rise with sloped roof and banded windows */}
          <polygon points="101,120 118,108 160,108 160,120" fill="#cbd5e1" opacity="0.6" />
          <rect x="101" y="120" width="59" height="80" fill="#cbd5e1" opacity="0.82" />
          <rect x="101" y="120" width="59" height="80" fill="url(#aw-sky-stripes)" />
          <rect x="101" y="120" width="11" height="80" fill="#64748b" />
          <rect x="126" y="108" width="3" height="12" fill="#64748b" />
          <rect x="142" y="108" width="3" height="12" fill="#64748b" />

          {/* slim tower with raised cap */}
          <rect x="168.5" y="56" width="2" height="14" fill="#64748b" />
          <rect x="164" y="70" width="10" height="8" fill="#64748b" />
          <rect x="160" y="78" width="18" height="122" fill="#64748b" />
          <rect x="160" y="78" width="18" height="122" fill="url(#aw-sky-bars)" />

          {/* right blocks */}
          <polygon points="180,96 192,84 208,84 208,96" fill="#94a3b8" />
          <rect x="180" y="96" width="28" height="104" fill="#94a3b8" />
          <rect x="180" y="96" width="28" height="104" fill="url(#aw-sky-windows)" />
          <rect x="208" y="140" width="26" height="60" fill="#64748b" />
          <rect x="208" y="140" width="26" height="60" fill="url(#aw-sky-windows)" />
          <rect x="234" y="158" width="32" height="42" fill="#475569" />
          <rect x="234" y="158" width="32" height="42" fill="url(#aw-sky-bars)" />

          {/* foreground base, extended past the viewBox so the skyline sits flush */}
          <rect x="0" y="156" width="58" height="44" fill="#475569" />
          <rect x="0" y="156" width="58" height="44" fill="url(#aw-sky-windows)" />
          <rect x="58" y="174" width="88" height="26" fill="#1e293b" opacity="0.45" />
          <rect x="252" y="160" width="68" height="40" fill="#334155" />
          <rect x="252" y="160" width="68" height="40" fill="url(#aw-sky-bars)" />
          <rect x="0" y="186" width="320" height="14" fill="#0f172a" opacity="0.5" />

          {/* lit windows, randomly on / off / flickering */}
          <g className="skyline__lights">
            {WINDOW_LIGHTS.map((light, index) => {
              const isOn =
                light.mode === "switch" &&
                light.slot !== undefined &&
                litSlots.has(light.slot);
              return (
                <rect
                  key={`${light.x}-${light.y}-${index}`}
                  className={`skyline__light skyline__light--${light.mode}${isOn ? " is-on" : ""}`}
                  x={light.x}
                  y={light.y}
                  width={WINDOW_WIDTH}
                  height={WINDOW_HEIGHT}
                  style={light.style}
                />
              );
            })}
          </g>
        </g>
      </svg>
    </div>
  );
}
