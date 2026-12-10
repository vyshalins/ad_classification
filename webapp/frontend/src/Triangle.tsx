import { CLASS_LABELS, percent, type Prediction, type Probabilities } from "./api";

type Point = [number, number];

const CN: Point = [40, 300];
const MCI: Point = [210, 30];
const AD: Point = [380, 300];
const CENTRE: Point = [(CN[0] + MCI[0] + AD[0]) / 3, (CN[1] + MCI[1] + AD[1]) / 3];

const middle = (a: Point, b: Point): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const path = (...points: Point[]) => points.map((p) => p.join(",")).join(" ");
const place = (p: Probabilities): Point => [
  p.CN * CN[0] + p.MCI * MCI[0] + p.AD * AD[0],
  p.CN * CN[1] + p.MCI * MCI[1] + p.AD * AD[1],
];

export type MarkName = "combined" | "mri" | "genetic" | "clinical";

/** One shape per model, reused as the key in the results table. */
export function Mark({ name, at = [0, 0] }: { name: MarkName; at?: Point }) {
  const transform = `translate(${at[0]} ${at[1]})`;
  if (name === "combined") return <circle className="mark mark-combined" r="10" transform={transform} />;
  if (name === "mri")
    return <rect className="mark" x="-6" y="-6" width="12" height="12" transform={transform} />;
  if (name === "genetic")
    return <path className="mark" d="M0-8 8 0 0 8-8 0Z" transform={transform} />;
  return <path className="mark" d="M0-8 8 6H-8Z" transform={transform} />;
}

/** Each corner is certainty in one class; the shaded area shows which class wins. */
export function Triangle({
  prediction,
  previous,
}: {
  prediction: Prediction;
  previous: Prediction | null;
}) {
  const combined = place(prediction.probabilities);
  const before = previous && place(previous.probabilities);
  const summary = Object.entries(prediction.probabilities)
    .map(([name, value]) => `${name} ${percent(value)}`)
    .join(", ");

  return (
    <svg
      className="triangle"
      viewBox="0 0 420 340"
      role="img"
      aria-label={`Combined model: ${summary}. ${CLASS_LABELS[prediction.predicted]} is most likely.`}
    >
      <polygon className="region region-CN" points={path(CN, middle(CN, MCI), CENTRE, middle(CN, AD))} />
      <polygon className="region region-MCI" points={path(MCI, middle(CN, MCI), CENTRE, middle(MCI, AD))} />
      <polygon className="region region-AD" points={path(AD, middle(CN, AD), CENTRE, middle(MCI, AD))} />
      <polygon className="outline" points={path(CN, MCI, AD)} />
      <text className="corner" x={CN[0]} y="326" textAnchor="middle">CN</text>
      <text className="corner" x={MCI[0]} y="20" textAnchor="middle">MCI</text>
      <text className="corner" x={AD[0]} y="326" textAnchor="middle">AD</text>

      {before && (
        <>
          <line className="trail" x1={before[0]} y1={before[1]} x2={combined[0]} y2={combined[1]} />
          <circle className="ghost" cx={before[0]} cy={before[1]} r="8" />
        </>
      )}
      <Mark name="combined" at={combined} />
      {prediction.modalities.map(
        (m) => m.probabilities && <Mark key={m.name} name={m.name} at={place(m.probabilities)} />,
      )}
    </svg>
  );
}
