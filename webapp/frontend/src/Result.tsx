import { useState, type ReactNode } from "react";
import { CLASS_LABELS, CLASSES, percent, type Prediction, type Schema } from "./api";
import { Mark, Triangle, type MarkName } from "./Triangle";

const MODEL_NAMES: Record<MarkName, string> = {
  combined: "Combined",
  clinical: "Clinical alone",
  mri: "MRI alone",
  genetic: "Genetics alone",
};

/** The answer: stays in view while the form is edited. */
export function Summary(props: {
  result: Prediction;
  previous: Prediction | null;
  stale: boolean;
  inputCount: number;
  children?: ReactNode;
}) {
  const { result, previous, stale, inputCount } = props;
  const mostlyBlank = result.missing.length > inputCount / 2;
  return (
    <div className={stale ? "result stale" : "result"}>
      <div aria-live="polite">
        <p className="eyebrow">{stale ? "Values changed. Select Classify to update." : "Most likely"}</p>
        <h2 className={`answer class-${result.predicted}`}>{CLASS_LABELS[result.predicted]}</h2>
        {previous && previous.predicted !== result.predicted && (
          <p className="hint">Previously {CLASS_LABELS[previous.predicted].toLowerCase()}</p>
        )}
      </div>

      <dl className="chances">
        {CLASSES.map((c) => (
          <div key={c} className={c === result.predicted ? "leading" : undefined}>
            <dt>{CLASS_LABELS[c]}</dt>
            <dd>{percent(result.probabilities[c])}</dd>
            <i aria-hidden="true">
              <b className={`fill-${c}`} style={{ width: percent(result.probabilities[c], 1) }} />
            </i>
          </div>
        ))}
      </dl>

      {props.children}

      {(result.mri_missing || result.missing.length > 0 || result.warnings.length > 0) && (
        <div className="caveats">
          {result.warnings.map((w) => <p key={w}><strong>{w}</strong></p>)}
          {mostlyBlank && (
            <p>
              <strong>Most test scores are blank.</strong> Treat this as much less reliable than
              the accuracy on the Performance page.
            </p>
          )}
          {result.mri_missing && <p>No MRI, so typical measurements were used in its place.</p>}
          {result.missing.length > 0 && (
            <details>
              <summary>
                {result.missing.length} {result.missing.length === 1 ? "input was" : "inputs were"} blank
              </summary>
              <p>
                Handled as in training: filled with the training median, except in the boosting
                model, which accepts blanks. {result.missing.join(", ")}.
              </p>
            </details>
          )}
        </div>
      )}
    </div>
  );
}

/** The reasons behind it, below the form. */
export function Details({ result, previous, stale }: {
  result: Prediction;
  previous: Prediction | null;
  stale: boolean;
}) {
  const rows = [
    { name: "combined" as MarkName, predicted: result.predicted, probabilities: result.probabilities },
    ...(["clinical", "mri", "genetic"] as const).map(
      (name) => result.modalities.find((m) => m.name === name)!,
    ),
  ];
  const strongest = result.influences.slice(0, 7);
  // At least 10 points across, so tiny effects look tiny.
  const widest = Math.max(0.1, ...strongest.map((i) => Math.abs(i.change)));

  return (
    <div className={stale ? "reasons stale" : "reasons"}>
      <section className="card influences">
        <h2>What moved this prediction</h2>
        <p className="hint">
          Change in the {result.predicted} probability compared with a typical value for that
          input, one at a time. This describes the model, not the cause of disease.
          {Math.abs(strongest[0].change) < 0.05 &&
            " No single input mattered much here: the result rests on many inputs agreeing."}
        </p>
        <ul>
          {strongest.map((item) => {
            const width = `${(Math.abs(item.change) / widest) * 50}%`;
            const points = Math.round(item.change * 100);
            const size = points === 0 ? "under 1 pt" : `${points > 0 ? "+" : "−"}${Math.abs(points)} pts`;
            return (
              <li key={item.label}>
                <div className="influence-name">
                  <strong>{item.label}</strong>
                  <span>{item.value} (typical {item.typical})</span>
                </div>
                <div className="bar" aria-hidden="true">
                  <i className={item.change < 0 ? "against" : "toward"} style={{ width }} />
                </div>
                <span className="points">{size}</span>
              </li>
            );
          })}
        </ul>
      </section>

      <section className="card">
        <h2>What each kind of data says</h2>
        <table className="models">
          <thead>
            <tr>
              <th scope="col">Model</th>
              {CLASSES.map((c) => <th key={c} scope="col">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name} className={row.name === "combined" ? "combined" : undefined}>
                <th scope="row">
                  <svg className="key" viewBox="-12 -12 24 24" aria-hidden="true"><Mark name={row.name} /></svg>
                  {MODEL_NAMES[row.name]}
                </th>
                {row.probabilities ? (
                  CLASSES.map((c) => (
                    <td key={c} className={c === row.predicted ? `top class-${c}` : undefined}>
                      {percent(row.probabilities![c])}
                    </td>
                  ))
                ) : (
                  <td colSpan={3} className="none">No MRI</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
        <figure>
          <Triangle prediction={result} previous={previous} />
          <figcaption>
            The closer a mark is to a corner, the surer that model is.
            {previous && " The dashed line starts at your previous result."}
          </figcaption>
        </figure>
      </section>
    </div>
  );
}

export function Slices({ caseId, schema }: { caseId: number; schema: Schema }) {
  const [slice, setSlice] = useState(3);
  return (
    <section className="card scans">
      <div className="scans-head">
        <h2>MRI slices</h2>
        <label>
          Slice {slice} of {schema.slices_per_view}
          <input
            type="range"
            min="1"
            max={schema.slices_per_view}
            value={slice}
            onChange={(e) => setSlice(Number(e.target.value))}
          />
        </label>
      </div>
      <div className="scan-row">
        {schema.views.map((view) => (
          <figure key={view}>
            <img
              src={`/api/cases/${caseId}/slices/${view}/${slice}`}
              alt={`${view} MRI, slice ${slice}`}
              width="224"
              height="224"
            />
            <figcaption>{view}</figcaption>
          </figure>
        ))}
      </div>
      <p className="hint">
        For illustration. The model reads FreeSurfer measurements taken from this scan, not
        the pictures.
      </p>
    </section>
  );
}
