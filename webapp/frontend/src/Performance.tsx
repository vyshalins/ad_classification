import { useEffect, useState, type CSSProperties } from "react";
import {
  api,
  CLASS_LABELS,
  CLASSES,
  messageOf,
  percent,
  type Metrics,
  type TierId,
} from "./api";

const TIER_NAMES: Record<TierId, string> = {
  inclusive: "All clinical tests",
  cognitive: "Without diagnostic tests",
  restricted: "No cognitive tests",
};
const TIER_IDS = Object.keys(TIER_NAMES) as TierId[];
const MAIN = "Combined (inclusive)";

const NAMES: Record<string, string> = {
  "Combined (inclusive)": "Combined, all clinical tests",
  "Combined (cognitive)": "Combined, without diagnostic tests",
  "Combined (restricted)": "Combined, no cognitive tests",
  Clinical: "Clinical alone, all tests",
  MRI: "MRI alone",
  Genetic: "Genetics alone",
};

const IMAGE_SOURCES = [
  ["scan", "Whole scan uploaded"],
  ["picture_coronal", "One front-view (coronal) picture"],
  ["picture_sagittal", "One side-view (sagittal) picture"],
  ["picture_axial", "One top-view (axial) picture"],
  ["none", "No MRI"],
];

export function Performance() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState("");
  const [shown, setShown] = useState(MAIN);

  useEffect(() => {
    api.metrics().then(setMetrics, (e) => setError(messageOf(e)));
  }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!metrics) return <p className="loading">Loading results…</p>;

  const find = (model: string) => metrics.test.find((row) => row.model === model)!;
  const main = find(MAIN);
  const clinical = find("Clinical");
  const matrix = metrics.confusion[shown];
  const total = metrics.confusion[MAIN].flat().reduce((a, b) => a + b, 0);
  const right = metrics.confusion[MAIN].reduce((sum, row, i) => sum + row[i], 0);
  const old = (model: string) => metrics.old.find((row) => row.model === model)!;
  const ordered = Object.keys(NAMES).map(find);

  return (
    <div className="page">
      <section className="headline">
        <h1>{percent(main.accuracy, 1)} of test participants classified correctly</h1>
        <p>
          The combined model was right for {right} of {total} people it had never seen. With a
          group this size, the 95% interval runs from {percent(main.accuracy_ci_low)} to{" "}
          {percent(main.accuracy_ci_high)}. Always answering MCI would score{" "}
          {percent(old("Majority baseline").accuracy, 1)}.
        </p>
        {clinical.accuracy >= main.accuracy && (
          <p>
            <strong>
              Clinical data alone scored {percent(clinical.accuracy, 1)}, so adding MRI and
              genetics did not improve on it.
            </strong>
          </p>
        )}
      </section>

      <section>
        <h2>Every model on the test set</h2>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Test results">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Accuracy</th>
                <th scope="col">95% interval</th>
                <th scope="col">Balanced accuracy</th>
                <th scope="col">Macro F1</th>
                {CLASSES.map((c) => <th key={c} scope="col">{c} found</th>)}
              </tr>
            </thead>
            <tbody>
              {ordered.map((row) => (
                <tr key={row.model} className={row.model === MAIN ? "main-row" : undefined}>
                  <th scope="row">{NAMES[row.model]}</th>
                  <td>{percent(row.accuracy, 1)}</td>
                  <td>{percent(row.accuracy_ci_low)} to {percent(row.accuracy_ci_high)}</td>
                  <td>{percent(row.balanced_accuracy, 1)}</td>
                  <td>{row.macro_f1.toFixed(3)}</td>
                  {CLASSES.map((c) => <td key={c}>{percent(row[`recall_${c}`])}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">
          “Found” is recall: of the people recorded with that diagnosis, the share the model
          identified.
        </p>
      </section>

      <div className="pair">
        <section>
          <h2>Where it goes wrong</h2>
          <label className="stacked">
            Model
            <select value={shown} onChange={(e) => setShown(e.target.value)}>
              {ordered.map((row) => (
                <option key={row.model} value={row.model}>{NAMES[row.model]}</option>
              ))}
            </select>
          </label>
          <table className="confusion">
            <thead>
              <tr>
                <td />
                <th colSpan={3} scope="colgroup">Predicted</th>
              </tr>
              <tr>
                <th scope="col">Recorded</th>
                {CLASSES.map((c) => <th key={c} scope="col">{c}</th>)}
              </tr>
            </thead>
            <tbody>
              {CLASSES.map((c, i) => {
                const size = matrix[i].reduce((a, b) => a + b, 0);
                return (
                  <tr key={c}>
                    <th scope="row" title={CLASS_LABELS[c]}>{c}</th>
                    {matrix[i].map((count, j) => (
                      <td
                        key={j}
                        className={i === j ? "correct" : undefined}
                        style={{ "--share": `${Math.round((count / size) * 70)}%` } as CSSProperties}
                      >
                        {count}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="hint">Number of people. Outlined cells are correct.</p>
        </section>

        <section>
          <h2>Before and after</h2>
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Test accuracy</th>
                <th scope="col">First version</th>
                <th scope="col">Now</th>
              </tr>
            </thead>
            <tbody>
              {([["Combined", "Fusion", MAIN], ["Clinical", "Clinical", "Clinical"],
                ["MRI", "MRI", "MRI"], ["Genetics", "Genetic", "Genetic"]] as const).map(
                ([label, before, after]) => (
                  <tr key={label}>
                    <th scope="row">{label}</th>
                    <td>{percent(old(before).accuracy, 1)}</td>
                    <td>{percent(find(after).accuracy, 1)}</td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
          <p className="hint">
            Most of the gain comes from adding cognitive test scores, which the first version
            did not use.
          </p>
        </section>
      </div>

      <section>
        <h2>What each kind of data adds</h2>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Effect of removing data">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Combined model</th>
                <th scope="col">Everything</th>
                <th scope="col">Without MRI</th>
                <th scope="col">Without genetics</th>
                <th scope="col">Without clinical</th>
              </tr>
            </thead>
            <tbody>
              {TIER_IDS.map((tier) => (
                <tr key={tier}>
                  <th scope="row">{TIER_NAMES[tier]}</th>
                  {["all", "without_mri", "without_genetic", "without_clinical"].map((key) => (
                    <td key={key}>{percent(metrics.ablation[tier][key], 1)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">
          Cross-validated accuracy on the 1,064 development participants, not test scores.
        </p>
      </section>

      <section>
        <h2>Uploaded MRI images</h2>
        <p>
          The results above use measurements made by FreeSurfer. When you upload an image, a
          neural network estimates those measurements instead, which is less exact. An image
          helps when there are no test scores, but adds nothing measurable once there are.
        </p>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Accuracy with uploaded images">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Test accuracy</th>
                <th scope="col">MRI alone</th>
                {[...TIER_IDS].reverse().map((tier) => <th key={tier} scope="col">{TIER_NAMES[tier]}</th>)}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">FreeSurfer measurements</th>
                {["MRI", "Combined (restricted)", "Combined (cognitive)", MAIN].map((model) => (
                  <td key={model}>{percent(find(model).accuracy, 1)}</td>
                ))}
              </tr>
              {IMAGE_SOURCES.map(([source, label]) => (
                <tr key={source}>
                  <th scope="row">{label}</th>
                  {["alone", "restricted", "cognitive", "inclusive"].map((model) => {
                    const row = metrics.images.find((r) => r.source === source && r.model === model);
                    return <td key={model}>{row ? percent(row.accuracy, 1) : "–"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">
          With {total} people, differences of a few points between rows can be chance.
        </p>
      </section>

      <section>
        <h2>Leakage checks</h2>
        <p>
          With the diagnoses shuffled, balanced accuracy fell to{" "}
          {percent(metrics.leakage.shuffled_labels_balanced_accuracy, 1)}, which is chance for
          three classes. That is the expected result when nothing leaks.
        </p>
        <p>
          Knowing only which values are missing gives{" "}
          {percent(metrics.leakage.missingness_only_accuracy, 1)} accuracy, against{" "}
          {percent(metrics.leakage.majority_accuracy, 1)} for always answering MCI. Some of the
          score may therefore reflect how the data was collected.
        </p>
      </section>
    </div>
  );
}
