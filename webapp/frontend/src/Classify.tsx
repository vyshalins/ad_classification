import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  api,
  ApiError,
  CLASS_LABELS,
  CLASSES,
  messageOf,
  percent,
  type CaseSummary,
  type ClassName,
  type Field,
  type Prediction,
  type Schema,
  type TierId,
} from "./api";
import { Mark, Triangle, type MarkName } from "./Triangle";

const SECTIONS = [
  { id: "person", title: "Person" },
  { id: "diagnostic", title: "Tests close to the diagnosis" },
  { id: "cognitive", title: "Other cognitive tests" },
  { id: "exam", title: "Neurological exam" },
] as const;

const MODEL_NAMES: Record<MarkName, string> = {
  combined: "Combined",
  clinical: "Clinical alone",
  mri: "MRI alone",
  genetic: "Genetics alone",
};

type Values = Record<string, string>;

export function Classify() {
  const [schema, setSchema] = useState<Schema | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [tier, setTier] = useState<TierId>("inclusive");
  const [caseId, setCaseId] = useState<number | null>(null);
  const [values, setValues] = useState<Values>({});
  const [original, setOriginal] = useState<Values>({});
  const [result, setResult] = useState<Prediction | null>(null);
  const [previous, setPrevious] = useState<Prediction | null>(null);
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [diagnosis, setDiagnosis] = useState<ClassName | null>(null);
  const latest = useRef(0);
  const results = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.schema(), api.cases()])
      .then(([loadedSchema, loadedCases]) => {
        if (!active) return;
        setSchema(loadedSchema);
        setCases(loadedCases);
        void openCase(1, loadedSchema);
      })
      .catch((e) => active && setError(messageOf(e)));
    return () => {
      active = false;
    };
  }, []);

  async function classify(
    form: Schema,
    chosenTier: TierId,
    id: number | null,
    current: Values,
    compareWith: Prediction | null,
  ): Promise<boolean> {
    const used = new Set(form.tiers.find((t) => t.id === chosenTier)!.fields);
    const inputs: Record<string, number | null> = {};
    const problems: Record<string, string> = {};
    for (const field of form.fields) {
      if (!used.has(field.name)) continue;
      const text = (current[field.name] ?? "").trim();
      const value = text === "" ? null : Number(text);
      if (value !== null && !Number.isFinite(value)) problems[field.name] = "Enter a number.";
      inputs[field.name] = value;
    }
    setFieldErrors(problems);
    setError("");
    if (Object.keys(problems).length) {
      setError("Some values need attention.");
      return false;
    }

    const ticket = ++latest.current;
    setBusy(true);
    try {
      const next = await api.predict({
        tier: chosenTier,
        case_id: id,
        genotype: current.genotype ?? "",
        inputs,
      });
      if (ticket !== latest.current) return false;
      setPrevious(compareWith);
      setResult(next);
      setStale(false);
      return true;
    } catch (e) {
      if (ticket !== latest.current) return false;
      setError(messageOf(e));
      if (e instanceof ApiError) setFieldErrors(e.fields);
      return false;
    } finally {
      if (ticket === latest.current) setBusy(false);
    }
  }

  async function openCase(id: number, form: Schema) {
    const ticket = ++latest.current;
    setBusy(true);
    setError("");
    setFieldErrors({});
    try {
      const detail = await api.case(id);
      if (ticket !== latest.current) return;
      const loaded: Values = { genotype: detail.genotype };
      for (const [name, value] of Object.entries(detail.inputs)) {
        loaded[name] = value === null ? "" : String(value);
      }
      setCaseId(id);
      setValues(loaded);
      setOriginal(loaded);
      setDiagnosis(null);
      await classify(form, tier, id, loaded, null);
    } catch (e) {
      if (ticket !== latest.current) return;
      setError(messageOf(e));
      setBusy(false);
    }
  }

  function startBlank() {
    latest.current++;
    setBusy(false);
    setCaseId(null);
    setValues({});
    setOriginal({});
    setResult(null);
    setPrevious(null);
    setStale(false);
    setDiagnosis(null);
    setError("");
    setFieldErrors({});
  }

  if (!schema) {
    return error ? <p className="error" role="alert">{error}</p> : <p className="loading">Loading models…</p>;
  }

  const edited = Object.keys({ ...original, ...values }).some(
    (name) => (values[name] ?? "") !== (original[name] ?? ""),
  );
  const activeTier = schema.tiers.find((t) => t.id === tier)!;

  function change(name: string, value: string) {
    setValues((current) => ({ ...current, [name]: value }));
    setStale(true);
  }

  function changeTier(next: TierId) {
    setTier(next);
    if (result) void classify(schema!, next, caseId, values, null);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void classify(schema!, tier, caseId, values, result?.tier === tier ? result : null).then(
      (updated) => {
        // The form can be far below the result, so bring the answer into view.
        const panel = results.current;
        if (updated && panel && panel.getBoundingClientRect().top < 0) panel.scrollIntoView();
      },
    );
  }

  return (
    <>
      <section className="toolbar" aria-label="Choose what to classify">
        <label className="case-picker">
          Example
          <select
            value={caseId ?? ""}
            onChange={(e) => e.target.value && void openCase(Number(e.target.value), schema)}
          >
            {caseId === null && <option value="">None, values entered by hand</option>}
            {cases.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}, {c.age}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={startBlank}>Enter by hand</button>

        <fieldset className="tiers">
          <legend>Model</legend>
          <div className="segments">
            {schema.tiers.map((t) => (
              <label key={t.id}>
                <input
                  type="radio"
                  name="tier"
                  checked={t.id === tier}
                  onChange={() => changeTier(t.id)}
                />
                <span>{t.label}</span>
              </label>
            ))}
          </div>
          <p className="hint">{activeTier.description}</p>
        </fieldset>
      </section>

      <div className="workspace">
        <div className="results" aria-busy={busy} ref={results}>
          {result ? (
            <Result
              result={result}
              previous={previous}
              stale={stale}
              caseId={caseId}
              edited={edited}
              diagnosis={diagnosis}
              onReveal={() => {
                const id = caseId!;
                const ticket = latest.current;
                api.diagnosis(id).then(
                  (d) => ticket === latest.current && setDiagnosis(d),
                  (e) => setError(messageOf(e)),
                );
              }}
            />
          ) : (
            <div className="empty">
              <h1>No prediction yet</h1>
              <p>
                Fill in age, education, sex and APOE genotype, add any test scores you have,
                then select Classify.
              </p>
            </div>
          )}
          {caseId !== null && (
            <p className="hint">
              This example is an average of ADNI training participants, not a real person. Change any
              value and select Classify to see the effect.
            </p>
          )}
        </div>

        <form className="inputs" onSubmit={submit} noValidate>
          <div className="inputs-head">
            <h2>{caseId === null ? "Values" : `${cases.find((c) => c.id === caseId)?.name ?? "Example"}`}</h2>
            {caseId !== null && edited && (
              <button type="button" className="link" onClick={() => void openCase(caseId, schema)}>
                Undo edits
              </button>
            )}
          </div>
          {SECTIONS.map((section) => {
            const fields = schema.fields.filter(
              (f) => f.section === section.id && activeTier.fields.includes(f.name),
            );
            if (!fields.length) return null;
            return (
              <fieldset key={section.id}>
                <legend>{section.title}</legend>
                <div className="fields">
                  {fields.map((field) => (
                    <Input
                      key={field.name}
                      field={field}
                      value={values[field.name] ?? ""}
                      error={fieldErrors[field.name]}
                      onChange={(value) => change(field.name, value)}
                    />
                  ))}
                  {section.id === "person" && (
                    <Choice
                      id="genotype"
                      label="APOE genotype"
                      value={values.genotype ?? ""}
                      options={schema.genotypes.map((g) => [g, g])}
                      empty="Choose"
                      error={fieldErrors.genotype}
                      onChange={(value) => change("genotype", value)}
                    />
                  )}
                </div>
              </fieldset>
            );
          })}
          <div className="submit">
            {error && <p className="error" role="alert">{error}</p>}
            <button type="submit" className="primary" disabled={busy}>
              {busy ? "Classifying…" : "Classify"}
            </button>
          </div>
        </form>
      </div>
    </>
  );
}

function Choice(props: {
  id: string;
  label: string;
  value: string;
  options: string[][];
  empty: string;
  error?: string;
  onChange: (value: string) => void;
}) {
  return (
    <div className="field">
      <label htmlFor={props.id}>{props.label}</label>
      <select
        id={props.id}
        value={props.value}
        aria-invalid={Boolean(props.error)}
        aria-describedby={props.error ? `${props.id}-error` : undefined}
        onChange={(e) => props.onChange(e.target.value)}
      >
        <option value="">{props.empty}</option>
        {props.options.map(([value, text]) => (
          <option key={value} value={value}>{text}</option>
        ))}
      </select>
      {props.error && <p className="field-error" id={`${props.id}-error`}>{props.error}</p>}
    </div>
  );
}

function Input(props: {
  field: Field;
  value: string;
  error?: string;
  onChange: (value: string) => void;
}) {
  const { field, value, error, onChange } = props;
  if (field.kind !== "number") {
    const isSex = field.kind === "sex";
    return (
      <Choice
        id={field.name}
        label={field.label}
        value={value}
        options={isSex ? [["0", "Male"], ["1", "Female"]] : [["0", "No finding"], ["1", "Finding"]]}
        empty={isSex ? "Choose" : "Not recorded"}
        error={error}
        onChange={onChange}
      />
    );
  }
  return (
    <div className="field">
      <label htmlFor={field.name}>{field.label}</label>
      <div className="with-unit">
        <input
          id={field.name}
          inputMode="decimal"
          autoComplete="off"
          value={value}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? `${field.name}-error` : `${field.name}-unit`}
          onChange={(e) => onChange(e.target.value)}
        />
        <span id={`${field.name}-unit`}>{field.unit}</span>
      </div>
      {error && <p className="field-error" id={`${field.name}-error`}>{error}</p>}
    </div>
  );
}

function Result(props: {
  result: Prediction;
  previous: Prediction | null;
  stale: boolean;
  caseId: number | null;
  edited: boolean;
  diagnosis: ClassName | null;
  onReveal: () => void;
}) {
  const { result, previous, stale, caseId, edited, diagnosis, onReveal } = props;
  const rows = [
    { name: "combined" as MarkName, available: true, predicted: result.predicted, probabilities: result.probabilities },
    ...(["clinical", "mri", "genetic"] as const).map(
      (name) => result.modalities.find((m) => m.name === name)!,
    ),
  ];
  const strongest = result.influences.slice(0, 7);
  // At least 10 points across, so tiny effects look tiny.
  const widest = Math.max(0.1, ...strongest.map((i) => Math.abs(i.change)));

  return (
    <div className={stale ? "result stale" : "result"}>
      <div className="verdict" aria-live="polite">
        <p>{stale ? "Values changed. Select Classify to update." : "Most likely"}</p>
        <h1 className={`class-${result.predicted}`}>{CLASS_LABELS[result.predicted]}</h1>
        <p>
          {percent(result.probabilities[result.predicted])} from the combined model
          {previous && previous.predicted !== result.predicted
            ? `, previously ${CLASS_LABELS[previous.predicted].toLowerCase()}`
            : ""}
        </p>
        {caseId !== null && (
          <div className="truth">
            {diagnosis ? (
              <p>
                Averaged from people recorded as: <strong>{CLASS_LABELS[diagnosis]}</strong>.{" "}
                {edited
                  ? "That describes the original values, not your edits."
                  : diagnosis === result.predicted
                    ? "The model agrees."
                    : "The model disagrees."}
              </p>
            ) : (
              <button type="button" onClick={onReveal}>Show which group this averages</button>
            )}
          </div>
        )}
      </div>

      <div className="breakdown">
        <figure>
          <Triangle prediction={result} previous={previous} />
          <figcaption>
            The closer a mark is to a corner, the surer that model is.
            {previous && " The dashed line starts at your previous result."}
          </figcaption>
        </figure>
        <table className="models">
          <caption>What each kind of data says</caption>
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
      </div>

      {(result.mri_missing || result.missing.length > 0 || result.warnings.length > 0) && (
        <div className="caveats">
          {result.warnings.map((w) => <p key={w}><strong>{w}</strong></p>)}
          {result.mri_missing && (
            <p>No MRI measurements, so the combined model used typical values in their place.</p>
          )}
          {result.missing.length > 0 && (
            <details>
              <summary>
                {result.missing.length} {result.missing.length === 1 ? "input was" : "inputs were"} blank
              </summary>
              <p>
                Handled as in training: filled with the training median, except in the
                boosting model, which accepts blanks. {result.missing.join(", ")}.
              </p>
            </details>
          )}
        </div>
      )}

      <section className="influences">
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
    </div>
  );
}
