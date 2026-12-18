import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  api,
  ApiError,
  CLASS_LABELS,
  messageOf,
  type CaseSummary,
  type ClassName,
  type Field,
  type MriImage,
  type Prediction,
  type Schema,
  type TierId,
  type Typical,
} from "./api";
import { Fields, ModelPicker, problemWith, type Errors, type Values } from "./Form";
import { ImageInput } from "./ImageInput";
import { Details, Slices, Summary } from "./Result";
import { CASES } from "./wording";

type Mode = "manual" | "case";

const asText = (inputs: Record<string, number | null>, genotype: string): Values => ({
  genotype,
  ...Object.fromEntries(
    Object.entries(inputs).map(([name, value]) => [name, value === null ? "" : String(value)]),
  ),
});
const isFilled = (values: Values) => Object.values(values).some((v) => v.trim() !== "");

export function Classify() {
  const [schema, setSchema] = useState<Schema | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [typical, setTypical] = useState<Typical[]>([]);
  const [mode, setMode] = useState<Mode>("manual");
  const [casesSeen, setCasesSeen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    // Typical values are a shortcut, so the page still works without them.
    Promise.all([api.schema(), api.cases(), api.typical().catch(() => [])])
      .then(([loadedSchema, loadedCases, loadedTypical]) => {
        if (!active) return;
        setCases(loadedCases);
        setTypical(loadedTypical);
        setSchema(loadedSchema);
      })
      .catch((e) => active && setError(messageOf(e)));
    return () => {
      active = false;
    };
  }, []);

  if (!schema) {
    return error ? <p className="error" role="alert">{error}</p> : <p className="loading">Loading models…</p>;
  }

  return (
    <>
      <div className="page-head">
        <h1>Classify a person</h1>
        <fieldset className="segments mode">
          <legend className="visually-hidden">Where the values come from</legend>
          {([["manual", "Enter values"], ["case", CASES.mode]] as const).map(([id, text]) => (
            <label key={id}>
              <input
                type="radio"
                name="mode"
                checked={mode === id}
                onChange={() => {
                  setMode(id);
                  if (id === "case") setCasesSeen(true);
                }}
              />
              <span>{text}</span>
            </label>
          ))}
        </fieldset>
      </div>
      {/* Both stay mounted, so typed values survive a look at a participant. */}
      <div hidden={mode !== "manual"}>
        <Workspace schema={schema} typical={typical} />
      </div>
      {casesSeen && (
        <div hidden={mode !== "case"}>
          <Workspace schema={schema} cases={cases} />
        </div>
      )}
    </>
  );
}

function Workspace({ schema, cases, typical = [] }: {
  schema: Schema;
  cases?: CaseSummary[];
  typical?: Typical[];
}) {
  const prefix = cases ? "case" : "manual";
  const [tier, setTier] = useState<TierId>("inclusive");
  const [caseId, setCaseId] = useState<number | null>(null);
  const [hasMri, setHasMri] = useState(false);
  const [images, setImages] = useState<MriImage[]>([]);
  const [readingImage, setReadingImage] = useState(false);
  const [values, setValues] = useState<Values>({});
  const [original, setOriginal] = useState<Values>({});
  const [replaced, setReplaced] = useState<{ values: Values; images: MriImage[] } | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [previous, setPrevious] = useState<Prediction | null>(null);
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [errors, setErrors] = useState<Errors>({});
  const [diagnosis, setDiagnosis] = useState<ClassName | null>(null);
  const latest = useRef(0);
  const form = useRef<HTMLFormElement>(null);
  const answer = useRef<HTMLElement>(null);

  const activeTier = schema.tiers.find((t) => t.id === tier)!;
  const edited = Object.keys({ ...original, ...values }).some(
    (name) => (values[name] ?? "") !== (original[name] ?? ""),
  );
  const needed = [
    ...schema.fields.filter((f) => f.required).map((f) => [f.name, f.label]),
    ["genotype", "APOE genotype"],
  ].filter(([name]) => !(values[name] ?? "").trim()).map(([, label]) => label);

  useEffect(() => {
    if (cases?.length) void openCase(cases[0].id);
  }, []);

  function showErrors(found: Errors) {
    setErrors(found);
    setError("Some values need attention.");
    // After the section holding the first problem has opened.
    setTimeout(() => {
      const field = form.current?.querySelector<HTMLElement>(
        '[aria-invalid="true"], .invalid input',
      );
      field?.focus();
    });
  }

  async function classify(
    chosenTier: TierId,
    id: number | null,
    current: Values,
    compareWith: Prediction | null,
    withImages = images,
  ): Promise<boolean> {
    const used = schema.tiers.find((t) => t.id === chosenTier)!.fields;
    const inputs: Record<string, number | null> = {};
    const found: Errors = {};
    for (const field of schema.fields) {
      if (!used.includes(field.name)) continue;
      const text = (current[field.name] ?? "").trim();
      const problem = problemWith(field, text);
      if (problem) found[field.name] = problem;
      inputs[field.name] = text === "" ? null : Number(text);
    }
    if (!current.genotype) found.genotype = "Choose an APOE genotype.";
    if (Object.keys(found).length) {
      showErrors(found);
      return false;
    }
    setErrors({});
    setError("");

    const ticket = ++latest.current;
    setBusy(true);
    try {
      const next = await api.predict({
        tier: chosenTier, case_id: id, image_ids: withImages.map((img) => img.id), genotype: current.genotype, inputs,
      });
      if (ticket !== latest.current) return false;
      setPrevious(compareWith);
      setResult(next);
      setStale(false);
      return true;
    } catch (e) {
      if (ticket !== latest.current) return false;
      if (e instanceof ApiError && Object.keys(e.fields).length) showErrors(e.fields);
      else setError(messageOf(e));
      return false;
    } finally {
      if (ticket === latest.current) setBusy(false);
    }
  }

  async function openCase(id: number) {
    const ticket = ++latest.current;
    setBusy(true);
    setError("");
    setErrors({});
    try {
      const detail = await api.case(id);
      if (ticket !== latest.current) return;
      const loaded = asText(detail.inputs, detail.genotype);
      setCaseId(id);
      setHasMri(detail.has_mri);
      setValues(loaded);
      setOriginal(loaded);
      setDiagnosis(null);
      await classify(tier, id, loaded, null);
    } catch (e) {
      if (ticket !== latest.current) return;
      setError(messageOf(e));
      setBusy(false);
    }
  }

  /** Swap in a whole new set of values, keeping the old ones for Undo. */
  function replace(next: Values, nextImages = images) {
    latest.current++;
    setBusy(false);
    setReplaced(isFilled(values) || images.length > 0 ? { values, images } : null);
    setValues(next);
    setImages(nextImages);
    setErrors({});
    setError("");
    setPrevious(null);
    if (isFilled(next)) void classify(tier, null, next, null, nextImages);
    else setResult(null);
  }

  function changeImages(next: MriImage[]) {
    latest.current++;
    setBusy(false);
    setImages(next);
    setReplaced(null);
    setError("");
    setErrors(({ image: _, ...others }) => others);
    // Update an answer that is already showing. Otherwise wait for Classify.
    if (result && !stale) void classify(tier, null, values, result, next);
  }

  function undo() {
    const before = replaced!;
    replace(before.values, before.images);
    setReplaced(null);
  }

  function change(changes: Values) {
    setValues((current) => ({ ...current, ...changes }));
    setErrors((current) =>
      Object.fromEntries(Object.entries(current).filter(([name]) => !(name in changes))));
    setError("");
    setReplaced(null);
    setStale(true);
  }

  function check(field: Field) {
    const text = values[field.name] ?? "";
    // An empty box is only a problem once Classify is pressed.
    const problem = text.trim() ? problemWith(field, text) : "";
    if (problem) setErrors((current) => ({ ...current, [field.name]: problem }));
  }

  function changeTier(next: TierId) {
    setTier(next);
    if (result) void classify(next, caseId, values, null);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void classify(tier, caseId, values, result?.tier === tier ? result : null).then((updated) => {
      // On a narrow screen the answer is below the form, so bring it into view.
      const box = answer.current?.getBoundingClientRect();
      if (updated && box && (box.top < 0 || box.top > window.innerHeight * 0.7)) {
        answer.current!.scrollIntoView();
      }
    });
  }

  return (
    <div className="workspace">
      <form ref={form} className="inputs" onSubmit={submit} noValidate>
        {cases ? (
          <div className="card starter">
            <label htmlFor="case-picker">{CASES.title}</label>
            <div className="row">
              <select
                id="case-picker"
                value={caseId ?? ""}
                onChange={(e) => void openCase(Number(e.target.value))}
              >
                {cases.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}{c.has_mri ? "" : ", no MRI"}
                  </option>
                ))}
              </select>
              {cases.length > 10 && (
                <button
                  type="button"
                  onClick={() => void openCase(cases[Math.floor(Math.random() * cases.length)].id)}
                >
                  Random
                </button>
              )}
            </div>
            <p className="hint">{CASES.about}</p>
          </div>
        ) : (
          typical.length > 0 && (
            <div className="card starter">
              <p id="typical-label"><strong>Not sure what to enter?</strong> Fill the form with typical values, then change them.</p>
              <div className="row" role="group" aria-labelledby="typical-label">
                {typical.map((t) => (
                  <button key={t.group} type="button" onClick={() => replace(asText(t.inputs, t.genotype))}>
                    {CLASS_LABELS[t.group]}
                  </button>
                ))}
              </div>
            </div>
          )
        )}

        <ModelPicker name={prefix} tiers={schema.tiers} value={tier} onChange={changeTier} />
        {!cases && (
          <ImageInput
            images={images}
            error={errors.image}
            onChange={changeImages}
            onBusy={setReadingImage}
          />
        )}
        <Fields
          prefix={prefix}
          schema={schema}
          tier={activeTier}
          values={values}
          errors={errors}
          onChange={change}
          onCheck={check}
        />

        <div className="submit">
          {error && <p className="error" role="alert">{error}</p>}
          <div className="row">
            <button type="submit" className="primary" disabled={busy || readingImage}>
              {readingImage ? "Reading image…" : busy ? "Classifying…" : "Classify"}
            </button>
            {cases
              ? edited && caseId !== null && (
                  <button type="button" onClick={() => void openCase(caseId)}>Undo edits</button>
                )
              : replaced
                ? <button type="button" onClick={undo}>Undo</button>
                : (isFilled(values) || images.length > 0) && <button type="button" onClick={() => replace({}, [])}>Clear all</button>}
          </div>
        </div>
      </form>

      <section className="card answer-panel" ref={answer} aria-label="Result" aria-busy={busy}>
        {result ? (
          <Summary
            result={result}
            previous={previous}
            stale={stale}
            inputCount={activeTier.fields.length}
          >
            {cases && (
              <div className="truth">
                {diagnosis ? (
                  <p>
                    {CASES.recorded}: <strong>{CLASS_LABELS[diagnosis]}</strong>.{" "}
                    {edited
                      ? "It belongs to the original values, not your edits."
                      : diagnosis === result.predicted ? "The model agrees." : CASES.wrong}
                  </p>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      const ticket = latest.current;
                      api.diagnosis(caseId!).then(
                        (d) => ticket === latest.current && setDiagnosis(d),
                        (e) => setError(messageOf(e)),
                      );
                    }}
                  >
                    {CASES.reveal}
                  </button>
                )}
              </div>
            )}
          </Summary>
        ) : (
          <div className="empty">
            <h2>Your result will appear here</h2>
            {needed.length > 0 ? (
              <>
                <p>Still needed:</p>
                <ul>{needed.map((label) => <li key={label}>{label}</li>)}</ul>
                <p className="hint">Test scores are optional, but the more you add, the more reliable the result. An MRI image is optional too.</p>
              </>
            ) : (
              <p>Everything required is filled in. Select Classify.</p>
            )}
          </div>
        )}
      </section>

      {result && <Details result={result} previous={previous} stale={stale} />}
      {CASES.slices && caseId !== null && hasMri && (
        <Slices key={caseId} caseId={caseId} schema={schema} />
      )}
    </div>
  );
}
