import { useState } from "react";
import type { Field, Schema, Tier, TierId } from "./api";

export type Values = Record<string, string>;
export type Errors = Record<string, string>;

const SECTIONS = [
  { id: "person", title: "About the person", note: "Required" },
  { id: "diagnostic", title: "Main memory and daily living tests", note: "Recommended" },
  { id: "cognitive", title: "Other cognitive tests", note: "Optional" },
  { id: "exam", title: "Neurological exam", note: "Optional" },
] as const;

const FULL_NAMES: Record<string, string> = {
  MMSE_MMSCORE: "Mini-Mental State Exam",
  FAQ_FAQTOTAL: "Help needed with daily tasks",
  LM_LIMMTOTAL: "Logical Memory, retold at once",
  LM_LDELTOTAL: "Logical Memory, retold later",
};
const LOWER_IS_BETTER = new Set([
  "FAQ_FAQTOTAL", "ADAS_TOTSCORE", "ADAS_TOTAL13", "NB_TRAASCOR", "NB_TRABSCOR",
]);

export function problemWith(field: Field, text: string): string {
  const trimmed = text.trim();
  if (trimmed === "") return field.required ? `${field.label} is required.` : "";
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return "Enter a number.";
  if (value < field.low || value > field.high) return `Enter ${field.low} to ${field.high}.`;
  return "";
}

function rangeHint(field: Field) {
  const unit = field.unit.startsWith("of ") ? "" : ` ${field.unit}`;
  const range = `${field.low} to ${field.high}${unit}`;
  if (field.section === "person") return range;
  return `${range}, ${LOWER_IS_BETTER.has(field.name) ? "lower" : "higher"} is better`;
}

export function ModelPicker(props: {
  name: string;
  tiers: Tier[];
  value: TierId;
  onChange: (tier: TierId) => void;
}) {
  return (
    <fieldset className="card tiers">
      <legend>Model</legend>
      <div className="tier-options">
        {props.tiers.map((tier) => (
          <label key={tier.id}>
            <input
              type="radio"
              name={`${props.name}-tier`}
              checked={tier.id === props.value}
              onChange={() => props.onChange(tier.id)}
            />
            <span>
              <strong>{tier.label}</strong>
              <small>{tier.description}</small>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Fields(props: {
  prefix: string;
  schema: Schema;
  tier: Tier;
  values: Values;
  errors: Errors;
  onChange: (changes: Values) => void;
  onCheck: (field: Field) => void;
}) {
  const { prefix, schema, tier, values, errors, onChange, onCheck } = props;
  const [opened, setOpened] = useState<Record<string, boolean>>({ person: true, diagnostic: true });

  return SECTIONS.map((section) => {
    const fields = schema.fields.filter(
      (f) => f.section === section.id && tier.fields.includes(f.name),
    );
    if (!fields.length) return null;
    const names = fields.map((f) => f.name);
    if (section.id === "person") names.push("genotype");
    const filled = names.filter((name) => (values[name] ?? "").trim() !== "").length;
    const wrong = names.some((name) => errors[name]);

    return (
      <details
        key={section.id}
        className="card"
        open={Boolean(opened[section.id]) || wrong}
        onToggle={(e) => {
          const open = e.currentTarget.open;
          setOpened((current) => ({ ...current, [section.id]: open }));
        }}
      >
        <summary>
          <span className="section-title">{section.title}</span>
          <span className="section-note">{section.note}</span>
          <span className={filled === names.length ? "count full" : "count"}>
            {filled} of {names.length} filled
          </span>
        </summary>

        {section.id === "exam" && (
          <button
            type="button"
            className="quiet"
            onClick={() => onChange(Object.fromEntries(names.map((name) => [name, "0"])))}
          >
            Set all to no finding
          </button>
        )}

        <div className={`fields fields-${section.id}`}>
          {fields.map((field) => {
            const shared = {
              id: `${prefix}-${field.name}`,
              label: field.label,
              value: values[field.name] ?? "",
              error: errors[field.name],
            };
            const set = (value: string) => onChange({ [field.name]: value });
            if (field.kind === "sex") {
              return (
                <Pick key={field.name} {...shared} onChange={set}
                      options={[["1", "Female"], ["0", "Male"]]} />
              );
            }
            if (field.kind === "finding") {
              return <Finding key={field.name} {...shared} onChange={set} />;
            }
            return (
              <NumberInput key={field.name} {...shared} field={field} onChange={set}
                           onBlur={() => onCheck(field)} />
            );
          })}
          {section.id === "person" && (
            <Pick
              id={`${prefix}-genotype`}
              label="APOE genotype"
              value={values.genotype ?? ""}
              error={errors.genotype}
              options={schema.genotypes.map((g) => [g, g])}
              onChange={(value) => onChange({ genotype: value })}
            />
          )}
        </div>
      </details>
    );
  });
}

interface ControlProps {
  id: string;
  label: string;
  value: string;
  error?: string;
  onChange: (value: string) => void;
}

function NumberInput(props: ControlProps & { field: Field; onBlur: () => void }) {
  const { id, field, error } = props;
  return (
    <div className="field">
      <label htmlFor={id}>
        {props.label}
        {FULL_NAMES[field.name] && <span className="full-name">{FULL_NAMES[field.name]}</span>}
      </label>
      <input
        id={id}
        inputMode="decimal"
        autoComplete="off"
        value={props.value}
        aria-required={field.required}
        aria-invalid={Boolean(error)}
        aria-describedby={`${id}-help`}
        onChange={(e) => props.onChange(e.target.value)}
        onBlur={props.onBlur}
      />
      <p id={`${id}-help`} className={error ? "field-error" : "field-help"}>
        {error || rangeHint(field)}
      </p>
    </div>
  );
}

function Pick(props: ControlProps & { options: string[][] }) {
  const { id, error } = props;
  return (
    <fieldset className="field pick" aria-describedby={error ? `${id}-help` : undefined}>
      <legend>{props.label}</legend>
      <div className={error ? "segments invalid" : "segments"}>
        {props.options.map(([value, text], i) => (
          <label key={value}>
            <input
              id={i === 0 ? id : undefined}
              type="radio"
              name={id}
              checked={props.value === value}
              onChange={() => props.onChange(value)}
            />
            <span>{text}</span>
          </label>
        ))}
      </div>
      {error && <p id={`${id}-help`} className="field-error">{error}</p>}
    </fieldset>
  );
}

function Finding(props: ControlProps) {
  return (
    <div className="field">
      <label htmlFor={props.id}>{props.label}</label>
      <select id={props.id} value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        <option value="">Not recorded</option>
        <option value="0">No finding</option>
        <option value="1">Finding</option>
      </select>
      {props.error && <p className="field-error">{props.error}</p>}
    </div>
  );
}
