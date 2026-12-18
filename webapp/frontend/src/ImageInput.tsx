import { useEffect, useRef, useState, type DragEvent } from "react";
import { api, ApiError, messageOf, type MriImage } from "./api";

const LARGEST = 300_000_000;
const TYPES = ".png,.jpg,.jpeg,.nii,.gz,.dcm,.zip";

/** Optional MRI pictures or scans. Files go to the local server as soon as they are chosen. */
export function ImageInput({ images, error, onChange, onBusy }: {
  images: MriImage[];
  error?: string;
  onChange: (images: MriImage[]) => void;
  onBusy: (busy: boolean) => void;
}) {
  const [readingLabel, setReadingLabel] = useState("");
  const [over, setOver] = useState(false);
  const [problem, setProblem] = useState("");
  const request = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const shownError = problem || error;
  const reading = readingLabel !== "";

  useEffect(() => () => request.current?.abort(), []);

  function finish() {
    request.current = null;
    setReadingLabel("");
    onBusy(false);
  }

  async function addFiles(fileList: FileList | File[]) {
    const files = Array.from(fileList);
    if (!files.length) return;
    request.current?.abort();
    setProblem("");

    const mine = new AbortController();
    request.current = mine;
    onBusy(true);

    const added: MriImage[] = [];
    const problems: string[] = [];

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      if (file.size > LARGEST) {
        problems.push(`${file.name}: larger than 300 MB.`);
        continue;
      }
      setReadingLabel(
        files.length > 1 ? `Reading ${file.name} (${i + 1} of ${files.length})…` : `Reading ${file.name}…`,
      );
      try {
        const result = await api.addImage(file, mine.signal);
        if (request.current !== mine) return;
        added.push({ ...result, name: file.name });
      } catch (e) {
        if (request.current !== mine) return;
        const msg = (e instanceof ApiError && e.fields.image) || messageOf(e);
        problems.push(files.length > 1 ? `${file.name}: ${msg}` : msg);
      }
    }

    if (request.current !== mine) return;
    finish();
    if (problems.length) setProblem(problems.join(" "));
    if (added.length) onChange([...images, ...added]);
  }

  function removeOne(id: string) {
    setProblem("");
    onChange(images.filter((img) => img.id !== id));
  }

  function removeAll() {
    request.current?.abort();
    finish();
    setProblem("");
    if (images.length) onChange([]);
    input.current?.focus();
  }

  function dragOver(event: DragEvent) {
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    setOver(true);
  }

  function dragLeave(event: DragEvent) {
    if (!event.currentTarget.contains(event.relatedTarget as Node)) {
      setOver(false);
    }
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setOver(false);
    if (event.dataTransfer.files?.length) {
      void addFiles(event.dataTransfer.files);
    }
  }

  const allWarnings = Array.from(new Set(images.flatMap((img) => img.warnings)));

  return (
    <section
      className="card mri"
      aria-labelledby="mri-title"
      onDragEnter={dragOver}
      onDragOver={dragOver}
      onDragLeave={dragLeave}
      onDrop={drop}
    >
      <div className="mri-head">
        <h2 id="mri-title" className="section-title">Brain MRI images</h2>
        <span className="section-note">Optional</span>
        {images.length > 0 && (
          <span className="count full">
            {images.length} added
          </span>
        )}
      </div>

      <div className={["drop", over && "over", shownError && "invalid"].filter(Boolean).join(" ")}>
        <div className="drop-text">
          <p aria-live="polite">
            {reading ? readingLabel
              : <><strong>Drop one or more pictures or scans here</strong><br />PNG, JPG, NIfTI, DICOM, or a zip of DICOM files</>}
          </p>
          <div className="row">
            <label className="button">
              <input
                ref={input}
                id="mri-file"
                type="file"
                multiple
                accept={TYPES}
                aria-invalid={Boolean(shownError)}
                aria-describedby="mri-help"
                onChange={(e) => {
                  if (e.target.files) void addFiles(e.target.files);
                  e.target.value = ""; // so the same file can be chosen again
                }}
              />
              {images.length > 0 || reading ? "Add more" : "Choose files"}
            </label>
            {(images.length > 0 || reading) && (
              <button type="button" onClick={removeAll}>
                {reading ? "Cancel" : images.length > 1 ? "Remove all" : "Remove"}
              </button>
            )}
          </div>
        </div>
      </div>

      {images.length > 0 && (
        <ul className="uploaded-list">
          {images.map((img) => (
            <li key={img.id} className="uploaded-item">
              <div className="previews">
                {img.previews.map((p) => (
                  <img key={p.view} src={p.src} width="72" height="72"
                       alt={p.view ? `Uploaded scan, ${p.view} slice` : "Uploaded MRI picture"} />
                ))}
              </div>
              <div className="uploaded-meta">
                <strong>{img.name || (img.kind === "scan" ? "Uploaded scan" : "Uploaded picture")}</strong>
                <span>{img.kind === "scan" ? "Read as a whole scan" : "Read as a single picture"}</span>
              </div>
              <button type="button" className="quiet" onClick={() => removeOne(img.id)}>
                Remove
              </button>
            </li>
          ))}
        </ul>
      )}

      <p id="mri-help" className={shownError ? "field-error" : "field-help"} role={shownError ? "alert" : undefined}>
        {shownError ||
          "Use upright T1-weighted MRIs. You can add multiple slices (e.g. coronal, sagittal and axial) and they will be combined. Files stay on this computer and are not saved."}
      </p>
      {allWarnings.map((w) => <p key={w} className="field-help"><strong>{w}</strong></p>)}
    </section>
  );
}
