import "@fontsource/atkinson-hyperlegible/400.css";
import "@fontsource/atkinson-hyperlegible/700.css";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { About } from "./About";
import { Classify } from "./Classify";
import { Performance } from "./Performance";
import "./styles.css";

const PAGES = [
  { hash: "#/", label: "Classify" },
  { hash: "#/performance", label: "Performance" },
  { hash: "#/about", label: "About" },
];

function App() {
  const [hash, setHash] = useState(window.location.hash || "#/");

  useEffect(() => {
    const update = () => {
      setHash(window.location.hash || "#/");
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  const current = PAGES.some((page) => page.hash === hash) ? hash : "#/";

  return (
    <>
      <header className="site-header">
        <p className="site-name">CN / MCI / AD classifier</p>
        <nav aria-label="Pages">
          {PAGES.map((page) => (
            <a
              key={page.hash}
              href={page.hash}
              aria-current={page.hash === current ? "page" : undefined}
            >
              {page.label}
            </a>
          ))}
        </nav>
      </header>
      <p className="notice">
        Research demonstration using ADNI data. Not a diagnostic tool.
      </p>
      <main>
        {/* Kept mounted so that edits survive a visit to another page. */}
        <div hidden={current !== "#/"}>
          <Classify />
        </div>
        {current === "#/performance" && <Performance />}
        {current === "#/about" && <About />}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
