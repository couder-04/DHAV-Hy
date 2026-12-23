import React, { useEffect, useMemo, useState } from "react";
import { Slide } from "./render.jsx";

export default function App() {
  const params = new URLSearchParams(window.location.search);
  const qa = params.get("qa") === "1";
  const [index, setIndex] = useState(() => Math.max(0, Number(params.get("slide") || 1) - 1));
  const [slides, setSlides] = useState([]);
  const [scale, setScale] = useState(1);

  useEffect(() => {
    let cancelled = false;
    Promise.all(
      Array.from({ length: 79 }, (_, i) =>
        fetch(`/manifests/slide_${String(i + 1).padStart(2, "0")}.json`).then((r) => r.json())
      )
    ).then((data) => {
      if (!cancelled) setSlides(data);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const fit = () => {
      if (qa) {
        setScale(1);
        return;
      }
      const sx = (window.innerWidth - 32) / 1920;
      const sy = (window.innerHeight - 110) / 1080;
      setScale(Math.min(sx, sy));
    };
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [qa]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {
        e.preventDefault();
        setIndex((n) => Math.min(slides.length - 1, n + 1));
      } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
        e.preventDefault();
        setIndex((n) => Math.max(0, n - 1));
      } else if (e.key === "Home") setIndex(0);
      else if (e.key === "End") setIndex(Math.max(0, slides.length - 1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [slides.length]);

  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("slide", String(index + 1));
    window.history.replaceState(null, "", url);
    document.title = `DHAV-Hy · slide ${index + 1}`;
  }, [index]);

  const manifest = slides[index];
  const frame = useMemo(() => ({ width: 1920 * scale, height: 1080 * scale }), [scale]);

  return (
    <div className={qa ? "qa" : ""}>
      <div className="stage">
        <div className="frame" style={frame}>
          <div style={{ transform: `scale(${scale})`, transformOrigin: "0 0", width: 1920, height: 1080 }}>
            <Slide manifest={manifest} />
          </div>
        </div>
        <div className="controls">
          <button onClick={() => setIndex((n) => Math.max(0, n - 1))}>Previous</button>
          <span>
            {index + 1} / {slides.length || 79}
          </span>
          <button onClick={() => setIndex((n) => Math.min((slides.length || 79) - 1, n + 1))}>Next</button>
        </div>
        <div className="thumbs">
          {slides.map((s, i) => (
            <button key={s.slide} onClick={() => setIndex(i)} style={{ outline: i === index ? "2px solid #8ab4ff" : "none" }}>
              {s.slide}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
