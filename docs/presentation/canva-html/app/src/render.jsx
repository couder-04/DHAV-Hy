import React, { useEffect, useRef } from "react";
import * as echarts from "echarts";

const ASSET = "/assets";

function fontFamily(id) {
  if (!id) return '"YAGyDvJ_4Ts", sans-serif';
  return `"${String(id).split(",")[0]}", sans-serif`;
}

function weightOf(value) {
  if (value === "bold") return 700;
  if (value === "semibold") return 600;
  if (value === "medium") return 500;
  if (value === "normal") return 400;
  return undefined;
}

export function styledRuns(content) {
  const text = (content?.A || []).join("");
  const styles = content?.C || [];
  const lengths = content?.D || [];
  const spans = [];
  let cursor = 0;
  let current = {
    font: "YAGyDvJ_4Ts,0",
    size: "24px",
    weight: "normal",
    italic: "normal",
    color: "#111111",
    lineHeight: "1.236em",
    align: "start",
    spacing: "0em",
    decoration: "none",
    bullet: null,
    indent: null,
  };
  styles.forEach((style, i) => {
    if (style.C) current.font = style.C;
    if (style.G) current.size = style.G;
    if (style.I) current.weight = style.I;
    if (style.K) current.italic = style.K;
    if (style.M) current.color = style.M;
    if (style.Y) current.lineHeight = style.Y;
    if (style.c) current.align = style.c;
    if (style.W) current.spacing = style.W;
    if (style.O) current.decoration = style.O;
    else if (i > 0 && (style.M || style.C || style.I || style.G)) current.decoration = "none";
    if (style.e) current.bullet = style.e;
    if (style.k) current.indent = style.k;
    const len = i === 0 ? (lengths[1] ?? text.length) : (lengths[i + 1] ?? 0);
    const slice = text.slice(cursor, cursor + len);
    cursor += len;
    if (slice) spans.push({ text: slice, style: { ...current } });
  });
  if (cursor < text.length) spans.push({ text: text.slice(cursor), style: { ...current } });
  return spans;
}

function paragraphs(spans) {
  const paras = [{ align: spans[0]?.style.align || "start", parts: [], bullet: null, indent: null }];
  for (const span of spans) {
    const chunks = span.text.split("\n");
    chunks.forEach((chunk, idx) => {
      const para = paras[paras.length - 1];
      para.align = span.style.align || para.align;
      if (span.style.bullet) para.bullet = span.style.bullet;
      if (span.style.indent) para.indent = span.style.indent;
      if (chunk) para.parts.push({ text: chunk, style: span.style });
      if (idx < chunks.length - 1) paras.push({ align: span.style.align || "start", parts: [], bullet: null, indent: null });
    });
  }
  if (paras.length > 1 && paras[paras.length - 1].parts.length === 0) paras.pop();
  return paras;
}

export function RichText({ content, vertical, boxHeight }) {
  const spans = styledRuns(content);
  const paras = paragraphs(spans);
  const size = parseFloat(spans[0]?.style.size || "24");
  const singleLine = paras.length === 1 && boxHeight && boxHeight < size * 1.8;
  return (
    <div className={`txt ${vertical === "B" ? "mid" : ""}`}>
      {paras.map((para, i) => (
        <p
          key={i}
          style={{
            textAlign: para.align === "start" ? "left" : para.align === "end" ? "right" : para.align,
            paddingLeft: para.bullet ? para.indent || "1.4em" : 0,
            textIndent: para.bullet ? "-1.1em" : 0,
            whiteSpace: singleLine ? "pre" : "pre-wrap",
          }}
        >
          {para.bullet ? <span className="bullet">•</span> : null}
          {para.parts.map((part, j) => (
            <span
              key={j}
              style={{
                fontFamily: fontFamily(part.style.font),
                fontSize: part.style.size,
                fontWeight: weightOf(part.style.weight) || 400,
                fontStyle: part.style.italic === "italic" ? "italic" : "normal",
                color: part.style.color,
                lineHeight: part.style.lineHeight,
                letterSpacing: part.style.spacing,
                textDecoration: part.style.decoration === "underline" ? "underline" : "none",
              }}
            >
              {part.text}
            </span>
          ))}
          {para.parts.length === 0 ? <span style={{ fontSize: spans[0]?.style.size || "16px" }}>&nbsp;</span> : null}
        </p>
      ))}
    </div>
  );
}

const VECTORS = new Set(["MAHdXgyAd7M", "MAHdXkgHBVA", "MAHdXtzBzSg", "MAHdXvd7bMg", "MAHdXuQX2yU", "MAHdXk_sZ94", "MAHda-zLVaQ"]);

function assetFor(id) {
  if (!id) return null;
  return VECTORS.has(id) ? `${ASSET}/${id}.svg` : `${ASSET}/${id}.png`;
}

function MediaImage({ id, crop, boxW, boxH }) {
  const src = assetFor(id);
  const x = crop?.B ?? 0;
  const y = crop?.A ?? 0;
  const w = crop?.D ?? boxW;
  const h = crop?.C ?? boxH;
  const rot = crop?.E || 0;
  return (
    <img
      className="media"
      alt=""
      src={src}
      style={{
        left: x,
        top: y,
        width: w,
        height: h,
        transform: rot ? `rotate(${rot}deg)` : undefined,
        transformOrigin: "center center",
      }}
    />
  );
}

function Background({ bg }) {
  if (!bg?.B) return null;
  const fill = bg.B;
  const id = fill.I?.A || fill.A?.A;
  if (!id) {
    const color = fill.A?.C || fill.C;
    return color ? <div style={{ position: "absolute", inset: 0, background: color }} /> : null;
  }
  return (
    <div style={{ position: "absolute", inset: 0, overflow: "hidden" }}>
      <MediaImage id={id} crop={fill.B} boxW={1920} boxH={1080} />
    </div>
  );
}

function Shape({ el }) {
  const paths = el.b || [];
  const vbW = el.c?.A?.D || 100;
  const vbH = el.c?.A?.C || 100;
  const vbX = el.c?.A?.A || 0;
  const vbY = el.c?.A?.B || 0;
  return (
    <>
      <svg width="100%" height="100%" viewBox={`${vbX} ${vbY} ${vbW} ${vbH}`} preserveAspectRatio="none" style={{ display: "block", overflow: "visible" }}>
        {paths.map((p, i) => {
          const fill = p.B?.C;
          const stroke = p.C;
          return (
            <path
              key={i}
              d={p.A}
              fill={fill || "none"}
              fillOpacity={fill ? 1 - (p.B?.D || 0) : 0}
              stroke={stroke?.B || "none"}
              strokeWidth={stroke?.A || 0}
              vectorEffect="non-scaling-stroke"
              strokeDasharray={stroke?.C?.length ? stroke.C.join(" ") : undefined}
              strokeLinecap={stroke?.f ? "round" : "butt"}
            />
          );
        })}
      </svg>
      {(el.f || []).map((label, i) => {
        const box = label.D || { A: 0, B: 0, D: 100, C: 100 };
        const pad = (label.E && label.E[0]) || 8;
        const pixels = (box.D || 0) > 100 || (box.C || 0) > 100;
        return (
          <div
            key={i}
            className="shape-label"
            style={{
              top: pixels ? box.A || 0 : `${box.A || 0}%`,
              left: pixels ? box.B || 0 : `${box.B || 0}%`,
              width: pixels ? box.D || 100 : `${box.D || 100}%`,
              height: pixels ? box.C || 100 : `${box.C || 100}%`,
              right: "auto",
              bottom: "auto",
              padding: `${Math.max(2, pad * 0.35)}px ${pad}px`,
            }}
          >
            <RichText content={label.A?.C} vertical={label.F === "B" ? "B" : "A"} />
          </div>
        );
      })}
    </>
  );
}

function Line({ el }) {
  const x1 = el.b?.C?.B ?? el.B;
  const y1 = el.b?.C?.A ?? el.A;
  const x2 = el.c?.C?.B ?? el.B;
  const y2 = el.c?.C?.A ?? el.A;
  const width = el.a || 2;
  const minX = Math.min(x1, x2) - width;
  const minY = Math.min(y1, y2) - width;
  const w = Math.abs(x2 - x1) + width * 2;
  const h = Math.abs(y2 - y1) + width * 2;
  return (
    <svg
      style={{ position: "absolute", left: minX, top: minY, overflow: "visible" }}
      width={w}
      height={h}
    >
      <line
        x1={x1 - minX}
        y1={y1 - minY}
        x2={x2 - minX}
        y2={y2 - minY}
        stroke={el.d || "#000"}
        strokeWidth={width}
        strokeLinecap={el.f ? "round" : "butt"}
      />
    </svg>
  );
}

function Grid({ el }) {
  const rows = el.a?.A?.A || [];
  const cols = el.a?.A?.C || [];
  const cells = el.b || [];
  const colCount = cols.length || 1;
  return (
    <table className="grid">
      <colgroup>
        {cols.map((c, i) => (
          <col key={i} style={{ width: `${(c.B / cols.reduce((s, x) => s + x.B, 0)) * 100}%` }} />
        ))}
      </colgroup>
      <tbody>
        {rows.map((row, r) => (
          <tr key={r} style={{ height: row.B }}>
            {cols.map((_, c) => {
              const cell = cells[r * colCount + c];
              const text = cell?.A?.A ?? "";
              return <td key={c}>{text}</td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Table({ el }) {
  const layout = el.d || {};
  const rows = layout.A || [];
  const cols = layout.C || [];
  const weightSum = cols.reduce((s, c) => s + (c.B || 1), 0) || 1;
  return (
    <table className="canva-table">
      <colgroup>
        {cols.map((c, i) => (
          <col key={i} style={{ width: `${((c.B || 1) / weightSum) * 100}%` }} />
        ))}
      </colgroup>
      <tbody>
        {rows.map((row, r) => (
          <tr key={r}>
            {cols.map((col, c) => {
              const id = row.A?.[col.A] || Object.values(row.A || {})[c];
              const cell = el.c?.[id] || {};
              const fill = cell.A?.C || "#fff";
              const content = cell.B?.A?.C;
              return (
                <td key={c} style={{ background: fill, borderColor: layout.G?.B || "#dbdbdb", padding: layout.F ?? 8 }}>
                  {content ? <RichText content={content} vertical="B" /> : null}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Chart({ el }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, null, { renderer: "svg" });
    const cats = el.c?.[0]?.A || [];
    const values = (el.c?.[1]?.A || []).map(Number);
    const color = el.b?.m?.A?.pass?.A?.C || "#2a8a86";
    chart.setOption({
      animation: false,
      backgroundColor: "transparent",
      title: {
        text: el.x?.A?.A || "",
        left: "center",
        textStyle: { color: el.i?.color || "#1f2933", fontSize: Number(el.i?.["font-size"] || 24), fontFamily: "YAFdJvSyp_k" },
      },
      grid: { left: 70, right: 30, top: 80, bottom: 90 },
      xAxis: {
        type: "category",
        data: cats,
        axisLabel: { color: el.i?.color || "#1f2933", fontSize: 16, interval: 0, rotate: 20 },
        name: el.c?.[0]?.D || "",
        nameLocation: "middle",
        nameGap: 60,
      },
      yAxis: {
        type: "value",
        max: 100,
        axisLabel: { formatter: "{value}%", color: el.i?.color || "#1f2933" },
        name: el.c?.[1]?.D || "",
      },
      series: [{ type: "bar", data: values, itemStyle: { color }, label: { show: true, position: "top", formatter: "{c}%" } }],
    });
    return () => chart.dispose();
  }, [el]);
  return <div className="chart" ref={ref} />;
}

function Group({ el }) {
  const src = el.source;
  const innerW = src.b || el.width || 1;
  const innerH = src.a || el.height || 1;
  const sx = el.width / innerW;
  const sy = el.height / innerH;
  return (
    <div style={{ position: "absolute", inset: 0, overflow: "visible" }}>
      <div style={{ position: "absolute", left: 0, top: 0, width: innerW, height: innerH, transform: `scale(${sx}, ${sy})`, transformOrigin: "0 0" }}>
        {(src.c || []).map((child, i) => (
          <Element
            key={child._ || i}
            el={{
              index: i,
              type: child["A?"],
              id: child._,
              y: child.A || 0,
              x: child.B || 0,
              width: child.D || 0,
              height: child.C || 0,
              rotation: child.E || 0,
              transparency: child.F || 0,
              source: child,
            }}
          />
        ))}
      </div>
    </div>
  );
}

function boxStyle(el) {
  const transparency = el.transparency || 0;
  return {
    left: el.x,
    top: el.y,
    width: el.width,
    height: el.height,
    opacity: Math.max(0, 1 - transparency),
    transform: el.rotation ? `rotate(${el.rotation}deg)` : undefined,
    transformOrigin: "center center",
    overflow: el.type === "I" ? "hidden" : "visible",
  };
}

export function Element({ el }) {
  const src = el.source;
  if (el.type === "U") return <Line el={src} />;
  return (
    <div className="el" style={boxStyle(el)} data-type={el.type}>
      {el.type === "K" ? (
        <div style={el.x + el.width > 1912 ? { maxWidth: Math.max(40, 1912 - el.x), overflow: "hidden" } : undefined}>
          <RichText content={src.a?.C} vertical={src.h} boxHeight={el.height} />
        </div>
      ) : null}
      {el.type === "J" ? <Shape el={src} /> : null}
      {el.type === "I" && src.a?.I?.A ? (
        <video
          className="video"
          src={`${ASSET}/${src.a.I.A}.mp4`}
          poster={`${ASSET}/${src.a.I.A}.jpg`}
          muted
          playsInline
          loop
          preload="metadata"
          onClick={(e) => {
            const v = e.currentTarget;
            if (v.paused) v.play();
            else v.pause();
          }}
        />
      ) : null}
      {el.type === "I" && !src.a?.I?.A ? (
        <MediaImage
          id={src.a?.B?.I?.A || src.a?.B?.A?.A}
          crop={src.a?.B?.B}
          boxW={el.width}
          boxH={el.height}
        />
      ) : null}
      {el.type === "4" ? <Grid el={src} /> : null}
      {el.type === "V" ? <Table el={src} /> : null}
      {el.type === "M" ? <Chart el={src} /> : null}
      {el.type === "H" ? <Group el={el} /> : null}
    </div>
  );
}

export function Slide({ manifest }) {
  if (!manifest) return null;
  return (
    <div className="slide" data-slide={manifest.slide}>
      <Background bg={manifest.background} />
      {manifest.elements.map((el) => (
        <Element key={el.id || el.index} el={el} />
      ))}
    </div>
  );
}
