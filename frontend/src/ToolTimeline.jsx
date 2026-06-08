// ToolTimeline.jsx — visualizes every backend tool invocation: status (running
// / ok / failed), retry attempts, simulated latency, and the args + result.
import { useState } from "react";

function ToolRow({ t }) {
  const [open, setOpen] = useState(false);
  const icon = t.status === "ok" ? "✓" : t.status === "fail" ? "✕" : "…";
  return (
    <li className={`tool tool--${t.status}`}>
      <button className="tool__head" onClick={() => setOpen((o) => !o)}>
        <span className="tool__icon">{icon}</span>
        <code className="tool__name">{t.name}</code>
        {t.status !== "running" && (
          <span className="tool__meta">
            {t.latency}ms{t.attempts > 1 ? ` · ${t.attempts} tries` : ""}
          </span>
        )}
      </button>
      {open && (
        <div className="tool__body">
          <div className="tool__kv">args</div>
          <pre>{JSON.stringify(t.args ?? {}, null, 2)}</pre>
          {t.status === "ok" && (
            <>
              <div className="tool__kv">result</div>
              <pre>{JSON.stringify(t.result ?? {}, null, 2)}</pre>
            </>
          )}
          {t.status === "fail" && <div className="tool__err">{t.error}</div>}
        </div>
      )}
    </li>
  );
}

// export default function ToolTimeline({ tools, reasoning }) {
//   return (
//     <section className="timeline">
//       <h3>Tool activity</h3>
//       {tools.length === 0 && (
//         <p className="timeline__empty">No tool calls yet.</p>
//       )}
//       <ul className="timeline__list">
//         {tools.map((t) => (
//           <ToolRow key={t.id} t={t} />
//         ))}
//       </ul>
//       {reasoning.length > 0 && (
//         <details className="reasoning">
//           <summary>Debug ({reasoning.length})</summary>
//           <ul>
//             {reasoning.map((r, i) => (
//               <li key={i}>{r}</li>
//             ))}
//           </ul>
//         </details>
//       )}
//     </section>
//   );
// }
