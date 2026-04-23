/**
 * Horizontal bar chart for digit probabilities (0-9).
 * Brutalist style: solid black bars, highest bar in accent-red.
 */
export default function ProbabilityChart({ probabilities, prediction }) {
  const safe = probabilities && probabilities.length === 10 ? probabilities : Array(10).fill(0);
  const maxIdx = prediction ?? safe.indexOf(Math.max(...safe));

  return (
    <div className="flex flex-col gap-2 w-full" data-testid="probability-chart">
      {safe.map((p, idx) => {
        const pct = Math.round(p * 100);
        const isMax = idx === maxIdx && p > 0;
        return (
          <div key={idx} className="flex items-center gap-3" data-testid={`prob-row-${idx}`}>
            <span
              className={`font-mono text-sm font-bold w-6 text-center ${
                isMax ? "text-[#E63946]" : "text-[#111]"
              }`}
            >
              {idx}
            </span>
            <div className="relative flex-1 h-6 bg-[#f3f3f3] border border-[#e5e5e5] overflow-hidden">
              <div
                className={`h-full transition-[width] duration-500 ease-out ${
                  isMax ? "bg-[#E63946]" : "bg-[#111111]"
                }`}
                style={{ width: `${Math.max(2, pct)}%` }}
              />
              <span className="absolute inset-0 flex items-center justify-end pr-2 font-mono text-[11px] font-bold text-[#111] mix-blend-difference text-white">
                {pct}%
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
