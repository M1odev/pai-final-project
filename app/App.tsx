import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import rows from "./detector-scores.json";

type EssayScore = {
  group: string;
  detector: "standard" | "academic";
  split: "non-holdout" | "locked set";
  score: number;
};
const scores = rows as EssayScore[];
const fittingScores = scores.filter((row) => row.split === "non-holdout");
const holdoutScores = scores.filter((row) => row.split === "locked set");
const countries = ["Kenya", "Nigeria", "India", "Canada", "USA"];
const studyGroups = ["Data-labelling", "Western"];
const [dataLabelling, western] = studyGroups;
const studyGroupByCountry: Record<string, string> = {
  Kenya: dataLabelling,
  Nigeria: dataLabelling,
  India: dataLabelling,
  Canada: western,
  USA: western,
};
const colors: Record<string, string> = {
  Kenya: "#176b87",
  Nigeria: "#b45309",
  India: "#6b3fa0",
  Canada: "#237a4b",
  USA: "#b4233a",
  [dataLabelling]: "#176b87",
  [western]: "#b4233a",
};
const normalDensity = (x: number, mean: number, sd: number) =>
  Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));

function log10Score(
  data: EssayScore[],
  means: Record<string, number>,
  sd: number,
): number {
  const variance = sd * sd;
  return data.reduce((total, row) => {
    const z = row.score - means[row.group];
    return (
      total +
      (-0.5 * Math.log(2 * Math.PI * variance) - (z * z) / (2 * variance)) /
        Math.LN10
    );
  }, 0);
}

export default function App() {
  const [detector, setDetector] = useState<"standard" | "academic">("academic");
  const [byStudyGroup, setByStudyGroup] = useState(false);
  const groups = byStudyGroup ? studyGroups : countries;
  const [selectedGroups, setSelectedGroups] = useState({
    country: "USA",
    study: western,
  });
  const view = byStudyGroup ? "study" : "country";
  const selectedGroup = selectedGroups[view];
  const active = useMemo(() => {
    const essays = fittingScores.filter((row) => row.detector === detector);
    return byStudyGroup
      ? essays.map((row) => ({ ...row, group: studyGroupByCountry[row.group] }))
      : essays;
  }, [detector, byStudyGroup]);
  const holdout = holdoutScores.filter((row) => row.detector === detector);
  const stats = useMemo(() => {
    const means: Record<string, number> = {};
    const members: Record<string, EssayScore[]> = {};
    groups.forEach((group) => {
      members[group] = active.filter((row) => row.group === group);
      means[group] =
        members[group].reduce((sum, row) => sum + row.score, 0) /
        members[group].length;
    });
    const residuals = active.reduce(
      (sum, row) => sum + (row.score - means[row.group]) ** 2,
      0,
    );
    const sigma = Math.sqrt(residuals / active.length);
    return { means, members, sigma };
  }, [active, groups]);
  const [meanGuess, setMeanGuess] = useState<number | null>(null);
  const guess = meanGuess === null ? stats.means[selectedGroup] : meanGuess;
  const displayedMeans = { ...stats.means, [selectedGroup]: guess };
  const scoreAtGuess = log10Score(active, displayedMeans, stats.sigma);
  const bestScore = log10Score(active, stats.means, stats.sigma);
  const curve = useMemo(
    () =>
      Array.from({ length: 101 }, (_, i) => {
        const x = i / 100;
        const point: Record<string, number> = { score: x };
        groups.forEach((group) => {
          point[group] = normalDensity(x, stats.means[group], stats.sigma);
        });
        return point;
      }),
    [stats, groups],
  );

  return (
    <main
      style={{
        fontFamily: "system-ui, sans-serif",
        fontSize: 18,
        maxWidth: 980,
        margin: "24px auto",
        padding: 16,
        color: "#202124",
      }}
    >
      <h1 style={{ fontSize: 30 }}>
        How do AI detector scores vary across student essays from different
        countries?
      </h1>
      <section aria-labelledby="abstract-title">
        <h2 id="abstract-title" style={{ fontSize: 22 }}>
          Abstract
        </h2>
        <p>
          Inspired by a{" "}
          <a href="https://www.nytimes.com/2026/11/22/opinion/ai-writing-technology-human-colonialism.html">
            New York Times opinion piece
          </a>
          , we asked whether AI detectors would falsely flag student writing
          from some regions more often than others. We expected higher
          false-positive rates for essays from Kenya, Nigeria, and India,
          largely because data-labeling industries in those countries
          contributed to early language-model development.
        </p>
        <p>
          We ran Desklib/AI-Text-Detector-v1.01 and
          Desklib/AI-Text-Detector-Academic v1.01 locally on timed exams from
          the International Corpus of English. The main analysis used 8 essays
          each from Kenya, India, Canada, and the USA, plus 52 shorter scripts
          from Nigeria. We set aside two from each country for a sanity check.
          To score the full text within each detector’s input limit, we split
          longer essays into chunks and averaged their outputs. This has the
          potential to reduce the variance of Nigeria's shorter scripts, but
          essay length could still affect the results.
        </p>
        <p>
          Neither detector flagged a reserved essay. Among the four countries
          with longer essays, the standard detector flagged 0 of 32 and the
          academic detector flagged 1 of 32, from the USA. US essays had the
          highest average output in that comparison for both detectors. The
          standard detector showed a significant overall difference across those
          four countries (p = 0.025). The academic detector’s overall difference
          fell short of significance (p = 0.145). When we pooled countries into
          the Data-labelling and Western study groups, neither detector showed a
          significant difference in mean output.
        </p>
        <p>
          The small samples, differences in essay length, and use of two related
          detectors limit how broadly we can apply these findings. A larger
          study with comparable essays and more models would be helpful to
          determine whether the pattern repeats.
        </p>
      </section>

      <section
        aria-labelledby="model-title"
        style={{
          background: "#f2f6f8",
          borderRadius: 12,
          padding: 18,
          margin: "20px 0",
        }}
      >
        <h2 id="model-title" style={{ fontSize: 22, marginTop: 0 }}>
          The probability model
        </h2>
        <p>
          For group g, an essay’s detector output X is modeled as Normal(μg, σ).
          Each group has its own mean parameter μg, and all groups share one
          standard deviation parameter σ. Both are fitted using the{" "}
          {active.length} non-holdout essays.
        </p>
        <p>
          Detector outputs range from 0 to 1. Hover over the chart to see the
          detector score on a 0–100% scale. The fitted Normal curves can extend
          beyond the 0–1 scale.
        </p>
      </section>

      <div
        style={{ display: "flex", gap: 24, flexWrap: "wrap", marginBottom: 16 }}
      >
        <label htmlFor="distribution-view" style={{ display: "grid", gap: 6 }}>
          Distribution view
          <select
            id="distribution-view"
            value={view}
            onChange={(e) => {
              setByStudyGroup(e.target.value === "study");
              setMeanGuess(null);
            }}
            style={{ fontSize: 17, padding: 8 }}
          >
            <option value="country">By country</option>
            <option value="study">By study group</option>
          </select>
        </label>
        <label htmlFor="detector" style={{ display: "grid", gap: 6 }}>
          Detector
          <select
            id="detector"
            value={detector}
            onChange={(e) => {
              setDetector(e.target.value as "standard" | "academic");
              setMeanGuess(null);
            }}
            style={{ fontSize: 17, padding: 8 }}
          >
            <option value="academic">Academic detector</option>
            <option value="standard">Standard detector</option>
          </select>
        </label>
        <label htmlFor="group" style={{ display: "grid", gap: 6 }}>
          Group mean parameter to explore
          <select
            id="group"
            value={selectedGroup}
            onChange={(e) => {
              setSelectedGroups({ ...selectedGroups, [view]: e.target.value });
              setMeanGuess(null);
            }}
            style={{ fontSize: 17, padding: 8 }}
          >
            {groups.map((group) => (
              <option key={group} value={group}>
                {group}
              </option>
            ))}
          </select>
        </label>
      </div>

      {byStudyGroup && (
        <p>
          The {dataLabelling} group includes Kenya, Nigeria, and India. The{" "}
          {western} group includes Canada and the USA. Each essay counts
          equally, so Nigeria contributes most of the essays in its group.
        </p>
      )}

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "flex-start",
          gap: 20,
        }}
      >
        <div
          role="img"
          aria-label={`Normal density curves fitted to the ${detector} detector outputs for ${groups.join(", ")}. The horizontal axis shows mean AI detector score from 0 to 1.`}
          style={{ flex: "2 1 460px", minWidth: 0 }}
        >
          <ResponsiveContainer width="100%" height={300}>
            <LineChart
              data={curve}
              margin={{ top: 12, right: 20, bottom: 0, left: 12 }}
            >
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="score"
                domain={[0, 1]}
                tickFormatter={(v) => Number(v).toFixed(1)}
              />
              <YAxis
                label={{
                  value: "Normal density",
                  angle: -90,
                  position: "insideLeft",
                }}
              />
              <Tooltip
                formatter={(value: number, group) => [
                  value.toFixed(3),
                  `${group} density`,
                ]}
                labelFormatter={(score) =>
                  `Detector Score: ${(Number(score) * 100).toFixed(0)}%`
                }
              />
              {groups.map((group) => (
                <Line
                  key={group}
                  type="monotone"
                  dataKey={group}
                  stroke={colors[group]}
                  strokeWidth={3}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <p
            style={{
              textAlign: "center",
              fontSize: 16,
              margin: "0 20px 10px 72px",
            }}
          >
            Mean AI detector score (0 to 1)
          </p>
          <ul
            style={{
              display: "flex",
              justifyContent: "center",
              flexWrap: "wrap",
              gap: "4px 14px",
              listStyle: "none",
              margin: 0,
              padding: 0,
              fontSize: 16,
            }}
          >
            {groups.map((group) => (
              <li
                key={group}
                style={{ display: "flex", alignItems: "center", gap: 6 }}
              >
                <span
                  aria-hidden="true"
                  style={{ width: 14, borderTop: `3px solid ${colors[group]}` }}
                />
                {group}
              </li>
            ))}
          </ul>
        </div>

        <aside
          aria-labelledby="holdout-title"
          style={{
            flex: "1 1 285px",
            minWidth: 0,
            border: "1px solid #c8d1d8",
            borderRadius: 12,
            padding: 16,
            fontSize: 16,
          }}
        >
          <h2 id="holdout-title" style={{ fontSize: 20, marginTop: 0 }}>
            Holdout sanity check
          </h2>
          <p>
            Compare two reserved essays per country with the fitted{" "}
            {byStudyGroup ? "study group" : "country"} mean. These scores were
            viewed earlier, so use them as an informal check.
          </p>
          <table
            aria-labelledby="holdout-title"
            style={{
              width: "100%",
              borderCollapse: "collapse",
              textAlign: "right",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <thead>
              <tr>
                <th
                  scope="col"
                  style={{ textAlign: "left", padding: "6px 4px" }}
                >
                  Country
                </th>
                <th scope="col" style={{ padding: "6px 4px" }}>
                  Fitted mean
                </th>
                <th scope="col" style={{ padding: "6px 4px" }}>
                  Essay 1
                </th>
                <th scope="col" style={{ padding: "6px 4px" }}>
                  Essay 2
                </th>
              </tr>
            </thead>
            <tbody>
              {countries.map((country) => (
                <tr key={country} style={{ borderTop: "1px solid #c8d1d8" }}>
                  <th
                    scope="row"
                    style={{ textAlign: "left", padding: "6px 4px" }}
                  >
                    {country}
                  </th>
                  <td style={{ padding: "6px 4px" }}>
                    {stats.means[
                      byStudyGroup ? studyGroupByCountry[country] : country
                    ].toFixed(3)}
                  </td>
                  {holdout
                    .filter((row) => row.group === country)
                    .map((row, index) => (
                      <td key={index} style={{ padding: "6px 4px" }}>
                        {row.score.toFixed(3)}
                      </td>
                    ))}
                </tr>
              ))}
            </tbody>
          </table>
        </aside>
      </div>

      <section
        style={{
          border: "1px solid #c8d1d8",
          borderRadius: 12,
          padding: 18,
          marginTop: 14,
        }}
      >
        <h2 style={{ fontSize: 22, marginTop: 0 }}>
          Explore one mean parameter
        </h2>
        <p>
          The current best fit for {selectedGroup} is μ ={" "}
          {stats.means[selectedGroup].toFixed(3)}. Adjust μ below; the other
          group means and shared σ stay at their fitted values.
        </p>
        <label htmlFor="mean" style={{ display: "block" }}>
          Your guess for {selectedGroup} mean μ:{" "}
          <strong>{guess.toFixed(2)}</strong>
        </label>
        <input
          id="mean"
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={guess}
          onChange={(e) => setMeanGuess(Number(e.target.value))}
          style={{ width: "100%", minHeight: 32 }}
        />
        <p>
          Shared σ = {stats.sigma.toFixed(3)}. Score (log₁₀ likelihood) for this
          guess: <strong>{scoreAtGuess.toFixed(2)}</strong>. Higher is better;
          the best score is {bestScore.toFixed(2)} when all group means use
          their fitted values.
        </p>
      </section>

      <h2 style={{ fontSize: 22, marginTop: 28 }}>Observed scores by group</h2>
      <div style={{ overflowX: "auto" }}>
        <table
          style={{ borderCollapse: "collapse", width: "100%", minWidth: 320 }}
        >
          <caption style={{ textAlign: "left", padding: 8 }}>
            Detector outputs for the {active.length} non-holdout essays.
          </caption>
          <thead>
            <tr>
              {["Group", "Essays", "Mean score", "Sample SD"].map((label) => (
                <th
                  key={label}
                  scope="col"
                  style={{
                    textAlign: "left",
                    borderBottom: "2px solid #555",
                    padding: 9,
                  }}
                >
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {groups.map((group) => {
              const values = stats.members[group].map((row) => row.score);
              const sampleSd = Math.sqrt(
                values.reduce(
                  (sum, value) => sum + (value - stats.means[group]) ** 2,
                  0,
                ) /
                  (values.length - 1),
              );
              return (
                <tr key={group}>
                  <th
                    scope="row"
                    style={{
                      textAlign: "left",
                      borderBottom: "1px solid #bbb",
                      padding: 9,
                    }}
                  >
                    {group}
                  </th>
                  <td style={{ borderBottom: "1px solid #bbb", padding: 9 }}>
                    {values.length}
                  </td>
                  <td style={{ borderBottom: "1px solid #bbb", padding: 9 }}>
                    {(stats.means[group] * 100).toFixed(1)}%
                  </td>
                  <td style={{ borderBottom: "1px solid #bbb", padding: 9 }}>
                    {sampleSd.toFixed(3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        {" "}
        Nigeria's data was provided in the form of much more numerous but
        shorter essays compared to the other countries; longer essays were
        classified in chunks and then averaged, but this still may affect it's
        comparison with the other countries.
      </p>
      <p>
        Data: International Corpus of English timed examination essays (Kenya,
        Nigeria, India, Canada, and USA; student-held academic-use licenses).
        Detector models:{" "}
        <a href="https://huggingface.co/desklib/ai-text-detector-academic-v1.01">
          Desklib academic v1.01
        </a>{" "}
        and{" "}
        <a href="https://huggingface.co/desklib/ai-text-detector-v1.01">
          Desklib v1.01
        </a>
        . Scores were produced locally from both models.
      </p>
      <p>
        ICE-Canada credits: Department of Linguistics, University of Alberta;
        TESL Centre, Concordia University; and Strathy Language Unit, Queen’s
        University.
      </p>
    </main>
  );
}
