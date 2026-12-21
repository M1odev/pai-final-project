# Do AI writing detectors score student essays differently across countries?

An interactive research project built for Stanford’s _Probability for AI_ course. I compared two AI writing detectors on 94 human-written exam scripts from Kenya, Nigeria, India, Canada, and the United States.

![Project thumbnail asking how AI detector scores vary across countries](pai-final-thumbnail.png)

## What I found

The standard Desklib detector showed an overall difference in **mean scores** across the four countries with longer scripts (Kenya, India, Canada, and the USA; Welch’s ANOVA, p = 0.025). No individual country pair reached significance after adjustment for multiple comparisons. The academic detector gave US essays the highest average in that comparison (26.0%), while its overall result fell short of significance (p = 0.145).

Actual flags were rare among those 32 essays: the standard detector flagged zero and the academic detector flagged one. In the full 84-essay fitting sample, the detectors flagged 4 and 9 essays respectively, including 4 and 8 from Nigeria. Neither detector flagged any of the 10 reserved essays.

## How it works

- **Data.** I used timed exams from the International Corpus of English: 8 essays each from Kenya, India, Canada, and the USA, and 52 shorter scripts from Nigeria. Two additional scripts per country appear in the app as an informal holdout check.
- **Local inference.** I ran Desklib AI Text Detector v1.01 and its academic variant locally. The Python runner splits longer essays into balanced chunks of at most 700 content tokens, averages their detector outputs, and applies a 0.5 flag threshold.
- **Interactive model.** The React app fits a Normal distribution with one mean per group and a shared standard deviation. You can switch detectors, compare countries or the two study groups, and see how changing a mean affects the log₁₀ likelihood.

The small samples, uneven essay lengths, and different country sample sizes limit how far these findings can generalize. Chunk averaging handles the input limit, while length and other corpus differences could still affect detector scores.

## Run locally

```sh
npm ci
npm run dev
```

Open the local URL Vite prints. The app uses bundled numeric scores and needs no model downloads, API key, or external service. Run `npm run check` for the course’s app checks.

| Path                       | Contents                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------ |
| `app/`                     | React app and derived detector scores                                                |
| `tools/run_detectors.py`   | Local inference script for researchers with licensed exam extracts and model weights |
| [`SOURCES.md`](SOURCES.md) | Corpus credits, access information, and model references                             |

The portfolio version includes numeric scores without essay text, corpus identifiers, or model weights. The source essays are available for licensed academic use through the [International Corpus of English](https://www.ice-corpora.uzh.ch/en/access.html).
