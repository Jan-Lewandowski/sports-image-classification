"use client";

import { ChangeEvent, DragEvent, useEffect, useMemo, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:5000";

type ModelInfo = {
  key: string;
  displayName: string;
  description: string;
  primary: boolean;
  available: boolean;
  error: string | null;
  metricSplit: "valid" | "test";
  accuracy: number;
  macroF1: number;
  imageSize: number;
  preprocessing: "before" | "after";
  parameters: number;
};

type PredictionItem = {
  class: string;
  probability: number;
};

type Prediction = {
  status: "success" | "error";
  predictedClass?: string;
  confidence?: number;
  topPredictions?: PredictionItem[];
  inferenceTimeMs?: number;
  gradCam?: {
    targetClass: string;
    overlay: string;
  };
  error?: string;
};

type PredictionResponse = {
  primaryModel: string;
  predictions: Record<string, Prediction>;
  totalTimeMs: number;
};

type ClassMetric = {
  class: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
};

type ConfusedPair = {
  true_class: string;
  predicted_class: string;
  count: number;
};

const formatPercent = (value?: number) =>
  value === undefined ? "—" : `${(value * 100).toFixed(2)}%`;

const formatParameters = (value: number) =>
  value ? new Intl.NumberFormat("pl-PL").format(value) : "nie dotyczy";

const formatMetricValue = (label: string, value?: number) => {
  if (value === undefined) return "—";
  if (label === "Parametry") return formatParameters(value);
  if (label === "Klasy") return value;
  return formatPercent(value);
};

function ProbabilityBars({ items = [] }: { items?: PredictionItem[] }) {
  return (
    <div className="space-y-3">
      {items.map((item, index) => (
        <div key={item.class}>
          <div className="mb-1.5 flex items-center justify-between gap-4 text-sm">
            <span className="font-semibold">{item.class}</span>
            <span className="mono text-xs text-moss">{formatPercent(item.probability)}</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-moss/10">
            <div
              className={`bar h-full rounded-full ${index === 0 ? "bg-rust" : "bg-moss/65"}`}
              style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function ModelCard({
  model,
  prediction,
  agrees,
}: {
  model: ModelInfo;
  prediction?: Prediction;
  agrees?: boolean;
}) {
  return (
    <article className="metric-card flex h-full flex-col rounded-3xl p-5">
      <div className="mb-5 flex items-start justify-between gap-4">
        <div>
          <p className="mono mb-1 text-[11px] uppercase tracking-[0.18em] text-moss/70">
            {model.metricSplit === "test" ? "wynik testowy" : "wynik walidacyjny"}
          </p>
          <h3 className="text-xl font-extrabold">{model.displayName}</h3>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-bold ${
            model.available ? "bg-lime/55 text-moss" : "bg-rust/15 text-rust"
          }`}
        >
          {model.available ? "gotowy" : "niedostępny"}
        </span>
      </div>

      {prediction?.status === "success" ? (
        <>
          <div className="mb-5 border-l-2 border-rust pl-4">
            <p className="text-xs font-bold uppercase tracking-widest text-moss/60">
              przewidywana klasa
            </p>
            <p className="mt-1 text-2xl font-black">{prediction.predictedClass}</p>
            <p className="mono mt-1 text-xs text-moss">
              confidence {formatPercent(prediction.confidence)} · {prediction.inferenceTimeMs} ms
            </p>
          </div>
          <ProbabilityBars items={prediction.topPredictions} />
          {agrees !== undefined && (
            <p className={`mt-5 text-xs font-bold ${agrees ? "text-moss" : "text-rust"}`}>
              {agrees ? "Zgodny z MobileNetV3" : "Inna decyzja niż MobileNetV3"}
            </p>
          )}
        </>
      ) : prediction?.status === "error" ? (
        <p className="rounded-2xl bg-rust/10 p-4 text-sm text-rust">{prediction.error}</p>
      ) : (
        <p className="text-sm leading-6 text-moss/70">{model.description}</p>
      )}

      <div className="mt-auto grid grid-cols-2 gap-3 border-t border-moss/10 pt-5">
        <div>
          <p className="mono text-[10px] uppercase tracking-wider text-moss/55">Macro-F1</p>
          <p className="mt-1 font-black">{formatPercent(model.macroF1)}</p>
        </div>
        <div>
          <p className="mono text-[10px] uppercase tracking-wider text-moss/55">Wejście</p>
          <p className="mt-1 font-black">{model.imageSize}x{model.imageSize}</p>
        </div>
      </div>
    </article>
  );
}

export default function Home() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [classMetrics, setClassMetrics] = useState<ClassMetric[]>([]);
  const [confusedPairs, setConfusedPairs] = useState<ConfusedPair[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/api/models`).then((response) => response.json()),
      fetch(`${API_URL}/api/model-info/mobilenet-v3`).then((response) => response.json()),
    ])
      .then(([modelsResponse, detailsResponse]) => {
        setModels(modelsResponse.models);
        setClassMetrics(detailsResponse.classMetrics);
        setConfusedPairs(detailsResponse.confusedPairs);
      })
      .catch(() => setError("Nie udało się połączyć z backendem Flask."));
  }, []);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const primary = models.find((model) => model.primary);
  const comparisons = models.filter((model) => !model.primary);
  const primaryPrediction = result?.predictions[result.primaryModel];

  const agreement = useMemo(() => {
    if (!result || primaryPrediction?.status !== "success") return null;
    const successful = Object.values(result.predictions).filter(
      (prediction) => prediction.status === "success",
    );
    const matching = successful.filter(
      (prediction) => prediction.predictedClass === primaryPrediction.predictedClass,
    );
    return { matching: matching.length, total: successful.length };
  }, [result, primaryPrediction]);

  const chooseFile = (selected?: File) => {
    setError(null);
    setResult(null);
    if (!selected) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(selected.type)) {
      setError("Wybierz obraz JPEG, PNG albo WebP.");
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("Obraz nie może przekraczać 10 MB.");
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const onInput = (event: ChangeEvent<HTMLInputElement>) => {
    chooseFile(event.target.files?.[0]);
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  };

  const classify = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    const form = new FormData();
    form.append("image", file);
    try {
      const response = await fetch(`${API_URL}/api/predict`, { method: "POST", body: form });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error ?? "Klasyfikacja nie powiodła się.");
      setResult(payload);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Nieznany błąd.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="grid-paper min-h-screen">
      <section className="mx-auto max-w-7xl px-5 pb-14 pt-8 sm:px-8 lg:px-12">
        <header className="mb-12 flex flex-col justify-between gap-6 border-b border-moss/20 pb-8 md:flex-row md:items-end">
          <div>
            <p className="mono mb-4 text-xs font-semibold uppercase tracking-[0.28em] text-rust">
              Sports image classification / laboratorium modeli
            </p>
            <h1 className="max-w-4xl text-4xl font-black leading-[1.05] tracking-[-0.04em] sm:text-6xl">
              Jedno zdjęcie.
              <br />
              Pięć różnych decyzji.
            </h1>
          </div>
          <div className="max-w-sm text-sm leading-6 text-moss/75">
            MobileNetV3 jest modelem głównym. ResNet18, CNN, MLP i kNN pokazują,
            jak architektura oraz preprocessing zmieniają wynik klasyfikacji.
          </div>
        </header>

        <section className="mb-14 grid gap-6 lg:grid-cols-[0.9fr_1.1fr]">
          <div className="metric-card rounded-[2rem] p-6 sm:p-8">
            <div className="mb-6 flex items-center justify-between">
              <div>
                <p className="mono text-[11px] uppercase tracking-[0.2em] text-moss/60">
                  Wejście eksperymentu
                </p>
                <h2 className="mt-2 text-2xl font-black">Dodaj obraz sportu</h2>
              </div>
              <span className="mono rounded-full bg-moss px-3 py-1 text-[10px] text-paper">
                max 10 MB
              </span>
            </div>

            <label
              className={`relative flex min-h-72 cursor-pointer items-center justify-center overflow-hidden rounded-3xl border-2 border-dashed transition ${
                dragging ? "border-rust bg-rust/5" : "border-moss/25 bg-white/45 hover:border-moss/55"
              }`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              {preview ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={preview} alt="Podgląd obrazu" className="h-72 w-full object-cover" />
              ) : (
                <div className="px-8 text-center">
                  <div className="mx-auto mb-5 grid h-14 w-14 place-items-center rounded-full bg-lime text-2xl">
                    +
                  </div>
                  <p className="font-extrabold">Przeciągnij obraz lub kliknij</p>
                  <p className="mono mt-2 text-xs text-moss/55">JPEG · PNG · WEBP</p>
                </div>
              )}
              <input type="file" accept="image/jpeg,image/png,image/webp" onChange={onInput} className="sr-only" />
            </label>

            {file && (
              <p className="mono mt-3 truncate text-xs text-moss/65">
                {file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB
              </p>
            )}
            {error && <p className="mt-4 rounded-2xl bg-rust/10 p-4 text-sm font-semibold text-rust">{error}</p>}
            <button
              onClick={classify}
              disabled={!file || loading}
              className="mt-6 w-full rounded-2xl bg-ink px-6 py-4 text-sm font-extrabold uppercase tracking-[0.16em] text-paper transition hover:bg-moss disabled:cursor-not-allowed disabled:opacity-35"
            >
              {loading ? "Klasyfikowanie przez 5 modeli..." : "Klasyfikuj"}
            </button>
          </div>

          <div className="relative overflow-hidden rounded-[2rem] bg-ink p-6 text-paper shadow-panel sm:p-8">
            <div className="absolute -right-16 -top-16 h-52 w-52 rounded-full border-[38px] border-lime/10" />
            <p className="mono text-[11px] uppercase tracking-[0.22em] text-lime">Model główny</p>
            <div className="relative mt-5 flex flex-col gap-8">
              <div>
                <p className="text-sm text-paper/55">MobileNetV3 Small · pełny preprocessing</p>
                <h2 className="mt-2 text-4xl font-black sm:text-5xl">
                  {primaryPrediction?.status === "success"
                    ? primaryPrediction.predictedClass
                    : "Oczekuje na obraz"}
                </h2>
                {primaryPrediction?.status === "success" && (
                  <p className="mono mt-3 text-sm text-lime">
                    confidence {formatPercent(primaryPrediction.confidence)} ·{" "}
                    {primaryPrediction.inferenceTimeMs} ms
                  </p>
                )}
              </div>

              {primaryPrediction?.status === "success" ? (
                <ProbabilityBars items={primaryPrediction.topPredictions} />
              ) : (
                <p className="max-w-lg text-sm leading-7 text-paper/60">
                  Wynik MobileNetV3 będzie prezentowany jako główna decyzja. Poniżej
                  zobaczysz, czy prostsze oraz większe modele podjęły tę samą decyzję.
                </p>
              )}

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {[
                  ["Test accuracy", primary?.accuracy],
                  ["Test macro-F1", primary?.macroF1],
                  ["Parametry", primary?.parameters],
                  ["Klasy", 22],
                ].map(([label, value]) => (
                  <div key={String(label)} className="rounded-2xl border border-paper/10 bg-paper/5 p-4">
                    <p className="mono text-[9px] uppercase tracking-wider text-paper/45">{label}</p>
                    <p className="mt-2 text-lg font-black">
                      {formatMetricValue(String(label), value === undefined ? undefined : Number(value))}
                    </p>
                  </div>
                ))}
              </div>
              {agreement && (
                <div className="rounded-2xl bg-lime px-5 py-4 text-sm font-extrabold text-ink">
                  {agreement.matching} z {agreement.total} dostępnych modeli wskazało klasę{" "}
                  {primaryPrediction?.predictedClass}.
                </div>
              )}
            </div>
          </div>
        </section>

        {primaryPrediction?.status === "success" && primaryPrediction.gradCam && preview && (
          <section className="mb-16">
            <div className="mb-6 max-w-3xl">
              <p className="mono text-[11px] uppercase tracking-[0.2em] text-rust">
                Interpretacja decyzji modelu
              </p>
              <h2 className="mt-2 text-3xl font-black">Wizualizacja uwagi Grad-CAM</h2>
              <p className="mt-3 text-sm leading-6 text-moss/70">
                Mapa pokazuje fragmenty obrazu, które miały największy wpływ na decyzję
                MobileNetV3 dla klasy <strong>{primaryPrediction.gradCam.targetClass}</strong>.
                Jaśniejsze, czerwono-żółte obszary oznaczają większą aktywację modelu.
              </p>
            </div>
            <div className="grid gap-5 lg:grid-cols-2">
              <figure className="metric-card overflow-hidden rounded-[2rem] p-4">
                <div className="relative aspect-square overflow-hidden rounded-3xl bg-ink/5">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={preview} alt="Oryginalny obraz" className="h-full w-full object-cover" />
                </div>
                <figcaption className="mono px-2 pb-1 pt-4 text-xs uppercase tracking-wider text-moss/60">
                  Oryginalny obraz
                </figcaption>
              </figure>
              <figure className="metric-card overflow-hidden rounded-[2rem] p-4">
                <div className="relative aspect-square overflow-hidden rounded-3xl bg-ink/5">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={primaryPrediction.gradCam.overlay}
                    alt="Mapa uwagi Grad-CAM"
                    className="h-full w-full object-cover"
                  />
                </div>
                <figcaption className="mono flex items-center justify-between gap-3 px-2 pb-1 pt-4 text-xs uppercase tracking-wider text-moss/60">
                  <span>Grad-CAM · {primaryPrediction.gradCam.targetClass}</span>
                  <span className="rounded-full bg-rust/10 px-2 py-1 text-rust">wysoka uwaga</span>
                </figcaption>
              </figure>
            </div>
            <p className="mono mt-4 text-[11px] leading-5 text-moss/55">
              Grad-CAM jest metodą interpretacyjną. Pokazuje względnie istotne regiony ostatniej
              warstwy konwolucyjnej, ale nie stanowi pełnego wyjaśnienia sposobu działania modelu.
            </p>
          </section>
        )}

        <section className="mb-16">
          <div className="mb-6 flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
            <div>
              <p className="mono text-[11px] uppercase tracking-[0.2em] text-rust">Eksperyment porównawczy</p>
              <h2 className="mt-2 text-3xl font-black">Porównanie modeli</h2>
            </div>
            {result && <p className="mono text-xs text-moss/65">łączny czas: {result.totalTimeMs} ms</p>}
          </div>
          <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4">
            {comparisons.map((model) => (
              <ModelCard
                key={model.key}
                model={model}
                prediction={result?.predictions[model.key]}
                agrees={
                  result && primaryPrediction?.status === "success"
                    ? result.predictions[model.key]?.predictedClass === primaryPrediction.predictedClass
                    : undefined
                }
              />
            ))}
          </div>
          <p className="mono mt-4 text-[11px] leading-5 text-moss/55">
            Confidence różnych modeli nie jest bezpośrednio porównywalne bez dodatkowej kalibracji.
            Wyniki referencyjne modeli porównawczych pochodzą ze zbioru walidacyjnego.
          </p>
        </section>

        <section className="mb-16 grid gap-5 sm:grid-cols-2 lg:grid-cols-5">
          {models.map((model, index) => (
            <div key={model.key} className="metric-card rounded-3xl p-5">
              <p className="mono text-[10px] uppercase tracking-[0.16em] text-rust">miejsce {index + 1}</p>
              <p className="mt-2 font-black">{model.displayName}</p>
              <p className="mt-5 text-2xl font-black">{formatPercent(model.macroF1)}</p>
              <p className="mono mt-1 text-[10px] uppercase text-moss/50">
                macro-F1 · {model.metricSplit}
              </p>
            </div>
          ))}
        </section>

        <section className="mb-16 grid gap-6 lg:grid-cols-[1.2fr_0.8fr]">
          <div className="metric-card overflow-hidden rounded-[2rem] p-6 sm:p-8">
            <p className="mono text-[11px] uppercase tracking-[0.2em] text-rust">Końcowa ewaluacja</p>
            <h2 className="mt-2 text-3xl font-black">Macierz pomyłek MobileNetV3</h2>
            <p className="mb-6 mt-3 max-w-2xl text-sm leading-6 text-moss/70">
              Przekątna przedstawia poprawne klasyfikacje. Wartości poza przekątną pokazują,
              które sporty są wizualnie najtrudniejsze do rozróżnienia.
            </p>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={`${API_URL}/api/model-info/mobilenet-v3/confusion-matrix`}
              alt="Macierz pomyłek MobileNetV3"
              className="w-full rounded-2xl border border-moss/10"
            />
          </div>
          <div className="metric-card rounded-[2rem] p-6 sm:p-8">
            <p className="mono text-[11px] uppercase tracking-[0.2em] text-rust">Najczęstsze pomyłki</p>
            <h2 className="mt-2 text-3xl font-black">Podobieństwa wizualne</h2>
            <div className="mt-7 space-y-4">
              {confusedPairs.slice(0, 7).map((pair) => (
                <div key={`${pair.true_class}-${pair.predicted_class}`} className="border-b border-moss/10 pb-4">
                  <div className="flex items-center justify-between gap-3">
                    <p className="font-extrabold">{pair.true_class} → {pair.predicted_class}</p>
                    <span className="mono rounded-full bg-rust/10 px-2.5 py-1 text-xs text-rust">{pair.count}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="metric-card rounded-[2rem] p-6 sm:p-8">
          <div className="mb-7">
            <p className="mono text-[11px] uppercase tracking-[0.2em] text-rust">22 klasy testowe</p>
            <h2 className="mt-2 text-3xl font-black">Metryki MobileNetV3 per klasa</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b-2 border-moss/20 mono text-[10px] uppercase tracking-wider text-moss/55">
                  <th className="pb-3">Klasa</th>
                  <th className="pb-3">Precision</th>
                  <th className="pb-3">Recall</th>
                  <th className="pb-3">F1</th>
                  <th className="pb-3">Liczba obrazów</th>
                </tr>
              </thead>
              <tbody>
                {classMetrics.map((metric) => (
                  <tr key={metric.class} className="border-b border-moss/10">
                    <td className="py-3 font-bold">{metric.class}</td>
                    <td className="mono py-3 text-xs">{formatPercent(metric.precision)}</td>
                    <td className="mono py-3 text-xs">{formatPercent(metric.recall)}</td>
                    <td className="mono py-3 text-xs font-semibold text-rust">{formatPercent(metric.f1)}</td>
                    <td className="mono py-3 text-xs">{metric.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </section>
    </main>
  );
}
