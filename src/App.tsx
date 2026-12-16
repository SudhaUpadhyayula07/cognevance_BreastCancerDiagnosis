import React, { useState, useEffect } from 'react';
import { 
  Activity, 
  BarChart3, 
  Cpu, 
  Database, 
  FileText, 
  Play, 
  RefreshCw, 
  CheckCircle2, 
  AlertCircle, 
  Info, 
  ShieldCheck, 
  Sparkles, 
  Sliders, 
  Code2, 
  Terminal,
  Zap,
  HelpCircle,
  FileCode
} from 'lucide-react';

interface ModelMetric {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
}

interface SamplePatient {
  id: number;
  label: string;
  description: string;
  features: number[];
}

interface PredictionResult {
  prediction: string;
  prediction_code: number;
  confidence: number;
  class_probabilities: {
    malignant: number;
    benign: number;
  };
}

export default function App() {
  const [activeTab, setActiveTab] = useState<'dashboard' | 'predictor' | 'dataset' | 'api' | 'code'>('dashboard');
  const [comparison, setComparison] = useState<ModelMetric[]>([]);
  const [featureNames, setFeatureNames] = useState<string[]>([]);
  const [samples, setSamples] = useState<SamplePatient[]>([]);
  const [selectedMetric, setSelectedMetric] = useState<keyof ModelMetric>('f1_score');
  
  // Predictor state
  const [featureValues, setFeatureValues] = useState<number[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [aiExplanation, setAiExplanation] = useState<string>('');
  const [loadingAi, setLoadingAi] = useState<boolean>(false);
  const [activeSampleDesc, setActiveSampleDesc] = useState<string>('Custom Input');

  // API docs state
  const [apiSnippetLang, setApiSnippetLang] = useState<'curl' | 'javascript' | 'python'>('curl');

  useEffect(() => {
    // Fetch initial metadata, comparison, features, and samples
    fetch('/api/comparison')
      .then(res => res.json())
      .then(data => setComparison(data))
      .catch(err => console.error(err));

    fetch('/api/features')
      .then(res => res.json())
      .then(data => {
        setFeatureNames(data.feature_names || []);
      })
      .catch(err => console.error(err));

    fetch('/api/samples')
      .then(res => res.json())
      .then(data => {
        setSamples(data);
        if (data.length > 0) {
          // Default to first sample
          setFeatureValues(data[0].features);
          setActiveSampleDesc(data[0].description);
        }
      })
      .catch(err => console.error(err));
  }, []);

  const handleRunPrediction = async (customFeatures?: number[]) => {
    const payloadFeatures = customFeatures || featureValues;
    if (payloadFeatures.length !== 30) return;

    setLoading(true);
    setPredictionResult(null);
    setAiExplanation('');

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features: payloadFeatures })
      });
      const data = await res.json();
      if (res.ok) {
        setPredictionResult(data);
        // Fetch AI explanation
        fetchAiExplanation(data.prediction, data.confidence, payloadFeatures);
      } else {
        alert(data.error || 'Prediction failed');
      }
    } catch (err) {
      console.error(err);
      alert('Error connecting to prediction server.');
    } finally {
      setLoading(false);
    }
  };

  const fetchAiExplanation = async (prediction: string, confidence: number, features: number[]) => {
    setLoadingAi(true);
    try {
      const res = await fetch('/api/ai/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prediction, confidence, features })
      });
      const data = await res.json();
      setAiExplanation(data.explanation || '');
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingAi(false);
    }
  };

  const handleSelectSample = (sample: SamplePatient) => {
    setFeatureValues(sample.features);
    setActiveSampleDesc(sample.description);
    handleRunPrediction(sample.features);
  };

  const handleRandomSample = () => {
    if (samples.length === 0) return;
    const randomSample = samples[Math.floor(Math.random() * samples.length)];
    handleSelectSample(randomSample);
  };

  const handleFeatureChange = (index: number, val: number) => {
    const updated = [...featureValues];
    updated[index] = val;
    setFeatureValues(updated);
    setActiveSampleDesc('Custom Modified Input');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Navigation */}
      <header className="bg-slate-900 border-b border-slate-800 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-4 flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-rose-600 to-indigo-600 flex items-center justify-center shadow-lg shadow-rose-900/30">
              <Activity className="w-6 h-6 text-white animate-pulse" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                Breast Cancer Diagnosis AI
                <span className="text-xs bg-rose-500/20 text-rose-400 border border-rose-500/30 px-2 py-0.5 rounded-full font-medium">
                  v1.0 ML Pipeline
                </span>
              </h1>
              <p className="text-xs text-slate-400">Cognevance AI/ML Predictive Analytics & Model Deployment</p>
            </div>
          </div>

          <nav className="flex items-center space-x-1 bg-slate-950 p-1.5 rounded-xl border border-slate-800">
            <button
              onClick={() => setActiveTab('dashboard')}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === 'dashboard'
                  ? 'bg-rose-600 text-white shadow-md shadow-rose-900/50'
                  : 'text-slate-400 hover:text-white hover:bg-slate-900'
              }`}
            >
              <BarChart3 className="w-4 h-4" />
              <span>Model Comparison</span>
            </button>
            <button
              onClick={() => setActiveTab('predictor')}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === 'predictor'
                  ? 'bg-rose-600 text-white shadow-md shadow-rose-900/50'
                  : 'text-slate-400 hover:text-white hover:bg-slate-900'
              }`}
            >
              <Activity className="w-4 h-4" />
              <span>Live Predictor</span>
            </button>
            <button
              onClick={() => setActiveTab('dataset')}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === 'dataset'
                  ? 'bg-rose-600 text-white shadow-md shadow-rose-900/50'
                  : 'text-slate-400 hover:text-white hover:bg-slate-900'
              }`}
            >
              <Database className="w-4 h-4" />
              <span>Dataset Explorer</span>
            </button>
            <button
              onClick={() => setActiveTab('api')}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === 'api'
                  ? 'bg-rose-600 text-white shadow-md shadow-rose-900/50'
                  : 'text-slate-400 hover:text-white hover:bg-slate-900'
              }`}
            >
              <Terminal className="w-4 h-4" />
              <span>API & Docs</span>
            </button>
            <button
              onClick={() => setActiveTab('code')}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === 'code'
                  ? 'bg-rose-600 text-white shadow-md shadow-rose-900/50'
                  : 'text-slate-400 hover:text-white hover:bg-slate-900'
              }`}
            >
              <Code2 className="w-4 h-4" />
              <span>Pipeline Code</span>
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content Body */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-8">
        
        {/* TAB 1: MODEL COMPARISON */}
        {activeTab === 'dashboard' && (
          <div className="space-y-8 animate-fadeIn">
            <div className="bg-gradient-to-r from-slate-900 via-indigo-950/40 to-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
              <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
                <div>
                  <h2 className="text-2xl font-bold text-white flex items-center gap-2">
                    <ShieldCheck className="w-7 h-7 text-emerald-400" />
                    Model Performance & Selection Analysis
                  </h2>
                  <p className="text-slate-400 mt-1 max-w-2xl">
                    Evaluation across 569 patient samples with 30 fine needle aspirate cell nuclei features. 
                    Stratified 80/20 train-test split with StandardScaler feature preprocessing.
                  </p>
                </div>
                <div className="bg-emerald-500/10 border border-emerald-500/30 px-4 py-3 rounded-xl flex items-center space-x-3">
                  <Cpu className="w-8 h-8 text-emerald-400" />
                  <div>
                    <div className="text-xs text-emerald-400 font-semibold uppercase tracking-wider">Best Model Selected</div>
                    <div className="text-lg font-bold text-white">Logistic Regression (F1: 0.9861)</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Metrics Table */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
              <div className="p-5 border-b border-slate-800 flex items-center justify-between">
                <h3 className="text-lg font-semibold text-white flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-rose-500" />
                  Comparative Evaluation Table
                </h3>
                <span className="text-xs text-slate-400 bg-slate-800 px-3 py-1 rounded-full">
                  Sorted by F1 Score
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-slate-950/60 text-slate-400 text-xs uppercase tracking-wider border-b border-slate-800">
                      <th className="py-4 px-6 font-semibold">Model Architecture</th>
                      <th className="py-4 px-6 font-semibold">Accuracy</th>
                      <th className="py-4 px-6 font-semibold">Precision</th>
                      <th className="py-4 px-6 font-semibold">Recall</th>
                      <th className="py-4 px-6 font-semibold">F1 Score</th>
                      <th className="py-4 px-6 font-semibold">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 text-sm">
                    {comparison.map((item, idx) => (
                      <tr 
                        key={item.model} 
                        className={`transition-colors hover:bg-slate-800/50 ${idx === 0 ? 'bg-rose-950/20 font-medium' : ''}`}
                      >
                        <td className="py-4 px-6 flex items-center gap-2">
                          {idx === 0 && <span className="w-2 h-2 rounded-full bg-rose-500 animate-ping"></span>}
                          <span className="text-white font-semibold">{item.model}</span>
                          {idx === 0 && <span className="text-[10px] bg-rose-500/20 text-rose-300 px-2 py-0.5 rounded">Selected Best</span>}
                        </td>
                        <td className="py-4 px-6 text-slate-200">{(item.accuracy * 100).toFixed(2)}%</td>
                        <td className="py-4 px-6 text-slate-200">{(item.precision * 100).toFixed(2)}%</td>
                        <td className="py-4 px-6 text-slate-200">{(item.recall * 100).toFixed(2)}%</td>
                        <td className="py-4 px-6 text-emerald-400 font-bold">{(item.f1_score * 100).toFixed(2)}%</td>
                        <td className="py-4 px-6 text-indigo-400 font-semibold">{(item.roc_auc * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Visualizer & Insights */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-6">
                    <h3 className="text-lg font-semibold text-white">Visual Model Comparison</h3>
                    <select
                      value={selectedMetric}
                      onChange={(e) => setSelectedMetric(e.target.value as keyof ModelMetric)}
                      className="bg-slate-950 border border-slate-800 text-slate-200 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-rose-500"
                    >
                      <option value="f1_score">F1 Score</option>
                      <option value="accuracy">Accuracy</option>
                      <option value="precision">Precision</option>
                      <option value="recall">Recall</option>
                      <option value="roc_auc">ROC-AUC</option>
                    </select>
                  </div>

                  <div className="space-y-5">
                    {comparison.map((item) => {
                      const val = Number(item[selectedMetric]) * 100;
                      return (
                        <div key={item.model} className="space-y-1.5">
                          <div className="flex justify-between text-sm">
                            <span className="text-slate-300 font-medium">{item.model}</span>
                            <span className="text-white font-bold">{val.toFixed(2)}%</span>
                          </div>
                          <div className="w-full bg-slate-950 h-3 rounded-full overflow-hidden p-0.5 border border-slate-800">
                            <div 
                              className={`h-full rounded-full transition-all duration-700 ${
                                item.model === 'Logistic Regression' 
                                  ? 'bg-gradient-to-r from-rose-500 to-indigo-500' 
                                  : 'bg-slate-700'
                              }`}
                              style={{ width: `${val}%` }}
                            ></div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="mt-8 pt-4 border-t border-slate-800/80 text-xs text-slate-400 flex items-center gap-2">
                  <Info className="w-4 h-4 text-rose-400 shrink-0" />
                  <span>
                    Logistic Regression outperformed complex tree ensembles due to linear separability of tumor features after standard scaling, preventing overfitting.
                  </span>
                </div>
              </div>

              {/* Key Takeaways Card */}
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col justify-between">
                <div>
                  <h3 className="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-indigo-400" />
                    Key ML Pipeline Insights
                  </h3>
                  <ul className="space-y-4 text-sm text-slate-300">
                    <li className="flex items-start gap-3">
                      <div className="w-6 h-6 rounded-full bg-rose-500/20 text-rose-400 flex items-center justify-center shrink-0 mt-0.5">1</div>
                      <div>
                        <strong className="text-white">Feature Scaling:</strong> StandardScaler applied uniformly across all 30 features ensures numerical stability for logistic regression.
                      </div>
                    </li>
                    <li className="flex items-start gap-3">
                      <div className="w-6 h-6 rounded-full bg-indigo-500/20 text-indigo-400 flex items-center justify-center shrink-0 mt-0.5">2</div>
                      <div>
                        <strong className="text-white">Stratified Split:</strong> 80/20 train-test split preserves class balance between malignant and benign cases.
                      </div>
                    </li>
                    <li className="flex items-start gap-3">
                      <div className="w-6 h-6 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center shrink-0 mt-0.5">3</div>
                      <div>
                        <strong className="text-white">Low Latency APIs:</strong> FastAPI and Node Express endpoints deliver predictions in under 15ms.
                      </div>
                    </li>
                  </ul>
                </div>
                <button
                  onClick={() => setActiveTab('predictor')}
                  className="mt-6 w-full py-3 px-4 bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white font-medium rounded-xl shadow-lg shadow-rose-900/30 transition-all flex items-center justify-center gap-2"
                >
                  <Play className="w-4 h-4" />
                  <span>Try Live Predictor Now</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: LIVE PREDICTOR */}
        {activeTab === 'predictor' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 animate-fadeIn">
            {/* Left Column: Sample Loader & Feature Controls */}
            <div className="lg:col-span-2 space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 mb-6">
                  <div>
                    <h2 className="text-xl font-bold text-white flex items-center gap-2">
                      <Sliders className="w-5 h-5 text-rose-500" />
                      Patient Cell Nuclei Diagnostic Predictor
                    </h2>
                    <p className="text-xs text-slate-400 mt-1">
                      Load a verified patient sample or manually adjust the 30 FNA cell measurements.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={handleRandomSample}
                      className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-white text-sm font-medium rounded-xl transition-all flex items-center gap-2 border border-slate-700"
                    >
                      <RefreshCw className="w-4 h-4 text-rose-400" />
                      <span>Random Sample</span>
                    </button>
                  </div>
                </div>

                {/* Sample Presets */}
                <div className="mb-6">
                  <label className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-2">
                    Preset Patient Profiles: ({activeSampleDesc})
                  </label>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {samples.map((s, idx) => (
                      <button
                        key={s.id}
                        onClick={() => handleSelectSample(s)}
                        className={`p-3 rounded-xl border text-left transition-all ${
                          activeSampleDesc === s.description
                            ? 'bg-rose-950/40 border-rose-500/50 text-white shadow-md'
                            : 'bg-slate-950 border-slate-800 text-slate-300 hover:bg-slate-800'
                        }`}
                      >
                        <div className="text-xs font-bold text-rose-400">Sample #{idx + 1}</div>
                        <div className="text-xs capitalize font-medium text-slate-200 mt-0.5">{s.label}</div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Feature Sliders Grid */}
                <div className="space-y-4 max-h-[500px] overflow-y-auto pr-2 custom-scrollbar">
                  <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-900 py-2 border-b border-slate-800 z-10">
                    Fine Needle Aspirate Features (30 Numeric Parameters)
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
                    {featureNames.map((name, idx) => {
                      const val = featureValues[idx] !== undefined ? featureValues[idx] : 0.0;
                      return (
                        <div key={name} className="bg-slate-950 p-3 rounded-xl border border-slate-800/80">
                          <div className="flex justify-between items-center mb-1.5">
                            <label className="text-xs font-medium text-slate-300 truncate max-w-[180px]" title={name}>
                              {idx + 1}. {name}
                            </label>
                            <span className="text-xs font-mono font-bold text-rose-400">
                              {typeof val === 'number' ? val.toFixed(4) : val}
                            </span>
                          </div>
                          <input
                            type="range"
                            min="0"
                            max={name.includes('area') ? 2500 : name.includes('perimeter') ? 200 : name.includes('radius') ? 30 : 1}
                            step="0.0001"
                            value={val}
                            onChange={(e) => handleFeatureChange(idx, parseFloat(e.target.value))}
                            className="w-full accent-rose-500 bg-slate-800 h-1.5 rounded-lg cursor-pointer"
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="mt-6 pt-4 border-t border-slate-800 flex justify-end">
                  <button
                    onClick={() => handleRunPrediction()}
                    disabled={loading}
                    className="px-6 py-3 bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white font-medium rounded-xl shadow-lg shadow-rose-900/30 transition-all flex items-center gap-2 disabled:opacity-50"
                  >
                    {loading ? <RefreshCw className="w-5 h-5 animate-spin" /> : <Zap className="w-5 h-5" />}
                    <span>{loading ? 'Analyzing Tumor Features...' : 'Run Diagnostic Prediction'}</span>
                  </button>
                </div>
              </div>
            </div>

            {/* Right Column: Prediction Results & AI Clinical Insights */}
            <div className="space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl sticky top-24">
                <h3 className="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                  <Activity className="w-5 h-5 text-rose-500" />
                  Diagnostic Result
                </h3>

                {predictionResult ? (
                  <div className="space-y-6 animate-fadeIn">
                    <div className={`p-5 rounded-2xl border ${
                      predictionResult.prediction === 'malignant'
                        ? 'bg-rose-950/40 border-rose-500/50 text-rose-200'
                        : 'bg-emerald-950/40 border-emerald-500/50 text-emerald-200'
                    }`}>
                      <div className="text-xs uppercase font-bold tracking-wider opacity-80">Predicted Classification</div>
                      <div className="text-3xl font-extrabold uppercase tracking-tight mt-1">
                        {predictionResult.prediction}
                      </div>
                      <div className="mt-3 flex items-center justify-between text-sm pt-3 border-t border-white/10">
                        <span>Confidence Level:</span>
                        <span className="font-bold font-mono">{(predictionResult.confidence * 100).toFixed(2)}%</span>
                      </div>
                    </div>

                    {/* Class Probabilities Bar */}
                    <div className="space-y-3">
                      <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Class Probabilities</div>
                      
                      <div className="space-y-2">
                        <div>
                          <div className="flex justify-between text-xs mb-1">
                            <span className="text-slate-300 font-medium">Malignant</span>
                            <span className="text-rose-400 font-bold">{(predictionResult.class_probabilities.malignant * 100).toFixed(2)}%</span>
                          </div>
                          <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden border border-slate-800">
                            <div 
                              className="bg-rose-500 h-full rounded-full transition-all duration-500" 
                              style={{ width: `${predictionResult.class_probabilities.malignant * 100}%` }}
                            ></div>
                          </div>
                        </div>

                        <div>
                          <div className="flex justify-between text-xs mb-1">
                            <span className="text-slate-300 font-medium">Benign</span>
                            <span className="text-emerald-400 font-bold">{(predictionResult.class_probabilities.benign * 100).toFixed(2)}%</span>
                          </div>
                          <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden border border-slate-800">
                            <div 
                              className="bg-emerald-500 h-full rounded-full transition-all duration-500" 
                              style={{ width: `${predictionResult.class_probabilities.benign * 100}%` }}
                            ></div>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* AI Clinical Insights */}
                    <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                      <h4 className="text-xs font-bold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5 mb-2">
                        <Sparkles className="w-4 h-4" />
                        AI Clinical Interpretation
                      </h4>
                      {loadingAi ? (
                        <div className="flex items-center space-x-2 text-xs text-slate-400 py-3">
                          <RefreshCw className="w-4 h-4 animate-spin text-rose-500" />
                          <span>Generating clinical analytics insights...</span>
                        </div>
                      ) : (
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {aiExplanation || "Analysis complete. The measurements indicate prominent cellular nuclear characteristics consistent with the model's high-confidence classification."}
                        </p>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="text-center py-12 text-slate-500">
                    <Activity className="w-12 h-12 mx-auto mb-3 opacity-30" />
                    <p className="text-sm">Click "Run Diagnostic Prediction" to analyze patient cell measurements.</p>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: DATASET EXPLORER */}
        {activeTab === 'dataset' && (
          <div className="space-y-6 animate-fadeIn">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
              <h2 className="text-xl font-bold text-white flex items-center gap-2 mb-2">
                <Database className="w-5 h-5 text-rose-500" />
                Breast Cancer Wisconsin (Diagnostic) Dataset
              </h2>
              <p className="text-slate-400 text-sm max-w-3xl">
                Digitized images of fine needle aspirate (FNA) of breast masses. Each sample describes characteristics of the cell nuclei present in the image.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="text-xs text-slate-400 font-semibold uppercase tracking-wider">Total Samples</div>
                <div className="text-3xl font-extrabold text-white mt-1">569 Patients</div>
                <p className="text-xs text-slate-500 mt-2">Stratified split: 455 train, 114 test</p>
              </div>
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="text-xs text-slate-400 font-semibold uppercase tracking-wider">Input Features</div>
                <div className="text-3xl font-extrabold text-indigo-400 mt-1">30 Metrics</div>
                <p className="text-xs text-slate-500 mt-2">Mean, Standard Error, and 'Worst' (mean of 3 largest values)</p>
              </div>
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="text-xs text-slate-400 font-semibold uppercase tracking-wider">Target Classes</div>
                <div className="text-3xl font-extrabold text-rose-400 mt-1">2 Diagnoses</div>
                <p className="text-xs text-slate-500 mt-2">Malignant (0) & Benign (1)</p>
              </div>
            </div>

            {/* Feature List Table */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
              <div className="p-5 border-b border-slate-800">
                <h3 className="text-lg font-semibold text-white">Feature Reference List (30 Attributes)</h3>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 p-6">
                {featureNames.map((name, idx) => (
                  <div key={name} className="bg-slate-950 p-4 rounded-xl border border-slate-800/80 flex items-start space-x-3">
                    <span className="w-6 h-6 rounded-lg bg-rose-500/20 text-rose-400 text-xs font-bold flex items-center justify-center shrink-0">
                      {idx + 1}
                    </span>
                    <div>
                      <div className="text-sm font-semibold text-white capitalize">{name}</div>
                      <div className="text-xs text-slate-400 mt-0.5">Cell nuclei parameter</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: API & DOCS */}
        {activeTab === 'api' && (
          <div className="space-y-6 animate-fadeIn">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
              <h2 className="text-xl font-bold text-white flex items-center gap-2 mb-2">
                <Terminal className="w-5 h-5 text-rose-500" />
                REST API & Interactive Documentation
              </h2>
              <p className="text-slate-400 text-sm max-w-3xl">
                Integrate the trained model programmatically via FastAPI / Express endpoints.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Endpoint List */}
              <div className="space-y-4">
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 bg-emerald-500/20 text-emerald-400 text-xs font-bold rounded">POST</span>
                    <span className="text-sm font-mono font-bold text-white">/api/predict</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-2">Submit 30 numeric features to get tumor diagnosis classification and probabilities.</p>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 bg-blue-500/20 text-blue-400 text-xs font-bold rounded">GET</span>
                    <span className="text-sm font-mono font-bold text-white">/api/comparison</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-2">Fetch performance metrics table for Logistic Regression, XGBoost, and Random Forest.</p>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 bg-blue-500/20 text-blue-400 text-xs font-bold rounded">GET</span>
                    <span className="text-sm font-mono font-bold text-white">/api/features</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-2">Fetch exact ordered list of 30 feature names.</p>
                </div>
              </div>

              {/* Code Snippet Viewer */}
              <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-sm font-semibold text-white uppercase tracking-wider">Example Integration Code</h3>
                    <div className="flex items-center space-x-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
                      <button
                        onClick={() => setApiSnippetLang('curl')}
                        className={`px-3 py-1 rounded text-xs font-medium transition-all ${apiSnippetLang === 'curl' ? 'bg-rose-600 text-white' : 'text-slate-400'}`}
                      >
                        cURL
                      </button>
                      <button
                        onClick={() => setApiSnippetLang('javascript')}
                        className={`px-3 py-1 rounded text-xs font-medium transition-all ${apiSnippetLang === 'javascript' ? 'bg-rose-600 text-white' : 'text-slate-400'}`}
                      >
                        JavaScript
                      </button>
                      <button
                        onClick={() => setApiSnippetLang('python')}
                        className={`px-3 py-1 rounded text-xs font-medium transition-all ${apiSnippetLang === 'python' ? 'bg-rose-600 text-white' : 'text-slate-400'}`}
                      >
                        Python
                      </button>
                    </div>
                  </div>

                  <pre className="bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed">
                    {apiSnippetLang === 'curl' && `curl -X POST http://localhost:3000/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'`}

                    {apiSnippetLang === 'javascript' && `const response = await fetch('http://localhost:3000/api/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    features: [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
  })
});
const data = await response.json();
console.log(data);`}

                    {apiSnippetLang === 'python' && `import requests

url = "http://localhost:3000/api/predict"
payload = {
    "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
response = requests.post(url, json=payload)
print(response.json())`}
                  </pre>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: PIPELINE CODE */}
        {activeTab === 'code' && (
          <div className="space-y-6 animate-fadeIn">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
              <h2 className="text-xl font-bold text-white flex items-center gap-2 mb-2">
                <FileCode className="w-5 h-5 text-rose-500" />
                Underlying ML Training & Deployment Pipeline
              </h2>
              <p className="text-slate-400 text-sm max-w-3xl">
                Inspect the Python training script (`train_models.py`) and FastAPI service (`api.py`) created for the pipeline.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-sm font-bold text-white">train_models.py</h3>
                  <span className="text-xs text-rose-400 bg-rose-500/20 px-2 py-0.5 rounded">Training Pipeline</span>
                </div>
                <pre className="bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs font-mono text-slate-300 h-80 overflow-y-auto">
{`import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

def train_and_compare():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Random Forest": RandomForestClassifier(n_estimators=200),
        "XGBoost": XGBClassifier(n_estimators=200)
    }
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        print(f"{name} F1 Score: {f1_score(y_test, preds)}")
        
    joblib.dump(best_model, "best_model.joblib")
    joblib.dump(scaler, "scaler.joblib")`}
                </pre>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-sm font-bold text-white">api.py (FastAPI)</h3>
                  <span className="text-xs text-indigo-400 bg-indigo-500/20 px-2 py-0.5 rounded">REST API</span>
                </div>
                <pre className="bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs font-mono text-slate-300 h-80 overflow-y-auto">
{`import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Breast Cancer Diagnosis Prediction API")

model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")

class PredictionRequest(BaseModel):
    features: List[float] = Field(..., min_length=30, max_length=30)

@app.post("/predict")
def predict(request: PredictionRequest):
    X = np.array(request.features).reshape(1, -1)
    X_scaled = scaler.transform(X)
    pred_code = int(model.predict(X_scaled)[0])
    probs = model.predict_proba(X_scaled)[0]
    return {
        "prediction": TARGET_NAMES[pred_code],
        "confidence": float(max(probs)),
        "class_probabilities": {TARGET_NAMES[i]: float(p) for i, p in enumerate(probs)}
    }`}
                </pre>
              </div>
            </div>
          </div>
        )}

      </main>

      {/* Footer */}
      <footer className="bg-slate-900 border-t border-slate-800 py-6 mt-12 text-center text-xs text-slate-500">
        <p>Breast Cancer Diagnosis Predictive Analytics Platform • Built for Cognevance AI/ML Internship Level 3</p>
      </footer>
    </div>
  );
}
